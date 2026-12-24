pub mod context;
pub mod custom_tools;
pub mod evr_engine;
pub mod line_editor;
pub mod rule_core;
pub mod sandbox_cmd;
pub mod self_analyze;
pub mod session_store;
pub mod static_router;
pub mod ui;
pub mod vault_batch;
pub mod web_search;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Mutex, OwnedMutexGuard};

// ==========================================
// 1. Path Sandboxing & Descriptor Operations
// ==========================================

const MAX_READ_BYTES: u64 = 64 * 1024; // 64 KB
const MAX_WRITE_BYTES: usize = 1024 * 1024; // 1 MB

pub struct PathSandbox {
    workspace_root: PathBuf,
    root_fd: File,
}

impl PathSandbox {
    pub fn new<P: AsRef<Path>>(root: P) -> Result<Self> {
        let workspace_root = root
            .as_ref()
            .canonicalize()
            .context("Failed to canonicalize workspace root")?;
        let root_fd = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(&workspace_root)
            .context("Failed to open workspace root directory descriptor")?;
        Ok(Self {
            workspace_root,
            root_fd,
        })
    }

    /// Component-wise directory traversal from `root_fd` using `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
    /// Rejects absolute paths, `..` traversal, NUL bytes, and any symlink in intermediate components.
    /// When `create_missing` is true (used for write paths), creates missing intermediate directories
    /// strictly beneath `root_fd` via `mkdirat` and immediately re-opens them with `O_DIRECTORY | O_NOFOLLOW`.
    fn open_parent_dir_impl(
        &self,
        rel: &str,
        create_missing: bool,
    ) -> Result<(Option<File>, CString)> {
        let rel_path = Path::new(rel);
        if rel.is_empty() || rel_path.is_absolute() || rel.starts_with('/') {
            return Err(anyhow!("Absolute or empty paths are prohibited: {rel}"));
        }

        let mut comps = Vec::new();
        for comp in rel_path.components() {
            match comp {
                Component::Normal(s) => comps.push(s),
                Component::CurDir => {}
                Component::ParentDir => {
                    return Err(anyhow!(
                        "Parent directory traversal ('..') is prohibited: {rel}"
                    ));
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(anyhow!("Absolute paths are prohibited: {rel}"));
                }
            }
        }
        if comps.is_empty() {
            return Err(anyhow!("Invalid path: no file name in '{rel}'"));
        }

        let leaf_os = comps.pop().unwrap();
        let leaf_cstr = CString::new(leaf_os.as_bytes())
            .map_err(|_| anyhow!("Invalid path: NUL byte in file name"))?;

        let mut current_dir: Option<File> = None;
        for dir_os in comps {
            let dir_cstr = CString::new(dir_os.as_bytes())
                .map_err(|_| anyhow!("Invalid path: NUL byte in directory component"))?;
            let parent_fd = current_dir
                .as_ref()
                .map(|f| f.as_raw_fd())
                .unwrap_or_else(|| self.root_fd.as_raw_fd());
            let mut next_fd = unsafe {
                libc::openat(
                    parent_fd,
                    dir_cstr.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if next_fd < 0 && create_missing {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::NotFound {
                    let mk_rc = unsafe { libc::mkdirat(parent_fd, dir_cstr.as_ptr(), 0o755) };
                    if mk_rc < 0 {
                        let mk_err = io::Error::last_os_error();
                        if mk_err.kind() != io::ErrorKind::AlreadyExists {
                            return Err(anyhow!(
                                "Sandbox mkdirat failed at '{}': {mk_err}",
                                dir_os.to_string_lossy()
                            ));
                        }
                    }
                    next_fd = unsafe {
                        libc::openat(
                            parent_fd,
                            dir_cstr.as_ptr(),
                            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        )
                    };
                }
            }
            if next_fd < 0 {
                let err = io::Error::last_os_error();
                return Err(anyhow!(
                    "Sandbox directory traversal failed at '{}': {err}",
                    dir_os.to_string_lossy()
                ));
            }
            current_dir = Some(unsafe { File::from_raw_fd(next_fd) });
        }

        Ok((current_dir, leaf_cstr))
    }

    fn open_parent_dir(&self, rel: &str) -> Result<(Option<File>, CString)> {
        self.open_parent_dir_impl(rel, false)
    }

    /// Opens file for reading strictly beneath the workspace using component-wise `openat` + `O_NOFOLLOW`.
    /// Rejects both intermediate and leaf symlinks at open time and verifies regular file + size via `fstat`.
    pub fn open_read(&self, rel: &str) -> Result<File> {
        let (parent_guard, leaf_cstr) = self.open_parent_dir(rel)?;
        let dir_fd = parent_guard
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| self.root_fd.as_raw_fd());

        let fd = unsafe {
            libc::openat(
                dir_fd,
                leaf_cstr.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            return Err(anyhow!(
                "Failed to open read descriptor with O_NOFOLLOW for '{rel}': {err}"
            ));
        }
        let file = unsafe { File::from_raw_fd(fd) };

        let meta = file
            .metadata()
            .context("fstat failed on opened descriptor")?;
        if !meta.is_file() {
            return Err(anyhow!("Target descriptor is not a regular file"));
        }
        if meta.len() > MAX_READ_BYTES {
            return Err(anyhow!(
                "File size ({} bytes) exceeds safety cap ({} bytes)",
                meta.len(),
                MAX_READ_BYTES
            ));
        }

        Ok(file)
    }

    /// Reads a workspace-relative regular file as UTF-8, enforcing a hard byte cap while reading.
    pub fn read_to_string_bounded(&self, rel: &str, max_bytes: u64) -> Result<String> {
        let file = self.open_read(rel)?;
        let cap = max_bytes.min(MAX_READ_BYTES);
        let mut buf = Vec::new();
        file.take(cap + 1)
            .read_to_end(&mut buf)
            .map_err(|e| anyhow!("Read error: {e}"))?;
        if buf.len() as u64 > cap {
            return Err(anyhow!(
                "File size exceeds safety cap ({} bytes) while reading",
                cap
            ));
        }
        String::from_utf8(buf).map_err(|e| anyhow!("File is not valid UTF-8: {e}"))
    }

    /// Opens file for writing strictly beneath the workspace using component-wise `openat` + `O_NOFOLLOW`.
    /// Rejects symlinks and hard-linked files (`nlink > 1`) before truncating.
    pub fn open_write(&self, rel: &str) -> Result<File> {
        let (parent_guard, leaf_cstr) = self.open_parent_dir_impl(rel, true)?;
        let dir_fd = parent_guard
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| self.root_fd.as_raw_fd());

        let fd = unsafe {
            libc::openat(
                dir_fd,
                leaf_cstr.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o644 as libc::c_uint,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            return Err(anyhow!(
                "Failed to open write descriptor with O_NOFOLLOW for '{rel}': {err}"
            ));
        }
        let file = unsafe { File::from_raw_fd(fd) };

        let meta = file
            .metadata()
            .context("fstat failed on write descriptor")?;
        if !meta.is_file() {
            return Err(anyhow!("Write target resolved to a non-regular file"));
        }
        if meta.nlink() > 1 {
            return Err(anyhow!(
                "Refusing to write to hard-linked file (nlink={}): {rel}",
                meta.nlink()
            ));
        }
        file.set_len(0)
            .context("Failed to truncate write descriptor")?;

        Ok(file)
    }

    /// Atomically writes `content` to `rel` using a unique temp file in the trusted parent dir + `sync_all` + `renameat`.
    pub fn write_atomic(&self, rel: &str, content: &[u8]) -> Result<()> {
        if content.len() > MAX_WRITE_BYTES {
            return Err(anyhow!(
                "Content size exceeds write budget ({} bytes)",
                MAX_WRITE_BYTES
            ));
        }

        let (parent_guard, leaf_cstr) = self.open_parent_dir_impl(rel, true)?;
        let dir_fd = parent_guard
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| self.root_fd.as_raw_fd());

        // Reject if destination currently exists as a symlink or non-regular file.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let stat_rc = unsafe {
            libc::fstatat(
                dir_fd,
                leaf_cstr.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if stat_rc == 0 {
            let mode = st.st_mode & libc::S_IFMT;
            if mode == libc::S_IFLNK {
                return Err(anyhow!("Refusing to overwrite symlink: {rel}"));
            }
            if mode != libc::S_IFREG {
                return Err(anyhow!("Refusing to overwrite non-regular file: {rel}"));
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_name = format!(".spark_tmp_{}_{}", std::process::id(), nanos);
        let tmp_cstr = CString::new(tmp_name.as_bytes())
            .map_err(|_| anyhow!("Invalid temporary file name"))?;

        let tmp_fd = unsafe {
            libc::openat(
                dir_fd,
                tmp_cstr.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o644 as libc::c_uint,
            )
        };
        if tmp_fd < 0 {
            let err = io::Error::last_os_error();
            return Err(anyhow!(
                "Failed to create temp file for atomic write: {err}"
            ));
        }
        let mut tmp_file = unsafe { File::from_raw_fd(tmp_fd) };

        let write_res = (|| -> Result<()> {
            tmp_file
                .write_all(content)
                .map_err(|e| anyhow!("Write error: {e}"))?;
            tmp_file
                .sync_all()
                .map_err(|e| anyhow!("Sync error: {e}"))?;
            Ok(())
        })();

        if let Err(e) = write_res {
            drop(tmp_file);
            unsafe {
                libc::unlinkat(dir_fd, tmp_cstr.as_ptr(), 0);
            }
            return Err(e);
        }
        drop(tmp_file);

        let rename_rc =
            unsafe { libc::renameat(dir_fd, tmp_cstr.as_ptr(), dir_fd, leaf_cstr.as_ptr()) };
        if rename_rc < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::unlinkat(dir_fd, tmp_cstr.as_ptr(), 0);
            }
            return Err(anyhow!("Atomic rename failed for '{rel}': {err}"));
        }

        Ok(())
    }

    /// Moves/renames a regular workspace file strictly within the workspace via `renameat`.
    /// Rejects symlinks, directories, non-regular files, and destinations that already exist as symlinks/dirs.
    pub fn rename_atomic(&self, from_rel: &str, to_rel: &str) -> Result<()> {
        let (src_parent, src_leaf) = self.open_parent_dir(from_rel)?;
        let src_fd = src_parent
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| self.root_fd.as_raw_fd());
        let mut src_st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                src_fd,
                src_leaf.as_ptr(),
                &mut src_st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            return Err(anyhow!("Source stat failed for '{from_rel}': {err}"));
        }
        let src_mode = src_st.st_mode & libc::S_IFMT;
        if src_mode != libc::S_IFREG {
            return Err(anyhow!(
                "Refusing to move non-regular file or symlink: {from_rel}"
            ));
        }

        let (dst_parent, dst_leaf) = self.open_parent_dir_impl(to_rel, true)?;
        let dst_fd = dst_parent
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| self.root_fd.as_raw_fd());
        let mut dst_st: libc::stat = unsafe { std::mem::zeroed() };
        let dst_rc = unsafe {
            libc::fstatat(
                dst_fd,
                dst_leaf.as_ptr(),
                &mut dst_st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if dst_rc == 0 {
            let dst_mode = dst_st.st_mode & libc::S_IFMT;
            if dst_mode != libc::S_IFREG {
                return Err(anyhow!(
                    "Refusing to overwrite non-regular destination or symlink: {to_rel}"
                ));
            }
        }

        let ren_rc = unsafe {
            libc::renameat(src_fd, src_leaf.as_ptr(), dst_fd, dst_leaf.as_ptr())
        };
        if ren_rc < 0 {
            let err = io::Error::last_os_error();
            return Err(anyhow!("Atomic rename failed '{from_rel}' -> '{to_rel}': {err}"));
        }
        Ok(())
    }

    /// Soft-deletes a regular workspace file by moving it into `.spark/trash/<unix_ms>_<name>`.
    /// Never unlinks directly and rejects symlinks/directories.
    pub fn soft_delete_to_trash(&self, rel: &str) -> Result<String> {
        let base = Path::new(rel)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow!("Invalid file name in '{rel}'"))?;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let trash_rel = format!(".spark/trash/{ts}_{base}");
        self.rename_atomic(rel, &trash_rel)?;
        Ok(trash_rel)
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }
}

// ==========================================
// 2. Closed-Schema Decision & Outcomes
// ==========================================

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone)]
#[serde(tag = "action", content = "payload", deny_unknown_fields)]
pub enum AgentDecision {
    #[serde(rename = "call_tool")]
    Call(ToolCall),
    #[serde(rename = "ask_user")]
    AskUser(String),
    #[serde(rename = "final_answer")]
    FinalAnswer(String),
}

#[derive(Debug, PartialEq, Eq)]
pub enum AgentOutcome {
    Success(String),
    NeedsClarification(String),
    Cancelled,
}

// ==========================================
// 3. Sandboxed Tool Contracts
// ==========================================

#[async_trait]
pub trait LocalTool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn requires_approval(&self) -> bool;
    async fn execute(&self, args: serde_json::Value) -> Result<String>;
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFileArgs {
    path: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteFileArgs {
    path: String,
    content: String,
}

pub struct ScopedReadFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedReadFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedReadFile {
    fn name(&self) -> &'static str {
        "read_file"
    }
    fn description(&self) -> &'static str {
        "Read file within workspace. Args: {\"path\": \"relative/path.txt\"}"
    }
    fn requires_approval(&self) -> bool {
        false
    }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let parsed: ReadFileArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid read_file args: {e}"))?;
        if sandbox_cmd::is_read_denied(&parsed.path) {
            return Err(anyhow!("Access denied to sensitive path: {}", parsed.path));
        }

        self.sandbox
            .read_to_string_bounded(&parsed.path, MAX_READ_BYTES)
    }
}

pub struct ScopedWriteFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedWriteFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedWriteFile {
    fn name(&self) -> &'static str {
        "write_file"
    }
    fn description(&self) -> &'static str {
        "Write text to a file in workspace (automatically creates missing parent directories). Args: {\"path\": \"relative/dir/file.txt\", \"content\": \"...\"}"
    }
    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let parsed: WriteFileArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid write_file args: {e}"))?;
        if sandbox_cmd::is_read_denied(&parsed.path) {
            return Err(anyhow!("Access denied to sensitive path: {}", parsed.path));
        }

        if parsed.content.len() > MAX_WRITE_BYTES {
            return Err(anyhow!(
                "Content size exceeds write budget ({} bytes)",
                MAX_WRITE_BYTES
            ));
        }

        self.sandbox
            .write_atomic(&parsed.path, parsed.content.as_bytes())?;

        Ok("File write committed successfully.".to_string())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoveFileArgs {
    from: String,
    to: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteFileArgs {
    path: String,
}

pub struct ScopedMoveFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedMoveFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedMoveFile {
    fn name(&self) -> &'static str {
        "move_file"
    }
    fn description(&self) -> &'static str {
        "Move or rename a regular file within the workspace. Args: {\"from\": \"old/path\", \"to\": \"new/path\"}"
    }
    fn requires_approval(&self) -> bool {
        true
    }
    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let parsed: MoveFileArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid move_file args: {e}"))?;
        if sandbox_cmd::is_read_denied(&parsed.from) || sandbox_cmd::is_read_denied(&parsed.to) {
            return Err(anyhow!("Access denied to sensitive path in move_file"));
        }
        self.sandbox.rename_atomic(&parsed.from, &parsed.to)?;
        Ok(format!("Moved '{}' -> '{}'.", parsed.from, parsed.to))
    }
}

pub struct ScopedDeleteFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedDeleteFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedDeleteFile {
    fn name(&self) -> &'static str {
        "delete_file"
    }
    fn description(&self) -> &'static str {
        "Soft-delete a regular file inside the workspace by moving it to .spark/trash/. Args: {\"path\": \"relative/file\"}"
    }
    fn requires_approval(&self) -> bool {
        true
    }
    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let parsed: DeleteFileArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid delete_file args: {e}"))?;
        if sandbox_cmd::is_read_denied(&parsed.path) {
            return Err(anyhow!("Access denied to sensitive path: {}", parsed.path));
        }
        let trashed = self.sandbox.soft_delete_to_trash(&parsed.path)?;
        Ok(format!("Soft-deleted '{}' -> '{}'.", parsed.path, trashed))
    }
}

// ==========================================
// 4. Inference Contract: StopReason, Leases & CacheDriftOracle
// ==========================================

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum StopReason {
    EndOfTurn,
    MaxTokens,
    Cancelled,
    SchemaGuardAbort,
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub stop_reason: StopReason,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.2,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        }
    }
}

/// Verifies zero-drift KV cache congruence by comparing raw logits at turn boundaries.
pub struct CacheDriftOracle {
    max_abs_tolerance: f32,
}

impl CacheDriftOracle {
    pub fn new(max_abs_tolerance: f32) -> Self {
        Self { max_abs_tolerance }
    }

    pub fn assert_logits_congruent(
        &self,
        turn: usize,
        cached: &[f32],
        uncached: &[f32],
    ) -> Result<()> {
        if cached.len() != uncached.len() {
            return Err(anyhow!(
                "Turn {turn}: logit vector length mismatch ({} vs {})",
                cached.len(),
                uncached.len()
            ));
        }
        let mut worst = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&c, &u)) in cached.iter().zip(uncached.iter()).enumerate() {
            let diff = (c - u).abs();
            if diff > worst || diff.is_nan() {
                worst = diff;
                worst_idx = i;
            }
        }
        if worst.is_nan() || worst > self.max_abs_tolerance {
            return Err(anyhow!(
                "Turn {turn}: KV cache drift exceeded tolerance {} (max_abs_diff={} at token {})",
                self.max_abs_tolerance,
                worst,
                worst_idx
            ));
        }
        Ok(())
    }
}

pub trait InferenceEngine: Send + 'static {
    fn init(&mut self) -> Result<()>;
    fn step_generate(
        &mut self,
        user_side_delta: &str,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
    ) -> Result<GenerationResult>;
    fn reset(&mut self);
    fn update_config(&mut self, _session_id: String, _task_id: String, _trace_id: String) {}
    fn n_ctx(&self) -> usize;
    fn n_past(&self) -> usize;
}

enum InferenceCommand {
    Step {
        user_side_delta: String,
        sampling: SamplingConfig,
        cancel: Arc<AtomicBool>,
        responder: oneshot::Sender<Result<GenerationResult>>,
    },
    Reset {
        responder: oneshot::Sender<Result<()>>,
    },
    UpdateConfig {
        session_id: String,
        task_id: String,
        trace_id: String,
    },
}

pub struct InferenceSession {
    sender: mpsc::Sender<InferenceCommand>,
    _guard: OwnedMutexGuard<()>,
}

impl InferenceSession {
    /// Submits a generation step under the exclusive session lease.
    /// Enforces a single end-to-end deadline covering both queue submission and execution,
    /// and signals `cancel` on timeout so the inference backend terminates generation.
    pub async fn step(
        &self,
        user_side_delta: String,
        sampling: SamplingConfig,
        cancel: Arc<AtomicBool>,
        timeout_dur: Duration,
    ) -> Result<GenerationResult> {
        let deadline = tokio::time::Instant::now() + timeout_dur;
        let (tx, rx) = oneshot::channel();
        let send_res = tokio::time::timeout_at(
            deadline,
            self.sender.send(InferenceCommand::Step {
                user_side_delta,
                sampling,
                cancel: cancel.clone(),
                responder: tx,
            }),
        )
        .await;

        match send_res {
            Err(_) => {
                cancel.store(true, Ordering::SeqCst);
                return Err(anyhow!(
                    "Inference queue submission timed out (cancellation signaled)"
                ));
            }
            Ok(Err(_)) => return Err(anyhow!("Inference worker disconnected")),
            Ok(Ok(())) => {}
        }

        match tokio::time::timeout_at(deadline, rx).await {
            Err(_) => {
                cancel.store(true, Ordering::SeqCst);
                Err(anyhow!(
                    "Inference execution timed out (cancellation signaled)"
                ))
            }
            Ok(Err(_)) => Err(anyhow!("Inference worker dropped response")),
            Ok(Ok(res)) => res,
        }
    }

    /// Resets the inference engine state under the exclusive session lease.
    pub async fn reset(&self) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.sender
            .send(InferenceCommand::Reset { responder: tx })
            .await
            .map_err(|_| anyhow!("Inference worker disconnected"))?;

        rx.await
            .map_err(|_| anyhow!("Inference worker dropped reset response"))?
    }

    /// Updates session/task/trace correlation headers on the worker-owned inference engine.
    pub async fn update_config(
        &self,
        session_id: String,
        task_id: String,
        trace_id: String,
    ) -> Result<()> {
        self.sender
            .send(InferenceCommand::UpdateConfig {
                session_id,
                task_id,
                trace_id,
            })
            .await
            .map_err(|_| anyhow!("Inference worker disconnected"))
    }
}

#[derive(Clone)]
pub struct InferenceHandle {
    sender: mpsc::Sender<InferenceCommand>,
    lease_lock: Arc<Mutex<()>>,
}

impl InferenceHandle {
    pub fn spawn<E: InferenceEngine>(mut engine: E) -> Result<(Self, std::thread::JoinHandle<()>)> {
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<InferenceCommand>(16);
        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<()>>();

        let join_handle = std::thread::Builder::new()
            .name("spark-inference-worker".into())
            .spawn(move || {
                if let Err(e) = engine.init() {
                    let _ = init_tx.send(Err(e));
                    return;
                }
                if init_tx.send(Ok(())).is_err() {
                    return;
                }

                while let Some(cmd) = cmd_rx.blocking_recv() {
                    match cmd {
                        InferenceCommand::Step {
                            user_side_delta,
                            sampling,
                            cancel,
                            responder,
                        } => {
                            let result = engine.step_generate(&user_side_delta, &sampling, &cancel);
                            let _ = responder.send(result);
                        }
                        InferenceCommand::Reset { responder } => {
                            engine.reset();
                            let _ = responder.send(Ok(()));
                        }
                        InferenceCommand::UpdateConfig {
                            session_id,
                            task_id,
                            trace_id,
                        } => {
                            engine.update_config(session_id, task_id, trace_id);
                        }
                    }
                }
            })
            .context("Failed to spawn inference worker thread")?;

        init_rx
            .recv()
            .context("Inference worker panicked during init")??;

        Ok((
            Self {
                sender: cmd_tx,
                lease_lock: Arc::new(Mutex::new(())),
            },
            join_handle,
        ))
    }

    /// Best-effort non-blocking update of correlation headers on the inference worker.
    pub fn try_update_config(&self, session_id: String, task_id: String, trace_id: String) {
        let _ = self.sender.try_send(InferenceCommand::UpdateConfig {
            session_id,
            task_id,
            trace_id,
        });
    }

    /// Acquires the exclusive session lease required to invoke `step()` or `reset()`.
    pub async fn acquire_session(&self) -> Result<InferenceSession> {
        let guard = self.lease_lock.clone().try_lock_owned().map_err(|_| {
            anyhow!("Inference engine contention: another session holds the exclusive lease")
        })?;
        Ok(InferenceSession {
            sender: self.sender.clone(),
            _guard: guard,
        })
    }
}

// ==========================================
// 5. Robust Extraction & Balanced JSON
// ==========================================

pub fn extract_balanced_json(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;

    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }

        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return std::str::from_utf8(&bytes[start..=i]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

pub fn parse_agent_decision(raw: &str) -> Result<AgentDecision> {
    if let Ok(d) = serde_json::from_str::<AgentDecision>(raw.trim()) {
        return Ok(d);
    }
    let extracted = extract_balanced_json(raw)
        .ok_or_else(|| anyhow!("No balanced JSON object found in response"))?;
    serde_json::from_str::<AgentDecision>(extracted)
        .map_err(|e| anyhow!("Failed to deserialize decision JSON: {e}"))
}

// ==========================================
// 6. Agent and Resumable Session Engine
// ==========================================

#[derive(Clone)]
pub struct ChatTemplate {
    pub system_role: &'static str,
    pub user_role: &'static str,
    pub tool_role: &'static str,
    pub assistant_role: &'static str,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self {
            system_role: "system",
            user_role: "user",
            tool_role: "tool",
            assistant_role: "assistant",
        }
    }
}

impl ChatTemplate {
    pub fn format_turn(&self, role: &str, content: &str) -> String {
        let safe_content = evr_engine::escape_chatml_delimiters(content);
        format!("<|im_start|>{role}\n{safe_content}<|im_end|>\n")
    }

    pub fn open_turn(&self, role: &str) -> String {
        format!("<|im_start|>{role}\n")
    }
}

pub struct LocalSparkAgent {
    inference: InferenceHandle,
    tools: BTreeMap<String, Box<dyn LocalTool>>,
    rule_core: rule_core::RuleCore,
    static_router: std::sync::Mutex<static_router::StaticDecisionRouter>,
    skill_registry: static_router::SkillRegistry,
    template: ChatTemplate,
    sampling: SamplingConfig,
    system_prompt: String,
    evr_cfg: Option<evr_engine::EvrUniversalConfig>,
    workspace_root: Option<PathBuf>,
    obsidian_vault_root: Option<PathBuf>,
    conversation_started: AtomicBool,
    last_static_envelope: std::sync::Mutex<Option<String>>,
    context_handler: Option<context::ContextHandler>,
    context_manager: Option<std::sync::Mutex<context::ContextManager>>,
    viewport: Option<Arc<std::sync::Mutex<ui::TerminalViewport>>>,
    #[cfg(test)]
    test_approval_queue:
        std::sync::Mutex<std::collections::VecDeque<line_editor::ApprovalDecision>>,
}

const MAX_L0_MEMORY_BYTES: usize = 1200;

/// Loads optional workspace-local L0 memory from `<workspace>/.spark/memory.md`.
/// Uses descriptor-relative `PathSandbox` (`openat` + `O_NOFOLLOW`) to reject both
/// `.spark` directory symlinks and leaf symlinks, and caps length to keep the
/// static KV prefix compact and deterministic.
pub fn load_project_l0_memory(workspace_root: &Path) -> Option<String> {
    let sandbox = PathSandbox::new(workspace_root).ok()?;
    let raw = sandbox
        .read_to_string_bounded(".spark/memory.md", MAX_READ_BYTES)
        .ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_L0_MEMORY_BYTES {
        Some(trimmed.to_string())
    } else {
        let mut end = MAX_L0_MEMORY_BYTES;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        Some(trimmed[..end].to_string())
    }
}

impl LocalSparkAgent {
    pub fn new(inference: InferenceHandle) -> Self {
        let mut agent = Self {
            inference,
            tools: BTreeMap::new(),
            rule_core: rule_core::RuleCore::with_default_policy(),
            static_router: std::sync::Mutex::new(static_router::StaticDecisionRouter::new()),
            skill_registry: static_router::SkillRegistry::new(),
            template: ChatTemplate::default(),
            sampling: SamplingConfig::default(),
            system_prompt: String::new(),
            evr_cfg: None,
            workspace_root: None,
            obsidian_vault_root: None,
            conversation_started: AtomicBool::new(false),
            last_static_envelope: std::sync::Mutex::new(None),
            context_handler: None,
            context_manager: None,
            viewport: None,
            #[cfg(test)]
            test_approval_queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
        };
        agent.rebuild_system_prompt();
        agent
    }

    #[cfg(test)]
    pub fn push_test_approval(&self, decision: line_editor::ApprovalDecision) {
        if let Ok(mut q) = self.test_approval_queue.lock() {
            q.push_back(decision);
        }
    }

    pub fn set_viewport(&mut self, vp: Option<Arc<std::sync::Mutex<ui::TerminalViewport>>>) {
        self.viewport = vp;
    }

    pub fn emit_ui_block(&self, text: &str) {
        if let Some(ref vp) = self.viewport {
            if let Ok(mut guard) = vp.lock() {
                guard.push_block(text);
                return;
            }
        }
        println!("{text}");
    }

    pub fn set_telemetry_config(
        &mut self,
        cfg: evr_engine::EvrUniversalConfig,
        workspace_root: PathBuf,
    ) {
        self.rule_core.attach_workspace(&workspace_root);
        if let Ok(mut router) = self.static_router.lock() {
            let _ = router.attach_workspace(&workspace_root);
        }
        let _ = self.skill_registry.attach_workspace(&workspace_root);
        let budget = context::ContextBudget::for_context_window(cfg.n_ctx, cfg.max_tokens);
        let mgr = context::ContextManager::new(
            workspace_root.clone(),
            cfg.session_id.clone(),
            budget,
            cfg.auth_token.clone(),
        );
        self.evr_cfg = Some(cfg);
        self.workspace_root = Some(workspace_root);
        self.obsidian_vault_root =
            vault_batch::configured_capability_root(self.workspace_root.as_deref().unwrap());
        self.context_handler = self
            .workspace_root
            .clone()
            .map(context::ContextHandler::new);
        self.context_manager = Some(std::sync::Mutex::new(mgr));
        self.rebuild_system_prompt();
    }

    /// Updates per-task telemetry correlation without altering the static system/L0 prefix.
    pub fn update_task_config(&mut self, cfg: evr_engine::EvrUniversalConfig) {
        if let Some(ref cm) = self.context_manager {
            if let Ok(mut guard) = cm.lock() {
                guard.set_session_id(cfg.session_id.clone());
            }
        }
        self.inference.try_update_config(
            cfg.session_id.clone(),
            cfg.task_id.clone(),
            cfg.trace_id.clone(),
        );
        self.evr_cfg = Some(cfg);
    }

    pub fn set_sampling_config(&mut self, config: SamplingConfig) {
        self.sampling = config;
    }

    pub fn register_tool(&mut self, tool: Box<dyn LocalTool>) {
        self.tools.insert(tool.name().to_string(), tool);
        self.rebuild_system_prompt();
    }

    /// Returns the read-only capability surface Spark exposes to operators and EVR.
    /// This is descriptive only; execution still goes through RuleCore and LocalTool.
    pub fn capability_manifest(&self) -> serde_json::Value {
        let builtins: Vec<_> = self
            .tools
            .values()
            .map(|tool| {
                serde_json::json!({
                    "name": tool.name(),
                    "description": tool.description(),
                    "requires_approval": tool.requires_approval(),
                    "execution": "spark_local_tool"
                })
            })
            .collect();
        let custom = custom_tools::CustomToolsRegistry::new(custom_tools::resolve_tools_dir())
            .list_manifests()
            .unwrap_or_default()
            .into_iter()
            .map(|(manifest, allowed)| {
                serde_json::json!({
                    "name": manifest.name,
                    "description": manifest.description,
                    "runtime": manifest.runtime,
                    "entrypoint": manifest.entrypoint,
                    "status": if allowed { "allowlisted" } else { "pending-review" },
                    "execution": "spark_custom_tool"
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "schema": "spark-capabilities-v1",
            "agent": "local-spark",
            "transport": "evr-universal-http",
            "built_in_tools": builtins,
            "custom_tools": custom,
            "static_router": self
                .static_router
                .lock()
                .ok()
                .map(|r| r.telemetry()),
            "skills_count": self.skill_registry.list().len(),
            "capabilities": {
                "obsidian-vault-readonly": {
                    "tool": "obsidian_vault_readonly",
                    "configured": self.obsidian_vault_root.is_some(),
                    "root": self.obsidian_vault_root.as_ref().map(|p| p.display().to_string()),
                    "mutates_vault": false,
                    "excluded_directories": [".obsidian", ".trash", ".git", ".spark"]
                }
            }
        })
    }

    fn rebuild_system_prompt(&mut self) {
        let mut tool_manifest = String::new();
        for tool in self.tools.values() {
            tool_manifest.push_str(&format!("- {}: {}\n", tool.name(), tool.description()));
        }
        let custom_catalog =
            custom_tools::CustomToolsRegistry::new(custom_tools::resolve_tools_dir())
                .list_manifests()
                .map(|items| {
                    if items.is_empty() {
                        "(none discovered; Spark may create one with create_tool)\n".to_string()
                    } else {
                        items
                            .into_iter()
                            .map(|(manifest, allowed)| {
                                format!(
                                    "- {} [{} / {}]: {}\n",
                                    manifest.name,
                                    if allowed {
                                        "allowlisted"
                                    } else {
                                        "pending-review"
                                    },
                                    manifest.runtime,
                                    manifest.description
                                )
                            })
                            .collect::<String>()
                    }
                })
                .unwrap_or_else(|_| "(custom tool catalog unavailable; fail closed)\n".to_string());
        // When ContextManager is active, `.spark/project-memory.md` and `.spark/memory.md` are
        // loaded once into `assembled.project_memory`, counted in `project_memory_tokens`, and
        // rendered in `[PROJECT MEMORY]` via `render_static_system_prompt`.
        let l0_mem = if self.context_manager.is_none() {
            self.workspace_root
                .as_deref()
                .and_then(load_project_l0_memory)
                .map(|m| format!("\nProject Memory (L0 .spark/memory.md):\n{m}\n"))
                .unwrap_or_default()
        } else {
            String::new()
        };

        // Keep system prompt + tool manifest byte-identical at prefix for warm KV cache hits.
        self.system_prompt = format!(
            "You are Local Spark, a private on-device agent.\n\
            {core_rules}\n\
            Available Tools:\n{tool_manifest}\n\
            Custom Tool Catalog (use run_custom_tool only for allowlisted tools; create_tool never auto-approves):\n{custom_catalog}{l0_mem}\n\
            Truthfulness Rule: Never claim that you searched the web or cite live web results unless web_search ran and succeeded in this turn; if web_search fails or is unavailable, state 'Search unavailable' without fabricating citations.\n\
            Output strictly a single JSON object matching one of these shapes:\n\
            {{\"action\": \"call_tool\", \"payload\": {{\"name\": \"<name>\", \"arguments\": {{...}}}}}}\n\
            {{\"action\": \"ask_user\", \"payload\": \"<question>\"}}\n\
            {{\"action\": \"final_answer\", \"payload\": \"<response>\"}}",
            core_rules = static_router::COMPACT_INFERENCE_CORE_RULES,
        );
    }

    pub async fn start<'a>(&'a self, goal: &str, cancel: Arc<AtomicBool>) -> Result<Session<'a>> {
        let inference = self.inference.acquire_session().await?;
        inference
            .reset()
            .await
            .context("Failed to reset inference engine")?;
        self.conversation_started.store(true, Ordering::SeqCst);

        let (static_envelope, turn_body, _) = self.assemble_bounded_turn(goal, true, &cancel)?;
        let initial_delta = format!(
            "{}{}{}",
            self.template
                .format_turn(self.template.system_role, &static_envelope),
            self.template
                .format_turn(self.template.user_role, &turn_body),
            self.template.open_turn(self.template.assistant_role)
        );

        Ok(Session {
            agent: self,
            inference,
            cancel,
            next_user_delta: initial_delta,
            last_verifier_outcome: None,
            last_verifier_name: None,
            last_prompt_tokens: None,
            last_completion_tokens: None,
            last_finish_reason: None,
            recorded_tools: Vec::new(),
            mutation_records: Vec::new(),
            web_search_succeeded: false,
            verified_search_sources: Vec::new(),
            seen_state_hashes: BTreeSet::new(),
        })
    }

    /// Layer-1 multi-turn continuity for interactive REPL with deterministic Rust ContextManager:
    /// enforces token budgets, retrieves FTS5 evidence, and resets/compacts older turns only when
    /// usage crosses the 75%/90% compaction thresholds or the static envelope (e.g. project memory) changes.
    pub async fn continue_turn<'a>(
        &'a self,
        goal: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Session<'a>> {
        let inference = self.inference.acquire_session().await?;
        let was_first = !self.conversation_started.swap(true, Ordering::SeqCst);
        let (static_envelope, turn_body, needs_reset) =
            self.assemble_bounded_turn(goal, was_first, &cancel)?;

        let send_full_envelope = if needs_reset && !was_first {
            inference
                .reset()
                .await
                .context("Failed to reset inference engine after context compaction")?;
            true
        } else {
            was_first
        };

        let delta = if send_full_envelope {
            format!(
                "{}{}{}",
                self.template
                    .format_turn(self.template.system_role, &static_envelope),
                self.template
                    .format_turn(self.template.user_role, &turn_body),
                self.template.open_turn(self.template.assistant_role)
            )
        } else {
            format!(
                "{}{}",
                self.template
                    .format_turn(self.template.user_role, &turn_body),
                self.template.open_turn(self.template.assistant_role)
            )
        };

        Ok(Session {
            agent: self,
            inference,
            cancel,
            next_user_delta: delta,
            last_verifier_outcome: None,
            last_verifier_name: None,
            last_prompt_tokens: None,
            last_completion_tokens: None,
            last_finish_reason: None,
            recorded_tools: Vec::new(),
            mutation_records: Vec::new(),
            web_search_succeeded: false,
            verified_search_sources: Vec::new(),
            seen_state_hashes: BTreeSet::new(),
        })
    }

    /// Explicitly clears multi-turn conversation history and active task context (`/clear`),
    /// without deleting persisted `.spark/sessions/*.jsonl` or `.spark/index.sqlite`.
    pub async fn reset_conversation(&self) -> Result<()> {
        let inference = self.inference.acquire_session().await?;
        inference
            .reset()
            .await
            .context("Failed to reset inference engine")?;
        self.conversation_started.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_static_envelope.lock() {
            *guard = None;
        }
        if let Some(ref cm) = self.context_manager {
            if let Ok(mut guard) = cm.lock() {
                guard.clear_active_state();
            }
        }
        Ok(())
    }

    /// Switches active agent & ContextManager state to `session_id` (`/session load` or `/session new`),
    /// resetting inference state, clearing prior recent turns, and loading only the target session's
    /// persisted task memory.
    pub async fn switch_session(&self, session_id: String) -> Result<()> {
        let inference = self.inference.acquire_session().await?;
        inference
            .reset()
            .await
            .context("Failed to reset inference engine for session switch")?;
        if let Some(ref cfg) = self.evr_cfg {
            let _ = inference
                .update_config(
                    session_id.clone(),
                    cfg.task_id.clone(),
                    cfg.trace_id.clone(),
                )
                .await;
        }
        self.conversation_started.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_static_envelope.lock() {
            *guard = None;
        }
        if let Some(ref cm) = self.context_manager {
            if let Ok(mut guard) = cm.lock() {
                guard.load_session(session_id);
            }
        }
        Ok(())
    }

    pub fn active_task_memory_json(&self) -> String {
        if let Some(ref cm) = self.context_manager {
            if let Ok(guard) = cm.lock() {
                return serde_json::to_string_pretty(guard.active_task()).unwrap_or_default();
            }
        }
        serde_json::to_string_pretty(&context::StructuredTaskMemory::default()).unwrap_or_default()
    }

    fn assemble_bounded_turn(
        &self,
        goal: &str,
        include_recent_on_reset: bool,
        cancel: &AtomicBool,
    ) -> Result<(String, String, bool)> {
        let Some(ref cm_mutex) = self.context_manager else {
            return Ok((self.system_prompt.clone(), self.user_turn(goal), false));
        };
        let mut guard = cm_mutex
            .lock()
            .map_err(|_| anyhow!("ContextManager mutex poisoned"))?;
        let policy_summary = self.rule_core.summary();
        let evr_cfg_clone = self.evr_cfg.clone();
        let summarizer_fn = move |prompt: &str| -> Result<String> {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("compaction summarizer cancelled"));
            }
            let Some(ref cfg) = evr_cfg_clone else {
                return Err(anyhow!("no evr config"));
            };
            let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
            let req =
                evr_engine::attach_auth(ureq::post(&url).timeout(Duration::from_secs(12)), cfg);
            let val: serde_json::Value = req
                .send_json(serde_json::json!({
                    "model": cfg.model,
                    "messages": [
                        {"role": "system", "content": "Output strictly one valid JSON object matching StructuredTaskMemory."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.0,
                    "max_tokens": 384,
                    "stream": false
                }))?
                .into_json()?;
            val.get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|s| s.as_str())
                .map(str::to_string)
                .ok_or_else(|| anyhow!("empty summarizer response"))
        };

        let mut assembled = guard.assemble_for_request(
            &self.system_prompt,
            &policy_summary,
            goal,
            Some(&summarizer_fn),
            Some(cancel),
        )?;
        let static_envelope = context::render_static_system_prompt(
            &assembled.system,
            &assembled.policy,
            &assembled.project_memory,
        );
        let envelope_changed = if let Ok(mut prev) = self.last_static_envelope.lock() {
            let changed = prev.as_deref() != Some(static_envelope.as_str());
            if changed {
                *prev = Some(static_envelope.clone());
            }
            changed
        } else {
            false
        };
        let needs_reset = assembled.compacted_this_turn || envelope_changed;
        if !needs_reset && !include_recent_on_reset {
            // Live turns are already in EvrUniversalEngine's warm KV message buffer; avoid duplicating them.
            assembled.recent_messages.clear();
        }
        let mut rendered_turn = context::render_turn_prompt(&assembled);
        if let Some(hints) = self.skill_registry.match_for_prompt(goal, 2) {
            rendered_turn = format!("{hints}\n\n{rendered_turn}");
        }
        Ok((static_envelope, rendered_turn, needs_reset))
    }

    pub fn record_context_turn(
        &self,
        role: &str,
        content: &str,
        task_id: Option<&str>,
        tools: &[session_store::ToolRecordSummary],
    ) {
        if let Some(ref cm) = self.context_manager {
            if let Ok(mut guard) = cm.lock() {
                guard.record_turn(role, content, task_id, tools);
            }
        }
    }

    pub fn promote_project_memory_fact(&self, fact: &str) -> Result<PathBuf> {
        let Some(ref cm) = self.context_manager else {
            return Err(anyhow!("ContextManager not initialized"));
        };
        let guard = cm
            .lock()
            .map_err(|_| anyhow!("ContextManager mutex poisoned"))?;
        guard.promote_project_fact(fact)
    }

    fn user_turn(&self, goal: &str) -> String {
        let base = self
            .context_handler
            .as_ref()
            .map(|handler| handler.build(goal))
            .filter(|capsule| !capsule.is_empty())
            .map(|capsule| format!("{capsule}\n\nUser request:\n{goal}"))
            .unwrap_or_else(|| goal.to_string());
        if let Some(hints) = self.skill_registry.match_for_prompt(goal, 2) {
            format!("{hints}\n\n{base}")
        } else {
            base
        }
    }

    pub fn context_summary(&self) -> String {
        if let Some(ref cm) = self.context_manager {
            if let Ok(guard) = cm.lock() {
                return guard.describe();
            }
        }
        self.context_handler
            .as_ref()
            .map(|handler| handler.describe())
            .unwrap_or_else(|| "not initialized".to_string())
    }

    pub fn context_detailed_status(&self) -> String {
        if let Some(ref cm) = self.context_manager {
            if let Ok(guard) = cm.lock() {
                return guard.render_detailed_status();
            }
        }
        self.context_summary()
    }

    pub fn tool_names(&self) -> Vec<&str> {
        self.tools.keys().map(String::as_str).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MutationRecord {
    pub tool: String,
    pub target_path: Option<String>,
    pub requested: bool,
    pub approval_requested: bool,
    pub approval_result: Option<String>,
    pub started: bool,
    pub completed: bool,
    pub failed: bool,
    pub denied: bool,
    pub result_sha256: Option<String>,
    pub error: Option<String>,
}

pub struct Session<'a> {
    agent: &'a LocalSparkAgent,
    inference: InferenceSession,
    cancel: Arc<AtomicBool>,
    next_user_delta: String,
    last_verifier_outcome: Option<bool>,
    last_verifier_name: Option<String>,
    last_prompt_tokens: Option<usize>,
    last_completion_tokens: Option<usize>,
    last_finish_reason: Option<String>,
    recorded_tools: Vec<session_store::ToolRecordSummary>,
    mutation_records: Vec<MutationRecord>,
    web_search_succeeded: bool,
    verified_search_sources: Vec<(String, String)>,
    seen_state_hashes: BTreeSet<String>,
}

impl<'a> Session<'a> {
    /// Returns `Some(true/false)` if a confined verifier ran after the last mutation,
    /// or `None` when unverified (never silently coerced).
    pub fn verified(&self) -> Option<bool> {
        self.last_verifier_outcome
    }

    pub fn verifier_name(&self) -> Option<&str> {
        self.last_verifier_name.as_deref()
    }

    pub fn last_prompt_tokens(&self) -> Option<usize> {
        self.last_prompt_tokens
    }

    pub fn last_completion_tokens(&self) -> Option<usize> {
        self.last_completion_tokens
    }

    pub fn last_finish_reason(&self) -> Option<&str> {
        self.last_finish_reason.as_deref()
    }

    pub fn recorded_tools(&self) -> &[session_store::ToolRecordSummary] {
        &self.recorded_tools
    }

    pub fn mutation_records(&self) -> &[MutationRecord] {
        &self.mutation_records
    }

    fn set_tool_observation(&mut self, tool_call_id: &str, tool_name: &str, observation: &str) {
        let envelope = serde_json::json!({
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": format!("Observation: {observation}"),
        });
        self.next_user_delta = format!(
            "{}{}",
            self.agent
                .template
                .format_turn(self.agent.template.tool_role, &envelope.to_string()),
            self.agent
                .template
                .open_turn(self.agent.template.assistant_role)
        );
    }

    pub async fn run_until_yield(&mut self, max_iterations: usize) -> Result<AgentOutcome> {
        let mut last_tool_sig: Option<String> = None;
        let mut repeated_tool_count: usize = 0;
        const MAX_REPEATED_TOOL_CALLS: usize = 3;
        for step in 1..=max_iterations {
            if self.cancel.load(Ordering::Relaxed) {
                return Ok(AgentOutcome::Cancelled);
            }

            let state_hash = sandbox_cmd::sha256_hex(self.next_user_delta.as_bytes());
            if !self.seen_state_hashes.insert(state_hash.clone()) {
                return Err(anyhow!(
                    "Loop breaker triggered: repeated session state hash {state_hash}"
                ));
            }

            let gen_result = self
                .inference
                .step(
                    self.next_user_delta.clone(),
                    self.agent.sampling.clone(),
                    self.cancel.clone(),
                    Duration::from_secs(60),
                )
                .await?;

            if gen_result.prompt_tokens > 0 {
                self.last_prompt_tokens = Some(gen_result.prompt_tokens);
            }
            if gen_result.generated_tokens > 0 {
                self.last_completion_tokens = Some(gen_result.generated_tokens);
            }
            self.last_finish_reason = Some(format!("{:?}", gen_result.stop_reason));

            if gen_result.stop_reason == StopReason::Cancelled {
                return Ok(AgentOutcome::Cancelled);
            }

            if gen_result.stop_reason == StopReason::SchemaGuardAbort {
                self.next_user_delta = format!(
                    "{}{}",
                    self.agent.template.format_turn(
                        self.agent.template.user_role,
                        "Stream aborted mid-turn: output drifted off required JSON schema. Output ONLY one raw JSON object (no prose or markdown) matching: {\"action\": \"final_answer\", \"payload\": \"<your answer>\"} or {\"action\": \"call_tool\", \"payload\": {\"name\": \"<tool>\", \"arguments\": {...}}}."
                    ),
                    self.agent.template.open_turn(self.agent.template.assistant_role)
                );
                continue;
            }

            if gen_result.stop_reason == StopReason::MaxTokens {
                self.next_user_delta = format!(
                    "{}{}",
                    self.agent.template.format_turn(
                        self.agent.template.user_role,
                        "Output exceeded max_tokens before completing JSON. Respond concisely with ONLY one raw JSON object: {\"action\": \"final_answer\", \"payload\": \"<your answer>\"}."
                    ),
                    self.agent.template.open_turn(self.agent.template.assistant_role)
                );
                continue;
            }

            let decision = match parse_agent_decision(&gen_result.text) {
                Ok(d) => d,
                Err(err) => {
                    self.next_user_delta = format!(
                        "{}{}",
                        self.agent.template.format_turn(
                            self.agent.template.user_role,
                            &format!(
                                "JSON parsing error: {err}. Output ONLY one raw JSON object: {{\"action\": \"final_answer\", \"payload\": \"<your answer>\"}} or {{\"action\": \"call_tool\", \"payload\": {{\"name\": \"<tool>\", \"arguments\": {{...}}}}}}."
                            )
                        ),
                        self.agent.template.open_turn(self.agent.template.assistant_role)
                    );
                    continue;
                }
            };

            match decision {
                AgentDecision::FinalAnswer(answer) => {
                    let search_checked = web_search::enforce_search_truthfulness(
                        &answer,
                        self.web_search_succeeded,
                        &self.verified_search_sources,
                    );
                    let verified_answer =
                        enforce_mutation_truthfulness(&search_checked, &self.mutation_records);
                    return Ok(AgentOutcome::Success(verified_answer));
                }
                AgentDecision::AskUser(question) => {
                    return Ok(AgentOutcome::NeedsClarification(question));
                }
                AgentDecision::Call(tool_call) => {
                    if self.cancel.load(Ordering::Relaxed) {
                        return Ok(AgentOutcome::Cancelled);
                    }

                    let call_sig = sandbox_cmd::sha256_hex(
                        format!("{}:{}", tool_call.name, tool_call.arguments).as_bytes(),
                    );
                    if last_tool_sig.as_deref() == Some(call_sig.as_str()) {
                        repeated_tool_count += 1;
                    } else {
                        last_tool_sig = Some(call_sig);
                        repeated_tool_count = 1;
                    }
                    if repeated_tool_count >= MAX_REPEATED_TOOL_CALLS {
                        return Err(anyhow!(
                            "Loop breaker triggered: tool '{}' called {} times consecutively with identical arguments",
                            tool_call.name,
                            repeated_tool_count
                        ));
                    }

                    let t_start = std::time::Instant::now();
                    let tool_call_id = format!("spark_call_{step}");
                    let ws_root = self.agent.workspace_root.clone().unwrap_or_else(|| {
                        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
                    });

                    // Pre-execution deterministic RuleCore evaluation (MandatoryDeny > Deny > RequireApproval > Allow > Default Deny).
                    let action_ctx =
                        rule_core::ActionContext::from_tool_call(&tool_call, &ws_root, false);
                    let pre_decision = self.agent.rule_core.evaluate(&action_ctx);
                    let tool_class = action_ctx.tool_class.as_str();
                    let raw_target_path = tool_call
                        .arguments
                        .get("path")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let artifact_refs: Vec<String> = raw_target_path
                        .as_deref()
                        .map(|p| vec![sandbox_cmd::canonicalize_artifact_ref(&ws_root, p)])
                        .unwrap_or_default();
                    let is_mutating_tool = tool_class == "mutating"
                        || matches!(
                            tool_call.name.as_str(),
                            "write_file" | "edit_file" | "move_file" | "delete_file" | "create_tool" | "run_custom_tool"
                        );
                    let mut mutation_rec = is_mutating_tool.then(|| MutationRecord {
                        tool: tool_call.name.clone(),
                        target_path: raw_target_path.clone(),
                        requested: true,
                        approval_requested: false,
                        approval_result: None,
                        started: false,
                        completed: false,
                        failed: false,
                        denied: false,
                        result_sha256: None,
                        error: None,
                    });

                    if let Some(cfg) = &self.agent.evr_cfg {
                        evr_engine::EvrUniversalEngine::publish_event(
                            cfg,
                            "tool.invoked",
                            &tool_call.name,
                            "requested",
                            Some(&tool_call.name),
                            0.0,
                            serde_json::json!({
                                "tool_class": tool_class,
                                "artifact_refs": artifact_refs,
                                "decision_id": pre_decision.decision_id,
                                "policy_version": pre_decision.policy_version,
                            }),
                        );
                    }

                    if pre_decision.decision.is_denied() {
                        if let Some(mut rec) = mutation_rec.take() {
                            rec.denied = true;
                            rec.approval_result = Some("rule_core_denied".to_string());
                            rec.error = Some(pre_decision.reason.clone());
                            self.mutation_records.push(rec);
                        }
                        if let Some(cfg) = &self.agent.evr_cfg {
                            evr_engine::EvrUniversalEngine::publish_event(
                                cfg,
                                "tool.completed",
                                &tool_call.name,
                                "blocked",
                                Some(&tool_call.name),
                                0.0,
                                serde_json::json!({
                                    "tool_class": tool_class,
                                    "verifier_role": false,
                                    "decision_id": pre_decision.decision_id,
                                    "matched_rules": pre_decision.matched_rules,
                                    "exit_code": serde_json::Value::Null,
                                    "signal": serde_json::Value::Null,
                                    "termination_reason": "blocked",
                                    "duration_ms": 0,
                                    "stdout_bytes_captured": 0,
                                    "stdout_bytes_seen": 0,
                                    "stderr_bytes_captured": 0,
                                    "stderr_bytes_seen": 0,
                                    "truncated": false,
                                    "success": false,
                                    "reason": pre_decision.reason,
                                    "redaction_applied": true,
                                }),
                            );
                        }
                        let observation = format!(
                            "Execution blocked by RuleCore ({}): {}",
                            pre_decision.decision_id, pre_decision.reason
                        );
                        self.recorded_tools.push(session_store::ToolRecordSummary {
                            tool: tool_call.name.clone(),
                            target: ui::summarize_tool_target(
                                &tool_call.name,
                                &tool_call.arguments,
                            ),
                            policy: "denied".to_string(),
                            result: pre_decision.reason.clone(),
                        });
                        self.agent.emit_ui_block(&ui::render_tool_denied_compact(
                            &tool_call.name,
                            &tool_call.arguments,
                            &pre_decision.reason,
                        ));
                        self.set_tool_observation(&tool_call_id, &tool_call.name, &observation);
                        continue;
                    }

                    let mut exec_ok: Option<bool> = None;
                    let mut completed_meta: Option<serde_json::Value> = None;
                    let mut blocked_or_denied = false;

                    let observation = match self.agent.tools.get(&tool_call.name) {
                        Some(tool) => {
                            let needs_approval = pre_decision.decision
                                == rule_core::Effect::RequireApproval
                                || tool.requires_approval();
                            if needs_approval {
                                if let Some(ref mut rec) = mutation_rec {
                                    rec.approval_requested = true;
                                }
                                let decision = self.request_approval_async(&tool_call).await?;
                                if let Some(ref mut rec) = mutation_rec {
                                    rec.approval_result = Some(decision.as_str().to_string());
                                }
                                if !decision.is_approved() {
                                    blocked_or_denied = true;
                                    if let Some(mut rec) = mutation_rec.take() {
                                        rec.denied = true;
                                        rec.error = Some(format!("operator_{}", decision.as_str()));
                                        self.mutation_records.push(rec);
                                    }
                                    if matches!(
                                        decision,
                                        line_editor::ApprovalDecision::Cancelled
                                            | line_editor::ApprovalDecision::Interrupted
                                    ) && self.cancel.load(Ordering::Relaxed)
                                    {
                                        return Ok(AgentOutcome::Cancelled);
                                    }
                                    let reason_label = format!("operator {}", decision.as_str());
                                    if let Some(cfg) = &self.agent.evr_cfg {
                                        evr_engine::EvrUniversalEngine::publish_event(
                                            cfg,
                                            "tool.completed",
                                            &tool_call.name,
                                            "blocked",
                                            Some(&tool_call.name),
                                            0.0,
                                            serde_json::json!({
                                                "tool_class": tool_class,
                                                "verifier_role": false,
                                                "exit_code": serde_json::Value::Null,
                                                "signal": serde_json::Value::Null,
                                                "termination_reason": "blocked",
                                                "duration_ms": 0,
                                                "stdout_bytes_captured": 0,
                                                "stdout_bytes_seen": 0,
                                                "stderr_bytes_captured": 0,
                                                "stderr_bytes_seen": 0,
                                                "truncated": false,
                                                "success": false,
                                                "reason": format!("operator_{}", decision.as_str()),
                                                "redaction_applied": true,
                                            }),
                                        );
                                    }
                                    self.recorded_tools.push(session_store::ToolRecordSummary {
                                        tool: tool_call.name.clone(),
                                        target: ui::summarize_tool_target(
                                            &tool_call.name,
                                            &tool_call.arguments,
                                        ),
                                        policy: "denied".to_string(),
                                        result: reason_label.clone(),
                                    });
                                    self.agent.emit_ui_block(&ui::render_tool_denied_compact(
                                        &tool_call.name,
                                        &tool_call.arguments,
                                        &reason_label,
                                    ));
                                    format!(
                                        "Tool execution rejected by user ({}).",
                                        decision.as_str()
                                    )
                                } else if self.cancel.load(Ordering::Relaxed) {
                                    if let Some(mut rec) = mutation_rec.take() {
                                        rec.denied = true;
                                        rec.error = Some("cancelled".to_string());
                                        self.mutation_records.push(rec);
                                    }
                                    return Ok(AgentOutcome::Cancelled);
                                } else {
                                    // Re-evaluate RuleCore with has_valid_approval=true right after operator approval.
                                    let approved_ctx = rule_core::ActionContext::from_tool_call(
                                        &tool_call, &ws_root, true,
                                    );
                                    let post_decision =
                                        self.agent.rule_core.evaluate(&approved_ctx);
                                    if post_decision.decision != rule_core::Effect::Allow {
                                        blocked_or_denied = true;
                                        if let Some(mut rec) = mutation_rec.take() {
                                            rec.denied = true;
                                            rec.error = Some(post_decision.reason.clone());
                                            self.mutation_records.push(rec);
                                        }
                                        if let Some(cfg) = &self.agent.evr_cfg {
                                            evr_engine::EvrUniversalEngine::publish_event(
                                                cfg,
                                                "tool.completed",
                                                &tool_call.name,
                                                "blocked",
                                                Some(&tool_call.name),
                                                0.0,
                                                serde_json::json!({
                                                    "tool_class": tool_class,
                                                    "verifier_role": false,
                                                    "decision_id": post_decision.decision_id,
                                                    "matched_rules": post_decision.matched_rules,
                                                    "exit_code": serde_json::Value::Null,
                                                    "signal": serde_json::Value::Null,
                                                    "termination_reason": "blocked",
                                                    "duration_ms": 0,
                                                    "stdout_bytes_captured": 0,
                                                    "stdout_bytes_seen": 0,
                                                    "stderr_bytes_captured": 0,
                                                    "stderr_bytes_seen": 0,
                                                    "truncated": false,
                                                    "success": false,
                                                    "reason": post_decision.reason,
                                                    "redaction_applied": true,
                                                }),
                                            );
                                        }
                                        format!(
                                            "Execution blocked by RuleCore post-approval ({}): {}",
                                            post_decision.decision_id, post_decision.reason
                                        )
                                    } else if tool_call.name == "run_command" {
                                        if let Some(ref mut rec) = mutation_rec {
                                            rec.started = true;
                                        }
                                        let argv: Vec<String> = tool_call
                                            .arguments
                                            .get("argv")
                                            .and_then(|v| v.as_array())
                                            .map(|arr| {
                                                arr.iter()
                                                    .filter_map(|v| {
                                                        v.as_str().map(|s| s.to_string())
                                                    })
                                                    .collect()
                                            })
                                            .unwrap_or_default();
                                        let timeout_secs = tool_call
                                            .arguments
                                            .get("timeout_secs")
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(sandbox_cmd::DEFAULT_TIMEOUT_SECS);
                                        let use_sandbox = std::env::var("SPARK_OS_SANDBOX")
                                            .map(|v| v != "0")
                                            .unwrap_or(true);
                                        match sandbox_cmd::execute_confined_command_cancellable(
                                            &argv,
                                            &ws_root,
                                            timeout_secs,
                                            use_sandbox,
                                            Some(&self.cancel),
                                        )
                                        .await
                                        {
                                            Ok(meta) => {
                                                exec_ok = meta.success;
                                                if meta.verifier_role {
                                                    self.last_verifier_outcome = meta.success;
                                                    self.last_verifier_name = Some(argv.join(" "));
                                                }
                                                completed_meta = Some(meta.to_completed_metadata());
                                                meta.captured_output_for_model
                                            }
                                            Err(err) => {
                                                exec_ok = Some(false);
                                                format!("Execution failure: {err}")
                                            }
                                        }
                                    } else if tool_call.name == "run_custom_tool" {
                                        // Invalidate verification state BEFORE attempting any mutating tool.
                                        self.last_verifier_outcome = None;
                                        self.last_verifier_name = None;
                                        if let Some(ref mut rec) = mutation_rec {
                                            rec.started = true;
                                        }
                                        match custom_tools::parse_run_custom_tool_args(
                                            tool_call.arguments.clone(),
                                        ) {
                                            Ok((name, arg_str)) => {
                                                let reg = custom_tools::CustomToolsRegistry::new(
                                                    custom_tools::resolve_tools_dir(),
                                                );
                                                match reg
                                                    .run_tool_cancellable(
                                                        &name,
                                                        &arg_str,
                                                        &ws_root,
                                                        true,
                                                        Some(&self.cancel),
                                                    )
                                                    .await
                                                {
                                                    Ok(out) if out.cancelled => {
                                                        if let Some(mut rec) = mutation_rec.take() {
                                                            rec.failed = true;
                                                            rec.error = out.failure_reason.clone();
                                                            self.mutation_records.push(rec);
                                                        }
                                                        return Ok(AgentOutcome::Cancelled);
                                                    }
                                                    Ok(out) => {
                                                        match custom_tools::format_custom_tool_outcome(
                                                            out,
                                                        ) {
                                                            Ok(res) => {
                                                                exec_ok = Some(true);
                                                                res
                                                            }
                                                            Err(err) => {
                                                                exec_ok = Some(false);
                                                                format!("Execution failure: {err}")
                                                            }
                                                        }
                                                    }
                                                    Err(err) => {
                                                        exec_ok = Some(false);
                                                        format!("Execution failure: {err}")
                                                    }
                                                }
                                            }
                                            Err(err) => {
                                                exec_ok = Some(false);
                                                format!("Execution failure: {err}")
                                            }
                                        }
                                    } else {
                                        // Invalidate verification state BEFORE attempting any mutating tool.
                                        if tool_class == "mutating" {
                                            self.last_verifier_outcome = None;
                                            self.last_verifier_name = None;
                                        }
                                        if let Some(ref mut rec) = mutation_rec {
                                            rec.started = true;
                                        }
                                        match tool.execute(tool_call.arguments.clone()).await {
                                            Ok(res) => {
                                                exec_ok = Some(true);
                                                res
                                            }
                                            Err(err) => {
                                                exec_ok = Some(false);
                                                format!("Execution failure: {err}")
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Invalidate verification state BEFORE attempting any mutating tool.
                                if tool_class == "mutating" {
                                    self.last_verifier_outcome = None;
                                    self.last_verifier_name = None;
                                }
                                if let Some(ref mut rec) = mutation_rec {
                                    rec.started = true;
                                }
                                match tool.execute(tool_call.arguments.clone()).await {
                                    Ok(res) => {
                                        exec_ok = Some(true);
                                        res
                                    }
                                    Err(err) => {
                                        exec_ok = Some(false);
                                        format!("Execution failure: {err}")
                                    }
                                }
                            }
                        }
                        None => {
                            exec_ok = Some(false);
                            format!("Error: Tool '{}' not recognized.", tool_call.name)
                        }
                    };

                    if let Some(mut rec) = mutation_rec.take() {
                        if exec_ok == Some(true) {
                            rec.completed = true;
                            if let Some(ref rel) = rec.target_path {
                                if let Ok(sb) = PathSandbox::new(&ws_root) {
                                    if let Ok(content) =
                                        sb.read_to_string_bounded(rel, MAX_READ_BYTES)
                                    {
                                        rec.result_sha256 =
                                            Some(sandbox_cmd::sha256_hex(content.as_bytes()));
                                    }
                                }
                            }
                        } else {
                            rec.failed = true;
                            rec.error = Some(observation.clone());
                        }
                        self.mutation_records.push(rec);
                    }

                    if !blocked_or_denied {
                        if tool_call.name == "web_search" && exec_ok == Some(true) {
                            self.web_search_succeeded = true;
                            for (title, url) in extract_verified_urls_from_observation(&observation)
                            {
                                if !self.verified_search_sources.iter().any(|(_, u)| u == &url) {
                                    self.verified_search_sources.push((title, url));
                                }
                            }
                        }
                        let summary = ui::summarize_tool_result(
                            &tool_call.name,
                            exec_ok == Some(true),
                            &observation,
                        );
                        self.recorded_tools.push(session_store::ToolRecordSummary {
                            tool: tool_call.name.clone(),
                            target: ui::summarize_tool_target(
                                &tool_call.name,
                                &tool_call.arguments,
                            ),
                            policy: "allowed".to_string(),
                            result: summary.clone(),
                        });
                        self.agent.emit_ui_block(&ui::render_tool_step_compact(
                            &tool_call.name,
                            &tool_call.arguments,
                            exec_ok == Some(true),
                            &summary,
                        ));
                        if let Some(cfg) = &self.agent.evr_cfg {
                            let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                            let meta = completed_meta.unwrap_or_else(|| {
                                serde_json::json!({
                                    "tool_class": tool_class,
                                    "verifier_role": false,
                                    "artifact_refs": artifact_refs,
                                    "exit_code": if exec_ok == Some(true) { serde_json::json!(0) } else { serde_json::json!(1) },
                                    "signal": serde_json::Value::Null,
                                    "termination_reason": "exit",
                                    "duration_ms": elapsed_ms as u64,
                                    "success": exec_ok,
                                    "redaction_applied": true,
                                })
                            });
                            let status = if exec_ok == Some(true) {
                                "success"
                            } else {
                                "error"
                            };
                            evr_engine::EvrUniversalEngine::publish_event(
                                cfg,
                                "tool.completed",
                                &tool_call.name,
                                status,
                                Some(&tool_call.name),
                                elapsed_ms,
                                meta,
                            );
                        }
                    }

                    self.set_tool_observation(&tool_call_id, &tool_call.name, &observation);
                }
            }
        }

        Err(anyhow!(
            "Session exceeded max iteration budget without resolution"
        ))
    }

    pub async fn resume(
        &mut self,
        user_answer: &str,
        max_iterations: usize,
    ) -> Result<AgentOutcome> {
        self.next_user_delta = format!(
            "{}{}",
            self.agent
                .template
                .format_turn(self.agent.template.user_role, user_answer),
            self.agent
                .template
                .open_turn(self.agent.template.assistant_role)
        );
        self.run_until_yield(max_iterations).await
    }

    async fn request_approval_async(
        &self,
        tool: &ToolCall,
    ) -> Result<line_editor::ApprovalDecision> {
        #[cfg(test)]
        if let Ok(mut q) = self.agent.test_approval_queue.lock() {
            if let Some(decision) = q.pop_front() {
                return Ok(decision);
            }
        }

        let name = tool.name.clone();
        let args_pretty = serde_json::to_string_pretty(&tool.arguments)
            .unwrap_or_else(|_| tool.arguments.to_string());
        let cancel = self.cancel.clone();
        let vp = self.agent.viewport.clone();

        let decision = tokio::task::spawn_blocking(move || {
            let allow_non_tty =
                std::env::var("SPARK_ACCEPTANCE_STDIN_APPROVAL").as_deref() == Ok("1");
            let is_tty = unsafe { libc::isatty(libc::STDIN_FILENO) == 1 };
            if !is_tty && !allow_non_tty {
                eprintln!(
                    "[SECURITY AUDIT] Non-TTY stdin rejected execution of '{name}' (fail-closed)."
                );
                return Ok(line_editor::ApprovalDecision::NonTtyRejected);
            }
            let audit_msg = format!(
                "\n[SECURITY AUDIT] Authorize execution of '{name}' with arguments:\n{args_pretty}"
            );
            let timeout = Some(Duration::from_secs(60));
            if let Some(ref vp_arc) = vp {
                if let Ok(mut guard) = vp_arc.lock() {
                    guard.push_block(&audit_msg);
                }
                let vp_for_row = vp_arc.clone();
                return line_editor::read_confirmation_with_cancel(
                    "  Allow execution? [y/N]: ",
                    move || vp_for_row.lock().ok().and_then(|g| g.input_row()),
                    Some(&cancel),
                    timeout,
                );
            }
            println!("{audit_msg}");
            line_editor::read_confirmation_with_cancel(
                "Allow? [y/N]: ",
                || None,
                Some(&cancel),
                timeout,
            )
        })
        .await
        .map_err(|e| anyhow!("Approval task panicked: {e}"))??;

        if decision == line_editor::ApprovalDecision::TimedOut {
            self.agent
                .emit_ui_block("\n[SECURITY AUDIT] Approval request timed out after 60s.");
        }
        Ok(decision)
    }
}

pub const UNVERIFIED_MUTATION_BANNER: &str = "Unverified action claim:\nThe model said a file changed, but no successful mutating tool execution was recorded.";

/// Enforces mutation truthfulness on `FinalAnswer`: if the model retrospectively claims
/// that a file was created/written/edited/deleted/renamed/saved in this job, but no
/// mutating tool completed successfully, prepends an explicit warning while preserving
/// the original model response. Plans, suggestions, and hypotheticals are not flagged.
pub fn enforce_mutation_truthfulness(answer: &str, mutations: &[MutationRecord]) -> String {
    if mutations.iter().any(|m| m.completed) {
        return answer.to_string();
    }
    if claims_completed_file_mutation(answer) {
        format!("{UNVERIFIED_MUTATION_BANNER}\n\n{answer}")
    } else {
        answer.to_string()
    }
}

fn claims_completed_file_mutation(text: &str) -> bool {
    let non_claim_markers = [
        "would ",
        "could ",
        "should ",
        "can ",
        "will ",
        "going to ",
        "plan to ",
        "planning to ",
        "if you want",
        "if you'd like",
        "if you would like",
        "next step",
        "let me know",
        "did not ",
        "didn't ",
        "not created",
        "not written",
        "not modified",
        "not edited",
        "not saved",
        "not deleted",
        "not renamed",
        "was not ",
        "wasn't ",
        "failed to ",
        "could not ",
        "unable to ",
        "no file",
        "nothing was ",
        "haven't ",
        "have not ",
        "to create ",
        "to write ",
        "to edit ",
        "to save ",
        "to delete ",
        "to update ",
    ];

    let retrospective_verbs = [
        "created ",
        "wrote ",
        "written ",
        "edited ",
        "updated ",
        "modified ",
        "saved ",
        "deleted ",
        "removed ",
        "renamed ",
        "patched ",
        "has been created",
        "has been written",
        "has been saved",
        "has been updated",
        "has been modified",
        "has been deleted",
        "has been renamed",
        "was created",
        "was written",
        "was saved",
        "was updated",
        "was modified",
        "was deleted",
        "was renamed",
        "been created",
        "been written",
        "been saved",
        "been updated",
        "been modified",
        "been deleted",
        "been renamed",
        "successfully wrote",
        "successfully created",
        "successfully saved",
        "successfully edited",
        "successfully updated",
        "successfully deleted",
        "successfully renamed",
    ];

    let file_indicators = [
        "file",
        "path",
        "scratch/",
        ".txt",
        ".rs",
        ".py",
        ".md",
        ".json",
        ".toml",
        ".sh",
        ".yaml",
        ".yml",
        ".ts",
        ".js",
        "/",
        "directory",
        "script",
        "manifest",
        "config",
    ];

    for raw_line in text.lines() {
        for raw_sentence in split_sentences_preserving_filenames(raw_line) {
            let trimmed = raw_sentence.trim();
            if trimmed.is_empty() || trimmed.ends_with('?') {
                continue;
            }
            let lower = format!(" {} ", trimmed.to_ascii_lowercase());
            if non_claim_markers.iter().any(|m| lower.contains(m)) {
                continue;
            }
            let has_verb = retrospective_verbs.iter().any(|v| lower.contains(v));
            let has_file = file_indicators.iter().any(|f| lower.contains(f));
            if has_verb && has_file {
                return true;
            }
        }
    }
    false
}

fn split_sentences_preserving_filenames(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' || b == b'!' || b == b'?' {
            let at_end = i + 1 >= bytes.len();
            let next_is_ws = !at_end && bytes[i + 1].is_ascii_whitespace();
            if at_end || next_is_ws {
                let end = if b == b'?' { i + 1 } else { i };
                out.push(&line[start..end]);
                start = i + 1;
            }
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push(&line[start..]);
    }
    out
}

fn extract_verified_urls_from_observation(obs: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut last_title = String::from("Source");
    for line in obs.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            if let Some(close) = t.find(']') {
                let title = t[close + 1..].trim();
                if !title.is_empty() {
                    last_title = title.to_string();
                }
            }
        } else if let Some(url) = t.strip_prefix("url:") {
            let u = url.trim();
            if u.starts_with("http://") || u.starts_with("https://") {
                out.push((last_title.clone(), u.to_string()));
            }
        }
    }
    out
}

// ==========================================
// 7. Mock Inference Engine
// ==========================================

pub struct MockInferenceEngine {
    n_ctx: usize,
    n_past: usize,
    responses: Vec<GenerationResult>,
    received_deltas: Vec<String>,
    current_step: usize,
}

impl MockInferenceEngine {
    pub fn new(n_ctx: usize, responses: Vec<GenerationResult>) -> Self {
        Self {
            n_ctx,
            n_past: 0,
            responses,
            received_deltas: Vec::new(),
            current_step: 0,
        }
    }

    pub fn received_deltas(&self) -> &[String] {
        &self.received_deltas
    }
}

impl InferenceEngine for MockInferenceEngine {
    fn init(&mut self) -> Result<()> {
        Ok(())
    }

    fn step_generate(
        &mut self,
        user_side_delta: &str,
        _sampling: &SamplingConfig,
        cancel: &AtomicBool,
    ) -> Result<GenerationResult> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                text: String::new(),
                stop_reason: StopReason::Cancelled,
                prompt_tokens: 0,
                generated_tokens: 0,
            });
        }

        self.received_deltas.push(user_side_delta.to_string());
        let prompt_tokens = (user_side_delta.len() / 4) + 1;

        if self.current_step >= self.responses.len() {
            return Err(anyhow!("MockInferenceEngine response queue depleted"));
        }

        let resp = self.responses[self.current_step].clone();
        self.current_step += 1;

        let projected = self.n_past + prompt_tokens + resp.generated_tokens;
        if projected > (self.n_ctx * 80 / 100) {
            return Err(anyhow!(
                "Context window exceeded 80% boundary: {}/{}",
                projected,
                self.n_ctx
            ));
        }

        self.n_past = projected;
        Ok(resp)
    }

    fn reset(&mut self) {
        self.n_past = 0;
        self.current_step = 0;
        self.received_deltas.clear();
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_past(&self) -> usize {
        self.n_past
    }
}

// ==========================================
// 8. Application Entrypoint
// ==========================================

fn build_agent_for_config(
    evr_cfg: &evr_engine::EvrUniversalConfig,
    sandbox: &Arc<PathSandbox>,
    canon_ws: &PathBuf,
    use_os_sandbox: bool,
) -> Result<(LocalSparkAgent, std::thread::JoinHandle<()>)> {
    let engine = evr_engine::EvrUniversalEngine::new(evr_cfg.clone());
    let (inference, worker) = InferenceHandle::spawn(engine)?;
    let mut agent = LocalSparkAgent::new(inference);
    agent.set_telemetry_config(evr_cfg.clone(), canon_ws.clone());
    agent.register_tool(Box::new(ScopedReadFile::new(sandbox.clone())));
    agent.register_tool(Box::new(ScopedWriteFile::new(sandbox.clone())));
    agent.register_tool(Box::new(ScopedMoveFile::new(sandbox.clone())));
    agent.register_tool(Box::new(ScopedDeleteFile::new(sandbox.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedEditFile::new(
        sandbox.clone(),
        canon_ws.clone(),
    )));
    agent.register_tool(Box::new(sandbox_cmd::ScopedListDir::new(canon_ws.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedGrep::new(canon_ws.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedRunCommand::new(
        canon_ws.clone(),
        use_os_sandbox,
    )));
    agent.register_tool(Box::new(web_search::WebSearchTool::new()));
    agent.register_tool(Box::new(vault_batch::ObsidianVaultReadOnlyTool::new(
        evr_cfg.clone(),
        canon_ws.clone(),
    )));
    let custom_dir = custom_tools::resolve_tools_dir();
    agent.register_tool(Box::new(custom_tools::CreateCustomTool::new(
        custom_dir.clone(),
    )));
    agent.register_tool(Box::new(custom_tools::RunCustomTool::new(custom_dir)));
    Ok((agent, worker))
}

fn format_spark_header(
    workspace: &Path,
    cfg: &evr_engine::EvrUniversalConfig,
    context: &str,
) -> String {
    let path = workspace.display().to_string();
    let short_path = if path.chars().count() > 52 {
        format!(
            "…{}",
            path.chars()
                .rev()
                .take(51)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        )
    } else {
        path
    };
    format!(
        "╭─ ⚡ LOCAL SPARK / RUST FORGE ───────────────────────────────────────────╮\n\
         │  MODEL     {:<22} SERVER {:<27} │\n\
         │  WORKSPACE {:<57} │\n\
         │  ● READY   {:<57} │\n\
         ╰────────────────────────────────────────────────────────────────────────╯",
        cfg.model,
        cfg.base_url
            .trim_start_matches("http://")
            .trim_start_matches("https://"),
        short_path,
        context
    )
}

fn format_spark_help() -> String {
    [
        "╭─ SPARK // COMMANDS ────────────────────────────────────────────────────╮",
        "│  /help          show commands        /models        list models        │",
        "│  /model <id>    safe model switch    /status        live telemetry     │",
        "│  /health        EVR health check     /usage         token & speed      │",
        "│  /trace         trace & replay URL   /config        active config      │",
        "│  /history       transcript & inputs  /history clear clear input hist   │",
        "│  /session       active session info  /sessions      list saved JSONLs  │",
        "│  /session load  restore session ID   /export        export md|jsonl    │",
        "│  /search <q>    deterministic search /search save   attach last search │",
        "│  /analyze       read-only proposals  /tools         custom tool studio │",
        "│  /capabilities  capability manifest  /vault-analyze Obsidian read-only│",
        "│  /context       token budget & FTS5  /memory        project/task mem   │",
        "│  /debug         toggle debug/trace   /clear         clear visible view │",
        "│  /cancel        cancel active job    /dock          Fixed/Compact/Hide │",
        "│  /rules         RuleCore policy      /router        0-LLM if cascade   │",
        "│  /skills        on-demand micro-skills                                 │",
        "│  /probe         prompt-free probe    /quit          close spark        │",
        "╰────────────────────────────────────────────────────────────────────────╯",
    ]
    .join("\n")
}

fn format_spark_response(answer: &str, trace_id: &str, debug_mode: bool) -> String {
    let rendered = ui::render_final_answer(answer, trace_id, debug_mode);
    if ui::no_color_enabled() {
        format!("spark\n{rendered}")
    } else {
        let mut out = String::from("\x1b[38;5;242m╭─ spark\x1b[0m\n");
        for line in rendered.lines() {
            out.push_str(&format!("\x1b[38;5;240m│\x1b[0m {line}\n"));
        }
        out.push_str("\x1b[38;5;242m╰─\x1b[0m");
        out
    }
}

async fn wait_for_sigint(sig: &mut Option<tokio::signal::unix::Signal>) {
    match sig {
        Some(s) => {
            if s.recv().await.is_none() {
                std::future::pending::<()>().await;
            }
        }
        None => wait_for_ctrl_c().await,
    }
}

/// Waits for a fresh Ctrl-C signal. If signal registration fails, pends forever
/// rather than falsely cancelling an active generation.
async fn wait_for_ctrl_c() {
    if tokio::signal::ctrl_c().await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Runs an active session turn while listening for an interrupt signal (such as Ctrl-C).
/// On interrupt, immediately sets the cancellation flag via `InteractionController`,
/// updates `shared_state` to `INTERRUPTING`, and returns `Ok(AgentOutcome::Cancelled)`.
async fn run_with_interrupt<F, Fut>(
    run_fut: Fut,
    interrupt_fut: F,
    controller: &mut ui::InteractionController,
    shared_state: &Arc<std::sync::Mutex<String>>,
) -> Result<AgentOutcome>
where
    Fut: std::future::Future<Output = Result<AgentOutcome>>,
    F: std::future::Future<Output = ()>,
{
    tokio::select! {
        biased;
        _ = interrupt_fut => {
            let _ = controller.request_cancel();
            if let Ok(mut guard) = shared_state.lock() {
                *guard = controller.state().label();
            }
            Ok(AgentOutcome::Cancelled)
        }
        outcome = run_fut => outcome,
    }
}

/// Evaluates and applies a model switch, updating `evr_cfg` and `shared_model`
/// ONLY after `evaluate_model_switch` returns `Ready` AND `build_fn` succeeds.
fn apply_verified_model_switch<F, A, W>(
    target: &str,
    entries: &[ui::EvrModelEntry],
    evr_cfg: &mut evr_engine::EvrUniversalConfig,
    shared_model: &Arc<std::sync::Mutex<String>>,
    build_fn: F,
) -> (ui::ModelSwitchDecision, Result<Option<(A, W)>>)
where
    F: FnOnce(&evr_engine::EvrUniversalConfig) -> Result<(A, W)>,
{
    let decision = ui::evaluate_model_switch(target, entries);
    if let ui::ModelSwitchDecision::Ready { ref model_id, .. } = decision {
        let mut next_cfg = evr_cfg.clone();
        next_cfg.model = model_id.clone();
        match build_fn(&next_cfg) {
            Ok((new_agent, new_worker)) => {
                *evr_cfg = next_cfg;
                if let Ok(mut guard) = shared_model.lock() {
                    *guard = evr_cfg.model.clone();
                }
                (decision, Ok(Some((new_agent, new_worker))))
            }
            Err(e) => (decision, Err(e)),
        }
    } else {
        (decision, Ok(None))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.len() == 1 && matches!(raw_args[0].as_str(), "--version" | "-V") {
        println!("local-spark-agent {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let workspace = std::env::current_dir()?;
    let canon_ws = workspace.canonicalize()?;
    let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
    let use_os_sandbox = std::env::var("SPARK_OS_SANDBOX")
        .map(|v| v != "0")
        .unwrap_or(true);

    let mut evr_cfg = evr_engine::EvrUniversalConfig::default();
    let force_repl = raw_args.is_empty() || (raw_args.len() == 1 && raw_args[0] == "--repl");

    if !force_repl {
        let goal = raw_args.join(" ");
        let (agent, _worker) =
            build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox)?;
        evr_engine::EvrUniversalEngine::publish_event(
            &evr_cfg,
            "task.started",
            "spark_session",
            "started",
            None,
            0.0,
            serde_json::json!({"workspace": canon_ws.display().to_string()}),
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start(&goal, cancel).await?;
        match session.run_until_yield(10).await {
            Ok(AgentOutcome::NeedsClarification(q)) => println!("[Clarification]: {q}"),
            Ok(AgentOutcome::Success(ans)) => {
                evr_engine::EvrUniversalEngine::publish_event(
                    &evr_cfg,
                    "task.completed",
                    "spark_session",
                    "success",
                    None,
                    0.0,
                    serde_json::json!({"verified": session.verified()}),
                );
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    true,
                    session.verified(),
                    session.verifier_name(),
                );
                println!("[Success]: {ans}");
            }
            Ok(AgentOutcome::Cancelled) => println!("[Cancelled]"),
            Err(e) => {
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    false,
                    session.verified(),
                    session.verifier_name(),
                );
                return Err(e);
            }
        }
        return Ok(());
    }

    // Interactive daily-driver `spark` REPL — Operator Interface
    line_editor::install_terminal_panic_hook();
    line_editor::install_sigwinch_handler();

    // Assign human-readable date-stamped session ID (`session-YYYY-MM-DD-<trace8>`)
    evr_cfg.session_id = session_store::generate_session_id(&evr_cfg.trace_id);

    println!("{}", ui::render_startup_connecting(&evr_cfg.base_url));
    if evr_cfg.auth_token.is_none() {
        eprintln!("\n{}", ui::render_evr_auth_error(&evr_cfg.base_url));
        return Ok(());
    }
    let readiness_label = match evr_engine::EvrUniversalEngine::wait_for_readiness(
        &evr_cfg,
        3,
        Duration::from_millis(500),
    ) {
        ui::ReadinessOutcome::Ready { model_count, .. } => {
            format!("ready ({model_count} model(s) advertised)")
        }
        ui::ReadinessOutcome::AuthError { endpoint } => {
            eprintln!("\n{}", ui::render_evr_auth_error(&endpoint));
            return Ok(());
        }
        ui::ReadinessOutcome::Unavailable { endpoint } => {
            eprintln!("\n{}", ui::render_evr_unavailable(&endpoint));
            return Ok(());
        }
    };

    // Verify selected startup model exists and is compatible (never silently fallback)
    let advertised_models = match evr_engine::EvrUniversalEngine::list_model_entries(&evr_cfg) {
        Ok(entries) => entries,
        Err(_) => {
            eprintln!("\n{}", ui::render_evr_unavailable(&evr_cfg.base_url));
            return Ok(());
        }
    };
    let startup_model_check = ui::evaluate_model_switch(&evr_cfg.model, &advertised_models);
    let runtime_backend_label = match &startup_model_check {
        ui::ModelSwitchDecision::Ready { native_status, .. } => native_status.clone(),
        ui::ModelSwitchDecision::Unavailable { .. } => {
            eprintln!(
                "\n{}",
                ui::render_model_switch_decision(&startup_model_check)
            );
            return Ok(());
        }
    };
    println!(
        "{}",
        ui::render_startup_connected(&evr_cfg.model, true, true)
    );

    let (mut agent, mut _worker) =
        match build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox) {
            Ok(pair) => pair,
            Err(_) => {
                eprintln!("\n{}", ui::render_evr_unavailable(&evr_cfg.base_url));
                return Ok(());
            }
        };

    let history_path = line_editor::InputHistory::resolve_default_path(&canon_ws);
    let mut history = line_editor::InputHistory::load(history_path.clone());
    let session_dir = session_store::SessionStore::resolve_default_dir(&canon_ws);
    let mut session_store = session_store::SessionStore::new(
        session_dir.clone(),
        evr_cfg.session_id.clone(),
        evr_cfg.auth_token.clone(),
    )?;
    let export_dir = session_store::resolve_export_dir();
    let tools_dir = custom_tools::resolve_tools_dir();
    let tools_registry = custom_tools::CustomToolsRegistry::new(tools_dir.clone());
    let web_search_client = web_search::WebSearchTool::new();
    let mut last_search_report: Option<web_search::SearchReport> = None;

    let is_tty =
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 };
    let rail_stop = Arc::new(AtomicBool::new(false));
    let initial_dock = if is_tty && std::env::var("SPARK_NO_RAIL").as_deref() != Ok("1") {
        ui::DockMode::Fixed
    } else {
        ui::DockMode::Hidden
    };
    let dock_mode = Arc::new(AtomicU8::new(initial_dock as u8));
    let shared_state = Arc::new(std::sync::Mutex::new("IDLE".to_string()));
    let shared_model = Arc::new(std::sync::Mutex::new(evr_cfg.model.clone()));
    let mut controller = ui::InteractionController::new();
    let mut debug_mode = std::env::var("SPARK_DEBUG").as_deref() == Ok("1");

    if is_tty && initial_dock != ui::DockMode::Hidden {
        line_editor::enter_alt_screen_if_tty();
    }

    let initial_snap =
        ui::StatusBarSnapshot::from_numops(&evr_cfg.model, &evr_cfg.trace_id, "IDLE", None, true);
    let viewport = Arc::new(std::sync::Mutex::new(ui::TerminalViewport::new(
        is_tty,
        initial_dock,
        evr_cfg.session_id.clone(),
        initial_snap,
    )));
    agent.set_viewport(Some(viewport.clone()));

    let ui_out = |text: &str| {
        if let Ok(mut vp) = viewport.lock() {
            vp.push_block(text);
        } else {
            println!("{text}");
        }
    };
    let ui_event = |ev: &str| {
        if let Ok(mut vp) = viewport.lock() {
            vp.set_transient_event(ev);
        }
    };

    let _rail_handle = evr_engine::EvrUniversalEngine::spawn_forge_telemetry_rail(
        evr_cfg.clone(),
        rail_stop.clone(),
        dock_mode.clone(),
        shared_state.clone(),
        shared_model.clone(),
        Some(viewport.clone()),
    );

    let native_mode_label = if std::env::var("EVR_NATIVE_MLX").as_deref() == Ok("1") {
        format!("server-reported: {runtime_backend_label} (client requested EVR_NATIVE_MLX=1)")
    } else {
        format!("server-reported: {runtime_backend_label}")
    };
    let tool_names = agent.tool_names();
    let export_dir_str = export_dir.display().to_string();
    let session_dir_str = session_dir.display().to_string();
    let history_path_str = history_path.display().to_string();
    ui_out(&format_spark_header(
        &canon_ws,
        &evr_cfg,
        &agent.context_summary(),
    ));
    ui_out(&ui::render_startup_summary(&ui::StartupSummary {
        endpoint: &evr_cfg.base_url,
        model: &evr_cfg.model,
        native_mode_label: &native_mode_label,
        tools: &tool_names,
        export_dir: &export_dir_str,
        session_dir: &session_dir_str,
        history_file: &history_path_str,
        readiness_label: &readiness_label,
    }));

    let mut sigint_stream =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
    let mut task_counter: u64 = 0;
    loop {
        if line_editor::take_sigwinch_flag() {
            if let Ok(mut vp) = viewport.lock() {
                vp.handle_resize();
            }
        }

        let state_badge = controller.state().label();
        let prompt = if ui::no_color_enabled() {
            format!("  spark [{state_badge}] › ")
        } else {
            format!(
                "\x1b[1;38;5;214m  ⚡ spark\x1b[0m \x1b[38;5;244m[{state_badge}]\x1b[38;5;172m ›\x1b[0m "
            )
        };
        let prompt_vis = line_editor::visible_char_width(&prompt);
        let vp_for_row = viewport.clone();
        let vp_for_scroll = viewport.clone();
        let read_res = line_editor::read_line_with_viewport(
            &prompt,
            prompt_vis,
            move || vp_for_row.lock().ok().and_then(|g| g.input_row()),
            &history,
            move |action| {
                if let Ok(mut vp) = vp_for_scroll.lock() {
                    match action {
                        line_editor::ViewportAction::ScrollUp(n) => vp.scroll_up(n),
                        line_editor::ViewportAction::ScrollDown(n) => vp.scroll_down(n),
                        line_editor::ViewportAction::Resize => vp.handle_resize(),
                    }
                }
            },
        )?;

        let line = match read_res {
            line_editor::ReadOutcome::Line(s) => s,
            line_editor::ReadOutcome::Interrupted => {
                ui_event("input cancelled (Ctrl-C) — IDLE");
                if !is_tty {
                    println!("  [input cancelled — IDLE]");
                }
                continue;
            }
            line_editor::ReadOutcome::Eof => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let _ = history.push(trimmed);
        if is_tty {
            ui_out(&format!("\n› {trimmed}"));
        }

        let confirm_at_prompt = |question: &str| -> Result<bool> {
            let vp_r = viewport.clone();
            line_editor::read_confirmation_at(question, move || {
                vp_r.lock().ok().and_then(|g| g.input_row())
            })
        };

        if let Some(cmd) = ui::parse_operator_command(trimmed) {
            match cmd {
                ui::SparkCommand::Quit => {
                    ui_out("Spark session closed.");
                    break;
                }
                ui::SparkCommand::Help => ui_out(&format_spark_help()),
                ui::SparkCommand::Dock => {
                    let cur = ui::DockMode::from_u8(dock_mode.load(Ordering::Relaxed));
                    let next = cur.next();
                    dock_mode.store(next as u8, Ordering::Relaxed);
                    if let Ok(mut vp) = viewport.lock() {
                        vp.set_dock_mode(next);
                    }
                    ui_out(&format!("  [diagnostics panel mode: {}]", next.label()));
                }
                ui::SparkCommand::Debug => {
                    debug_mode = !debug_mode;
                    if debug_mode {
                        std::env::set_var("SPARK_DEBUG", "1");
                    } else {
                        std::env::remove_var("SPARK_DEBUG");
                    }
                    ui_out(&format!(
                        "  debug/trace rendering: {}",
                        if debug_mode { "ON" } else { "OFF" }
                    ));
                }
                ui::SparkCommand::Clear => {
                    if let Err(e) = agent.reset_conversation().await {
                        ui_out(&format!("  [error] failed to clear conversation: {e}"));
                    } else {
                        session_store.clear_visible();
                        if let Ok(mut vp) = viewport.lock() {
                            vp.clear_visible_transcript();
                        }
                        ui_out("  [visible transcript cleared — persisted session JSONL retained]");
                    }
                }
                ui::SparkCommand::History => {
                    ui_out(&session_store.render_history(history.entries()));
                }
                ui::SparkCommand::HistoryClear => {
                    if confirm_at_prompt(
                        "  Archive and clear saved input history (.spark/history)? [y/N]: ",
                    )? {
                        match history.archive_and_clear() {
                            Ok(Some(bak)) => ui_out(&format!(
                                "  [input history archived to {} and cleared]",
                                bak.display()
                            )),
                            Ok(None) => ui_out("  [input history cleared]"),
                            Err(e) => ui_out(&format!("  [error] failed to clear history: {e}")),
                        }
                    } else {
                        ui_out("  [history clear cancelled]");
                    }
                }
                ui::SparkCommand::Memory(args) => {
                    let trimmed_mem = args.trim();
                    if let Some(fact) = trimmed_mem.strip_prefix("add ") {
                        let fact = fact.trim();
                        if fact.is_empty() {
                            ui_out("  Usage: /memory add <fact>");
                        } else if confirm_at_prompt(
                            "  Promote fact to .spark/project-memory.md? [y/N]: ",
                        )? {
                            match agent.promote_project_memory_fact(fact) {
                                Ok(p) => ui_out(&format!("  Promoted fact to {}", p.display())),
                                Err(e) => ui_out(&format!("  [memory error] {e}")),
                            }
                        } else {
                            ui_out("  [memory promotion cancelled]");
                        }
                    } else {
                        let pm = context::ProjectMemory::new(canon_ws.clone()).load_bounded(8192);
                        let pm_view = if pm.trim().is_empty() {
                            "(empty — use `/memory add <fact>` to promote durable project facts)"
                        } else {
                            pm.trim()
                        };
                        let tm_json = agent.active_task_memory_json();
                        ui_out(&format!(
                            "Project Memory (.spark/project-memory.md):\n{pm_view}\n\nStructured Task Memory (session '{}'):\n{tm_json}",
                            evr_cfg.session_id
                        ));
                    }
                }
                ui::SparkCommand::Session(sub_arg) => {
                    let sub_trimmed = sub_arg.trim();
                    if let Some(target_id) = sub_trimmed.strip_prefix("load ") {
                        let target_id = target_id.trim();
                        match session_store::SessionStore::load_existing(
                            session_dir.clone(),
                            target_id,
                            evr_cfg.auth_token.clone(),
                        ) {
                            Ok(loaded) => {
                                evr_cfg.session_id = loaded.session_id().to_string();
                                session_store = loaded;
                                if let Err(e) =
                                    agent.switch_session(evr_cfg.session_id.clone()).await
                                {
                                    ui_out(&format!(
                                        "  [session load warning] inference/context reset failed: {e}"
                                    ));
                                }
                                if let Ok(mut vp) = viewport.lock() {
                                    vp.set_session_id(evr_cfg.session_id.clone());
                                }
                                ui_out(&format!(
                                    "Explicitly loaded session '{}' ({} record(s)).",
                                    session_store.session_id(),
                                    session_store.all_records().len()
                                ));
                            }
                            Err(e) => ui_out(&format!("  [session load error] {e}")),
                        }
                    } else if sub_trimmed.eq_ignore_ascii_case("new") {
                        evr_cfg.trace_id = sandbox_cmd::generate_trace_id_hex32();
                        evr_cfg.session_id = session_store::generate_session_id(&evr_cfg.trace_id);
                        session_store = session_store::SessionStore::new(
                            session_dir.clone(),
                            evr_cfg.session_id.clone(),
                            evr_cfg.auth_token.clone(),
                        )?;
                        let _ = agent.switch_session(evr_cfg.session_id.clone()).await;
                        if let Ok(mut vp) = viewport.lock() {
                            vp.set_session_id(evr_cfg.session_id.clone());
                        }
                        ui_out(&format!(
                            "Started new session: {}",
                            session_store.session_id()
                        ));
                    } else {
                        ui_out(
                            &session_store.render_session_info(&evr_cfg.model, &evr_cfg.trace_id),
                        );
                    }
                }
                ui::SparkCommand::Sessions => {
                    match session_store::list_persisted_sessions(session_store.session_dir()) {
                        Ok(list) if list.is_empty() => {
                            ui_out(&format!(
                                "  No persisted sessions found in {}",
                                session_store.session_dir().display()
                            ));
                        }
                        Ok(list) => {
                            let mut buf = format!(
                                "Saved sessions ({}):\n",
                                session_store.session_dir().display()
                            );
                            for (name, bytes) in list.iter().take(20) {
                                let mark = if name == session_store.session_id() {
                                    "▸"
                                } else {
                                    " "
                                };
                                buf.push_str(&format!("  {mark} {name}.jsonl ({bytes} bytes)\n"));
                            }
                            buf.push_str("  (Restore explicitly with: /session load <session_id>)");
                            ui_out(&buf);
                        }
                        Err(e) => ui_out(&format!("  [error] failed to list sessions: {e}")),
                    }
                }
                ui::SparkCommand::Export(args) => match session_store::parse_export_args(&args) {
                    Ok(req) => match session_store::export_current_session(
                        &session_store,
                        &export_dir,
                        &req,
                        &evr_cfg.model,
                        &evr_cfg.trace_id,
                        false,
                    ) {
                        Ok(session_store::ExportOutcome::Written(p)) => {
                            ui_event(&format!("exported -> {}", p.display()));
                            ui_out(&format!("Exported session:\n{}", p.display()));
                        }
                        Ok(session_store::ExportOutcome::AlreadyExists(p)) => {
                            ui_out(&format!("  Export already exists: {}", p.display()));
                            if confirm_at_prompt("  Overwrite existing export? [y/N]: ")? {
                                match session_store::export_current_session(
                                    &session_store,
                                    &export_dir,
                                    &req,
                                    &evr_cfg.model,
                                    &evr_cfg.trace_id,
                                    true,
                                ) {
                                    Ok(session_store::ExportOutcome::Written(p2)) => {
                                        ui_event(&format!("exported -> {}", p2.display()));
                                        ui_out(&format!("Exported session:\n{}", p2.display()));
                                    }
                                    Ok(_) => {}
                                    Err(e) => ui_out(&format!("  [export error] {e}")),
                                }
                            } else {
                                ui_out("  [export cancelled]");
                            }
                        }
                        Err(e) => ui_out(&format!("  [export error] {e}")),
                    },
                    Err(e) => ui_out(&format!("  [export error] {e}")),
                },
                ui::SparkCommand::Search(args) => {
                    match web_search::parse_search_operator_action(&args) {
                        Ok(web_search::SearchOperatorAction::SaveLastToSession) => {
                            if let Some(ref rep) = last_search_report {
                                let rendered = web_search::render_search_report(rep);
                                let _ = session_store.append(session_store::SessionRecord {
                                    timestamp: session_store::now_iso_utc(),
                                    session_id: evr_cfg.session_id.clone(),
                                    job_id: None,
                                    role: "tool".to_string(),
                                    content: rendered,
                                    model: evr_cfg.model.clone(),
                                    trace_id: evr_cfg.trace_id.clone(),
                                    finish_reason: Some("operator_search".to_string()),
                                    prompt_tokens: None,
                                    completion_tokens: None,
                                    tools: vec![session_store::ToolRecordSummary {
                                        tool: "web_search".to_string(),
                                        target: rep.query.normalized_query.clone(),
                                        policy: "operator".to_string(),
                                        result: format!("{} result(s)", rep.results.len()),
                                    }],
                                });
                                ui_out(
                                    "  Saved last search results into active session transcript.",
                                );
                            } else {
                                ui_out("  No recent /search report to save. Run `/search <query>` first.");
                            }
                        }
                        Ok(web_search::SearchOperatorAction::OpenRank(rank)) => {
                            if let Some(ref rep) = last_search_report {
                                if let Some(hit) = rep.results.iter().find(|r| r.rank == rank) {
                                    match web_search_client.fetch_url_preview(&hit.url) {
                                        Ok(preview) => ui_out(&preview),
                                        Err(_) => ui_out("Search unavailable"),
                                    }
                                } else {
                                    ui_out(&format!("  No result at rank {rank} in last search."));
                                }
                            } else {
                                ui_out("  No recent /search report. Run `/search <query>` first.");
                            }
                        }
                        Ok(web_search::SearchOperatorAction::Query(q)) => {
                            if let Some(url) = &q.fetch_url {
                                match web_search_client.fetch_url_preview(url) {
                                    Ok(preview) => ui_out(&preview),
                                    Err(_) => ui_out("Search unavailable"),
                                }
                            } else {
                                match web_search_client.execute_structured(&q) {
                                    Ok(report) => {
                                        let rendered = format!(
                                            "{}\n\n  (Kept separate from session transcript · `/search open <rank>` to fetch · `/search save` to record)",
                                            web_search::render_search_report(&report)
                                        );
                                        ui_event(&format!(
                                            "search '{}' -> {} result(s)",
                                            report.query.normalized_query,
                                            report.results.len()
                                        ));
                                        last_search_report = Some(report);
                                        ui_out(&rendered);
                                    }
                                    Err(_) => {
                                        ui_event("search backend unavailable");
                                        ui_out("Search unavailable");
                                    }
                                }
                            }
                        }
                        Err(e) => ui_out(&format!("  {e}")),
                    }
                }
                ui::SparkCommand::Analyze(target) => {
                    match self_analyze::run_readonly_analysis(&canon_ws, &target) {
                        Ok(report) => {
                            ui_event(&format!(
                                "analyze scanned {} file(s), {} proposal(s)",
                                report.files_scanned,
                                report.proposals.len()
                            ));
                            ui_out(&self_analyze::render_analysis_report(&report));
                        }
                        Err(e) => ui_out(&format!("  [analyze error] {e}")),
                    }
                }
                ui::SparkCommand::VaultAnalyze(args) => {
                    match vault_batch::parse_vault_analyze_args(&args) {
                        Ok(vault_batch::VaultAnalyzeCommand::Status { vault_path }) => {
                            match vault_batch::configured_capability_root(&canon_ws) {
                                Some(root) => match vault_batch::validate_vault_root_in_capability(
                                    &vault_path,
                                    &root,
                                    &canon_ws,
                                ) {
                                    Ok(vault) => {
                                        let checkpoint = vault_batch::checkpoint_dir_for_vault(
                                            &canon_ws, &vault,
                                        );
                                        match vault_batch::load_existing_manifest(&checkpoint) {
                                            Ok(Some(manifest)) => ui_out(&format!(
                                                "Vault job {} [{}]\n  vault: {}\n  notes: {}/{} completed ({} failed, {} pending, {} skipped)\n  checkpoint: {}",
                                                manifest.job_id,
                                                manifest.status.as_str().to_uppercase(),
                                                manifest.vault_root,
                                                manifest.completed_notes,
                                                manifest.total_notes,
                                                manifest.failed_notes,
                                                manifest.pending_notes,
                                                manifest.skipped_notes_count,
                                                checkpoint.display()
                                            )),
                                            Ok(None) => ui_out(
                                                "  No vault analysis checkpoint exists for that path.",
                                            ),
                                            Err(e) => ui_out(&format!("  [vault error] {e}")),
                                        }
                                    }
                                    Err(e) => ui_out(&format!("  [vault error] {e}")),
                                },
                                None => ui_out(&format!(
                                    "  [vault error] '{}' is unavailable; set {} first",
                                    vault_batch::OBSIDIAN_CAPABILITY_NAME,
                                    vault_batch::OBSIDIAN_CAPABILITY_ROOT_ENV
                                )),
                            }
                        }
                        Ok(vault_batch::VaultAnalyzeCommand::Run {
                            vault_path,
                            fresh,
                            inventory_only,
                            max_notes,
                            max_bytes,
                            ..
                        }) => {
                            let cfg = evr_cfg.clone();
                            let workspace = canon_ws.clone();
                            match tokio::task::spawn_blocking(move || {
                                vault_batch::run_vault_readonly(
                                    &cfg,
                                    &workspace,
                                    &vault_path,
                                    fresh,
                                    inventory_only,
                                    max_notes,
                                    max_bytes,
                                )
                            })
                            .await
                            {
                                Ok(Ok(report)) => ui_out(&report),
                                Ok(Err(e)) => ui_out(&format!("  [vault error] {e}")),
                                Err(e) => ui_out(&format!("  [vault worker error] {e}")),
                            }
                        }
                        Err(e) => ui_out(&format!("  [vault error] {e}")),
                    }
                }
                ui::SparkCommand::Capabilities => {
                    ui_out(
                        &serde_json::to_string_pretty(&agent.capability_manifest())
                            .unwrap_or_else(|_| "{}".to_string()),
                    );
                }
                ui::SparkCommand::Tools(args) => {
                    let parts: Vec<&str> = args.splitn(3, char::is_whitespace).collect();
                    let sub = parts.first().copied().unwrap_or("").trim();
                    match sub {
                        "" | "list" => match tools_registry.list_manifests() {
                            Ok(items) if items.is_empty() => {
                                ui_out(&format!(
                                    "Custom tools ({})\n  built-in: {}\n  custom: (no custom tools registered yet — Spark can create tools via create_tool)",
                                    tools_dir.display(),
                                    agent.tool_names().join(", ")
                                ));
                            }
                            Ok(items) => {
                                let mut buf = format!(
                                    "Custom tools ({})\n  built-in: {}\n  custom:\n",
                                    tools_dir.display(),
                                    agent.tool_names().join(", ")
                                );
                                for (m, allowed) in items {
                                    let status = if allowed { "ALLOWED" } else { "PENDING" };
                                    buf.push_str(&format!(
                                        "  - {} v{} [{}] ({}: {}) — {}\n",
                                        m.name,
                                        m.version,
                                        status,
                                        m.runtime,
                                        m.entrypoint,
                                        m.description
                                    ));
                                }
                                ui_out(buf.trim_end());
                            }
                            Err(e) => ui_out(&format!("  [tools error] {e}")),
                        },
                        "inspect" => {
                            let name = parts.get(1).copied().unwrap_or("").trim();
                            if name.is_empty() {
                                ui_out("  Usage: /tools inspect <name>");
                            } else {
                                match tools_registry.load_manifest(name) {
                                    Ok(m) => {
                                        let allowed = match tools_registry.load_allowlist() {
                                            Ok(list) => list.is_allowed(&m.name),
                                            Err(e) => {
                                                ui_out(&format!("  [tools error] {e}"));
                                                continue;
                                            }
                                        };
                                        ui_out(&format!(
                                            "Tool manifest: {} [{}]\n{}",
                                            m.name,
                                            if allowed {
                                                "ALLOWED"
                                            } else {
                                                "NOT ALLOWLISTED"
                                            },
                                            serde_json::to_string_pretty(&m).unwrap_or_default()
                                        ));
                                    }
                                    Err(e) => ui_out(&format!("  [tools error] {e}")),
                                }
                            }
                        }
                        "allow" => {
                            let name = parts.get(1).copied().unwrap_or("").trim();
                            if name.is_empty() {
                                ui_out("  Usage: /tools allow <name>");
                            } else if let Ok(m) = tools_registry.load_manifest(name) {
                                let q = format!(
                                    "  Allowlist custom tool '{}' ({}: {})? [y/N]: ",
                                    m.name, m.runtime, m.entrypoint
                                );
                                if confirm_at_prompt(&q)? {
                                    match tools_registry.allow_tool(&m.name) {
                                        Ok(entry) => ui_out(&format!(
                                            "  Allowlisted custom tool '{}' (manifest_sha256={}, script_sha256={}, allow_network={}).",
                                            m.name,
                                            &entry.manifest_sha256[..12],
                                            &entry.script_sha256[..12],
                                            entry.allow_network
                                        )),
                                        Err(e) => ui_out(&format!("  [tools error] {e}")),
                                    }
                                } else {
                                    ui_out("  [allowlist grant cancelled]");
                                }
                            } else {
                                ui_out(&format!(
                                    "  [tools error] valid manifest not found for '{name}'"
                                ));
                            }
                        }
                        "revoke" => {
                            let name = parts.get(1).copied().unwrap_or("").trim();
                            if name.is_empty() {
                                ui_out("  Usage: /tools revoke <name>");
                            } else {
                                match tools_registry.revoke_tool(name) {
                                    Ok(true) => {
                                        ui_out(&format!("  Revoked '{name}' from allowlist."))
                                    }
                                    Ok(false) => {
                                        ui_out(&format!("  '{name}' was not on the allowlist."))
                                    }
                                    Err(e) => ui_out(&format!("  [tools error] {e}")),
                                }
                            }
                        }
                        "run" => {
                            let name = parts.get(1).copied().unwrap_or("").trim();
                            let tool_args = parts.get(2).copied().unwrap_or("").trim();
                            if name.is_empty() {
                                ui_out("  Usage: /tools run <name> [args]");
                            } else {
                                let q = format!(
                                    "  Execute allowlisted custom tool '{}' (args: '{}')? [y/N]: ",
                                    name, tool_args
                                );
                                if confirm_at_prompt(&q)? {
                                    match tools_registry
                                        .run_tool(name, tool_args, &canon_ws, true)
                                        .await
                                    {
                                        Ok(out) => {
                                            let mut buf = format!(
                                                "Tool run: {} | success={} | exit={:?} | {}ms | truncated={}",
                                                out.tool_name,
                                                out.success,
                                                out.exit_code,
                                                out.duration_ms,
                                                out.truncated
                                            );
                                            if let Some(reason) = out.failure_reason {
                                                buf.push_str(&format!("\n  failure: {reason}"));
                                            }
                                            if !out.stdout.trim().is_empty() {
                                                buf.push_str(&format!(
                                                    "\n{}",
                                                    out.stdout.trim_end()
                                                ));
                                            }
                                            if !out.stderr.trim().is_empty() {
                                                buf.push_str(&format!(
                                                    "\n{}",
                                                    out.stderr.trim_end()
                                                ));
                                            }
                                            ui_out(&buf);
                                        }
                                        Err(e) => ui_out(&format!("  [tools error] {e}")),
                                    }
                                } else {
                                    ui_out("  [custom tool execution cancelled]");
                                }
                            }
                        }
                        _ => {
                            ui_out("  Usage: /tools [list | inspect <name> | allow <name> | revoke <name> | run <name> [args]]");
                        }
                    }
                }
                ui::SparkCommand::Cancel => match controller.request_cancel() {
                    Ok(job_id) => ui_out(&format!("  Cancelling {job_id}...")),
                    Err(msg) => ui_out(&format!("  {msg}")),
                },
                ui::SparkCommand::Status => {
                    ui_out(&format!(
                        "  {}",
                        evr_engine::EvrUniversalEngine::fetch_footer_summary(&evr_cfg)
                    ));
                }
                ui::SparkCommand::Health => {
                    match evr_engine::EvrUniversalEngine::check_readiness(&evr_cfg) {
                        ui::ReadinessOutcome::Ready { model_count, .. } => {
                            ui_out(&format!(
                                "Health\n  status: connected\n  endpoint: {}\n  models: {model_count}",
                                evr_cfg.base_url
                            ));
                        }
                        ui::ReadinessOutcome::AuthError { endpoint } => {
                            ui_out(&ui::render_evr_auth_error(&endpoint));
                        }
                        ui::ReadinessOutcome::Unavailable { endpoint } => {
                            ui_out(&ui::render_evr_unavailable(&endpoint));
                        }
                    }
                }
                ui::SparkCommand::Usage => {
                    ui_out(&evr_engine::EvrUniversalEngine::fetch_usage_summary(
                        &evr_cfg,
                    ));
                }
                ui::SparkCommand::Config => {
                    ui_out(&format!(
                        "Config\n  endpoint: {}\n  model: {}\n  workspace: {}\n  export_dir: {}\n  tools_dir: {}\n  session_dir: {}\n  history_file: {}\n  os_sandbox: {}\n  debug_mode: {}",
                        evr_cfg.base_url,
                        evr_cfg.model,
                        canon_ws.display(),
                        export_dir.display(),
                        tools_dir.display(),
                        session_dir.display(),
                        history_path.display(),
                        use_os_sandbox,
                        debug_mode
                    ));
                }
                ui::SparkCommand::Rules => {
                    ui_out(&format!("  [RuleCore] {}", agent.rule_core.summary()));
                }
                ui::SparkCommand::Router(args) => {
                    let arg = args.trim();
                    let Ok(mut router) = agent.static_router.lock() else {
                        ui_out("  [router error] static router mutex poisoned");
                        continue;
                    };
                    if arg.is_empty() || arg == "list" || arg == "stats" {
                        ui_out(&router.format_summary());
                    } else if let Some(test_q) = arg.strip_prefix("test ") {
                        match router.evaluate(test_q) {
                            Some(hit) => ui_out(&ui::render_static_router_reply(
                                &hit.rule_id,
                                hit.estimated_tokens_saved,
                                &hit.response,
                            )),
                            None => ui_out("  [router] no static rule matched — would escalate to LLM."),
                        }
                    } else if let Some(id) = arg.strip_prefix("rm ") {
                        match router.remove_rule(id.trim()) {
                            Ok(true) => ui_out(&format!("  Removed static rule '{}'.", id.trim())),
                            Ok(false) => ui_out(&format!("  Static rule '{}' not found.", id.trim())),
                            Err(e) => ui_out(&format!("  [router error] {e}")),
                        }
                    } else if let Some(spec) = arg.strip_prefix("add ") {
                        let parts: Vec<&str> = spec.split("=>").map(str::trim).collect();
                        if parts.len() != 3 {
                            ui_out("  Usage: /router add <id> => <pattern> => <response>");
                        } else {
                            let res = router.add_rule(
                                parts[0].to_string(),
                                static_router::MatchKind::Exact,
                                vec![parts[1].to_string()],
                                parts[2].to_string(),
                                vec![],
                                70,
                            );
                            match res {
                                Ok(()) => ui_out(&format!(
                                    "  Saved static rule '{}' to {}",
                                    parts[0],
                                    static_router::STATIC_RULES_REL_PATH
                                )),
                                Err(e) => ui_out(&format!("  [router error] {e}")),
                            }
                        }
                    } else {
                        ui_out("  Usage: /router [list | stats | test <prompt> | add <id> => <pattern> => <response> | rm <id>]");
                    }
                }
                ui::SparkCommand::Skills(_) => {
                    ui_out(&agent.skill_registry.format_summary());
                }
                ui::SparkCommand::Context => {
                    ui_out(&agent.context_detailed_status());
                }
                ui::SparkCommand::Probe => {
                    ui_out(&format!(
                        "  [server] {}",
                        evr_engine::EvrUniversalEngine::probe_server(&evr_cfg)
                    ));
                }
                ui::SparkCommand::Observe => {
                    ui_out(&format!(
                        "  local observations: {}",
                        if std::env::var("SPARK_OBSERVE").as_deref() == Ok("1") {
                            "ON (.spark/observations.jsonl, capped at 256 KB)"
                        } else {
                            "OFF (set SPARK_OBSERVE=1 for this run)"
                        }
                    ));
                }
                ui::SparkCommand::Trace => {
                    ui_out(&format!(
                        "  trace_id: {}\n  replay:   {}/v1/telemetry/traces/{}",
                        evr_cfg.trace_id,
                        evr_cfg.base_url.trim_end_matches('/'),
                        evr_cfg.trace_id
                    ));
                }
                ui::SparkCommand::Models => {
                    match evr_engine::EvrUniversalEngine::list_model_entries(&evr_cfg) {
                        Ok(models) => {
                            let mut buf = String::new();
                            for m in models {
                                let mark = if m.id == evr_cfg.model { "▸" } else { " " };
                                let tag = if m.owned_by.is_empty() {
                                    String::new()
                                } else {
                                    format!(" [{}]", m.owned_by)
                                };
                                buf.push_str(&format!("  {mark} {}{tag}\n", m.id));
                            }
                            ui_out(buf.trim_end());
                        }
                        Err(_) => ui_out(&ui::render_evr_unavailable(&evr_cfg.base_url)),
                    }
                }
                ui::SparkCommand::Model(target) => {
                    match evr_engine::EvrUniversalEngine::list_model_entries(&evr_cfg) {
                        Ok(entries) => {
                            let (decision, switch_res) = apply_verified_model_switch(
                                &target,
                                &entries,
                                &mut evr_cfg,
                                &shared_model,
                                |next_cfg| {
                                    build_agent_for_config(
                                        next_cfg,
                                        &sandbox,
                                        &canon_ws,
                                        use_os_sandbox,
                                    )
                                },
                            );
                            ui_out(&ui::render_model_switch_decision(&decision));
                            match switch_res {
                                Ok(Some((mut new_agent, new_worker))) => {
                                    new_agent.set_viewport(Some(viewport.clone()));
                                    agent = new_agent;
                                    _worker = new_worker;
                                    if let Ok(mut vp) = viewport.lock() {
                                        let mut snap = vp.snapshot().clone();
                                        snap.model = evr_cfg.model.clone();
                                        vp.update_snapshot(snap);
                                    }
                                }
                                Ok(None) => {}
                                Err(e) => ui_out(&format!("  Model switch failed: {e}")),
                            }
                        }
                        Err(_) => ui_out(&ui::render_evr_unavailable(&evr_cfg.base_url)),
                    }
                }
                ui::SparkCommand::Unknown(bad) => {
                    ui_out(&format!(
                        "  Unknown command '{bad}'. Type /help for available commands."
                    ));
                }
            }
            continue;
        }

        if let Ok(mut router) = agent.static_router.lock() {
            if let Some(hit) = router.evaluate(trimmed) {
                ui_event(&format!(
                    "0-llm router hit: {} (~{}t saved)",
                    hit.rule_id, hit.estimated_tokens_saved
                ));
                ui_out(&ui::render_static_router_reply(
                    &hit.rule_id,
                    hit.estimated_tokens_saved,
                    &hit.response,
                ));
                let _ = session_store.append(session_store::SessionRecord {
                    timestamp: session_store::now_iso_utc(),
                    session_id: evr_cfg.session_id.clone(),
                    job_id: None,
                    role: "assistant".to_string(),
                    content: hit.response,
                    model: "static-router".to_string(),
                    trace_id: evr_cfg.trace_id.clone(),
                    finish_reason: Some(format!("static_rule:{}", hit.rule_id)),
                    prompt_tokens: Some(0),
                    completion_tokens: Some(0),
                    tools: Vec::new(),
                });
                continue;
            }
        }

        let (job_id, cancel) = match controller.try_begin_job() {
            Ok(pair) => pair,
            Err(msg) => {
                ui_out(&format!("  {msg}"));
                continue;
            }
        };
        if let Ok(mut guard) = shared_state.lock() {
            *guard = controller.state().label();
        }
        if let Ok(mut vp) = viewport.lock() {
            let mut snap = vp.snapshot().clone();
            snap.state_label = controller.state().label();
            vp.set_transient_event(format!("running {job_id} — press Ctrl-C to cancel"));
            vp.update_snapshot(snap);
            vp.redraw_all();
        }

        let _ = session_store.append(session_store::SessionRecord {
            timestamp: session_store::now_iso_utc(),
            session_id: evr_cfg.session_id.clone(),
            job_id: Some(job_id.clone()),
            role: "user".to_string(),
            content: trimmed.to_string(),
            model: evr_cfg.model.clone(),
            trace_id: evr_cfg.trace_id.clone(),
            finish_reason: None,
            prompt_tokens: None,
            completion_tokens: None,
            tools: Vec::new(),
        });

        task_counter += 1;
        evr_cfg.task_id = format!("{}_t{}", evr_cfg.session_id, task_counter);
        agent.update_task_config(evr_cfg.clone());
        let active_task_id = evr_cfg.task_id.clone();
        evr_engine::EvrUniversalEngine::publish_event(
            &evr_cfg,
            "task.started",
            "spark_repl_task",
            "started",
            None,
            0.0,
            serde_json::json!({"workspace": canon_ws.display().to_string(), "job_id": job_id}),
        );

        let mut session = match agent.continue_turn(trimmed, cancel).await {
            Ok(s) => s,
            Err(e) => {
                controller.mark_failed(&job_id, e.to_string());
                controller.return_to_idle();
                if let Ok(mut guard) = shared_state.lock() {
                    *guard = controller.state().label();
                }
                if let Ok(mut vp) = viewport.lock() {
                    let mut snap = vp.snapshot().clone();
                    snap.state_label = "IDLE".to_string();
                    vp.update_snapshot(snap);
                }
                ui_out(&format!("  [error] {e}"));
                continue;
            }
        };

        let mut outcome = run_with_interrupt(
            session.run_until_yield(10),
            wait_for_sigint(&mut sigint_stream),
            &mut controller,
            &shared_state,
        )
        .await;
        while let Ok(AgentOutcome::NeedsClarification(q)) = outcome {
            ui_out(&format!("\n[spark asks]: {q}"));
            let vp_ans_row = viewport.clone();
            let ans_res = line_editor::read_line_with_viewport(
                "  answer» ",
                10,
                move || vp_ans_row.lock().ok().and_then(|g| g.input_row()),
                &history,
                |_| {},
            )?;
            match ans_res {
                line_editor::ReadOutcome::Line(ans) => {
                    outcome = run_with_interrupt(
                        session.resume(ans.trim(), 10),
                        wait_for_sigint(&mut sigint_stream),
                        &mut controller,
                        &shared_state,
                    )
                    .await;
                }
                line_editor::ReadOutcome::Interrupted | line_editor::ReadOutcome::Eof => {
                    outcome = Ok(AgentOutcome::Cancelled);
                    break;
                }
            }
        }

        let prompt_tokens = session.last_prompt_tokens();
        let completion_tokens = session.last_completion_tokens();
        let finish_reason = session.last_finish_reason().map(str::to_string);
        let recorded_tools = session.recorded_tools().to_vec();

        match outcome {
            Ok(AgentOutcome::Success(ans)) => {
                evr_engine::EvrUniversalEngine::publish_event(
                    &evr_cfg,
                    "task.completed",
                    "spark_repl_task",
                    "success",
                    None,
                    0.0,
                    serde_json::json!({"verified": session.verified(), "job_id": job_id}),
                );
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    true,
                    session.verified(),
                    session.verifier_name(),
                );
                controller.mark_done(&job_id);
                let clean_ans = ui::render_final_answer(&ans, &evr_cfg.trace_id, false);
                agent.record_context_turn("user", trimmed, Some(&active_task_id), &[]);
                agent.record_context_turn(
                    "assistant",
                    &clean_ans,
                    Some(&active_task_id),
                    &recorded_tools,
                );
                let _ = session_store.append(session_store::SessionRecord {
                    timestamp: session_store::now_iso_utc(),
                    session_id: evr_cfg.session_id.clone(),
                    job_id: Some(job_id.clone()),
                    role: "assistant".to_string(),
                    content: clean_ans,
                    model: evr_cfg.model.clone(),
                    trace_id: evr_cfg.trace_id.clone(),
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    tools: recorded_tools,
                });
                ui_event(&format!("{job_id} completed"));
                ui_out(&format_spark_response(&ans, &evr_cfg.trace_id, debug_mode));
            }
            Ok(AgentOutcome::Cancelled) => {
                controller.mark_failed(&job_id, "cancelled");
                let _ = session_store.append(session_store::SessionRecord {
                    timestamp: session_store::now_iso_utc(),
                    session_id: evr_cfg.session_id.clone(),
                    job_id: Some(job_id.clone()),
                    role: "assistant".to_string(),
                    content: "[Cancelled]".to_string(),
                    model: evr_cfg.model.clone(),
                    trace_id: evr_cfg.trace_id.clone(),
                    finish_reason: Some("cancelled".to_string()),
                    prompt_tokens,
                    completion_tokens,
                    tools: recorded_tools,
                });
                ui_event(&format!("{job_id} cancelled by operator"));
                ui_out(&format!("\n[Cancelled · {job_id}]"));
            }
            Ok(AgentOutcome::NeedsClarification(q)) => {
                controller.mark_done(&job_id);
                ui_out(&format!("\n[Clarification]: {q}"));
            }
            Err(e) => {
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    false,
                    session.verified(),
                    session.verifier_name(),
                );
                controller.mark_failed(&job_id, e.to_string());
                ui_event(&format!("{job_id} failed"));
                ui_out(&format!("\n[Failed · {job_id}] {e}"));
            }
        }
        drop(session);
        controller.return_to_idle();
        if let Ok(mut guard) = shared_state.lock() {
            *guard = controller.state().label();
        }
        if let Ok(mut vp) = viewport.lock() {
            let mut snap = vp.snapshot().clone();
            snap.state_label = "IDLE".to_string();
            vp.update_snapshot(snap);
        }
    }
    rail_stop.store(true, Ordering::Relaxed);
    line_editor::restore_terminal_state();
    Ok(())
}

// ==========================================
// 9. Comprehensive Contract Test Suite
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;

    static OBSIDIAN_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[tokio::test]
    async fn test_evr_tool_call_executes_readonly_vault_and_reports_capability() -> Result<()> {
        let _env_guard = OBSIDIAN_ENV_LOCK.lock().unwrap();
        let ws = tempfile::tempdir()?;
        let vault = ws.path().join("vault");
        std::fs::create_dir_all(&vault)?;
        std::fs::write(vault.join("README.md"), "# Spark vault\n")?;
        let previous_root = std::env::var(vault_batch::OBSIDIAN_CAPABILITY_ROOT_ENV).ok();
        std::env::set_var(
            vault_batch::OBSIDIAN_CAPABILITY_ROOT_ENV,
            vault.to_string_lossy().as_ref(),
        );

        let scripted = vec![
            GenerationResult {
                text: r#"{"action":"call_tool","payload":{"name":"obsidian_vault_readonly","arguments":{"vault_path":".","inventory_only":true}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action":"final_answer","payload":"Vault inventory completed."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 10,
            },
        ];
        let (handle, _) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.n_ctx = 4096;
        cfg.max_tokens = 512;
        agent.set_telemetry_config(cfg, ws.path().canonicalize()?);
        agent.register_tool(Box::new(vault_batch::ObsidianVaultReadOnlyTool::new(
            agent.evr_cfg.clone().unwrap(),
            ws.path().canonicalize()?,
        )));

        let manifest = agent.capability_manifest();
        assert_eq!(manifest["schema"], "spark-capabilities-v1");
        assert_eq!(
            manifest["capabilities"][vault_batch::OBSIDIAN_CAPABILITY_NAME]["configured"],
            true
        );

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Inspect my Obsidian vault", cancel).await?;
        let outcome = session.run_until_yield(3).await?;
        assert_eq!(
            outcome,
            AgentOutcome::Success("Vault inventory completed.".into())
        );
        assert_eq!(session.recorded_tools().len(), 1);
        assert_eq!(session.recorded_tools()[0].tool, "obsidian_vault_readonly");
        assert!(session.recorded_tools()[0].result.contains("ok"));

        match previous_root {
            Some(value) => std::env::set_var(vault_batch::OBSIDIAN_CAPABILITY_ROOT_ENV, value),
            None => std::env::remove_var(vault_batch::OBSIDIAN_CAPABILITY_ROOT_ENV),
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_ask_user_resume_continuity() -> Result<()> {
        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "ask_user", "payload": "What is the key?"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 15,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "Authenticated"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 20,
                generated_tokens: 10,
            },
        ];

        let engine = MockInferenceEngine::new(4096, scripted);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Authenticate", cancel).await?;

        let outcome1 = session.run_until_yield(3).await?;
        assert_eq!(
            outcome1,
            AgentOutcome::NeedsClarification("What is the key?".into())
        );

        let outcome2 = session.resume("Key123", 3).await?;
        assert_eq!(outcome2, AgentOutcome::Success("Authenticated".into()));

        Ok(())
    }

    #[tokio::test]
    async fn test_session_lease_contention() -> Result<()> {
        let engine = MockInferenceEngine::new(4096, vec![]);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel1 = Arc::new(AtomicBool::new(false));
        let cancel2 = Arc::new(AtomicBool::new(false));

        let _session1 = agent.start("Session 1", cancel1).await?;
        let session2_result = agent.start("Session 2", cancel2).await;

        assert!(
            session2_result.is_err(),
            "Contending session was allowed without lease"
        );
        assert!(session2_result
            .err()
            .unwrap()
            .to_string()
            .contains("contention"));

        Ok(())
    }

    #[tokio::test]
    async fn test_caller_cancellation_interruption() -> Result<()> {
        let scripted = vec![GenerationResult {
            text: "".into(),
            stop_reason: StopReason::Cancelled,
            prompt_tokens: 0,
            generated_tokens: 0,
        }];

        let engine = MockInferenceEngine::new(4096, scripted);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel = Arc::new(AtomicBool::new(true));
        let mut session = agent.start("Cancel me", cancel).await?;

        let outcome = session.run_until_yield(3).await?;
        assert_eq!(outcome, AgentOutcome::Cancelled);

        Ok(())
    }

    #[test]
    fn test_deny_unknown_fields_rejection() {
        let extra_field_json =
            r#"{"action": "final_answer", "payload": "done", "injected": "exploit"}"#;
        let res = parse_agent_decision(extra_field_json);
        assert!(res.is_err(), "Unknown fields must be rejected");
    }

    #[test]
    fn test_cache_drift_oracle_congruence_and_drift_detection() -> Result<()> {
        let oracle = CacheDriftOracle::new(1e-5);
        oracle.assert_logits_congruent(1, &[0.1, -0.5, 2.0], &[0.1, -0.500001, 2.0])?;
        assert!(oracle
            .assert_logits_congruent(2, &[0.1, -0.5], &[0.1, -0.4])
            .is_err());
        Ok(())
    }

    #[test]
    fn test_sandbox_descriptor_read_symlink_rejection() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let outside_dir = tempfile::tempdir()?;
        let target_outside = outside_dir.path().join("secret.txt");
        std::fs::write(&target_outside, "leak")?;

        let symlink_path = temp_dir.path().join("link.txt");
        std::os::unix::fs::symlink(&target_outside, &symlink_path)?;

        let sandbox = PathSandbox::new(temp_dir.path())?;
        let res = sandbox.open_read("link.txt");

        assert!(res.is_err(), "Reading via symlink must fail");
        Ok(())
    }

    #[test]
    fn test_sandbox_descriptor_write_symlink_rejection() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let outside_dir = tempfile::tempdir()?;
        let target_outside = outside_dir.path().join("overwrite_target.txt");
        std::fs::write(&target_outside, "vital")?;

        let symlink_path = temp_dir.path().join("evil_write.txt");
        std::os::unix::fs::symlink(&target_outside, &symlink_path)?;

        let sandbox = PathSandbox::new(temp_dir.path())?;
        let res = sandbox.open_write("evil_write.txt");

        assert!(res.is_err(), "Writing through symlink must fail");
        Ok(())
    }

    #[test]
    fn test_sandbox_prohibits_absolute_paths() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let sandbox = PathSandbox::new(temp_dir.path())?;

        assert!(sandbox.open_read("/etc/passwd").is_err());
        assert!(sandbox.open_write("/tmp/foo.txt").is_err());
        Ok(())
    }

    #[test]
    fn test_sha256_nist_vectors_and_hex32_trace_id() {
        assert_eq!(
            sandbox_cmd::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sandbox_cmd::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let tid = sandbox_cmd::generate_trace_id_hex32();
        assert_eq!(tid.len(), 32);
        assert!(tid
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn test_authorize_command_policy() -> Result<()> {
        let ws = tempfile::tempdir()?;
        // Shell & network tools must be blocked
        assert!(
            !sandbox_cmd::authorize_command(
                &["sh".into(), "-c".into(), "echo hi".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(
                &["curl".into(), "http://127.0.0.1:8080".into()],
                ws.path()
            )
            .allowed
        );
        // Destructive git subcommands & -c must be blocked
        assert!(
            !sandbox_cmd::authorize_command(
                &["git".into(), "reset".into(), "--hard".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(
                &[
                    "git".into(),
                    "-c".into(),
                    "core.sshCommand=x".into(),
                    "status".into()
                ],
                ws.path()
            )
            .allowed
        );
        assert!(!sandbox_cmd::authorize_command(&["git".into(), "push".into()], ws.path()).allowed);
        assert!(
            !sandbox_cmd::authorize_command(
                &["python3".into(), "-c".into(), "print(1)".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(
                &["rg".into(), "--pre".into(), "cat".into(), "foo".into()],
                ws.path()
            )
            .allowed
        );
        // Read-only git and unittest verifier must be allowed
        let git_ok = sandbox_cmd::authorize_command(&["git".into(), "status".into()], ws.path());
        assert!(git_ok.allowed && !git_ok.verifier_role);
        let ut_ok = sandbox_cmd::authorize_command(
            &[
                "python3".into(),
                "-m".into(),
                "unittest".into(),
                "test_a.py".into(),
            ],
            ws.path(),
        );
        assert!(ut_ok.allowed && ut_ok.verifier_role && ut_ok.tool_class == "verifier");
        // Read-only brew subcommands are allowed; mutating/unsafe ones are blocked
        let brew_list = sandbox_cmd::authorize_command(&["brew".into(), "list".into()], ws.path());
        assert!(
            brew_list.allowed
                && !brew_list.verifier_role
                && brew_list.tool_class == "diagnostic_readonly"
        );
        assert!(
            sandbox_cmd::authorize_command(
                &["brew".into(), "info".into(), "ripgrep".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            sandbox_cmd::authorize_command(&["brew".into(), "leaves".into()], ws.path()).allowed
        );
        assert!(
            sandbox_cmd::authorize_command(&["brew".into(), "--version".into()], ws.path()).allowed
        );
        assert!(!sandbox_cmd::authorize_command(&["brew".into()], ws.path()).allowed);
        assert!(
            !sandbox_cmd::authorize_command(
                &["brew".into(), "install".into(), "jq".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(
                &["brew".into(), "uninstall".into(), "jq".into()],
                ws.path()
            )
            .allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(&["brew".into(), "upgrade".into()], ws.path()).allowed
        );
        assert!(
            !sandbox_cmd::authorize_command(
                &["brew".into(), "info".into(), "--eval-all".into()],
                ws.path()
            )
            .allowed
        );
        Ok(())
    }

    #[test]
    fn test_read_denylist_blocks_secrets() {
        assert!(sandbox_cmd::is_read_denied(".env"));
        assert!(sandbox_cmd::is_read_denied("sub/.env.local"));
        assert!(sandbox_cmd::is_read_denied("certs/server.pem"));
        assert!(sandbox_cmd::is_read_denied("keys/id.key"));
        assert!(sandbox_cmd::is_read_denied(".ssh/id_ed25519"));
        assert!(!sandbox_cmd::is_read_denied("src/main.rs"));
    }

    #[tokio::test]
    async fn test_edit_file_unique_match_and_run_command_metadata() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let fpath = canon_ws.join("sample.py");
        std::fs::write(&fpath, "def add(a, b):\n    return a - b\n")?;

        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
        let editor = sandbox_cmd::ScopedEditFile::new(sandbox.clone(), canon_ws.clone());
        let res = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "return a - b",
                "new_string": "return a + b"
            }))
            .await?;
        assert!(res.contains("Atomically patched"));
        assert!(std::fs::read_to_string(&fpath)?.contains("return a + b"));

        // Run python3 -m py_compile sample.py (use_os_sandbox=false for nested-Seatbelt CI safety)
        let meta = sandbox_cmd::execute_confined_command(
            &[
                "python3".into(),
                "-m".into(),
                "py_compile".into(),
                "sample.py".into(),
            ],
            &canon_ws,
            10,
            false,
        )
        .await?;
        assert_eq!(meta.exit_code, Some(0));
        assert_eq!(meta.termination_reason, "exit");
        assert!(meta.verifier_role);
        assert_eq!(meta.success, Some(true));
        let j = meta.to_completed_metadata();
        assert!(
            j.get("stdout").is_none() && j.get("stderr").is_none() && j.get("output").is_none()
        );
        assert_eq!(j["exit_code"], 0);

        // Stale expected_sha256 must be rejected
        let stale = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "return a + b",
                "new_string": "return a * b",
                "expected_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }))
            .await;
        assert!(stale.is_err(), "stale expected_sha256 must fail");

        // Ambiguous match must be rejected
        std::fs::write(&fpath, "x = 1\nx = 1\n")?;
        let ambig = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "x = 1",
                "new_string": "x = 2"
            }))
            .await;
        assert!(ambig.is_err(), "ambiguous old_string must fail");

        // Non-existent new file artifact_refs canonicalizes parent + leaf
        let new_ref = sandbox_cmd::canonicalize_artifact_ref(&canon_ws, "./new_mod.py");
        assert_eq!(new_ref, "new_mod.py");
        Ok(())
    }

    #[tokio::test]
    async fn test_run_command_timeout_kills_process_group_promptly() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sleeper = canon_ws.join("sleep_child.py");
        std::fs::write(
            &sleeper,
            "import subprocess, time\nsubprocess.Popen(['sleep', '30'])\ntime.sleep(30)\n",
        )?;
        let started = std::time::Instant::now();
        let meta = sandbox_cmd::execute_confined_command(
            &["python3".into(), "sleep_child.py".into()],
            &canon_ws,
            1,
            false,
        )
        .await?;
        assert!(meta.timed_out);
        assert_eq!(meta.termination_reason, "timeout");
        assert_eq!(meta.exit_code, None);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "process-group killpg should return promptly, took {:?}",
            started.elapsed()
        );
        Ok(())
    }

    #[test]
    fn test_uai_math_vectors_parity_rust() -> Result<()> {
        let fixture_path = std::env::var("SPARK_UAI_MATH_VECTORS_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests")
                    .join("fixtures")
                    .join("uai_math_vectors.json")
            });
        let raw = std::fs::read_to_string(&fixture_path)?;
        let vec: serde_json::Value = serde_json::from_str(&raw)?;

        // 1. SplitMix64 exact u64 parity
        fn splitmix64_next(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        let mut s0: u64 = 0;
        for item in vec["splitmix64"]["seed_0_u64"].as_array().unwrap() {
            assert_eq!(splitmix64_next(&mut s0), item.as_u64().unwrap());
        }
        let mut s7: u64 = 7;
        for item in vec["splitmix64"]["seed_7_u64"].as_array().unwrap() {
            assert_eq!(splitmix64_next(&mut s7), item.as_u64().unwrap());
        }

        // 2. Canonical subseed parity using pure-Rust FIPS 180-4 SHA-256
        for ss in vec["splitmix64"]["subseeds"].as_array().unwrap() {
            let master = ss["master"].as_u64().unwrap();
            let domain = ss["domain"].as_str().unwrap();
            let index = ss["index"].as_i64().unwrap();
            let canon = serde_json::to_string(&serde_json::json!([master, domain, index]))?;
            let hex = sandbox_cmd::sha256_hex(canon.as_bytes());
            let mut bytes = [0u8; 8];
            for i in 0..8 {
                bytes[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)?;
            }
            assert_eq!(u64::from_le_bytes(bytes), ss["u64"].as_u64().unwrap());
        }

        // 3. Outcome ID parity
        for oc in vec["outcome_id"].as_array().unwrap() {
            let canon = serde_json::to_string(&serde_json::json!([
                oc["trace_id"].as_str().unwrap(),
                oc["task_id"].as_str().unwrap(),
                oc["attempt_id"].as_i64().unwrap(),
            ]))?;
            let hex = sandbox_cmd::sha256_hex(canon.as_bytes());
            assert_eq!(&hex[..32], oc["outcome_id"].as_str().unwrap());
        }

        // 4. Exact Transformer params + GQA KV bytes
        for tp in vec["transformer_params"].as_array().unwrap() {
            let d = tp["d"].as_i64().unwrap();
            let l = tp["L"].as_i64().unwrap();
            let h = tp["h"].as_i64().unwrap();
            let n_kv = tp["n_kv"].as_i64().unwrap();
            let d_ff = tp["d_ff"].as_i64().unwrap();
            let v = tp["V"].as_i64().unwrap();
            let tied = tp["tied"].as_bool().unwrap();
            let d_head = d / h;
            let per_layer =
                d * h * d_head + 2 * d * n_kv * d_head + h * d_head * d + 3 * d * d_ff + 2 * d;
            let total = (if tied { v * d } else { 2 * v * d }) + l * per_layer + d;
            assert_eq!(total, tp["params"].as_i64().unwrap());
        }
        Ok(())
    }

    #[test]
    fn test_stream_schema_guard_and_l0_memory() -> Result<()> {
        // 1. Mid-stream schema guard catches prose drift & wrong JSON schema, allows valid JSON
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                "Sure! Let me explain in a long paragraph without any JSON object at all."
            ),
            Some("prose_without_json_object")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"unrelated_key": "value that is definitely longer than sixty-four bytes with no action"}"#
            ),
            Some("invalid_json_schema")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"action": "call_tool", "payload": {"name": "read_file", "arguments": {"path": "Cargo.toml"}}}"#
            ),
            None
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                "```json\n{\"action\": \"final_answer\", \"payload\": \"done\"}\n```"
            ),
            None
        );

        // 2. L0 .spark/memory.md loads regular files, caps length, and rejects symlinks
        let td = tempfile::tempdir()?;
        let spark_dir = td.path().join(".spark");
        std::fs::create_dir_all(&spark_dir)?;
        std::fs::write(
            spark_dir.join("memory.md"),
            "Always run cargo test before finishing.",
        )?;
        assert_eq!(
            load_project_l0_memory(td.path()).as_deref(),
            Some("Always run cargo test before finishing.")
        );

        let td2 = tempfile::tempdir()?;
        let outside = td2.path().join("secret.md");
        std::fs::write(&outside, "secret")?;
        let spark_dir2 = td2.path().join(".spark");
        std::fs::create_dir_all(&spark_dir2)?;
        std::os::unix::fs::symlink(&outside, spark_dir2.join("memory.md"))?;
        assert_eq!(load_project_l0_memory(td2.path()), None);
        Ok(())
    }

    #[tokio::test]
    async fn test_schema_guard_abort_recovers_on_next_step() -> Result<()> {
        let scripted = vec![
            GenerationResult {
                text: "Sure! Let me write an essay instead of JSON...".into(),
                stop_reason: StopReason::SchemaGuardAbort,
                prompt_tokens: 40,
                generated_tokens: 12,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "recovered cleanly"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 55,
                generated_tokens: 14,
            },
        ];
        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(2048, scripted))?;
        let agent = LocalSparkAgent::new(handle);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("test recovery", cancel).await?;
        let outcome = session.run_until_yield(4).await?;
        match outcome {
            AgentOutcome::Success(ans) => assert_eq!(ans, "recovered cleanly"),
            other => panic!("expected Success after SchemaGuardAbort recovery, got {other:?}"),
        }
        assert_eq!(
            session.verified(),
            None,
            "unverified session must stay None, never coerced"
        );
        Ok(())
    }

    #[test]
    fn test_stream_schema_guard_closed_schema_and_action_variant() {
        assert_eq!(
            evr_engine::check_stream_schema_guard(r#"{"action": "think", "payload": "hmm"}"#),
            Some("invalid_action_variant")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"action": "final_answer", "payload": "done", "extra": true}"#
            ),
            Some("closed_schema_violation")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"action": "ask_user", "payload": "Clarify?"}"#
            ),
            None
        );
    }

    #[test]
    fn test_outcome_payload_preserves_null_verified_and_trace_id() {
        let cfg = evr_engine::EvrUniversalConfig::default();
        let unverified =
            evr_engine::EvrUniversalEngine::build_outcome_payload(&cfg, true, None, None);
        assert_eq!(unverified["trace_id"], cfg.trace_id);
        assert_eq!(unverified["success"], true);
        assert!(
            unverified["verified"].is_null(),
            "unverified must be JSON null, never coerced"
        );
        assert!(unverified.get("verifier").is_none());

        let verified_ok = evr_engine::EvrUniversalEngine::build_outcome_payload(
            &cfg,
            true,
            Some(true),
            Some("python3 -m unittest"),
        );
        assert_eq!(verified_ok["verified"], true);
        assert_eq!(verified_ok["verifier"], "python3 -m unittest");

        let verified_fail = evr_engine::EvrUniversalEngine::build_outcome_payload(
            &cfg,
            false,
            Some(false),
            Some("cargo test"),
        );
        assert_eq!(verified_fail["verified"], false);
        assert_eq!(verified_fail["verifier"], "cargo test");
    }

    #[test]
    fn test_seatbelt_profile_iso_001_hardening() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let profile = sandbox_cmd::build_seatbelt_profile(ws.path());
        assert!(profile.contains(r#"(param "JOB_TMPDIR")"#));
        assert!(profile.contains("(allow file-read-metadata)"));
        assert!(profile.contains(r#"(subpath "/System/Cryptexes")"#));
        assert!(profile.contains(r#"(literal "/dev/null")"#));
        assert!(profile.contains(r#"(literal "/dev/urandom")"#));
        assert!(
            !profile.contains("/private/var/folders"),
            "Seatbelt profile must not contain global /private/var/folders wildcard"
        );
        assert!(
            !profile.contains(r#"(subpath "/tmp")"#)
                && !profile.contains(r#"(subpath "/private/tmp")"#),
            "Seatbelt profile must scope temp writes to JOB_TMPDIR only"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_env_scrubbing_env_001_deterministic_allowlist() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let allowlist = sandbox_cmd::confined_env_allowlist(tmp.path());
        let keys: Vec<&str> = allowlist.iter().map(|(k, _)| *k).collect();
        assert_eq!(
            keys,
            vec![
                "PATH",
                "TMPDIR",
                "PYTHONNOUSERSITE",
                "PYTHONSAFEPATH",
                "PYTHONDONTWRITEBYTECODE",
            ]
        );

        // Verify live subprocess sees ONLY scrubbed allowlist and never inherits parent secrets.
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let script = canon_ws.join("check_env.py");
        std::fs::write(
            &script,
            "import json, os\nprint(json.dumps(dict(os.environ), sort_keys=True))\n",
        )?;
        std::env::set_var("SPARK_ENV_SCRUB_CANARY", "must_not_leak");
        let meta = sandbox_cmd::execute_confined_command(
            &["python3".into(), "check_env.py".into()],
            &canon_ws,
            10,
            false,
        )
        .await?;
        std::env::remove_var("SPARK_ENV_SCRUB_CANARY");

        assert_eq!(meta.exit_code, Some(0));
        let json_line = meta
            .captured_output_for_model
            .lines()
            .find(|l| l.starts_with('{'))
            .expect("expected JSON env dump line");
        let env_map: serde_json::Value = serde_json::from_str(json_line)?;
        assert!(
            env_map.get("SPARK_ENV_SCRUB_CANARY").is_none(),
            "parent secret env var leaked into confined command"
        );
        assert_eq!(env_map["PYTHONNOUSERSITE"], "1");
        assert_eq!(env_map["PYTHONSAFEPATH"], "1");
        assert_eq!(env_map["PYTHONDONTWRITEBYTECODE"], "1");
        assert!(env_map["TMPDIR"]
            .as_str()
            .unwrap_or("")
            .contains("spark_job_"));
        Ok(())
    }

    #[tokio::test]
    async fn test_layer1_multiturn_continuity_and_sliding_history() -> Result<()> {
        // 1. continue_turn preserves conversation across REPL prompts without calling reset()
        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "turn 1 ok"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 10,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "turn 2 ok"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 55,
                generated_tokens: 10,
            },
        ];
        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let agent = LocalSparkAgent::new(handle);
        let cancel = Arc::new(AtomicBool::new(false));

        let mut s1 = agent
            .continue_turn("First REPL prompt", cancel.clone())
            .await?;
        assert_eq!(
            s1.run_until_yield(2).await?,
            AgentOutcome::Success("turn 1 ok".into())
        );
        drop(s1);

        // If continue_turn had called reset(), MockInferenceEngine would rewind current_step to 0
        // and return "turn 1 ok" again instead of advancing to "turn 2 ok".
        let mut s2 = agent.continue_turn("Second REPL prompt", cancel).await?;
        assert_eq!(
            s2.run_until_yield(2).await?,
            AgentOutcome::Success("turn 2 ok".into())
        );

        // 2. EvrUniversalEngine sliding history keeps index 0 (system + L0) byte-identical under ceiling
        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.max_history_chars = 160;
        cfg.max_history_turns = 4;
        let mut engine = evr_engine::EvrUniversalEngine::new(cfg);
        let sys_l0 = "SYSTEM_PREFIX_L0_MEMORY";
        engine.append_delta_messages(&format!(
            "<|im_start|>system\n{sys_l0}<|im_end|>\n<|im_start|>user\nfirst_old_turn_padding_aaaaaaaaaaaaaaaaaaaaaaaaaa<|im_end|>\n"
        ));
        engine.append_delta_messages(
            "<|im_start|>assistant\nold_reply_bbbbbbbbbbbbbbbbbbbbbbbbbb<|im_end|>\n",
        );
        engine.append_delta_messages(
            "<|im_start|>user\nsecond_turn_cccccccccccccccccccccccccc<|im_end|>\n",
        );
        engine.append_delta_messages(
            "<|im_start|>user\nlatest_turn_dddddddddddddddddddddddddd<|im_end|>\n",
        );
        let snap = engine.history_snapshot();
        assert_eq!(snap[0], ("system".to_string(), sys_l0.to_string()));
        let total_chars: usize = snap.iter().map(|(_, c)| c.len()).sum();
        assert!(
            total_chars <= 160,
            "history exceeded char ceiling: {total_chars}"
        );
        assert!(snap.last().unwrap().1.contains("latest_turn"));
        assert!(
            !snap.iter().any(|(_, c)| c.contains("first_old_turn")),
            "oldest turn should have been evicted"
        );
        Ok(())
    }

    #[test]
    fn test_p0_sandbox_rejects_internal_symlink_dir_symlink_and_hardlink() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let sandbox = PathSandbox::new(ws.path())?;

        // Regular file + symlink pointing INSIDE workspace must still be rejected by openat+O_NOFOLLOW
        std::fs::write(ws.path().join("real.txt"), "hello")?;
        std::os::unix::fs::symlink(
            ws.path().join("real.txt"),
            ws.path().join("internal_link.txt"),
        )?;
        assert!(
            sandbox.open_read("internal_link.txt").is_err(),
            "internal leaf symlink must fail"
        );

        // Intermediate directory symlink must be rejected by openat+O_DIRECTORY|O_NOFOLLOW
        std::fs::create_dir(ws.path().join("real_dir"))?;
        std::fs::write(ws.path().join("real_dir/nested.txt"), "ok")?;
        std::os::unix::fs::symlink(ws.path().join("real_dir"), ws.path().join("link_dir"))?;
        assert!(
            sandbox.open_read("link_dir/nested.txt").is_err(),
            "symlinked parent dir must fail"
        );
        assert!(
            sandbox.open_read("real_dir/nested.txt").is_ok(),
            "real nested path must succeed"
        );

        // Hard-linked file must be rejected by open_write without truncating
        let outside = tempfile::tempdir()?;
        let shared = outside.path().join("shared.txt");
        std::fs::write(&shared, "keep_me")?;
        std::fs::hard_link(&shared, ws.path().join("hardlink.txt"))?;
        assert!(
            sandbox.open_write("hardlink.txt").is_err(),
            "hardlink open_write must fail"
        );
        assert_eq!(
            std::fs::read_to_string(&shared)?,
            "keep_me",
            "hardlink target must not be truncated"
        );

        // Atomic write succeeds for regular file and replaces atomically
        sandbox.write_atomic("real_dir/atomic.txt", b"v1")?;
        assert_eq!(
            sandbox.read_to_string_bounded("real_dir/atomic.txt", MAX_READ_BYTES)?,
            "v1"
        );
        sandbox.write_atomic("real_dir/atomic.txt", b"v2")?;
        assert_eq!(
            sandbox.read_to_string_bounded("real_dir/atomic.txt", MAX_READ_BYTES)?,
            "v2"
        );

        // Symlinked .spark directory must be rejected by L0 memory and RuleCore overlay
        let ws2 = tempfile::tempdir()?;
        let ext_spark = tempfile::tempdir()?;
        std::fs::write(ext_spark.path().join("memory.md"), "injected")?;
        std::fs::write(
            ext_spark.path().join("rules.json"),
            r#"{"version":"v1","rules":[]}"#,
        )?;
        std::os::unix::fs::symlink(ext_spark.path(), ws2.path().join(".spark"))?;
        assert_eq!(load_project_l0_memory(ws2.path()), None);
        assert!(rule_core::PolicySet::load_workspace_overlay(ws2.path()).is_err());

        Ok(())
    }

    #[tokio::test]
    async fn test_p0_inference_timeout_signals_cancel() -> Result<()> {
        struct SlowEngine;
        impl InferenceEngine for SlowEngine {
            fn init(&mut self) -> Result<()> {
                Ok(())
            }
            fn step_generate(
                &mut self,
                _delta: &str,
                _sampling: &SamplingConfig,
                cancel: &AtomicBool,
            ) -> Result<GenerationResult> {
                for _ in 0..50 {
                    if cancel.load(Ordering::Relaxed) {
                        return Ok(GenerationResult {
                            text: String::new(),
                            stop_reason: StopReason::Cancelled,
                            prompt_tokens: 0,
                            generated_tokens: 0,
                        });
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Ok(GenerationResult {
                    text: "late".into(),
                    stop_reason: StopReason::EndOfTurn,
                    prompt_tokens: 1,
                    generated_tokens: 1,
                })
            }
            fn reset(&mut self) {}
            fn n_ctx(&self) -> usize {
                1024
            }
            fn n_past(&self) -> usize {
                0
            }
        }

        let (handle, _worker) = InferenceHandle::spawn(SlowEngine)?;
        let session = handle.acquire_session().await?;
        let cancel = Arc::new(AtomicBool::new(false));
        let err = session
            .step(
                "hi".into(),
                SamplingConfig::default(),
                cancel.clone(),
                Duration::from_millis(30),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"));
        assert!(
            cancel.load(Ordering::SeqCst),
            "timeout must set cancel flag"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_ctrl_c_cancels_active_generation_and_recovers_for_next_request() -> Result<()> {
        struct CancellableThenReadyEngine {
            calls: usize,
            observed_cancel: Arc<AtomicBool>,
        }
        impl InferenceEngine for CancellableThenReadyEngine {
            fn init(&mut self) -> Result<()> {
                Ok(())
            }
            fn step_generate(
                &mut self,
                _delta: &str,
                _sampling: &SamplingConfig,
                cancel: &AtomicBool,
            ) -> Result<GenerationResult> {
                self.calls += 1;
                if self.calls == 1 {
                    for _ in 0..200 {
                        if cancel.load(Ordering::SeqCst) {
                            self.observed_cancel.store(true, Ordering::SeqCst);
                            return Ok(GenerationResult {
                                text: String::new(),
                                stop_reason: StopReason::Cancelled,
                                prompt_tokens: 10,
                                generated_tokens: 0,
                            });
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Ok(GenerationResult {
                        text: r#"{"action": "final_answer", "payload": "should have cancelled"}"#
                            .into(),
                        stop_reason: StopReason::EndOfTurn,
                        prompt_tokens: 10,
                        generated_tokens: 5,
                    })
                } else {
                    Ok(GenerationResult {
                        text: r#"{"action": "final_answer", "payload": "second prompt ok"}"#.into(),
                        stop_reason: StopReason::EndOfTurn,
                        prompt_tokens: 12,
                        generated_tokens: 6,
                    })
                }
            }
            fn reset(&mut self) {}
            fn n_ctx(&self) -> usize {
                4096
            }
            fn n_past(&self) -> usize {
                0
            }
        }

        let observed_cancel = Arc::new(AtomicBool::new(false));
        let engine = CancellableThenReadyEngine {
            calls: 0,
            observed_cancel: observed_cancel.clone(),
        };
        let (handle, _worker) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let mut controller = ui::InteractionController::new();
        let shared_state = Arc::new(std::sync::Mutex::new("IDLE".to_string()));

        // 1. Start generation and trigger simulated Ctrl-C mid-flight.
        let (job1, cancel1) = controller.try_begin_job().map_err(|e| anyhow!(e))?;
        *shared_state.lock().unwrap() = controller.state().label();
        assert_eq!(*shared_state.lock().unwrap(), "LOCKED · job-1");

        let mut session1 = agent
            .continue_turn("Long generation", cancel1.clone())
            .await?;
        let (ctrl_c_tx, ctrl_c_rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            let _ = ctrl_c_tx.send(());
        });

        let outcome1 = run_with_interrupt(
            session1.run_until_yield(10),
            async move {
                let _ = ctrl_c_rx.await;
            },
            &mut controller,
            &shared_state,
        )
        .await?;

        assert_eq!(outcome1, AgentOutcome::Cancelled);
        assert!(
            cancel1.load(Ordering::SeqCst),
            "Ctrl-C must set cancel flag immediately"
        );
        assert_eq!(controller.state().label(), "INTERRUPTING · job-1");
        assert_eq!(*shared_state.lock().unwrap(), "INTERRUPTING · job-1");

        // Wait briefly for the worker thread to observe the cancellation flag cleanly.
        for _ in 0..40 {
            if observed_cancel.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            observed_cancel.load(Ordering::SeqCst),
            "backend stream must observe cancellation"
        );

        // 2. REPL remains alive and transitions cleanly back to IDLE.
        drop(session1);
        controller.mark_failed(&job1, "cancelled");
        controller.return_to_idle();
        *shared_state.lock().unwrap() = controller.state().label();
        assert_eq!(controller.state(), &ui::SessionState::Idle);
        assert_eq!(*shared_state.lock().unwrap(), "IDLE");

        // 3. Subsequent request succeeds cleanly with a fresh interrupt future.
        let (job2, cancel2) = controller.try_begin_job().map_err(|e| anyhow!(e))?;
        *shared_state.lock().unwrap() = controller.state().label();
        let mut session2 = agent.continue_turn("Next prompt", cancel2).await?;
        let outcome2 = run_with_interrupt(
            session2.run_until_yield(10),
            std::future::pending::<()>(),
            &mut controller,
            &shared_state,
        )
        .await?;
        assert_eq!(outcome2, AgentOutcome::Success("second prompt ok".into()));
        drop(session2);
        controller.mark_done(&job2);
        controller.return_to_idle();
        *shared_state.lock().unwrap() = controller.state().label();
        assert_eq!(controller.state(), &ui::SessionState::Idle);
        Ok(())
    }

    #[test]
    fn test_model_switch_updates_or_preserves_shared_telemetry_model() {
        let entries = vec![
            ui::EvrModelEntry {
                id: "gguf/gemma-3-12b".into(),
                owned_by: "gguf-native".into(),
                capabilities: None,
                compatibility: Some(ui::ModelCompatibilityInfo {
                    compatible: true,
                    unsupported: false,
                    ..Default::default()
                }),
            },
            ui::EvrModelEntry {
                id: "mlx/evr-qwen".into(),
                owned_by: "mlx-fallback".into(),
                capabilities: Some(ui::ModelCapabilitiesInfo {
                    fallback_backend: "mlx_provider.py".into(),
                    ..Default::default()
                }),
                compatibility: Some(ui::ModelCompatibilityInfo {
                    compatible: false,
                    unsupported: true,
                    reason: "native MLX inference is not enabled yet".into(),
                    ..Default::default()
                }),
            },
        ];

        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.model = "EVR-LUNI".into();
        let shared_model = Arc::new(std::sync::Mutex::new(cfg.model.clone()));
        let shared_state = Arc::new(std::sync::Mutex::new("IDLE".to_string()));

        // 1. Accepted /model <id> updates shared active model when build succeeds.
        let (decision, res) = apply_verified_model_switch(
            "gguf/gemma-3-12b",
            &entries,
            &mut cfg,
            &shared_model,
            |next| Ok((next.model.clone(), ())),
        );
        assert!(matches!(decision, ui::ModelSwitchDecision::Ready { .. }));
        assert!(res.unwrap().is_some());
        assert_eq!(cfg.model, "gguf/gemma-3-12b");
        assert_eq!(*shared_model.lock().unwrap(), "gguf/gemma-3-12b");
        let snap = evr_engine::EvrUniversalEngine::build_live_status_snapshot(
            &cfg,
            &shared_model,
            &shared_state,
            None,
            true,
        );
        assert!(ui::render_status_bar(&snap).contains("gguf/gemma-3-12b"));

        // 2. Rejected /model <id> leaves displayed active model unchanged.
        let (rej_decision, rej_res) = apply_verified_model_switch(
            "mlx/evr-qwen",
            &entries,
            &mut cfg,
            &shared_model,
            |_| -> Result<(String, ())> { panic!("build_fn must not run for unavailable model") },
        );
        assert!(matches!(
            rej_decision,
            ui::ModelSwitchDecision::Unavailable { .. }
        ));
        assert!(rej_res.unwrap().is_none());
        assert_eq!(cfg.model, "gguf/gemma-3-12b");
        assert_eq!(*shared_model.lock().unwrap(), "gguf/gemma-3-12b");

        // 3. Failed agent rebuild also leaves displayed active model unchanged.
        let (fail_decision, fail_res) = apply_verified_model_switch(
            "gguf/gemma-3-12b",
            &entries,
            &mut cfg,
            &shared_model,
            |_| -> Result<(String, ())> { Err(anyhow!("simulated init error")) },
        );
        assert!(matches!(
            fail_decision,
            ui::ModelSwitchDecision::Ready { .. }
        ));
        assert!(fail_res.is_err());
        assert_eq!(*shared_model.lock().unwrap(), "gguf/gemma-3-12b");
    }

    #[test]
    fn test_telemetry_concurrent_model_updates_never_race_or_panic() {
        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.model = "EVR-LUNI".into();
        let shared_model = Arc::new(std::sync::Mutex::new(cfg.model.clone()));
        let shared_state = Arc::new(std::sync::Mutex::new("IDLE".to_string()));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();

        let reader_cfg = cfg.clone();
        let reader_model = shared_model.clone();
        let reader_state = shared_state.clone();
        let reader_stop = stop.clone();
        let reader = std::thread::spawn(move || {
            let mut count = 0usize;
            while !reader_stop.load(Ordering::Relaxed) {
                let snap = evr_engine::EvrUniversalEngine::build_live_status_snapshot(
                    &reader_cfg,
                    &reader_model,
                    &reader_state,
                    None,
                    true,
                );
                let line = ui::render_status_bar(&snap);
                assert!(line.contains("SPARK // FORGE"));
                count += 1;
                if count == 1 {
                    let _ = ready_tx.send(());
                }
            }
            count
        });

        ready_rx.recv().expect("reader thread must signal ready");
        let models = ["EVR-LUNI", "gguf/gemma-3-12b", "evr/evr-v3-200m-code"];
        for i in 0..300 {
            let next = models[i % models.len()];
            *shared_model.lock().unwrap() = next.to_string();
            *shared_state.lock().unwrap() = if i % 2 == 0 {
                "LOCKED · job-1".to_string()
            } else {
                "IDLE".to_string()
            };
        }
        stop.store(true, Ordering::Relaxed);
        let reads = reader
            .join()
            .expect("telemetry reader thread must not panic");
        assert!(reads > 0);
    }

    #[tokio::test]
    async fn test_project_memory_included_in_outgoing_request() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let spark_dir = ws.path().join(".spark");
        std::fs::create_dir_all(&spark_dir)?;
        std::fs::write(
            spark_dir.join("project-memory.md"),
            "# Project Memory\n- MUST_APPEAR_IN_OUTGOING_PROMPT_42\n",
        )?;

        struct CapturingEngine {
            deltas: Arc<std::sync::Mutex<Vec<String>>>,
        }
        impl InferenceEngine for CapturingEngine {
            fn init(&mut self) -> Result<()> {
                Ok(())
            }
            fn step_generate(
                &mut self,
                user_side_delta: &str,
                _sampling: &SamplingConfig,
                _cancel: &AtomicBool,
            ) -> Result<GenerationResult> {
                self.deltas
                    .lock()
                    .unwrap()
                    .push(user_side_delta.to_string());
                Ok(GenerationResult {
                    text: r#"{"action": "final_answer", "payload": "ok"}"#.into(),
                    stop_reason: StopReason::EndOfTurn,
                    prompt_tokens: 50,
                    generated_tokens: 8,
                })
            }
            fn reset(&mut self) {}
            fn n_ctx(&self) -> usize {
                4096
            }
            fn n_past(&self) -> usize {
                0
            }
        }

        let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (handle, _worker) = InferenceHandle::spawn(CapturingEngine {
            deltas: captured.clone(),
        })?;
        let mut agent = LocalSparkAgent::new(handle);
        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.session_id = "session-pm-check".into();
        cfg.n_ctx = 4096;
        cfg.max_tokens = 512;
        agent.set_telemetry_config(cfg, ws.path().to_path_buf());

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.continue_turn("hello", cancel).await?;
        assert_eq!(
            session.run_until_yield(2).await?,
            AgentOutcome::Success("ok".into())
        );

        let deltas = captured.lock().unwrap();
        assert!(!deltas.is_empty());
        assert!(
            deltas[0].contains("[PROJECT MEMORY]"),
            "outgoing prompt must include [PROJECT MEMORY] header"
        );
        assert!(
            deltas[0].contains("MUST_APPEAR_IN_OUTGOING_PROMPT_42"),
            "outgoing prompt must contain .spark/project-memory.md content"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_phase1_write_file_creates_missing_parent_dir_and_rejects_unknown_fields(
    ) -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
        let writer = ScopedWriteFile::new(sandbox.clone());
        let reader = ScopedReadFile::new(sandbox.clone());

        // scratch/ does not exist yet; write_file must safely create it via mkdirat + O_NOFOLLOW.
        let res = writer
            .execute(serde_json::json!({
                "path": "scratch/spark-approval-test.txt",
                "content": "Spark approval test"
            }))
            .await?;
        assert!(res.contains("committed successfully"));
        let disk = std::fs::read_to_string(canon_ws.join("scratch/spark-approval-test.txt"))?;
        assert_eq!(disk, "Spark approval test");

        // Unknown fields on read_file / write_file must be rejected.
        assert!(writer
            .execute(serde_json::json!({
                "path": "scratch/other.txt",
                "content": "hi",
                "unexpected": true
            }))
            .await
            .is_err());
        assert!(reader
            .execute(serde_json::json!({
                "path": "scratch/spark-approval-test.txt",
                "extra": 123
            }))
            .await
            .is_err());

        // Symlinked intermediate directory must still be rejected even with create_missing=true.
        let outside = tempfile::tempdir()?;
        std::os::unix::fs::symlink(outside.path(), canon_ws.join("evil_dir"))?;
        assert!(
            writer
                .execute(serde_json::json!({
                    "path": "evil_dir/pwn.txt",
                    "content": "nope"
                }))
                .await
                .is_err(),
            "symlinked intermediate dir must be rejected"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_1_successful_write_truthful_answer() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "write_file", "arguments": {"path": "scratch/spark-approval-test.txt", "content": "Spark approval test"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "I created scratch/spark-approval-test.txt with the requested text."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 15,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws.clone());
        agent.register_tool(Box::new(ScopedWriteFile::new(sandbox)));
        agent.push_test_approval(line_editor::ApprovalDecision::Approved);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent
            .start("Create scratch/spark-approval-test.txt", cancel)
            .await?;
        let outcome = session.run_until_yield(4).await?;

        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(!ans.contains("Unverified action claim:"));
                assert!(ans.contains("scratch/spark-approval-test.txt"));
            }
            other => panic!("expected Success, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(canon_ws.join("scratch/spark-approval-test.txt"))?,
            "Spark approval test"
        );
        let recs = session.mutation_records();
        assert_eq!(recs.len(), 1);
        assert!(
            recs[0].requested && recs[0].approval_requested && recs[0].started && recs[0].completed
        );
        assert!(!recs[0].failed && !recs[0].denied);
        assert_eq!(recs[0].approval_result.as_deref(), Some("approved"));
        assert_eq!(
            recs[0].result_sha256.as_deref(),
            Some(sandbox_cmd::sha256_hex(b"Spark approval test").as_str())
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_2_denied_write_false_claim() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "write_file", "arguments": {"path": "scratch/denied.txt", "content": "nope"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "I created scratch/denied.txt for you."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 15,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws.clone());
        agent.register_tool(Box::new(ScopedWriteFile::new(sandbox)));
        agent.push_test_approval(line_editor::ApprovalDecision::Rejected);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Create scratch/denied.txt", cancel).await?;
        let outcome = session.run_until_yield(4).await?;

        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(ans.starts_with(UNVERIFIED_MUTATION_BANNER));
                assert!(ans.contains("I created scratch/denied.txt for you."));
            }
            other => panic!("expected Success with warning, got {other:?}"),
        }
        assert!(!canon_ws.join("scratch/denied.txt").exists());
        let recs = session.mutation_records();
        assert_eq!(recs.len(), 1);
        assert!(recs[0].denied && !recs[0].completed && !recs[0].started);
        assert_eq!(recs[0].approval_result.as_deref(), Some("rejected"));
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_3_failed_write_false_claim() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        // Attempt to write through an existing symlink -> approved, started, fails inside sandbox.
        let outside = tempfile::tempdir()?;
        let ext_file = outside.path().join("target.txt");
        std::fs::write(&ext_file, "keep")?;
        std::os::unix::fs::symlink(&ext_file, canon_ws.join("link.txt"))?;

        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "write_file", "arguments": {"path": "link.txt", "content": "overwrite"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "Successfully wrote link.txt."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 15,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws.clone());
        agent.register_tool(Box::new(ScopedWriteFile::new(sandbox)));
        agent.push_test_approval(line_editor::ApprovalDecision::Approved);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Write link.txt", cancel).await?;
        let outcome = session.run_until_yield(4).await?;

        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(ans.starts_with(UNVERIFIED_MUTATION_BANNER));
                assert!(ans.contains("Successfully wrote link.txt."));
            }
            other => panic!("expected Success with warning, got {other:?}"),
        }
        let recs = session.mutation_records();
        assert_eq!(recs.len(), 1);
        assert!(recs[0].started && recs[0].failed && !recs[0].completed);
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_4_ask_user_without_tool_execution() -> Result<()> {
        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "ask_user", "payload": "Should I create scratch/notes.txt?"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 15,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "I have written scratch/notes.txt with your notes."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 15,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let agent = LocalSparkAgent::new(handle);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Create notes", cancel).await?;

        assert_eq!(
            session.run_until_yield(3).await?,
            AgentOutcome::NeedsClarification("Should I create scratch/notes.txt?".into())
        );
        let outcome = session.resume("yes", 3).await?;
        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(ans.starts_with(UNVERIFIED_MUTATION_BANNER));
                assert!(ans.contains("I have written scratch/notes.txt with your notes."));
            }
            other => panic!("expected Success with warning, got {other:?}"),
        }
        assert!(session.mutation_records().is_empty());

        // Ordinary plans, suggestions, and hypotheticals must NOT be flagged.
        let plan =
            "I can create scratch/notes.txt if you want. Next step: we would update config.toml.";
        assert_eq!(enforce_mutation_truthfulness(plan, &[]), plan);
        let negation = "I did not modify scratch/notes.txt because permission was denied.";
        assert_eq!(enforce_mutation_truthfulness(negation, &[]), negation);
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_5_readonly_tool_false_claim() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        std::fs::write(canon_ws.join("readme.txt"), "hello world")?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "read_file", "arguments": {"path": "readme.txt"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 18,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "I updated readme.txt with the new heading."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 55,
                generated_tokens: 15,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws);
        agent.register_tool(Box::new(ScopedReadFile::new(sandbox)));

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Update readme.txt", cancel).await?;
        let outcome = session.run_until_yield(4).await?;

        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(ans.starts_with(UNVERIFIED_MUTATION_BANNER));
                assert!(ans.contains("I updated readme.txt with the new heading."));
            }
            other => panic!("expected Success with warning, got {other:?}"),
        }
        assert!(session.mutation_records().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn test_phase2_mutation_truthfulness_6_multiple_mutations_in_one_job() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "write_file", "arguments": {"path": "scratch/first.txt", "content": "one"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action": "call_tool", "payload": {"name": "write_file", "arguments": {"path": "scratch/second.txt", "content": "two"}}}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 50,
                generated_tokens: 20,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "First write was rejected; I created scratch/second.txt."}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 60,
                generated_tokens: 18,
            },
        ];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws.clone());
        agent.register_tool(Box::new(ScopedWriteFile::new(sandbox)));
        agent.push_test_approval(line_editor::ApprovalDecision::Rejected);
        agent.push_test_approval(line_editor::ApprovalDecision::Approved);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Write two files", cancel).await?;
        let outcome = session.run_until_yield(5).await?;

        match outcome {
            AgentOutcome::Success(ans) => {
                assert!(!ans.contains("Unverified action claim:"));
                assert!(ans.contains("scratch/second.txt"));
            }
            other => panic!("expected Success, got {other:?}"),
        }
        assert!(!canon_ws.join("scratch/first.txt").exists());
        assert_eq!(
            std::fs::read_to_string(canon_ws.join("scratch/second.txt"))?,
            "two"
        );
        let recs = session.mutation_records();
        assert_eq!(recs.len(), 2);
        assert!(recs[0].denied && !recs[0].completed);
        assert!(recs[1].completed && !recs[1].denied);
        assert_eq!(recs[1].target_path.as_deref(), Some("scratch/second.txt"));
        Ok(())
    }

    #[tokio::test]
    async fn test_move_file_and_soft_delete_confined_to_workspace() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        // Write source file, move it, verify old gone and new present
        sandbox.write_atomic("notes/a.txt", b"hello")?;
        let mover = ScopedMoveFile::new(sandbox.clone());
        mover
            .execute(serde_json::json!({"from": "notes/a.txt", "to": "archive/b.txt"}))
            .await?;
        assert!(!canon_ws.join("notes/a.txt").exists());
        assert_eq!(
            std::fs::read_to_string(canon_ws.join("archive/b.txt"))?,
            "hello"
        );

        // Soft-delete moves file into .spark/trash/
        let deleter = ScopedDeleteFile::new(sandbox.clone());
        let msg = deleter
            .execute(serde_json::json!({"path": "archive/b.txt"}))
            .await?;
        assert!(msg.contains(".spark/trash/"));
        assert!(!canon_ws.join("archive/b.txt").exists());

        // Reject symlink and escape attempts
        let outside = tempfile::tempdir()?;
        let ext = outside.path().join("ext.txt");
        std::fs::write(&ext, "keep")?;
        std::os::unix::fs::symlink(&ext, canon_ws.join("sym.txt"))?;
        assert!(deleter
            .execute(serde_json::json!({"path": "sym.txt"}))
            .await
            .is_err());
        assert!(mover
            .execute(serde_json::json!({"from": "sym.txt", "to": "stolen.txt"}))
            .await
            .is_err());
        assert!(deleter
            .execute(serde_json::json!({"path": "../outside.txt"}))
            .await
            .is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_loop_breaker_aborts_repeated_identical_tool_call() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);

        let repeated = GenerationResult {
            text: r#"{"action": "call_tool", "payload": {"name": "read_file", "arguments": {"path": "missing.txt"}}}"#.into(),
            stop_reason: StopReason::EndOfTurn,
            prompt_tokens: 30,
            generated_tokens: 18,
        };
        let scripted = vec![repeated.clone(), repeated.clone(), repeated];

        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let mut agent = LocalSparkAgent::new(handle);
        let cfg = evr_engine::EvrUniversalConfig::default();
        agent.set_telemetry_config(cfg, canon_ws);
        agent.register_tool(Box::new(ScopedReadFile::new(sandbox)));

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Loop test", cancel).await?;
        let err = session.run_until_yield(10).await.unwrap_err();
        assert!(
            err.to_string().contains("Loop breaker triggered"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
