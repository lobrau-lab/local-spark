pub mod context;
pub mod evr_engine;
pub mod rule_core;
pub mod sandbox_cmd;
pub mod ui;
pub mod web_search;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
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
    fn open_parent_dir(&self, rel: &str) -> Result<(Option<File>, CString)> {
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
            let next_fd = unsafe {
                libc::openat(
                    parent_fd,
                    dir_cstr.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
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
        let (parent_guard, leaf_cstr) = self.open_parent_dir(rel)?;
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

        let (parent_guard, leaf_cstr) = self.open_parent_dir(rel)?;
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
        let rel_path = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'path' parameter"))?;
        if sandbox_cmd::is_read_denied(rel_path) {
            return Err(anyhow!("Access denied to sensitive path: {rel_path}"));
        }

        self.sandbox
            .read_to_string_bounded(rel_path, MAX_READ_BYTES)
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
        "Write text to file in workspace. Args: {\"path\": \"relative/path.txt\", \"content\": \"...\"}"
    }
    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let rel_path = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'path' parameter"))?;
        if sandbox_cmd::is_read_denied(rel_path) {
            return Err(anyhow!("Access denied to sensitive path: {rel_path}"));
        }
        let content = args["content"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'content' parameter"))?;

        if content.len() > MAX_WRITE_BYTES {
            return Err(anyhow!(
                "Content size exceeds write budget ({} bytes)",
                MAX_WRITE_BYTES
            ));
        }

        self.sandbox.write_atomic(rel_path, content.as_bytes())?;

        Ok("File write committed successfully.".to_string())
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
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    }

    pub fn open_turn(&self, role: &str) -> String {
        format!("<|im_start|>{role}\n")
    }
}

pub struct LocalSparkAgent {
    inference: InferenceHandle,
    tools: BTreeMap<String, Box<dyn LocalTool>>,
    rule_core: rule_core::RuleCore,
    template: ChatTemplate,
    sampling: SamplingConfig,
    system_prompt: String,
    evr_cfg: Option<evr_engine::EvrUniversalConfig>,
    workspace_root: Option<PathBuf>,
    conversation_started: AtomicBool,
    context_handler: Option<context::ContextHandler>,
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
            template: ChatTemplate::default(),
            sampling: SamplingConfig::default(),
            system_prompt: String::new(),
            evr_cfg: None,
            workspace_root: None,
            conversation_started: AtomicBool::new(false),
            context_handler: None,
        };
        agent.rebuild_system_prompt();
        agent
    }

    pub fn set_telemetry_config(
        &mut self,
        cfg: evr_engine::EvrUniversalConfig,
        workspace_root: PathBuf,
    ) {
        self.rule_core.attach_workspace(&workspace_root);
        self.evr_cfg = Some(cfg);
        self.workspace_root = Some(workspace_root);
        self.context_handler = self
            .workspace_root
            .clone()
            .map(context::ContextHandler::new);
        self.rebuild_system_prompt();
    }

    /// Updates per-task telemetry correlation without altering the static system/L0 prefix.
    pub fn update_task_config(&mut self, cfg: evr_engine::EvrUniversalConfig) {
        self.evr_cfg = Some(cfg);
    }

    pub fn set_sampling_config(&mut self, config: SamplingConfig) {
        self.sampling = config;
    }

    pub fn register_tool(&mut self, tool: Box<dyn LocalTool>) {
        self.tools.insert(tool.name().to_string(), tool);
        self.rebuild_system_prompt();
    }

    fn rebuild_system_prompt(&mut self) {
        let mut tool_manifest = String::new();
        for tool in self.tools.values() {
            tool_manifest.push_str(&format!("- {}: {}\n", tool.name(), tool.description()));
        }
        let l0_mem = self
            .workspace_root
            .as_deref()
            .and_then(load_project_l0_memory)
            .map(|m| format!("\nProject Memory (L0 .spark/memory.md):\n{m}\n"))
            .unwrap_or_default();

        // Keep system prompt + tool manifest + L0 memory byte-identical at prefix for warm KV cache hits.
        self.system_prompt = format!(
            "You are Local Spark, a private on-device agent.\n\
            Available Tools:\n{tool_manifest}{l0_mem}\n\
            Output strictly a single JSON object matching one of these shapes:\n\
            {{\"action\": \"call_tool\", \"payload\": {{\"name\": \"<name>\", \"arguments\": {{...}}}}}}\n\
            {{\"action\": \"ask_user\", \"payload\": \"<question>\"}}\n\
            {{\"action\": \"final_answer\", \"payload\": \"<response>\"}}"
        );
    }

    pub async fn start<'a>(&'a self, goal: &str, cancel: Arc<AtomicBool>) -> Result<Session<'a>> {
        let inference = self.inference.acquire_session().await?;
        inference
            .reset()
            .await
            .context("Failed to reset inference engine")?;
        self.conversation_started.store(true, Ordering::SeqCst);

        let initial_delta = format!(
            "{}{}{}",
            self.template
                .format_turn(self.template.system_role, &self.system_prompt),
            self.template
                .format_turn(self.template.user_role, &self.user_turn(goal)),
            self.template.open_turn(self.template.assistant_role)
        );

        Ok(Session {
            agent: self,
            inference,
            cancel,
            next_user_delta: initial_delta,
            last_verifier_outcome: None,
            last_verifier_name: None,
        })
    }

    /// Layer-1 multi-turn continuity for interactive REPL: does NOT call `inference.reset()`
    /// between prompts, keeping the static system + L0 `.spark/memory.md` prefix byte-identical
    /// so `evrd` KV cache stays warm while sliding-window history bounds token/char growth.
    pub async fn continue_turn<'a>(
        &'a self,
        goal: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Session<'a>> {
        let inference = self.inference.acquire_session().await?;
        let first_turn = !self.conversation_started.swap(true, Ordering::SeqCst);

        let delta = if first_turn {
            format!(
                "{}{}{}",
                self.template
                    .format_turn(self.template.system_role, &self.system_prompt),
                self.template
                    .format_turn(self.template.user_role, &self.user_turn(goal)),
                self.template.open_turn(self.template.assistant_role)
            )
        } else {
            format!(
                "{}{}",
                self.template.format_turn(self.template.user_role, goal),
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
        })
    }

    /// Explicitly clears multi-turn conversation history (e.g., REPL `/reset`).
    pub async fn reset_conversation(&self) -> Result<()> {
        let inference = self.inference.acquire_session().await?;
        inference
            .reset()
            .await
            .context("Failed to reset inference engine")?;
        self.conversation_started.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn user_turn(&self, goal: &str) -> String {
        self.context_handler
            .as_ref()
            .map(|handler| handler.build(goal))
            .filter(|capsule| !capsule.is_empty())
            .map(|capsule| format!("{capsule}\n\nUser request:\n{goal}"))
            .unwrap_or_else(|| goal.to_string())
    }

    pub fn context_summary(&self) -> String {
        self.context_handler
            .as_ref()
            .map(|handler| handler.describe())
            .unwrap_or_else(|| "not initialized".to_string())
    }
}

pub struct Session<'a> {
    agent: &'a LocalSparkAgent,
    inference: InferenceSession,
    cancel: Arc<AtomicBool>,
    next_user_delta: String,
    last_verifier_outcome: Option<bool>,
    last_verifier_name: Option<String>,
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
    pub async fn run_until_yield(&mut self, max_iterations: usize) -> Result<AgentOutcome> {
        for _step in 1..=max_iterations {
            if self.cancel.load(Ordering::Relaxed) {
                return Ok(AgentOutcome::Cancelled);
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
                    return Ok(AgentOutcome::Success(answer));
                }
                AgentDecision::AskUser(question) => {
                    return Ok(AgentOutcome::NeedsClarification(question));
                }
                AgentDecision::Call(tool_call) => {
                    if self.cancel.load(Ordering::Relaxed) {
                        return Ok(AgentOutcome::Cancelled);
                    }

                    let t_start = std::time::Instant::now();
                    let ws_root = self.agent.workspace_root.clone().unwrap_or_else(|| {
                        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
                    });

                    // Pre-execution deterministic RuleCore evaluation (MandatoryDeny > Deny > RequireApproval > Allow > Default Deny).
                    let action_ctx =
                        rule_core::ActionContext::from_tool_call(&tool_call, &ws_root, false);
                    let pre_decision = self.agent.rule_core.evaluate(&action_ctx);
                    let tool_class = action_ctx.tool_class.as_str();
                    let artifact_refs: Vec<String> = tool_call
                        .arguments
                        .get("path")
                        .and_then(|v| v.as_str())
                        .map(|p| vec![sandbox_cmd::canonicalize_artifact_ref(&ws_root, p)])
                        .unwrap_or_default();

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
                        eprintln!(
                            "\n{}",
                            ui::render_tool_denied(
                                &tool_call.name,
                                &tool_call.arguments,
                                &pre_decision.reason
                            )
                        );
                        self.next_user_delta = format!(
                            "{}{}",
                            self.agent.template.format_turn(
                                self.agent.template.tool_role,
                                &format!("Observation: {observation}")
                            ),
                            self.agent
                                .template
                                .open_turn(self.agent.template.assistant_role)
                        );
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
                                let approved = self.request_approval_async(&tool_call).await?;
                                if !approved {
                                    blocked_or_denied = true;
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
                                                "reason": "operator_rejected",
                                                "redaction_applied": true,
                                            }),
                                        );
                                    }
                                    eprintln!(
                                        "\n{}",
                                        ui::render_tool_denied(
                                            &tool_call.name,
                                            &tool_call.arguments,
                                            "operator rejected"
                                        )
                                    );
                                    "Tool execution rejected by user.".to_string()
                                } else if self.cancel.load(Ordering::Relaxed) {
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
                                        match sandbox_cmd::execute_confined_command(
                                            &argv,
                                            &ws_root,
                                            timeout_secs,
                                            use_sandbox,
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
                                    } else {
                                        // Invalidate verification state BEFORE attempting any mutating tool.
                                        if tool_class == "mutating" {
                                            self.last_verifier_outcome = None;
                                            self.last_verifier_name = None;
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

                    if !blocked_or_denied {
                        let summary = ui::summarize_tool_result(
                            &tool_call.name,
                            exec_ok == Some(true),
                            &observation,
                        );
                        println!(
                            "\n{}",
                            ui::render_tool_execution(
                                &tool_call.name,
                                &tool_call.arguments,
                                "allowed",
                                &summary
                            )
                        );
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

                    self.next_user_delta = format!(
                        "{}{}",
                        self.agent.template.format_turn(
                            self.agent.template.tool_role,
                            &format!("Observation: {observation}")
                        ),
                        self.agent
                            .template
                            .open_turn(self.agent.template.assistant_role)
                    );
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

    async fn request_approval_async(&self, tool: &ToolCall) -> Result<bool> {
        let name = tool.name.clone();
        let args_pretty = serde_json::to_string_pretty(&tool.arguments)
            .unwrap_or_else(|_| tool.arguments.to_string());
        let cancel = self.cancel.clone();

        tokio::select! {
            res = tokio::task::spawn_blocking(move || {
                let allow_non_tty = std::env::var("SPARK_ACCEPTANCE_STDIN_APPROVAL").as_deref() == Ok("1");
                let is_tty = unsafe { libc::isatty(libc::STDIN_FILENO) == 1 };
                if !is_tty && !allow_non_tty {
                    eprintln!("[SECURITY AUDIT] Non-TTY stdin rejected execution of '{name}' (fail-closed).");
                    return Ok(false);
                }
                print!("\n[SECURITY AUDIT] Authorize execution of '{name}' with arguments:\n{args_pretty}\nAllow? [y/N]: ");
                io::stdout().flush().map_err(|e| anyhow!("{e}"))?;
                let mut input = String::new();
                io::stdin().read_line(&mut input).map_err(|e| anyhow!("{e}"))?;
                Ok(input.trim().eq_ignore_ascii_case("y"))
            }) => {
                res.map_err(|e| anyhow!("Approval task panicked: {e}"))?
            }
            _ = async {
                while !cancel.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            } => {
                Ok(false)
            }
            _ = tokio::time::sleep(Duration::from_secs(60)) => {
                eprintln!("\n[SECURITY AUDIT] Approval request timed out after 60s.");
                Ok(false)
            }
        }
    }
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
    Ok((agent, worker))
}

fn print_spark_header(workspace: &Path, cfg: &evr_engine::EvrUniversalConfig, context: &str) {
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
    println!("\n\x1b[38;5;214m╭─\x1b[1;38;5;220m ⚡ LOCAL SPARK\x1b[0m \x1b[38;5;172m/ RUST FORGE\x1b[38;5;214m ────────────────────────────────╮\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;246mMODEL\x1b[0m  \x1b[38;5;220m{:<18}\x1b[0m \x1b[38;5;246mSERVER\x1b[0m \x1b[38;5;220m{:<25}\x1b[0m \x1b[38;5;214m│\x1b[0m", cfg.model, cfg.base_url.trim_start_matches("http://").trim_start_matches("https://"));
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;246mWORKSPACE\x1b[0m {short_path:<52} \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;172m● READY\x1b[0m   \x1b[38;5;246m{context}\x1b[0m  \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m╰────────────────────────────────────────────────────────────────────────╯\x1b[0m");
}

fn print_spark_help() {
    println!("\n\x1b[38;5;214m╭─\x1b[1;38;5;220m SPARK // COMMANDS\x1b[0m \x1b[38;5;214m───────────────────────────────────────────────────╮\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/help\x1b[0m       show commands       \x1b[38;5;220m/models\x1b[0m     list models             \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/model <id>\x1b[0m safe model switch   \x1b[38;5;220m/status\x1b[0m     live telemetry          \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/health\x1b[0m     EVR health check    \x1b[38;5;220m/usage\x1b[0m      token & speed usage     \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/trace\x1b[0m      trace & replay URL  \x1b[38;5;220m/config\x1b[0m     active client config    \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/debug\x1b[0m      toggle debug/trace  \x1b[38;5;220m/clear\x1b[0m      clear conversation      \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/cancel\x1b[0m     cancel active job   \x1b[38;5;220m/dock\x1b[0m       toggle live status bar  \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/rules\x1b[0m      RuleCore status     \x1b[38;5;220m/context\x1b[0m    context sources         \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m│\x1b[0m  \x1b[38;5;220m/probe\x1b[0m      prompt-free probe   \x1b[38;5;220m/quit\x1b[0m       close spark             \x1b[38;5;214m│\x1b[0m");
    println!("\x1b[38;5;214m╰────────────────────────────────────────────────────────────────────────╯\x1b[0m");
}

fn print_spark_response(answer: &str, trace_id: &str, debug_mode: bool) {
    let rendered = ui::render_final_answer(answer, trace_id, debug_mode);
    println!("\n\x1b[38;5;214m╭─\x1b[1;38;5;220m SPARK\x1b[0m \x1b[38;5;214m───────────────────────────────────────────────────────────────╮\x1b[0m");
    for line in rendered.lines() {
        println!("\x1b[38;5;214m│\x1b[0m {line}");
    }
    println!("\x1b[38;5;214m╰────────────────────────────────────────────────────────────────────────╯\x1b[0m");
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
    let workspace = std::env::current_dir()?;
    let canon_ws = workspace.canonicalize()?;
    let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
    let use_os_sandbox = std::env::var("SPARK_OS_SANDBOX")
        .map(|v| v != "0")
        .unwrap_or(true);

    let mut evr_cfg = evr_engine::EvrUniversalConfig::default();
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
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
    println!("{}", ui::render_startup_connecting(&evr_cfg.base_url));
    match evr_engine::EvrUniversalEngine::wait_for_readiness(
        &evr_cfg,
        3,
        Duration::from_millis(500),
    ) {
        ui::ReadinessOutcome::Ready { .. } => {
            println!(
                "{}",
                ui::render_startup_connected(&evr_cfg.model, true, true)
            );
        }
        ui::ReadinessOutcome::AuthError { endpoint } => {
            eprintln!("\n{}", ui::render_evr_auth_error(&endpoint));
            return Ok(());
        }
        ui::ReadinessOutcome::Unavailable { endpoint } => {
            eprintln!("\n{}", ui::render_evr_unavailable(&endpoint));
            return Ok(());
        }
    }

    let (mut agent, mut _worker) =
        match build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox) {
            Ok(pair) => pair,
            Err(_) => {
                eprintln!("\n{}", ui::render_evr_unavailable(&evr_cfg.base_url));
                return Ok(());
            }
        };
    let is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 };
    let rail_stop = Arc::new(AtomicBool::new(false));
    let rail_dock = Arc::new(AtomicBool::new(
        is_tty && std::env::var("SPARK_NO_RAIL").as_deref() != Ok("1"),
    ));
    let shared_state = Arc::new(std::sync::Mutex::new("IDLE".to_string()));
    let shared_model = Arc::new(std::sync::Mutex::new(evr_cfg.model.clone()));
    let mut controller = ui::InteractionController::new();
    let mut debug_mode = std::env::var("SPARK_DEBUG").as_deref() == Ok("1");

    if rail_dock.load(Ordering::Relaxed) {
        print!("\x1b[2J\x1b[2;999r\x1b[2;1H");
        let _ = io::stdout().flush();
    }
    let _rail_handle = evr_engine::EvrUniversalEngine::spawn_forge_telemetry_rail(
        evr_cfg.clone(),
        rail_stop.clone(),
        rail_dock.clone(),
        shared_state.clone(),
        shared_model.clone(),
    );

    print_spark_header(&canon_ws, &evr_cfg, &agent.context_summary());

    let mut task_counter: u64 = 0;
    loop {
        let state_badge = controller.state().label();
        print!("\n\x1b[1;38;5;214m  ⚡ spark\x1b[0m \x1b[38;5;244m[{state_badge}]\x1b[38;5;172m ›\x1b[0m ");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(cmd) = ui::parse_operator_command(trimmed) {
            match cmd {
                ui::SparkCommand::Quit => {
                    println!("\x1b[38;5;246mSpark session closed.\x1b[0m");
                    break;
                }
                ui::SparkCommand::Help => print_spark_help(),
                ui::SparkCommand::Dock => {
                    let next = !rail_dock.load(Ordering::Relaxed);
                    rail_dock.store(next, Ordering::Relaxed);
                    if next && is_tty {
                        print!("\x1b[2;999r");
                    } else if is_tty {
                        print!("\x1b[r");
                    }
                    let _ = io::stdout().flush();
                    println!(
                        "  \x1b[38;5;214m[status bar {}]\x1b[0m",
                        if next { "PINNED" } else { "HIDDEN" }
                    );
                }
                ui::SparkCommand::Debug => {
                    debug_mode = !debug_mode;
                    println!(
                        "  debug/trace rendering: {}",
                        if debug_mode { "ON" } else { "OFF" }
                    );
                }
                ui::SparkCommand::Clear => {
                    if let Err(e) = agent.reset_conversation().await {
                        eprintln!("  [error] failed to clear conversation: {e}");
                    } else {
                        println!("  \x1b[38;5;214m[conversation cleared]\x1b[0m");
                    }
                }
                ui::SparkCommand::Cancel => match controller.request_cancel() {
                    Ok(job_id) => println!("  Cancelling {job_id}..."),
                    Err(msg) => println!("  {msg}"),
                },
                ui::SparkCommand::Status => {
                    println!(
                        "  {}",
                        evr_engine::EvrUniversalEngine::fetch_footer_summary(&evr_cfg)
                    );
                }
                ui::SparkCommand::Health => {
                    match evr_engine::EvrUniversalEngine::check_readiness(&evr_cfg) {
                        ui::ReadinessOutcome::Ready { model_count, .. } => {
                            println!("Health\n  status: connected\n  endpoint: {}\n  models: {model_count}", evr_cfg.base_url);
                        }
                        ui::ReadinessOutcome::AuthError { endpoint } => {
                            eprintln!("{}", ui::render_evr_auth_error(&endpoint));
                        }
                        ui::ReadinessOutcome::Unavailable { endpoint } => {
                            eprintln!("{}", ui::render_evr_unavailable(&endpoint));
                        }
                    }
                }
                ui::SparkCommand::Usage => {
                    println!(
                        "{}",
                        evr_engine::EvrUniversalEngine::fetch_usage_summary(&evr_cfg)
                    );
                }
                ui::SparkCommand::Config => {
                    println!(
                        "Config\n  endpoint: {}\n  model: {}\n  workspace: {}\n  os_sandbox: {}\n  debug_mode: {}",
                        evr_cfg.base_url,
                        evr_cfg.model,
                        canon_ws.display(),
                        use_os_sandbox,
                        debug_mode
                    );
                }
                ui::SparkCommand::Rules => {
                    println!(
                        "  \x1b[38;5;220m[RuleCore]\x1b[0m {}",
                        agent.rule_core.summary()
                    );
                }
                ui::SparkCommand::Context => {
                    println!(
                        "  \x1b[38;5;220m[context]\x1b[0m {}",
                        agent.context_summary()
                    );
                }
                ui::SparkCommand::Probe => {
                    println!(
                        "  \x1b[38;5;220m[server]\x1b[0m {}",
                        evr_engine::EvrUniversalEngine::probe_server(&evr_cfg)
                    );
                }
                ui::SparkCommand::Observe => {
                    println!(
                        "  local observations: {}",
                        if std::env::var("SPARK_OBSERVE").as_deref() == Ok("1") {
                            "ON (.spark/observations.jsonl, capped at 256 KB)"
                        } else {
                            "OFF (set SPARK_OBSERVE=1 for this run)"
                        }
                    );
                }
                ui::SparkCommand::Trace => {
                    println!("  trace_id: {}", evr_cfg.trace_id);
                    println!(
                        "  replay:   {}/v1/telemetry/traces/{}",
                        evr_cfg.base_url.trim_end_matches('/'),
                        evr_cfg.trace_id
                    );
                }
                ui::SparkCommand::Models => {
                    match evr_engine::EvrUniversalEngine::list_model_entries(&evr_cfg) {
                        Ok(models) => {
                            for m in models {
                                let mark = if m.id == evr_cfg.model { "▸" } else { " " };
                                let tag = if m.owned_by.is_empty() {
                                    String::new()
                                } else {
                                    format!(" [{}]", m.owned_by)
                                };
                                println!("  \x1b[38;5;214m{mark}\x1b[0m {}{tag}", m.id);
                            }
                        }
                        Err(_) => eprintln!("{}", ui::render_evr_unavailable(&evr_cfg.base_url)),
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
                            println!("{}", ui::render_model_switch_decision(&decision));
                            match switch_res {
                                Ok(Some((new_agent, new_worker))) => {
                                    agent = new_agent;
                                    _worker = new_worker;
                                }
                                Ok(None) => {}
                                Err(e) => eprintln!("  Model switch failed: {e}"),
                            }
                        }
                        Err(_) => eprintln!("{}", ui::render_evr_unavailable(&evr_cfg.base_url)),
                    }
                }
                ui::SparkCommand::Unknown(bad) => {
                    println!("  Unknown command '{bad}'. Type /help for available commands.");
                }
            }
            continue;
        }

        let (job_id, cancel) = match controller.try_begin_job() {
            Ok(pair) => pair,
            Err(msg) => {
                eprintln!("  {msg}");
                continue;
            }
        };
        if let Ok(mut guard) = shared_state.lock() {
            *guard = controller.state().label();
        }

        task_counter += 1;
        evr_cfg.task_id = format!("{}_t{}", evr_cfg.session_id, task_counter);
        agent.update_task_config(evr_cfg.clone());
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
                eprintln!("  [error] {e}");
                continue;
            }
        };

        let mut outcome = run_with_interrupt(
            session.run_until_yield(10),
            wait_for_ctrl_c(),
            &mut controller,
            &shared_state,
        )
        .await;
        while let Ok(AgentOutcome::NeedsClarification(q)) = outcome {
            println!("\n\x1b[38;5;220m[spark asks]:\x1b[0m {q}");
            print!("\x1b[38;5;214manswer»\x1b[0m ");
            io::stdout().flush()?;
            let mut ans = String::new();
            if io::stdin().read_line(&mut ans)? == 0 {
                outcome = Ok(AgentOutcome::Cancelled);
                break;
            }
            outcome = run_with_interrupt(
                session.resume(ans.trim(), 10),
                wait_for_ctrl_c(),
                &mut controller,
                &shared_state,
            )
            .await;
        }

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
                print_spark_response(&ans, &evr_cfg.trace_id, debug_mode);
            }
            Ok(AgentOutcome::Cancelled) => {
                controller.mark_failed(&job_id, "cancelled");
                println!("\n[Cancelled · {job_id}]");
            }
            Ok(AgentOutcome::NeedsClarification(q)) => {
                controller.mark_done(&job_id);
                println!("\n[Clarification]: {q}");
            }
            Err(e) => {
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    false,
                    session.verified(),
                    session.verifier_name(),
                );
                controller.mark_failed(&job_id, e.to_string());
                eprintln!("\n[Failed · {job_id}] {e}");
            }
        }
        drop(session);
        controller.return_to_idle();
        if let Ok(mut guard) = shared_state.lock() {
            *guard = controller.state().label();
        }
        println!(
            "\x1b[38;5;244m[{}]\x1b[0m",
            evr_engine::EvrUniversalEngine::fetch_footer_summary(&evr_cfg)
        );
    }
    rail_stop.store(true, Ordering::Relaxed);
    if is_tty {
        print!("\x1b[r\x1b[0m");
        let _ = io::stdout().flush();
    }
    Ok(())
}

// ==========================================
// 9. Comprehensive Contract Test Suite
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;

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
            }
            count
        });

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
}
