use crate::{LocalTool, PathSandbox};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::os::unix::process::ExitStatusExt;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncReadExt;

pub const DEFAULT_TIMEOUT_SECS: u64 = 114;
pub const MAX_OUTPUT_BYTES: usize = 31 * 1024; // 31,744 bytes (31 KiB)

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crates, offline-safe)
// ============================================================================

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let zeros = [0u8; 64];
            let pad = 64 - self.buf_len;
            self.update(&zeros[..pad]);
        }
        let zeros = [0u8; 56];
        let pad = 56 - self.buf_len;
        if pad > 0 {
            self.update(&zeros[..pad]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize_hex()
}

static TRACE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generates a UAI-1 compliant 32-char lowercase hex `trace_id` (`^[0-9a-f]{32}$`).
pub fn generate_trace_id_hex32() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let seq = TRACE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let digest = sha256_hex(format!("spark:{nanos}:{pid}:{seq}").as_bytes());
    digest[..32].to_string()
}

// ============================================================================
// Read Denylist & Canonical Artifact Path Helper
// ============================================================================

pub fn is_read_denied(rel: &str) -> bool {
    let normalized = rel.replace('\\', "/");
    let p = Path::new(&normalized);
    for comp in p.components() {
        if let Component::Normal(os) = comp {
            let s = os.to_string_lossy();
            if s == ".ssh" || s == ".evr" || s == "auth_token" {
                return true;
            }
            if s == ".env" || s.starts_with(".env.") {
                return true;
            }
            if s.ends_with(".pem") || s.ends_with(".key") {
                return true;
            }
        }
    }
    false
}

pub fn canonicalize_artifact_ref(workspace_root: &Path, rel: &str) -> String {
    let trimmed = rel.trim();
    if trimmed == "*" {
        return "*".to_string();
    }
    if trimmed.contains('\0') {
        return String::new();
    }
    let joined = workspace_root.join(trimmed);
    if let Ok(canon) = joined.canonicalize() {
        if let Ok(stripped) = canon.strip_prefix(workspace_root) {
            return stripped.to_string_lossy().replace('\\', "/");
        }
    }
    // For non-existent files (e.g. write_file creating a new file), canonicalize the nearest
    // existing parent directory and re-attach validated relative segments.
    let mut missing_tail: Vec<String> = Vec::new();
    let mut cur = joined.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        let s = name.to_string_lossy().to_string();
        if s == ".." || s == "." {
            return String::new();
        }
        missing_tail.push(s);
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    if let Ok(canon_parent) = cur.canonicalize() {
        if let Ok(base) = canon_parent.strip_prefix(workspace_root) {
            let mut full = base.to_path_buf();
            for seg in missing_tail.into_iter().rev() {
                full.push(seg);
            }
            return full.to_string_lossy().replace('\\', "/");
        }
    }
    trimmed.trim_start_matches("./").replace('\\', "/")
}

// ============================================================================
// Command Authorization Policy (Direct execve, Subcommand & Arg Validation)
// ============================================================================

const ALLOWED_PROGRAMS: &[&str] = &[
    "cargo", "go", "python3", "pytest", "git", "make", "rg", "brew",
];
const ALLOWED_BREW_SUBCOMMANDS: &[&str] = &["list", "info", "leaves", "--version"];
const ALLOWED_GIT_SUBCOMMANDS: &[&str] = &[
    "status",
    "diff",
    "log",
    "show",
    "branch",
    "rev-parse",
    "ls-files",
];

#[derive(Debug, Clone)]
pub struct CommandPolicyResult {
    pub allowed: bool,
    pub reason: String,
    pub verifier_role: bool,
    pub tool_class: &'static str,
    pub artifact_refs: Vec<String>,
}

pub fn authorize_command(argv: &[String], workspace_root: &Path) -> CommandPolicyResult {
    if argv.is_empty() {
        return CommandPolicyResult {
            allowed: false,
            reason: "empty argv".to_string(),
            verifier_role: false,
            tool_class: "diagnostic_readonly",
            artifact_refs: vec![],
        };
    }
    let prog = argv[0].trim();
    if prog.contains('/') || prog.contains('\\') {
        return CommandPolicyResult {
            allowed: false,
            reason: format!("program path not permitted (use bare name): {prog}"),
            verifier_role: false,
            tool_class: "diagnostic_readonly",
            artifact_refs: vec![],
        };
    }
    if !ALLOWED_PROGRAMS.contains(&prog) {
        return CommandPolicyResult {
            allowed: false,
            reason: format!("program '{prog}' is not in allowlist"),
            verifier_role: false,
            tool_class: "diagnostic_readonly",
            artifact_refs: vec![],
        };
    }

    // Reject path-traversal or denied sensitive targets in any argument.
    for arg in &argv[1..] {
        if arg == ".." || arg.starts_with("../") || arg.contains("/../") || arg.ends_with("/..") {
            return CommandPolicyResult {
                allowed: false,
                reason: format!("path traversal argument blocked: {arg}"),
                verifier_role: false,
                tool_class: "diagnostic_readonly",
                artifact_refs: vec![],
            };
        }
        if is_read_denied(arg) {
            return CommandPolicyResult {
                allowed: false,
                reason: format!("sensitive path argument blocked: {arg}"),
                verifier_role: false,
                tool_class: "diagnostic_readonly",
                artifact_refs: vec![],
            };
        }
    }

    match prog {
        "git" => {
            let Some(sub) = argv.get(1).map(|s| s.as_str()) else {
                return CommandPolicyResult {
                    allowed: false,
                    reason: "git requires an explicit read-only subcommand".to_string(),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            };
            if sub.starts_with('-') || !ALLOWED_GIT_SUBCOMMANDS.contains(&sub) {
                return CommandPolicyResult {
                    allowed: false,
                    reason: format!("git subcommand/flag '{sub}' is not permitted"),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            }
            for arg in &argv[1..] {
                if arg == "-c"
                    || arg.starts_with("-c=")
                    || arg == "--git-dir"
                    || arg == "--work-tree"
                {
                    return CommandPolicyResult {
                        allowed: false,
                        reason: format!("git flag '{arg}' is blocked"),
                        verifier_role: false,
                        tool_class: "diagnostic_readonly",
                        artifact_refs: vec![],
                    };
                }
            }
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: false,
                tool_class: "diagnostic_readonly",
                artifact_refs: vec!["*".to_string()],
            }
        }
        "rg" => {
            for arg in &argv[1..] {
                if arg == "--pre" || arg.starts_with("--pre=") || arg == "--pre-glob" || arg == "-z"
                {
                    return CommandPolicyResult {
                        allowed: false,
                        reason: format!("rg flag '{arg}' is blocked"),
                        verifier_role: false,
                        tool_class: "diagnostic_readonly",
                        artifact_refs: vec![],
                    };
                }
            }
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: false,
                tool_class: "diagnostic_readonly",
                artifact_refs: vec!["*".to_string()],
            }
        }
        "python3" => {
            let is_verifier = matches!(argv.get(1).map(|s| s.as_str()), Some("-m"))
                && matches!(
                    argv.get(2).map(|s| s.as_str()),
                    Some("unittest") | Some("pytest") | Some("py_compile")
                );
            if argv.get(1).map(|s| s.as_str()) == Some("-c") {
                return CommandPolicyResult {
                    allowed: false,
                    reason: "python3 -c inline code execution is blocked; run workspace scripts or -m unittest/py_compile".to_string(),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            }
            let refs = extract_artifact_refs(&argv[1..], workspace_root);
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: is_verifier,
                tool_class: if is_verifier {
                    "verifier"
                } else {
                    "diagnostic_readonly"
                },
                artifact_refs: if refs.is_empty() {
                    vec!["*".to_string()]
                } else {
                    refs
                },
            }
        }
        "pytest" => {
            let refs = extract_artifact_refs(&argv[1..], workspace_root);
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: true,
                tool_class: "verifier",
                artifact_refs: if refs.is_empty() {
                    vec!["*".to_string()]
                } else {
                    refs
                },
            }
        }
        "cargo" => {
            let sub = argv.get(1).map(|s| s.as_str()).unwrap_or("");
            let is_verifier = matches!(sub, "test" | "check" | "clippy");
            if !matches!(sub, "test" | "check" | "clippy" | "build" | "fmt") {
                return CommandPolicyResult {
                    allowed: false,
                    reason: format!("cargo subcommand '{sub}' is not permitted"),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            }
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: is_verifier,
                tool_class: if is_verifier { "verifier" } else { "mutating" },
                artifact_refs: vec!["*".to_string()],
            }
        }
        "go" => {
            let sub = argv.get(1).map(|s| s.as_str()).unwrap_or("");
            let is_verifier = matches!(sub, "test" | "vet");
            if !matches!(sub, "test" | "vet" | "build" | "fmt") {
                return CommandPolicyResult {
                    allowed: false,
                    reason: format!("go subcommand '{sub}' is not permitted"),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            }
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: is_verifier,
                tool_class: if is_verifier { "verifier" } else { "mutating" },
                artifact_refs: vec!["*".to_string()],
            }
        }
        "make" => CommandPolicyResult {
            allowed: true,
            reason: "ok".to_string(),
            verifier_role: argv.iter().any(|a| a == "test" || a == "check"),
            tool_class: if argv.iter().any(|a| a == "test" || a == "check") {
                "verifier"
            } else {
                "mutating"
            },
            artifact_refs: vec!["*".to_string()],
        },
        "brew" => {
            let Some(sub) = argv.get(1).map(|s| s.as_str()) else {
                return CommandPolicyResult {
                    allowed: false,
                    reason: "brew requires an explicit read-only subcommand (list, info, leaves, --version)".to_string(),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            };
            if !ALLOWED_BREW_SUBCOMMANDS.contains(&sub) {
                return CommandPolicyResult {
                    allowed: false,
                    reason: format!("brew subcommand '{sub}' is not permitted"),
                    verifier_role: false,
                    tool_class: "diagnostic_readonly",
                    artifact_refs: vec![],
                };
            }
            for arg in &argv[2..] {
                if matches!(arg.as_str(), "--eval-all" | "--fetch-head" | "--analytics") {
                    return CommandPolicyResult {
                        allowed: false,
                        reason: format!("brew flag '{arg}' is blocked"),
                        verifier_role: false,
                        tool_class: "diagnostic_readonly",
                        artifact_refs: vec![],
                    };
                }
            }
            CommandPolicyResult {
                allowed: true,
                reason: "ok".to_string(),
                verifier_role: false,
                tool_class: "diagnostic_readonly",
                artifact_refs: vec![],
            }
        }
        _ => CommandPolicyResult {
            allowed: false,
            reason: "denied by default".to_string(),
            verifier_role: false,
            tool_class: "diagnostic_readonly",
            artifact_refs: vec![],
        },
    }
}

fn extract_artifact_refs(args: &[String], workspace_root: &Path) -> Vec<String> {
    let mut refs = Vec::new();
    for a in args {
        if a.starts_with('-') {
            continue;
        }
        if a.ends_with(".py") || a.ends_with(".rs") || a.ends_with(".go") {
            refs.push(canonicalize_artifact_ref(workspace_root, a));
        }
    }
    refs
}

// ============================================================================
// Subprocess Metadata & Concurrent Stream Draining
// ============================================================================

#[derive(Debug, Clone)]
pub struct CommandExecutionMeta {
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub termination_reason: String,
    pub duration_ms: u64,
    pub timeout_ms: u64,
    pub timed_out: bool,
    pub stdout_bytes_captured: usize,
    pub stdout_bytes_seen: usize,
    pub stderr_bytes_captured: usize,
    pub stderr_bytes_seen: usize,
    pub truncated: bool,
    pub stdout_hash_scope: String,
    pub stderr_hash_scope: String,
    pub stdout_sha256: String,
    pub stderr_sha256: String,
    pub success: Option<bool>,
    pub verifier_role: bool,
    pub tool_class: String,
    pub artifact_refs: Vec<String>,
    /// Captured preview returned to the LLM only (NEVER emitted in `tool.completed`).
    pub captured_output_for_model: String,
}

impl CommandExecutionMeta {
    /// Strict UAI-1 Contract 4 metadata-only JSON (ZERO raw stdout/stderr/output fields).
    pub fn to_completed_metadata(&self) -> Value {
        json!({
            "tool_class": self.tool_class,
            "verifier_role": self.verifier_role,
            "artifact_refs": self.artifact_refs,
            "exit_code": self.exit_code,
            "signal": self.signal,
            "timeout_ms": self.timeout_ms,
            "timed_out": self.timed_out,
            "termination_reason": self.termination_reason,
            "duration_ms": self.duration_ms,
            "stdout_bytes_captured": self.stdout_bytes_captured,
            "stdout_bytes_seen": self.stdout_bytes_seen,
            "stderr_bytes_captured": self.stderr_bytes_captured,
            "stderr_bytes_seen": self.stderr_bytes_seen,
            "truncated": self.truncated,
            "stdout_hash_scope": self.stdout_hash_scope,
            "stderr_hash_scope": self.stderr_hash_scope,
            "stdout_sha256": self.stdout_sha256,
            "stderr_sha256": self.stderr_sha256,
            "success": self.success,
            "redaction_applied": true,
        })
    }
}

struct StreamDrain {
    captured: Vec<u8>,
    bytes_seen: usize,
    sha256: String,
    complete: bool,
}

async fn drain_stream<R: tokio::io::AsyncRead + Unpin>(mut reader: R, cap: usize) -> StreamDrain {
    let mut hasher = Sha256Hasher::new();
    let mut captured = Vec::new();
    let mut bytes_seen: usize = 0;
    let mut buf = [0u8; 4096];
    let mut complete = true;
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                bytes_seen += n;
                hasher.update(&buf[..n]);
                if captured.len() < cap {
                    let take = (cap - captured.len()).min(n);
                    captured.extend_from_slice(&buf[..take]);
                }
            }
            Err(_) => {
                complete = false;
                break;
            }
        }
    }
    StreamDrain {
        captured,
        bytes_seen,
        sha256: hasher.finalize_hex(),
        complete,
    }
}

/// Deterministic environment allowlist (`ENV-001`) injected after `Command::env_clear()`.
pub fn confined_env_allowlist(job_tmpdir: &Path) -> [(&'static str, String); 5] {
    [
        (
            "PATH",
            "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".to_string(),
        ),
        ("TMPDIR", job_tmpdir.to_string_lossy().to_string()),
        ("PYTHONNOUSERSITE", "1".to_string()),
        ("PYTHONSAFEPATH", "1".to_string()),
        ("PYTHONDONTWRITEBYTECODE", "1".to_string()),
    ]
}

/// Builds a hardened macOS Seatbelt profile (`ISO-001`) using parameterized `(param "JOB_TMPDIR")`
/// with no global temp/cache wildcards, while preserving Python/dyld startup paths.
pub fn build_seatbelt_profile(workspace_root: &Path) -> String {
    let ws = workspace_root.to_string_lossy().replace('"', "\\\"");
    let home = std::env::var("HOME")
        .unwrap_or_default()
        .replace('"', "\\\"");
    let mut read_denies = String::new();
    if !home.is_empty() {
        read_denies.push_str(&format!(
            "(deny file-read* (subpath \"{home}/.ssh\") (subpath \"{home}/.evr\") (subpath \"{home}/.aws\"))\n"
        ));
    }
    format!(
        "(version 1)\n\
         (allow default)\n\
         (deny network*)\n\
         {read_denies}\
         (deny file-read* (subpath \"{ws}/.git/hooks\"))\n\
         (deny file-write*)\n\
         (allow file-read-metadata)\n\
         (allow file-read* (subpath \"/System/Cryptexes\") (literal \"/dev/null\") (literal \"/dev/urandom\"))\n\
         (allow file-read* file-write* (subpath (param \"JOB_TMPDIR\")))\n\
         (allow file-write* (subpath \"{ws}\") (literal \"/dev/null\"))\n"
    )
}

struct JobTmpDirGuard {
    path: PathBuf,
}

impl JobTmpDirGuard {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!(
            "spark_job_{}_{}",
            std::process::id(),
            TRACE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("Failed to create JOB_TMPDIR at {}", dir.display()))?;
        let canon = dir.canonicalize().unwrap_or(dir);
        Ok(Self { path: canon })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for JobTmpDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn spawn_confined_command(
    argv: &[String],
    workspace_root: &Path,
    job_tmpdir: &Path,
    use_os_sandbox: bool,
) -> Result<tokio::process::Child> {
    let mut cmd = if use_os_sandbox
        && cfg!(target_os = "macos")
        && Path::new("/usr/bin/sandbox-exec").is_file()
    {
        let mut c = tokio::process::Command::new("/usr/bin/sandbox-exec");
        c.arg("-D")
            .arg(format!("JOB_TMPDIR={}", job_tmpdir.display()))
            .arg("-p")
            .arg(build_seatbelt_profile(workspace_root));
        c.arg(&argv[0]);
        c.args(&argv[1..]);
        c
    } else {
        let mut c = tokio::process::Command::new(&argv[0]);
        c.args(&argv[1..]);
        c
    };

    cmd.current_dir(workspace_root).env_clear();
    for (k, v) in confined_env_allowlist(job_tmpdir) {
        cmd.env(k, v);
    }
    if argv.first().map(|s| s.as_str()) == Some("brew") {
        // Homebrew requires HOME to be set; point it strictly at the ephemeral job temp dir
        // and disable auto-update/analytics so read-only queries stay offline and quiet.
        cmd.env("HOME", job_tmpdir)
            .env("HOMEBREW_NO_AUTO_UPDATE", "1")
            .env("HOMEBREW_NO_ENV_HINTS", "1")
            .env("HOMEBREW_NO_ANALYTICS", "1");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // Explicitly isolate process group (setpgid) and sanitize inherited FDs (>= 3) before execve.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let max_fd = libc::sysconf(libc::_SC_OPEN_MAX);
            let upper = if max_fd > 3 && max_fd < 4096 {
                max_fd as i32
            } else {
                256
            };
            for fd in 3..upper {
                let _ = libc::close(fd);
            }
            Ok(())
        });
    }

    cmd.spawn()
        .with_context(|| format!("Failed to spawn '{}'", argv[0]))
}

pub async fn execute_confined_command(
    argv: &[String],
    workspace_root: &Path,
    timeout_secs: u64,
    use_os_sandbox: bool,
) -> Result<CommandExecutionMeta> {
    execute_confined_command_cancellable(argv, workspace_root, timeout_secs, use_os_sandbox, None)
        .await
}

pub async fn execute_confined_command_cancellable(
    argv: &[String],
    workspace_root: &Path,
    timeout_secs: u64,
    use_os_sandbox: bool,
    cancel: Option<&AtomicBool>,
) -> Result<CommandExecutionMeta> {
    let policy = authorize_command(argv, workspace_root);
    if !policy.allowed {
        return Err(anyhow!("BLOCKED: {}", policy.reason));
    }

    let job_tmpdir = JobTmpDirGuard::create()?;
    let timeout_ms = timeout_secs.clamp(1, DEFAULT_TIMEOUT_SECS) * 1000;
    let started = Instant::now();
    let mut child =
        spawn_confined_command(argv, workspace_root, job_tmpdir.path(), use_os_sandbox)?;

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("missing stdout pipe"))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("missing stderr pipe"))?;

    let out_task = tokio::spawn(drain_stream(stdout_pipe, MAX_OUTPUT_BYTES));
    let err_task = tokio::spawn(drain_stream(stderr_pipe, MAX_OUTPUT_BYTES));

    enum WaitOutcome {
        Exited(std::io::Result<std::process::ExitStatus>),
        TimedOut,
        Cancelled,
    }

    let wait_outcome = {
        let cancel_fut = async {
            match cancel {
                Some(flag) => {
                    while !flag.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                }
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            biased;
            _ = cancel_fut => WaitOutcome::Cancelled,
            res = tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait()) => {
                match res {
                    Ok(status_res) => WaitOutcome::Exited(status_res),
                    Err(_) => WaitOutcome::TimedOut,
                }
            }
        }
    };

    let (exit_code, signal, termination_reason, timed_out) = match wait_outcome {
        WaitOutcome::Exited(Ok(status)) => {
            if let Some(code) = status.code() {
                (Some(code), None, "exit".to_string(), false)
            } else if let Some(sig) = status.signal() {
                (None, Some(sig), "signal".to_string(), false)
            } else {
                (None, None, "signal".to_string(), false)
            }
        }
        WaitOutcome::Exited(Err(e)) => return Err(anyhow!("wait error: {e}")),
        WaitOutcome::TimedOut | WaitOutcome::Cancelled => {
            let is_timeout = matches!(wait_outcome, WaitOutcome::TimedOut);
            // Kill the entire process group so grandchild processes cannot survive timeout/cancellation or hold pipes open.
            if let Some(pid) = child.id() {
                unsafe {
                    let _ = libc::killpg(pid as libc::pid_t, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            (
                None,
                Some(libc::SIGKILL),
                if is_timeout { "timeout" } else { "cancelled" }.to_string(),
                is_timeout,
            )
        }
    };

    let out_drain = tokio::time::timeout(Duration::from_secs(2), out_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or(StreamDrain {
            captured: Vec::new(),
            bytes_seen: 0,
            sha256: sha256_hex(b""),
            complete: false,
        });
    let err_drain = tokio::time::timeout(Duration::from_secs(2), err_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or(StreamDrain {
            captured: Vec::new(),
            bytes_seen: 0,
            sha256: sha256_hex(b""),
            complete: false,
        });

    let duration_ms = started.elapsed().as_millis() as u64;
    let truncated = timed_out
        || out_drain.bytes_seen > out_drain.captured.len()
        || err_drain.bytes_seen > err_drain.captured.len();
    let success = Some(!timed_out && exit_code == Some(0));

    let stdout_str = String::from_utf8_lossy(&out_drain.captured);
    let stderr_str = String::from_utf8_lossy(&err_drain.captured);
    let combined = if stderr_str.is_empty() {
        format!("[exit_code={exit_code:?} duration_ms={duration_ms}]\n{stdout_str}")
    } else {
        format!("[exit_code={exit_code:?} duration_ms={duration_ms}]\nSTDOUT:\n{stdout_str}\nSTDERR:\n{stderr_str}")
    };

    Ok(CommandExecutionMeta {
        exit_code,
        signal,
        termination_reason,
        duration_ms,
        timeout_ms,
        timed_out,
        stdout_bytes_captured: out_drain.captured.len(),
        stdout_bytes_seen: out_drain.bytes_seen,
        stderr_bytes_captured: err_drain.captured.len(),
        stderr_bytes_seen: err_drain.bytes_seen,
        truncated,
        stdout_hash_scope: if timed_out || !out_drain.complete {
            "partial_timeout"
        } else {
            "full_stream"
        }
        .to_string(),
        stderr_hash_scope: if timed_out || !err_drain.complete {
            "partial_timeout"
        } else {
            "full_stream"
        }
        .to_string(),
        stdout_sha256: out_drain.sha256,
        stderr_sha256: err_drain.sha256,
        success,
        verifier_role: policy.verifier_role,
        tool_class: policy.tool_class.to_string(),
        artifact_refs: policy.artifact_refs,
        captured_output_for_model: combined,
    })
}

// ============================================================================
// New B2 Tools: run_command, edit_file, list_dir, grep
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunCommandArgs {
    argv: Vec<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

pub struct ScopedRunCommand {
    workspace_root: PathBuf,
    use_os_sandbox: bool,
}

impl ScopedRunCommand {
    pub fn new(workspace_root: PathBuf, use_os_sandbox: bool) -> Self {
        Self {
            workspace_root,
            use_os_sandbox,
        }
    }
}

#[async_trait]
impl LocalTool for ScopedRunCommand {
    fn name(&self) -> &'static str {
        "run_command"
    }
    fn description(&self) -> &'static str {
        "Run an allowlisted command directly (no shell) inside workspace (e.g. git status, cargo test, python3 -m unittest, brew list). Args: {\"argv\": [\"python3\", \"-m\", \"unittest\", \"-v\", \"test_file.py\"]}"
    }
    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: RunCommandArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid run_command args: {e}"))?;
        let meta = execute_confined_command(
            &parsed.argv,
            &self.workspace_root,
            parsed.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS),
            self.use_os_sandbox,
        )
        .await?;
        Ok(meta.captured_output_for_model)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EditFileArgs {
    path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    expected_sha256: Option<String>,
}

pub struct ScopedEditFile {
    sandbox: Arc<PathSandbox>,
    _workspace_root: PathBuf,
}

impl ScopedEditFile {
    pub fn new(sandbox: Arc<PathSandbox>, workspace_root: PathBuf) -> Self {
        Self {
            sandbox,
            _workspace_root: workspace_root,
        }
    }
}

#[async_trait]
impl LocalTool for ScopedEditFile {
    fn name(&self) -> &'static str {
        "edit_file"
    }
    fn description(&self) -> &'static str {
        "Replace a unique exact substring in a workspace file atomically. Args: {\"path\": \"file.py\", \"old_string\": \"...\", \"new_string\": \"...\"}"
    }
    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: EditFileArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid edit_file args: {e}"))?;
        if is_read_denied(&parsed.path) {
            return Err(anyhow!("Access denied to sensitive path: {}", parsed.path));
        }
        let mut content = String::new();
        {
            use std::io::Read as _;
            let mut f = self.sandbox.open_read(&parsed.path)?;
            f.read_to_string(&mut content)?;
        }
        if let Some(exp) = &parsed.expected_sha256 {
            let actual = sha256_hex(content.as_bytes());
            if !actual.eq_ignore_ascii_case(exp.trim()) {
                return Err(anyhow!(
                    "stale patch rejected for '{}': expected sha256={}, actual={}",
                    parsed.path,
                    exp.trim(),
                    actual
                ));
            }
        }
        let count = content.matches(&parsed.old_string).count();
        if count == 0 {
            return Err(anyhow!("old_string not found in '{}'", parsed.path));
        }
        if count > 1 {
            return Err(anyhow!(
                "old_string matched {count} times in '{}'; provide more context for a unique match",
                parsed.path
            ));
        }
        let updated = content.replacen(&parsed.old_string, &parsed.new_string, 1);
        self.sandbox
            .write_atomic(&parsed.path, updated.as_bytes())?;
        Ok(format!(
            "Atomically patched '{}' ({} bytes, sha256={})",
            parsed.path,
            updated.len(),
            &sha256_hex(updated.as_bytes())[..16]
        ))
    }
}

/// Resolves a workspace-relative path while rejecting absolute paths, `..` traversal, NUL bytes,
/// and any symlink component along the path.
fn resolve_confined_no_symlink(workspace_root: &Path, rel: &str) -> Result<PathBuf> {
    if rel.contains('\0') || Path::new(rel).is_absolute() || rel.starts_with('/') {
        return Err(anyhow!("Absolute or invalid paths are prohibited: {rel}"));
    }
    let mut cur = workspace_root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur)
                    .with_context(|| format!("Path not found: {rel}"))?;
                if meta.file_type().is_symlink() {
                    return Err(anyhow!("Symlink component rejected: {rel}"));
                }
            }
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
    let canon = cur.canonicalize()?;
    if !canon.starts_with(workspace_root) {
        return Err(anyhow!("Sandbox escape attempt detected"));
    }
    Ok(canon)
}

fn cap_tool_output(text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n... [truncated at {} bytes]", &text[..end], max_bytes)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDirArgs {
    #[serde(default)]
    path: Option<String>,
}

pub struct ScopedListDir {
    workspace_root: PathBuf,
}

impl ScopedListDir {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self { workspace_root }
    }
}

#[async_trait]
impl LocalTool for ScopedListDir {
    fn name(&self) -> &'static str {
        "list_dir"
    }
    fn description(&self) -> &'static str {
        "List files and directories inside workspace. Args: {\"path\": \".\"}"
    }
    fn requires_approval(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: ListDirArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid list_dir args: {e}"))?;
        let rel = parsed.path.unwrap_or_else(|| ".".to_string());
        if is_read_denied(&rel) {
            return Err(anyhow!("Access denied to sensitive path: {rel}"));
        }
        let target = resolve_confined_no_symlink(&self.workspace_root, &rel)?;
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(&target)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if is_read_denied(&name) {
                continue;
            }
            let ft = entry.file_type()?;
            if ft.is_symlink() {
                continue;
            }
            let suffix = if ft.is_dir() { "/" } else { "" };
            entries.push(format!("{name}{suffix}"));
        }
        entries.sort();
        Ok(cap_tool_output(entries.join("\n"), MAX_OUTPUT_BYTES))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
}

pub struct ScopedGrep {
    workspace_root: PathBuf,
}

impl ScopedGrep {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self { workspace_root }
    }
}

#[async_trait]
impl LocalTool for ScopedGrep {
    fn name(&self) -> &'static str {
        "grep"
    }
    fn description(&self) -> &'static str {
        "Search workspace files for a substring. Args: {\"pattern\": \"def foo\", \"path\": \".\"}"
    }
    fn requires_approval(&self) -> bool {
        false
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: GrepArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid grep args: {e}"))?;
        let rel = parsed.path.unwrap_or_else(|| ".".to_string());
        if is_read_denied(&rel) {
            return Err(anyhow!("Access denied to sensitive path: {rel}"));
        }
        let target = resolve_confined_no_symlink(&self.workspace_root, &rel)?;
        let mut matches = Vec::new();
        collect_grep(
            &self.workspace_root,
            &target,
            &parsed.pattern,
            &mut matches,
            0,
        )?;
        if matches.is_empty() {
            Ok("No matches found.".to_string())
        } else {
            Ok(cap_tool_output(matches.join("\n"), MAX_OUTPUT_BYTES))
        }
    }
}

fn collect_grep(
    root: &Path,
    dir: &Path,
    pattern: &str,
    out: &mut Vec<String>,
    depth: usize,
) -> Result<()> {
    if depth > 6 || out.len() >= 100 {
        return Ok(());
    }
    if dir.is_file() {
        let rel = dir
            .strip_prefix(root)
            .unwrap_or(dir)
            .to_string_lossy()
            .to_string();
        if is_read_denied(&rel) {
            return Ok(());
        }
        if let Ok(text) = std::fs::read_to_string(dir) {
            for (idx, line) in text.lines().enumerate() {
                if line.contains(pattern) {
                    out.push(format!("{rel}:{}: {}", idx + 1, line));
                    if out.len() >= 100 {
                        break;
                    }
                }
            }
        }
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name == ".git" || name == "target" || name == "node_modules" || is_read_denied(&name) {
            continue;
        }
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            collect_grep(root, &p, pattern, out, depth + 1)?;
        } else if ft.is_file() {
            collect_grep(root, &p, pattern, out, depth + 1)?;
        }
    }
    Ok(())
}
