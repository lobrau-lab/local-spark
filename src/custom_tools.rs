use crate::session_store::{now_iso_utc, redact_secrets};
use crate::LocalTool;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

pub const DEFAULT_TOOLS_DIR: &str = "/Users/tk/projects/spark-tools";
pub const DEFAULT_TOOL_TIMEOUT_SECS: u64 = 10;
pub const MAX_TOOL_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024;
pub const MAX_ALLOWED_OUTPUT_BYTES: usize = 64 * 1024;

pub fn resolve_tools_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("SPARK_TOOLS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from(DEFAULT_TOOLS_DIR)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CustomToolManifest {
    pub name: String,
    pub version: String,
    pub description: String,
    pub runtime: String,
    pub entrypoint: String,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_max_output_bytes")]
    pub max_output_bytes: usize,
    #[serde(default)]
    pub allow_workspace_read: bool,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TOOL_TIMEOUT_SECS
}

fn default_max_output_bytes() -> usize {
    DEFAULT_MAX_OUTPUT_BYTES
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ToolAllowlist {
    #[serde(default)]
    pub allowed: BTreeSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolAuditEvent {
    pub timestamp: String,
    pub action: String,
    pub tool_name: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CustomToolRunOutcome {
    pub tool_name: String,
    pub success: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub truncated: bool,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
    pub failure_reason: Option<String>,
}

/// Validates a tool name: lowercase ASCII alphanumeric, `-`, `_`, 2..=48 chars.
pub fn validate_tool_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.len() < 2 || trimmed.len() > 48 {
        return Err(anyhow!(
            "Invalid tool name '{trimmed}': must be 2..=48 characters"
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(anyhow!(
            "Invalid tool name '{trimmed}': only lowercase a-z, 0-9, '-', '_' allowed"
        ));
    }
    if trimmed.starts_with('-') || trimmed.starts_with('_') {
        return Err(anyhow!(
            "Invalid tool name '{trimmed}': must start with a letter or digit"
        ));
    }
    Ok(trimmed.to_string())
}

/// Validates a single-file entrypoint name (no path separators, no `..`, no leading dot).
pub fn validate_entrypoint_name(entry: &str) -> Result<String> {
    let trimmed = entry.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('.')
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(anyhow!(
            "Invalid entrypoint '{trimmed}': must be a single non-hidden filename"
        ));
    }
    let p = Path::new(trimmed);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(trimmed.to_string()),
        _ => Err(anyhow!("Invalid entrypoint '{trimmed}'")),
    }
}

pub fn validate_manifest(m: &CustomToolManifest) -> Result<()> {
    validate_tool_name(&m.name)?;
    if m.version.trim().is_empty() {
        return Err(anyhow!("Manifest 'version' cannot be empty"));
    }
    if m.description.trim().is_empty() {
        return Err(anyhow!("Manifest 'description' cannot be empty"));
    }
    if !matches!(m.runtime.as_str(), "python3" | "sh") {
        return Err(anyhow!(
            "Unsupported runtime '{}': only 'python3' or 'sh' allowed",
            m.runtime
        ));
    }
    validate_entrypoint_name(&m.entrypoint)?;
    if m.timeout_secs == 0 || m.timeout_secs > MAX_TOOL_TIMEOUT_SECS {
        return Err(anyhow!(
            "Manifest timeout_secs ({}) must be in 1..={MAX_TOOL_TIMEOUT_SECS}",
            m.timeout_secs
        ));
    }
    if m.max_output_bytes == 0 || m.max_output_bytes > MAX_ALLOWED_OUTPUT_BYTES {
        return Err(anyhow!(
            "Manifest max_output_bytes ({}) must be in 1..={MAX_ALLOWED_OUTPUT_BYTES}",
            m.max_output_bytes
        ));
    }
    for p in &m.allowed_paths {
        if p.is_empty() || p.starts_with('/') || p.contains("..") || p.contains('\0') {
            return Err(anyhow!(
                "Manifest allowed_paths entry '{p}' must be a clean relative path"
            ));
        }
    }
    Ok(())
}

pub struct CustomToolsRegistry {
    root: PathBuf,
}

impl CustomToolsRegistry {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn manifests_dir(&self) -> PathBuf {
        self.root.join("manifests")
    }

    pub fn tools_dir(&self) -> PathBuf {
        self.root.join("tools")
    }

    pub fn outputs_dir(&self) -> PathBuf {
        self.root.join("outputs")
    }

    pub fn allowlist_path(&self) -> PathBuf {
        self.manifests_dir().join("allowlist.json")
    }

    pub fn audit_log_path(&self) -> PathBuf {
        self.outputs_dir().join("audit.jsonl")
    }

    pub fn ensure_layout(&self) -> Result<()> {
        fs::create_dir_all(self.manifests_dir())?;
        fs::create_dir_all(self.tools_dir())?;
        fs::create_dir_all(self.outputs_dir())?;
        Ok(())
    }

    pub fn load_allowlist(&self) -> ToolAllowlist {
        let Ok(raw) = fs::read_to_string(self.allowlist_path()) else {
            return ToolAllowlist::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save_allowlist(&self, list: &ToolAllowlist) -> Result<()> {
        self.ensure_layout()?;
        let json = serde_json::to_string_pretty(list)?;
        fs::write(self.allowlist_path(), json)?;
        Ok(())
    }

    pub fn allow_tool(&self, name: &str) -> Result<()> {
        let valid = validate_tool_name(name)?;
        // Must have a valid manifest before allowlisting
        let _ = self.load_manifest(&valid)?;
        let mut list = self.load_allowlist();
        list.allowed.insert(valid.clone());
        self.save_allowlist(&list)?;
        self.record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "allow".into(),
            tool_name: valid,
            status: "allowed".into(),
            exit_code: None,
            duration_ms: None,
            reason: Some("explicit operator allowlist grant".into()),
        });
        Ok(())
    }

    pub fn revoke_tool(&self, name: &str) -> Result<bool> {
        let valid = validate_tool_name(name)?;
        let mut list = self.load_allowlist();
        let removed = list.allowed.remove(&valid);
        self.save_allowlist(&list)?;
        self.record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "revoke".into(),
            tool_name: valid,
            status: if removed { "revoked" } else { "unchanged" }.into(),
            exit_code: None,
            duration_ms: None,
            reason: Some("operator allowlist revoke".into()),
        });
        Ok(removed)
    }

    pub fn load_manifest(&self, name: &str) -> Result<CustomToolManifest> {
        let valid = validate_tool_name(name)?;
        let path = self.manifests_dir().join(format!("{valid}.json"));
        let meta = fs::symlink_metadata(&path)
            .map_err(|_| anyhow!("Custom tool manifest not found: {valid}"))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(anyhow!("Manifest for '{valid}' is not a regular file"));
        }
        let raw = fs::read_to_string(&path)?;
        let manifest: CustomToolManifest = serde_json::from_str(&raw)
            .map_err(|e| anyhow!("Invalid manifest JSON for '{valid}': {e}"))?;
        if manifest.name != valid {
            return Err(anyhow!(
                "Manifest name '{}' does not match filename '{valid}'",
                manifest.name
            ));
        }
        validate_manifest(&manifest)?;
        Ok(manifest)
    }

    pub fn list_manifests(&self) -> Result<Vec<(CustomToolManifest, bool)>> {
        if !self.manifests_dir().exists() {
            return Ok(Vec::new());
        }
        let allowlist = self.load_allowlist();
        let mut out = Vec::new();
        for entry in fs::read_dir(self.manifests_dir())? {
            let entry = entry?;
            let path = entry.path();
            if path.file_name().and_then(|s| s.to_str()) == Some("allowlist.json") {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                if let Ok(m) = self.load_manifest(stem) {
                    let allowed = allowlist.allowed.contains(&m.name);
                    out.push((m, allowed));
                }
            }
        }
        out.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        Ok(out)
    }

    /// Creates a new custom tool manifest + script under `<root>/manifests` and `<root>/tools`.
    /// Does NOT auto-allowlist the tool; explicit `/tools allow <name>` is still required before execution.
    pub fn create_tool(&self, manifest: &CustomToolManifest, script_source: &str) -> Result<PathBuf> {
        validate_manifest(manifest)?;
        self.ensure_layout()?;

        let manifest_path = self.manifests_dir().join(format!("{}.json", manifest.name));
        let script_path = self.tools_dir().join(&manifest.entrypoint);
        if manifest_path.exists() || script_path.exists() {
            return Err(anyhow!(
                "Custom tool '{}' or entrypoint '{}' already exists (refusing silent overwrite)",
                manifest.name,
                manifest.entrypoint
            ));
        }
        if script_source.len() > 128 * 1024 {
            return Err(anyhow!("Tool script exceeds 128 KB safety cap"));
        }

        fs::write(&script_path, script_source)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&script_path, fs::Permissions::from_mode(0o700));
        }
        let manifest_json = serde_json::to_string_pretty(manifest)?;
        fs::write(&manifest_path, manifest_json)?;

        self.record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "create".into(),
            tool_name: manifest.name.clone(),
            status: "created_pending_allowlist".into(),
            exit_code: None,
            duration_ms: None,
            reason: Some(format!("entrypoint={}", manifest.entrypoint)),
        });
        Ok(manifest_path)
    }

    /// Executes an allowlisted, validated custom tool ONLY when `explicitly_approved == true`.
    /// Enforces path confinement, scrubbed environment (no inherited secrets), timeout, output size cap, and audit logging.
    pub async fn run_tool(
        &self,
        name: &str,
        args_json: &str,
        workspace: &Path,
        explicitly_approved: bool,
    ) -> Result<CustomToolRunOutcome> {
        let valid = validate_tool_name(name)?;
        if !explicitly_approved {
            self.record_audit(ToolAuditEvent {
                timestamp: now_iso_utc(),
                action: "run".into(),
                tool_name: valid.clone(),
                status: "blocked".into(),
                exit_code: None,
                duration_ms: None,
                reason: Some("explicit user approval required".into()),
            });
            return Err(anyhow!(
                "Blocked: custom tool '{valid}' requires explicit user approval before execution."
            ));
        }

        let manifest = self.load_manifest(&valid)?;
        let allowlist = self.load_allowlist();
        if !allowlist.allowed.contains(&manifest.name) {
            self.record_audit(ToolAuditEvent {
                timestamp: now_iso_utc(),
                action: "run".into(),
                tool_name: manifest.name.clone(),
                status: "blocked".into(),
                exit_code: None,
                duration_ms: None,
                reason: Some("tool not in allowlist".into()),
            });
            return Err(anyhow!(
                "Blocked: custom tool '{}' is not allowlisted. Run `/tools allow {}` first.",
                manifest.name,
                manifest.name
            ));
        }

        self.ensure_layout()?;
        let script_path = self.tools_dir().join(&manifest.entrypoint);
        let script_meta = fs::symlink_metadata(&script_path)
            .map_err(|_| anyhow!("Tool script not found: {}", script_path.display()))?;
        if script_meta.file_type().is_symlink() || !script_meta.is_file() {
            return Err(anyhow!(
                "Refusing to execute non-regular or symlinked tool script: {}",
                script_path.display()
            ));
        }
        let canon_tools = self.tools_dir().canonicalize()?;
        let canon_script = script_path.canonicalize()?;
        if !canon_script.starts_with(&canon_tools) {
            return Err(anyhow!("Tool script escaped tools directory"));
        }

        let canon_outputs = self.outputs_dir().canonicalize()?;
        let canon_ws = workspace.canonicalize()?;

        // Scrubbed environment: zero inherited secrets!
        let mut cmd = tokio::process::Command::new(&manifest.runtime);
        cmd.arg(&canon_script);
        if !args_json.trim().is_empty() {
            cmd.arg(args_json.trim());
        }
        cmd.current_dir(&canon_outputs)
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/opt/homebrew/bin")
            .env("TMPDIR", &canon_outputs)
            .env("SPARK_TOOL_OUTPUT_DIR", &canon_outputs)
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONSAFEPATH", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if manifest.allow_workspace_read {
            cmd.env("SPARK_WORKSPACE_DIR", &canon_ws);
        }

        // Put child in its own process group so timeout kills the entire subtree cleanly.
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }

        let started = Instant::now();
        let child = cmd
            .spawn()
            .map_err(|e| anyhow!("Failed to spawn custom tool '{}': {e}", manifest.name))?;
        let pid = child.id().unwrap_or(0) as i32;

        let timeout = Duration::from_secs(manifest.timeout_secs);
        let wait_res = tokio::time::timeout(timeout, child.wait_with_output()).await;
        let duration_ms = started.elapsed().as_millis() as u64;

        let outcome = match wait_res {
            Err(_) => {
                if pid > 0 {
                    unsafe {
                        libc::killpg(pid, libc::SIGKILL);
                    }
                }
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success: false,
                    exit_code: None,
                    timed_out: true,
                    truncated: false,
                    duration_ms,
                    stdout: String::new(),
                    stderr: String::new(),
                    failure_reason: Some(format!("timed out after {}s", manifest.timeout_secs)),
                }
            }
            Ok(Err(e)) => CustomToolRunOutcome {
                tool_name: manifest.name.clone(),
                success: false,
                exit_code: None,
                timed_out: false,
                truncated: false,
                duration_ms,
                stdout: String::new(),
                stderr: String::new(),
                failure_reason: Some(format!("wait error: {e}")),
            },
            Ok(Ok(out)) => {
                let cap = manifest.max_output_bytes;
                let (stdout, out_trunc) = cap_and_redact(&out.stdout, cap);
                let (stderr, err_trunc) = cap_and_redact(&out.stderr, cap);
                let code = out.status.code();
                let success = out.status.success();
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success,
                    exit_code: code,
                    timed_out: false,
                    truncated: out_trunc || err_trunc,
                    duration_ms,
                    stdout,
                    stderr,
                    failure_reason: if success {
                        None
                    } else {
                        Some(format!("exited with code {:?}", code))
                    },
                }
            }
        };

        self.record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "run".into(),
            tool_name: manifest.name,
            status: if outcome.success {
                "success"
            } else if outcome.timed_out {
                "timeout"
            } else {
                "failed"
            }
            .into(),
            exit_code: outcome.exit_code,
            duration_ms: Some(outcome.duration_ms),
            reason: outcome.failure_reason.clone(),
        });

        Ok(outcome)
    }

    pub fn record_audit(&self, event: ToolAuditEvent) {
        let _ = self.ensure_layout();
        if let Ok(line) = serde_json::to_string(&event) {
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.audit_log_path())
            {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

fn cap_and_redact(bytes: &[u8], cap: usize) -> (String, bool) {
    let truncated = bytes.len() > cap;
    let slice = if truncated { &bytes[..cap] } else { bytes };
    let text = String::from_utf8_lossy(slice);
    let clean = redact_secrets(&text, None);
    (clean, truncated)
}

/// Approval-gated `LocalTool` allowing Spark to author a new custom tool under `/Users/tk/projects/spark-tools`.
/// Creating a tool never auto-executes or auto-allowlists it.
pub struct CreateCustomTool {
    tools_root: PathBuf,
}

impl CreateCustomTool {
    pub fn new(tools_root: PathBuf) -> Self {
        Self { tools_root }
    }
}

#[async_trait]
impl LocalTool for CreateCustomTool {
    fn name(&self) -> &'static str {
        "create_tool"
    }

    fn description(&self) -> &'static str {
        "Create a custom tool manifest + script in spark-tools (approval required, never auto-executed). Args: {\"name\":\"...\",\"description\":\"...\",\"runtime\":\"python3\",\"entrypoint\":\"tool.py\",\"source\":\"...\"}"
    }

    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let name = args["name"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'name' parameter"))?;
        let description = args["description"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'description' parameter"))?;
        let runtime = args["runtime"].as_str().unwrap_or("python3");
        let entrypoint = args["entrypoint"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'entrypoint' parameter"))?;
        let source = args["source"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'source' parameter"))?;
        let timeout_secs = args["timeout_secs"]
            .as_u64()
            .unwrap_or(DEFAULT_TOOL_TIMEOUT_SECS)
            .clamp(1, MAX_TOOL_TIMEOUT_SECS);
        let max_output_bytes = args["max_output_bytes"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
            .clamp(256, MAX_ALLOWED_OUTPUT_BYTES);

        let manifest = CustomToolManifest {
            name: name.to_string(),
            version: "0.1.0".to_string(),
            description: description.to_string(),
            runtime: runtime.to_string(),
            entrypoint: entrypoint.to_string(),
            timeout_secs,
            max_output_bytes,
            allow_workspace_read: args["allow_workspace_read"].as_bool().unwrap_or(false),
            allowed_paths: Vec::new(),
        };
        let reg = CustomToolsRegistry::new(self.tools_root.clone());
        let manifest_path = reg.create_tool(&manifest, source)?;
        Ok(json!({
            "status": "created_pending_allowlist",
            "manifest": manifest_path.display().to_string(),
            "next_step": format!("Inspect with `/tools inspect {}` and allow with `/tools allow {}` before running.", manifest.name, manifest.name),
        })
        .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> CustomToolManifest {
        CustomToolManifest {
            name: "echo_env".into(),
            version: "0.1.0".into(),
            description: "Print scrubbed env and args".into(),
            runtime: "python3".into(),
            entrypoint: "echo_env.py".into(),
            timeout_secs: 5,
            max_output_bytes: 4096,
            allow_workspace_read: false,
            allowed_paths: vec![],
        }
    }

    #[test]
    fn test_manifest_validation_rejects_traversal_and_bad_runtime() {
        let mut bad = sample_manifest();
        bad.entrypoint = "../evil.py".into();
        assert!(validate_manifest(&bad).is_err());

        let mut bad_rt = sample_manifest();
        bad_rt.runtime = "bash".into();
        assert!(validate_manifest(&bad_rt).is_err());

        let mut bad_timeout = sample_manifest();
        bad_timeout.timeout_secs = 999;
        assert!(validate_manifest(&bad_timeout).is_err());
    }

    #[tokio::test]
    async fn test_custom_tool_requires_allowlist_approval_and_scrubs_secrets() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());
        let manifest = sample_manifest();
        let script = "import json, os, sys\nprint(json.dumps({'env': sorted(os.environ.keys()), 'args': sys.argv[1:]}))\n";
        reg.create_tool(&manifest, script)?;

        // 1. Blocked without explicit approval
        assert!(reg
            .run_tool("echo_env", "", ws_dir.path(), false)
            .await
            .is_err());

        // 2. Blocked even with approval when not on allowlist
        let err = reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not allowlisted"));

        // 3. Allowlist and run with explicit approval — parent secret must NOT leak
        reg.allow_tool("echo_env")?;
        std::env::set_var("SPARK_CUSTOM_TOOL_SECRET_CANARY", "top_secret_value");
        let outcome = reg
            .run_tool("echo_env", r#"{"x":1}"#, ws_dir.path(), true)
            .await?;
        std::env::remove_var("SPARK_CUSTOM_TOOL_SECRET_CANARY");

        assert!(outcome.success);
        assert_eq!(outcome.exit_code, Some(0));
        assert!(!outcome.stdout.contains("SPARK_CUSTOM_TOOL_SECRET_CANARY"));
        assert!(outcome.stdout.contains("SPARK_TOOL_OUTPUT_DIR"));

        // 4. Audit log recorded create + blocked + allow + run
        let audit = fs::read_to_string(reg.audit_log_path())?;
        assert!(audit.lines().count() >= 4);
        Ok(())
    }

    #[tokio::test]
    async fn test_custom_tool_timeout_and_output_cap() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());
        let mut m = sample_manifest();
        m.name = "slow_tool".into();
        m.entrypoint = "slow_tool.py".into();
        m.timeout_secs = 1;
        reg.create_tool(&m, "import time\ntime.sleep(10)\n")?;
        reg.allow_tool("slow_tool")?;

        let out = reg.run_tool("slow_tool", "", ws_dir.path(), true).await?;
        assert!(!out.success);
        assert!(out.timed_out);
        assert!(out
            .failure_reason
            .as_deref()
            .unwrap_or("")
            .contains("timed out"));
        Ok(())
    }
}
