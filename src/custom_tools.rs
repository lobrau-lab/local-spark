use crate::sandbox_cmd::sha256_hex;
use crate::session_store::{now_iso_utc, redact_secrets};
use crate::LocalTool;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;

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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PinnedToolEntry {
    pub manifest_sha256: String,
    pub script_sha256: String,
    #[serde(default)]
    pub allow_network: bool,
    pub approved_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ToolAllowlist {
    #[serde(default)]
    pub pinned: BTreeMap<String, PinnedToolEntry>,
}

impl ToolAllowlist {
    pub fn is_allowed(&self, name: &str) -> bool {
        self.pinned.contains_key(name)
    }

    pub fn entry(&self, name: &str) -> Option<&PinnedToolEntry> {
        self.pinned.get(name)
    }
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
    pub cancelled: bool,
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

fn sbpl_escape(path: &Path) -> String {
    path.display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

/// Builds a Seatbelt (SBPL) profile confining a custom tool execution:
/// - Denies all network access by default (`allow_network == false`).
/// - Denies reading sensitive credential directories (`~/.ssh`, `~/.evr`, `~/.aws`).
/// - Denies all writes except `outputs_dir` and `/dev/null`.
/// - Grants workspace read only when `allow_workspace_read == true`.
pub fn build_custom_tool_seatbelt_profile(
    outputs_dir: &Path,
    tools_dir: &Path,
    workspace_dir: &Path,
    allow_workspace_read: bool,
    allow_network: bool,
) -> String {
    let out_esc = sbpl_escape(outputs_dir);
    let tools_esc = sbpl_escape(tools_dir);
    let ws_esc = sbpl_escape(workspace_dir);
    let home = std::env::var("HOME").unwrap_or_else(|_| "/nonexistent".into());
    let home_path = PathBuf::from(&home);
    let ssh_esc = sbpl_escape(&home_path.join(".ssh"));
    let evr_esc = sbpl_escape(&home_path.join(".evr"));
    let aws_esc = sbpl_escape(&home_path.join(".aws"));

    let net_rule = if allow_network {
        "(allow network*)"
    } else {
        "(deny network*)"
    };
    let ws_read_rule = if allow_workspace_read {
        format!(r#"(allow file-read* (subpath "{ws_esc}"))"#)
    } else {
        format!(r#"(deny file-read* (subpath "{ws_esc}"))"#)
    };

    format!(
        "(version 1)\n\
         (allow default)\n\
         {net_rule}\n\
         (deny file-read* (subpath \"{ssh_esc}\") (subpath \"{evr_esc}\") (subpath \"{aws_esc}\"))\n\
         {ws_read_rule}\n\
         (allow file-read* (subpath \"{tools_esc}\") (subpath \"{out_esc}\"))\n\
         (deny file-write*)\n\
         (allow file-write* (subpath \"{out_esc}\") (literal \"/dev/null\"))\n"
    )
}

fn read_regular_file_bytes(path: &Path) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("File not found: {}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(anyhow!(
            "Refusing non-regular or symlinked file: {}",
            path.display()
        ));
    }
    fs::read(path).with_context(|| format!("Failed to read {}", path.display()))
}

fn write_file_atomic_0600(path: &Path, content: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("Target path has no parent directory: {}", path.display()))?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(anyhow!(
                "Refusing to overwrite symlink or non-regular file: {}",
                path.display()
            ));
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("Invalid target filename: {}", path.display()))?;
    let tmp_path = parent.join(format!(".{file_name}.tmp_{}_{}", std::process::id(), nanos));

    let mut tmp = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&tmp_path)
        .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;

    let write_res = (|| -> Result<()> {
        tmp.write_all(content)?;
        tmp.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        drop(tmp);
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(tmp);

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(anyhow!("Atomic rename failed for {}: {e}", path.display()));
    }
    Ok(())
}

async fn drain_capped<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    cap: usize,
) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                let remaining = cap.saturating_sub(out.len());
                if remaining > 0 {
                    let take = remaining.min(n);
                    out.extend_from_slice(&buf[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(_) => break,
        }
    }
    (out, truncated)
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

    /// Loads `allowlist.json` strictly (fail-closed):
    /// - Missing file -> empty allowlist.
    /// - Symlink, non-regular file, read error, or invalid JSON -> `Err`.
    pub fn load_allowlist(&self) -> Result<ToolAllowlist> {
        let path = self.allowlist_path();
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(ToolAllowlist::default()),
            Err(e) => {
                return Err(anyhow!("Failed to stat allowlist {}: {e}", path.display()));
            }
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(anyhow!(
                "Allowlist is not a regular file (symlink rejected): {}",
                path.display()
            ));
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read allowlist {}", path.display()))?;
        let parsed: ToolAllowlist = serde_json::from_str(&raw).with_context(|| {
            format!("Corrupt allowlist JSON at {} (fail closed)", path.display())
        })?;
        Ok(parsed)
    }

    pub fn save_allowlist(&self, list: &ToolAllowlist) -> Result<()> {
        self.ensure_layout()?;
        let json = serde_json::to_string_pretty(list)?;
        write_file_atomic_0600(&self.allowlist_path(), json.as_bytes())
    }

    /// Operator-only: validates manifest + script and pins both SHA-256 hashes into `allowlist.json`.
    /// Network access defaults to `false` (denied by Seatbelt).
    pub fn allow_tool(&self, name: &str) -> Result<PinnedToolEntry> {
        let valid = validate_tool_name(name)?;
        let manifest_path = self.manifests_dir().join(format!("{valid}.json"));
        let manifest_bytes = read_regular_file_bytes(&manifest_path)?;
        let manifest: CustomToolManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| anyhow!("Invalid manifest JSON for '{valid}': {e}"))?;
        if manifest.name != valid {
            return Err(anyhow!(
                "Manifest name '{}' does not match filename '{valid}'",
                manifest.name
            ));
        }
        validate_manifest(&manifest)?;

        let script_path = self.tools_dir().join(&manifest.entrypoint);
        let script_bytes = read_regular_file_bytes(&script_path)?;
        let canon_tools = self.tools_dir().canonicalize()?;
        let canon_script = script_path.canonicalize()?;
        if !canon_script.starts_with(&canon_tools) {
            return Err(anyhow!("Tool script escaped tools directory"));
        }

        let entry = PinnedToolEntry {
            manifest_sha256: sha256_hex(&manifest_bytes),
            script_sha256: sha256_hex(&script_bytes),
            allow_network: false,
            approved_at: now_iso_utc(),
        };

        let mut list = self.load_allowlist()?;
        list.pinned.insert(valid.clone(), entry.clone());
        self.save_allowlist(&list)?;
        self.try_record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "allow".into(),
            tool_name: valid,
            status: "allowed".into(),
            exit_code: None,
            duration_ms: None,
            reason: Some(format!(
                "operator allowlist grant (manifest_sha256={}, script_sha256={}, allow_network=false)",
                &entry.manifest_sha256[..12],
                &entry.script_sha256[..12]
            )),
        })?;
        Ok(entry)
    }

    /// Operator-only: revokes a tool from `allowlist.json` atomically and fails closed on corrupt state.
    pub fn revoke_tool(&self, name: &str) -> Result<bool> {
        let valid = validate_tool_name(name)?;
        let mut list = self.load_allowlist()?;
        let removed = list.pinned.remove(&valid).is_some();
        self.save_allowlist(&list)?;
        self.try_record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "revoke".into(),
            tool_name: valid,
            status: if removed { "revoked" } else { "unchanged" }.into(),
            exit_code: None,
            duration_ms: None,
            reason: Some("operator allowlist revoke".into()),
        })?;
        Ok(removed)
    }

    pub fn load_manifest(&self, name: &str) -> Result<CustomToolManifest> {
        let valid = validate_tool_name(name)?;
        let path = self.manifests_dir().join(format!("{valid}.json"));
        let raw_bytes = read_regular_file_bytes(&path)
            .map_err(|_| anyhow!("Custom tool manifest not found or invalid: {valid}"))?;
        let manifest: CustomToolManifest = serde_json::from_slice(&raw_bytes)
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
        let allowlist = self.load_allowlist()?;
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
                    let allowed = allowlist.is_allowed(&m.name);
                    out.push((m, allowed));
                }
            }
        }
        out.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        Ok(out)
    }

    /// Creates a new custom tool manifest + script under `<root>/manifests` and `<root>/tools`.
    /// Does NOT auto-allowlist the tool; explicit `/tools allow <name>` is required before execution.
    pub fn create_tool(
        &self,
        manifest: &CustomToolManifest,
        script_source: &str,
    ) -> Result<PathBuf> {
        validate_manifest(manifest)?;
        self.ensure_layout()?;

        let manifest_path = self.manifests_dir().join(format!("{}.json", manifest.name));
        let script_path = self.tools_dir().join(&manifest.entrypoint);
        if fs::symlink_metadata(&manifest_path).is_ok()
            || fs::symlink_metadata(&script_path).is_ok()
        {
            return Err(anyhow!(
                "Custom tool '{}' or entrypoint '{}' already exists (refusing silent overwrite)",
                manifest.name,
                manifest.entrypoint
            ));
        }
        if script_source.len() > 128 * 1024 {
            return Err(anyhow!("Tool script exceeds 128 KB safety cap"));
        }

        let mut script_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&script_path)?;
        script_file.write_all(script_source.as_bytes())?;
        script_file.sync_all()?;
        drop(script_file);

        let manifest_json = serde_json::to_string_pretty(manifest)?;
        if let Err(e) = write_file_atomic_0600(&manifest_path, manifest_json.as_bytes()) {
            let _ = fs::remove_file(&script_path);
            return Err(e);
        }

        self.try_record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "create".into(),
            tool_name: manifest.name.clone(),
            status: "created_pending_allowlist".into(),
            exit_code: None,
            duration_ms: None,
            reason: Some(format!("entrypoint={}", manifest.entrypoint)),
        })?;
        Ok(manifest_path)
    }

    /// Executes an operator-allowlisted, hash-verified custom tool ONLY when `explicitly_approved == true`.
    /// Enforces:
    /// - fail-closed allowlist & SHA-256 pinning of both manifest and script
    /// - Seatbelt confinement with network denied by default
    /// - scrubbed environment (zero inherited secrets)
    /// - `kill_on_drop(true)` + verified `setpgid(0, 0)` + `killpg` timeout cleanup
    /// - capped streaming output reads (never unbounded `wait_with_output()`)
    /// - symlink-safe audit logging (`O_NOFOLLOW`, `0600`, error propagation)
    pub async fn run_tool(
        &self,
        name: &str,
        args_json: &str,
        workspace: &Path,
        explicitly_approved: bool,
    ) -> Result<CustomToolRunOutcome> {
        self.run_tool_cancellable(name, args_json, workspace, explicitly_approved, None)
            .await
    }

    pub async fn run_tool_cancellable(
        &self,
        name: &str,
        args_json: &str,
        workspace: &Path,
        explicitly_approved: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<CustomToolRunOutcome> {
        let use_sandbox = std::env::var("SPARK_OS_SANDBOX")
            .map(|v| v != "0")
            .unwrap_or(true);
        self.run_tool_with_sandbox_cancellable(
            name,
            args_json,
            workspace,
            explicitly_approved,
            use_sandbox,
            cancel,
        )
        .await
    }

    pub async fn run_tool_with_sandbox(
        &self,
        name: &str,
        args_json: &str,
        workspace: &Path,
        explicitly_approved: bool,
        use_sandbox: bool,
    ) -> Result<CustomToolRunOutcome> {
        self.run_tool_with_sandbox_cancellable(
            name,
            args_json,
            workspace,
            explicitly_approved,
            use_sandbox,
            None,
        )
        .await
    }

    pub async fn run_tool_with_sandbox_cancellable(
        &self,
        name: &str,
        args_json: &str,
        workspace: &Path,
        explicitly_approved: bool,
        use_sandbox: bool,
        cancel: Option<&AtomicBool>,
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

        let manifest_path = self.manifests_dir().join(format!("{valid}.json"));
        let manifest_bytes = read_regular_file_bytes(&manifest_path)
            .map_err(|_| anyhow!("Custom tool manifest not found or invalid: {valid}"))?;
        let manifest: CustomToolManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| anyhow!("Invalid manifest JSON for '{valid}': {e}"))?;
        if manifest.name != valid {
            return Err(anyhow!(
                "Manifest name '{}' does not match filename '{valid}'",
                manifest.name
            ));
        }
        validate_manifest(&manifest)?;

        let allowlist = self.load_allowlist()?;
        let Some(pinned) = allowlist.entry(&manifest.name) else {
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
        };

        let actual_manifest_hash = sha256_hex(&manifest_bytes);
        if actual_manifest_hash != pinned.manifest_sha256 {
            self.record_audit(ToolAuditEvent {
                timestamp: now_iso_utc(),
                action: "run".into(),
                tool_name: manifest.name.clone(),
                status: "blocked".into(),
                exit_code: None,
                duration_ms: None,
                reason: Some("manifest_sha256 mismatch".into()),
            });
            return Err(anyhow!(
                "Blocked: manifest hash mismatch for '{}' (approval invalidated). Re-run `/tools allow {}` after review.",
                manifest.name,
                manifest.name
            ));
        }

        self.ensure_layout()?;
        let script_path = self.tools_dir().join(&manifest.entrypoint);
        let script_bytes = read_regular_file_bytes(&script_path)?;
        let actual_script_hash = sha256_hex(&script_bytes);
        if actual_script_hash != pinned.script_sha256 {
            self.record_audit(ToolAuditEvent {
                timestamp: now_iso_utc(),
                action: "run".into(),
                tool_name: manifest.name.clone(),
                status: "blocked".into(),
                exit_code: None,
                duration_ms: None,
                reason: Some("script_sha256 mismatch".into()),
            });
            return Err(anyhow!(
                "Blocked: executable hash mismatch for '{}' (approval invalidated). Re-run `/tools allow {}` after review.",
                manifest.name,
                manifest.name
            ));
        }

        let canon_tools = self.tools_dir().canonicalize()?;
        let canon_script = script_path.canonicalize()?;
        if !canon_script.starts_with(&canon_tools) {
            return Err(anyhow!("Tool script escaped tools directory"));
        }

        let canon_outputs = self.outputs_dir().canonicalize()?;
        let canon_ws = workspace.canonicalize()?;
        let mut cmd = if use_sandbox && cfg!(target_os = "macos") {
            let profile = build_custom_tool_seatbelt_profile(
                &canon_outputs,
                &canon_tools,
                &canon_ws,
                manifest.allow_workspace_read,
                pinned.allow_network,
            );
            let mut c = tokio::process::Command::new("/usr/bin/sandbox-exec");
            c.arg("-p")
                .arg(profile)
                .arg(&manifest.runtime)
                .arg(&canon_script);
            c
        } else {
            let mut c = tokio::process::Command::new(&manifest.runtime);
            c.arg(&canon_script);
            c
        };
        if !args_json.trim().is_empty() {
            cmd.arg(args_json.trim());
        }

        // Scrubbed environment: zero inherited secrets!
        cmd.current_dir(&canon_outputs)
            .env_clear()
            .env("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
            .env("TMPDIR", &canon_outputs)
            .env("SPARK_TOOL_OUTPUT_DIR", &canon_outputs)
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONSAFEPATH", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if manifest.allow_workspace_read {
            cmd.env("SPARK_WORKSPACE_DIR", &canon_ws);
        }

        // Put child in its own process group and fail if setpgid fails.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let started = Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| anyhow!("Failed to spawn custom tool '{}': {e}", manifest.name))?;
        let pid = child.id().unwrap_or(0) as i32;
        let cap = manifest.max_output_bytes;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let out_task = tokio::spawn(async move {
            match stdout_pipe {
                Some(r) => drain_capped(r, cap).await,
                None => (Vec::new(), false),
            }
        });
        let err_task = tokio::spawn(async move {
            match stderr_pipe {
                Some(r) => drain_capped(r, cap).await,
                None => (Vec::new(), false),
            }
        });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(manifest.timeout_secs);
        enum WaitOutcome {
            Exited(std::io::Result<std::process::ExitStatus>),
            TimedOut,
            Cancelled,
        }
        let wait_res = loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break WaitOutcome::Cancelled;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break WaitOutcome::TimedOut;
            }
            let slice = (deadline - now).min(Duration::from_millis(25));
            match tokio::time::timeout(slice, child.wait()).await {
                Ok(status_res) => break WaitOutcome::Exited(status_res),
                Err(_) => continue,
            }
        };
        let duration_ms = started.elapsed().as_millis() as u64;

        let outcome = match wait_res {
            WaitOutcome::Cancelled => {
                if pid > 0 {
                    unsafe {
                        libc::killpg(pid, libc::SIGKILL);
                    }
                }
                let _ = child.kill().await;
                let _ = child.wait().await;
                out_task.abort();
                err_task.abort();
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success: false,
                    exit_code: None,
                    timed_out: false,
                    cancelled: true,
                    truncated: false,
                    duration_ms,
                    stdout: String::new(),
                    stderr: String::new(),
                    failure_reason: Some("cancelled by operator".to_string()),
                }
            }
            WaitOutcome::TimedOut => {
                if pid > 0 {
                    unsafe {
                        libc::killpg(pid, libc::SIGKILL);
                    }
                }
                let _ = child.kill().await;
                let _ = child.wait().await;
                out_task.abort();
                err_task.abort();
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success: false,
                    exit_code: None,
                    timed_out: true,
                    cancelled: false,
                    truncated: false,
                    duration_ms,
                    stdout: String::new(),
                    stderr: String::new(),
                    failure_reason: Some(format!("timed out after {}s", manifest.timeout_secs)),
                }
            }
            WaitOutcome::Exited(Err(e)) => {
                out_task.abort();
                err_task.abort();
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success: false,
                    exit_code: None,
                    timed_out: false,
                    cancelled: false,
                    truncated: false,
                    duration_ms,
                    stdout: String::new(),
                    stderr: String::new(),
                    failure_reason: Some(format!("wait error: {e}")),
                }
            }
            WaitOutcome::Exited(Ok(status)) => {
                let (raw_out, out_trunc) = out_task.await.unwrap_or((Vec::new(), false));
                let (raw_err, err_trunc) = err_task.await.unwrap_or((Vec::new(), false));
                let stdout = redact_secrets(&String::from_utf8_lossy(&raw_out), None);
                let stderr = redact_secrets(&String::from_utf8_lossy(&raw_err), None);
                let code = status.code();
                let success = status.success();
                CustomToolRunOutcome {
                    tool_name: manifest.name.clone(),
                    success,
                    exit_code: code,
                    timed_out: false,
                    cancelled: false,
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

        self.try_record_audit(ToolAuditEvent {
            timestamp: now_iso_utc(),
            action: "run".into(),
            tool_name: manifest.name,
            status: if outcome.success {
                "success"
            } else if outcome.cancelled {
                "cancelled"
            } else if outcome.timed_out {
                "timeout"
            } else {
                "failed"
            }
            .into(),
            exit_code: outcome.exit_code,
            duration_ms: Some(outcome.duration_ms),
            reason: outcome.failure_reason.clone(),
        })?;

        Ok(outcome)
    }

    pub fn try_record_audit(&self, event: ToolAuditEvent) -> Result<()> {
        self.ensure_layout()?;
        let path = self.audit_log_path();
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(anyhow!(
                    "Refusing to append audit log via symlink or non-regular file: {}",
                    path.display()
                ));
            }
        }
        let line = serde_json::to_string(&event)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)
            .with_context(|| format!("Failed to open audit log {}", path.display()))?;
        writeln!(f, "{line}")?;
        Ok(())
    }

    pub fn record_audit(&self, event: ToolAuditEvent) {
        if let Err(e) = self.try_record_audit(event) {
            eprintln!("[SECURITY AUDIT] failed to write custom tool audit log: {e}");
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateCustomToolArgs {
    name: String,
    description: String,
    #[serde(default)]
    runtime: Option<String>,
    entrypoint: String,
    source: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    max_output_bytes: Option<u64>,
    #[serde(default)]
    allow_workspace_read: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunCustomToolArgs {
    name: String,
    #[serde(default)]
    args: Option<Value>,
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
        "Create a custom tool manifest + executable script in /Users/tk/projects/spark-tools (script reads CLI arg sys.argv[1] and prints output to stdout; operator must allowlist with /tools allow before execution). Args: {\"name\":\"...\",\"description\":\"...\",\"runtime\":\"python3\",\"entrypoint\":\"tool.py\",\"source\":\"import sys\\n...\"}"
    }

    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let parsed: CreateCustomToolArgs =
            serde_json::from_value(args).map_err(|e| anyhow!("Invalid create_tool args: {e}"))?;
        let runtime = parsed.runtime.unwrap_or_else(|| "python3".to_string());
        let timeout_secs = parsed
            .timeout_secs
            .unwrap_or(DEFAULT_TOOL_TIMEOUT_SECS)
            .clamp(1, MAX_TOOL_TIMEOUT_SECS);
        let max_output_bytes = parsed
            .max_output_bytes
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
            .clamp(256, MAX_ALLOWED_OUTPUT_BYTES);

        let manifest = CustomToolManifest {
            name: parsed.name,
            version: "0.1.0".to_string(),
            description: parsed.description,
            runtime,
            entrypoint: parsed.entrypoint,
            timeout_secs,
            max_output_bytes,
            allow_workspace_read: parsed.allow_workspace_read.unwrap_or(false),
            allowed_paths: Vec::new(),
        };
        let reg = CustomToolsRegistry::new(self.tools_root.clone());
        let manifest_path = reg.create_tool(&manifest, &parsed.source)?;
        Ok(json!({
            "status": "created_pending_allowlist",
            "manifest": manifest_path.display().to_string(),
            "next_step": format!("Operator must review and run `/tools allow {}` before execution.", manifest.name),
        })
        .to_string())
    }
}

/// Approval-gated `LocalTool` allowing Spark to execute an ALREADY operator-allowlisted,
/// hash-verified custom tool in `/Users/tk/projects/spark-tools`.
/// NEVER auto-allowlists tools; model requests cannot transition a tool into ALLOWED.
pub struct RunCustomTool {
    tools_root: PathBuf,
}

impl RunCustomTool {
    pub fn new(tools_root: PathBuf) -> Self {
        Self { tools_root }
    }
}

pub fn parse_run_custom_tool_args(args: Value) -> Result<(String, String)> {
    let parsed: RunCustomToolArgs =
        serde_json::from_value(args).map_err(|e| anyhow!("Invalid run_custom_tool args: {e}"))?;
    let arg_str = match parsed.args {
        Some(Value::String(s)) => s,
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    };
    Ok((parsed.name, arg_str))
}

pub fn format_custom_tool_outcome(out: CustomToolRunOutcome) -> Result<String> {
    if out.success {
        Ok(format!(
            "Custom tool '{}' succeeded ({}ms):\n{}",
            out.tool_name,
            out.duration_ms,
            out.stdout.trim()
        ))
    } else {
        Err(anyhow!(
            "Custom tool '{}' failed ({}):\n{}\n{}",
            out.tool_name,
            out.failure_reason.unwrap_or_else(|| "error".to_string()),
            out.stderr.trim(),
            out.stdout.trim()
        ))
    }
}

#[async_trait]
impl LocalTool for RunCustomTool {
    fn name(&self) -> &'static str {
        "run_custom_tool"
    }

    fn description(&self) -> &'static str {
        "Execute an operator-allowlisted custom tool from /Users/tk/projects/spark-tools (requires prior `/tools allow <name>` and operator [y/N] approval). Args: {\"name\":\"tool_name\",\"args\":\"query or JSON string\"}"
    }

    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value) -> Result<String> {
        let (name, arg_str) = parse_run_custom_tool_args(args)?;
        let reg = CustomToolsRegistry::new(self.tools_root.clone());
        let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let out = reg.run_tool(&name, &arg_str, &ws, true).await?;
        format_custom_tool_outcome(out)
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

        // 3. RunCustomTool must NOT auto-allowlist an unapproved tool
        let model_tool = RunCustomTool::new(tools_dir.path().to_path_buf());
        let model_err = model_tool
            .execute(json!({"name": "echo_env", "args": ""}))
            .await
            .unwrap_err();
        assert!(model_err.to_string().contains("not allowlisted"));
        assert!(!reg.load_allowlist()?.is_allowed("echo_env"));

        // 4. Operator allowlists (pinning hashes) and runs with explicit approval
        let pinned = reg.allow_tool("echo_env")?;
        assert!(!pinned.allow_network);
        assert_eq!(pinned.manifest_sha256.len(), 64);
        assert_eq!(pinned.script_sha256.len(), 64);

        std::env::set_var("SPARK_CUSTOM_TOOL_SECRET_CANARY", "top_secret_value");
        let outcome = reg
            .run_tool_with_sandbox("echo_env", r#"{"x":1}"#, ws_dir.path(), true, false)
            .await?;
        std::env::remove_var("SPARK_CUSTOM_TOOL_SECRET_CANARY");

        assert!(outcome.success);
        assert_eq!(outcome.exit_code, Some(0));
        assert!(!outcome.stdout.contains("SPARK_CUSTOM_TOOL_SECRET_CANARY"));
        assert!(outcome.stdout.contains("SPARK_TOOL_OUTPUT_DIR"));

        // 5. Audit log recorded create + blocked + allow + run
        let audit = fs::read_to_string(reg.audit_log_path())?;
        assert!(audit.lines().count() >= 4);
        Ok(())
    }

    #[tokio::test]
    async fn test_custom_tool_hash_mismatch_and_revoke_fail_closed() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());
        let manifest = sample_manifest();
        reg.create_tool(&manifest, "print('original')\n")?;
        reg.allow_tool("echo_env")?;

        // 1. Tampering with script invalidates approval
        fs::write(reg.tools_dir().join("echo_env.py"), "print('tampered')\n")?;
        let script_err = reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .unwrap_err();
        assert!(script_err.to_string().contains("executable hash mismatch"));

        // Restore script, re-approve, then tamper with manifest
        fs::write(reg.tools_dir().join("echo_env.py"), "print('original')\n")?;
        reg.allow_tool("echo_env")?;
        let mut tampered_m = manifest.clone();
        tampered_m.description = "tampered description".into();
        fs::write(
            reg.manifests_dir().join("echo_env.json"),
            serde_json::to_string_pretty(&tampered_m)?,
        )?;
        let man_err = reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .unwrap_err();
        assert!(man_err.to_string().contains("manifest hash mismatch"));

        // 2. Revoke removes approval and subsequent run fails closed
        assert!(reg.revoke_tool("echo_env")?);
        assert!(!reg.revoke_tool("echo_env")?);
        let rev_err = reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .unwrap_err();
        assert!(rev_err.to_string().contains("not allowlisted"));

        // 3. Corrupt allowlist fails closed on load, revoke, and run
        fs::write(reg.allowlist_path(), "{corrupt json")?;
        assert!(reg.load_allowlist().is_err());
        assert!(reg.revoke_tool("echo_env").is_err());
        assert!(reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_custom_tool_timeout_and_output_cap() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());

        // 1. Timeout + process cleanup
        let mut m = sample_manifest();
        m.name = "slow_tool".into();
        m.entrypoint = "slow_tool.py".into();
        m.timeout_secs = 1;
        reg.create_tool(&m, "import time\ntime.sleep(10)\n")?;
        reg.allow_tool("slow_tool")?;

        let started = Instant::now();
        let out = reg
            .run_tool_with_sandbox("slow_tool", "", ws_dir.path(), true, false)
            .await?;
        assert!(!out.success);
        assert!(out.timed_out);
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(out
            .failure_reason
            .as_deref()
            .unwrap_or("")
            .contains("timed out"));

        // 2. Output cap truncates large stdout without buffering unbounded output
        let mut m2 = sample_manifest();
        m2.name = "loud_tool".into();
        m2.entrypoint = "loud_tool.py".into();
        m2.max_output_bytes = 256;
        reg.create_tool(&m2, "print('A' * 50000)\n")?;
        reg.allow_tool("loud_tool")?;

        let loud = reg
            .run_tool_with_sandbox("loud_tool", "", ws_dir.path(), true, false)
            .await?;
        assert!(loud.success);
        assert!(loud.truncated);
        assert!(loud.stdout.len() <= 256);
        Ok(())
    }

    #[test]
    fn test_custom_tool_seatbelt_profile_denies_network_by_default() {
        let profile = build_custom_tool_seatbelt_profile(
            Path::new("/tmp/out"),
            Path::new("/tmp/tools"),
            Path::new("/tmp/ws"),
            false,
            false,
        );
        assert!(profile.contains("(deny network*)"));
        assert!(profile.contains("(deny file-write*)"));
        assert!(profile.contains(r#"(deny file-read* (subpath "/tmp/ws"))"#));
        assert!(
            profile.contains(r#"(allow file-write* (subpath "/tmp/out") (literal "/dev/null"))"#)
        );
    }

    #[tokio::test]
    async fn test_custom_tool_symlinked_allowlist_and_audit_log_fail_closed() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let outside_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());
        reg.ensure_layout()?;

        // 1. Symlinked allowlist.json must fail closed on load, allow, revoke, and run.
        let fake_allow = outside_dir.path().join("fake_allowlist.json");
        fs::write(&fake_allow, r#"{"pinned":{}}"#)?;
        std::os::unix::fs::symlink(&fake_allow, reg.allowlist_path())?;
        assert!(reg.load_allowlist().is_err());
        assert!(reg.revoke_tool("echo_env").is_err());
        assert!(reg
            .run_tool("echo_env", "", ws_dir.path(), true)
            .await
            .is_err());

        // Remove symlinked allowlist and create a normal tool.
        fs::remove_file(reg.allowlist_path())?;
        reg.create_tool(&sample_manifest(), "print('ok')\n")?;

        // 2. Symlinked audit.jsonl must fail closed on try_record_audit.
        let outside_audit = outside_dir.path().join("audit.jsonl");
        fs::write(&outside_audit, "")?;
        let _ = fs::remove_file(reg.audit_log_path());
        std::os::unix::fs::symlink(&outside_audit, reg.audit_log_path())?;
        assert!(reg
            .try_record_audit(ToolAuditEvent {
                timestamp: now_iso_utc(),
                action: "run".into(),
                tool_name: "echo_env".into(),
                status: "blocked".into(),
                exit_code: None,
                duration_ms: None,
                reason: Some("test".into()),
            })
            .is_err());

        // 3. Unknown fields on create_tool and run_custom_tool must be rejected.
        let creator = CreateCustomTool::new(tools_dir.path().to_path_buf());
        assert!(creator
            .execute(json!({
                "name": "bad_tool",
                "description": "desc",
                "entrypoint": "bad.py",
                "source": "print(1)",
                "extra_field": true
            }))
            .await
            .is_err());
        let runner = RunCustomTool::new(tools_dir.path().to_path_buf());
        assert!(runner
            .execute(json!({
                "name": "echo_env",
                "unexpected": 123
            }))
            .await
            .is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_custom_tool_cancellation_kills_process_group_promptly() -> Result<()> {
        let tools_dir = tempfile::tempdir()?;
        let ws_dir = tempfile::tempdir()?;
        let reg = CustomToolsRegistry::new(tools_dir.path().to_path_buf());

        let mut m = sample_manifest();
        m.name = "cancel_tool".into();
        m.entrypoint = "cancel_tool.py".into();
        m.timeout_secs = 15;
        reg.create_tool(
            &m,
            "import subprocess, time\nsubprocess.Popen(['sleep', '30'])\ntime.sleep(30)\n",
        )?;
        reg.allow_tool("cancel_tool")?;

        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel_trigger.store(true, Ordering::SeqCst);
        });

        let started = Instant::now();
        let out = reg
            .run_tool_with_sandbox_cancellable(
                "cancel_tool",
                "",
                ws_dir.path(),
                true,
                false,
                Some(&cancel),
            )
            .await?;
        assert!(!out.success);
        assert!(out.cancelled);
        assert!(!out.timed_out);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "process-group cancellation should return promptly, took {:?}",
            started.elapsed()
        );
        assert_eq!(out.failure_reason.as_deref(), Some("cancelled by operator"));

        let audit = fs::read_to_string(reg.audit_log_path())?;
        assert!(audit.contains(r#""status":"cancelled""#));
        Ok(())
    }
}
