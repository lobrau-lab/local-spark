use anyhow::{anyhow, Result};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::session_store::{now_iso_utc, redact_secrets, sanitize_filename_stem};
use crate::PathSandbox;

use super::types::StructuredTaskMemory;

/// Atomically writes `bytes` to `target_path` using a sibling temporary file + `sync_all` + `0600` + `rename`,
/// refusing to overwrite symlinks.
pub fn write_atomic_regular_file(target_path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target_path
        .parent()
        .ok_or_else(|| anyhow!("Target path has no parent directory"))?;
    fs::create_dir_all(parent)?;
    if let Ok(parent_meta) = fs::symlink_metadata(parent) {
        if parent_meta.file_type().is_symlink() {
            return Err(anyhow!(
                "Refusing to write inside symlinked directory: {}",
                parent.display()
            ));
        }
    }
    if let Ok(meta) = fs::symlink_metadata(target_path) {
        if meta.file_type().is_symlink() {
            return Err(anyhow!(
                "Refusing to overwrite symlink at {}",
                target_path.display()
            ));
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path = parent.join(format!(".spark_ctx_tmp_{}_{}", std::process::id(), nanos));
    let mut f = File::create(&tmp_path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp_path, target_path)?;
    Ok(())
}

/// Manages `.spark/project-memory.md` (human-maintained or explicitly operator-approved facts only),
/// plus read-only loading of legacy `.spark/memory.md` and `.spark/context.md`.
#[derive(Debug, Clone)]
pub struct ProjectMemory {
    workspace: PathBuf,
}

impl ProjectMemory {
    pub fn new(workspace: PathBuf) -> Self {
        Self { workspace }
    }

    pub fn project_memory_path(&self) -> PathBuf {
        self.workspace.join(".spark").join("project-memory.md")
    }

    /// Reads project memory strictly via `PathSandbox` (`O_NOFOLLOW`), rejecting symlinks and oversized files.
    pub fn load_bounded(&self, max_bytes: u64) -> String {
        let Ok(sandbox) = PathSandbox::new(&self.workspace) else {
            return String::new();
        };
        let mut sections = Vec::new();
        if let Ok(pm) = sandbox.read_to_string_bounded(".spark/project-memory.md", max_bytes) {
            let t = pm.trim();
            if !t.is_empty() {
                sections.push(t.to_string());
            }
        }
        if let Ok(legacy) = sandbox.read_to_string_bounded(".spark/memory.md", max_bytes / 2) {
            let t = legacy.trim();
            if !t.is_empty() {
                sections.push(t.to_string());
            }
        }
        redact_secrets(&sections.join("\n\n"), None)
    }

    /// Reads optional `.spark/context.md` and top-level manifest snippets as read-only workspace reference.
    pub fn load_workspace_reference(&self, max_bytes: u64) -> Vec<(String, String)> {
        let Ok(sandbox) = PathSandbox::new(&self.workspace) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for rel in [
            ".spark/context.md",
            "Cargo.toml",
            "README.md",
            "pyproject.toml",
        ] {
            if let Ok(raw) = sandbox.read_to_string_bounded(rel, max_bytes) {
                let t = raw.trim();
                if !t.is_empty() {
                    out.push((rel.to_string(), redact_secrets(t, None)));
                }
            }
        }
        out
    }

    /// Explicitly promotes a single operator-approved fact into `.spark/project-memory.md`.
    /// Never called automatically by the model.
    pub fn promote_fact_explicit(&self, fact: &str, active_token: Option<&str>) -> Result<PathBuf> {
        let cleaned = redact_secrets(fact.trim(), active_token);
        if cleaned.is_empty() {
            return Err(anyhow!("Fact cannot be empty"));
        }
        if cleaned.len() > 1000 {
            return Err(anyhow!("Fact exceeds 1000-byte single-entry limit"));
        }
        let spark_dir = self.workspace.join(".spark");
        if let Ok(meta) = fs::symlink_metadata(&spark_dir) {
            if meta.file_type().is_symlink() {
                return Err(anyhow!("Refusing symlinked .spark directory"));
            }
        }
        fs::create_dir_all(&spark_dir)?;
        let sandbox = PathSandbox::new(&self.workspace)?;
        let existing = sandbox
            .read_to_string_bounded(".spark/project-memory.md", 64 * 1024)
            .unwrap_or_else(|_| "# Spark Project Memory\n\n".to_string());

        let date = &now_iso_utc()[..10];
        let single_line = cleaned.replace(['\r', '\n'], " ");
        let mut updated = existing.trim_end().to_string();
        if !updated.is_empty() {
            updated.push('\n');
        }
        updated.push_str(&format!("- [{date}] {single_line}\n"));
        sandbox.write_atomic(".spark/project-memory.md", updated.as_bytes())?;
        Ok(self.project_memory_path())
    }
}

/// Manages atomic persistence of session-scoped `.spark/summaries/<session-id>.summary.json`.
pub struct TaskMemoryStore {
    workspace: PathBuf,
}

impl TaskMemoryStore {
    pub fn new(workspace: PathBuf) -> Self {
        Self { workspace }
    }

    pub fn task_memory_path(&self) -> PathBuf {
        self.workspace.join(".spark").join("task-memory.json")
    }

    pub fn session_summary_path(&self, session_id: &str) -> Result<PathBuf> {
        let safe = sanitize_filename_stem(session_id)?;
        Ok(self
            .workspace
            .join(".spark")
            .join("summaries")
            .join(format!("{safe}.summary.json")))
    }

    /// Loads session-scoped task memory strictly from `.spark/summaries/<session-id>.summary.json`
    /// via `PathSandbox` (`O_NOFOLLOW`). Does not silently fall back to workspace-global
    /// `.spark/task-memory.json`, preventing cross-session summary contamination.
    pub fn load_session_task_memory(&self, session_id: &str) -> StructuredTaskMemory {
        self.try_load_session_task_memory(session_id)
            .unwrap_or_default()
    }

    pub fn try_load_session_task_memory(&self, session_id: &str) -> Result<StructuredTaskMemory> {
        let safe = sanitize_filename_stem(session_id)?;
        let rel = format!(".spark/summaries/{safe}.summary.json");
        let sandbox = PathSandbox::new(&self.workspace)?;
        let raw = match sandbox.read_to_string_bounded(&rel, 64 * 1024) {
            Ok(s) => s,
            Err(_) => return Ok(StructuredTaskMemory::default()),
        };
        serde_json::from_str(&raw).map_err(|e| anyhow!("Malformed session summary '{rel}': {e}"))
    }

    /// Legacy workspace-global task memory loader kept for inspection only; never used to seed
    /// a session's active context.
    pub fn load_task_memory(&self) -> StructuredTaskMemory {
        let Ok(sandbox) = PathSandbox::new(&self.workspace) else {
            return StructuredTaskMemory::default();
        };
        let Ok(raw) = sandbox.read_to_string_bounded(".spark/task-memory.json", 64 * 1024) else {
            return StructuredTaskMemory::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save_atomic(
        &self,
        session_id: &str,
        mem: &StructuredTaskMemory,
        active_token: Option<&str>,
    ) -> Result<()> {
        let redacted = redact_task_memory(mem, active_token);
        let payload = serde_json::to_string_pretty(&redacted)?;
        let summary_path = self.session_summary_path(session_id)?;
        write_atomic_regular_file(&summary_path, payload.as_bytes())?;
        Ok(())
    }
}

pub fn redact_task_memory(
    mem: &StructuredTaskMemory,
    active_token: Option<&str>,
) -> StructuredTaskMemory {
    let clean_vec = |items: &[String]| -> Vec<String> {
        items
            .iter()
            .map(|s| redact_secrets(s, active_token))
            .collect()
    };
    StructuredTaskMemory {
        facts: clean_vec(&mem.facts),
        decisions: clean_vec(&mem.decisions),
        constraints: clean_vec(&mem.constraints),
        completed: clean_vec(&mem.completed),
        failed: clean_vec(&mem.failed),
        active_files: clean_vec(&mem.active_files),
        open_questions: clean_vec(&mem.open_questions),
        next_actions: clean_vec(&mem.next_actions),
        source_turn_range: mem.source_turn_range.clone(),
        unverified_model_summary: mem.unverified_model_summary,
    }
}
