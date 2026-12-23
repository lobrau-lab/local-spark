use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_EXPORT_DIR: &str = "/Users/tk/projects/spark-exports";

/// Generates a human-readable, date-stamped session ID (`session-YYYY-MM-DD-<trace8>`).
pub fn generate_session_id(trace_id: &str) -> String {
    let iso = now_iso_utc();
    let date_part = iso.get(0..10).unwrap_or("2026-01-01");
    let short_trace: String = trace_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    let suffix = if short_trace.is_empty() {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        format!("{:08x}", secs & 0xffff_ffff)
    } else {
        short_trace.to_ascii_lowercase()
    };
    format!("session-{date_part}-{suffix}")
}

/// Redacts bearer tokens, API keys, private env vars, private key blocks, and an optional explicit auth token.
pub fn redact_secrets(input: &str, active_token: Option<&str>) -> String {
    let mut out = input.to_string();
    if let Some(tok) = active_token {
        let trimmed = tok.trim();
        if trimmed.len() >= 6 {
            out = out.replace(trimmed, "[REDACTED]");
        }
    }

    // Redact PEM private key blocks
    while let Some(start) = out.find("-----BEGIN ") {
        if let Some(end_rel) = out[start..].find("-----END ") {
            let end_line_start = start + end_rel;
            let end_pos = out[end_line_start..]
                .find("-----")
                .and_then(|first_dashes| {
                    let after = end_line_start + first_dashes + 5;
                    out[after..].find("-----").map(|tail| after + tail + 5)
                })
                .unwrap_or(out.len());
            out.replace_range(start..end_pos, "[REDACTED_PRIVATE_KEY]");
        } else {
            break;
        }
    }

    // Line-by-line token/header/private-env redaction
    let mut redacted_lines = Vec::new();
    for line in out.lines() {
        redacted_lines.push(redact_line_tokens(line));
    }
    let mut joined = redacted_lines.join("\n");
    if out.ends_with('\n') && !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn is_sensitive_env_key(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    if upper.len() < 3 || !upper.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return false;
    }
    let suffixes = [
        "_TOKEN",
        "_KEY",
        "_SECRET",
        "_PASSWORD",
        "_PASSWD",
        "_CREDENTIAL",
        "_CREDENTIALS",
        "_AUTH",
    ];
    matches!(
        upper.as_str(),
        "PASSWORD" | "PASSWD" | "SECRET" | "TOKEN" | "APIKEY" | "API_KEY" | "AUTH_TOKEN"
    ) || suffixes.iter().any(|suf| upper.ends_with(suf))
}

fn redact_line_tokens(line: &str) -> String {
    let lower_line = line.to_ascii_lowercase();

    // Fast path for Authorization header lines
    if lower_line.contains("authorization:") {
        if let Some(idx) = lower_line.find("authorization:") {
            let prefix = &line[..idx + "authorization:".len()];
            return format!("{prefix} [REDACTED]");
        }
    }

    // Check `export KEY=VAL` or `KEY=VAL` private environment variable patterns
    let trimmed_start = line.trim_start();
    let maybe_assignment = trimmed_start
        .strip_prefix("export ")
        .unwrap_or(trimmed_start);
    if let Some(eq_idx) = maybe_assignment.find('=') {
        let candidate_key = &maybe_assignment[..eq_idx];
        if is_sensitive_env_key(candidate_key) {
            let eq_in_line = line.find('=').unwrap_or(eq_idx);
            return format!("{}=[REDACTED]", &line[..eq_in_line]);
        }
    }

    let mut result = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let rem: String = chars[i..].iter().collect();
        let rem_lower = rem.to_ascii_lowercase();

        // Bearer <token>
        if rem_lower.starts_with("bearer ") {
            result.push_str(&rem[..7]);
            result.push_str("[REDACTED]");
            i += 7;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && chars[i] != '"'
                && chars[i] != '\''
            {
                i += 1;
            }
            continue;
        }

        // Inline key=value style secrets
        let kv_prefixes = [
            "evr_auth_token=",
            "evr_api_key=",
            "api_key=",
            "apikey=",
            "auth_token=",
            "access_token=",
            "hf_token=",
            "password=",
            "secret=",
        ];
        if let Some(matched) = kv_prefixes.iter().find(|p| rem_lower.starts_with(*p)) {
            let plen = matched.len();
            result.push_str(&rem[..plen]);
            result.push_str("[REDACTED]");
            i += plen;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && chars[i] != '"'
                && chars[i] != '\''
            {
                i += 1;
            }
            continue;
        }

        // Known token prefixes (sk-, ghp_, gho_, hf_, xoxb-, xoxp-)
        let tok_prefixes = ["sk-", "ghp_", "gho_", "hf_", "xoxb-", "xoxp-"];
        if tok_prefixes.iter().any(|p| rem.starts_with(p)) {
            result.push_str("[REDACTED]");
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '-' || chars[i] == '_')
            {
                i += 1;
            }
            continue;
        }

        result.push(chars[i]);
        i += 1;
    }
    result
}

pub fn now_iso_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix_utc(secs)
}

fn format_unix_utc(secs: u64) -> String {
    // Civil date from days since 1970-01-01 (Howard Hinnant algorithm)
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolRecordSummary {
    pub tool: String,
    pub target: String,
    pub policy: String,
    pub result: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub timestamp: String,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub role: String,
    pub content: String,
    pub model: String,
    pub trace_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolRecordSummary>,
}

/// Append-only per-session JSONL store under `.spark/sessions/<session_id>.jsonl`.
pub struct SessionStore {
    session_dir: PathBuf,
    file_path: PathBuf,
    session_id: String,
    started_at: String,
    records: Vec<SessionRecord>,
    visible_start_idx: usize,
    active_token: Option<String>,
}

impl SessionStore {
    pub fn resolve_default_dir(workspace: &Path) -> PathBuf {
        if let Ok(custom) = std::env::var("SPARK_SESSION_DIR") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_absolute() {
                    return p;
                }
                return workspace.join(p);
            }
        }
        workspace.join(".spark").join("sessions")
    }

    pub fn new(
        session_dir: PathBuf,
        session_id: String,
        active_token: Option<String>,
    ) -> Result<Self> {
        fs::create_dir_all(&session_dir)?;
        let safe_id = sanitize_filename_stem(&session_id)?;
        let file_path = session_dir.join(format!("{safe_id}.jsonl"));
        Ok(Self {
            session_dir,
            file_path,
            session_id: safe_id,
            started_at: now_iso_utc(),
            records: Vec::new(),
            visible_start_idx: 0,
            active_token,
        })
    }

    /// Explicitly loads an existing persisted session from disk (never called implicitly at startup).
    pub fn load_existing(
        session_dir: PathBuf,
        session_id: &str,
        active_token: Option<String>,
    ) -> Result<Self> {
        let safe_id = sanitize_filename_stem(session_id)?;
        let file_path = session_dir.join(format!("{safe_id}.jsonl"));
        if !file_path.is_file() {
            return Err(anyhow!(
                "Session '{safe_id}' not found in {}",
                session_dir.display()
            ));
        }
        let raw = fs::read_to_string(&file_path)?;
        let mut records = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: SessionRecord = serde_json::from_str(trimmed)
                .map_err(|e| anyhow!("Corrupt JSONL line in session '{safe_id}': {e}"))?;
            records.push(rec);
        }
        let started_at = records
            .first()
            .map(|r| r.timestamp.clone())
            .unwrap_or_else(now_iso_utc);
        Ok(Self {
            session_dir,
            file_path,
            session_id: safe_id,
            started_at,
            records,
            visible_start_idx: 0,
            active_token,
        })
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn started_at(&self) -> &str {
        &self.started_at
    }

    pub fn all_records(&self) -> &[SessionRecord] {
        &self.records
    }

    pub fn visible_records(&self) -> &[SessionRecord] {
        let start = self.visible_start_idx.min(self.records.len());
        &self.records[start..]
    }

    /// Clears the visible transcript view without deleting the persisted JSONL file.
    pub fn clear_visible(&mut self) {
        self.visible_start_idx = self.records.len();
    }

    pub fn append(&mut self, mut rec: SessionRecord) -> Result<()> {
        let tok = self.active_token.as_deref();
        rec.content = redact_secrets(&rec.content, tok);
        for t in &mut rec.tools {
            t.target = redact_secrets(&t.target, tok);
            t.result = redact_secrets(&t.result, tok);
        }
        let line = serde_json::to_string(&rec)?;
        fs::create_dir_all(&self.session_dir)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.file_path)?;
        writeln!(f, "{line}")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.file_path, fs::Permissions::from_mode(0o600));
        }
        self.records.push(rec);
        Ok(())
    }

    pub fn render_session_info(&self, current_model: &str, trace_id: &str) -> String {
        format!(
            "Session\n  session_id: {}\n  started_at: {}\n  model: {}\n  trace_id: {}\n  total_records: {}\n  visible_records: {}\n  file: {}",
            self.session_id,
            self.started_at,
            current_model,
            trace_id,
            self.records.len(),
            self.visible_records().len(),
            self.file_path.display()
        )
    }

    pub fn render_history(&self, recent_inputs: &[String]) -> String {
        let mut out = String::new();
        out.push_str(&format!("Session transcript ({})\n", self.session_id));
        let vis = self.visible_records();
        if vis.is_empty() {
            out.push_str("  (no visible turns in current session)\n");
        } else {
            for (idx, rec) in vis.iter().enumerate() {
                let preview: String = rec.content.replace('\n', " ");
                let clipped = if preview.chars().count() > 140 {
                    format!("{}…", preview.chars().take(139).collect::<String>())
                } else {
                    preview
                };
                out.push_str(&format!(
                    "  {}. [{}] {}: {}\n",
                    idx + 1,
                    rec.timestamp,
                    rec.role,
                    clipped
                ));
            }
        }
        out.push_str("\nRecent command/prompt history (.spark/history):\n");
        if recent_inputs.is_empty() {
            out.push_str("  (empty)\n");
        } else {
            let start = recent_inputs.len().saturating_sub(15);
            for (i, cmd) in recent_inputs[start..].iter().enumerate() {
                let safe = redact_secrets(cmd, self.active_token.as_deref());
                out.push_str(&format!("  {}. {}\n", start + i + 1, safe));
            }
        }
        out.trim_end().to_string()
    }
}

/// Lists persisted session files in `session_dir` (newest first).
pub fn list_persisted_sessions(session_dir: &Path) -> Result<Vec<(String, u64)>> {
    if !session_dir.exists() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    for entry in fs::read_dir(session_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            items.push((name, bytes));
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(items)
}

// ============================================================================
// Deterministic /export Command
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Markdown,
    Jsonl,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Markdown => "md",
            ExportFormat::Jsonl => "jsonl",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportRequest {
    pub format: ExportFormat,
    pub custom_name: Option<String>,
}

pub fn resolve_export_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("SPARK_EXPORT_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from(DEFAULT_EXPORT_DIR)
}

/// Parses `/export` arguments:
/// - `/export` -> Markdown with default session filename
/// - `/export markdown` | `/export md`
/// - `/export jsonl`
/// - `/export markdown <name>` | `/export jsonl <name>`
pub fn parse_export_args(arg_str: &str) -> Result<ExportRequest> {
    let tokens: Vec<&str> = arg_str.split_whitespace().collect();
    match tokens.as_slice() {
        [] => Ok(ExportRequest {
            format: ExportFormat::Markdown,
            custom_name: None,
        }),
        [fmt] => {
            let format = parse_format_token(fmt)?;
            Ok(ExportRequest {
                format,
                custom_name: None,
            })
        }
        [fmt, name] => {
            let format = parse_format_token(fmt)?;
            // Validate early so path traversal attempts in <name> fail immediately at parse/validation boundary.
            let _ = validate_raw_export_name(name)?;
            Ok(ExportRequest {
                format,
                custom_name: Some((*name).to_string()),
            })
        }
        _ => Err(anyhow!(
            "Usage: /export [markdown|jsonl] [name] (spaces in filename not allowed)"
        )),
    }
}

fn parse_format_token(tok: &str) -> Result<ExportFormat> {
    match tok.to_ascii_lowercase().as_str() {
        "markdown" | "md" => Ok(ExportFormat::Markdown),
        "jsonl" => Ok(ExportFormat::Jsonl),
        other => Err(anyhow!(
            "Unsupported export format '{other}'. Use 'markdown' or 'jsonl'."
        )),
    }
}

fn validate_raw_export_name(raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("Export filename cannot be empty"));
    }
    if trimmed.contains('\0')
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return Err(anyhow!(
            "Invalid export name '{trimmed}': path separators and '..' traversal are prohibited"
        ));
    }
    Ok(())
}

/// Validates and sanitizes a filename stem, rejecting path traversal, separators, NULs, or empty names.
pub fn sanitize_filename_stem(raw: &str) -> Result<String> {
    validate_raw_export_name(raw)?;
    let trimmed = raw.trim();
    let path = Path::new(trimmed);
    let mut comps = path.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => {
            return Err(anyhow!(
                "Invalid export name '{trimmed}': must be a single filename"
            ));
        }
    }
    let stem = trimmed
        .strip_suffix(".md")
        .or_else(|| trimmed.strip_suffix(".jsonl"))
        .unwrap_or(trimmed);
    if stem.is_empty() || stem.starts_with('.') {
        return Err(anyhow!(
            "Invalid export name '{trimmed}': hidden or empty filename rejected"
        ));
    }
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        return Err(anyhow!("Export filename contained no valid characters"));
    }
    Ok(cleaned)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportOutcome {
    Written(PathBuf),
    AlreadyExists(PathBuf),
}

/// Resolves the target export path strictly inside `export_dir`, ensuring no traversal escapes.
pub fn resolve_confined_export_path(
    export_dir: &Path,
    session_id: &str,
    req: &ExportRequest,
) -> Result<PathBuf> {
    fs::create_dir_all(export_dir)?;
    let canon_dir = export_dir.canonicalize()?;
    let stem = match &req.custom_name {
        Some(name) => sanitize_filename_stem(name)?,
        None => sanitize_filename_stem(session_id)?,
    };
    let filename = format!("{stem}.{}", req.format.extension());
    let candidate = canon_dir.join(&filename);
    if candidate.parent() != Some(canon_dir.as_path()) {
        return Err(anyhow!(
            "Refusing export path outside export directory: {}",
            candidate.display()
        ));
    }
    // Reject symlinks if the file already exists
    if let Ok(meta) = fs::symlink_metadata(&candidate) {
        if meta.file_type().is_symlink() {
            return Err(anyhow!(
                "Refusing to overwrite symlink at {}",
                candidate.display()
            ));
        }
    }
    Ok(candidate)
}

/// Renders and writes the current session's visible messages to Markdown or JSONL inside `export_dir`.
/// Never overwrites an existing file unless `allow_overwrite` is true.
pub fn export_current_session(
    store: &SessionStore,
    export_dir: &Path,
    req: &ExportRequest,
    current_model: &str,
    trace_id: &str,
    allow_overwrite: bool,
) -> Result<ExportOutcome> {
    let target = resolve_confined_export_path(export_dir, store.session_id(), req)?;
    if target.exists() && !allow_overwrite {
        return Ok(ExportOutcome::AlreadyExists(target));
    }
    let active_tok = store.active_token.as_deref();
    let payload = match req.format {
        ExportFormat::Markdown => {
            render_session_markdown(store, current_model, trace_id, active_tok)
        }
        ExportFormat::Jsonl => render_session_jsonl(store, active_tok)?,
    };
    fs::write(&target, payload)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&target, fs::Permissions::from_mode(0o600));
    }
    Ok(ExportOutcome::Written(target))
}

fn render_session_markdown(
    store: &SessionStore,
    current_model: &str,
    trace_id: &str,
    active_token: Option<&str>,
) -> String {
    let vis = store.visible_records();
    let mut md = String::new();
    md.push_str(&format!(
        "# Spark Session Export: {}\n\n",
        store.session_id()
    ));
    md.push_str(&format!("- **Session ID**: `{}`\n", store.session_id()));
    md.push_str(&format!("- **Started**: {}\n", store.started_at()));
    md.push_str(&format!("- **Exported**: {}\n", now_iso_utc()));
    md.push_str(&format!("- **Model**: `{}`\n", current_model));
    md.push_str(&format!("- **Trace ID**: `{}`\n", trace_id));
    md.push_str(&format!("- **Visible Messages**: {}\n\n", vis.len()));

    if vis.is_empty() {
        md.push_str("_No visible conversation turns in this session._\n");
        return md;
    }

    for (i, rec) in vis.iter().enumerate() {
        let heading = match rec.role.as_str() {
            "user" => "User",
            "assistant" => "Assistant",
            other => other,
        };
        md.push_str(&format!(
            "## {}. {} ({})\n\n",
            i + 1,
            heading,
            rec.timestamp
        ));
        md.push_str(&format!(
            "- **Model**: `{}` | **Trace**: `{}`",
            rec.model, rec.trace_id
        ));
        if let Some(job) = &rec.job_id {
            md.push_str(&format!(" | **Job**: `{job}`"));
        }
        if let Some(fr) = &rec.finish_reason {
            md.push_str(&format!(" | **Finish**: `{fr}`"));
        }
        if let (Some(pt), Some(ct)) = (rec.prompt_tokens, rec.completion_tokens) {
            md.push_str(&format!(" | **Tokens**: {pt} in / {ct} out"));
        }
        md.push_str("\n\n");

        let body = redact_secrets(&rec.content, active_token);
        md.push_str(&body);
        md.push_str("\n\n");
        if !rec.tools.is_empty() {
            md.push_str("### Tool Activity\n\n");
            for t in &rec.tools {
                md.push_str(&format!(
                    "- `{}` (`{}`) — policy: {}, summary: {}\n",
                    t.tool,
                    redact_secrets(&t.target, active_token),
                    t.policy,
                    redact_secrets(&t.result, active_token)
                ));
            }
            md.push('\n');
        }
    }
    md
}

fn render_session_jsonl(store: &SessionStore, active_token: Option<&str>) -> Result<String> {
    let mut out = String::new();
    for rec in store.visible_records() {
        let mut cloned = rec.clone();
        cloned.content = redact_secrets(&cloned.content, active_token);
        for t in &mut cloned.tools {
            t.target = redact_secrets(&t.target, active_token);
            t.result = redact_secrets(&t.result, active_token);
        }
        out.push_str(&serde_json::to_string(&cloned)?);
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(session_id: &str, role: &str, content: &str) -> SessionRecord {
        SessionRecord {
            timestamp: "2026-12-22T23:00:00Z".into(),
            session_id: session_id.into(),
            job_id: Some("job-1".into()),
            role: role.into(),
            content: content.into(),
            model: "mlx/evr-qwen".into(),
            trace_id: "715d680d0123456789abcdef01234567".into(),
            finish_reason: Some("stop".into()),
            prompt_tokens: Some(42),
            completion_tokens: Some(18),
            tools: vec![ToolRecordSummary {
                tool: "read_file".into(),
                target: "src/main.rs".into(),
                policy: "allowed".into(),
                result: "100 lines read".into(),
            }],
        }
    }

    #[test]
    fn test_generate_session_id_format() {
        let sid = generate_session_id("715d680d0123456789abcdef01234567");
        assert!(sid.starts_with("session-20"));
        assert!(sid.ends_with("-715d680d"));
    }

    #[test]
    fn test_secret_redaction_strips_bearer_keys_env_vars_and_active_token() {
        let raw = "Authorization: Bearer abc123secret\nEVR_AUTH_TOKEN=my_token_999\nexport AWS_SECRET_ACCESS_KEY=topsecret\nsk-live12345678\ncustom_tok_xyz";
        let clean = redact_secrets(raw, Some("custom_tok_xyz"));
        assert!(!clean.contains("abc123secret"));
        assert!(!clean.contains("my_token_999"));
        assert!(!clean.contains("topsecret"));
        assert!(!clean.contains("sk-live12345678"));
        assert!(!clean.contains("custom_tok_xyz"));
        assert!(clean.contains("[REDACTED]"));
    }

    #[test]
    fn test_session_persistence_explicit_restore_and_clear_preserves_jsonl() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = SessionStore::new(
            dir.path().to_path_buf(),
            "session-2026-12-23-715d680d".into(),
            Some("tok_secret_123".into()),
        )?;
        store.append(sample_record(
            "session-2026-12-23-715d680d",
            "user",
            "hello Bearer tok_secret_123",
        ))?;
        store.append(sample_record(
            "session-2026-12-23-715d680d",
            "assistant",
            "Hi there!",
        ))?;
        assert_eq!(store.all_records().len(), 2);
        assert_eq!(store.visible_records().len(), 2);

        // Starting a fresh SessionStore creates a distinct session and does NOT load old turns silently
        let fresh = SessionStore::new(
            dir.path().to_path_buf(),
            "session-2026-12-23-aaaaaaaa".into(),
            None,
        )?;
        assert!(fresh.all_records().is_empty());

        // Explicit load restores the prior persisted session
        let restored = SessionStore::load_existing(
            dir.path().to_path_buf(),
            "session-2026-12-23-715d680d",
            None,
        )?;
        assert_eq!(restored.all_records().len(), 2);

        // /clear clears visible transcript without deleting persisted JSONL
        store.clear_visible();
        assert_eq!(store.visible_records().len(), 0);
        assert_eq!(store.all_records().len(), 2);
        let disk = fs::read_to_string(store.file_path())?;
        assert_eq!(disk.lines().count(), 2);
        assert!(!disk.contains("tok_secret_123"));
        Ok(())
    }

    #[test]
    fn test_export_markdown_jsonl_traversal_and_overwrite_protection() -> Result<()> {
        let sess_dir = tempfile::tempdir()?;
        let export_dir = tempfile::tempdir()?;
        let mut store = SessionStore::new(
            sess_dir.path().to_path_buf(),
            "session-2026-12-22-715d680d".into(),
            Some("secret_bearer_xyz".into()),
        )?;
        store.append(sample_record(
            "session-2026-12-22-715d680d",
            "user",
            "Explain Bearer secret_bearer_xyz",
        ))?;
        store.append(sample_record(
            "session-2026-12-22-715d680d",
            "assistant",
            "Here is the answer.",
        ))?;

        // Default /export (no custom name) writes session-2026-12-22-715d680d.md
        let req_default = parse_export_args("")?;
        let out_def = export_current_session(
            &store,
            export_dir.path(),
            &req_default,
            "mlx/evr-qwen",
            "715d680d0123456789abcdef01234567",
            false,
        )?;
        if let ExportOutcome::Written(p) = out_def {
            assert_eq!(
                p.file_name().and_then(|s| s.to_str()),
                Some("session-2026-12-22-715d680d.md")
            );
        } else {
            panic!("expected Written");
        }

        // Export Markdown with custom name
        let req_md = parse_export_args("markdown summary")?;
        let out1 = export_current_session(
            &store,
            export_dir.path(),
            &req_md,
            "mlx/evr-qwen",
            "715d680d0123456789abcdef01234567",
            false,
        )?;
        let md_path = match out1 {
            ExportOutcome::Written(p) => p,
            other => panic!("expected Written, got {other:?}"),
        };
        let md_text = fs::read_to_string(&md_path)?;
        assert!(md_text.contains("# Spark Session Export: session-2026-12-22-715d680d"));
        assert!(md_text.contains("Tool Activity"));
        assert!(!md_text.contains("secret_bearer_xyz"));

        // Overwrite protection: second export without allow_overwrite returns AlreadyExists
        let out_dup = export_current_session(
            &store,
            export_dir.path(),
            &req_md,
            "mlx/evr-qwen",
            "715d680d0123456789abcdef01234567",
            false,
        )?;
        assert!(matches!(out_dup, ExportOutcome::AlreadyExists(_)));

        // Export JSONL
        let req_jsonl = parse_export_args("jsonl dump1")?;
        let out_jsonl = export_current_session(
            &store,
            export_dir.path(),
            &req_jsonl,
            "mlx/evr-qwen",
            "715d680d0123456789abcdef01234567",
            false,
        )?;
        let jsonl_path = match out_jsonl {
            ExportOutcome::Written(p) => p,
            other => panic!("expected Written, got {other:?}"),
        };
        let jsonl_text = fs::read_to_string(&jsonl_path)?;
        assert_eq!(jsonl_text.lines().count(), 2);
        assert!(!jsonl_text.contains("secret_bearer_xyz"));

        // Path traversal & absolute path rejection
        assert!(parse_export_args("markdown ../escape").is_err());
        assert!(parse_export_args("jsonl /etc/passwd").is_err());
        assert!(sanitize_filename_stem("../escape").is_err());
        assert!(sanitize_filename_stem("/etc/passwd").is_err());
        assert!(sanitize_filename_stem("sub/file").is_err());
        assert!(sanitize_filename_stem(".hidden").is_err());
        Ok(())
    }
}
