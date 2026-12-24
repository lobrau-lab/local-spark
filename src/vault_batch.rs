use crate::{evr_engine, extract_balanced_json, sandbox_cmd, session_store, LocalTool};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub const VAULT_SCHEMA_VERSION: &str = "vault-batch-v1";
pub const VAULT_EXTRACTION_PROMPT_VERSION: &str = "vault-extract-prompt-v1";
pub const DEFAULT_MAX_NOTES_PER_BATCH: usize = 6;
pub const DEFAULT_MAX_BYTES_PER_BATCH: usize = 16 * 1024;
pub const MAX_SINGLE_NOTE_BYTES: usize = 128 * 1024;
pub const DEFAULT_REPORT_FILENAME: &str = "obsidian-library-research.md";

const EXCLUDED_DIRS: &[&str] = &[".obsidian", ".trash", ".git", ".spark"];
pub const OBSIDIAN_CAPABILITY_NAME: &str = "obsidian-vault-readonly";
pub const OBSIDIAN_CAPABILITY_ROOT_ENV: &str = "SPARK_OBSIDIAN_VAULT_ROOT";

/// Returns the explicitly configured named capability root, if one is present and valid.
/// The crawler never falls back to the current directory or to an arbitrary external path.
pub fn configured_capability_root(workspace_root: &Path) -> Option<PathBuf> {
    let raw = std::env::var(OBSIDIAN_CAPABILITY_ROOT_ENV).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    validate_vault_root(trimmed, workspace_root).ok()
}

/// Resolves a requested vault strictly under the named `obsidian-vault-readonly` root.
pub fn validate_vault_root_in_capability(
    requested: &str,
    capability_root: &Path,
    workspace_root: &Path,
) -> Result<PathBuf> {
    let root = validate_vault_root(&capability_root.display().to_string(), workspace_root)?;
    let requested = requested.trim();
    let requested_path = Path::new(requested);
    let candidate_input = if requested.is_empty() || requested == "." {
        root.clone()
    } else if requested_path.is_absolute() {
        requested_path.to_path_buf()
    } else {
        root.join(requested_path)
    };
    let candidate = validate_vault_root(&candidate_input.display().to_string(), workspace_root)?;
    if candidate != root && !candidate.starts_with(&root) {
        return Err(anyhow!(
            "Vault path is outside the '{OBSIDIAN_CAPABILITY_NAME}' capability root"
        ));
    }
    Ok(candidate)
}

// ============================================================================
// 1. Public Data Types & Strict Extraction Schema
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultJobConfig {
    pub model: String,
    pub prompt_version: String,
    pub schema_version: String,
    pub max_notes_per_batch: usize,
    pub max_bytes_per_batch: usize,
    pub config_sha256: String,
}

impl VaultJobConfig {
    pub fn new(
        model: impl Into<String>,
        max_notes_per_batch: usize,
        max_bytes_per_batch: usize,
    ) -> Self {
        let model = model.into();
        let prompt_version = VAULT_EXTRACTION_PROMPT_VERSION.to_string();
        let schema_version = VAULT_SCHEMA_VERSION.to_string();
        let max_notes = max_notes_per_batch.clamp(1, 50);
        let max_bytes = max_bytes_per_batch.clamp(1024, MAX_SINGLE_NOTE_BYTES);
        let canonical = serde_json::json!({
            "max_bytes_per_batch": max_bytes,
            "max_notes_per_batch": max_notes,
            "model": model,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
        })
        .to_string();
        let config_sha256 = sandbox_cmd::sha256_hex(canonical.as_bytes());
        Self {
            model,
            prompt_version,
            schema_version,
            max_notes_per_batch: max_notes,
            max_bytes_per_batch: max_bytes,
            config_sha256,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VaultCompletionStatus {
    InProgress,
    Complete,
    Partial,
    Cancelled,
}

impl VaultCompletionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            VaultCompletionStatus::InProgress => "in_progress",
            VaultCompletionStatus::Complete => "complete",
            VaultCompletionStatus::Partial => "partial",
            VaultCompletionStatus::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NoteStatus {
    Pending,
    Completed,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BatchStatus {
    Pending,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NoteInventoryEntry {
    pub path: String,
    pub sha256: String,
    pub byte_len: usize,
    pub title: String,
    pub frontmatter_tags: Vec<String>,
    pub inline_tags: Vec<String>,
    pub aliases: Vec<String>,
    pub headings: Vec<String>,
    pub wikilinks: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkippedNoteRecord {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultInventory {
    pub vault_root: String,
    pub notes: Vec<NoteInventoryEntry>,
    pub skipped_symlinks: Vec<String>,
    pub skipped_unreadable: Vec<SkippedNoteRecord>,
    pub inventory_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnresolvedLink {
    pub source_path: String,
    pub target_raw: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DuplicateTitleGroup {
    pub normalized_title: String,
    pub match_kind: String,
    pub paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultGraph {
    pub note_count: usize,
    pub tag_index: BTreeMap<String, Vec<String>>,
    pub backlinks: BTreeMap<String, Vec<String>>,
    pub unresolved_links: Vec<UnresolvedLink>,
    pub orphan_notes: Vec<String>,
    pub duplicate_title_groups: Vec<DuplicateTitleGroup>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NoteExtraction {
    pub path: String,
    pub title: String,
    #[serde(default)]
    pub topics: Vec<String>,
    #[serde(default)]
    pub projects: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default)]
    pub links: Vec<String>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BatchExtractionResponse {
    pub notes: Vec<NoteExtraction>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchCheckpoint {
    pub batch_id: String,
    pub config_sha256: String,
    pub note_hashes: BTreeMap<String, String>,
    pub extractions: Vec<NoteExtraction>,
    pub completed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NoteManifestEntry {
    pub path: String,
    pub sha256: String,
    pub byte_len: usize,
    pub status: NoteStatus,
    pub batch_id: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchManifestEntry {
    pub batch_id: String,
    pub note_paths: Vec<String>,
    pub note_hashes: BTreeMap<String, String>,
    pub config_sha256: String,
    pub status: BatchStatus,
    pub checkpoint_file: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VaultJobManifest {
    pub job_id: String,
    pub vault_root: String,
    pub created_at: String,
    pub updated_at: String,
    pub config: VaultJobConfig,
    pub status: VaultCompletionStatus,
    pub total_notes: usize,
    pub completed_notes: usize,
    pub failed_notes: usize,
    pub skipped_notes_count: usize,
    pub pending_notes: usize,
    pub inventory_sha256: String,
    pub skipped_symlinks: Vec<String>,
    pub skipped_unreadable: Vec<SkippedNoteRecord>,
    pub notes: BTreeMap<String, NoteManifestEntry>,
    pub batches: Vec<BatchManifestEntry>,
}

#[derive(Debug, Clone)]
pub struct VaultRunResult {
    pub manifest: VaultJobManifest,
    pub graph: VaultGraph,
    pub checkpoint_dir: PathBuf,
    pub report_markdown: String,
    pub batches_reused: usize,
    pub batches_executed: usize,
}

// ============================================================================
// 2. Read-Only Vault Validation, Descriptor Reads & Inventory
// ============================================================================

/// Validates and canonicalizes a vault root path while rejecting NUL bytes, `..` traversal,
/// and symlinked roots. Relative paths are resolved against `workspace_root`.
pub fn validate_vault_root(raw_path: &str, workspace_root: &Path) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("Vault path cannot be empty"));
    }
    if trimmed.contains('\0') {
        return Err(anyhow!("Vault path contains NUL byte"));
    }
    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(anyhow!(
                "Parent directory traversal ('..') is prohibited in vault path: {trimmed}"
            ));
        }
    }

    let candidate = if p.is_absolute() {
        p.to_path_buf()
    } else {
        workspace_root.join(p)
    };

    // Check every newly traversed relative component for symlinks when relative,
    // and always verify the final target itself is not a symlink.
    if !p.is_absolute() {
        let mut cur = workspace_root.to_path_buf();
        for comp in p.components() {
            if let Component::Normal(seg) = comp {
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur).with_context(|| {
                    format!("Vault path component not found: {}", cur.display())
                })?;
                if meta.file_type().is_symlink() {
                    return Err(anyhow!(
                        "Symlink component rejected in vault path: {}",
                        cur.display()
                    ));
                }
            }
        }
    }

    let target_meta = std::fs::symlink_metadata(&candidate)
        .with_context(|| format!("Vault root not found: {}", candidate.display()))?;
    if target_meta.file_type().is_symlink() {
        return Err(anyhow!(
            "Symlinked vault root rejected: {}",
            candidate.display()
        ));
    }
    if !target_meta.is_dir() {
        return Err(anyhow!(
            "Vault root is not a directory: {}",
            candidate.display()
        ));
    }
    candidate
        .canonicalize()
        .with_context(|| format!("Failed to canonicalize vault root: {}", candidate.display()))
}

/// Opens a file strictly beneath `vault_root` using component-wise `openat(..., O_NOFOLLOW)`
/// so intermediate or leaf symlinks are rejected at the kernel level (TOCTOU-safe).
pub fn read_note_readonly_nofollow(
    vault_root: &Path,
    rel_path: &str,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let rel = Path::new(rel_path);
    if rel_path.is_empty() || rel.is_absolute() || rel_path.starts_with('/') {
        return Err(anyhow!("Absolute or empty note path rejected: {rel_path}"));
    }
    let mut comps = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => comps.push(s),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(anyhow!("Unsafe note path rejected: {rel_path}"));
            }
        }
    }
    if comps.is_empty() {
        return Err(anyhow!("Empty note path rejected"));
    }

    let root_fd = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(vault_root)
        .with_context(|| format!("Failed to open vault root: {}", vault_root.display()))?;

    let leaf = comps.pop().unwrap();
    let mut current_dir: Option<File> = None;
    for dir_os in comps {
        let dir_cstr = CString::new(dir_os.as_bytes())
            .map_err(|_| anyhow!("NUL byte in directory component"))?;
        let parent_fd = current_dir
            .as_ref()
            .map(|f| f.as_raw_fd())
            .unwrap_or_else(|| root_fd.as_raw_fd());
        let next_fd = unsafe {
            libc::openat(
                parent_fd,
                dir_cstr.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(anyhow!(
                "Vault directory traversal failed (symlink or missing) at '{}': {err}",
                dir_os.to_string_lossy()
            ));
        }
        current_dir = Some(unsafe { File::from_raw_fd(next_fd) });
    }

    let leaf_cstr =
        CString::new(leaf.as_bytes()).map_err(|_| anyhow!("NUL byte in note filename"))?;
    let dir_fd = current_dir
        .as_ref()
        .map(|f| f.as_raw_fd())
        .unwrap_or_else(|| root_fd.as_raw_fd());
    let fd = unsafe {
        libc::openat(
            dir_fd,
            leaf_cstr.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(anyhow!(
            "Failed to open note read-only with O_NOFOLLOW '{rel_path}': {err}"
        ));
    }
    let file = unsafe { File::from_raw_fd(fd) };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(anyhow!("Target is not a regular file: {rel_path}"));
    }
    if meta.len() as usize > max_bytes {
        return Err(anyhow!(
            "Note exceeds max byte limit ({} > {} bytes): {rel_path}",
            meta.len(),
            max_bytes
        ));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take((max_bytes + 1) as u64).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(anyhow!(
            "Note exceeded max byte limit while reading: {rel_path}"
        ));
    }
    Ok(buf)
}

/// Recursively inventories all Markdown notes in `vault_root` strictly read-only.
/// Excludes `.obsidian/`, `.trash/`, `.git/`, `.spark/`, and non-Markdown files.
/// Never follows symlinks; records encountered symlinks explicitly.
pub fn inventory_vault(vault_root: &Path) -> Result<VaultInventory> {
    let mut md_rel_paths: Vec<String> = Vec::new();
    let mut skipped_symlinks: Vec<String> = Vec::new();
    let mut skipped_unreadable: Vec<SkippedNoteRecord> = Vec::new();

    walk_vault_readonly(
        vault_root,
        vault_root,
        &mut md_rel_paths,
        &mut skipped_symlinks,
        &mut skipped_unreadable,
    )?;

    md_rel_paths.sort();
    skipped_symlinks.sort();
    skipped_unreadable.sort_by(|a, b| a.path.cmp(&b.path));

    let mut notes = Vec::with_capacity(md_rel_paths.len());
    for rel in md_rel_paths {
        match read_note_readonly_nofollow(vault_root, &rel, MAX_SINGLE_NOTE_BYTES) {
            Ok(bytes) => {
                let sha256 = sandbox_cmd::sha256_hex(&bytes);
                let byte_len = bytes.len();
                match String::from_utf8(bytes) {
                    Ok(content) => {
                        let parsed = parse_markdown_static_meta(&rel, &content);
                        notes.push(NoteInventoryEntry {
                            path: rel,
                            sha256,
                            byte_len,
                            title: parsed.title,
                            frontmatter_tags: parsed.frontmatter_tags,
                            inline_tags: parsed.inline_tags,
                            aliases: parsed.aliases,
                            headings: parsed.headings,
                            wikilinks: parsed.wikilinks,
                        });
                    }
                    Err(e) => {
                        skipped_unreadable.push(SkippedNoteRecord {
                            path: rel,
                            reason: format!("invalid UTF-8: {e}"),
                        });
                    }
                }
            }
            Err(e) => {
                skipped_unreadable.push(SkippedNoteRecord {
                    path: rel,
                    reason: e.to_string(),
                });
            }
        }
    }

    let mut digest_input = String::new();
    for n in &notes {
        digest_input.push_str(&format!("{}:{}:{}\n", n.path, n.sha256, n.byte_len));
    }
    let inventory_sha256 = sandbox_cmd::sha256_hex(digest_input.as_bytes());

    Ok(VaultInventory {
        vault_root: vault_root.display().to_string(),
        notes,
        skipped_symlinks,
        skipped_unreadable,
        inventory_sha256,
    })
}

fn walk_vault_readonly(
    root: &Path,
    dir: &Path,
    md_paths: &mut Vec<String>,
    skipped_symlinks: &mut Vec<String>,
    skipped_unreadable: &mut Vec<SkippedNoteRecord>,
) -> Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            let rel = dir
                .strip_prefix(root)
                .unwrap_or(dir)
                .to_string_lossy()
                .replace('\\', "/");
            skipped_unreadable.push(SkippedNoteRecord {
                path: rel,
                reason: format!("read_dir failed: {e}"),
            });
            return Ok(());
        }
    };

    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let name = entry.file_name().to_string_lossy().to_string();
        let path = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(e) => {
                skipped_unreadable.push(SkippedNoteRecord {
                    path: rel,
                    reason: format!("file_type error: {e}"),
                });
                continue;
            }
        };

        if ft.is_symlink() {
            skipped_symlinks.push(rel);
            continue;
        }

        if ft.is_dir() {
            if EXCLUDED_DIRS.contains(&name.as_str()) {
                continue;
            }
            walk_vault_readonly(root, &path, md_paths, skipped_symlinks, skipped_unreadable)?;
        } else if ft.is_file() {
            if is_markdown_filename(&name) {
                md_paths.push(rel);
            }
        }
    }
    Ok(())
}

fn is_markdown_filename(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("md"))
        .unwrap_or(false)
}

// ============================================================================
// 3. Deterministic Markdown Metadata & Graph Builder
// ============================================================================

struct ParsedMarkdownMeta {
    title: String,
    frontmatter_tags: Vec<String>,
    inline_tags: Vec<String>,
    aliases: Vec<String>,
    headings: Vec<String>,
    wikilinks: Vec<String>,
}

fn parse_markdown_static_meta(rel_path: &str, content: &str) -> ParsedMarkdownMeta {
    let mut fm_title: Option<String> = None;
    let mut fm_tags: BTreeSet<String> = BTreeSet::new();
    let mut aliases: BTreeSet<String> = BTreeSet::new();
    let mut body_start_line = 0usize;

    let lines: Vec<&str> = content.lines().collect();
    if lines.first().map(|l| l.trim()) == Some("---") {
        if let Some(end_idx) = lines.iter().skip(1).position(|l| l.trim() == "---") {
            let fm_lines = &lines[1..=end_idx];
            body_start_line = end_idx + 2;
            let mut active_list_key: Option<&str> = None;
            for line in fm_lines {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some(item) = trimmed.strip_prefix("- ") {
                    let val = unquote_yaml(item.trim());
                    if !val.is_empty() {
                        match active_list_key {
                            Some("tags") => {
                                fm_tags.insert(val.trim_start_matches('#').to_string());
                            }
                            Some("aliases") => {
                                aliases.insert(val);
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                active_list_key = None;
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim();
                    match key.as_str() {
                        "title" => {
                            let clean = unquote_yaml(val);
                            if !clean.is_empty() {
                                fm_title = Some(clean);
                            }
                        }
                        "tags" | "tag" => {
                            if val.is_empty() {
                                active_list_key = Some("tags");
                            } else {
                                for tok in parse_yaml_inline_list(val) {
                                    let t = tok.trim_start_matches('#').to_string();
                                    if !t.is_empty() {
                                        fm_tags.insert(t);
                                    }
                                }
                            }
                        }
                        "aliases" | "alias" => {
                            if val.is_empty() {
                                active_list_key = Some("aliases");
                            } else {
                                for tok in parse_yaml_inline_list(val) {
                                    if !tok.is_empty() {
                                        aliases.insert(tok);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut headings: Vec<String> = Vec::new();
    let mut inline_tags: BTreeSet<String> = BTreeSet::new();
    let mut wikilinks: BTreeSet<String> = BTreeSet::new();
    let mut first_h1: Option<String> = None;
    let mut in_code_fence = false;

    for line in lines.iter().skip(body_start_line) {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence {
            continue;
        }

        // Headings (# .. ######)
        if trimmed.starts_with('#') {
            let hashes = trimmed.chars().take_while(|&c| c == '#').count();
            if (1..=6).contains(&hashes) {
                let rest = &trimmed[hashes..];
                if rest.starts_with(' ') || rest.starts_with('\t') {
                    let h = rest.trim().to_string();
                    if !h.is_empty() {
                        if hashes == 1 && first_h1.is_none() {
                            first_h1 = Some(h.clone());
                        }
                        headings.push(h);
                    }
                }
            }
        }

        // Wikilinks [[target]] / [[target|alias]] / [[target#section]]
        extract_wikilinks_from_line(line, &mut wikilinks);

        // Inline #tags
        extract_inline_tags_from_line(line, &mut inline_tags);
    }

    let fallback_stem = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_string();
    let title = fm_title.or(first_h1).unwrap_or(fallback_stem);

    ParsedMarkdownMeta {
        title,
        frontmatter_tags: fm_tags.into_iter().collect(),
        inline_tags: inline_tags.into_iter().collect(),
        aliases: aliases.into_iter().collect(),
        headings,
        wikilinks: wikilinks.into_iter().collect(),
    }
}

fn unquote_yaml(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        t[1..t.len() - 1].trim().to_string()
    } else {
        t.to_string()
    }
}

fn parse_yaml_inline_list(s: &str) -> Vec<String> {
    let inner = s
        .trim()
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .unwrap_or(s);
    inner
        .split(',')
        .map(unquote_yaml)
        .filter(|x| !x.is_empty())
        .collect()
}

fn extract_wikilinks_from_line(line: &str, out: &mut BTreeSet<String>) {
    let mut rest = line;
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("]]") else {
            break;
        };
        let raw_inner = &after[..end];
        let before_pipe = raw_inner.split('|').next().unwrap_or(raw_inner);
        let target = before_pipe.split('#').next().unwrap_or(before_pipe).trim();
        if !target.is_empty() {
            out.insert(target.to_string());
        }
        rest = &after[end + 2..];
    }
}

fn extract_inline_tags_from_line(line: &str, out: &mut BTreeSet<String>) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'(';
            if prev_ok && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric()
                        || matches!(bytes[end], b'-' | b'_' | b'/'))
                {
                    end += 1;
                }
                if end > start {
                    if let Ok(tag) = std::str::from_utf8(&bytes[start..end]) {
                        out.insert(tag.to_string());
                    }
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

fn normalize_title_key(s: &str) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn title_tokens(norm: &str) -> BTreeSet<&str> {
    norm.split_whitespace().filter(|t| t.len() >= 2).collect()
}

pub fn build_vault_graph(inventory: &VaultInventory) -> VaultGraph {
    let mut tag_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut stem_lookup: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut path_lookup: BTreeMap<String, String> = BTreeMap::new();
    let mut alias_lookup: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for note in &inventory.notes {
        let lower_path = note.path.to_ascii_lowercase();
        let no_ext = lower_path
            .strip_suffix(".md")
            .unwrap_or(&lower_path)
            .to_string();
        path_lookup.insert(lower_path.clone(), note.path.clone());
        path_lookup.insert(no_ext, note.path.clone());

        if let Some(stem) = Path::new(&note.path).file_stem().and_then(|s| s.to_str()) {
            stem_lookup
                .entry(stem.to_ascii_lowercase())
                .or_default()
                .push(note.path.clone());
        }
        for alias in &note.aliases {
            alias_lookup
                .entry(alias.to_ascii_lowercase())
                .or_default()
                .push(note.path.clone());
        }
        for tag in note.frontmatter_tags.iter().chain(note.inline_tags.iter()) {
            tag_map
                .entry(tag.to_ascii_lowercase())
                .or_default()
                .insert(note.path.clone());
        }
    }

    let mut backlinks_set: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut outgoing_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut unresolved_links: Vec<UnresolvedLink> = Vec::new();

    for note in &inventory.notes {
        for raw_link in &note.wikilinks {
            let key = raw_link.trim().replace('\\', "/").to_ascii_lowercase();
            let key_no_ext = key.strip_suffix(".md").unwrap_or(&key);
            let resolved = path_lookup
                .get(&key)
                .or_else(|| path_lookup.get(key_no_ext))
                .cloned()
                .or_else(|| stem_lookup.get(key_no_ext).and_then(|v| v.first()).cloned())
                .or_else(|| {
                    alias_lookup
                        .get(key_no_ext)
                        .and_then(|v| v.first())
                        .cloned()
                });

            if let Some(target_path) = resolved {
                if target_path != note.path {
                    backlinks_set
                        .entry(target_path)
                        .or_default()
                        .insert(note.path.clone());
                    *outgoing_count.entry(note.path.clone()).or_default() += 1;
                }
            } else {
                unresolved_links.push(UnresolvedLink {
                    source_path: note.path.clone(),
                    target_raw: raw_link.clone(),
                });
            }
        }
    }

    unresolved_links.sort_by(|a, b| {
        a.source_path
            .cmp(&b.source_path)
            .then_with(|| a.target_raw.cmp(&b.target_raw))
    });

    let backlinks: BTreeMap<String, Vec<String>> = backlinks_set
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect();

    let mut orphan_notes: Vec<String> = inventory
        .notes
        .iter()
        .filter(|n| {
            !backlinks.contains_key(&n.path)
                && outgoing_count.get(&n.path).copied().unwrap_or(0) == 0
        })
        .map(|n| n.path.clone())
        .collect();
    orphan_notes.sort();

    // Deterministic duplicate-title detection: exact normalized title + Jaccard >= 0.80 similarity.
    let mut exact_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut norm_titles: Vec<(String, String)> = Vec::new();
    for note in &inventory.notes {
        let norm = normalize_title_key(&note.title);
        if !norm.is_empty() {
            exact_groups
                .entry(norm.clone())
                .or_default()
                .push(note.path.clone());
            norm_titles.push((norm, note.path.clone()));
        }
    }

    let mut duplicate_title_groups: Vec<DuplicateTitleGroup> = Vec::new();
    let mut seen_exact_keys: BTreeSet<String> = BTreeSet::new();
    for (norm, mut paths) in exact_groups {
        if paths.len() > 1 {
            paths.sort();
            seen_exact_keys.insert(norm.clone());
            duplicate_title_groups.push(DuplicateTitleGroup {
                normalized_title: norm,
                match_kind: "exact_normalized".to_string(),
                paths,
            });
        }
    }

    // Near-duplicate deterministic Jaccard (>= 0.80) over distinct multi-token normalized titles.
    let unique_multi: Vec<(String, Vec<String>)> = {
        let mut by_norm: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (norm, path) in norm_titles {
            if title_tokens(&norm).len() >= 3 {
                by_norm.entry(norm).or_default().push(path);
            }
        }
        by_norm.into_iter().collect()
    };
    let mut visited_near: BTreeSet<usize> = BTreeSet::new();
    for i in 0..unique_multi.len() {
        if visited_near.contains(&i) {
            continue;
        }
        let ti = title_tokens(&unique_multi[i].0);
        let mut cluster_paths: BTreeSet<String> = BTreeSet::new();
        for j in (i + 1)..unique_multi.len() {
            if visited_near.contains(&j) {
                continue;
            }
            let tj = title_tokens(&unique_multi[j].0);
            let inter = ti.intersection(&tj).count();
            let union = ti.union(&tj).count();
            if union > 0 && (inter * 100 >= union * 80) {
                visited_near.insert(j);
                for p in &unique_multi[i].1 {
                    cluster_paths.insert(p.clone());
                }
                for p in &unique_multi[j].1 {
                    cluster_paths.insert(p.clone());
                }
            }
        }
        if cluster_paths.len() > 1 {
            visited_near.insert(i);
            duplicate_title_groups.push(DuplicateTitleGroup {
                normalized_title: unique_multi[i].0.clone(),
                match_kind: "token_jaccard>=0.80".to_string(),
                paths: cluster_paths.into_iter().collect(),
            });
        }
    }

    let tag_index: BTreeMap<String, Vec<String>> = tag_map
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect();

    VaultGraph {
        note_count: inventory.notes.len(),
        tag_index,
        backlinks,
        unresolved_links,
        orphan_notes,
        duplicate_title_groups,
    }
}

// ============================================================================
// 4. Stateless Extraction Interface, Prompt & Strict Schema Validator
// ============================================================================

pub trait VaultExtractor {
    fn extract_batch(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        cancel: &AtomicBool,
    ) -> Result<String>;
}

pub struct EvrStatelessExtractor {
    cfg: evr_engine::EvrUniversalConfig,
    timeout: Duration,
}

impl EvrStatelessExtractor {
    pub fn new(cfg: evr_engine::EvrUniversalConfig) -> Self {
        Self {
            cfg,
            timeout: Duration::from_secs(90),
        }
    }
}

impl VaultExtractor for EvrStatelessExtractor {
    fn extract_batch(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        cancel: &AtomicBool,
    ) -> Result<String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled by operator"));
        }
        let url = format!(
            "{}/v1/chat/completions",
            self.cfg.base_url.trim_end_matches('/')
        );
        let req = evr_engine::attach_auth(ureq::post(&url).timeout(self.timeout), &self.cfg);
        let resp_val: serde_json::Value = req
            .send_json(serde_json::json!({
                "model": self.cfg.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.0,
                "max_tokens": 2048,
                "stream": false
            }))
            .map_err(|e| anyhow!("EVR stateless batch request failed: {e}"))?
            .into_json()
            .map_err(|e| anyhow!("EVR batch JSON decode failed: {e}"))?;

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled by operator"));
        }

        resp_val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .map(str::to_string)
            .ok_or_else(|| anyhow!("EVR returned empty batch extraction content"))
    }
}

pub fn build_batch_prompts(notes: &[(String, String)]) -> (String, String) {
    let system_prompt = format!(
        "You are a deterministic Obsidian note extractor ({VAULT_EXTRACTION_PROMPT_VERSION}, schema {VAULT_SCHEMA_VERSION}).\n\
         Analyze ONLY the notes provided in this message. Do not invent facts or reference unread files.\n\
         Output strictly ONE valid JSON object with NO markdown prose and NO extra keys:\n\
         {{\"notes\": [{{\"path\": \"<exact path>\", \"title\": \"<title>\", \"topics\": [\"...\"], \"projects\": [\"...\"], \"entities\": [\"...\"], \"decisions\": [\"...\"], \"open_questions\": [\"...\"], \"links\": [\"...\"], \"summary\": \"<concise 1-3 sentence summary>\"}}]}}\n\
         Include EVERY input note path exactly once."
    );

    let mut user_prompt = String::from("Extract structured metadata for these Markdown notes:\n\n");
    for (path, content) in notes {
        user_prompt.push_str(&format!(
            "=== NOTE START: {path} ===\n{content}\n=== NOTE END: {path} ===\n\n"
        ));
    }
    (system_prompt, user_prompt)
}

pub fn validate_batch_response(
    raw: &str,
    expected_paths: &[String],
) -> Result<Vec<NoteExtraction>> {
    let trimmed = raw.trim();
    let parsed: BatchExtractionResponse = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => {
            let extracted = extract_balanced_json(trimmed)
                .ok_or_else(|| anyhow!("No balanced JSON object found in model batch response"))?;
            serde_json::from_str(extracted)
                .map_err(|e| anyhow!("Batch response failed strict schema validation: {e}"))?
        }
    };

    let expected_set: BTreeSet<&str> = expected_paths.iter().map(String::as_str).collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for item in &parsed.notes {
        if !expected_set.contains(item.path.as_str()) {
            return Err(anyhow!(
                "Batch response contained unexpected note path: '{}'",
                item.path
            ));
        }
        if !seen.insert(item.path.clone()) {
            return Err(anyhow!(
                "Batch response contained duplicate note path: '{}'",
                item.path
            ));
        }
        if item.summary.trim().is_empty() {
            return Err(anyhow!(
                "Batch response had empty summary for note '{}'",
                item.path
            ));
        }
    }

    for exp in expected_paths {
        if !seen.contains(exp) {
            return Err(anyhow!(
                "Batch response omitted required note path: '{exp}'"
            ));
        }
    }

    Ok(parsed.notes)
}

// ============================================================================
// 5. Atomic Checkpoint Storage & Batch Scheduler
// ============================================================================

fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(anyhow!(
                "Refusing to overwrite symlinked checkpoint file: {}",
                path.display()
            ));
        }
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_name = format!(
        ".{}.tmp_{}_{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("ckpt"),
        std::process::id(),
        nanos
    );
    let tmp_path = path.with_file_name(tmp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp_path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

pub fn deterministic_job_id(vault_root: &Path) -> String {
    let hash = sandbox_cmd::sha256_hex(vault_root.display().to_string().as_bytes());
    format!("vault-{}", &hash[..12])
}

pub fn checkpoint_dir_for_vault(workspace_root: &Path, vault_root: &Path) -> PathBuf {
    workspace_root
        .join(".spark")
        .join("vault_jobs")
        .join(deterministic_job_id(vault_root))
}

pub fn load_existing_manifest(checkpoint_dir: &Path) -> Result<Option<VaultJobManifest>> {
    let manifest_path = checkpoint_dir.join("manifest.json");
    if !manifest_path.exists() {
        return Ok(None);
    }
    let meta = std::fs::symlink_metadata(&manifest_path)?;
    if meta.file_type().is_symlink() {
        return Err(anyhow!(
            "Refusing to read symlinked manifest: {}",
            manifest_path.display()
        ));
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let manifest: VaultJobManifest = serde_json::from_str(&raw)
        .with_context(|| format!("Malformed manifest at {}", manifest_path.display()))?;
    Ok(Some(manifest))
}

fn load_valid_reusable_extractions(
    checkpoint_dir: &Path,
    prev: &VaultJobManifest,
    current_hashes: &BTreeMap<String, String>,
    config: &VaultJobConfig,
) -> (BTreeMap<String, NoteExtraction>, usize) {
    let mut reused: BTreeMap<String, NoteExtraction> = BTreeMap::new();
    let mut batches_reused = 0usize;

    if prev.config.config_sha256 != config.config_sha256 {
        return (reused, 0);
    }

    for batch in &prev.batches {
        if batch.status != BatchStatus::Completed || batch.config_sha256 != config.config_sha256 {
            continue;
        }
        let ckpt_path = checkpoint_dir.join(&batch.checkpoint_file);
        let Ok(meta) = std::fs::symlink_metadata(&ckpt_path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&ckpt_path) else {
            continue;
        };
        let Ok(ckpt) = serde_json::from_str::<BatchCheckpoint>(&raw) else {
            continue;
        };
        if ckpt.config_sha256 != config.config_sha256 {
            continue;
        }

        // Reuse every note inside the valid checkpoint whose current hash still matches.
        let mut any_reused_in_batch = false;
        for ext in ckpt.extractions {
            let prev_hash = ckpt.note_hashes.get(&ext.path);
            let cur_hash = current_hashes.get(&ext.path);
            if prev_hash.is_some() && prev_hash == cur_hash {
                reused.insert(ext.path.clone(), ext);
                any_reused_in_batch = true;
            }
        }
        if any_reused_in_batch {
            batches_reused += 1;
        }
    }

    (reused, batches_reused)
}

fn build_batches<'a>(
    notes: &[&'a NoteInventoryEntry],
    max_notes: usize,
    max_bytes: usize,
) -> Vec<Vec<&'a NoteInventoryEntry>> {
    let mut batches: Vec<Vec<&'a NoteInventoryEntry>> = Vec::new();
    let mut cur: Vec<&'a NoteInventoryEntry> = Vec::new();
    let mut cur_bytes = 0usize;

    for &note in notes {
        let would_exceed = !cur.is_empty()
            && (cur.len() >= max_notes || cur_bytes.saturating_add(note.byte_len) > max_bytes);
        if would_exceed {
            batches.push(std::mem::take(&mut cur));
            cur_bytes = 0;
        }
        cur_bytes = cur_bytes.saturating_add(note.byte_len);
        cur.push(note);
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

/// Runs the deterministic Vault Job Controller end-to-end:
/// inventory -> graph -> checkpoint resume -> stateless bounded extraction -> atomic checkpoints -> synthesis.
/// Never modifies the vault and never writes the final report file automatically.
pub fn run_vault_batch_job<E: VaultExtractor>(
    vault_root: &Path,
    checkpoint_dir: &Path,
    config: VaultJobConfig,
    extractor: &E,
    cancel: &AtomicBool,
    fresh: bool,
    inventory_only: bool,
) -> Result<VaultRunResult> {
    let inventory = inventory_vault(vault_root)?;
    let graph = build_vault_graph(&inventory);
    std::fs::create_dir_all(checkpoint_dir.join("batches"))?;
    atomic_write_json(&checkpoint_dir.join("graph.json"), &graph)?;

    let current_hashes: BTreeMap<String, String> = inventory
        .notes
        .iter()
        .map(|n| (n.path.clone(), n.sha256.clone()))
        .collect();

    let existing_manifest = if fresh {
        None
    } else {
        load_existing_manifest(checkpoint_dir)?
    };

    let (mut completed_extractions, batches_reused) = match &existing_manifest {
        Some(prev) => {
            load_valid_reusable_extractions(checkpoint_dir, prev, &current_hashes, &config)
        }
        None => (BTreeMap::new(), 0),
    };

    let now = session_store::now_iso_utc();
    let created_at = existing_manifest
        .as_ref()
        .map(|m| m.created_at.clone())
        .unwrap_or_else(|| now.clone());

    let mut note_manifest: BTreeMap<String, NoteManifestEntry> = BTreeMap::new();
    let mut pending_entries: Vec<&NoteInventoryEntry> = Vec::new();

    for note in &inventory.notes {
        if completed_extractions.contains_key(&note.path) {
            note_manifest.insert(
                note.path.clone(),
                NoteManifestEntry {
                    path: note.path.clone(),
                    sha256: note.sha256.clone(),
                    byte_len: note.byte_len,
                    status: NoteStatus::Completed,
                    batch_id: Some("reused".to_string()),
                    error: None,
                },
            );
        } else {
            note_manifest.insert(
                note.path.clone(),
                NoteManifestEntry {
                    path: note.path.clone(),
                    sha256: note.sha256.clone(),
                    byte_len: note.byte_len,
                    status: NoteStatus::Pending,
                    batch_id: None,
                    error: None,
                },
            );
            pending_entries.push(note);
        }
    }

    let mut batch_entries: Vec<BatchManifestEntry> = Vec::new();
    // Preserve reused notes in a deterministic synthetic checkpoint index if any exist.
    if !completed_extractions.is_empty() {
        let mut reused_hashes = BTreeMap::new();
        let mut reused_paths = Vec::new();
        let mut reused_exts = Vec::new();
        for (p, ext) in &completed_extractions {
            if let Some(h) = current_hashes.get(p) {
                reused_hashes.insert(p.clone(), h.clone());
                reused_paths.push(p.clone());
                reused_exts.push(ext.clone());
            }
        }
        let ckpt_rel = "batches/batch_0000_reused.json".to_string();
        atomic_write_json(
            &checkpoint_dir.join(&ckpt_rel),
            &BatchCheckpoint {
                batch_id: "batch_0000_reused".to_string(),
                config_sha256: config.config_sha256.clone(),
                note_hashes: reused_hashes.clone(),
                extractions: reused_exts,
                completed_at: session_store::now_iso_utc(),
            },
        )?;
        batch_entries.push(BatchManifestEntry {
            batch_id: "batch_0000_reused".to_string(),
            note_paths: reused_paths,
            note_hashes: reused_hashes,
            config_sha256: config.config_sha256.clone(),
            status: BatchStatus::Completed,
            checkpoint_file: ckpt_rel,
            error: None,
        });
    }

    let planned_batches = build_batches(
        &pending_entries,
        config.max_notes_per_batch,
        config.max_bytes_per_batch,
    );

    let mut batches_executed = 0usize;
    let mut was_cancelled = false;

    if !inventory_only {
        for (idx, batch) in planned_batches.iter().enumerate() {
            let batch_id = format!("batch_{:04}", idx + 1);
            let ckpt_rel = format!("batches/{batch_id}.json");
            let note_paths: Vec<String> = batch.iter().map(|n| n.path.clone()).collect();
            let note_hashes: BTreeMap<String, String> = batch
                .iter()
                .map(|n| (n.path.clone(), n.sha256.clone()))
                .collect();

            if cancel.load(Ordering::Relaxed) {
                was_cancelled = true;
                batch_entries.push(BatchManifestEntry {
                    batch_id,
                    note_paths,
                    note_hashes,
                    config_sha256: config.config_sha256.clone(),
                    status: BatchStatus::Cancelled,
                    checkpoint_file: ckpt_rel,
                    error: Some("cancelled by operator before batch start".to_string()),
                });
                break;
            }

            // Re-read notes read-only with O_NOFOLLOW right before extraction and verify SHA-256.
            let mut batch_inputs: Vec<(String, String)> = Vec::with_capacity(batch.len());
            let mut read_err: Option<String> = None;
            for note in batch {
                match read_note_readonly_nofollow(vault_root, &note.path, MAX_SINGLE_NOTE_BYTES) {
                    Ok(bytes) => {
                        let live_hash = sandbox_cmd::sha256_hex(&bytes);
                        if live_hash != note.sha256 {
                            read_err = Some(format!(
                                "source note '{}' changed during job (expected {}, got {})",
                                note.path, note.sha256, live_hash
                            ));
                            break;
                        }
                        match String::from_utf8(bytes) {
                            Ok(text) => batch_inputs.push((note.path.clone(), text)),
                            Err(e) => {
                                read_err = Some(format!("invalid UTF-8 in '{}': {e}", note.path));
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        read_err = Some(e.to_string());
                        break;
                    }
                }
            }

            if let Some(err_msg) = read_err {
                for p in &note_paths {
                    if let Some(m) = note_manifest.get_mut(p) {
                        m.status = NoteStatus::Failed;
                        m.batch_id = Some(batch_id.clone());
                        m.error = Some(err_msg.clone());
                    }
                }
                batch_entries.push(BatchManifestEntry {
                    batch_id,
                    note_paths,
                    note_hashes,
                    config_sha256: config.config_sha256.clone(),
                    status: BatchStatus::Failed,
                    checkpoint_file: ckpt_rel,
                    error: Some(err_msg),
                });
                persist_manifest_snapshot(
                    checkpoint_dir,
                    &vault_root,
                    &created_at,
                    &config,
                    VaultCompletionStatus::InProgress,
                    &inventory,
                    &note_manifest,
                    &batch_entries,
                )?;
                continue;
            }

            batches_executed += 1;
            let (sys_prompt, usr_prompt) = build_batch_prompts(&batch_inputs);
            match extractor.extract_batch(&sys_prompt, &usr_prompt, cancel) {
                Ok(raw_resp) => {
                    // A cooperative extractor may set cancellation immediately after producing
                    // a valid response. Commit that completed batch first so resume never
                    // reprocesses work that was already successfully returned.
                    match validate_batch_response(&raw_resp, &note_paths) {
                        Ok(extractions) => {
                            let ckpt = BatchCheckpoint {
                                batch_id: batch_id.clone(),
                                config_sha256: config.config_sha256.clone(),
                                note_hashes: note_hashes.clone(),
                                extractions: extractions.clone(),
                                completed_at: session_store::now_iso_utc(),
                            };
                            atomic_write_json(&checkpoint_dir.join(&ckpt_rel), &ckpt)?;
                            for ext in extractions {
                                if let Some(m) = note_manifest.get_mut(&ext.path) {
                                    m.status = NoteStatus::Completed;
                                    m.batch_id = Some(batch_id.clone());
                                    m.error = None;
                                }
                                completed_extractions.insert(ext.path.clone(), ext);
                            }
                            batch_entries.push(BatchManifestEntry {
                                batch_id,
                                note_paths,
                                note_hashes,
                                config_sha256: config.config_sha256.clone(),
                                status: BatchStatus::Completed,
                                checkpoint_file: ckpt_rel,
                                error: None,
                            });
                        }
                        Err(val_err) => {
                            let msg = val_err.to_string();
                            for p in &note_paths {
                                if let Some(m) = note_manifest.get_mut(p) {
                                    m.status = NoteStatus::Failed;
                                    m.batch_id = Some(batch_id.clone());
                                    m.error = Some(msg.clone());
                                }
                            }
                            batch_entries.push(BatchManifestEntry {
                                batch_id,
                                note_paths,
                                note_hashes,
                                config_sha256: config.config_sha256.clone(),
                                status: BatchStatus::Failed,
                                checkpoint_file: ckpt_rel,
                                error: Some(msg),
                            });
                        }
                    }
                }
                Err(call_err) => {
                    if cancel.load(Ordering::Relaxed) || call_err.to_string().contains("cancelled")
                    {
                        was_cancelled = true;
                        batch_entries.push(BatchManifestEntry {
                            batch_id,
                            note_paths,
                            note_hashes,
                            config_sha256: config.config_sha256.clone(),
                            status: BatchStatus::Cancelled,
                            checkpoint_file: ckpt_rel,
                            error: Some("cancelled by operator".to_string()),
                        });
                        break;
                    }
                    let msg = call_err.to_string();
                    for p in &note_paths {
                        if let Some(m) = note_manifest.get_mut(p) {
                            m.status = NoteStatus::Failed;
                            m.batch_id = Some(batch_id.clone());
                            m.error = Some(msg.clone());
                        }
                    }
                    batch_entries.push(BatchManifestEntry {
                        batch_id,
                        note_paths,
                        note_hashes,
                        config_sha256: config.config_sha256.clone(),
                        status: BatchStatus::Failed,
                        checkpoint_file: ckpt_rel,
                        error: Some(msg),
                    });
                }
            }

            // Persist durable manifest atomically after every batch.
            persist_manifest_snapshot(
                checkpoint_dir,
                vault_root,
                &created_at,
                &config,
                VaultCompletionStatus::InProgress,
                &inventory,
                &note_manifest,
                &batch_entries,
            )?;
        }
    }

    let completed_count = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Completed)
        .count();
    let failed_count = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Failed)
        .count();
    let pending_count = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Pending)
        .count();
    let skipped_total = inventory.skipped_symlinks.len() + inventory.skipped_unreadable.len();

    let final_status = if was_cancelled {
        VaultCompletionStatus::Cancelled
    } else if completed_count == inventory.notes.len()
        && failed_count == 0
        && pending_count == 0
        && skipped_total == 0
    {
        VaultCompletionStatus::Complete
    } else {
        VaultCompletionStatus::Partial
    };

    let manifest = persist_manifest_snapshot(
        checkpoint_dir,
        vault_root,
        &created_at,
        &config,
        final_status,
        &inventory,
        &note_manifest,
        &batch_entries,
    )?;

    let ordered_extractions: Vec<NoteExtraction> = completed_extractions.into_values().collect();
    let report_markdown = synthesize_report(&manifest, &graph, &ordered_extractions);

    Ok(VaultRunResult {
        manifest,
        graph,
        checkpoint_dir: checkpoint_dir.to_path_buf(),
        report_markdown,
        batches_reused,
        batches_executed,
    })
}

#[allow(clippy::too_many_arguments)]
fn persist_manifest_snapshot(
    checkpoint_dir: &Path,
    vault_root: &Path,
    created_at: &str,
    config: &VaultJobConfig,
    status: VaultCompletionStatus,
    inventory: &VaultInventory,
    note_manifest: &BTreeMap<String, NoteManifestEntry>,
    batch_entries: &[BatchManifestEntry],
) -> Result<VaultJobManifest> {
    let completed_notes = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Completed)
        .count();
    let failed_notes = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Failed)
        .count();
    let pending_notes = note_manifest
        .values()
        .filter(|n| n.status == NoteStatus::Pending)
        .count();
    let skipped_notes_count = inventory.skipped_symlinks.len() + inventory.skipped_unreadable.len();

    let manifest = VaultJobManifest {
        job_id: deterministic_job_id(vault_root),
        vault_root: vault_root.display().to_string(),
        created_at: created_at.to_string(),
        updated_at: session_store::now_iso_utc(),
        config: config.clone(),
        status,
        total_notes: inventory.notes.len(),
        completed_notes,
        failed_notes,
        skipped_notes_count,
        pending_notes,
        inventory_sha256: inventory.inventory_sha256.clone(),
        skipped_symlinks: inventory.skipped_symlinks.clone(),
        skipped_unreadable: inventory.skipped_unreadable.clone(),
        notes: note_manifest.clone(),
        batches: batch_entries.to_vec(),
    };

    atomic_write_json(&checkpoint_dir.join("manifest.json"), &manifest)?;
    Ok(manifest)
}

// ============================================================================
// 6. Bounded Hierarchical Synthesis (Traceable to Source Paths)
// ============================================================================

pub fn synthesize_report(
    manifest: &VaultJobManifest,
    graph: &VaultGraph,
    extractions: &[NoteExtraction],
) -> String {
    let mut out = String::new();
    let status_upper = manifest.status.as_str().to_uppercase();
    out.push_str(&format!(
        "# Obsidian Vault Research Report ({status_upper})\n\n"
    ));

    if manifest.status != VaultCompletionStatus::Complete {
        out.push_str(&format!(
            "> **Coverage Warning ({status_upper})**: This report reflects **partial** vault coverage ({}/{} Markdown notes completed; {} failed, {} pending, {} skipped). Do not treat this as a complete full-vault analysis until all remaining notes succeed.\n\n",
            manifest.completed_notes,
            manifest.total_notes,
            manifest.failed_notes,
            manifest.pending_notes,
            manifest.skipped_notes_count
        ));
    }

    // 1. Provenance & Coverage
    out.push_str("## 1. Provenance & Coverage\n\n");
    out.push_str(&format!("- **Job ID**: `{}`\n", manifest.job_id));
    out.push_str(&format!("- **Vault Root**: `{}`\n", manifest.vault_root));
    out.push_str(&format!("- **Status**: `{}`\n", manifest.status.as_str()));
    out.push_str(&format!(
        "- **Notes**: {} completed / {} inventoried ({} failed, {} pending, {} skipped)\n",
        manifest.completed_notes,
        manifest.total_notes,
        manifest.failed_notes,
        manifest.pending_notes,
        manifest.skipped_notes_count
    ));
    out.push_str(&format!("- **Model**: `{}`\n", manifest.config.model));
    out.push_str(&format!(
        "- **Prompt / Schema**: `{}` / `{}`\n",
        manifest.config.prompt_version, manifest.config.schema_version
    ));
    out.push_str(&format!(
        "- **Config SHA-256**: `{}`\n",
        manifest.config.config_sha256
    ));
    out.push_str(&format!(
        "- **Inventory SHA-256**: `{}`\n\n",
        manifest.inventory_sha256
    ));

    // Explicit failure / skipped / pending ledger
    let failed_entries: Vec<&NoteManifestEntry> = manifest
        .notes
        .values()
        .filter(|n| n.status == NoteStatus::Failed)
        .collect();
    let pending_entries: Vec<&NoteManifestEntry> = manifest
        .notes
        .values()
        .filter(|n| n.status == NoteStatus::Pending)
        .collect();
    if !failed_entries.is_empty()
        || !pending_entries.is_empty()
        || !manifest.skipped_symlinks.is_empty()
        || !manifest.skipped_unreadable.is_empty()
    {
        out.push_str("### Unprocessed / Skipped Notes\n\n");
        for f in &failed_entries {
            out.push_str(&format!(
                "- **Failed**: `{}` — {}\n",
                f.path,
                f.error.as_deref().unwrap_or("unknown error")
            ));
        }
        for p in &pending_entries {
            out.push_str(&format!("- **Pending**: `{}`\n", p.path));
        }
        for s in &manifest.skipped_symlinks {
            out.push_str(&format!("- **Skipped symlink**: `{s}`\n"));
        }
        for u in &manifest.skipped_unreadable {
            out.push_str(&format!(
                "- **Skipped unreadable**: `{}` — {}\n",
                u.path, u.reason
            ));
        }
        out.push('\n');
    }

    // 2. Extracted Facts by Project & Topic
    out.push_str("## 2. Extracted Facts (Grouped by Project & Topic)\n\n");
    let mut by_project: BTreeMap<String, Vec<&NoteExtraction>> = BTreeMap::new();
    let mut by_topic: BTreeMap<String, Vec<&NoteExtraction>> = BTreeMap::new();
    for ext in extractions {
        if ext.projects.is_empty() {
            by_project
                .entry("Unassigned".to_string())
                .or_default()
                .push(ext);
        } else {
            for proj in &ext.projects {
                by_project.entry(proj.clone()).or_default().push(ext);
            }
        }
        for topic in &ext.topics {
            by_topic.entry(topic.clone()).or_default().push(ext);
        }
    }

    if extractions.is_empty() {
        out.push_str("_No completed note extractions recorded yet._\n\n");
    } else {
        for (project, items) in &by_project {
            out.push_str(&format!(
                "### Project: {project} ({} notes)\n\n",
                items.len()
            ));
            for ext in items {
                out.push_str(&format!(
                    "- **`{}`** ({}): {}\n",
                    ext.path, ext.title, ext.summary
                ));
                if !ext.decisions.is_empty() {
                    out.push_str(&format!(
                        "  - Decisions (`{}`): {}\n",
                        ext.path,
                        ext.decisions.join("; ")
                    ));
                }
            }
            out.push('\n');
        }

        if !by_topic.is_empty() {
            out.push_str("### Topic Index\n\n");
            for (topic, items) in &by_topic {
                let paths: Vec<String> = items.iter().map(|e| format!("`{}`", e.path)).collect();
                out.push_str(&format!("- **{topic}**: {}\n", paths.join(", ")));
            }
            out.push('\n');
        }
    }

    // 3. Inferred & Structural Relationships
    out.push_str("## 3. Structural & Inferred Relationships\n\n");
    let mut hubs: Vec<(&String, &Vec<String>)> = graph.backlinks.iter().collect();
    hubs.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));
    if hubs.is_empty() {
        out.push_str("- **Backlink Hubs**: none detected.\n");
    } else {
        out.push_str("- **Top Backlink Hubs**:\n");
        for (target, sources) in hubs.iter().take(15) {
            let src_list: Vec<String> = sources.iter().take(6).map(|s| format!("`{s}`")).collect();
            out.push_str(&format!(
                "  - `{target}` ({} backlinks: {})\n",
                sources.len(),
                src_list.join(", ")
            ));
        }
    }
    out.push_str(&format!(
        "- **Orphan Notes**: {} note(s) with zero incoming or outgoing wikilinks.\n",
        graph.orphan_notes.len()
    ));
    if !graph.tag_index.is_empty() {
        let mut tags: Vec<(&String, &Vec<String>)> = graph.tag_index.iter().collect();
        tags.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));
        let top_tags: Vec<String> = tags
            .iter()
            .take(12)
            .map(|(t, ps)| format!("#{t} ({})", ps.len()))
            .collect();
        out.push_str(&format!("- **Top Tags**: {}\n", top_tags.join(", ")));
    }
    out.push('\n');

    // 4. Duplicates, Contradictions & Unfinished Ideas
    out.push_str("## 4. Duplicates, Contradictions & Unfinished Ideas\n\n");
    if graph.duplicate_title_groups.is_empty() {
        out.push_str("- **Duplicate / Near-Duplicate Titles**: none detected.\n");
    } else {
        out.push_str("- **Duplicate / Near-Duplicate Titles**:\n");
        for grp in &graph.duplicate_title_groups {
            let paths: Vec<String> = grp.paths.iter().map(|p| format!("`{p}`")).collect();
            out.push_str(&format!(
                "  - \"{}\" [{}]: {}\n",
                grp.normalized_title,
                grp.match_kind,
                paths.join(", ")
            ));
        }
    }

    if graph.unresolved_links.is_empty() {
        out.push_str("- **Unresolved Wikilinks**: none detected.\n");
    } else {
        out.push_str(&format!(
            "- **Unresolved Wikilinks** ({} total):\n",
            graph.unresolved_links.len()
        ));
        for ul in graph.unresolved_links.iter().take(25) {
            out.push_str(&format!(
                "  - `{}` -> `[[{}]]`\n",
                ul.source_path, ul.target_raw
            ));
        }
    }

    // Surface competing decisions within the same project (potential contradictions)
    let mut multi_decision_projects = Vec::new();
    for (proj, items) in &by_project {
        let dec_notes: Vec<(&str, &Vec<String>)> = items
            .iter()
            .filter(|e| !e.decisions.is_empty())
            .map(|e| (e.path.as_str(), &e.decisions))
            .collect();
        if dec_notes.len() >= 2 {
            multi_decision_projects.push((proj, dec_notes));
        }
    }
    if !multi_decision_projects.is_empty() {
        out.push_str("- **Cross-Note Decision Audit (Potential Contradictions)**:\n");
        for (proj, dec_notes) in multi_decision_projects {
            let refs: Vec<String> = dec_notes
                .iter()
                .map(|(p, ds)| format!("`{p}` ({})", ds.join("; ")))
                .collect();
            out.push_str(&format!("  - Project **{proj}**: {}\n", refs.join(" vs. ")));
        }
    }
    out.push('\n');

    // 5. Prioritized Research Plan & Gaps
    out.push_str("## 5. Prioritized Research Plan & Gaps\n\n");
    let mut priority = 1usize;
    let mut unresolved_freq: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for ul in &graph.unresolved_links {
        unresolved_freq
            .entry(ul.target_raw.clone())
            .or_default()
            .push(ul.source_path.clone());
    }
    let mut ranked_unresolved: Vec<(String, Vec<String>)> = unresolved_freq.into_iter().collect();
    ranked_unresolved.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    for (target, sources) in ranked_unresolved.iter().take(10) {
        let refs: Vec<String> = sources.iter().take(5).map(|s| format!("`{s}`")).collect();
        out.push_str(&format!(
            "{priority}. **Missing concept `[[{target}]]`** (referenced {} time(s) in {}): define or consolidate this concept and link canonical references.\n",
            sources.len(),
            refs.join(", ")
        ));
        priority += 1;
    }

    for ext in extractions {
        for q in &ext.open_questions {
            out.push_str(&format!(
                "{priority}. **Open question from `{}`**: {q}\n",
                ext.path
            ));
            priority += 1;
            if priority > 25 {
                break;
            }
        }
        if priority > 25 {
            break;
        }
    }

    if priority == 1 {
        out.push_str("No open research questions or unresolved wikilinks were recorded.\n");
    }

    out
}

// ============================================================================
// 7. Operator Command Argument Parsing & Summary Rendering
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaultAnalyzeCommand {
    Status {
        vault_path: String,
    },
    Run {
        vault_path: String,
        fresh: bool,
        inventory_only: bool,
        max_notes: usize,
        max_bytes: usize,
        output_rel_path: String,
    },
}

pub fn parse_vault_analyze_args(args: &str) -> Result<VaultAnalyzeCommand> {
    let tokens: Vec<&str> = args.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(anyhow!(
            "Usage: /vault-analyze <vault_path> [--inventory-only] [--fresh] [--max-notes N] [--max-bytes N] [--out <rel_path>]\n       /vault-analyze status <vault_path>"
        ));
    }
    if tokens[0].eq_ignore_ascii_case("status") {
        let path = tokens
            .get(1)
            .copied()
            .ok_or_else(|| anyhow!("Usage: /vault-analyze status <vault_path>"))?;
        return Ok(VaultAnalyzeCommand::Status {
            vault_path: path.to_string(),
        });
    }

    let mut vault_path: Option<String> = None;
    let mut fresh = false;
    let mut inventory_only = false;
    let mut max_notes = DEFAULT_MAX_NOTES_PER_BATCH;
    let mut max_bytes = DEFAULT_MAX_BYTES_PER_BATCH;
    let mut output_rel_path = DEFAULT_REPORT_FILENAME.to_string();

    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i] {
            "--fresh" => fresh = true,
            "--inventory-only" => inventory_only = true,
            "--max-notes" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| anyhow!("--max-notes requires an integer value"))?;
                max_notes = v
                    .parse::<usize>()
                    .map_err(|_| anyhow!("Invalid --max-notes value: {v}"))?;
            }
            "--max-bytes" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| anyhow!("--max-bytes requires an integer value"))?;
                max_bytes = v
                    .parse::<usize>()
                    .map_err(|_| anyhow!("Invalid --max-bytes value: {v}"))?;
            }
            "--out" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| anyhow!("--out requires a relative filename"))?;
                output_rel_path = v.to_string();
            }
            other if other.starts_with("--") => {
                return Err(anyhow!("Unknown /vault-analyze flag: {other}"));
            }
            other => {
                if vault_path.is_none() {
                    vault_path = Some(other.to_string());
                } else {
                    return Err(anyhow!("Unexpected extra argument: {other}"));
                }
            }
        }
        i += 1;
    }

    let vault_path =
        vault_path.ok_or_else(|| anyhow!("Missing <vault_path> for /vault-analyze"))?;

    Ok(VaultAnalyzeCommand::Run {
        vault_path,
        fresh,
        inventory_only,
        max_notes,
        max_bytes,
        output_rel_path,
    })
}

pub fn render_job_summary(res: &VaultRunResult) -> String {
    let m = &res.manifest;
    format!(
        "Vault Batch Analysis [{}]\n  job_id: {}\n  vault: {}\n  notes: {}/{} completed ({} failed, {} pending, {} skipped)\n  graph: {} tags, {} backlink targets, {} unresolved links, {} duplicate-title groups\n  batches: {} reused from checkpoint, {} executed\n  checkpoints: {}",
        m.status.as_str().to_uppercase(),
        m.job_id,
        m.vault_root,
        m.completed_notes,
        m.total_notes,
        m.failed_notes,
        m.pending_notes,
        m.skipped_notes_count,
        res.graph.tag_index.len(),
        res.graph.backlinks.len(),
        res.graph.unresolved_links.len(),
        res.graph.duplicate_title_groups.len(),
        res.batches_reused,
        res.batches_executed,
        res.checkpoint_dir.display()
    )
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObsidianVaultReadOnlyArgs {
    #[serde(default)]
    vault_path: String,
    #[serde(default)]
    fresh: bool,
    #[serde(default)]
    inventory_only: bool,
    #[serde(default = "default_max_notes_arg")]
    max_notes: usize,
    #[serde(default = "default_max_bytes_arg")]
    max_bytes: usize,
}

fn default_max_notes_arg() -> usize {
    DEFAULT_MAX_NOTES_PER_BATCH
}

fn default_max_bytes_arg() -> usize {
    DEFAULT_MAX_BYTES_PER_BATCH
}

/// Executes the named, read-only Obsidian capability. Checkpoints are written under
/// the Spark workspace; the vault itself is only opened with no-follow read descriptors.
pub fn run_vault_readonly(
    cfg: &evr_engine::EvrUniversalConfig,
    workspace_root: &Path,
    requested_path: &str,
    fresh: bool,
    inventory_only: bool,
    max_notes: usize,
    max_bytes: usize,
) -> Result<String> {
    let capability_root = configured_capability_root(workspace_root).ok_or_else(|| {
        anyhow!(
            "'{OBSIDIAN_CAPABILITY_NAME}' is unavailable; set {OBSIDIAN_CAPABILITY_ROOT_ENV} to an existing vault root"
        )
    })?;
    let requested = if requested_path.trim().is_empty() {
        capability_root.display().to_string()
    } else {
        requested_path.trim().to_string()
    };
    let vault_root =
        validate_vault_root_in_capability(&requested, &capability_root, workspace_root)?;
    let checkpoint_dir = checkpoint_dir_for_vault(workspace_root, &vault_root);
    let extractor = EvrStatelessExtractor::new(cfg.clone());
    let cancel = AtomicBool::new(false);
    let config = VaultJobConfig::new(cfg.model.clone(), max_notes, max_bytes);
    let result = run_vault_batch_job(
        &vault_root,
        &checkpoint_dir,
        config,
        &extractor,
        &cancel,
        fresh,
        inventory_only,
    )?;
    Ok(format!(
        "{}\n\n{}",
        render_job_summary(&result),
        result.report_markdown
    ))
}

pub struct ObsidianVaultReadOnlyTool {
    cfg: evr_engine::EvrUniversalConfig,
    workspace_root: PathBuf,
}

impl ObsidianVaultReadOnlyTool {
    pub fn new(cfg: evr_engine::EvrUniversalConfig, workspace_root: PathBuf) -> Self {
        Self {
            cfg,
            workspace_root,
        }
    }
}

#[async_trait]
impl LocalTool for ObsidianVaultReadOnlyTool {
    fn name(&self) -> &'static str {
        "obsidian_vault_readonly"
    }

    fn description(&self) -> &'static str {
        "Read-only crawl and structured analysis of Markdown notes under the named obsidian-vault-readonly root. Args: {\"vault_path\": \".\", \"inventory_only\": false, \"fresh\": false, \"max_notes\": 6, \"max_bytes\": 16384}"
    }

    fn requires_approval(&self) -> bool {
        false
    }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let parsed: ObsidianVaultReadOnlyArgs = serde_json::from_value(args)
            .map_err(|e| anyhow!("Invalid obsidian_vault_readonly args: {e}"))?;
        let cfg = self.cfg.clone();
        let workspace_root = self.workspace_root.clone();
        tokio::task::spawn_blocking(move || {
            run_vault_readonly(
                &cfg,
                &workspace_root,
                &parsed.vault_path,
                parsed.fresh,
                parsed.inventory_only,
                parsed.max_notes,
                parsed.max_bytes,
            )
        })
        .await
        .map_err(|e| anyhow!("Obsidian vault worker failed: {e}"))?
    }
}

// ============================================================================
// 8. Acceptance Test Suite (All 9 Required Scenarios)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;

    struct ScriptedExtractor {
        calls: AtomicUsize,
        fail_on_call: Option<usize>,
        malformed_on_call: Option<usize>,
        cancel_after_call: Option<(usize, std::sync::Arc<AtomicBool>)>,
        seen_batches: Mutex<Vec<Vec<String>>>,
    }

    impl ScriptedExtractor {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                fail_on_call: None,
                malformed_on_call: None,
                cancel_after_call: None,
                seen_batches: Mutex::new(Vec::new()),
            }
        }

        fn extract_paths_from_prompt(prompt: &str) -> Vec<String> {
            prompt
                .lines()
                .filter_map(|l| {
                    l.strip_prefix("=== NOTE START: ")
                        .and_then(|r| r.strip_suffix(" ==="))
                        .map(str::to_string)
                })
                .collect()
        }
    }

    impl VaultExtractor for ScriptedExtractor {
        fn extract_batch(
            &self,
            _system_prompt: &str,
            user_prompt: &str,
            cancel: &AtomicBool,
        ) -> Result<String> {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("cancelled by operator"));
            }
            let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let paths = Self::extract_paths_from_prompt(user_prompt);
            self.seen_batches.lock().unwrap().push(paths.clone());

            if self.fail_on_call == Some(call_num) {
                return Err(anyhow!("simulated EVR timeout on batch {call_num}"));
            }
            if self.malformed_on_call == Some(call_num) {
                return Ok(r#"{"notes": [{"path": "a.md", "unexpected_field": true}]}"#.to_string());
            }

            let notes: Vec<NoteExtraction> = paths
                .iter()
                .map(|p| NoteExtraction {
                    path: p.clone(),
                    title: format!("Title for {p}"),
                    topics: vec!["architecture".to_string()],
                    projects: vec!["Spark".to_string()],
                    entities: vec!["EVR".to_string()],
                    decisions: vec![format!("Use deterministic batching in {p}")],
                    open_questions: vec![format!("Next benchmark for {p}?")],
                    links: vec![],
                    summary: format!("Concise extracted summary for {p}."),
                })
                .collect();

            if let Some((trigger, ref flag)) = self.cancel_after_call {
                if call_num == trigger {
                    flag.store(true, Ordering::SeqCst);
                }
            }

            Ok(serde_json::to_string(&BatchExtractionResponse { notes })?)
        }
    }

    fn write_fixture_vault(dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir.join(".obsidian"))?;
        std::fs::create_dir_all(dir.join(".trash"))?;
        std::fs::create_dir_all(dir.join("projects"))?;
        std::fs::write(dir.join(".obsidian/workspace.json"), "{}")?;
        std::fs::write(dir.join(".trash/old.md"), "# Deleted Note\n")?;
        std::fs::write(dir.join("image.png"), b"\x89PNG")?;

        std::fs::write(
            dir.join("README.md"),
            "---\ntitle: Vault Home\ntags: [index, spark]\n---\n# Vault Home\nLinks to [[Architecture]] and [[MissingConcept]].\n#overview\n",
        )?;
        std::fs::write(
            dir.join("projects/Architecture.md"),
            "# Architecture\nSee [[README]] for home.\n",
        )?;
        std::fs::write(
            dir.join("projects/Duplicate.md"),
            "---\ntitle: Vault Home!\n---\nDuplicate normalized title note.\n",
        )?;
        std::fs::write(dir.join("Orphan.md"), "# Orphan Note\nStandalone.\n")?;
        Ok(())
    }

    #[test]
    fn test_1_small_fixture_vault_inventory_and_graph() -> Result<()> {
        let td = tempfile::tempdir()?;
        write_fixture_vault(td.path())?;
        let canon = validate_vault_root(".", td.path())?;
        let inv = inventory_vault(&canon)?;

        // Must exclude .obsidian/, .trash/, and image.png
        let paths: Vec<&str> = inv.notes.iter().map(|n| n.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "Orphan.md",
                "README.md",
                "projects/Architecture.md",
                "projects/Duplicate.md"
            ]
        );
        assert!(inv.skipped_symlinks.is_empty());
        assert!(inv.skipped_unreadable.is_empty());

        let graph = build_vault_graph(&inv);
        assert_eq!(graph.note_count, 4);
        assert!(graph.tag_index.contains_key("spark"));
        assert!(graph.tag_index.contains_key("overview"));
        assert_eq!(
            graph.backlinks.get("projects/Architecture.md"),
            Some(&vec!["README.md".to_string()])
        );
        assert_eq!(graph.unresolved_links.len(), 1);
        assert_eq!(graph.unresolved_links[0].target_raw, "MissingConcept");
        assert!(graph.orphan_notes.contains(&"Orphan.md".to_string()));
        assert_eq!(graph.duplicate_title_groups.len(), 1);
        assert_eq!(
            graph.duplicate_title_groups[0].paths,
            vec!["README.md", "projects/Duplicate.md"]
        );
        Ok(())
    }

    #[test]
    fn test_2_1114_note_vault_deterministic_inventory_and_graph() -> Result<()> {
        let td = tempfile::tempdir()?;
        for i in 0..1114 {
            let subdir = td.path().join(format!("bucket_{:02}", i % 16));
            std::fs::create_dir_all(&subdir)?;
            let next = (i + 1) % 1114;
            std::fs::write(
                subdir.join(format!("note_{i:04}.md")),
                format!(
                    "# Note {i:04}\nLinks to [[note_{next:04}]]. #b{:02}\n",
                    i % 16
                ),
            )?;
        }
        let inv = inventory_vault(td.path())?;
        assert_eq!(inv.notes.len(), 1114);
        assert!(inv.notes.windows(2).all(|w| w[0].path < w[1].path));
        let graph = build_vault_graph(&inv);
        assert_eq!(graph.note_count, 1114);
        assert_eq!(graph.unresolved_links.len(), 0);
        assert_eq!(graph.orphan_notes.len(), 0);
        Ok(())
    }

    #[test]
    fn test_3_interrupted_execution_resumes_without_reprocessing_valid_batches() -> Result<()> {
        let td = tempfile::tempdir()?;
        let vault = td.path().join("vault");
        let ckpt = td.path().join("ckpt");
        std::fs::create_dir_all(&vault)?;
        write_fixture_vault(&vault)?;

        let cfg = VaultJobConfig::new("test-model", 2, 16 * 1024);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));

        // Run 1: cancel right after batch 1 completes (before batch 2 starts).
        let mut ext1 = ScriptedExtractor::new();
        ext1.cancel_after_call = Some((1, cancel.clone()));
        let res1 = run_vault_batch_job(&vault, &ckpt, cfg.clone(), &ext1, &cancel, false, false)?;
        assert_eq!(res1.manifest.status, VaultCompletionStatus::Cancelled);
        assert_eq!(res1.manifest.completed_notes, 2);
        assert_eq!(res1.manifest.pending_notes, 2);
        assert_eq!(ext1.calls.load(Ordering::SeqCst), 1);

        // Run 2: resume with fresh cancel flag; batch 1 must be reused, only remaining 2 notes extracted.
        let cancel2 = AtomicBool::new(false);
        let ext2 = ScriptedExtractor::new();
        let res2 = run_vault_batch_job(&vault, &ckpt, cfg, &ext2, &cancel2, false, false)?;
        assert_eq!(res2.manifest.status, VaultCompletionStatus::Complete);
        assert_eq!(res2.manifest.completed_notes, 4);
        assert_eq!(res2.batches_reused, 1);
        assert_eq!(res2.batches_executed, 1);
        assert_eq!(ext2.calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn test_4_modified_source_note_hash_mismatch_triggers_reprocessing() -> Result<()> {
        let td = tempfile::tempdir()?;
        let vault = td.path().join("vault");
        let ckpt = td.path().join("ckpt");
        std::fs::create_dir_all(&vault)?;
        write_fixture_vault(&vault)?;

        let cfg = VaultJobConfig::new("test-model", 2, 16 * 1024);
        let cancel = AtomicBool::new(false);

        let ext1 = ScriptedExtractor::new();
        let res1 = run_vault_batch_job(&vault, &ckpt, cfg.clone(), &ext1, &cancel, false, false)?;
        assert_eq!(res1.manifest.status, VaultCompletionStatus::Complete);
        assert_eq!(ext1.calls.load(Ordering::SeqCst), 2);

        // Modify a single note -> only that note should be reprocessed; the other 3 stay reused.
        std::fs::write(vault.join("Orphan.md"), "# Orphan Note\nUpdated body.\n")?;
        let ext2 = ScriptedExtractor::new();
        let res2 = run_vault_batch_job(&vault, &ckpt, cfg, &ext2, &cancel, false, false)?;
        assert_eq!(res2.manifest.status, VaultCompletionStatus::Complete);
        assert_eq!(ext2.calls.load(Ordering::SeqCst), 1);
        let seen = ext2.seen_batches.lock().unwrap();
        assert_eq!(seen.as_slice(), &[vec!["Orphan.md".to_string()]]);
        Ok(())
    }

    #[test]
    fn test_5_and_6_malformed_and_failed_extraction_partial_status_and_untouched_source(
    ) -> Result<()> {
        let td = tempfile::tempdir()?;
        let vault = td.path().join("vault");
        let ckpt = td.path().join("ckpt");
        std::fs::create_dir_all(&vault)?;
        write_fixture_vault(&vault)?;

        let before_hash = sandbox_cmd::sha256_hex(&std::fs::read(vault.join("README.md"))?);
        let cfg = VaultJobConfig::new("test-model", 2, 16 * 1024);
        let cancel = AtomicBool::new(false);

        // Batch 1 returns malformed JSON with unknown field; Batch 2 fails with transport error.
        let mut ext = ScriptedExtractor::new();
        ext.malformed_on_call = Some(1);
        ext.fail_on_call = Some(2);

        let res = run_vault_batch_job(&vault, &ckpt, cfg, &ext, &cancel, false, false)?;
        assert_eq!(res.manifest.status, VaultCompletionStatus::Partial);
        assert_eq!(res.manifest.completed_notes, 0);
        assert_eq!(res.manifest.failed_notes, 4);
        assert!(res.report_markdown.contains("Coverage Warning (PARTIAL)"));
        assert!(res.report_markdown.contains("**Failed**: `README.md`"));

        let after_hash = sandbox_cmd::sha256_hex(&std::fs::read(vault.join("README.md"))?);
        assert_eq!(before_hash, after_hash, "source note must remain untouched");
        Ok(())
    }

    #[test]
    fn test_7_symlink_and_path_traversal_rejected() -> Result<()> {
        let td = tempfile::tempdir()?;
        let outside = tempfile::tempdir()?;
        std::fs::write(outside.path().join("secret.md"), "# Secret\n")?;

        // Path traversal rejected
        assert!(validate_vault_root("../outside", td.path()).is_err());

        // Symlinked vault root rejected
        let link_vault = td.path().join("link_vault");
        std::os::unix::fs::symlink(outside.path(), &link_vault)?;
        assert!(validate_vault_root("link_vault", td.path()).is_err());

        // Symlinked note inside real vault is never read and prevents Complete status
        let real_vault = td.path().join("real_vault");
        std::fs::create_dir_all(&real_vault)?;
        std::fs::write(real_vault.join("ok.md"), "# OK\n")?;
        std::os::unix::fs::symlink(outside.path().join("secret.md"), real_vault.join("evil.md"))?;

        assert!(
            read_note_readonly_nofollow(&real_vault, "evil.md", MAX_SINGLE_NOTE_BYTES).is_err()
        );
        let cfg = VaultJobConfig::new("test-model", 4, 16 * 1024);
        let ext = ScriptedExtractor::new();
        let cancel = AtomicBool::new(false);
        let res = run_vault_batch_job(
            &real_vault,
            &td.path().join("ckpt"),
            cfg,
            &ext,
            &cancel,
            false,
            false,
        )?;
        assert_eq!(res.manifest.skipped_symlinks, vec!["evil.md".to_string()]);
        assert_eq!(res.manifest.status, VaultCompletionStatus::Partial);
        Ok(())
    }

    #[test]
    fn test_8_and_9_full_report_traceability_and_provenance() -> Result<()> {
        let td = tempfile::tempdir()?;
        let vault = td.path().join("vault");
        let ckpt = td.path().join("ckpt");
        std::fs::create_dir_all(&vault)?;
        write_fixture_vault(&vault)?;

        let cfg = VaultJobConfig::new("ollama/gpt-oss:20b", 2, 16 * 1024);
        let ext = ScriptedExtractor::new();
        let cancel = AtomicBool::new(false);

        let res = run_vault_batch_job(&vault, &ckpt, cfg.clone(), &ext, &cancel, false, false)?;
        assert_eq!(res.manifest.status, VaultCompletionStatus::Complete);
        assert!(res
            .report_markdown
            .contains("# Obsidian Vault Research Report (COMPLETE)"));
        assert!(!res.report_markdown.contains("Coverage Warning"));
        assert!(res.report_markdown.contains(&cfg.model));
        assert!(res.report_markdown.contains(&cfg.config_sha256));
        assert!(res.report_markdown.contains(&res.manifest.inventory_sha256));
        assert!(res.report_markdown.contains("`README.md`"));
        assert!(res.report_markdown.contains("`projects/Architecture.md`"));
        assert!(res.report_markdown.contains("## 2. Extracted Facts"));
        assert!(res
            .report_markdown
            .contains("## 3. Structural & Inferred Relationships"));
        assert!(res
            .report_markdown
            .contains("## 4. Duplicates, Contradictions & Unfinished Ideas"));
        assert!(res
            .report_markdown
            .contains("## 5. Prioritized Research Plan & Gaps"));
        // Report must NOT be auto-written to disk without approval
        assert!(!vault.join(DEFAULT_REPORT_FILENAME).exists());
        assert!(!td.path().join(DEFAULT_REPORT_FILENAME).exists());
        Ok(())
    }
}
