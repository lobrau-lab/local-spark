use anyhow::{anyhow, Result};
use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::session_store::redact_secrets;

use super::types::ContextExcerpt;

// ============================================================================
// Safe Minimal FFI to macOS System libsqlite3 (FTS5 included in /usr/lib/libsqlite3.dylib)
// ============================================================================

#[repr(C)]
struct Sqlite3Opaque {
    _private: [u8; 0],
}

#[repr(C)]
struct Sqlite3StmtOpaque {
    _private: [u8; 0],
}

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_OPEN_NOMUTEX: c_int = 0x0000_8000;

type SqliteDestructor = Option<unsafe extern "C" fn(*mut c_void)>;

fn sqlite_transient() -> SqliteDestructor {
    unsafe { std::mem::transmute::<isize, SqliteDestructor>(-1isize) }
}

#[link(name = "sqlite3")]
extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut Sqlite3Opaque,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close(db: *mut Sqlite3Opaque) -> c_int;
    fn sqlite3_errmsg(db: *mut Sqlite3Opaque) -> *const c_char;
    fn sqlite3_exec(
        db: *mut Sqlite3Opaque,
        sql: *const c_char,
        callback: Option<
            unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int,
        >,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_busy_timeout(db: *mut Sqlite3Opaque, ms: c_int) -> c_int;
    fn sqlite3_prepare_v2(
        db: *mut Sqlite3Opaque,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut Sqlite3StmtOpaque,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Sqlite3StmtOpaque,
        idx: c_int,
        val: *const c_char,
        n: c_int,
        destructor: SqliteDestructor,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut Sqlite3StmtOpaque, idx: c_int, val: i64) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3StmtOpaque) -> c_int;
    fn sqlite3_column_text(stmt: *mut Sqlite3StmtOpaque, i_col: c_int) -> *const u8;
    fn sqlite3_column_int64(stmt: *mut Sqlite3StmtOpaque, i_col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut Sqlite3StmtOpaque, i_col: c_int) -> f64;
    fn sqlite3_finalize(stmt: *mut Sqlite3StmtOpaque) -> c_int;
}

struct SqliteConn {
    db: *mut Sqlite3Opaque,
}

unsafe impl Send for SqliteConn {}

impl Drop for SqliteConn {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe {
                sqlite3_close(self.db);
            }
            self.db = ptr::null_mut();
        }
    }
}

struct SqliteStmt {
    stmt: *mut Sqlite3StmtOpaque,
}

impl Drop for SqliteStmt {
    fn drop(&mut self) {
        if !self.stmt.is_null() {
            unsafe {
                sqlite3_finalize(self.stmt);
            }
            self.stmt = ptr::null_mut();
        }
    }
}

impl SqliteConn {
    fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
            if let Ok(meta) = std::fs::symlink_metadata(parent) {
                if meta.file_type().is_symlink() {
                    return Err(anyhow!(
                        "Refusing symlinked parent directory for SQLite index"
                    ));
                }
            }
        }
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(anyhow!("Refusing symlinked SQLite index file"));
            }
        }
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow!("Non-UTF8 path for SQLite index"))?;
        let c_path = CString::new(path_str)?;
        let mut db: *mut Sqlite3Opaque = ptr::null_mut();
        let rc = unsafe {
            sqlite3_open_v2(
                c_path.as_ptr(),
                &mut db,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX,
                ptr::null(),
            )
        };
        if rc != SQLITE_OK || db.is_null() {
            if !db.is_null() {
                unsafe {
                    sqlite3_close(db);
                }
            }
            return Err(anyhow!("sqlite3_open_v2 failed with code {rc}"));
        }
        unsafe {
            sqlite3_busy_timeout(db, 2000);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(Self { db })
    }

    fn last_error(&self) -> String {
        if self.db.is_null() {
            return "null sqlite db".to_string();
        }
        unsafe {
            let ptr = sqlite3_errmsg(self.db);
            if ptr.is_null() {
                "unknown sqlite error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().to_string()
            }
        }
    }

    fn exec(&self, sql: &str) -> Result<()> {
        let c_sql = CString::new(sql)?;
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let rc =
            unsafe { sqlite3_exec(self.db, c_sql.as_ptr(), None, ptr::null_mut(), &mut err_ptr) };
        if rc != SQLITE_OK {
            let msg = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().to_string() };
                unsafe {
                    sqlite3_free(err_ptr as *mut c_void);
                }
                s
            } else {
                self.last_error()
            };
            return Err(anyhow!("sqlite3_exec error ({rc}): {msg}"));
        }
        Ok(())
    }

    fn prepare(&self, sql: &str) -> Result<SqliteStmt> {
        let c_sql = CString::new(sql)?;
        let mut stmt: *mut Sqlite3StmtOpaque = ptr::null_mut();
        let rc =
            unsafe { sqlite3_prepare_v2(self.db, c_sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(anyhow!(
                "sqlite3_prepare_v2 failed ({rc}): {}",
                self.last_error()
            ));
        }
        Ok(SqliteStmt { stmt })
    }
}

impl SqliteStmt {
    fn bind_text(&self, idx: c_int, val: &str) -> Result<()> {
        let clean = val.replace('\0', "");
        let rc = unsafe {
            sqlite3_bind_text(
                self.stmt,
                idx,
                clean.as_ptr() as *const c_char,
                clean.len() as c_int,
                sqlite_transient(),
            )
        };
        if rc != SQLITE_OK {
            return Err(anyhow!("sqlite3_bind_text({idx}) failed ({rc})"));
        }
        Ok(())
    }

    fn bind_i64(&self, idx: c_int, val: i64) -> Result<()> {
        let rc = unsafe { sqlite3_bind_int64(self.stmt, idx, val) };
        if rc != SQLITE_OK {
            return Err(anyhow!("sqlite3_bind_int64({idx}) failed ({rc})"));
        }
        Ok(())
    }

    fn col_string(&self, col: c_int) -> String {
        unsafe {
            let ptr = sqlite3_column_text(self.stmt, col);
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr as *const c_char)
                    .to_string_lossy()
                    .to_string()
            }
        }
    }

    fn col_i64(&self, col: c_int) -> i64 {
        unsafe { sqlite3_column_int64(self.stmt, col) }
    }

    fn col_f64(&self, col: c_int) -> f64 {
        unsafe { sqlite3_column_double(self.stmt, col) }
    }
}

#[derive(Debug, Clone)]
pub struct IndexDocument<'a> {
    pub entry_id: &'a str,
    pub project: &'a str,
    pub session_id: &'a str,
    pub task_id: &'a str,
    pub memory_type: &'a str,
    pub file_path: &'a str,
    pub heading: &'a str,
    pub tags: &'a str,
    pub role: &'a str,
    pub content: &'a str,
}

#[derive(Debug, Clone)]
pub struct RetrievalQuery<'a> {
    pub query_text: &'a str,
    pub project: &'a str,
    pub session_id: Option<&'a str>,
    pub memory_type: Option<&'a str>,
    pub limit: usize,
    pub exclude_contents: &'a [String],
}

/// SQLite FTS5 searchable index stored at `.spark/index.sqlite`.
pub struct RetrievalIndex {
    db_path: PathBuf,
    conn: Option<SqliteConn>,
}

impl RetrievalIndex {
    pub fn open_for_workspace(workspace: &Path) -> Self {
        let db_path = workspace.join(".spark").join("index.sqlite");
        let conn = SqliteConn::open(&db_path).and_then(|c| {
            c.exec(
                "PRAGMA journal_mode = WAL;\
                 PRAGMA synchronous = NORMAL;\
                 CREATE VIRTUAL TABLE IF NOT EXISTS context_fts USING fts5(\
                     entry_id UNINDEXED,\
                     project,\
                     session_id,\
                     task_id,\
                     memory_type,\
                     file_path,\
                     heading,\
                     tags,\
                     role,\
                     content,\
                     created_epoch UNINDEXED\
                 );",
            )?;
            Ok(c)
        });
        Self {
            db_path,
            conn: conn.ok(),
        }
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn is_available(&self) -> bool {
        self.conn.is_some()
    }

    pub fn indexed_count(&self) -> usize {
        let Some(ref conn) = self.conn else {
            return 0;
        };
        let Ok(stmt) = conn.prepare("SELECT COUNT(*) FROM context_fts;") else {
            return 0;
        };
        if unsafe { sqlite3_step(stmt.stmt) } == SQLITE_ROW {
            stmt.col_i64(0).max(0) as usize
        } else {
            0
        }
    }

    pub fn upsert_document(
        &self,
        doc: &IndexDocument<'_>,
        active_token: Option<&str>,
    ) -> Result<()> {
        let Some(ref conn) = self.conn else {
            return Ok(());
        };
        let safe_content = redact_secrets(doc.content, active_token);
        if safe_content.trim().is_empty() {
            return Ok(());
        }
        let del = conn.prepare("DELETE FROM context_fts WHERE entry_id = ?1;")?;
        del.bind_text(1, doc.entry_id)?;
        let _ = unsafe { sqlite3_step(del.stmt) };

        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let ins = conn.prepare(
            "INSERT INTO context_fts \
             (entry_id, project, session_id, task_id, memory_type, file_path, heading, tags, role, content, created_epoch) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11);",
        )?;
        ins.bind_text(1, doc.entry_id)?;
        ins.bind_text(2, doc.project)?;
        ins.bind_text(3, doc.session_id)?;
        ins.bind_text(4, doc.task_id)?;
        ins.bind_text(5, doc.memory_type)?;
        ins.bind_text(6, doc.file_path)?;
        ins.bind_text(7, doc.heading)?;
        ins.bind_text(8, doc.tags)?;
        ins.bind_text(9, doc.role)?;
        ins.bind_text(10, &safe_content)?;
        ins.bind_i64(11, now_epoch)?;
        let rc = unsafe { sqlite3_step(ins.stmt) };
        if rc != SQLITE_DONE {
            return Err(anyhow!("FTS5 insert failed ({rc}): {}", conn.last_error()));
        }
        Ok(())
    }

    pub fn search(&self, q: &RetrievalQuery<'_>) -> Vec<ContextExcerpt> {
        let Some(ref conn) = self.conn else {
            return Vec::new();
        };
        if q.limit == 0 {
            return Vec::new();
        }
        let Some(fts_expr) = build_fts5_match_expression(q.query_text) else {
            return Vec::new();
        };

        let sql = "SELECT entry_id, session_id, memory_type, file_path, heading, content, \
                          bm25(context_fts), CAST(created_epoch AS INTEGER) \
                   FROM context_fts \
                   WHERE context_fts MATCH ?1 AND project = ?2 \
                   ORDER BY bm25(context_fts) ASC \
                   LIMIT ?3;";
        let Ok(stmt) = conn.prepare(sql) else {
            return Vec::new();
        };
        if stmt.bind_text(1, &fts_expr).is_err()
            || stmt.bind_text(2, q.project).is_err()
            || stmt.bind_i64(3, (q.limit * 4).max(12) as i64).is_err()
        {
            return Vec::new();
        }

        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let excluded: HashSet<&str> = q.exclude_contents.iter().map(|s| s.trim()).collect();
        let mut seen_content = HashSet::new();
        let mut hits = Vec::new();

        while unsafe { sqlite3_step(stmt.stmt) } == SQLITE_ROW {
            let entry_id = stmt.col_string(0);
            let session_id = stmt.col_string(1);
            let memory_type = stmt.col_string(2);
            let file_path_raw = stmt.col_string(3);
            let heading_raw = stmt.col_string(4);
            let content = stmt.col_string(5);
            let bm25_neg = stmt.col_f64(6); // In SQLite FTS5, more negative bm25 = better match
            let created = stmt.col_i64(7);

            if let Some(req_sess) = q.session_id {
                if session_id != req_sess
                    && matches!(memory_type.as_str(), "transcript" | "task_summary")
                {
                    continue;
                }
            }
            if let Some(req_type) = q.memory_type {
                if memory_type != req_type {
                    continue;
                }
            }
            let trimmed = content.trim();
            if trimmed.is_empty()
                || excluded.contains(trimmed)
                || !seen_content.insert(trimmed.to_string())
            {
                continue;
            }

            let age_secs = (now_epoch - created).max(0) as f64;
            let recency_boost = 1.0 / (1.0 + age_secs / 3600.0);
            let session_boost = if q.session_id.map_or(false, |s| s == session_id) {
                0.75
            } else {
                0.0
            };
            let score = (-bm25_neg).max(0.05) + recency_boost + session_boost;

            hits.push(ContextExcerpt {
                source_id: entry_id,
                session_id,
                memory_type,
                file_path: if file_path_raw.is_empty() {
                    None
                } else {
                    Some(file_path_raw)
                },
                heading: if heading_raw.is_empty() {
                    None
                } else {
                    Some(heading_raw)
                },
                content: trimmed.to_string(),
                score,
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(q.limit);
        hits
    }
}

/// Converts a raw user prompt into a safe `OR`-joined SQLite FTS5 token query (zero syntax injection risk).
pub fn build_fts5_match_expression(raw: &str) -> Option<String> {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "what", "when", "where", "how", "can",
        "you", "please", "into", "about", "have", "has", "was", "were", "are",
    ];
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    for word in raw.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let low = word.trim().to_ascii_lowercase();
        if low.len() < 3 || STOPWORDS.contains(&low.as_str()) {
            continue;
        }
        if seen.insert(low.clone()) {
            terms.push(format!("\"{low}\"*"));
        }
        if terms.len() >= 10 {
            break;
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}
