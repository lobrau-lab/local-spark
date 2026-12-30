use anyhow::{anyhow, Result};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const MAX_HISTORY_ENTRIES: usize = 500;
const MAX_HISTORY_LINE_CHARS: usize = 2000;

static SAVED_TERMIOS: Mutex<Option<libc::termios>> = Mutex::new(None);
static ALT_SCREEN_ACTIVE: AtomicBool = AtomicBool::new(false);
static SIGWINCH_RECEIVED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_sigwinch(_sig: libc::c_int) {
    SIGWINCH_RECEIVED.store(true, Ordering::Relaxed);
}

/// Installs a `SIGWINCH` handler so terminal resize events trigger immediate UI layout updates.
pub fn install_sigwinch_handler() {
    unsafe {
        libc::signal(
            libc::SIGWINCH,
            handle_sigwinch as *const () as libc::sighandler_t,
        );
    }
}

/// Consumes and returns whether a terminal resize occurred since the last check.
pub fn take_sigwinch_flag() -> bool {
    SIGWINCH_RECEIVED.swap(false, Ordering::Relaxed)
}

/// Enters the alternate screen buffer on interactive TTYs (unless `NO_ALT_SCREEN` or `SPARK_NO_ALT_SCREEN=1`).
pub fn enter_alt_screen_if_tty() -> bool {
    let is_tty =
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 };
    if !is_tty || std::env::var("SPARK_NO_ALT_SCREEN").as_deref() == Ok("1") {
        return false;
    }
    ALT_SCREEN_ACTIVE.store(true, Ordering::SeqCst);
    let mut out = io::stdout().lock();
    let _ = write!(out, "\x1b[?1049h\x1b[2J\x1b[1;1H");
    let _ = out.flush();
    true
}

pub fn is_alt_screen_active() -> bool {
    ALT_SCREEN_ACTIVE.load(Ordering::SeqCst)
}

/// Restores terminal attributes (if raw mode was entered), resets ANSI scroll region,
/// and exits alternate screen buffer if active.
/// Safe to call from panic hooks, exit paths, or Ctrl-C cleanup.
pub fn restore_terminal_state() {
    if let Ok(guard) = SAVED_TERMIOS.lock() {
        if let Some(orig) = *guard {
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig);
            }
        }
    }
    let was_alt = ALT_SCREEN_ACTIVE.swap(false, Ordering::SeqCst);
    let is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 };
    if is_tty {
        let mut out = io::stdout().lock();
        if was_alt {
            let _ = write!(out, "\x1b[r\x1b[0m\x1b[?25h\x1b[?1049l");
        } else {
            let _ = write!(out, "\x1b[r\x1b[0m\x1b[?25h");
        }
        let _ = out.flush();
    }
}

/// Installs a panic hook that restores terminal raw mode, scroll region, and alt-screen before printing panic info.
pub fn install_terminal_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal_state();
        prev(info);
    }));
}

struct RawModeGuard {
    orig: libc::termios,
}

impl RawModeGuard {
    fn enter() -> Result<Self> {
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err(anyhow!("tcgetattr failed: {}", io::Error::last_os_error()));
        }
        if let Ok(mut saved) = SAVED_TERMIOS.lock() {
            *saved = Some(orig);
        }
        let mut raw = orig;
        // Disable canonical mode, echo, extended input processing (e.g. ^R VREPRINT), and signal generation.
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL | libc::BRKINT | libc::INPCK | libc::ISTRIP);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;

        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSADRAIN, &raw) } != 0 {
            return Err(anyhow!(
                "tcsetattr raw failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(Self { orig })
    }

    fn verase_byte(&self) -> Option<u8> {
        let v = self.orig.c_cc[libc::VERASE];
        if v != 0 && v != 0xff {
            Some(v)
        } else {
            None
        }
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSADRAIN, &self.orig);
        }
    }
}

/// Outcome of reading a single line from the interactive editor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Line(String),
    Interrupted,
    Eof,
}

/// Viewport scroll command emitted while the prompt editor is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportAction {
    ScrollUp(usize),
    ScrollDown(usize),
    Resize,
}

/// Pure, testable UTF-8 line editing buffer.
#[derive(Debug, Clone, Default)]
pub struct LineBuffer {
    chars: Vec<char>,
    cursor: usize,
}

impl LineBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_str_end(s: &str) -> Self {
        let chars: Vec<char> = s.chars().collect();
        let cursor = chars.len();
        Self { chars, cursor }
    }

    pub fn as_string(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn set_content(&mut self, s: &str) {
        self.chars = s.chars().collect();
        self.cursor = self.chars.len();
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
    }

    pub fn insert_char(&mut self, c: char) {
        self.chars.insert(self.cursor, c);
        self.cursor += 1;
    }

    pub fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.chars.remove(self.cursor);
        true
    }

    pub fn delete(&mut self) -> bool {
        if self.cursor >= self.chars.len() {
            return false;
        }
        self.chars.remove(self.cursor);
        true
    }

    pub fn move_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        true
    }

    pub fn move_right(&mut self) -> bool {
        if self.cursor >= self.chars.len() {
            return false;
        }
        self.cursor += 1;
        true
    }

    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor = self.chars.len();
    }

    pub fn move_word_left(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
    }

    pub fn move_word_right(&mut self) {
        let n = self.chars.len();
        while self.cursor < n && !self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
        while self.cursor < n && self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
    }

    pub fn delete_word_backward(&mut self) {
        let orig = self.cursor;
        self.move_word_left();
        if self.cursor < orig {
            self.chars.drain(self.cursor..orig);
        }
    }

    pub fn kill_to_end(&mut self) {
        self.chars.truncate(self.cursor);
    }

    pub fn kill_to_start(&mut self) {
        self.chars.drain(0..self.cursor);
        self.cursor = 0;
    }
}

/// Returns true if a line appears to contain raw secrets, auth tokens, or internal prompt markers.
pub fn is_secret_or_internal(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let sensitive_markers = [
        "bearer ",
        "authorization:",
        "evr_auth_token=",
        "evr_api_key=",
        "api_key=",
        "apikey=",
        "secret=",
        "password=",
        "passwd=",
        "token=",
        "sk-",
        "ghp_",
        "gho_",
        "xoxb-",
        "xoxp-",
        "-----begin ",
        "<|im_start|>",
        "<|im_end|>",
    ];
    sensitive_markers.iter().any(|m| lower.contains(m))
}

/// Persistent command & prompt history stored under `.spark/history` (or `SPARK_HISTORY_FILE`).
#[derive(Debug, Clone)]
pub struct InputHistory {
    path: PathBuf,
    entries: Vec<String>,
    max_entries: usize,
}

impl InputHistory {
    pub fn resolve_default_path(workspace: &Path) -> PathBuf {
        if let Ok(custom) = std::env::var("SPARK_HISTORY_FILE") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_absolute() {
                    return p;
                }
                return workspace.join(p);
            }
        }
        workspace.join(".spark").join("history")
    }

    pub fn load(path: PathBuf) -> Self {
        let mut entries = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            for line in raw.lines() {
                let t = line.trim();
                if !t.is_empty() && !is_secret_or_internal(t) {
                    entries.push(truncate_chars(t, MAX_HISTORY_LINE_CHARS));
                }
            }
        }
        if entries.len() > MAX_HISTORY_ENTRIES {
            let excess = entries.len() - MAX_HISTORY_ENTRIES;
            entries.drain(0..excess);
        }
        Self {
            path,
            entries,
            max_entries: MAX_HISTORY_ENTRIES,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    pub fn push(&mut self, line: &str) -> Result<bool> {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_secret_or_internal(trimmed) {
            return Ok(false);
        }
        let cleaned = truncate_chars(&trimmed.replace(['\r', '\n'], " "), MAX_HISTORY_LINE_CHARS);
        if self.entries.last().map(String::as_str) == Some(cleaned.as_str()) {
            return Ok(false);
        }
        self.entries.push(cleaned);
        if self.entries.len() > self.max_entries {
            let excess = self.entries.len() - self.max_entries;
            self.entries.drain(0..excess);
        }
        self.save()?;
        Ok(true)
    }

    pub fn clear(&mut self) -> Result<()> {
        self.entries.clear();
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&self.path, "")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    /// Archives existing `.spark/history` to `.spark/archive/history-<timestamp>.bak` (mode 0600) before clearing.
    pub fn archive_and_clear(&mut self) -> Result<Option<PathBuf>> {
        let mut archived_to = None;
        if self.path.is_file() && !self.entries.is_empty() {
            if let Some(parent) = self.path.parent() {
                let archive_dir = parent.join("archive");
                std::fs::create_dir_all(&archive_dir)?;
                let ts = crate::session_store::now_iso_utc().replace([':', '-'], "");
                let dest = archive_dir.join(format!("history-{ts}.bak"));
                std::fs::copy(&self.path, &dest)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o600));
                }
                archived_to = Some(dest);
            }
        }
        self.clear()?;
        Ok(archived_to)
    }

    fn save(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut content = String::new();
        for item in &self.entries {
            content.push_str(item);
            content.push('\n');
        }
        std::fs::write(&self.path, content)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyEvent {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    DeleteWordBack,
    KillToEnd,
    KillToStart,
    ScrollUp(usize),
    ScrollDown(usize),
    CtrlC,
    CtrlD,
    Ignore,
}

fn read_byte<R: Read>(reader: &mut R) -> io::Result<Option<u8>> {
    let mut b = [0u8; 1];
    loop {
        match reader.read(&mut b) {
            Ok(0) => return Ok(None),
            Ok(_) => return Ok(Some(b[0])),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

pub fn read_key_from_reader<R: Read>(
    reader: &mut R,
    verase: Option<u8>,
) -> io::Result<Option<KeyEvent>> {
    let Some(b) = read_byte(reader)? else {
        return Ok(None);
    };
    if b == 0x7f || b == 0x08 {
        return Ok(Some(KeyEvent::Backspace));
    }
    if let Some(ve) = verase {
        if b == ve && !matches!(ve, b'\r' | b'\n' | 0x03 | 0x04 | 0x1b) {
            return Ok(Some(KeyEvent::Backspace));
        }
    }
    match b {
        b'\r' | b'\n' => Ok(Some(KeyEvent::Enter)),
        0x03 => Ok(Some(KeyEvent::CtrlC)),
        0x04 => Ok(Some(KeyEvent::CtrlD)),
        0x01 => Ok(Some(KeyEvent::Home)),
        0x05 => Ok(Some(KeyEvent::End)),
        0x02 => Ok(Some(KeyEvent::Left)),
        0x06 => Ok(Some(KeyEvent::Right)),
        0x0b => Ok(Some(KeyEvent::KillToEnd)),
        0x15 => Ok(Some(KeyEvent::KillToStart)),
        0x17 => Ok(Some(KeyEvent::DeleteWordBack)),
        0x1b => parse_escape_sequence(reader),
        0x00..=0x1f => Ok(Some(KeyEvent::Ignore)),
        first => {
            // Decode UTF-8 multi-byte character
            let width = if first & 0x80 == 0 {
                1
            } else if first & 0xe0 == 0xc0 {
                2
            } else if first & 0xf0 == 0xe0 {
                3
            } else if first & 0xf8 == 0xf0 {
                4
            } else {
                return Ok(Some(KeyEvent::Ignore));
            };
            let mut buf = [0u8; 4];
            buf[0] = first;
            for slot in buf.iter_mut().take(width).skip(1) {
                if let Some(nb) = read_byte(reader)? {
                    *slot = nb;
                } else {
                    return Ok(Some(KeyEvent::Ignore));
                }
            }
            if let Ok(s) = std::str::from_utf8(&buf[..width]) {
                if let Some(ch) = s.chars().next() {
                    return Ok(Some(KeyEvent::Char(ch)));
                }
            }
            Ok(Some(KeyEvent::Ignore))
        }
    }
}

fn parse_escape_sequence<R: Read>(reader: &mut R) -> io::Result<Option<KeyEvent>> {
    let Some(next) = read_byte(reader)? else {
        return Ok(Some(KeyEvent::Ignore));
    };
    match next {
        0x7f | 0x08 => Ok(Some(KeyEvent::DeleteWordBack)),
        b'b' | b'B' => Ok(Some(KeyEvent::WordLeft)),
        b'f' | b'F' => Ok(Some(KeyEvent::WordRight)),
        b'O' => {
            let Some(code) = read_byte(reader)? else {
                return Ok(Some(KeyEvent::Ignore));
            };
            match code {
                b'H' => Ok(Some(KeyEvent::Home)),
                b'F' => Ok(Some(KeyEvent::End)),
                b'A' => Ok(Some(KeyEvent::Up)),
                b'B' => Ok(Some(KeyEvent::Down)),
                b'C' => Ok(Some(KeyEvent::Right)),
                b'D' => Ok(Some(KeyEvent::Left)),
                _ => Ok(Some(KeyEvent::Ignore)),
            }
        }
        b'[' => {
            let mut seq = Vec::with_capacity(8);
            for _ in 0..8 {
                let Some(c) = read_byte(reader)? else {
                    break;
                };
                seq.push(c);
                if (0x40..=0x7e).contains(&c) {
                    break;
                }
            }
            let ev = match seq.as_slice() {
                b"A" => KeyEvent::Up,
                b"B" => KeyEvent::Down,
                b"C" => KeyEvent::Right,
                b"D" => KeyEvent::Left,
                b"H" | b"1~" | b"7~" => KeyEvent::Home,
                b"F" | b"4~" | b"8~" => KeyEvent::End,
                b"3~" => KeyEvent::Delete,
                b"5~" => KeyEvent::ScrollUp(10),
                b"6~" => KeyEvent::ScrollDown(10),
                b"1;2A" | b"1;3A" => KeyEvent::ScrollUp(3),
                b"1;2B" | b"1;3B" => KeyEvent::ScrollDown(3),
                b"1;5D" | b"1;3D" | b"5D" | b"3D" => KeyEvent::WordLeft,
                b"1;5C" | b"1;3C" | b"5C" | b"3C" => KeyEvent::WordRight,
                _ => KeyEvent::Ignore,
            };
            Ok(Some(ev))
        }
        _ => Ok(Some(KeyEvent::Ignore)),
    }
}

fn apply_key_event(
    ev: KeyEvent,
    buf: &mut LineBuffer,
    hist_idx: &mut Option<usize>,
    saved_draft: &mut String,
    history: &InputHistory,
    mut on_viewport: Option<&mut dyn FnMut(ViewportAction)>,
) -> Option<ReadOutcome> {
    match ev {
        KeyEvent::Enter => Some(ReadOutcome::Line(buf.as_string())),
        KeyEvent::CtrlC => Some(ReadOutcome::Interrupted),
        KeyEvent::CtrlD => {
            if buf.is_empty() {
                Some(ReadOutcome::Eof)
            } else {
                buf.delete();
                None
            }
        }
        KeyEvent::Char(c) => {
            buf.insert_char(c);
            None
        }
        KeyEvent::Backspace => {
            buf.backspace();
            None
        }
        KeyEvent::Delete => {
            buf.delete();
            None
        }
        KeyEvent::Left => {
            buf.move_left();
            None
        }
        KeyEvent::Right => {
            buf.move_right();
            None
        }
        KeyEvent::Home => {
            buf.move_home();
            None
        }
        KeyEvent::End => {
            buf.move_end();
            None
        }
        KeyEvent::WordLeft => {
            buf.move_word_left();
            None
        }
        KeyEvent::WordRight => {
            buf.move_word_right();
            None
        }
        KeyEvent::DeleteWordBack => {
            buf.delete_word_backward();
            None
        }
        KeyEvent::KillToEnd => {
            buf.kill_to_end();
            None
        }
        KeyEvent::KillToStart => {
            buf.kill_to_start();
            None
        }
        KeyEvent::ScrollUp(n) => {
            if let Some(cb) = on_viewport.as_mut() {
                cb(ViewportAction::ScrollUp(n));
            }
            None
        }
        KeyEvent::ScrollDown(n) => {
            if let Some(cb) = on_viewport.as_mut() {
                cb(ViewportAction::ScrollDown(n));
            }
            None
        }
        KeyEvent::Up => {
            let entries = history.entries();
            if !entries.is_empty() {
                match *hist_idx {
                    None => {
                        *saved_draft = buf.as_string();
                        let idx = entries.len() - 1;
                        *hist_idx = Some(idx);
                        buf.set_content(&entries[idx]);
                    }
                    Some(idx) if idx > 0 => {
                        let next = idx - 1;
                        *hist_idx = Some(next);
                        buf.set_content(&entries[next]);
                    }
                    _ => {}
                }
            }
            None
        }
        KeyEvent::Down => {
            let entries = history.entries();
            if let Some(idx) = *hist_idx {
                if idx + 1 < entries.len() {
                    let next = idx + 1;
                    *hist_idx = Some(next);
                    buf.set_content(&entries[next]);
                } else {
                    *hist_idx = None;
                    buf.set_content(saved_draft);
                }
            }
            None
        }
        KeyEvent::Ignore => None,
    }
}

/// Deterministic byte-stream driver for integration testing line editing, backspace, history recall, and Ctrl-C/Ctrl-D.
pub fn drive_editor_from_reader<R: Read>(
    reader: &mut R,
    verase: Option<u8>,
    history: &InputHistory,
) -> io::Result<ReadOutcome> {
    let mut buf = LineBuffer::new();
    let mut hist_idx: Option<usize> = None;
    let mut saved_draft = String::new();
    loop {
        let Some(ev) = read_key_from_reader(reader, verase)? else {
            return Ok(ReadOutcome::Eof);
        };
        if let Some(outcome) =
            apply_key_event(ev, &mut buf, &mut hist_idx, &mut saved_draft, history, None)
        {
            return Ok(outcome);
        }
    }
}

/// Computes the visible single-row prompt window so long input lines never wrap and corrupt fixed UI rows.
pub fn format_prompt_window(
    prompt: &str,
    prompt_visible_cols: usize,
    buf: &LineBuffer,
    term_cols: usize,
) -> (String, usize) {
    let avail = term_cols.saturating_sub(prompt_visible_cols + 2).max(8);
    let total = buf.len();
    let cur = buf.cursor();
    let chars: Vec<char> = buf.as_string().chars().collect();

    if total <= avail {
        let text: String = chars.into_iter().collect();
        let tail = total.saturating_sub(cur);
        return (format!("{prompt}{text}"), tail);
    }

    // Horizontal scrolling window keeping cursor visible
    let half = avail / 2;
    let start = if cur <= half {
        0
    } else if cur + (avail - half) >= total {
        total.saturating_sub(avail)
    } else {
        cur - half
    };
    let end = (start + avail).min(total);
    let slice: String = chars[start..end].iter().collect();
    let tail = end.saturating_sub(cur);
    (format!("{prompt}{slice}"), tail)
}

fn redraw_prompt_line(
    prompt: &str,
    prompt_visible_cols: usize,
    input_row: Option<usize>,
    buf: &LineBuffer,
) -> io::Result<()> {
    let (cols, _rows) = crate::ui::terminal_size();
    let (rendered, tail_len) = format_prompt_window(prompt, prompt_visible_cols, buf, cols);
    let mut out = io::stdout().lock();
    if let Some(row) = input_row {
        write!(out, "\x1b[{row};1H{rendered}\x1b[K")?;
    } else {
        write!(out, "\r{rendered}\x1b[K")?;
    }
    if tail_len > 0 {
        write!(out, "\x1b[{tail_len}D")?;
    }
    out.flush()
}

struct RawStdinFd;

impl Read for RawStdinFd {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let rc = unsafe {
            libc::read(
                libc::STDIN_FILENO,
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
            )
        };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(rc as usize)
        }
    }
}

fn poll_stdin_ready(timeout_ms: i32) -> io::Result<bool> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(err);
    }
    Ok(rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0)
}

/// Reads a line interactively with POSIX raw-mode editing, history, fixed-row positioning,
/// live `SIGWINCH` resize handling, and viewport scroll callbacks.
pub fn read_line_with_viewport(
    prompt: &str,
    prompt_visible_cols: usize,
    mut input_row_fn: impl FnMut() -> Option<usize>,
    history: &InputHistory,
    mut on_viewport: impl FnMut(ViewportAction),
) -> Result<ReadOutcome> {
    let is_tty =
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 };
    if !is_tty {
        print!("{prompt}");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            return Ok(ReadOutcome::Eof);
        }
        return Ok(ReadOutcome::Line(
            line.trim_end_matches(['\r', '\n']).to_string(),
        ));
    }

    let raw_guard = RawModeGuard::enter()?;
    let verase = raw_guard.verase_byte();
    let mut buf = LineBuffer::new();
    let mut hist_idx: Option<usize> = None;
    let mut saved_draft = String::new();
    let mut raw_stdin = RawStdinFd;

    redraw_prompt_line(prompt, prompt_visible_cols, input_row_fn(), &buf)?;

    loop {
        if take_sigwinch_flag() {
            on_viewport(ViewportAction::Resize);
            redraw_prompt_line(prompt, prompt_visible_cols, input_row_fn(), &buf)?;
        }

        if !poll_stdin_ready(120)? {
            continue;
        }

        let Some(ev) = read_key_from_reader(&mut raw_stdin, verase)? else {
            let mut out = io::stdout().lock();
            if input_row_fn().is_none() {
                let _ = write!(out, "\r\n");
            }
            let _ = out.flush();
            return Ok(ReadOutcome::Eof);
        };

        if let Some(outcome) = apply_key_event(
            ev,
            &mut buf,
            &mut hist_idx,
            &mut saved_draft,
            history,
            Some(&mut on_viewport),
        ) {
            let mut out = io::stdout().lock();
            let row = input_row_fn();
            match (&outcome, row) {
                (ReadOutcome::Interrupted, Some(r)) => {
                    let _ = write!(out, "\x1b[{r};1H\x1b[K");
                }
                (ReadOutcome::Interrupted, None) => {
                    let _ = write!(out, "^C\r\n");
                }
                (_, Some(r)) => {
                    let _ = write!(out, "\x1b[{r};1H\x1b[K");
                }
                (_, None) => {
                    let _ = write!(out, "\r\n");
                }
            }
            let _ = out.flush();
            return Ok(outcome);
        }
        redraw_prompt_line(prompt, prompt_visible_cols, input_row_fn(), &buf)?;
    }
}

/// Reads a line interactively on the current row (or non-TTY stdin fallback).
pub fn read_line_interactive(prompt: &str, history: &InputHistory) -> Result<ReadOutcome> {
    let vis_cols = visible_char_width(prompt);
    read_line_with_viewport(prompt, vis_cols, || None, history, |_| {})
}

/// Structured result of an operator `[y/N]` confirmation prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Approved,
    Rejected,
    Empty,
    Interrupted,
    Eof,
    TimedOut,
    Cancelled,
    NonTtyRejected,
}

impl ApprovalDecision {
    pub fn is_approved(self) -> bool {
        matches!(self, ApprovalDecision::Approved)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ApprovalDecision::Approved => "approved",
            ApprovalDecision::Rejected => "rejected",
            ApprovalDecision::Empty => "empty_rejected",
            ApprovalDecision::Interrupted => "interrupted",
            ApprovalDecision::Eof => "eof",
            ApprovalDecision::TimedOut => "timed_out",
            ApprovalDecision::Cancelled => "cancelled",
            ApprovalDecision::NonTtyRejected => "non_tty_rejected",
        }
    }
}

/// Strictly classifies a confirmation line outcome: ONLY `"y"` or `"Y"` is approved.
/// Empty input, `"yes"`, `"n"`, `"N"`, EOF, and Ctrl-C are all rejected.
pub fn parse_confirmation_outcome(outcome: ReadOutcome) -> ApprovalDecision {
    match outcome {
        ReadOutcome::Line(s) => match s.trim() {
            "y" | "Y" => ApprovalDecision::Approved,
            "" => ApprovalDecision::Empty,
            _ => ApprovalDecision::Rejected,
        },
        ReadOutcome::Interrupted => ApprovalDecision::Interrupted,
        ReadOutcome::Eof => ApprovalDecision::Eof,
    }
}

/// Flushes stale unread terminal input on TTYs before displaying an approval prompt.
pub fn flush_stdin_if_tty() {
    unsafe {
        if libc::isatty(libc::STDIN_FILENO) == 1 {
            let _ = libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH);
        }
    }
}

/// Reads a `[y/N]` confirmation line safely with stale-input flushing, explicit cancellation,
/// and timeout polling so the terminal is always restored and no orphaned raw-mode reader remains.
pub fn read_confirmation_with_cancel(
    prompt: &str,
    mut input_row_fn: impl FnMut() -> Option<usize>,
    cancel: Option<&AtomicBool>,
    timeout: Option<std::time::Duration>,
) -> Result<ApprovalDecision> {
    let is_tty =
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 };
    if !is_tty {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(ApprovalDecision::Cancelled);
        }
        print!("{prompt}");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            return Ok(ApprovalDecision::Eof);
        }
        return Ok(parse_confirmation_outcome(ReadOutcome::Line(
            line.trim_end_matches(['\r', '\n']).to_string(),
        )));
    }

    // Flush any stale buffered keypresses before showing the prompt.
    flush_stdin_if_tty();

    let raw_guard = RawModeGuard::enter()?;
    let verase = raw_guard.verase_byte();
    let vis_cols = visible_char_width(prompt);
    let mut buf = LineBuffer::new();
    let mut hist_idx: Option<usize> = None;
    let mut saved_draft = String::new();
    let empty_hist = InputHistory {
        path: PathBuf::new(),
        entries: Vec::new(),
        max_entries: 0,
    };
    let mut raw_stdin = RawStdinFd;
    let deadline = timeout.map(|d| std::time::Instant::now() + d);

    redraw_prompt_line(prompt, vis_cols, input_row_fn(), &buf)?;

    let clear_prompt_line = |row: Option<usize>, interrupted: bool| {
        let mut out = io::stdout().lock();
        match (interrupted, row) {
            (true, Some(r)) => {
                let _ = write!(out, "\x1b[{r};1H\x1b[K");
            }
            (true, None) => {
                let _ = write!(out, "^C\r\n");
            }
            (false, Some(r)) => {
                let _ = write!(out, "\x1b[{r};1H\x1b[K");
            }
            (false, None) => {
                let _ = write!(out, "\r\n");
            }
        }
        let _ = out.flush();
    };

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            clear_prompt_line(input_row_fn(), false);
            return Ok(ApprovalDecision::Cancelled);
        }
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            clear_prompt_line(input_row_fn(), false);
            return Ok(ApprovalDecision::TimedOut);
        }
        if !poll_stdin_ready(50)? {
            continue;
        }
        let Some(ev) = read_key_from_reader(&mut raw_stdin, verase)? else {
            clear_prompt_line(input_row_fn(), false);
            return Ok(ApprovalDecision::Eof);
        };
        if let Some(outcome) = apply_key_event(
            ev,
            &mut buf,
            &mut hist_idx,
            &mut saved_draft,
            &empty_hist,
            None,
        ) {
            let interrupted = matches!(outcome, ReadOutcome::Interrupted);
            clear_prompt_line(input_row_fn(), interrupted);
            return Ok(parse_confirmation_outcome(outcome));
        }
        redraw_prompt_line(prompt, vis_cols, input_row_fn(), &buf)?;
    }
}

/// Reads a `[y/N]` confirmation line safely (compatible with fixed-footer UI, normal TTY, and non-TTY).
pub fn read_confirmation_at(
    prompt: &str,
    input_row_fn: impl FnMut() -> Option<usize>,
) -> Result<bool> {
    read_confirmation_with_cancel(prompt, input_row_fn, None, None)
        .map(ApprovalDecision::is_approved)
}

pub fn read_confirmation(prompt: &str) -> Result<bool> {
    read_confirmation_at(prompt, || None)
}

/// Computes visible terminal column width of a prompt string by stripping ANSI CSI sequences.
pub fn visible_char_width(s: &str) -> usize {
    let mut count = 0usize;
    let mut in_esc = false;
    for ch in s.chars() {
        if in_esc {
            if ('@'..='~').contains(&ch) && ch != '[' {
                in_esc = false;
            }
        } else if ch == '\x1b' {
            in_esc = true;
        } else {
            count += crate::ui::display_width_char(ch);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_line_buffer_editing_backspace_arrows_and_words() {
        let mut buf = LineBuffer::new();
        for ch in "hello wrld".chars() {
            buf.insert_char(ch);
        }
        assert_eq!(buf.as_string(), "hello wrld");
        assert_eq!(buf.cursor(), 10);

        // Move left 3 times -> before 'r', insert 'o'
        buf.move_left();
        buf.move_left();
        buf.move_left();
        buf.insert_char('o');
        assert_eq!(buf.as_string(), "hello world");

        // Backspace removes 'o', then re-insert 'o'
        assert!(buf.backspace());
        assert_eq!(buf.as_string(), "hello wrld");
        buf.insert_char('o');
        assert_eq!(buf.as_string(), "hello world");

        // Home, delete 'h', insert 'H'
        buf.move_home();
        assert_eq!(buf.cursor(), 0);
        assert!(buf.delete());
        buf.insert_char('H');
        assert_eq!(buf.as_string(), "Hello world");

        // End, word left, delete word backward
        buf.move_end();
        buf.move_word_left();
        assert_eq!(buf.cursor(), 6);
        buf.move_word_right();
        assert_eq!(buf.cursor(), 11);
        buf.delete_word_backward();
        assert_eq!(buf.as_string(), "Hello ");
    }

    #[test]
    fn test_byte_stream_backspace_verase_ctrl_r_and_history_navigation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut hist = InputHistory::load(dir.path().join(".spark/history"));
        hist.push("first command")?;
        hist.push("/search local ai")?;

        // 1. Standard 0x7f backspace + stray 0x12 (^R) + 0x08 backspace never emits ^R or newline
        let mut stream1 = Cursor::new(b"/exx\x7f\x12po\x08ort\r".to_vec());
        let out1 = drive_editor_from_reader(&mut stream1, None, &hist)?;
        assert_eq!(out1, ReadOutcome::Line("/export".to_string()));

        // 2. Custom terminal VERASE=0x12 (^R mapped as erase in stty) erases cleanly
        let mut stream2 = Cursor::new(b"Userse\x12\r".to_vec());
        let out2 = drive_editor_from_reader(&mut stream2, Some(0x12), &hist)?;
        assert_eq!(out2, ReadOutcome::Line("Users".to_string()));

        // 3. Up-arrow twice recalls "first command", Down-arrow recalls "/search local ai"
        let mut stream3 = Cursor::new(b"draft\x1b[A\x1b[A\r".to_vec());
        let out3 = drive_editor_from_reader(&mut stream3, None, &hist)?;
        assert_eq!(out3, ReadOutcome::Line("first command".to_string()));

        let mut stream4 = Cursor::new(b"draft\x1b[A\x1b[B\r".to_vec());
        let out4 = drive_editor_from_reader(&mut stream4, None, &hist)?;
        assert_eq!(out4, ReadOutcome::Line("draft".to_string()));

        // 4. Ctrl-D on non-empty deletes forward; Ctrl-D on empty exits (Eof)
        let mut stream5 = Cursor::new(b"ab\x1b[D\x04\r".to_vec());
        let out5 = drive_editor_from_reader(&mut stream5, None, &hist)?;
        assert_eq!(out5, ReadOutcome::Line("a".to_string()));

        let mut stream6 = Cursor::new(b"\x04".to_vec());
        let out6 = drive_editor_from_reader(&mut stream6, None, &hist)?;
        assert_eq!(out6, ReadOutcome::Eof);

        // 5. Ctrl-C interrupts current input cleanly
        let mut stream7 = Cursor::new(b"partial input\x03".to_vec());
        let out7 = drive_editor_from_reader(&mut stream7, None, &hist)?;
        assert_eq!(out7, ReadOutcome::Interrupted);
        Ok(())
    }

    #[test]
    fn test_persistent_history_skips_secrets_truncates_and_persists() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let hist_path = dir.path().join(".spark").join("history");

        let mut hist = InputHistory::load(hist_path.clone());
        assert!(hist.push("hello spark")?);
        assert!(hist.push("/models")?);
        // Secrets and internal prompt markers must be excluded
        assert!(!hist.push("Authorization: Bearer secret123")?);
        assert!(!hist.push("EVR_AUTH_TOKEN=supersecret")?);
        assert!(!hist.push("<|im_start|>system")?);
        // Duplicate consecutive command skipped
        assert!(!hist.push("/models")?);
        // Overlong line safely truncated
        let long_input = "a".repeat(MAX_HISTORY_LINE_CHARS + 250);
        assert!(hist.push(&long_input)?);

        // Reload from disk
        let reloaded = InputHistory::load(hist_path.clone());
        assert_eq!(reloaded.entries().len(), 3);
        assert_eq!(reloaded.entries()[0], "hello spark");
        assert_eq!(reloaded.entries()[1], "/models");
        assert_eq!(reloaded.entries()[2].len(), MAX_HISTORY_LINE_CHARS);

        // Clear persists empty file
        let mut h2 = reloaded;
        h2.clear()?;
        assert!(h2.entries().is_empty());
        let reloaded2 = InputHistory::load(hist_path);
        assert!(reloaded2.entries().is_empty());
        Ok(())
    }

    #[test]
    fn test_restore_terminal_state_does_not_panic() {
        restore_terminal_state();
    }

    #[test]
    fn test_approval_decision_strict_y_only_and_byte_stream() -> Result<()> {
        // Strict classification: ONLY "y" or "Y" approves.
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("y".into())),
            ApprovalDecision::Approved
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line(" Y ".into())),
            ApprovalDecision::Approved
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("yes".into())),
            ApprovalDecision::Rejected
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("YES".into())),
            ApprovalDecision::Rejected
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("n".into())),
            ApprovalDecision::Rejected
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("N".into())),
            ApprovalDecision::Rejected
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("".into())),
            ApprovalDecision::Empty
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Line("   ".into())),
            ApprovalDecision::Empty
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Interrupted),
            ApprovalDecision::Interrupted
        );
        assert_eq!(
            parse_confirmation_outcome(ReadOutcome::Eof),
            ApprovalDecision::Eof
        );

        assert!(ApprovalDecision::Approved.is_approved());
        for d in [
            ApprovalDecision::Rejected,
            ApprovalDecision::Empty,
            ApprovalDecision::Interrupted,
            ApprovalDecision::Eof,
            ApprovalDecision::TimedOut,
            ApprovalDecision::Cancelled,
            ApprovalDecision::NonTtyRejected,
        ] {
            assert!(!d.is_approved(), "{d:?} must not approve");
        }

        // Byte-stream editing: backspace "n" and enter "y" approves; "yes\r", "\r", "\x03", "" reject.
        let empty_hist = InputHistory {
            path: PathBuf::new(),
            entries: Vec::new(),
            max_entries: 0,
        };
        let mut s_ok = Cursor::new(b"n\x7fy\r".to_vec());
        assert_eq!(
            parse_confirmation_outcome(drive_editor_from_reader(&mut s_ok, None, &empty_hist)?),
            ApprovalDecision::Approved
        );
        let mut s_yes = Cursor::new(b"yes\r".to_vec());
        assert_eq!(
            parse_confirmation_outcome(drive_editor_from_reader(&mut s_yes, None, &empty_hist)?),
            ApprovalDecision::Rejected
        );
        let mut s_empty = Cursor::new(b"\r".to_vec());
        assert_eq!(
            parse_confirmation_outcome(drive_editor_from_reader(&mut s_empty, None, &empty_hist)?),
            ApprovalDecision::Empty
        );
        let mut s_ctrlc = Cursor::new(b"\x03".to_vec());
        assert_eq!(
            parse_confirmation_outcome(drive_editor_from_reader(&mut s_ctrlc, None, &empty_hist)?),
            ApprovalDecision::Interrupted
        );
        let mut s_eof = Cursor::new(Vec::<u8>::new());
        assert_eq!(
            parse_confirmation_outcome(drive_editor_from_reader(&mut s_eof, None, &empty_hist)?),
            ApprovalDecision::Eof
        );
        Ok(())
    }
}
