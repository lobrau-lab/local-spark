use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

// ============================================================================
// 1. Half-Duplex Interaction State Machine
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    Locked { job_id: String },
    Interrupting { job_id: String },
    Done { job_id: String },
    Failed { job_id: String, reason: String },
}

impl SessionState {
    pub fn label(&self) -> String {
        match self {
            SessionState::Idle => "IDLE".to_string(),
            SessionState::Locked { job_id } => format!("LOCKED · {job_id}"),
            SessionState::Interrupting { job_id } => format!("INTERRUPTING · {job_id}"),
            SessionState::Done { job_id } => format!("DONE · {job_id}"),
            SessionState::Failed { job_id, .. } => format!("FAILED · {job_id}"),
        }
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            SessionState::Locked { .. } | SessionState::Interrupting { .. }
        )
    }
}

#[derive(Debug)]
pub struct InteractionController {
    state: SessionState,
    active_cancel: Option<Arc<AtomicBool>>,
    job_seq: u64,
}

impl Default for InteractionController {
    fn default() -> Self {
        Self::new()
    }
}

impl InteractionController {
    pub fn new() -> Self {
        Self {
            state: SessionState::Idle,
            active_cancel: None,
            job_seq: 0,
        }
    }

    pub fn state(&self) -> &SessionState {
        &self.state
    }

    /// Attempts to start a new job. Prevents duplicate submissions while a job
    /// is already locked or interrupting.
    pub fn try_begin_job(&mut self) -> Result<(String, Arc<AtomicBool>), String> {
        if self.state.is_busy() {
            return Err(format!(
                "A job is already active ({}). Wait for completion or run /cancel.",
                self.state.label()
            ));
        }
        self.job_seq += 1;
        let job_id = format!("job-{}", self.job_seq);
        let cancel = Arc::new(AtomicBool::new(false));
        self.state = SessionState::Locked {
            job_id: job_id.clone(),
        };
        self.active_cancel = Some(cancel.clone());
        Ok((job_id, cancel))
    }

    /// Triggers cancellation on the active job and transitions LOCKED -> INTERRUPTING.
    pub fn request_cancel(&mut self) -> Result<String, String> {
        match &self.state {
            SessionState::Locked { job_id } => {
                let id = job_id.clone();
                if let Some(flag) = &self.active_cancel {
                    flag.store(true, Ordering::SeqCst);
                }
                self.state = SessionState::Interrupting { job_id: id.clone() };
                Ok(id)
            }
            SessionState::Interrupting { job_id } => Ok(job_id.clone()),
            _ => Err("No active job to cancel.".to_string()),
        }
    }

    pub fn mark_done(&mut self, job_id: &str) {
        self.active_cancel = None;
        self.state = SessionState::Done {
            job_id: job_id.to_string(),
        };
    }

    pub fn mark_failed(&mut self, job_id: &str, reason: impl Into<String>) {
        self.active_cancel = None;
        self.state = SessionState::Failed {
            job_id: job_id.to_string(),
            reason: reason.into(),
        };
    }

    pub fn return_to_idle(&mut self) {
        self.active_cancel = None;
        self.state = SessionState::Idle;
    }
}

// ============================================================================
// 2. Deterministic Slash-Command & Operational Routing (Before LLM)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparkCommand {
    Help,
    Models,
    Model(String),
    Status,
    Health,
    Trace,
    Usage,
    Config,
    Clear,
    Cancel,
    Dock,
    Debug,
    Quit,
    History,
    HistoryClear,
    Session(String),
    Sessions,
    Export(String),
    Search(String),
    Analyze(String),
    Tools(String),
    Capabilities,
    VaultAnalyze(String),
    Memory(String),
    Router(String),
    Skills(String),
    Reference { cmd: String, query: String },
    LookupHud(String),
    // Preserved existing Spark commands
    Rules,
    Context,
    Probe,
    Observe,
    Unknown(String),
}

/// Deterministically parses slash commands and operational shortcuts BEFORE any
/// input is dispatched to the LLM.
pub fn parse_operator_command(input: &str) -> Option<SparkCommand> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Operational shortcut: `claw monitor` routes directly to status/telemetry.
    if trimmed.eq_ignore_ascii_case("claw monitor") || trimmed.eq_ignore_ascii_case("evr status") {
        return Some(SparkCommand::Status);
    }
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("").to_lowercase();
    let rest = parts.next().unwrap_or("").trim().to_string();

    match head.as_str() {
        "/help" | "/?" => Some(SparkCommand::Help),
        "/models" => Some(SparkCommand::Models),
        "/model" => Some(SparkCommand::Model(rest)),
        "/status" => Some(SparkCommand::Status),
        "/health" => Some(SparkCommand::Health),
        "/trace" => Some(SparkCommand::Trace),
        "/usage" => Some(SparkCommand::Usage),
        "/config" => Some(SparkCommand::Config),
        "/clear" | "/reset" => Some(SparkCommand::Clear),
        "/cancel" => Some(SparkCommand::Cancel),
        "/dock" => Some(SparkCommand::Dock),
        "/debug" => Some(SparkCommand::Debug),
        "/quit" | "/exit" => Some(SparkCommand::Quit),
        "/history" => {
            if rest.eq_ignore_ascii_case("clear") {
                Some(SparkCommand::HistoryClear)
            } else {
                Some(SparkCommand::History)
            }
        }
        "/session" => Some(SparkCommand::Session(rest)),
        "/sessions" => Some(SparkCommand::Sessions),
        "/export" => Some(SparkCommand::Export(rest)),
        "/search" => Some(SparkCommand::Search(rest)),
        "/analyze" | "/self-improve" => Some(SparkCommand::Analyze(rest)),
        "/tools" => Some(SparkCommand::Tools(rest)),
        "/capabilities" => Some(SparkCommand::Capabilities),
        "/vault-analyze" => Some(SparkCommand::VaultAnalyze(rest)),
        "/memory" => Some(SparkCommand::Memory(rest)),
        "/router" => Some(SparkCommand::Router(rest)),
        "/skills" => Some(SparkCommand::Skills(rest)),
        "/define" => Some(SparkCommand::Reference { cmd: "define".into(), query: rest }),
        "/thesaurus" => Some(SparkCommand::Reference { cmd: "thesaurus".into(), query: rest }),
        "/webster" => Some(SparkCommand::Reference { cmd: "webster".into(), query: rest }),
        "/wiki" => Some(SparkCommand::Reference { cmd: "wiki".into(), query: rest }),
        "/dicts" => Some(SparkCommand::Reference { cmd: "dicts".into(), query: String::new() }),
        "/lookup-hud" => Some(SparkCommand::LookupHud(rest)),
        "/rules" => Some(SparkCommand::Rules),
        "/context" => Some(SparkCommand::Context),
        "/probe" => Some(SparkCommand::Probe),
        "/observe" => Some(SparkCommand::Observe),
        _ => Some(SparkCommand::Unknown(head)),
    }
}

// ============================================================================
// 3. Startup & EVR Connection Rendering
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelCapabilitiesInfo {
    #[serde(default)]
    pub text_streaming: bool,
    #[serde(default)]
    pub tool_call_streaming: bool,
    #[serde(default)]
    pub tool_call_mode: String,
    #[serde(default)]
    pub single_file_native: bool,
    #[serde(default)]
    pub split_gguf_native: bool,
    #[serde(default)]
    pub multimodal_native: bool,
    #[serde(default)]
    pub mmproj_native: bool,
    #[serde(default)]
    pub unload_reload: bool,
    #[serde(default)]
    pub native_backend: String,
    #[serde(default)]
    pub fallback_backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelCompatibilityInfo {
    #[serde(default)]
    pub compatible: bool,
    #[serde(default)]
    pub unsupported: bool,
    #[serde(default)]
    pub fallback_available: bool,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub template_state: String,
    #[serde(default)]
    pub dev_fallback_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvrModelEntry {
    pub id: String,
    #[serde(default)]
    pub owned_by: String,
    #[serde(default)]
    pub capabilities: Option<ModelCapabilitiesInfo>,
    #[serde(default)]
    pub compatibility: Option<ModelCompatibilityInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadinessOutcome {
    Ready { model_count: usize, auth_ok: bool },
    AuthError { endpoint: String },
    Unavailable { endpoint: String },
}

pub fn render_startup_connecting(endpoint: &str) -> String {
    let host = endpoint
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    format!(
        "Connecting to EVR-Universe...\n  endpoint: {host}\n  authentication: checking\n  model registry: checking"
    )
}

pub fn render_startup_connected(
    model: &str,
    tools_enabled: bool,
    telemetry_enabled: bool,
) -> String {
    format!(
        "Connected\n  model: {model}\n  tools: {}\n  telemetry: {}",
        if tools_enabled { "enabled" } else { "disabled" },
        if telemetry_enabled {
            "enabled"
        } else {
            "disabled"
        }
    )
}

#[derive(Debug, Clone)]
pub struct StartupSummary<'a> {
    pub endpoint: &'a str,
    pub model: &'a str,
    pub native_mode_label: &'a str,
    pub tools: &'a [&'a str],
    pub export_dir: &'a str,
    pub session_dir: &'a str,
    pub history_file: &'a str,
    pub readiness_label: &'a str,
}

pub fn render_startup_summary(s: &StartupSummary<'_>) -> String {
    format!(
        "Startup\n  endpoint: {}\n  model: {}\n  runtime mode: {}\n  tools: {}\n  export dir: {}\n  session dir: {}\n  history file: {}\n  readiness: {}",
        s.endpoint,
        s.model,
        s.native_mode_label,
        s.tools.join(", "),
        s.export_dir,
        s.session_dir,
        s.history_file,
        s.readiness_label
    )
}

pub fn render_evr_unavailable(endpoint: &str) -> String {
    format!(
        "EVR-Universe is not reachable.\n\nExpected endpoint:\n  {endpoint}\n\nTry:\n  universal"
    )
}

pub fn render_evr_auth_error(endpoint: &str) -> String {
    format!(
        "EVR-Universe rejected authentication.\n\nEndpoint:\n  {endpoint}\n\nTry:\n  check ~/.evr/auth_token (mode 0600) or EVR_AUTH_TOKEN"
    )
}

// ============================================================================
// 4. Safe Model Switching Evaluation & Rendering
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSwitchDecision {
    Ready {
        model_id: String,
        native_status: String,
    },
    Unavailable {
        model_id: String,
        reason: String,
        fallback_backend: Option<String>,
    },
}

/// Evaluates whether a target model ID is advertised and compatible without
/// ever silently switching to another model or falsely claiming native support.
pub fn evaluate_model_switch(target_id: &str, models: &[EvrModelEntry]) -> ModelSwitchDecision {
    let trimmed = target_id.trim();
    if trimmed.is_empty() {
        return ModelSwitchDecision::Unavailable {
            model_id: "(empty)".to_string(),
            reason: "no model ID provided (usage: /model <id>)".to_string(),
            fallback_backend: None,
        };
    }
    let Some(entry) = models.iter().find(|m| m.id == trimmed) else {
        return ModelSwitchDecision::Unavailable {
            model_id: trimmed.to_string(),
            reason: "model not advertised by evrd /v1/models".to_string(),
            fallback_backend: None,
        };
    };
    if let Some(compat) = &entry.compatibility {
        if compat.unsupported && !compat.dev_fallback_only {
            let fb = entry
                .capabilities
                .as_ref()
                .map(|c| c.fallback_backend.clone())
                .filter(|s| !s.is_empty());
            return ModelSwitchDecision::Unavailable {
                model_id: entry.id.clone(),
                reason: if compat.reason.is_empty() {
                    "model reported as unsupported by evrd".to_string()
                } else {
                    compat.reason.clone()
                },
                fallback_backend: fb,
            };
        }
    }
    let native_status = if entry.owned_by == "evr-native" || entry.owned_by == "gguf-native" {
        if entry
            .compatibility
            .as_ref()
            .map(|c| c.dev_fallback_only)
            .unwrap_or(false)
        {
            format!("{} (dev-only template fallback)", entry.owned_by)
        } else {
            format!("native ({})", entry.owned_by)
        }
    } else if !entry.owned_by.is_empty() {
        format!("provider ({})", entry.owned_by)
    } else {
        "provider".to_string()
    };

    ModelSwitchDecision::Ready {
        model_id: entry.id.clone(),
        native_status,
    }
}

pub fn render_model_switch_decision(decision: &ModelSwitchDecision) -> String {
    match decision {
        ModelSwitchDecision::Ready {
            model_id,
            native_status,
        } => format!(
            "Checking model compatibility...\nChecking memory admission...\nLoading model...\nModel ready.\n  model: {model_id}\n  runtime: {native_status}"
        ),
        ModelSwitchDecision::Unavailable {
            model_id,
            reason,
            fallback_backend,
        } => {
            let mut out = format!("Model unavailable:\n  {model_id}\n\nReason:\n  {reason}");
            if let Some(fb) = fallback_backend {
                out.push_str(&format!("\n\nAvailable fallback:\n  {fb}"));
            }
            out
        }
    }
}

// ============================================================================
// 5. Clean Response & Debug/Trace Rendering
// ============================================================================

/// Extracts clean user-facing text, hiding internal `{"action":"final_answer","payload":...}`
/// JSON wrappers in normal mode while preserving structured action/trace details in debug mode.
pub fn render_final_answer(raw_or_payload: &str, trace_id: &str, debug_mode: bool) -> String {
    let trimmed = raw_or_payload.trim();
    let mut action_name = "final_answer".to_string();
    let mut clean_text = trimmed.to_string();

    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if let Some(act) = val.get("action").and_then(Value::as_str) {
                action_name = act.to_string();
            }
            if let Some(payload) = val.get("payload").and_then(Value::as_str) {
                clean_text = payload.to_string();
            }
        }
    }

    if !debug_mode {
        clean_text
    } else {
        let short_trace: String = trace_id.chars().take(8).collect();
        format!("{clean_text}\n\nAction: {action_name}\nTrace: {short_trace}")
    }
}

// ============================================================================
// 6. Human-Readable Tool Request, Denial, and Result Rendering
// ============================================================================

pub fn summarize_tool_target(tool_name: &str, args: &Value) -> String {
    if let Some(p) = args.get("path").and_then(Value::as_str) {
        return p.to_string();
    }
    if let Some(q) = args.get("query").and_then(Value::as_str) {
        return q.to_string();
    }
    if let Some(argv) = args.get("argv").and_then(Value::as_array) {
        let joined: Vec<&str> = argv.iter().filter_map(Value::as_str).collect();
        if !joined.is_empty() {
            return joined.join(" ");
        }
    }
    if let Some(pat) = args.get("pattern").and_then(Value::as_str) {
        return pat.to_string();
    }
    tool_name.to_string()
}

pub fn render_tool_execution(
    tool_name: &str,
    args: &Value,
    policy_status: &str,
    result_summary: &str,
) -> String {
    let target = summarize_tool_target(tool_name, args);
    format!(
        "Tool request\n  {tool_name}\n  {target}\n\nPolicy\n  {policy_status}\n\nResult\n  {result_summary}"
    )
}

pub fn render_tool_denied(tool_name: &str, args: &Value, reason: &str) -> String {
    let target = summarize_tool_target(tool_name, args);
    format!("Tool request denied\n  tool: {tool_name}\n  target: {target}\n  reason: {reason}")
}

/// Compact single-line tool execution chrome for tightened inference aesthetics.
/// Respects `NO_COLOR` automatically.
pub fn render_tool_step_compact(
    tool_name: &str,
    args: &Value,
    ok: bool,
    result_summary: &str,
) -> String {
    let target = summarize_tool_target(tool_name, args);
    let glyph = if ok { "✓" } else { "✗" };
    if no_color_enabled() {
        format!("  [{glyph}] {tool_name} · {target} → {result_summary}")
    } else {
        let tone = if ok { "\x1b[38;5;71m" } else { "\x1b[38;5;167m" };
        format!("  {tone}{glyph}\x1b[0m \x1b[38;5;244m{tool_name}\x1b[0m \x1b[38;5;250m{target}\x1b[0m \x1b[38;5;240m→ {result_summary}\x1b[0m")
    }
}

/// Compact single-line denial notice for tightened inference aesthetics.
pub fn render_tool_denied_compact(tool_name: &str, args: &Value, reason: &str) -> String {
    let target = summarize_tool_target(tool_name, args);
    if no_color_enabled() {
        format!("  [denied] {tool_name} · {target} ({reason})")
    } else {
        format!("  \x1b[38;5;167m✗\x1b[0m \x1b[38;5;244m{tool_name}\x1b[0m \x1b[38;5;250m{target}\x1b[0m \x1b[38;5;240m· denied: {reason}\x1b[0m")
    }
}

/// Renders a zero-LLM static router reply with subtle visual distinction.
pub fn render_static_router_reply(rule_id: &str, tokens_saved: u64, response: &str) -> String {
    if no_color_enabled() {
        format!("spark [0-llm · {rule_id} · ~{tokens_saved}t saved]\n{response}")
    } else {
        format!("\x1b[38;5;242mspark [0-llm · {rule_id} · ~{tokens_saved}t saved]\x1b[0m\n{response}")
    }
}

pub fn summarize_tool_result(tool_name: &str, ok: bool, output: &str) -> String {
    if !ok {
        let first = output.lines().next().unwrap_or("failed").trim();
        return format!("failed ({first})");
    }
    match tool_name {
        "read_file" => format!("{} lines read", output.lines().count()),
        "list_dir" => format!(
            "{} entries listed",
            output.lines().filter(|l| !l.trim().is_empty()).count()
        ),
        "grep" => {
            let count = output.lines().filter(|l| !l.trim().is_empty()).count();
            format!("{count} matches")
        }
        "write_file" | "edit_file" | "move_file" | "delete_file" => "committed".to_string(),
        "run_command" => {
            let lines = output.lines().count();
            format!("completed ({lines} output lines)")
        }
        _ => "ok".to_string(),
    }
}

// ============================================================================
// 7. Stable Color-Coded Status Bar (No Fake Zeros)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockMode {
    Fixed = 0,
    Compact = 1,
    Hidden = 2,
}

impl DockMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => DockMode::Fixed,
            1 => DockMode::Compact,
            _ => DockMode::Hidden,
        }
    }

    pub fn next(self) -> Self {
        match self {
            DockMode::Fixed => DockMode::Compact,
            DockMode::Compact => DockMode::Hidden,
            DockMode::Hidden => DockMode::Fixed,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DockMode::Fixed => "FIXED",
            DockMode::Compact => "COMPACT",
            DockMode::Hidden => "HIDDEN",
        }
    }
}

pub fn no_color_enabled() -> bool {
    std::env::var_os("NO_COLOR").is_some()
}

pub fn terminal_size() -> (usize, usize) {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (80, 24)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarTone {
    Healthy,    // Green
    Degraded,   // Amber
    Error,      // Red
    Generating, // Blue
}

impl BarTone {
    pub fn ansi_bg(self) -> &'static str {
        match self {
            BarTone::Healthy => "\x1b[48;5;22m\x1b[38;5;255m",
            BarTone::Degraded => "\x1b[48;5;130m\x1b[38;5;255m",
            BarTone::Error => "\x1b[48;5;88m\x1b[38;5;255m",
            BarTone::Generating => "\x1b[48;5;24m\x1b[38;5;255m",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StatusBarSnapshot {
    pub model: String,
    pub state_label: String,
    pub tok_per_sec: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
    pub ram_percent: Option<f64>,
    pub power_watts: Option<f64>,
    pub trace_id: String,
    pub connected: bool,
}

impl StatusBarSnapshot {
    pub fn from_numops(
        model: &str,
        trace_id: &str,
        state_label: &str,
        val: Option<&Value>,
        connected: bool,
    ) -> Self {
        let inf = val.and_then(|v| v.get("inference"));
        let hw = val.and_then(|v| v.get("hardware"));
        Self {
            model: model.to_string(),
            state_label: state_label.to_string(),
            tok_per_sec: inf
                .and_then(|i| i.get("tokens_per_sec"))
                .and_then(Value::as_f64)
                .filter(|v| *v > 0.0),
            ttft_ms: inf
                .and_then(|i| i.get("avg_ttft_ms"))
                .and_then(Value::as_f64)
                .filter(|v| *v > 0.0),
            itl_ms: inf
                .and_then(|i| i.get("avg_itl_ms"))
                .and_then(Value::as_f64)
                .filter(|v| *v > 0.0),
            ram_percent: hw
                .and_then(|h| h.get("ram_percent"))
                .and_then(Value::as_f64),
            power_watts: hw
                .and_then(|h| h.get("power_draw_watts"))
                .and_then(Value::as_f64),
            trace_id: trace_id.to_string(),
            connected,
        }
    }

    pub fn tone(&self) -> BarTone {
        if !self.connected {
            return BarTone::Error;
        }
        if self.state_label.starts_with("LOCKED") || self.state_label.starts_with("INTERRUPTING") {
            return BarTone::Generating;
        }
        if self.state_label.starts_with("FAILED") {
            return BarTone::Error;
        }
        BarTone::Healthy
    }
}

pub fn render_status_bar(snap: &StatusBarSnapshot) -> String {
    let tps = snap
        .tok_per_sec
        .map(|v| format!("{v:.1} tok/s"))
        .unwrap_or_else(|| "—".to_string());
    let ttft = snap
        .ttft_ms
        .map(|ms| {
            if ms >= 1000.0 {
                format!("TTFT {:.2}s", ms / 1000.0)
            } else {
                format!("TTFT {:.0}ms", ms)
            }
        })
        .unwrap_or_else(|| "TTFT —".to_string());
    let itl = snap
        .itl_ms
        .map(|ms| format!("ITL {:.1}ms", ms))
        .unwrap_or_else(|| "ITL —".to_string());
    let ram = snap
        .ram_percent
        .map(|v| format!("RAM {:.0}%", v))
        .unwrap_or_else(|| "RAM —".to_string());
    let watts = snap
        .power_watts
        .map(|v| format!("{:.0}W", v))
        .unwrap_or_else(|| "—".to_string());
    let short_trace = if snap.trace_id.is_empty() {
        "—".to_string()
    } else {
        snap.trace_id.chars().take(8).collect()
    };
    let state = if snap.state_label.is_empty() {
        "IDLE"
    } else {
        &snap.state_label
    };
    let conn = if snap.connected { "LIVE" } else { "OFFLINE" };
    format!(
        "SPARK // FORGE │ {conn} │ {state} │ {} │ {tps} │ {ttft} │ {itl} │ {ram} │ {watts} │ trace {short_trace}",
        snap.model
    )
}

/// Zero-dependency Unicode terminal column width estimate.
/// Treats combining marks as width 0, wide East Asian/Fullwidth and common emoji blocks as width 2,
/// and standard printable glyphs as width 1.
pub fn display_width_char(c: char) -> usize {
    let cp = c as u32;
    if cp == 0 || cp < 0x20 || (0x7f..=0x9f).contains(&cp) {
        return 0;
    }
    // Combining diacritical marks / variation selectors / zero-width joiners
    if (0x0300..=0x036f).contains(&cp)
        || (0x1ab0..=0x1aff).contains(&cp)
        || (0x1dc0..=0x1dff).contains(&cp)
        || (0x200b..=0x200f).contains(&cp)
        || (0x20d0..=0x20ff).contains(&cp)
        || (0xfe00..=0xfe0f).contains(&cp)
        || (0xfe20..=0xfe2f).contains(&cp)
        || (0xe0100..=0xe01ef).contains(&cp)
    {
        return 0;
    }
    // East Asian Wide / Fullwidth & common emoji / symbol ranges
    if (0x1100..=0x115f).contains(&cp)
        || (0x2329..=0x232a).contains(&cp)
        || (0x2600..=0x26ff).contains(&cp)
        || (0x2700..=0x27bf).contains(&cp)
        || (0x2e80..=0x303e).contains(&cp)
        || (0x3040..=0xa4cf).contains(&cp)
        || (0xac00..=0xd7a3).contains(&cp)
        || (0xf900..=0xfaff).contains(&cp)
        || (0xfe10..=0xfe19).contains(&cp)
        || (0xfe30..=0xfe6f).contains(&cp)
        || (0xff01..=0xff60).contains(&cp)
        || (0xffe0..=0xffe6).contains(&cp)
        || (0x1f000..=0x1faff).contains(&cp)
        || (0x20000..=0x3fffd).contains(&cp)
    {
        return 2;
    }
    1
}

/// Computes terminal display column width for `s`, ignoring CSI ANSI escape sequences.
pub fn display_width(s: &str) -> usize {
    let mut width = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            while let Some(ec) = chars.next() {
                if ('@'..='~').contains(&ec) {
                    break;
                }
            }
            continue;
        }
        width += display_width_char(c);
    }
    width
}

/// Truncates `s` to fit strictly within `max_cols` terminal display columns.
/// Appends `…` when truncated and never splits a UTF-8 code point.
pub fn clip_display_width(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    if display_width(s) <= max_cols {
        return s.to_string();
    }
    let target = max_cols.saturating_sub(1);
    let mut out = String::new();
    let mut used = 0usize;
    for c in s.chars() {
        let w = display_width_char(c);
        if used + w > target {
            break;
        }
        out.push(c);
        used += w;
    }
    out.push('…');
    out
}

/// Wraps a plain-text line to strictly fit within `max_cols` terminal display columns.
pub fn wrap_plain_display_width(line: &str, max_cols: usize) -> Vec<String> {
    let budget = max_cols.max(8);
    if line.is_empty() {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for c in line.chars() {
        let cw = display_width_char(c);
        if cur_w + cw > budget && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(c);
        cur_w += cw;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Renders the status bar fit strictly within `max_cols` so narrow terminals never wrap onto row 2.
pub fn render_status_bar_for_width(
    snap: &StatusBarSnapshot,
    max_cols: usize,
    compact: bool,
) -> String {
    let conn = if snap.connected { "LIVE" } else { "OFFLINE" };
    let state = if snap.state_label.is_empty() {
        "IDLE"
    } else {
        &snap.state_label
    };
    let raw = if compact {
        let tps = snap
            .tok_per_sec
            .map(|v| format!("{v:.1}t/s"))
            .unwrap_or_else(|| "—".to_string());
        format!("SPARK // FORGE │ {conn} │ {state} │ {} │ {tps}", snap.model)
    } else {
        render_status_bar(snap)
    };
    let budget = max_cols.saturating_sub(2).max(12);
    clip_display_width(&raw, budget)
}

static ACTIVE_VIEWPORT: std::sync::Mutex<Option<std::sync::Arc<std::sync::Mutex<TerminalViewport>>>> =
    std::sync::Mutex::new(None);

/// Registers the active alt-screen viewport so diagnostics never stomp over status bars.
pub fn register_active_viewport(vp: std::sync::Arc<std::sync::Mutex<TerminalViewport>>) {
    if let Ok(mut guard) = ACTIVE_VIEWPORT.lock() {
        *guard = Some(vp);
    }
}

/// Clears the active alt-screen viewport diagnostic sink on exit/restore.
pub fn clear_active_viewport() {
    if let Ok(mut guard) = ACTIVE_VIEWPORT.lock() {
        *guard = None;
    }
}

/// Emits a diagnostic line through `TerminalViewport` while alt-screen mode is active,
/// falling back to stderr (`eprintln!`) otherwise.
pub fn emit_diagnostic(msg: &str) {
    if let Ok(guard) = ACTIVE_VIEWPORT.lock() {
        if let Some(ref vp_arc) = *guard {
            if let Ok(mut vp) = vp_arc.lock() {
                vp.push_block(msg);
                return;
            }
        }
    }
    eprintln!("{msg}");
}

// ============================================================================
// 8. Fixed 3-Zone Terminal Viewport (Header + Scrollable Transcript + Footer)
// ============================================================================

const MAX_VIEWPORT_LINES: usize = 8000;

#[derive(Debug)]
pub struct TerminalViewport {
    is_tty: bool,
    no_color: bool,
    dock_mode: DockMode,
    raw_blocks: Vec<String>,
    wrapped_lines: Vec<String>,
    wrapped_cols: usize,
    scroll_offset: usize,
    transient_event: String,
    session_id: String,
    last_snapshot: StatusBarSnapshot,
}

impl TerminalViewport {
    pub fn new(
        is_tty: bool,
        dock_mode: DockMode,
        session_id: String,
        initial_snapshot: StatusBarSnapshot,
    ) -> Self {
        let (cols, _) = terminal_size();
        Self {
            is_tty,
            no_color: no_color_enabled(),
            dock_mode,
            raw_blocks: Vec::new(),
            wrapped_lines: Vec::new(),
            wrapped_cols: cols.max(20),
            scroll_offset: 0,
            transient_event: "ready · Type /help for commands, PgUp/PgDn to scroll transcript"
                .to_string(),
            session_id,
            last_snapshot: initial_snapshot,
        }
    }

    pub fn is_tty(&self) -> bool {
        self.is_tty
    }

    pub fn dock_mode(&self) -> DockMode {
        self.dock_mode
    }

    pub fn set_dock_mode(&mut self, mode: DockMode) {
        self.dock_mode = mode;
        self.redraw_all();
    }

    pub fn set_session_id(&mut self, session_id: String) {
        self.session_id = session_id;
        self.redraw_bars_only();
    }

    pub fn set_transient_event(&mut self, event: impl Into<String>) {
        self.transient_event = event.into();
        self.redraw_bars_only();
    }

    pub fn scroll_offset(&self) -> usize {
        self.scroll_offset
    }

    pub fn line_count(&self) -> usize {
        self.wrapped_lines.len()
    }

    pub fn clear_visible_transcript(&mut self) {
        self.raw_blocks.clear();
        self.wrapped_lines.clear();
        self.scroll_offset = 0;
        self.transient_event = "transcript cleared (persisted session JSONL retained)".to_string();
        self.redraw_all();
    }

    /// Computes `(mid_top, mid_bot, event_row, input_row, footer_row)` in 1-based ANSI coordinates.
    pub fn row_geometry(
        &self,
        rows: usize,
    ) -> Option<(usize, usize, Option<usize>, usize, Option<usize>)> {
        if !self.is_tty || rows < 8 {
            return None;
        }
        match self.dock_mode {
            DockMode::Fixed => {
                let mid_top = 2;
                let mid_bot = rows.saturating_sub(3).max(2);
                let event_row = Some(rows - 2);
                let input_row = rows - 1;
                let footer_row = Some(rows);
                Some((mid_top, mid_bot, event_row, input_row, footer_row))
            }
            DockMode::Compact => {
                let mid_top = 2;
                let mid_bot = rows.saturating_sub(2).max(2);
                let input_row = rows - 1;
                let footer_row = Some(rows);
                Some((mid_top, mid_bot, None, input_row, footer_row))
            }
            DockMode::Hidden => {
                let mid_top = 1;
                let mid_bot = rows.saturating_sub(1).max(1);
                let input_row = rows;
                Some((mid_top, mid_bot, None, input_row, None))
            }
        }
    }

    pub fn input_row(&self) -> Option<usize> {
        let (_, rows) = terminal_size();
        self.row_geometry(rows)
            .map(|(_, _, _, input_row, _)| input_row)
    }

    pub fn push_block(&mut self, text: &str) {
        let clean = if self.no_color {
            strip_ansi_codes(text)
        } else {
            text.to_string()
        };
        if !self.is_tty {
            println!("{clean}");
            return;
        }
        let (cols, rows) = terminal_size();
        if self.row_geometry(rows).is_none() {
            println!("{clean}");
            return;
        }
        if cols.max(20) != self.wrapped_cols {
            self.rewrap_for_width(cols.max(20));
        }
        for line in clean.split('\n') {
            let line_clean = line.trim_end_matches('\r');
            self.raw_blocks.push(line_clean.to_string());
            wrap_ansi_line(
                line_clean,
                self.wrapped_cols.saturating_sub(1).max(16),
                &mut self.wrapped_lines,
            );
        }
        if self.raw_blocks.len() > MAX_VIEWPORT_LINES {
            let excess = self.raw_blocks.len() - MAX_VIEWPORT_LINES;
            self.raw_blocks.drain(0..excess);
        }
        if self.wrapped_lines.len() > MAX_VIEWPORT_LINES {
            let excess = self.wrapped_lines.len() - MAX_VIEWPORT_LINES;
            self.wrapped_lines.drain(0..excess);
        }
        self.scroll_offset = 0;
        self.redraw_all();
    }

    pub fn scroll_up(&mut self, delta: usize) {
        let (_, rows) = terminal_size();
        let vis_height = self
            .row_geometry(rows)
            .map(|(t, b, _, _, _)| b.saturating_sub(t) + 1)
            .unwrap_or(10);
        let max_scroll = self.wrapped_lines.len().saturating_sub(vis_height);
        self.scroll_offset = (self.scroll_offset + delta).min(max_scroll);
        self.redraw_all();
    }

    pub fn scroll_down(&mut self, delta: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(delta);
        self.redraw_all();
    }

    pub fn handle_resize(&mut self) {
        let (cols, _) = terminal_size();
        self.rewrap_for_width(cols.max(20));
        self.redraw_all();
    }

    pub fn update_snapshot(&mut self, snap: StatusBarSnapshot) {
        self.last_snapshot = snap;
        self.redraw_bars_only();
    }

    pub fn snapshot(&self) -> &StatusBarSnapshot {
        &self.last_snapshot
    }

    fn rewrap_for_width(&mut self, width: usize) {
        self.wrapped_cols = width;
        self.wrapped_lines.clear();
        let wrap_at = width.saturating_sub(1).max(16);
        for raw in &self.raw_blocks {
            wrap_ansi_line(raw, wrap_at, &mut self.wrapped_lines);
        }
        if self.wrapped_lines.len() > MAX_VIEWPORT_LINES {
            let excess = self.wrapped_lines.len() - MAX_VIEWPORT_LINES;
            self.wrapped_lines.drain(0..excess);
        }
    }

    pub fn render_footer_text(&self, max_cols: usize, compact: bool) -> String {
        let state = if self.last_snapshot.state_label.is_empty() {
            "IDLE"
        } else {
            &self.last_snapshot.state_label
        };
        let busy = state.starts_with("LOCKED") || state.starts_with("INTERRUPTING");
        let raw = if busy {
            format!("STATE: {state} │ Active job running │ Press Ctrl-C to cancel generation")
        } else if compact {
            format!("STATE: {state} │ Ctrl-C cancel · PgUp/PgDn scroll · /dock")
        } else if self.scroll_offset > 0 {
            format!(
                "STATE: {state} │ ↑ scrolled +{} lines (PgDn return) │ {} │ /export · /dock",
                self.scroll_offset, self.session_id
            )
        } else {
            format!(
                "STATE: {state} │ {} │ Ctrl-C cancel · Up/Down history · PgUp/PgDn scroll · /dock",
                self.session_id
            )
        };
        clip_plain_to_width(&raw, max_cols.saturating_sub(2).max(12))
    }

    pub fn redraw_bars_only(&self) {
        use std::io::Write as _;
        if !self.is_tty {
            return;
        }
        let (cols, rows) = terminal_size();
        let Some((mid_top, mid_bot, event_row, _input_row, footer_row)) = self.row_geometry(rows)
        else {
            return;
        };
        let mut out = std::io::stdout().lock();
        let _ = write!(out, "\x1b7");
        self.paint_bars_locked(&mut out, cols, mid_top, mid_bot, event_row, footer_row);
        let _ = write!(out, "\x1b8");
        let _ = out.flush();
    }

    pub fn redraw_all(&self) {
        use std::io::Write as _;
        if !self.is_tty {
            return;
        }
        let (cols, rows) = terminal_size();
        let Some((mid_top, mid_bot, event_row, input_row, footer_row)) = self.row_geometry(rows)
        else {
            return;
        };
        let vis_height = mid_bot.saturating_sub(mid_top) + 1;
        let total = self.wrapped_lines.len();
        let end_idx = total.saturating_sub(self.scroll_offset);
        let start_idx = end_idx.saturating_sub(vis_height);
        let slice = &self.wrapped_lines[start_idx..end_idx];

        let mut out = std::io::stdout().lock();
        let _ = write!(out, "\x1b7\x1b[r");

        for i in 0..vis_height {
            let row = mid_top + i;
            let text = slice.get(i).map(String::as_str).unwrap_or("");
            let _ = write!(out, "\x1b[{row};1H\x1b[0m{text}\x1b[0m\x1b[K");
        }

        let state = &self.last_snapshot.state_label;
        if state.starts_with("LOCKED") || state.starts_with("INTERRUPTING") {
            let indicator = clip_plain_to_width(
                &format!("  ⚡ spark [{state}] › working… (Ctrl-C to cancel)"),
                cols.saturating_sub(1),
            );
            if self.no_color {
                let _ = write!(out, "\x1b[{input_row};1H{indicator}\x1b[K");
            } else {
                let _ = write!(
                    out,
                    "\x1b[{input_row};1H\x1b[38;5;214m{indicator}\x1b[0m\x1b[K"
                );
            }
        }

        self.paint_bars_locked(&mut out, cols, mid_top, mid_bot, event_row, footer_row);
        let _ = write!(out, "\x1b8");
        let _ = out.flush();
    }

    fn paint_bars_locked(
        &self,
        out: &mut std::io::StdoutLock<'_>,
        cols: usize,
        mid_top: usize,
        mid_bot: usize,
        event_row: Option<usize>,
        footer_row: Option<usize>,
    ) {
        use std::io::Write as _;
        if self.dock_mode != DockMode::Hidden {
            let compact = self.dock_mode == DockMode::Compact;
            let header = render_status_bar_for_width(&self.last_snapshot, cols, compact);
            let _ = write!(out, "\x1b[1;1H");
            if self.no_color {
                let _ = write!(out, "[{header}]\x1b[K");
            } else {
                let bg = self.last_snapshot.tone().ansi_bg();
                let _ = write!(out, "{bg}\x1b[1m {header} \x1b[0m\x1b[K");
            }
        }
        if let Some(erow) = event_row {
            let ev_label = if self.scroll_offset > 0 {
                format!(
                    "── ↑ transcript scrolled +{} lines (PgDn / Shift+Down to return) ──",
                    self.scroll_offset
                )
            } else {
                format!("── {} ──", self.transient_event)
            };
            let clipped = clip_plain_to_width(&ev_label, cols.saturating_sub(1));
            if self.no_color {
                let _ = write!(out, "\x1b[{erow};1H{clipped}\x1b[K");
            } else {
                let _ = write!(out, "\x1b[{erow};1H\x1b[38;5;242m{clipped}\x1b[0m\x1b[K");
            }
        }
        if let Some(frow) = footer_row {
            let compact = self.dock_mode == DockMode::Compact;
            let footer = self.render_footer_text(cols, compact);
            let _ = write!(out, "\x1b[{frow};1H");
            if self.no_color {
                let _ = write!(out, " {footer} \x1b[K");
            } else {
                let _ = write!(out, "\x1b[48;5;236m\x1b[38;5;252m {footer} \x1b[0m\x1b[K");
            }
        }
        let _ = write!(out, "\x1b[{mid_top};{mid_bot}r");
    }
}

fn clip_plain_to_width(s: &str, max_cols: usize) -> String {
    let budget = max_cols.max(8);
    if s.chars().count() <= budget {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(budget.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub fn strip_ansi_codes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_esc = false;
    for ch in s.chars() {
        if in_esc {
            if ('@'..='~').contains(&ch) {
                in_esc = false;
            }
        } else if ch == '\x1b' {
            in_esc = true;
        } else {
            out.push(ch);
        }
    }
    out
}

fn wrap_ansi_line(line: &str, max_width: usize, out: &mut Vec<String>) {
    if line.is_empty() {
        out.push(String::new());
        return;
    }
    let mut cur = String::new();
    let mut vis = 0usize;
    let mut in_esc = false;
    let mut active_ansi = String::new();
    let mut cur_esc = String::new();

    for ch in line.chars() {
        if in_esc {
            cur.push(ch);
            cur_esc.push(ch);
            if ('@'..='~').contains(&ch) {
                in_esc = false;
                if cur_esc == "[0m" || cur_esc == "[m" {
                    active_ansi.clear();
                } else {
                    active_ansi.push('\x1b');
                    active_ansi.push_str(&cur_esc);
                }
                cur_esc.clear();
            }
        } else if ch == '\x1b' {
            in_esc = true;
            cur.push(ch);
            cur_esc.clear();
        } else {
            if vis >= max_width {
                if !active_ansi.is_empty() {
                    cur.push_str("\x1b[0m");
                }
                out.push(cur);
                cur = active_ansi.clone();
                vis = 0;
            }
            cur.push(ch);
            vis += 1;
        }
    }
    out.push(cur);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn test_evr_unavailable_friendly_message() {
        let mut cfg = crate::evr_engine::EvrUniversalConfig::default();
        cfg.base_url = "http://127.0.0.1:1".to_string();
        let outcome = crate::evr_engine::EvrUniversalEngine::check_readiness(&cfg);
        assert_eq!(
            outcome,
            ReadinessOutcome::Unavailable {
                endpoint: "http://127.0.0.1:1".to_string()
            }
        );
        let msg = render_evr_unavailable(&cfg.base_url);
        assert!(msg.contains("EVR-Universe is not reachable."));
        assert!(msg.contains("Expected endpoint:"));
        assert!(msg.contains("Try:\n  universal"));
        assert!(!msg.contains("ureq::"));
    }

    #[test]
    fn test_evr_becomes_ready_on_retry() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = hits.clone();

        listener.set_nonblocking(true).expect("nonblocking");
        let server = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            let mut handled = 0usize;
            while handled < 3 && std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
                        let mut buf = [0u8; 1024];
                        let n = s.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let attempt = hits_bg.fetch_add(1, Ordering::SeqCst);
                        handled += 1;
                        if attempt == 0 {
                            let _ = s.write_all(
                                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n",
                            );
                        } else if req.starts_with("GET /health") {
                            let body = r#"{"status":"ok"}"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = s.write_all(resp.as_bytes());
                        } else {
                            let body = r#"{"data":[{"id":"EVR-LUNI","owned_by":"evr-native"}]}"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = s.write_all(resp.as_bytes());
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let mut cfg = crate::evr_engine::EvrUniversalConfig::default();
        cfg.base_url = format!("http://{addr}");
        let outcome = crate::evr_engine::EvrUniversalEngine::wait_for_readiness(
            &cfg,
            3,
            Duration::from_millis(20),
        );
        let _ = server.join();
        assert_eq!(
            outcome,
            ReadinessOutcome::Ready {
                model_count: 1,
                auth_ok: true
            }
        );
    }

    #[test]
    fn test_deterministic_slash_commands_and_invalid_command() {
        assert_eq!(parse_operator_command("/help"), Some(SparkCommand::Help));
        assert_eq!(
            parse_operator_command("/models"),
            Some(SparkCommand::Models)
        );
        assert_eq!(
            parse_operator_command("/model evr-qwen"),
            Some(SparkCommand::Model("evr-qwen".into()))
        );
        assert_eq!(
            parse_operator_command("/status"),
            Some(SparkCommand::Status)
        );
        assert_eq!(
            parse_operator_command("/health"),
            Some(SparkCommand::Health)
        );
        assert_eq!(parse_operator_command("/trace"), Some(SparkCommand::Trace));
        assert_eq!(parse_operator_command("/usage"), Some(SparkCommand::Usage));
        assert_eq!(
            parse_operator_command("/config"),
            Some(SparkCommand::Config)
        );
        assert_eq!(parse_operator_command("/clear"), Some(SparkCommand::Clear));
        assert_eq!(parse_operator_command("/reset"), Some(SparkCommand::Clear));
        assert_eq!(
            parse_operator_command("/cancel"),
            Some(SparkCommand::Cancel)
        );
        assert_eq!(parse_operator_command("/dock"), Some(SparkCommand::Dock));
        assert_eq!(parse_operator_command("/debug"), Some(SparkCommand::Debug));
        assert_eq!(parse_operator_command("/quit"), Some(SparkCommand::Quit));
        assert_eq!(
            parse_operator_command("claw monitor"),
            Some(SparkCommand::Status)
        );
        assert_eq!(
            parse_operator_command("/nonexistent"),
            Some(SparkCommand::Unknown("/nonexistent".into()))
        );
        assert_eq!(parse_operator_command("Hello Spark"), None);
    }

    #[test]
    fn test_safe_model_switch_never_silently_falls_back() {
        let models = vec![
            EvrModelEntry {
                id: "gguf/gemma-3-12b".into(),
                owned_by: "gguf-native".into(),
                capabilities: Some(ModelCapabilitiesInfo {
                    native_backend: "libllama".into(),
                    fallback_backend: "gguf_provider.py".into(),
                    ..Default::default()
                }),
                compatibility: Some(ModelCompatibilityInfo {
                    compatible: true,
                    unsupported: false,
                    fallback_available: true,
                    reason: "native single-file text GGUF supported".into(),
                    ..Default::default()
                }),
            },
            EvrModelEntry {
                id: "mlx/evr-qwen".into(),
                owned_by: "mlx-fallback".into(),
                capabilities: Some(ModelCapabilitiesInfo {
                    fallback_backend: "mlx_provider.py".into(),
                    ..Default::default()
                }),
                compatibility: Some(ModelCompatibilityInfo {
                    compatible: false,
                    unsupported: true,
                    fallback_available: true,
                    reason: "native MLX inference is not enabled yet".into(),
                    ..Default::default()
                }),
            },
        ];

        let ok = evaluate_model_switch("gguf/gemma-3-12b", &models);
        assert!(matches!(ok, ModelSwitchDecision::Ready { .. }));
        let ok_msg = render_model_switch_decision(&ok);
        assert!(ok_msg.contains("Checking model compatibility..."));
        assert!(ok_msg.contains("Model ready."));

        let unavail = evaluate_model_switch("mlx/evr-qwen", &models);
        assert_eq!(
            unavail,
            ModelSwitchDecision::Unavailable {
                model_id: "mlx/evr-qwen".into(),
                reason: "native MLX inference is not enabled yet".into(),
                fallback_backend: Some("mlx_provider.py".into()),
            }
        );
        let unavail_msg = render_model_switch_decision(&unavail);
        assert!(unavail_msg.contains("Model unavailable:"));
        assert!(unavail_msg.contains("mlx_provider.py"));

        let missing = evaluate_model_switch("does-not-exist", &models);
        assert!(matches!(missing, ModelSwitchDecision::Unavailable { .. }));
    }

    #[test]
    fn test_duplicate_submission_cancellation_and_idle_recovery() {
        let mut ctrl = InteractionController::new();
        assert_eq!(ctrl.state(), &SessionState::Idle);

        let (job1, cancel1) = ctrl.try_begin_job().expect("start job 1");
        assert_eq!(job1, "job-1");
        assert_eq!(ctrl.state().label(), "LOCKED · job-1");

        // Duplicate submission while locked must be rejected.
        let dup = ctrl.try_begin_job();
        assert!(dup.is_err());

        // Cancellation transitions LOCKED -> INTERRUPTING and flips AtomicBool.
        assert!(!cancel1.load(Ordering::SeqCst));
        let cancelled_id = ctrl.request_cancel().expect("cancel active job");
        assert_eq!(cancelled_id, "job-1");
        assert!(cancel1.load(Ordering::SeqCst));
        assert_eq!(ctrl.state().label(), "INTERRUPTING · job-1");

        // Return to IDLE after failure/cancellation.
        ctrl.mark_failed(&job1, "cancelled");
        assert_eq!(ctrl.state().label(), "FAILED · job-1");
        ctrl.return_to_idle();
        assert_eq!(ctrl.state(), &SessionState::Idle);

        // Next job succeeds and returns cleanly to IDLE.
        let (job2, _) = ctrl.try_begin_job().expect("start job 2");
        ctrl.mark_done(&job2);
        assert_eq!(ctrl.state().label(), "DONE · job-2");
        ctrl.return_to_idle();
        assert_eq!(ctrl.state(), &SessionState::Idle);
    }

    #[test]
    fn test_tool_denial_and_execution_rendering() {
        let args = serde_json::json!({"path": "../secret.env"});
        let denied = render_tool_denied("read_file", &args, "path outside approved workspace");
        assert!(denied.contains("Tool request denied"));
        assert!(denied.contains("read_file"));
        assert!(denied.contains("path outside approved workspace"));

        let ok_args = serde_json::json!({"path": "src/main.rs"});
        let exec = render_tool_execution("read_file", &ok_args, "allowed", "214 lines read");
        assert!(exec.contains("Tool request"));
        assert!(exec.contains("src/main.rs"));
        assert!(exec.contains("Policy\n  allowed"));
        assert!(exec.contains("214 lines read"));
    }

    #[test]
    fn test_clean_final_answer_and_debug_mode_rendering() {
        let raw_json =
            r#"{"action": "final_answer", "payload": "Hello! How can I help you today?"}"#;
        let normal = render_final_answer(raw_json, "67bb6cfb11223344", false);
        assert_eq!(normal, "Hello! How can I help you today?");
        assert!(!normal.contains("final_answer"));
        assert!(!normal.contains('{'));

        let debug = render_final_answer(raw_json, "67bb6cfb11223344", true);
        assert!(debug.contains("Hello! How can I help you today?"));
        assert!(debug.contains("Action: final_answer"));
        assert!(debug.contains("Trace: 67bb6cfb"));
    }

    #[test]
    fn test_status_bar_stable_layout_and_em_dash_placeholders() {
        let snap =
            StatusBarSnapshot::from_numops("EVR-LUNI", "67bb6cfb00112233", "IDLE", None, false);
        assert_eq!(snap.tone(), BarTone::Error);
        let bar = render_status_bar(&snap);
        assert!(bar.contains("SPARK // FORGE"));
        assert!(bar.contains("EVR-LUNI"));
        assert!(bar.contains("TTFT —"));
        assert!(bar.contains("RAM —"));
        assert!(bar.contains("trace 67bb6cfb"));
        assert!(!bar.contains("0.0 tok/s"));

        let live = serde_json::json!({
            "inference": {"tokens_per_sec": 8.0, "avg_ttft_ms": 1820.0, "avg_itl_ms": 14.5},
            "hardware": {"ram_percent": 68.0, "power_draw_watts": 28.0}
        });
        let snap_live = StatusBarSnapshot::from_numops(
            "EVR-LUNI",
            "67bb6cfb00112233",
            "LOCKED · job-1",
            Some(&live),
            true,
        );
        assert_eq!(snap_live.tone(), BarTone::Generating);
        let bar_live = render_status_bar(&snap_live);
        assert!(bar_live.contains("8.0 tok/s"));
        assert!(bar_live.contains("TTFT 1.82s"));
        assert!(bar_live.contains("ITL 14.5ms"));
        assert!(bar_live.contains("RAM 68%"));
        assert!(bar_live.contains("28W"));
    }

    #[test]
    fn test_new_operator_commands_dock_mode_and_default_model_resolution() {
        assert_eq!(
            parse_operator_command("/history"),
            Some(SparkCommand::History)
        );
        assert_eq!(
            parse_operator_command("/history clear"),
            Some(SparkCommand::HistoryClear)
        );
        assert_eq!(
            parse_operator_command("/session"),
            Some(SparkCommand::Session(String::new()))
        );
        assert_eq!(
            parse_operator_command("/sessions"),
            Some(SparkCommand::Sessions)
        );
        assert_eq!(
            parse_operator_command("/export markdown notes"),
            Some(SparkCommand::Export("markdown notes".into()))
        );
        assert_eq!(
            parse_operator_command("/search rust termios"),
            Some(SparkCommand::Search("rust termios".into()))
        );
        assert_eq!(
            parse_operator_command("/analyze src/main.rs"),
            Some(SparkCommand::Analyze("src/main.rs".into()))
        );
        assert_eq!(
            parse_operator_command("/tools list"),
            Some(SparkCommand::Tools("list".into()))
        );
        assert_eq!(
            parse_operator_command("/capabilities"),
            Some(SparkCommand::Capabilities)
        );
        assert_eq!(
            parse_operator_command("/vault-analyze status ."),
            Some(SparkCommand::VaultAnalyze("status .".into()))
        );
        assert_eq!(
            parse_operator_command("/router list"),
            Some(SparkCommand::Router("list".into()))
        );
        assert_eq!(
            parse_operator_command("/skills"),
            Some(SparkCommand::Skills(String::new()))
        );
        assert_eq!(
            parse_operator_command("/define serendipity"),
            Some(SparkCommand::Reference {
                cmd: "define".into(),
                query: "serendipity".into()
            })
        );
        assert_eq!(
            parse_operator_command("/webster serendipity"),
            Some(SparkCommand::Reference {
                cmd: "webster".into(),
                query: "serendipity".into()
            })
        );

        assert_eq!(DockMode::Fixed.next(), DockMode::Compact);
        assert_eq!(DockMode::Compact.next(), DockMode::Hidden);
        assert_eq!(DockMode::Hidden.next(), DockMode::Fixed);

        let snap =
            StatusBarSnapshot::from_numops("mlx/evr-qwen", "0123456789abcdef", "IDLE", None, true);
        let narrow = render_status_bar_for_width(&snap, 32, false);
        assert!(narrow.chars().count() <= 30);
        assert!(narrow.ends_with('…'));

        assert_eq!(
            crate::evr_engine::resolve_default_model(None, Some("1")),
            "mlx/evr-qwen"
        );
        assert_eq!(
            crate::evr_engine::resolve_default_model(None, Some("0")),
            "EVR-LUNI"
        );
        assert_eq!(
            crate::evr_engine::resolve_default_model(None, None),
            "EVR-LUNI"
        );
        assert_eq!(
            crate::evr_engine::resolve_default_model(Some("gguf/gemma-3-12b"), Some("1")),
            "gguf/gemma-3-12b"
        );
        let alt_a = format!("{}://{}", "http", "127.0.0.1:9090");
        let alt_b = format!("{}://{}", "http", "127.0.0.1:8081");
        assert_eq!(
            crate::evr_engine::resolve_default_base_url(None, Some(&alt_a)),
            alt_a
        );
        assert_eq!(
            crate::evr_engine::resolve_default_base_url(Some(&alt_b), Some(&alt_a)),
            alt_b
        );
    }

    #[test]
    fn test_fixed_viewport_geometry_scrolling_auth_rejection_and_native_selection() {
        let snap =
            StatusBarSnapshot::from_numops("mlx/evr-qwen", "715d680d00112233", "IDLE", None, true);
        // Non-TTY viewport renders cleanly without emitting raw cursor escape corruption
        let mut vp = TerminalViewport::new(
            false,
            DockMode::Fixed,
            "session-2026-12-23-715d680d".into(),
            snap.clone(),
        );
        assert_eq!(vp.input_row(), None);
        let footer_idle = vp.render_footer_text(80, false);
        assert!(footer_idle.contains("STATE: IDLE"));

        // State update to LOCKED updates footer cancellation hint and header tone
        let mut busy_snap = snap;
        busy_snap.state_label = "LOCKED · job-1".into();
        vp.update_snapshot(busy_snap);
        assert_eq!(vp.snapshot().tone(), BarTone::Generating);
        let footer_busy = vp.render_footer_text(80, false);
        assert!(footer_busy.contains("Ctrl-C to cancel"));

        // TTY geometry checks across Fixed, Compact, and Hidden dock modes
        let mut tty_vp = TerminalViewport::new(
            true,
            DockMode::Fixed,
            "session-2026-12-23-715d680d".into(),
            StatusBarSnapshot::default(),
        );
        assert_eq!(
            tty_vp.row_geometry(24),
            Some((2, 21, Some(22), 23, Some(24)))
        );
        tty_vp.dock_mode = DockMode::Compact;
        assert_eq!(tty_vp.row_geometry(24), Some((2, 22, None, 23, Some(24))));
        tty_vp.dock_mode = DockMode::Hidden;
        assert_eq!(tty_vp.row_geometry(24), Some((1, 23, None, 24, None)));

        // Missing/rejected auth token returns AuthError on HTTP 401
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).expect("nonblocking");
        let server = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            let mut handled = 0usize;
            while handled < 2 && std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
                        let mut buf = [0u8; 1024];
                        let n = s.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        handled += 1;
                        if req.starts_with("GET /health") {
                            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
                        } else {
                            let _ = s.write_all(
                                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n",
                            );
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        let mut cfg = crate::evr_engine::EvrUniversalConfig::default();
        cfg.base_url = format!("http://{addr}");
        cfg.auth_token = None;
        let auth_outcome = crate::evr_engine::EvrUniversalEngine::check_readiness(&cfg);
        let _ = server.join();
        assert_eq!(
            auth_outcome,
            ReadinessOutcome::AuthError {
                endpoint: format!("http://{addr}")
            }
        );

        // Native MLX enabled model entry is accepted; wrong model is rejected without silent fallback
        let native_models = vec![EvrModelEntry {
            id: "mlx/evr-qwen".into(),
            owned_by: "evr-native".into(),
            capabilities: None,
            compatibility: Some(ModelCompatibilityInfo {
                compatible: true,
                unsupported: false,
                ..Default::default()
            }),
        }];
        assert!(matches!(
            evaluate_model_switch("mlx/evr-qwen", &native_models),
            ModelSwitchDecision::Ready { .. }
        ));
        assert!(matches!(
            evaluate_model_switch("wrong/nonexistent-model", &native_models),
            ModelSwitchDecision::Unavailable { .. }
        ));
    }
}
