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
        let short_trace = if trace_id.len() >= 8 {
            &trace_id[..8]
        } else {
            trace_id
        };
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
        "write_file" | "edit_file" => "committed".to_string(),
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
    let short_trace = if snap.trace_id.len() >= 8 {
        &snap.trace_id[..8]
    } else if snap.trace_id.is_empty() {
        "—"
    } else {
        &snap.trace_id
    };
    let state = if snap.state_label.is_empty() {
        "IDLE"
    } else {
        &snap.state_label
    };
    format!(
        "SPARK // FORGE │ {state} │ {} │ {tps} │ {ttft} │ {itl} │ {ram} │ {watts} │ trace {short_trace}",
        snap.model
    )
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

        let server = std::thread::spawn(move || {
            for stream in listener.incoming().take(3) {
                let Ok(mut s) = stream else { break };
                let mut buf = [0u8; 1024];
                let n = s.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let attempt = hits_bg.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    // First /health attempt returns 503 to simulate EVR still starting up.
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
}
