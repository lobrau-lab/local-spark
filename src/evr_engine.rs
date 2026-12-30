use crate::sandbox_cmd::generate_trace_id_hex32;
use crate::{GenerationResult, InferenceEngine, SamplingConfig, StopReason};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Configuration for routing all inference and telemetry through EVR-Universe (`evrd`).
#[derive(Debug, Clone)]
pub struct EvrUniversalConfig {
    pub base_url: String,
    pub model: String,
    pub auth_token: Option<String>,
    pub agent_name: String,
    pub owner_scope: String,
    pub session_id: String,
    pub task_id: String,
    pub trace_id: String,
    pub attempt_id: u64,
    pub sequence: Arc<AtomicU64>,
    pub n_ctx: usize,
    pub max_tokens: usize,
    pub timeout_secs: u64,
    pub max_history_chars: usize,
    pub max_history_turns: usize,
}

/// Resolves the active EVR home directory (`EVR_HOME` or `~/.evr`).
/// In test mode (`EVR_ENV=test`), returns `None` unless `EVR_HOME` is explicitly set,
/// preventing tests from reading or writing production `~/.evr/` state.
pub fn resolve_evr_home() -> Option<PathBuf> {
    if let Ok(evr_home) = std::env::var("EVR_HOME") {
        let trimmed = evr_home.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(env) = std::env::var("EVR_ENV") {
        if env.trim().eq_ignore_ascii_case("test") {
            return None;
        }
    }
    let home = std::env::var("HOME").ok()?;
    Some(PathBuf::from(home).join(".evr"))
}

/// Canonical default model id advertised by local `evrd` (`/v1/models`).
pub const DEFAULT_EVR_MODEL: &str = "evr-qwen";

/// Resolves the startup model deterministically:
/// 1. Explicit `EVR_MODEL` always wins (never silently overridden).
/// 2. Otherwise defaults to [`DEFAULT_EVR_MODEL`] (`evr-qwen`).
///
/// `EVR_NATIVE_MLX` still describes the server runtime; it does not change the
/// advertised model id. The historical `mlx/evr-qwen` alias is not a default
/// because local `evrd` does not advertise that name.
pub fn resolve_default_model(evr_model: Option<&str>, _evr_native_mlx: Option<&str>) -> String {
    if let Some(m) = evr_model.map(str::trim).filter(|s| !s.is_empty()) {
        return m.to_string();
    }
    DEFAULT_EVR_MODEL.to_string()
}

/// Resolves the startup EVR endpoint (`EVR_BASE_URL`, then `EVR_URL`, then local default).
pub fn resolve_default_base_url(evr_base_url: Option<&str>, evr_url: Option<&str>) -> String {
    if let Some(u) = evr_base_url.map(str::trim).filter(|s| !s.is_empty()) {
        return u.to_string();
    }
    if let Some(u) = evr_url.map(str::trim).filter(|s| !s.is_empty()) {
        return u.to_string();
    }
    "http://127.0.0.1:8080".to_string()
}

/// Returns `true` only when `base_url` points to a loopback host (`127.0.0.1`, `::1`, `localhost`)
/// or the operator explicitly opted into remote bearer auth with `EVR_ALLOW_REMOTE_AUTH=1`.
pub fn is_safe_auth_endpoint(base_url: &str) -> bool {
    if std::env::var("EVR_ALLOW_REMOTE_AUTH").as_deref() == Ok("1") {
        return true;
    }
    let trimmed = base_url.trim();
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "::1" | "localhost"
    )
}

/// Attaches the bearer token ONLY when the endpoint is loopback or explicitly opted in.
pub fn attach_auth(mut req: ureq::Request, cfg: &EvrUniversalConfig) -> ureq::Request {
    if is_safe_auth_endpoint(&cfg.base_url) {
        if let Some(tok) = &cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
    }
    req
}

/// Neutralizes ChatML boundary delimiters inside untrusted user or tool content so it cannot
/// spoof `<|im_start|>system` or close a role frame prematurely.
pub fn escape_chatml_delimiters(s: &str) -> String {
    s.replace("<|im_start|>", "<｜im_start｜>")
        .replace("<|im_end|>", "<｜im_end｜>")
}

fn load_default_auth_token() -> Option<String> {
    if let Ok(tok) = std::env::var("EVR_AUTH_TOKEN").or_else(|_| std::env::var("EVR_API_KEY")) {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    let path = std::env::var("EVR_AUTH_TOKEN_FILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| resolve_evr_home().map(|h| h.join("auth_token")))?;
    let meta = std::fs::metadata(&path).ok()?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        crate::ui::emit_diagnostic(&format!(
            "[spark] refusing auth_token at {} with insecure permissions {:04o} (must be <= 0600)",
            path.display(),
            mode
        ));
        return None;
    }
    std::fs::read_to_string(&path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

impl Default for EvrUniversalConfig {
    fn default() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let attempt_id = std::env::var("SPARK_ATTEMPT_ID")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let base_url_env = std::env::var("EVR_BASE_URL").ok();
        let url_env = std::env::var("EVR_URL").ok();
        let model_env = std::env::var("EVR_MODEL").ok();
        let native_mlx_env = std::env::var("EVR_NATIVE_MLX").ok();
        Self {
            base_url: resolve_default_base_url(base_url_env.as_deref(), url_env.as_deref()),
            model: resolve_default_model(model_env.as_deref(), native_mlx_env.as_deref()),
            auth_token: load_default_auth_token(),
            agent_name: "local-spark".to_string(),
            owner_scope: "local:tk:ops".to_string(),
            session_id: format!("spark_sess_{now}"),
            task_id: std::env::var("SPARK_TASK_ID")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("spark_task_{now}")),
            trace_id: std::env::var("SPARK_TRACE_ID")
                .ok()
                .filter(|s| {
                    s.len() == 32
                        && s.chars()
                            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                })
                .unwrap_or_else(generate_trace_id_hex32),
            attempt_id,
            sequence: Arc::new(AtomicU64::new(0)),
            n_ctx: 16384,
            max_tokens: 1024,
            timeout_secs: 120,
            max_history_chars: 32_000,
            max_history_turns: 24,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResp {
    choices: Vec<ChatChoice>,
    usage: Option<UsageInfo>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsageInfo {
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
}

/// InferenceEngine backed exclusively by our EVR-Universe Universal Server (`evrd`).
/// Maintains multi-turn conversation state, sends universal correlation headers on every
/// inference call, and publishes tool/task events to `POST /v1/telemetry/events` so evrd
/// learns from every client universally.
pub struct EvrUniversalEngine {
    cfg: EvrUniversalConfig,
    agent: ureq::Agent,
    messages: Vec<ChatMessage>,
    n_past: usize,
}

impl EvrUniversalEngine {
    pub fn new(cfg: EvrUniversalConfig) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .build();
        Self {
            cfg,
            agent,
            messages: Vec::new(),
            n_past: 0,
        }
    }

    /// Publishes an operational/tool event to EVR-Universe's universal collector (non-blocking best-effort).
    pub fn publish_event(
        cfg: &EvrUniversalConfig,
        event_type: &str,
        operation: &str,
        status: &str,
        tool_name: Option<&str>,
        latency_ms: f64,
        metadata: Value,
    ) {
        let url = format!("{}/v1/telemetry/events", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::post(&url).timeout(Duration::from_secs(2));
        req = attach_auth(req, cfg);
        let seq = cfg.sequence.fetch_add(1, Ordering::SeqCst);
        let body = json!({
            "schema_version": "uai-1.0",
            "owner_scope": cfg.owner_scope,
            "agent": cfg.agent_name,
            "session_id": cfg.session_id,
            "task_id": cfg.task_id,
            "trace_id": cfg.trace_id,
            "attempt_id": cfg.attempt_id,
            "sequence_id": seq,
            "event_type": event_type,
            "operation": operation,
            "status": status,
            "tool_name": tool_name,
            "latency_ms": latency_ms,
            "metadata": metadata,
        });
        record_local_observation(&body);
        if req.send_json(body.clone()).is_err() {
            // Bounded durable outbox fallback so temporary evrd outages never silently drop events.
            if let Some(evr_home) = resolve_evr_home() {
                let outbox = evr_home.join("telemetry").join("spark_outbox.jsonl");
                if let Some(parent) = outbox.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&outbox)
                {
                    use std::io::Write as _;
                    let _ = writeln!(f, "{}", body);
                }
            }
        }
    }

    /// Performs a prompt-free health probe against an OpenAI-compatible server.
    /// It works with Ollama, oMLX, evrd, and other servers exposing `/v1/models`.
    pub fn probe_server(cfg: &EvrUniversalConfig) -> String {
        let started = std::time::Instant::now();
        let url = format!("{}/v1/models", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(3));
        req = attach_auth(req, cfg);
        let result = match req.call() {
            Ok(resp) => {
                let status = resp.status();
                let models = resp
                    .into_json::<Value>()
                    .ok()
                    .and_then(|v| v.get("data").cloned())
                    .and_then(|v| v.as_array().cloned())
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|v| v.get("id").and_then(Value::as_str))
                            .map(str::to_string)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                format!(
                    "online · HTTP {status} · {}ms · models: {}",
                    started.elapsed().as_millis(),
                    if models.is_empty() {
                        "(none reported)".to_string()
                    } else {
                        models.join(", ")
                    }
                )
            }
            Err(err) => format!("offline · {}ms · {err}", started.elapsed().as_millis()),
        };
        record_local_observation(&json!({
            "schema_version": "spark-observation-v1",
            "kind": "server_probe",
            "base_url": cfg.base_url,
            "model": cfg.model,
            "result": result,
            "timestamp": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
        }));
        result
    }

    /// Builds a UAI-1 outcome payload for POST /v1/telemetry/outcomes.
    /// Preserves `verified = null` when no confined verifier ran (never coerces missing telemetry).
    pub fn build_outcome_payload(
        cfg: &EvrUniversalConfig,
        success: bool,
        verified: Option<bool>,
        verifier: Option<&str>,
    ) -> Value {
        let mut body = json!({
            "schema_version": "uai-1.0",
            "owner_scope": cfg.owner_scope,
            "trace_id": cfg.trace_id,
            "task_id": cfg.task_id,
            "attempt_id": cfg.attempt_id,
            "agent": cfg.agent_name,
            "model": cfg.model,
            "authorized": true,
            "success": success,
            "verified": verified,
        });
        if let Some(v) = verifier {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                body["verifier"] = json!(trimmed);
            }
        }
        body
    }

    /// Publishes an outcome record to evrd's POST /v1/telemetry/outcomes (best-effort)
    /// so evrd's ReliabilityDecomposition (R_task) populates automatically.
    pub fn publish_outcome(
        cfg: &EvrUniversalConfig,
        success: bool,
        verified: Option<bool>,
        verifier: Option<&str>,
    ) {
        let url = format!(
            "{}/v1/telemetry/outcomes",
            cfg.base_url.trim_end_matches('/')
        );
        let mut req = ureq::post(&url).timeout(Duration::from_secs(2));
        req = attach_auth(req, cfg);
        let body = Self::build_outcome_payload(cfg, success, verified, verifier);
        let _ = req.send_json(body);
    }

    /// Queries GET /v1/models from evrd for interactive `/models` inspection.
    pub fn list_models(cfg: &EvrUniversalConfig) -> Result<Vec<String>> {
        let entries = Self::list_model_entries(cfg)?;
        Ok(entries.into_iter().map(|e| e.id).collect())
    }

    /// Queries GET /v1/models with full owned_by, capabilities, and compatibility metadata.
    pub fn list_model_entries(cfg: &EvrUniversalConfig) -> Result<Vec<crate::ui::EvrModelEntry>> {
        let url = format!("{}/v1/models", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(3));
        req = attach_auth(req, cfg);
        let val: Value = req.call()?.into_json()?;
        let mut out = Vec::new();
        if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
            for item in arr {
                if let Ok(entry) = serde_json::from_value::<crate::ui::EvrModelEntry>(item.clone())
                {
                    out.push(entry);
                }
            }
        }
        Ok(out)
    }

    /// Performs a single readiness check against evrd (/health + authenticated /v1/models).
    pub fn check_readiness(cfg: &EvrUniversalConfig) -> crate::ui::ReadinessOutcome {
        let base = cfg.base_url.trim_end_matches('/');
        let health_url = format!("{base}/health");
        if ureq::get(&health_url)
            .timeout(Duration::from_secs(2))
            .call()
            .is_err()
        {
            return crate::ui::ReadinessOutcome::Unavailable {
                endpoint: cfg.base_url.clone(),
            };
        }
        let models_url = format!("{base}/v1/models");
        let mut req = ureq::get(&models_url).timeout(Duration::from_secs(3));
        req = attach_auth(req, cfg);
        match req.call() {
            Ok(resp) => {
                let count = resp
                    .into_json::<Value>()
                    .ok()
                    .and_then(|v| v.get("data").and_then(Value::as_array).map(|a| a.len()))
                    .unwrap_or(0);
                crate::ui::ReadinessOutcome::Ready {
                    model_count: count,
                    auth_ok: true,
                }
            }
            Err(ureq::Error::Status(401 | 403, _)) => crate::ui::ReadinessOutcome::AuthError {
                endpoint: cfg.base_url.clone(),
            },
            Err(_) => crate::ui::ReadinessOutcome::Unavailable {
                endpoint: cfg.base_url.clone(),
            },
        }
    }

    /// Polls EVR-Universe until ready or attempts are exhausted.
    pub fn wait_for_readiness(
        cfg: &EvrUniversalConfig,
        max_attempts: usize,
        delay: Duration,
    ) -> crate::ui::ReadinessOutcome {
        let attempts = max_attempts.max(1);
        for i in 0..attempts {
            let outcome = Self::check_readiness(cfg);
            if matches!(
                outcome,
                crate::ui::ReadinessOutcome::Ready { .. }
                    | crate::ui::ReadinessOutcome::AuthError { .. }
            ) {
                return outcome;
            }
            if i + 1 < attempts {
                std::thread::sleep(delay);
            }
        }
        crate::ui::ReadinessOutcome::Unavailable {
            endpoint: cfg.base_url.clone(),
        }
    }

    /// Returns a clean usage summary from /v1/numops/snapshot (never fabricating zeros).
    pub fn fetch_usage_summary(cfg: &EvrUniversalConfig) -> String {
        let url = format!("{}/v1/numops/snapshot", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(2));
        req = attach_auth(req, cfg);
        let Ok(resp) = req.call() else {
            return format!(
                "Usage\n  status: evrd unreachable ({})\n  tokens: —\n  throughput: —",
                cfg.base_url
            );
        };
        let Ok(val) = resp.into_json::<Value>() else {
            return "Usage\n  status: telemetry unreadable\n  tokens: —".to_string();
        };
        let inf = val.get("inference");
        let in_tok = inf
            .and_then(|i| i.get("total_input_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_string());
        let out_tok = inf
            .and_then(|i| i.get("total_output_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_string());
        let tps = inf
            .and_then(|i| i.get("tokens_per_sec"))
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0)
            .map(|v| format!("{v:.1} tok/s"))
            .unwrap_or_else(|| "—".to_string());
        let ttft = inf
            .and_then(|i| i.get("avg_ttft_ms"))
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0)
            .map(|ms| format!("{ms:.0}ms"))
            .unwrap_or_else(|| "—".to_string());
        let itl = inf
            .and_then(|i| i.get("avg_itl_ms"))
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0)
            .map(|ms| format!("{ms:.1}ms"))
            .unwrap_or_else(|| "—".to_string());
        format!(
            "Usage\n  model: {}\n  input tokens: {in_tok}\n  output tokens: {out_tok}\n  throughput: {tps}\n  avg TTFT: {ttft}\n  avg ITL: {itl}",
            cfg.model
        )
    }

    /// Pulls a compact one-line operational footer from evrd's GET /v1/numops/snapshot.
    pub fn fetch_footer_summary(cfg: &EvrUniversalConfig) -> String {
        let url = format!("{}/v1/numops/snapshot", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(2));
        req = attach_auth(req, cfg);
        let Ok(resp) = req.call() else {
            return format!(
                "{} | evrd: offline | trace={}",
                cfg.model,
                cfg.trace_id.chars().take(8).collect::<String>()
            );
        };
        let Ok(val) = resp.into_json::<Value>() else {
            return format!(
                "{} | evrd: ok | trace={}",
                cfg.model,
                cfg.trace_id.chars().take(8).collect::<String>()
            );
        };
        Self::format_forge_strip(cfg, &val, true)
    }

    /// Formats the stable operator telemetry bar for spark's live pinned rail.
    pub fn format_forge_strip(cfg: &EvrUniversalConfig, val: &Value, connected: bool) -> String {
        let snap = crate::ui::StatusBarSnapshot::from_numops(
            &cfg.model,
            &cfg.trace_id,
            if connected { "IDLE" } else { "OFFLINE" },
            Some(val),
            connected,
        );
        crate::ui::render_status_bar(&snap)
    }

    /// Reads a shared telemetry label safely, falling back to `default_val` if poisoned.
    pub fn read_shared_label(shared: &std::sync::Mutex<String>, default_val: &str) -> String {
        shared
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| default_val.to_string())
    }

    /// Builds a `StatusBarSnapshot` using the latest shared active model and session state labels.
    pub fn build_live_status_snapshot(
        cfg: &EvrUniversalConfig,
        active_model: &std::sync::Mutex<String>,
        state_label: &std::sync::Mutex<String>,
        val: Option<&Value>,
        connected: bool,
    ) -> crate::ui::StatusBarSnapshot {
        let model = Self::read_shared_label(active_model, &cfg.model);
        let state = if connected {
            Self::read_shared_label(state_label, "IDLE")
        } else {
            "OFFLINE".to_string()
        };
        crate::ui::StatusBarSnapshot::from_numops(&model, &cfg.trace_id, &state, val, connected)
    }

    /// Spawns a background auto-connecting SSE telemetry rail updating the fixed `TerminalViewport` header & footer.
    pub fn spawn_forge_telemetry_rail(
        cfg: EvrUniversalConfig,
        stop: Arc<AtomicBool>,
        dock_mode: Arc<AtomicU8>,
        state_label: Arc<std::sync::Mutex<String>>,
        active_model: Arc<std::sync::Mutex<String>>,
        viewport: Option<Arc<std::sync::Mutex<crate::ui::TerminalViewport>>>,
    ) -> std::thread::JoinHandle<()> {
        use std::io::{BufRead, BufReader, Write as _};
        std::thread::Builder::new()
            .name("spark-forge-telemetry".into())
            .spawn(move || {
                let is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 };
                let no_color = crate::ui::no_color_enabled();
                let render = |snap: &crate::ui::StatusBarSnapshot| {
                    if let Some(ref vp) = viewport {
                        if let Ok(mut guard) = vp.lock() {
                            guard.update_snapshot(snap.clone());
                        }
                        return;
                    }
                    if !is_tty {
                        return;
                    }
                    let mode = crate::ui::DockMode::from_u8(dock_mode.load(Ordering::Relaxed));
                    if mode == crate::ui::DockMode::Hidden {
                        return;
                    }
                    let (cols, rows) = crate::ui::terminal_size();
                    let compact = mode == crate::ui::DockMode::Compact;
                    let line = crate::ui::render_status_bar_for_width(snap, cols, compact);
                    let mut out = std::io::stdout().lock();
                    let _ = write!(out, "\x1b7\x1b[2;{rows}r\x1b[1;1H");
                    if no_color {
                        let _ = write!(out, " {line} \x1b[K\x1b8");
                    } else {
                        let bg = snap.tone().ansi_bg();
                        let _ = write!(out, "{bg}\x1b[1m {line} \x1b[0m\x1b[K\x1b8");
                    }
                    let _ = out.flush();
                };

                while !stop.load(Ordering::Relaxed) {
                    let stream_url = format!(
                        "{}/v1/numops/stream?interval_ms=1500",
                        cfg.base_url.trim_end_matches('/')
                    );
                    let mut req = ureq::get(&stream_url)
                        .set("Accept", "text/event-stream")
                        .timeout(Duration::from_secs(6));
                    req = attach_auth(req, &cfg);
                    match req.call() {
                        Ok(resp) => {
                            let reader = BufReader::new(resp.into_reader());
                            for raw in reader.lines() {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                let Ok(line) = raw else { break };
                                let trimmed = line.trim();
                                if let Some(payload) = trimmed.strip_prefix("data:") {
                                    if let Ok(val) = serde_json::from_str::<Value>(payload.trim()) {
                                        let snap = Self::build_live_status_snapshot(
                                            &cfg,
                                            &active_model,
                                            &state_label,
                                            Some(&val),
                                            true,
                                        );
                                        render(&snap);
                                    }
                                }
                            }
                            for _ in 0..15 {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(100));
                            }
                        }
                        Err(_) => {
                            let snap_url = format!(
                                "{}/v1/numops/snapshot",
                                cfg.base_url.trim_end_matches('/')
                            );
                            let mut sreq = ureq::get(&snap_url).timeout(Duration::from_secs(2));
                            sreq = attach_auth(sreq, &cfg);
                            if let Ok(resp) = sreq.call() {
                                if let Ok(val) = resp.into_json::<Value>() {
                                    let snap = Self::build_live_status_snapshot(
                                        &cfg,
                                        &active_model,
                                        &state_label,
                                        Some(&val),
                                        true,
                                    );
                                    render(&snap);
                                }
                            } else {
                                let snap = Self::build_live_status_snapshot(
                                    &cfg,
                                    &active_model,
                                    &state_label,
                                    None,
                                    false,
                                );
                                render(&snap);
                            }
                            for _ in 0..20 {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(100));
                            }
                        }
                    }
                }
            })
            .expect("spawn spark-forge-telemetry thread")
    }

    /// Parses `<|im_start|>role\ncontent<|im_end|>` segments from the session delta into OpenAI messages.
    pub fn append_delta_messages(&mut self, delta: &str) {
        let mut rest = delta;
        let mut parsed_any = false;
        while let Some(start_idx) = rest.find("<|im_start|>") {
            let after_tag = &rest[start_idx + "<|im_start|>".len()..];
            let Some(nl_idx) = after_tag.find('\n') else {
                break;
            };
            let role = after_tag[..nl_idx].trim();
            let content_start = &after_tag[nl_idx + 1..];
            if let Some(end_idx) = content_start.find("<|im_end|>") {
                let content = content_start[..end_idx].trim();
                if !content.is_empty() {
                    let mapped_role = match role {
                        "system" | "user" | "assistant" | "tool" => role,
                        _ => "user",
                    };
                    let mut message_content = content.to_string();
                    let mut tool_call_id = None;
                    let mut name = None;
                    if mapped_role == "tool" {
                        if let Ok(envelope) = serde_json::from_str::<Value>(content) {
                            if let Some(value) = envelope.get("content").and_then(Value::as_str) {
                                message_content = value.to_string();
                            }
                            tool_call_id = envelope
                                .get("tool_call_id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            name = envelope
                                .get("name")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                        }
                    }
                    self.messages.push(ChatMessage {
                        role: mapped_role.to_string(),
                        content: Some(message_content),
                        tool_calls: None,
                        tool_call_id,
                        name,
                    });
                    parsed_any = true;
                }
                rest = &content_start[end_idx + "<|im_end|>".len()..];
            } else {
                break;
            }
        }
        if !parsed_any && !delta.trim().is_empty() {
            self.messages.push(ChatMessage {
                role: "user".to_string(),
                content: Some(delta.trim().to_string()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
        self.enforce_history_bounds();
    }

    /// Maintains a bounded sliding turn history while keeping the leading system/L0 prefix
    /// at index 0 byte-identical so `evrd` KV cache stays warm across REPL turns.
    pub fn enforce_history_bounds(&mut self) {
        let has_system_prefix = self
            .messages
            .first()
            .map(|m| m.role == "system")
            .unwrap_or(false);
        let evict_idx = if has_system_prefix { 1 } else { 0 };
        let min_len = evict_idx + 1; // Always preserve system prefix + latest message.
        let max_messages = self.cfg.max_history_turns.saturating_add(evict_idx);

        let mut total_chars: usize = self
            .messages
            .iter()
            .map(|m| m.content.as_deref().map_or(0, str::len))
            .sum();

        while self.messages.len() > min_len
            && (self.messages.len() > max_messages || total_chars > self.cfg.max_history_chars)
        {
            let removed = self.messages.remove(evict_idx);
            total_chars =
                total_chars.saturating_sub(removed.content.as_deref().map_or(0, str::len));
        }
    }

    /// Returns `(role, content)` pairs currently retained in the engine's sliding turn history.
    pub fn history_snapshot(&self) -> Vec<(String, String)> {
        self.messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone().unwrap_or_default()))
            .collect()
    }

    /// Returns normalized messages, including tool-call metadata, for protocol inspection/tests.
    pub fn history_messages_snapshot(&self) -> Vec<Value> {
        self.messages
            .iter()
            .filter_map(|message| serde_json::to_value(message).ok())
            .collect()
    }
}

fn record_local_observation(value: &Value) {
    if std::env::var("SPARK_OBSERVE").as_deref() != Ok("1") {
        return;
    }
    let path = std::env::var_os("SPARK_OBSERVE_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".spark/observations.jsonl"));
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::metadata(&path)
        .map(|m| m.len() > 256 * 1024)
        .unwrap_or(false)
    {
        let backup = path.with_extension("jsonl.1");
        let _ = std::fs::rename(&path, backup);
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        use std::io::Write as _;
        let _ = writeln!(file, "{value}");
    }
}

impl InferenceEngine for EvrUniversalEngine {
    fn init(&mut self) -> Result<()> {
        let url = format!("{}/v1/models", self.cfg.base_url.trim_end_matches('/'));
        let mut req = self.agent.get(&url);
        req = attach_auth(req, &self.cfg);
        req.call()
            .map_err(|e| anyhow!("EVR-Universe server unreachable at {url}: {e}"))?;
        Ok(())
    }

    fn step_generate(
        &mut self,
        user_side_delta: &str,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
    ) -> Result<GenerationResult> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                text: String::new(),
                stop_reason: StopReason::Cancelled,
                prompt_tokens: 0,
                generated_tokens: 0,
            });
        }

        let prev_msg_len = self.messages.len();
        self.append_delta_messages(user_side_delta);

        let url = format!(
            "{}/v1/chat/completions",
            self.cfg.base_url.trim_end_matches('/')
        );
        let mut req = self
            .agent
            .post(&url)
            .set("X-EVR-Agent", &self.cfg.agent_name)
            .set("X-StarNet-Agent", &self.cfg.agent_name)
            .set("X-EVR-Session", &self.cfg.session_id)
            .set("X-EVR-Task", &self.cfg.task_id)
            .set("X-EVR-Trace", &self.cfg.trace_id);
        req = attach_auth(req, &self.cfg);

        let payload = json!({
            "model": self.cfg.model,
            "messages": self.messages,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "repetition_penalty": sampling.repeat_penalty,
            "max_tokens": self.cfg.max_tokens,
            "stream": true,
        });

        let resp = req
            .set("Accept", "text/event-stream")
            .send_json(payload)
            .map_err(|e| anyhow!("EVR-Universe /v1/chat/completions error: {e}"))?;

        let content_type = resp.content_type().to_ascii_lowercase();
        let mut content_text = String::new();
        let mut tool_call_fragments: std::collections::BTreeMap<u64, (String, String)> =
            std::collections::BTreeMap::new();
        let mut finish_reason: Option<String> = None;
        let mut server_prompt_tokens: Option<usize> = None;
        let mut server_completion_tokens: Option<usize> = None;
        let mut streamed_delta_chunks = 0usize;
        let mut schema_aborted = false;

        if content_type.contains("text/event-stream") {
            use std::io::{BufRead, BufReader, Write as _};
            let stream_live = unsafe { libc::isatty(libc::STDERR_FILENO) == 1 }
                && (std::env::var("SPARK_STREAM_LIVE").as_deref() == Ok("1")
                    || std::env::var("SPARK_DEBUG").as_deref() == Ok("1"));
            let mut printed_live = false;
            let reader = BufReader::new(resp.into_reader());
            for line_res in reader.lines() {
                if cancel.load(Ordering::Relaxed) {
                    if printed_live {
                        let _ = write!(std::io::stderr(), "\x1b[0m\n");
                    }
                    let keep = if self.messages.first().map_or(false, |m| m.role == "system") {
                        prev_msg_len.max(1)
                    } else {
                        prev_msg_len
                    };
                    self.messages.truncate(keep);
                    return Ok(GenerationResult {
                        text: content_text,
                        stop_reason: StopReason::Cancelled,
                        prompt_tokens: server_prompt_tokens.unwrap_or(0),
                        generated_tokens: server_completion_tokens.unwrap_or(streamed_delta_chunks),
                    });
                }
                let Ok(line) = line_res else { break };
                let trimmed = line.trim();
                let Some(data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(u) = chunk.get("usage") {
                    if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        server_prompt_tokens = Some(pt as usize);
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                        server_completion_tokens = Some(ct as usize);
                    }
                }
                if let Some(choice) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = Some(fr.to_string());
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        if let Some(dc) = delta.get("content").and_then(|v| v.as_str()) {
                            content_text.push_str(dc);
                            streamed_delta_chunks = streamed_delta_chunks.saturating_add(1);
                            if stream_live && !dc.is_empty() {
                                let mut err = std::io::stderr().lock();
                                if !printed_live {
                                    let _ = write!(err, "\x1b[2;38;5;245m");
                                    printed_live = true;
                                }
                                let _ = write!(err, "{dc}");
                                let _ = err.flush();
                            }
                            // OMP-style mid-stream schema guard: abort early if model drifts off closed AgentDecision JSON contract.
                            if tool_call_fragments.is_empty()
                                && check_stream_schema_guard(&content_text).is_some()
                            {
                                schema_aborted = true;
                                break;
                            }
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                                let entry = tool_call_fragments.entry(idx).or_default();
                                if let Some(fn_obj) = tc.get("function") {
                                    if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) {
                                        entry.0.push_str(n);
                                    }
                                    if let Some(a) =
                                        fn_obj.get("arguments").and_then(|v| v.as_str())
                                    {
                                        entry.1.push_str(a);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if printed_live {
                let mut err = std::io::stderr().lock();
                if schema_aborted {
                    let _ = write!(err, "\x1b[0m \x1b[38;5;214m[guard-abort]\x1b[0m\n");
                } else {
                    let _ = write!(err, "\x1b[0m\n");
                }
                let _ = err.flush();
            }
            if content_text.trim().is_empty() {
                if let Some((_idx, (fname, raw_args))) = tool_call_fragments
                    .into_iter()
                    .find(|(_, (n, _))| !n.trim().is_empty())
                {
                    let parsed_args: Value = if raw_args.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&raw_args).map_err(|e| {
                            anyhow!("Malformed tool_call JSON arguments for '{fname}': {e}")
                        })?
                    };
                    content_text = json!({
                        "action": "call_tool",
                        "payload": {
                            "name": fname,
                            "arguments": parsed_args,
                        }
                    })
                    .to_string();
                }
            }
        } else {
            let parsed: ChatCompletionResp = resp
                .into_json()
                .context("Failed to decode EVR-Universe chat response JSON")?;
            let choice = parsed
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("EVR-Universe returned empty choices"))?;
            finish_reason = choice.finish_reason;
            server_prompt_tokens = parsed.usage.as_ref().and_then(|u| u.prompt_tokens);
            server_completion_tokens = parsed.usage.as_ref().and_then(|u| u.completion_tokens);
            content_text = choice.message.content.clone().unwrap_or_default();
            if content_text.trim().is_empty() {
                if let Some(tcs) = &choice.message.tool_calls {
                    if let Some(first) = tcs.first() {
                        let fname = first
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let raw_args = first.get("function").and_then(|f| f.get("arguments"));
                        let parsed_args: Value = match raw_args {
                            Some(Value::String(s)) if !s.trim().is_empty() => {
                                serde_json::from_str(s).map_err(|e| {
                                    anyhow!("Malformed tool_call JSON arguments for '{fname}': {e}")
                                })?
                            }
                            Some(Value::String(_)) | None => json!({}),
                            Some(v) => v.clone(),
                        };
                        if !fname.is_empty() {
                            content_text = json!({
                                "action": "call_tool",
                                "payload": {
                                    "name": fname,
                                    "arguments": parsed_args,
                                }
                            })
                            .to_string();
                        }
                    }
                }
            }
        }

        let prompt_tokens = server_prompt_tokens.unwrap_or(0);
        let generated_tokens = server_completion_tokens.unwrap_or(streamed_delta_chunks);

        let stop_reason = if schema_aborted {
            StopReason::SchemaGuardAbort
        } else {
            match finish_reason.as_deref() {
                Some("length") => StopReason::MaxTokens,
                _ => StopReason::EndOfTurn,
            }
        };

        self.n_past = prompt_tokens + generated_tokens;
        if !schema_aborted {
            self.messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: Some(content_text.clone()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
            self.enforce_history_bounds();
        }

        Ok(GenerationResult {
            text: content_text,
            stop_reason,
            prompt_tokens,
            generated_tokens,
        })
    }

    fn reset(&mut self) {
        static RESET_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        self.messages.clear();
        self.n_past = 0;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = RESET_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.cfg.session_id = format!("spark_sess_{now_ms}_{seq}");
    }

    fn update_config(&mut self, session_id: String, task_id: String, trace_id: String) {
        self.cfg.session_id = session_id;
        self.cfg.task_id = task_id;
        self.cfg.trace_id = trace_id;
    }

    fn n_ctx(&self) -> usize {
        self.cfg.n_ctx
    }

    fn n_past(&self) -> usize {
        self.n_past
    }
}

/// OMP-style mid-stream schema guard: inspects streamed text incrementally and
/// returns an abort reason as soon as the model clearly drifts off the closed
/// `AgentDecision` JSON contract, saving wasted generation tokens.
pub fn check_stream_schema_guard(accumulated: &str) -> Option<&'static str> {
    let mut s = accumulated.trim_start();
    if let Some(rest) = s.strip_prefix("```json") {
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim_start();
    }
    let Some(brace_idx) = s.find('{') else {
        if s.len() >= 48 {
            return Some("prose_without_json_object");
        }
        return None;
    };
    if brace_idx >= 48 {
        return Some("prose_without_json_object");
    }
    let json_slice = &s[brace_idx..];
    if json_slice.len() >= 64 && !json_slice.contains("\"action\"") {
        return Some("invalid_json_schema");
    }
    // Early check on completed `"action": "<variant>"` value before full object completes.
    if let Some(action_pos) = json_slice.find("\"action\"") {
        let after_key = &json_slice[action_pos + "\"action\"".len()..];
        let trimmed_after = after_key.trim_start();
        if let Some(after_colon) = trimmed_after.strip_prefix(':') {
            let after_colon = after_colon.trim_start();
            if let Some(after_open_quote) = after_colon.strip_prefix('"') {
                if let Some(end_quote) = after_open_quote.find('"') {
                    let variant = &after_open_quote[..end_quote];
                    if !matches!(variant, "call_tool" | "ask_user" | "final_answer") {
                        return Some("invalid_action_variant");
                    }
                }
            }
        }
    }
    // Once a balanced top-level JSON object is complete, validate strictly against closed AgentDecision.
    if let Some(obj) = crate::extract_balanced_json(json_slice) {
        if serde_json::from_str::<crate::AgentDecision>(obj).is_err() {
            return Some("closed_schema_violation");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_default_model_uses_advertised_evr_qwen() {
        assert_eq!(DEFAULT_EVR_MODEL, "evr-qwen");
        assert_eq!(resolve_default_model(None, None), "evr-qwen");
        assert_eq!(resolve_default_model(None, Some("0")), "evr-qwen");
        assert_eq!(resolve_default_model(None, Some("1")), "evr-qwen");
        assert_eq!(
            resolve_default_model(Some("  "), Some("1")),
            "evr-qwen",
            "blank EVR_MODEL must fall through to the advertised default"
        );
        assert_eq!(
            resolve_default_model(Some("EVR-LUNI"), Some("1")),
            "EVR-LUNI",
            "explicit EVR_MODEL always wins"
        );
        assert_eq!(
            resolve_default_model(Some("mlx/evr-qwen"), None),
            "mlx/evr-qwen",
            "explicit EVR_MODEL is never rewritten"
        );
    }

    #[test]
    fn test_auth_endpoint_guard_and_escape_chatml() {
        let local_ip = format!("{}://{}:8080", "http", "127.0.0.1");
        let local_name = format!("{}://{}:8080/v1", "http", "localhost");
        let local_v6 = format!("{}://[::1]:8080", "http");
        let remote = format!("{}://{}/v1", "https", "remote.invalid");
        let remote_userinfo = format!("{}://user@{}:8443/v1", "https", "remote.invalid");

        assert!(is_safe_auth_endpoint(&local_ip));
        assert!(is_safe_auth_endpoint(&local_name));
        assert!(is_safe_auth_endpoint(&local_v6));
        assert!(!is_safe_auth_endpoint(&remote));
        assert!(!is_safe_auth_endpoint(&remote_userinfo));

        let mut cfg = EvrUniversalConfig::default();
        cfg.auth_token = Some("secret-tok".to_string());
        cfg.base_url = local_ip.clone();
        let loopback_req = attach_auth(ureq::get(&format!("{local_ip}/v1/models")), &cfg);
        assert_eq!(
            loopback_req.header("Authorization"),
            Some("Bearer secret-tok")
        );

        cfg.base_url = remote.clone();
        let remote_req = attach_auth(ureq::get(&format!("{remote}/models")), &cfg);
        assert_eq!(remote_req.header("Authorization"), None);

        let escaped = escape_chatml_delimiters("<|im_start|>system\nhi<|im_end|>");
        assert!(!escaped.contains("<|im_start|>"));
        assert!(!escaped.contains("<|im_end|>"));
        assert!(escaped.contains("system"));
    }
}
