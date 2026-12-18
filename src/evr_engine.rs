use crate::sandbox_cmd::generate_trace_id_hex32;
use crate::{GenerationResult, InferenceEngine, SamplingConfig, StopReason};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

fn load_default_auth_token() -> Option<String> {
    if let Ok(tok) = std::env::var("EVR_AUTH_TOKEN").or_else(|_| std::env::var("EVR_API_KEY")) {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let path = PathBuf::from(home).join(".evr").join("auth_token");
    let meta = std::fs::metadata(&path).ok()?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        eprintln!(
            "[spark] refusing auth_token at {} with insecure permissions {:04o} (must be <= 0600)",
            path.display(),
            mode
        );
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
        Self {
            base_url: std::env::var("EVR_BASE_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string()),
            model: std::env::var("EVR_MODEL")
                .unwrap_or_else(|_| "EVR-LUNI".to_string()),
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
                .filter(|s| s.len() == 32 && s.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()))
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
        if let Some(tok) = &cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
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
        if req.send_json(body.clone()).is_err() {
            // Bounded durable outbox fallback so temporary evrd outages never silently drop events.
            if let Ok(home) = std::env::var("HOME") {
                let outbox = PathBuf::from(home).join(".evr").join("telemetry").join("spark_outbox.jsonl");
                if let Some(parent) = outbox.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&outbox) {
                    use std::io::Write as _;
                    let _ = writeln!(f, "{}", body);
                }
            }
        }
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
        let url = format!("{}/v1/telemetry/outcomes", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::post(&url).timeout(Duration::from_secs(2));
        if let Some(tok) = &cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        let body = Self::build_outcome_payload(cfg, success, verified, verifier);
        let _ = req.send_json(body);
    }

    /// Queries GET /v1/models from evrd for interactive `/models` inspection.
    pub fn list_models(cfg: &EvrUniversalConfig) -> Result<Vec<String>> {
        let url = format!("{}/v1/models", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(3));
        if let Some(tok) = &cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        let val: Value = req.call()?.into_json()?;
        let mut out = Vec::new();
        if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    out.push(id.to_string());
                }
            }
        }
        Ok(out)
    }

    /// Pulls a compact one-line operational footer from evrd's GET /v1/numops/snapshot.
    pub fn fetch_footer_summary(cfg: &EvrUniversalConfig) -> String {
        let url = format!("{}/v1/numops/snapshot", cfg.base_url.trim_end_matches('/'));
        let mut req = ureq::get(&url).timeout(Duration::from_secs(2));
        if let Some(tok) = &cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        let Ok(resp) = req.call() else {
            return format!("{} | evrd: offline | trace={}", cfg.model, &cfg.trace_id[..8]);
        };
        let Ok(val) = resp.into_json::<Value>() else {
            return format!("{} | evrd: ok | trace={}", cfg.model, &cfg.trace_id[..8]);
        };
        Self::format_forge_strip(cfg, &val, true)
    }

    /// Formats the Industrial-Amber Rust Forge telemetry strip for spark's live pinned rail.
    pub fn format_forge_strip(cfg: &EvrUniversalConfig, val: &Value, connected: bool) -> String {
        let inf = val.get("inference");
        let hw = val.get("hardware");
        let rel = val.get("reliability");
        let scores = val.get("scores");
        let tps = inf
            .and_then(|i| i.get("tokens_per_sec"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.1}t/s"))
            .unwrap_or_else(|| "--t/s".to_string());
        let ttft = inf
            .and_then(|i| i.get("avg_ttft_ms"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.0}ms"))
            .unwrap_or_else(|| "--ms".to_string());
        let itl = inf
            .and_then(|i| i.get("avg_itl_ms"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.1}ms"))
            .unwrap_or_else(|| "--ms".to_string());
        let ram = hw
            .and_then(|h| h.get("ram_percent"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.0}%"))
            .unwrap_or_else(|| "--%".to_string());
        let watts = hw
            .and_then(|h| h.get("power_draw_watts"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.0}W"))
            .unwrap_or_else(|| "--W".to_string());
        let r_task = rel
            .and_then(|r| r.get("r_task"))
            .and_then(|v| v.as_f64())
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "--".to_string());
        let honesty = scores
            .and_then(|s| {
                s.get("overall")
                    .and_then(|o| o.get("honesty_points"))
                    .or_else(|| s.get("honesty_points"))
                    .or_else(|| s.get("total_points"))
            })
            .and_then(|v| v.as_i64())
            .map(|v| format!("{v:+}"))
            .unwrap_or_else(|| "--".to_string());
        let dot = if connected { "LIVE" } else { "SYNC" };
        format!(
            "SPARK//FORGE [{dot}] │ {} │ {tps} TTFT:{ttft} ITL:{itl} │ RAM:{ram} {watts} │ R:{r_task} H:{honesty} │ #{}",
            cfg.model,
            &cfg.trace_id[..8]
        )
    }

    /// Spawns a background auto-connecting SSE telemetry rail pinned to row 1 for spark REPL.
    pub fn spawn_forge_telemetry_rail(
        cfg: EvrUniversalConfig,
        stop: Arc<AtomicBool>,
        dock_enabled: Arc<AtomicBool>,
    ) -> std::thread::JoinHandle<()> {
        use std::io::{BufRead, BufReader, Write as _};
        std::thread::Builder::new()
            .name("spark-forge-telemetry".into())
            .spawn(move || {
                let is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 };
                let render = |line: &str, connected: bool| {
                    if !is_tty || !dock_enabled.load(Ordering::Relaxed) {
                        return;
                    }
                    let bg = if connected { "\x1b[48;5;52m\x1b[38;5;220m" } else { "\x1b[48;5;236m\x1b[38;5;214m" };
                    let mut out = std::io::stdout().lock();
                    let _ = write!(out, "\x1b7\x1b[1;1H{bg}\x1b[1m {line} \x1b[0m\x1b[K\x1b8");
                    let _ = out.flush();
                };

                while !stop.load(Ordering::Relaxed) {
                    let stream_url = format!("{}/v1/numops/stream?interval_ms=1500", cfg.base_url.trim_end_matches('/'));
                    let mut req = ureq::get(&stream_url)
                        .set("Accept", "text/event-stream")
                        .timeout(Duration::from_secs(6));
                    if let Some(tok) = &cfg.auth_token {
                        req = req.set("Authorization", &format!("Bearer {tok}"));
                    }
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
                                        let strip = Self::format_forge_strip(&cfg, &val, true);
                                        render(&strip, true);
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            // Fallback single snapshot poll when SSE stream is unavailable
                            let snap_url = format!("{}/v1/numops/snapshot", cfg.base_url.trim_end_matches('/'));
                            let mut sreq = ureq::get(&snap_url).timeout(Duration::from_secs(2));
                            if let Some(tok) = &cfg.auth_token {
                                sreq = sreq.set("Authorization", &format!("Bearer {tok}"));
                            }
                            if let Ok(resp) = sreq.call() {
                                if let Ok(val) = resp.into_json::<Value>() {
                                    let strip = Self::format_forge_strip(&cfg, &val, true);
                                    render(&strip, true);
                                }
                            } else {
                                let offline = format!(
                                    "SPARK//FORGE [RECONNECTING] │ {} │ evrd offline │ #{}",
                                    cfg.model,
                                    &cfg.trace_id[..8]
                                );
                                render(&offline, false);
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
                        "system" | "user" | "assistant" => role,
                        _ => "user",
                    };
                    self.messages.push(ChatMessage {
                        role: mapped_role.to_string(),
                        content: Some(content.to_string()),
                        tool_calls: None,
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
            total_chars = total_chars.saturating_sub(removed.content.as_deref().map_or(0, str::len));
        }
    }

    /// Returns `(role, content)` pairs currently retained in the engine's sliding turn history.
    pub fn history_snapshot(&self) -> Vec<(String, String)> {
        self.messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone().unwrap_or_default()))
            .collect()
    }
}

impl InferenceEngine for EvrUniversalEngine {
    fn init(&mut self) -> Result<()> {
        let url = format!("{}/v1/models", self.cfg.base_url.trim_end_matches('/'));
        let mut req = self.agent.get(&url);
        if let Some(tok) = &self.cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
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
        if let Some(tok) = &self.cfg.auth_token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }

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
        let mut assembled_tool_name = String::new();
        let mut assembled_tool_args = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut generated_tokens = 0usize;
        let mut schema_aborted = false;

        if content_type.contains("text/event-stream") {
            use std::io::{BufRead, BufReader, Write as _};
            let stream_live = unsafe { libc::isatty(libc::STDERR_FILENO) == 1 }
                && std::env::var("SPARK_STREAM_LIVE").as_deref() != Ok("0");
            let mut printed_live = false;
            let reader = BufReader::new(resp.into_reader());
            for line_res in reader.lines() {
                if cancel.load(Ordering::Relaxed) {
                    if printed_live {
                        let _ = write!(std::io::stderr(), "\x1b[0m\n");
                    }
                    return Ok(GenerationResult {
                        text: content_text,
                        stop_reason: StopReason::Cancelled,
                        prompt_tokens,
                        generated_tokens,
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
                        prompt_tokens = pt as usize;
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                        generated_tokens = ct as usize;
                    }
                }
                if let Some(choice) = chunk.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = Some(fr.to_string());
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        if let Some(dc) = delta.get("content").and_then(|v| v.as_str()) {
                            content_text.push_str(dc);
                            generated_tokens = generated_tokens.saturating_add(1);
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
                            if assembled_tool_name.is_empty() && check_stream_schema_guard(&content_text).is_some() {
                                schema_aborted = true;
                                break;
                            }
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            if let Some(first) = tcs.first() {
                                if let Some(fn_obj) = first.get("function") {
                                    if let Some(n) = fn_obj.get("name").and_then(|v| v.as_str()) {
                                        assembled_tool_name.push_str(n);
                                    }
                                    if let Some(a) = fn_obj.get("arguments").and_then(|v| v.as_str()) {
                                        assembled_tool_args.push_str(a);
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
            if content_text.trim().is_empty() && !assembled_tool_name.is_empty() {
                let parsed_args: Value =
                    serde_json::from_str(&assembled_tool_args).unwrap_or_else(|_| json!({}));
                content_text = json!({
                    "action": "call_tool",
                    "payload": {
                        "name": assembled_tool_name,
                        "arguments": parsed_args,
                    }
                })
                .to_string();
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
            prompt_tokens = parsed.usage.as_ref().and_then(|u| u.prompt_tokens).unwrap_or(0);
            generated_tokens = parsed.usage.as_ref().and_then(|u| u.completion_tokens).unwrap_or(0);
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
                            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                            Some(v) => v.clone(),
                            None => json!({}),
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
        self.messages.clear();
        self.n_past = 0;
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
