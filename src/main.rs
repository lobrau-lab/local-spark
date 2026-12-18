pub mod evr_engine;
pub mod sandbox_cmd;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Mutex, OwnedMutexGuard};

// ==========================================
// 1. Path Sandboxing & Descriptor Operations
// ==========================================

const MAX_READ_BYTES: u64 = 64 * 1024;        // 64 KB
const MAX_WRITE_BYTES: usize = 1024 * 1024;   // 1 MB

pub struct PathSandbox {
    workspace_root: PathBuf,
}

impl PathSandbox {
    pub fn new<P: AsRef<Path>>(root: P) -> Result<Self> {
        let workspace_root = root
            .as_ref()
            .canonicalize()
            .context("Failed to canonicalize workspace root")?;
        Ok(Self { workspace_root })
    }

    /// Opens file for reading strictly beneath the workspace.
    /// Uses O_NOFOLLOW to reject leaf symlinks at open time and verifies
    /// size via fstat on the opened descriptor to eliminate TOCTOU races.
    pub fn open_read(&self, rel: &str) -> Result<File> {
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() || rel.starts_with('/') {
            return Err(anyhow!("Absolute paths are prohibited: {rel}"));
        }

        let candidate = self.workspace_root.join(rel);
        let canonical = candidate
            .canonicalize()
            .map_err(|e| anyhow!("Cannot resolve read path '{rel}': {e}"))?;

        if !canonical.starts_with(&self.workspace_root) {
            return Err(anyhow!("Sandbox escape attempt detected: {}", canonical.display()));
        }

        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&canonical)
            .map_err(|e| anyhow!("Failed to open file descriptor with O_NOFOLLOW: {e}"))?;

        let meta = file.metadata().context("fstat failed on opened descriptor")?;
        if !meta.is_file() {
            return Err(anyhow!("Target descriptor is not a regular file"));
        }
        if meta.len() > MAX_READ_BYTES {
            return Err(anyhow!(
                "File size ({} bytes) exceeds safety cap ({} bytes)",
                meta.len(),
                MAX_READ_BYTES
            ));
        }

        Ok(file)
    }

    /// Opens file for writing strictly beneath the workspace.
    /// Prohibits leaf symlinks at open time via O_NOFOLLOW.
    pub fn open_write(&self, rel: &str) -> Result<File> {
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() || rel.starts_with('/') {
            return Err(anyhow!("Absolute paths are prohibited: {rel}"));
        }

        let candidate = self.workspace_root.join(rel);
        let file_name = candidate
            .file_name()
            .ok_or_else(|| anyhow!("Invalid write target: terminates in '.' or '..'"))?;

        let parent = candidate
            .parent()
            .ok_or_else(|| anyhow!("Invalid path: no parent directory"))?;

        let canonical_parent = parent
            .canonicalize()
            .map_err(|e| anyhow!("Write access denied: parent directory unresolvable: {e}"))?;

        if !canonical_parent.starts_with(&self.workspace_root) {
            return Err(anyhow!("Sandbox escape attempt in parent directory"));
        }

        let target_path = canonical_parent.join(file_name);

        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&target_path)
            .map_err(|e| anyhow!("Failed to open write descriptor with O_NOFOLLOW: {e}"))?;

        let meta = file.metadata().context("fstat failed on write descriptor")?;
        if !meta.is_file() {
            return Err(anyhow!("Write target resolved to a non-regular file"));
        }

        Ok(file)
    }
}

// ==========================================
// 2. Closed-Schema Decision & Outcomes
// ==========================================

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, Clone)]
#[serde(tag = "action", content = "payload", deny_unknown_fields)]
pub enum AgentDecision {
    #[serde(rename = "call_tool")]
    Call(ToolCall),
    #[serde(rename = "ask_user")]
    AskUser(String),
    #[serde(rename = "final_answer")]
    FinalAnswer(String),
}

#[derive(Debug, PartialEq, Eq)]
pub enum AgentOutcome {
    Success(String),
    NeedsClarification(String),
    Cancelled,
}

// ==========================================
// 3. Sandboxed Tool Contracts
// ==========================================

#[async_trait]
pub trait LocalTool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn requires_approval(&self) -> bool;
    async fn execute(&self, args: serde_json::Value) -> Result<String>;
}

pub struct ScopedReadFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedReadFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedReadFile {
    fn name(&self) -> &'static str { "read_file" }
    fn description(&self) -> &'static str {
        "Read file within workspace. Args: {\"path\": \"relative/path.txt\"}"
    }
    fn requires_approval(&self) -> bool { false }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let rel_path = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'path' parameter"))?;
        if sandbox_cmd::is_read_denied(rel_path) {
            return Err(anyhow!("Access denied to sensitive path: {rel_path}"));
        }

        let mut file = self.sandbox.open_read(rel_path)?;
        let mut content = String::new();
        file.read_to_string(&mut content)
            .map_err(|e| anyhow!("Read error: {e}"))?;

        Ok(content)
    }
}

pub struct ScopedWriteFile {
    sandbox: Arc<PathSandbox>,
}

impl ScopedWriteFile {
    pub fn new(sandbox: Arc<PathSandbox>) -> Self {
        Self { sandbox }
    }
}

#[async_trait]
impl LocalTool for ScopedWriteFile {
    fn name(&self) -> &'static str { "write_file" }
    fn description(&self) -> &'static str {
        "Write text to file in workspace. Args: {\"path\": \"relative/path.txt\", \"content\": \"...\"}"
    }
    fn requires_approval(&self) -> bool { true }

    async fn execute(&self, args: serde_json::Value) -> Result<String> {
        let rel_path = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'path' parameter"))?;
        if sandbox_cmd::is_read_denied(rel_path) {
            return Err(anyhow!("Access denied to sensitive path: {rel_path}"));
        }
        let content = args["content"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing 'content' parameter"))?;

        if content.len() > MAX_WRITE_BYTES {
            return Err(anyhow!("Content size exceeds write budget ({} bytes)", MAX_WRITE_BYTES));
        }

        let mut file = self.sandbox.open_write(rel_path)?;
        file.write_all(content.as_bytes())
            .map_err(|e| anyhow!("Write error: {e}"))?;
        file.flush().map_err(|e| anyhow!("Flush error: {e}"))?;

        Ok("File write committed successfully.".to_string())
    }
}

// ==========================================
// 4. Inference Contract: StopReason, Leases & CacheDriftOracle
// ==========================================

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum StopReason {
    EndOfTurn,
    MaxTokens,
    Cancelled,
    SchemaGuardAbort,
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub stop_reason: StopReason,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.2,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        }
    }
}

/// Verifies zero-drift KV cache congruence by comparing raw logits at turn boundaries.
pub struct CacheDriftOracle {
    max_abs_tolerance: f32,
}

impl CacheDriftOracle {
    pub fn new(max_abs_tolerance: f32) -> Self {
        Self { max_abs_tolerance }
    }

    pub fn assert_logits_congruent(&self, turn: usize, cached: &[f32], uncached: &[f32]) -> Result<()> {
        if cached.len() != uncached.len() {
            return Err(anyhow!(
                "Turn {turn}: logit vector length mismatch ({} vs {})",
                cached.len(),
                uncached.len()
            ));
        }
        let mut worst = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&c, &u)) in cached.iter().zip(uncached.iter()).enumerate() {
            let diff = (c - u).abs();
            if diff > worst || diff.is_nan() {
                worst = diff;
                worst_idx = i;
            }
        }
        if worst.is_nan() || worst > self.max_abs_tolerance {
            return Err(anyhow!(
                "Turn {turn}: KV cache drift exceeded tolerance {} (max_abs_diff={} at token {})",
                self.max_abs_tolerance,
                worst,
                worst_idx
            ));
        }
        Ok(())
    }
}

pub trait InferenceEngine: Send + 'static {
    fn init(&mut self) -> Result<()>;
    fn step_generate(
        &mut self,
        user_side_delta: &str,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
    ) -> Result<GenerationResult>;
    fn reset(&mut self);
    fn n_ctx(&self) -> usize;
    fn n_past(&self) -> usize;
}

enum InferenceCommand {
    Step {
        user_side_delta: String,
        sampling: SamplingConfig,
        cancel: Arc<AtomicBool>,
        responder: oneshot::Sender<Result<GenerationResult>>,
    },
    Reset {
        responder: oneshot::Sender<Result<()>>,
    },
}

pub struct SessionLease {
    _guard: OwnedMutexGuard<()>,
}

#[derive(Clone)]
pub struct InferenceHandle {
    sender: mpsc::Sender<InferenceCommand>,
    lease_lock: Arc<Mutex<()>>,
}

impl InferenceHandle {
    pub fn spawn<E: InferenceEngine>(mut engine: E) -> Result<(Self, std::thread::JoinHandle<()>)> {
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<InferenceCommand>(16);
        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<()>>();

        let join_handle = std::thread::Builder::new()
            .name("spark-inference-worker".into())
            .spawn(move || {
                if let Err(e) = engine.init() {
                    let _ = init_tx.send(Err(e));
                    return;
                }
                if init_tx.send(Ok(())).is_err() {
                    return;
                }

                while let Some(cmd) = cmd_rx.blocking_recv() {
                    match cmd {
                        InferenceCommand::Step {
                            user_side_delta,
                            sampling,
                            cancel,
                            responder,
                        } => {
                            let result = engine.step_generate(&user_side_delta, &sampling, &cancel);
                            let _ = responder.send(result);
                        }
                        InferenceCommand::Reset { responder } => {
                            engine.reset();
                            let _ = responder.send(Ok(()));
                        }
                    }
                }
            })
            .context("Failed to spawn inference worker thread")?;

        init_rx.recv().context("Inference worker panicked during init")??;

        Ok((
            Self {
                sender: cmd_tx,
                lease_lock: Arc::new(Mutex::new(())),
            },
            join_handle,
        ))
    }

    pub async fn acquire_lease(&self) -> Result<SessionLease> {
        let guard = self
            .lease_lock
            .clone()
            .try_lock_owned()
            .map_err(|_| anyhow!("Inference engine contention: another session holds the exclusive lease"))?;
        Ok(SessionLease { _guard: guard })
    }

    pub async fn step(
        &self,
        user_side_delta: String,
        sampling: SamplingConfig,
        cancel: Arc<AtomicBool>,
        timeout_dur: Duration,
    ) -> Result<GenerationResult> {
        let (tx, rx) = oneshot::channel();
        self.sender
            .send(InferenceCommand::Step {
                user_side_delta,
                sampling,
                cancel,
                responder: tx,
            })
            .await
            .map_err(|_| anyhow!("Inference worker disconnected"))?;

        tokio::time::timeout(timeout_dur, rx)
            .await
            .map_err(|_| anyhow!("Inference execution timed out"))?
            .map_err(|_| anyhow!("Inference worker dropped response"))?
    }

    pub async fn reset(&self) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.sender
            .send(InferenceCommand::Reset { responder: tx })
            .await
            .map_err(|_| anyhow!("Inference worker disconnected"))?;

        rx.await
            .map_err(|_| anyhow!("Inference worker dropped reset response"))?
    }
}

// ==========================================
// 5. Robust Extraction & Balanced JSON
// ==========================================

pub fn extract_balanced_json(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;

    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }

        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return std::str::from_utf8(&bytes[start..=i]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

pub fn parse_agent_decision(raw: &str) -> Result<AgentDecision> {
    if let Ok(d) = serde_json::from_str::<AgentDecision>(raw.trim()) {
        return Ok(d);
    }
    let extracted = extract_balanced_json(raw)
        .ok_or_else(|| anyhow!("No balanced JSON object found in response"))?;
    serde_json::from_str::<AgentDecision>(extracted)
        .map_err(|e| anyhow!("Failed to deserialize decision JSON: {e}"))
}

// ==========================================
// 6. Agent and Resumable Session Engine
// ==========================================

#[derive(Clone)]
pub struct ChatTemplate {
    pub system_role: &'static str,
    pub user_role: &'static str,
    pub tool_role: &'static str,
    pub assistant_role: &'static str,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self {
            system_role: "system",
            user_role: "user",
            tool_role: "tool",
            assistant_role: "assistant",
        }
    }
}

impl ChatTemplate {
    pub fn format_turn(&self, role: &str, content: &str) -> String {
        format!("<|im_start|>{role}\n{content}<|im_end|>\n")
    }

    pub fn open_turn(&self, role: &str) -> String {
        format!("<|im_start|>{role}\n")
    }
}

pub struct LocalSparkAgent {
    inference: InferenceHandle,
    tools: BTreeMap<String, Box<dyn LocalTool>>,
    template: ChatTemplate,
    sampling: SamplingConfig,
    system_prompt: String,
    evr_cfg: Option<evr_engine::EvrUniversalConfig>,
    workspace_root: Option<PathBuf>,
    conversation_started: AtomicBool,
}

const MAX_L0_MEMORY_BYTES: usize = 1200;

/// Loads optional workspace-local L0 memory from `<workspace>/.spark/memory.md`.
/// Rejects symlinks (O_NOFOLLOW / symlink_metadata) and caps length to keep the
/// static KV prefix compact and deterministic.
pub fn load_project_l0_memory(workspace_root: &Path) -> Option<String> {
    let mem_path = workspace_root.join(".spark").join("memory.md");
    let meta = std::fs::symlink_metadata(&mem_path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = std::fs::read_to_string(&mem_path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_L0_MEMORY_BYTES {
        Some(trimmed.to_string())
    } else {
        let mut end = MAX_L0_MEMORY_BYTES;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        Some(trimmed[..end].to_string())
    }
}

impl LocalSparkAgent {
    pub fn new(inference: InferenceHandle) -> Self {
        let mut agent = Self {
            inference,
            tools: BTreeMap::new(),
            template: ChatTemplate::default(),
            sampling: SamplingConfig::default(),
            system_prompt: String::new(),
            evr_cfg: None,
            workspace_root: None,
            conversation_started: AtomicBool::new(false),
        };
        agent.rebuild_system_prompt();
        agent
    }

    pub fn set_telemetry_config(&mut self, cfg: evr_engine::EvrUniversalConfig, workspace_root: PathBuf) {
        self.evr_cfg = Some(cfg);
        self.workspace_root = Some(workspace_root);
        self.rebuild_system_prompt();
    }

    /// Updates per-task telemetry correlation without altering the static system/L0 prefix.
    pub fn update_task_config(&mut self, cfg: evr_engine::EvrUniversalConfig) {
        self.evr_cfg = Some(cfg);
    }

    pub fn set_sampling_config(&mut self, config: SamplingConfig) {
        self.sampling = config;
    }

    pub fn register_tool(&mut self, tool: Box<dyn LocalTool>) {
        self.tools.insert(tool.name().to_string(), tool);
        self.rebuild_system_prompt();
    }

    fn rebuild_system_prompt(&mut self) {
        let mut tool_manifest = String::new();
        for tool in self.tools.values() {
            tool_manifest.push_str(&format!("- {}: {}\n", tool.name(), tool.description()));
        }
        let l0_mem = self
            .workspace_root
            .as_deref()
            .and_then(load_project_l0_memory)
            .map(|m| format!("\nProject Memory (L0 .spark/memory.md):\n{m}\n"))
            .unwrap_or_default();

        // Keep system prompt + tool manifest + L0 memory byte-identical at prefix for warm KV cache hits.
        self.system_prompt = format!(
            "You are Local Spark, a private on-device agent.\n\
            Available Tools:\n{tool_manifest}{l0_mem}\n\
            Output strictly a single JSON object matching one of these shapes:\n\
            {{\"action\": \"call_tool\", \"payload\": {{\"name\": \"<name>\", \"arguments\": {{...}}}}}}\n\
            {{\"action\": \"ask_user\", \"payload\": \"<question>\"}}\n\
            {{\"action\": \"final_answer\", \"payload\": \"<response>\"}}"
        );
    }

    pub async fn start<'a>(
        &'a self,
        goal: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Session<'a>> {
        let lease = self.inference.acquire_lease().await?;
        self.inference.reset().await.context("Failed to reset inference engine")?;
        self.conversation_started.store(true, Ordering::SeqCst);

        let initial_delta = format!(
            "{}{}{}",
            self.template.format_turn(self.template.system_role, &self.system_prompt),
            self.template.format_turn(self.template.user_role, goal),
            self.template.open_turn(self.template.assistant_role)
        );

        Ok(Session {
            agent: self,
            _lease: lease,
            cancel,
            next_user_delta: initial_delta,
            last_verifier_outcome: None,
            last_verifier_name: None,
        })
    }

    /// Layer-1 multi-turn continuity for interactive REPL: does NOT call `inference.reset()`
    /// between prompts, keeping the static system + L0 `.spark/memory.md` prefix byte-identical
    /// so `evrd` KV cache stays warm while sliding-window history bounds token/char growth.
    pub async fn continue_turn<'a>(
        &'a self,
        goal: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Session<'a>> {
        let lease = self.inference.acquire_lease().await?;
        let first_turn = !self.conversation_started.swap(true, Ordering::SeqCst);

        let delta = if first_turn {
            format!(
                "{}{}{}",
                self.template.format_turn(self.template.system_role, &self.system_prompt),
                self.template.format_turn(self.template.user_role, goal),
                self.template.open_turn(self.template.assistant_role)
            )
        } else {
            format!(
                "{}{}",
                self.template.format_turn(self.template.user_role, goal),
                self.template.open_turn(self.template.assistant_role)
            )
        };

        Ok(Session {
            agent: self,
            _lease: lease,
            cancel,
            next_user_delta: delta,
            last_verifier_outcome: None,
            last_verifier_name: None,
        })
    }

    /// Explicitly clears multi-turn conversation history (e.g., REPL `/reset`).
    pub async fn reset_conversation(&self) -> Result<()> {
        let _lease = self.inference.acquire_lease().await?;
        self.inference.reset().await.context("Failed to reset inference engine")?;
        self.conversation_started.store(false, Ordering::SeqCst);
        Ok(())
    }
}

pub struct Session<'a> {
    agent: &'a LocalSparkAgent,
    _lease: SessionLease,
    cancel: Arc<AtomicBool>,
    next_user_delta: String,
    last_verifier_outcome: Option<bool>,
    last_verifier_name: Option<String>,
}

impl<'a> Session<'a> {
    /// Returns `Some(true/false)` if a confined verifier ran after the last mutation,
    /// or `None` when unverified (never silently coerced).
    pub fn verified(&self) -> Option<bool> {
        self.last_verifier_outcome
    }

    pub fn verifier_name(&self) -> Option<&str> {
        self.last_verifier_name.as_deref()
    }
    pub async fn run_until_yield(&mut self, max_iterations: usize) -> Result<AgentOutcome> {
        for _step in 1..=max_iterations {
            if self.cancel.load(Ordering::Relaxed) {
                return Ok(AgentOutcome::Cancelled);
            }

            let gen_result = self
                .agent
                .inference
                .step(
                    self.next_user_delta.clone(),
                    self.agent.sampling.clone(),
                    self.cancel.clone(),
                    Duration::from_secs(60),
                )
                .await?;

            if gen_result.stop_reason == StopReason::Cancelled {
                return Ok(AgentOutcome::Cancelled);
            }

            if gen_result.stop_reason == StopReason::SchemaGuardAbort {
                self.next_user_delta = format!(
                    "{}{}",
                    self.agent.template.format_turn(
                        self.agent.template.user_role,
                        "Stream aborted mid-turn: output drifted off required JSON schema. Output ONLY one raw JSON object (no prose or markdown) matching: {\"action\": \"final_answer\", \"payload\": \"<your answer>\"} or {\"action\": \"call_tool\", \"payload\": {\"name\": \"<tool>\", \"arguments\": {...}}}."
                    ),
                    self.agent.template.open_turn(self.agent.template.assistant_role)
                );
                continue;
            }

            if gen_result.stop_reason == StopReason::MaxTokens {
                self.next_user_delta = format!(
                    "{}{}",
                    self.agent.template.format_turn(
                        self.agent.template.user_role,
                        "Output exceeded max_tokens before completing JSON. Respond concisely with ONLY one raw JSON object: {\"action\": \"final_answer\", \"payload\": \"<your answer>\"}."
                    ),
                    self.agent.template.open_turn(self.agent.template.assistant_role)
                );
                continue;
            }

            let decision = match parse_agent_decision(&gen_result.text) {
                Ok(d) => d,
                Err(err) => {
                    self.next_user_delta = format!(
                        "{}{}",
                        self.agent.template.format_turn(
                            self.agent.template.user_role,
                            &format!(
                                "JSON parsing error: {err}. Output ONLY one raw JSON object: {{\"action\": \"final_answer\", \"payload\": \"<your answer>\"}} or {{\"action\": \"call_tool\", \"payload\": {{\"name\": \"<tool>\", \"arguments\": {{...}}}}}}."
                            )
                        ),
                        self.agent.template.open_turn(self.agent.template.assistant_role)
                    );
                    continue;
                }
            };

            match decision {
                AgentDecision::FinalAnswer(answer) => {
                    return Ok(AgentOutcome::Success(answer));
                }
                AgentDecision::AskUser(question) => {
                    return Ok(AgentOutcome::NeedsClarification(question));
                }
                AgentDecision::Call(tool_call) => {
                    if self.cancel.load(Ordering::Relaxed) {
                        return Ok(AgentOutcome::Cancelled);
                    }

                    let t_start = std::time::Instant::now();
                    let ws_root = self
                        .agent
                        .workspace_root
                        .clone()
                        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

                    // Pre-check run_command policy BEFORE approval/spawn using uniform lifecycle:
                    // tool.invoked {status: "requested"} -> tool.completed {termination_reason: "blocked", ...}.
                    if tool_call.name == "run_command" {
                        if let Some(argv_val) = tool_call.arguments.get("argv").and_then(|v| v.as_array()) {
                            let argv: Vec<String> = argv_val
                                .iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                .collect();
                            let pol = sandbox_cmd::authorize_command(&argv, &ws_root);
                            if !pol.allowed {
                                if let Some(cfg) = &self.agent.evr_cfg {
                                    evr_engine::EvrUniversalEngine::publish_event(
                                        cfg,
                                        "tool.invoked",
                                        "run_command",
                                        "requested",
                                        Some("run_command"),
                                        0.0,
                                        serde_json::json!({
                                            "tool_class": pol.tool_class,
                                            "verifier_role": false,
                                        }),
                                    );
                                    evr_engine::EvrUniversalEngine::publish_event(
                                        cfg,
                                        "tool.completed",
                                        "run_command",
                                        "blocked",
                                        Some("run_command"),
                                        0.0,
                                        serde_json::json!({
                                            "tool_class": pol.tool_class,
                                            "verifier_role": false,
                                            "exit_code": serde_json::Value::Null,
                                            "signal": serde_json::Value::Null,
                                            "termination_reason": "blocked",
                                            "duration_ms": 0,
                                            "stdout_bytes_captured": 0,
                                            "stdout_bytes_seen": 0,
                                            "stderr_bytes_captured": 0,
                                            "stderr_bytes_seen": 0,
                                            "truncated": false,
                                            "success": false,
                                            "reason": pol.reason,
                                            "redaction_applied": true,
                                        }),
                                    );
                                }
                                let observation = format!("Execution blocked by policy: {}", pol.reason);
                                self.next_user_delta = format!(
                                    "{}{}",
                                    self.agent.template.format_turn(
                                        self.agent.template.tool_role,
                                        &format!("Observation: {observation}")
                                    ),
                                    self.agent.template.open_turn(self.agent.template.assistant_role)
                                );
                                continue;
                            }
                        }
                    }

                    let tool_class = match tool_call.name.as_str() {
                        "write_file" | "edit_file" => "mutating",
                        "run_command" => "verifier",
                        _ => "diagnostic_readonly",
                    };
                    let artifact_refs: Vec<String> = tool_call
                        .arguments
                        .get("path")
                        .and_then(|v| v.as_str())
                        .map(|p| vec![sandbox_cmd::canonicalize_artifact_ref(&ws_root, p)])
                        .unwrap_or_default();

                    if let Some(cfg) = &self.agent.evr_cfg {
                        evr_engine::EvrUniversalEngine::publish_event(
                            cfg,
                            "tool.invoked",
                            &tool_call.name,
                            "requested",
                            Some(&tool_call.name),
                            0.0,
                            serde_json::json!({
                                "tool_class": tool_class,
                                "artifact_refs": artifact_refs,
                            }),
                        );
                    }

                    let mut exec_ok: Option<bool> = None;
                    let mut completed_meta: Option<serde_json::Value> = None;
                    let mut blocked_or_denied = false;

                    let observation = match self.agent.tools.get(&tool_call.name) {
                        Some(tool) => {
                            if tool.requires_approval() {
                                let approved = self.request_approval_async(&tool_call).await?;
                                if !approved {
                                    blocked_or_denied = true;
                                    if let Some(cfg) = &self.agent.evr_cfg {
                                        evr_engine::EvrUniversalEngine::publish_event(
                                            cfg,
                                            "tool.completed",
                                            &tool_call.name,
                                            "blocked",
                                            Some(&tool_call.name),
                                            0.0,
                                            serde_json::json!({
                                                "tool_class": tool_class,
                                                "verifier_role": false,
                                                "exit_code": serde_json::Value::Null,
                                                "signal": serde_json::Value::Null,
                                                "termination_reason": "blocked",
                                                "duration_ms": 0,
                                                "stdout_bytes_captured": 0,
                                                "stdout_bytes_seen": 0,
                                                "stderr_bytes_captured": 0,
                                                "stderr_bytes_seen": 0,
                                                "truncated": false,
                                                "success": false,
                                                "reason": "operator_rejected",
                                                "redaction_applied": true,
                                            }),
                                        );
                                    }
                                    "Tool execution rejected by user.".to_string()
                                } else if self.cancel.load(Ordering::Relaxed) {
                                    return Ok(AgentOutcome::Cancelled);
                                } else if tool_call.name == "run_command" {
                                    let argv: Vec<String> = tool_call
                                        .arguments
                                        .get("argv")
                                        .and_then(|v| v.as_array())
                                        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                                        .unwrap_or_default();
                                    let timeout_secs = tool_call
                                        .arguments
                                        .get("timeout_secs")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(sandbox_cmd::DEFAULT_TIMEOUT_SECS);
                                    let use_sandbox = std::env::var("SPARK_OS_SANDBOX").map(|v| v != "0").unwrap_or(true);
                                    match sandbox_cmd::execute_confined_command(&argv, &ws_root, timeout_secs, use_sandbox).await {
                                        Ok(meta) => {
                                            exec_ok = meta.success;
                                            if meta.verifier_role {
                                                self.last_verifier_outcome = meta.success;
                                                self.last_verifier_name = Some(argv.join(" "));
                                            }
                                            completed_meta = Some(meta.to_completed_metadata());
                                            meta.captured_output_for_model
                                        }
                                        Err(err) => {
                                            exec_ok = Some(false);
                                            format!("Execution failure: {err}")
                                        }
                                    }
                                } else {
                                    match tool.execute(tool_call.arguments).await {
                                        Ok(res) => {
                                            exec_ok = Some(true);
                                            if tool_class == "mutating" {
                                                self.last_verifier_outcome = None;
                                                self.last_verifier_name = None;
                                            }
                                            res
                                        }
                                        Err(err) => {
                                            exec_ok = Some(false);
                                            format!("Execution failure: {err}")
                                        }
                                    }
                                }
                            } else {
                                match tool.execute(tool_call.arguments).await {
                                    Ok(res) => {
                                        exec_ok = Some(true);
                                        res
                                    }
                                    Err(err) => {
                                        exec_ok = Some(false);
                                        format!("Execution failure: {err}")
                                    }
                                }
                            }
                        }
                        None => {
                            exec_ok = Some(false);
                            format!("Error: Tool '{}' not recognized.", tool_call.name)
                        }
                    };

                    if !blocked_or_denied {
                        if let Some(cfg) = &self.agent.evr_cfg {
                            let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                            let meta = completed_meta.unwrap_or_else(|| {
                                serde_json::json!({
                                    "tool_class": tool_class,
                                    "verifier_role": false,
                                    "artifact_refs": artifact_refs,
                                    "exit_code": if exec_ok == Some(true) { serde_json::json!(0) } else { serde_json::json!(1) },
                                    "signal": serde_json::Value::Null,
                                    "termination_reason": "exit",
                                    "duration_ms": elapsed_ms as u64,
                                    "success": exec_ok,
                                    "redaction_applied": true,
                                })
                            });
                            let status = if exec_ok == Some(true) { "success" } else { "error" };
                            evr_engine::EvrUniversalEngine::publish_event(
                                cfg,
                                "tool.completed",
                                &tool_call.name,
                                status,
                                Some(&tool_call.name),
                                elapsed_ms,
                                meta,
                            );
                        }
                    }

                    self.next_user_delta = format!(
                        "{}{}",
                        self.agent.template.format_turn(
                            self.agent.template.tool_role,
                            &format!("Observation: {observation}")
                        ),
                        self.agent.template.open_turn(self.agent.template.assistant_role)
                    );
                }
            }
        }

        Err(anyhow!("Session exceeded max iteration budget without resolution"))
    }

    pub async fn resume(&mut self, user_answer: &str, max_iterations: usize) -> Result<AgentOutcome> {
        self.next_user_delta = format!(
            "{}{}",
            self.agent.template.format_turn(self.agent.template.user_role, user_answer),
            self.agent.template.open_turn(self.agent.template.assistant_role)
        );
        self.run_until_yield(max_iterations).await
    }

    async fn request_approval_async(&self, tool: &ToolCall) -> Result<bool> {
        let name = tool.name.clone();
        let args_pretty = serde_json::to_string_pretty(&tool.arguments).unwrap_or_else(|_| tool.arguments.to_string());
        let cancel = self.cancel.clone();

        tokio::select! {
            res = tokio::task::spawn_blocking(move || {
                let allow_non_tty = std::env::var("SPARK_ACCEPTANCE_STDIN_APPROVAL").as_deref() == Ok("1");
                let is_tty = unsafe { libc::isatty(libc::STDIN_FILENO) == 1 };
                if !is_tty && !allow_non_tty {
                    eprintln!("[SECURITY AUDIT] Non-TTY stdin rejected execution of '{name}' (fail-closed).");
                    return Ok(false);
                }
                print!("\n[SECURITY AUDIT] Authorize execution of '{name}' with arguments:\n{args_pretty}\nAllow? [y/N]: ");
                io::stdout().flush().map_err(|e| anyhow!("{e}"))?;
                let mut input = String::new();
                io::stdin().read_line(&mut input).map_err(|e| anyhow!("{e}"))?;
                Ok(input.trim().eq_ignore_ascii_case("y"))
            }) => {
                res.map_err(|e| anyhow!("Approval task panicked: {e}"))?
            }
            _ = async {
                while !cancel.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            } => {
                Ok(false)
            }
            _ = tokio::time::sleep(Duration::from_secs(60)) => {
                eprintln!("\n[SECURITY AUDIT] Approval request timed out after 60s.");
                Ok(false)
            }
        }
    }
}

// ==========================================
// 7. Mock Inference Engine
// ==========================================

pub struct MockInferenceEngine {
    n_ctx: usize,
    n_past: usize,
    responses: Vec<GenerationResult>,
    received_deltas: Vec<String>,
    current_step: usize,
}

impl MockInferenceEngine {
    pub fn new(n_ctx: usize, responses: Vec<GenerationResult>) -> Self {
        Self {
            n_ctx,
            n_past: 0,
            responses,
            received_deltas: Vec::new(),
            current_step: 0,
        }
    }

    pub fn received_deltas(&self) -> &[String] {
        &self.received_deltas
    }
}

impl InferenceEngine for MockInferenceEngine {
    fn init(&mut self) -> Result<()> {
        Ok(())
    }

    fn step_generate(
        &mut self,
        user_side_delta: &str,
        _sampling: &SamplingConfig,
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

        self.received_deltas.push(user_side_delta.to_string());
        let prompt_tokens = (user_side_delta.len() / 4) + 1;

        if self.current_step >= self.responses.len() {
            return Err(anyhow!("MockInferenceEngine response queue depleted"));
        }

        let resp = self.responses[self.current_step].clone();
        self.current_step += 1;

        let projected = self.n_past + prompt_tokens + resp.generated_tokens;
        if projected > (self.n_ctx * 80 / 100) {
            return Err(anyhow!("Context window exceeded 80% boundary: {}/{}", projected, self.n_ctx));
        }

        self.n_past = projected;
        Ok(resp)
    }

    fn reset(&mut self) {
        self.n_past = 0;
        self.current_step = 0;
        self.received_deltas.clear();
    }

    fn n_ctx(&self) -> usize { self.n_ctx }
    fn n_past(&self) -> usize { self.n_past }
}

// ==========================================
// 8. Application Entrypoint
// ==========================================

fn build_agent_for_config(
    evr_cfg: &evr_engine::EvrUniversalConfig,
    sandbox: &Arc<PathSandbox>,
    canon_ws: &PathBuf,
    use_os_sandbox: bool,
) -> Result<(LocalSparkAgent, std::thread::JoinHandle<()>)> {
    let engine = evr_engine::EvrUniversalEngine::new(evr_cfg.clone());
    let (inference, worker) = InferenceHandle::spawn(engine)?;
    let mut agent = LocalSparkAgent::new(inference);
    agent.set_telemetry_config(evr_cfg.clone(), canon_ws.clone());
    agent.register_tool(Box::new(ScopedReadFile::new(sandbox.clone())));
    agent.register_tool(Box::new(ScopedWriteFile::new(sandbox.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedEditFile::new(sandbox.clone(), canon_ws.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedListDir::new(canon_ws.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedGrep::new(canon_ws.clone())));
    agent.register_tool(Box::new(sandbox_cmd::ScopedRunCommand::new(canon_ws.clone(), use_os_sandbox)));
    Ok((agent, worker))
}

#[tokio::main]
async fn main() -> Result<()> {
    let workspace = std::env::current_dir()?;
    let canon_ws = workspace.canonicalize()?;
    let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
    let use_os_sandbox = std::env::var("SPARK_OS_SANDBOX").map(|v| v != "0").unwrap_or(true);

    let mut evr_cfg = evr_engine::EvrUniversalConfig::default();
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let force_repl = raw_args.is_empty() || (raw_args.len() == 1 && raw_args[0] == "--repl");

    if !force_repl {
        let goal = raw_args.join(" ");
        let (agent, _worker) = build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox)?;
        evr_engine::EvrUniversalEngine::publish_event(
            &evr_cfg,
            "task.started",
            "spark_session",
            "started",
            None,
            0.0,
            serde_json::json!({"workspace": canon_ws.display().to_string()}),
        );
        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start(&goal, cancel).await?;
        match session.run_until_yield(10).await {
            Ok(AgentOutcome::NeedsClarification(q)) => println!("[Clarification]: {q}"),
            Ok(AgentOutcome::Success(ans)) => {
                evr_engine::EvrUniversalEngine::publish_event(
                    &evr_cfg,
                    "task.completed",
                    "spark_session",
                    "success",
                    None,
                    0.0,
                    serde_json::json!({"verified": session.verified()}),
                );
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    true,
                    session.verified(),
                    session.verifier_name(),
                );
                println!("[Success]: {ans}");
            }
            Ok(AgentOutcome::Cancelled) => println!("[Cancelled]"),
            Err(e) => {
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    false,
                    session.verified(),
                    session.verifier_name(),
                );
                return Err(e);
            }
        }
        return Ok(());
    }

    // Interactive daily-driver `spark` REPL — Industrial Amber / Copper-Gold Rust Forge theme
    let (mut agent, mut _worker) = build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox)?;
    let is_tty = unsafe { libc::isatty(libc::STDOUT_FILENO) == 1 };
    let rail_stop = Arc::new(AtomicBool::new(false));
    let rail_dock = Arc::new(AtomicBool::new(is_tty && std::env::var("SPARK_NO_RAIL").as_deref() != Ok("1")));
    if rail_dock.load(Ordering::Relaxed) {
        // Reserve row 1 for live pinned Forge telemetry rail; chat scrolls in rows 2..bottom.
        print!("\x1b[2J\x1b[2;999r\x1b[2;1H");
        let _ = io::stdout().flush();
    }
    let _rail_handle = evr_engine::EvrUniversalEngine::spawn_forge_telemetry_rail(
        evr_cfg.clone(),
        rail_stop.clone(),
        rail_dock.clone(),
    );

    println!("\x1b[38;5;214m┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓\x1b[0m");
    println!("\x1b[38;5;214m┃\x1b[0m  \x1b[1;38;5;220m⚡ LOCAL SPARK // RUST FORGE\x1b[0m  \x1b[38;5;172m(Sandboxed Agent · EVR-Universe)\x1b[0m     \x1b[38;5;214m┃\x1b[0m");
    println!("\x1b[38;5;214m┃\x1b[0m  \x1b[38;5;246mws:\x1b[0m {:<63} \x1b[38;5;214m┃\x1b[0m", canon_ws.display().to_string().chars().take(63).collect::<String>());
    println!("\x1b[38;5;214m┃\x1b[0m  \x1b[38;5;246m/help · /models · /model <id> · /status · /dock · /trace · /quit\x1b[0m   \x1b[38;5;214m┃\x1b[0m");
    println!("\x1b[38;5;214m┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛\x1b[0m");

    let mut task_counter: u64 = 0;
    loop {
        print!("\n\x1b[1;38;5;214m⚡ spark\x1b[38;5;172m»\x1b[0m ");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            println!("\x1b[38;5;246mforge closed.\x1b[0m");
            break;
        }
        if trimmed == "/dock" {
            let next = !rail_dock.load(Ordering::Relaxed);
            rail_dock.store(next, Ordering::Relaxed);
            if next && is_tty {
                print!("\x1b[2;999r");
            } else if is_tty {
                print!("\x1b[r");
            }
            let _ = io::stdout().flush();
            println!("  \x1b[38;5;214m[Forge live telemetry rail {}]\x1b[0m", if next { "PINNED" } else { "HIDDEN" });
            continue;
        }
        if trimmed == "/help" {
            println!("  \x1b[38;5;214m/models\x1b[0m       List models registered in evrd");
            println!("  \x1b[38;5;214m/model <id>\x1b[0m   Switch active model on evrd");
            println!("  \x1b[38;5;214m/status\x1b[0m       Show live evrd telemetry snapshot");
            println!("  \x1b[38;5;214m/dock\x1b[0m         Toggle pinned live telemetry rail");
            println!("  \x1b[38;5;214m/trace\x1b[0m        Show current trace_id & replay URL");
            println!("  \x1b[38;5;214m/reset\x1b[0m        Clear multi-turn conversation history");
            println!("  \x1b[38;5;214m/quit\x1b[0m         Exit spark REPL");
            continue;
        }
        if trimmed == "/reset" {
            if let Err(e) = agent.reset_conversation().await {
                eprintln!("  [error] failed to reset conversation: {e}");
            } else {
                println!("  \x1b[38;5;214m[conversation history cleared]\x1b[0m");
            }
            continue;
        }
        if trimmed == "/status" {
            println!("  \x1b[38;5;220m[evrd]\x1b[0m {}", evr_engine::EvrUniversalEngine::fetch_footer_summary(&evr_cfg));
            continue;
        }
        if trimmed == "/trace" {
            println!("  trace_id: {}", evr_cfg.trace_id);
            println!("  replay:   {}/v1/telemetry/traces/{}", evr_cfg.base_url.trim_end_matches('/'), evr_cfg.trace_id);
            continue;
        }
        if trimmed == "/models" {
            match evr_engine::EvrUniversalEngine::list_models(&evr_cfg) {
                Ok(models) => {
                    for m in models {
                        let mark = if m == evr_cfg.model { "▸" } else { " " };
                        println!("  \x1b[38;5;214m{mark}\x1b[0m {m}");
                    }
                }
                Err(e) => eprintln!("  [error] {e}"),
            }
            continue;
        }
        if let Some(new_model) = trimmed.strip_prefix("/model ") {
            let m = new_model.trim();
            if m.is_empty() {
                println!("  usage: /model <model_id>");
                continue;
            }
            evr_cfg.model = m.to_string();
            match build_agent_for_config(&evr_cfg, &sandbox, &canon_ws, use_os_sandbox) {
                Ok((new_agent, new_worker)) => {
                    agent = new_agent;
                    _worker = new_worker;
                    println!("  \x1b[38;5;214mswitched model -> {}\x1b[0m", evr_cfg.model);
                }
                Err(e) => eprintln!("  [error] failed to switch model: {e}"),
            }
            continue;
        }

        task_counter += 1;
        evr_cfg.task_id = format!("{}_t{}", evr_cfg.session_id, task_counter);
        agent.update_task_config(evr_cfg.clone());
        evr_engine::EvrUniversalEngine::publish_event(
            &evr_cfg,
            "task.started",
            "spark_repl_task",
            "started",
            None,
            0.0,
            serde_json::json!({"workspace": canon_ws.display().to_string()}),
        );

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = match agent.continue_turn(trimmed, cancel).await {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[error] {e}");
                continue;
            }
        };

        let mut outcome = session.run_until_yield(10).await;
        while let Ok(AgentOutcome::NeedsClarification(q)) = outcome {
            println!("\n\x1b[38;5;220m[spark asks]:\x1b[0m {q}");
            print!("\x1b[38;5;214manswer»\x1b[0m ");
            io::stdout().flush()?;
            let mut ans = String::new();
            if io::stdin().read_line(&mut ans)? == 0 {
                outcome = Ok(AgentOutcome::Cancelled);
                break;
            }
            outcome = session.resume(ans.trim(), 10).await;
        }

        match outcome {
            Ok(AgentOutcome::Success(ans)) => {
                evr_engine::EvrUniversalEngine::publish_event(
                    &evr_cfg,
                    "task.completed",
                    "spark_repl_task",
                    "success",
                    None,
                    0.0,
                    serde_json::json!({"verified": session.verified()}),
                );
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    true,
                    session.verified(),
                    session.verifier_name(),
                );
                println!("\n{ans}");
            }
            Ok(AgentOutcome::Cancelled) => println!("\n[Cancelled]"),
            Ok(AgentOutcome::NeedsClarification(q)) => println!("\n[Clarification]: {q}"),
            Err(e) => {
                evr_engine::EvrUniversalEngine::publish_outcome(
                    &evr_cfg,
                    false,
                    session.verified(),
                    session.verifier_name(),
                );
                eprintln!("\n[error] {e}");
            }
        }
        println!("\x1b[38;5;244m[{}]\x1b[0m", evr_engine::EvrUniversalEngine::fetch_footer_summary(&evr_cfg));
    }
    rail_stop.store(true, Ordering::Relaxed);
    if is_tty {
        print!("\x1b[r\x1b[0m");
        let _ = io::stdout().flush();
    }
    Ok(())
}

// ==========================================
// 9. Comprehensive Contract Test Suite
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_ask_user_resume_continuity() -> Result<()> {
        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "ask_user", "payload": "What is the key?"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 15,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "Authenticated"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 20,
                generated_tokens: 10,
            },
        ];

        let engine = MockInferenceEngine::new(4096, scripted);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("Authenticate", cancel).await?;

        let outcome1 = session.run_until_yield(3).await?;
        assert_eq!(outcome1, AgentOutcome::NeedsClarification("What is the key?".into()));

        let outcome2 = session.resume("Key123", 3).await?;
        assert_eq!(outcome2, AgentOutcome::Success("Authenticated".into()));

        Ok(())
    }

    #[tokio::test]
    async fn test_session_lease_contention() -> Result<()> {
        let engine = MockInferenceEngine::new(4096, vec![]);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel1 = Arc::new(AtomicBool::new(false));
        let cancel2 = Arc::new(AtomicBool::new(false));

        let _session1 = agent.start("Session 1", cancel1).await?;
        let session2_result = agent.start("Session 2", cancel2).await;

        assert!(session2_result.is_err(), "Contending session was allowed without lease");
        assert!(session2_result.err().unwrap().to_string().contains("contention"));

        Ok(())
    }

    #[tokio::test]
    async fn test_caller_cancellation_interruption() -> Result<()> {
        let scripted = vec![GenerationResult {
            text: "".into(),
            stop_reason: StopReason::Cancelled,
            prompt_tokens: 0,
            generated_tokens: 0,
        }];

        let engine = MockInferenceEngine::new(4096, scripted);
        let (handle, _) = InferenceHandle::spawn(engine)?;
        let agent = LocalSparkAgent::new(handle);

        let cancel = Arc::new(AtomicBool::new(true));
        let mut session = agent.start("Cancel me", cancel).await?;

        let outcome = session.run_until_yield(3).await?;
        assert_eq!(outcome, AgentOutcome::Cancelled);

        Ok(())
    }

    #[test]
    fn test_deny_unknown_fields_rejection() {
        let extra_field_json = r#"{"action": "final_answer", "payload": "done", "injected": "exploit"}"#;
        let res = parse_agent_decision(extra_field_json);
        assert!(res.is_err(), "Unknown fields must be rejected");
    }

    #[test]
    fn test_cache_drift_oracle_congruence_and_drift_detection() -> Result<()> {
        let oracle = CacheDriftOracle::new(1e-5);
        oracle.assert_logits_congruent(1, &[0.1, -0.5, 2.0], &[0.1, -0.500001, 2.0])?;
        assert!(oracle.assert_logits_congruent(2, &[0.1, -0.5], &[0.1, -0.4]).is_err());
        Ok(())
    }

    #[test]
    fn test_sandbox_descriptor_read_symlink_rejection() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let outside_dir = tempfile::tempdir()?;
        let target_outside = outside_dir.path().join("secret.txt");
        std::fs::write(&target_outside, "leak")?;

        let symlink_path = temp_dir.path().join("link.txt");
        std::os::unix::fs::symlink(&target_outside, &symlink_path)?;

        let sandbox = PathSandbox::new(temp_dir.path())?;
        let res = sandbox.open_read("link.txt");

        assert!(res.is_err(), "Reading via symlink must fail");
        Ok(())
    }

    #[test]
    fn test_sandbox_descriptor_write_symlink_rejection() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let outside_dir = tempfile::tempdir()?;
        let target_outside = outside_dir.path().join("overwrite_target.txt");
        std::fs::write(&target_outside, "vital")?;

        let symlink_path = temp_dir.path().join("evil_write.txt");
        std::os::unix::fs::symlink(&target_outside, &symlink_path)?;

        let sandbox = PathSandbox::new(temp_dir.path())?;
        let res = sandbox.open_write("evil_write.txt");

        assert!(res.is_err(), "Writing through symlink must fail");
        Ok(())
    }

    #[test]
    fn test_sandbox_prohibits_absolute_paths() -> Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let sandbox = PathSandbox::new(temp_dir.path())?;

        assert!(sandbox.open_read("/etc/passwd").is_err());
        assert!(sandbox.open_write("/tmp/foo.txt").is_err());
        Ok(())
    }

    #[test]
    fn test_sha256_nist_vectors_and_hex32_trace_id() {
        assert_eq!(
            sandbox_cmd::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sandbox_cmd::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let tid = sandbox_cmd::generate_trace_id_hex32();
        assert_eq!(tid.len(), 32);
        assert!(tid.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn test_authorize_command_policy() -> Result<()> {
        let ws = tempfile::tempdir()?;
        // Shell & network tools must be blocked
        assert!(!sandbox_cmd::authorize_command(&["sh".into(), "-c".into(), "echo hi".into()], ws.path()).allowed);
        assert!(!sandbox_cmd::authorize_command(&["curl".into(), "http://127.0.0.1:8080".into()], ws.path()).allowed);
        // Destructive git subcommands & -c must be blocked
        assert!(!sandbox_cmd::authorize_command(&["git".into(), "reset".into(), "--hard".into()], ws.path()).allowed);
        assert!(!sandbox_cmd::authorize_command(&["git".into(), "-c".into(), "core.sshCommand=x".into(), "status".into()], ws.path()).allowed);
        assert!(!sandbox_cmd::authorize_command(&["git".into(), "push".into()], ws.path()).allowed);
        assert!(!sandbox_cmd::authorize_command(&["python3".into(), "-c".into(), "print(1)".into()], ws.path()).allowed);
        assert!(!sandbox_cmd::authorize_command(&["rg".into(), "--pre".into(), "cat".into(), "foo".into()], ws.path()).allowed);
        // Read-only git and unittest verifier must be allowed
        let git_ok = sandbox_cmd::authorize_command(&["git".into(), "status".into()], ws.path());
        assert!(git_ok.allowed && !git_ok.verifier_role);
        let ut_ok = sandbox_cmd::authorize_command(&["python3".into(), "-m".into(), "unittest".into(), "test_a.py".into()], ws.path());
        assert!(ut_ok.allowed && ut_ok.verifier_role && ut_ok.tool_class == "verifier");
        Ok(())
    }

    #[test]
    fn test_read_denylist_blocks_secrets() {
        assert!(sandbox_cmd::is_read_denied(".env"));
        assert!(sandbox_cmd::is_read_denied("sub/.env.local"));
        assert!(sandbox_cmd::is_read_denied("certs/server.pem"));
        assert!(sandbox_cmd::is_read_denied("keys/id.key"));
        assert!(sandbox_cmd::is_read_denied(".ssh/id_ed25519"));
        assert!(!sandbox_cmd::is_read_denied("src/main.rs"));
    }

    #[tokio::test]
    async fn test_edit_file_unique_match_and_run_command_metadata() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let fpath = canon_ws.join("sample.py");
        std::fs::write(&fpath, "def add(a, b):\n    return a - b\n")?;

        let sandbox = Arc::new(PathSandbox::new(&canon_ws)?);
        let editor = sandbox_cmd::ScopedEditFile::new(sandbox.clone(), canon_ws.clone());
        let res = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "return a - b",
                "new_string": "return a + b"
            }))
            .await?;
        assert!(res.contains("Atomically patched"));
        assert!(std::fs::read_to_string(&fpath)?.contains("return a + b"));

        // Run python3 -m py_compile sample.py (use_os_sandbox=false for nested-Seatbelt CI safety)
        let meta = sandbox_cmd::execute_confined_command(
            &["python3".into(), "-m".into(), "py_compile".into(), "sample.py".into()],
            &canon_ws,
            10,
            false,
        )
        .await?;
        assert_eq!(meta.exit_code, Some(0));
        assert_eq!(meta.termination_reason, "exit");
        assert!(meta.verifier_role);
        assert_eq!(meta.success, Some(true));
        let j = meta.to_completed_metadata();
        assert!(j.get("stdout").is_none() && j.get("stderr").is_none() && j.get("output").is_none());
        assert_eq!(j["exit_code"], 0);

        // Stale expected_sha256 must be rejected
        let stale = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "return a + b",
                "new_string": "return a * b",
                "expected_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
            }))
            .await;
        assert!(stale.is_err(), "stale expected_sha256 must fail");

        // Ambiguous match must be rejected
        std::fs::write(&fpath, "x = 1\nx = 1\n")?;
        let ambig = editor
            .execute(serde_json::json!({
                "path": "sample.py",
                "old_string": "x = 1",
                "new_string": "x = 2"
            }))
            .await;
        assert!(ambig.is_err(), "ambiguous old_string must fail");

        // Non-existent new file artifact_refs canonicalizes parent + leaf
        let new_ref = sandbox_cmd::canonicalize_artifact_ref(&canon_ws, "./new_mod.py");
        assert_eq!(new_ref, "new_mod.py");
        Ok(())
    }

    #[tokio::test]
    async fn test_run_command_timeout_kills_process_group_promptly() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let sleeper = canon_ws.join("sleep_child.py");
        std::fs::write(
            &sleeper,
            "import subprocess, time\nsubprocess.Popen(['sleep', '30'])\ntime.sleep(30)\n",
        )?;
        let started = std::time::Instant::now();
        let meta = sandbox_cmd::execute_confined_command(
            &["python3".into(), "sleep_child.py".into()],
            &canon_ws,
            1,
            false,
        )
        .await?;
        assert!(meta.timed_out);
        assert_eq!(meta.termination_reason, "timeout");
        assert_eq!(meta.exit_code, None);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "process-group killpg should return promptly, took {:?}",
            started.elapsed()
        );
        Ok(())
    }

    #[test]
    fn test_uai_math_vectors_parity_rust() -> Result<()> {
        let raw = std::fs::read_to_string("/Users/tk/projects/evr-universe/docs/uai_math_vectors.json")?;
        let vec: serde_json::Value = serde_json::from_str(&raw)?;

        // 1. SplitMix64 exact u64 parity
        fn splitmix64_next(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        let mut s0: u64 = 0;
        for item in vec["splitmix64"]["seed_0_u64"].as_array().unwrap() {
            assert_eq!(splitmix64_next(&mut s0), item.as_u64().unwrap());
        }
        let mut s7: u64 = 7;
        for item in vec["splitmix64"]["seed_7_u64"].as_array().unwrap() {
            assert_eq!(splitmix64_next(&mut s7), item.as_u64().unwrap());
        }

        // 2. Canonical subseed parity using pure-Rust FIPS 180-4 SHA-256
        for ss in vec["splitmix64"]["subseeds"].as_array().unwrap() {
            let master = ss["master"].as_u64().unwrap();
            let domain = ss["domain"].as_str().unwrap();
            let index = ss["index"].as_i64().unwrap();
            let canon = serde_json::to_string(&serde_json::json!([master, domain, index]))?;
            let hex = sandbox_cmd::sha256_hex(canon.as_bytes());
            let mut bytes = [0u8; 8];
            for i in 0..8 {
                bytes[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)?;
            }
            assert_eq!(u64::from_le_bytes(bytes), ss["u64"].as_u64().unwrap());
        }

        // 3. Outcome ID parity
        for oc in vec["outcome_id"].as_array().unwrap() {
            let canon = serde_json::to_string(&serde_json::json!([
                oc["trace_id"].as_str().unwrap(),
                oc["task_id"].as_str().unwrap(),
                oc["attempt_id"].as_i64().unwrap(),
            ]))?;
            let hex = sandbox_cmd::sha256_hex(canon.as_bytes());
            assert_eq!(&hex[..32], oc["outcome_id"].as_str().unwrap());
        }

        // 4. Exact Transformer params + GQA KV bytes
        for tp in vec["transformer_params"].as_array().unwrap() {
            let d = tp["d"].as_i64().unwrap();
            let l = tp["L"].as_i64().unwrap();
            let h = tp["h"].as_i64().unwrap();
            let n_kv = tp["n_kv"].as_i64().unwrap();
            let d_ff = tp["d_ff"].as_i64().unwrap();
            let v = tp["V"].as_i64().unwrap();
            let tied = tp["tied"].as_bool().unwrap();
            let d_head = d / h;
            let per_layer = d * h * d_head + 2 * d * n_kv * d_head + h * d_head * d + 3 * d * d_ff + 2 * d;
            let total = (if tied { v * d } else { 2 * v * d }) + l * per_layer + d;
            assert_eq!(total, tp["params"].as_i64().unwrap());
        }
        Ok(())
    }

    #[test]
    fn test_stream_schema_guard_and_l0_memory() -> Result<()> {
        // 1. Mid-stream schema guard catches prose drift & wrong JSON schema, allows valid JSON
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                "Sure! Let me explain in a long paragraph without any JSON object at all."
            ),
            Some("prose_without_json_object")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"unrelated_key": "value that is definitely longer than sixty-four bytes with no action"}"#
            ),
            Some("invalid_json_schema")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"action": "call_tool", "payload": {"name": "read_file", "arguments": {"path": "Cargo.toml"}}}"#
            ),
            None
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                "```json\n{\"action\": \"final_answer\", \"payload\": \"done\"}\n```"
            ),
            None
        );

        // 2. L0 .spark/memory.md loads regular files, caps length, and rejects symlinks
        let td = tempfile::tempdir()?;
        let spark_dir = td.path().join(".spark");
        std::fs::create_dir_all(&spark_dir)?;
        std::fs::write(spark_dir.join("memory.md"), "Always run cargo test before finishing.")?;
        assert_eq!(
            load_project_l0_memory(td.path()).as_deref(),
            Some("Always run cargo test before finishing.")
        );

        let td2 = tempfile::tempdir()?;
        let outside = td2.path().join("secret.md");
        std::fs::write(&outside, "secret")?;
        let spark_dir2 = td2.path().join(".spark");
        std::fs::create_dir_all(&spark_dir2)?;
        std::os::unix::fs::symlink(&outside, spark_dir2.join("memory.md"))?;
        assert_eq!(load_project_l0_memory(td2.path()), None);
        Ok(())
    }

    #[tokio::test]
    async fn test_schema_guard_abort_recovers_on_next_step() -> Result<()> {
        let scripted = vec![
            GenerationResult {
                text: "Sure! Let me write an essay instead of JSON...".into(),
                stop_reason: StopReason::SchemaGuardAbort,
                prompt_tokens: 40,
                generated_tokens: 12,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "recovered cleanly"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 55,
                generated_tokens: 14,
            },
        ];
        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(2048, scripted))?;
        let agent = LocalSparkAgent::new(handle);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = agent.start("test recovery", cancel).await?;
        let outcome = session.run_until_yield(4).await?;
        match outcome {
            AgentOutcome::Success(ans) => assert_eq!(ans, "recovered cleanly"),
            other => panic!("expected Success after SchemaGuardAbort recovery, got {other:?}"),
        }
        assert_eq!(session.verified(), None, "unverified session must stay None, never coerced");
        Ok(())
    }

    #[test]
    fn test_stream_schema_guard_closed_schema_and_action_variant() {
        assert_eq!(
            evr_engine::check_stream_schema_guard(r#"{"action": "think", "payload": "hmm"}"#),
            Some("invalid_action_variant")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(
                r#"{"action": "final_answer", "payload": "done", "extra": true}"#
            ),
            Some("closed_schema_violation")
        );
        assert_eq!(
            evr_engine::check_stream_schema_guard(r#"{"action": "ask_user", "payload": "Clarify?"}"#),
            None
        );
    }

    #[test]
    fn test_outcome_payload_preserves_null_verified_and_trace_id() {
        let cfg = evr_engine::EvrUniversalConfig::default();
        let unverified = evr_engine::EvrUniversalEngine::build_outcome_payload(&cfg, true, None, None);
        assert_eq!(unverified["trace_id"], cfg.trace_id);
        assert_eq!(unverified["success"], true);
        assert!(unverified["verified"].is_null(), "unverified must be JSON null, never coerced");
        assert!(unverified.get("verifier").is_none());

        let verified_ok = evr_engine::EvrUniversalEngine::build_outcome_payload(
            &cfg,
            true,
            Some(true),
            Some("python3 -m unittest"),
        );
        assert_eq!(verified_ok["verified"], true);
        assert_eq!(verified_ok["verifier"], "python3 -m unittest");

        let verified_fail = evr_engine::EvrUniversalEngine::build_outcome_payload(
            &cfg,
            false,
            Some(false),
            Some("cargo test"),
        );
        assert_eq!(verified_fail["verified"], false);
        assert_eq!(verified_fail["verifier"], "cargo test");
    }

    #[test]
    fn test_seatbelt_profile_iso_001_hardening() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let profile = sandbox_cmd::build_seatbelt_profile(ws.path());
        assert!(profile.contains(r#"(param "JOB_TMPDIR")"#));
        assert!(profile.contains("(allow file-read-metadata)"));
        assert!(profile.contains(r#"(subpath "/System/Cryptexes")"#));
        assert!(profile.contains(r#"(literal "/dev/null")"#));
        assert!(profile.contains(r#"(literal "/dev/urandom")"#));
        assert!(
            !profile.contains("/private/var/folders"),
            "Seatbelt profile must not contain global /private/var/folders wildcard"
        );
        assert!(
            !profile.contains(r#"(subpath "/tmp")"#) && !profile.contains(r#"(subpath "/private/tmp")"#),
            "Seatbelt profile must scope temp writes to JOB_TMPDIR only"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_env_scrubbing_env_001_deterministic_allowlist() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let allowlist = sandbox_cmd::confined_env_allowlist(tmp.path());
        let keys: Vec<&str> = allowlist.iter().map(|(k, _)| *k).collect();
        assert_eq!(
            keys,
            vec![
                "PATH",
                "TMPDIR",
                "PYTHONNOUSERSITE",
                "PYTHONSAFEPATH",
                "PYTHONDONTWRITEBYTECODE",
            ]
        );

        // Verify live subprocess sees ONLY scrubbed allowlist and never inherits parent secrets.
        let ws = tempfile::tempdir()?;
        let canon_ws = ws.path().canonicalize()?;
        let script = canon_ws.join("check_env.py");
        std::fs::write(
            &script,
            "import json, os\nprint(json.dumps(dict(os.environ), sort_keys=True))\n",
        )?;
        std::env::set_var("SPARK_ENV_SCRUB_CANARY", "must_not_leak");
        let meta = sandbox_cmd::execute_confined_command(
            &["python3".into(), "check_env.py".into()],
            &canon_ws,
            10,
            false,
        )
        .await?;
        std::env::remove_var("SPARK_ENV_SCRUB_CANARY");

        assert_eq!(meta.exit_code, Some(0));
        let json_line = meta
            .captured_output_for_model
            .lines()
            .find(|l| l.starts_with('{'))
            .expect("expected JSON env dump line");
        let env_map: serde_json::Value = serde_json::from_str(json_line)?;
        assert!(
            env_map.get("SPARK_ENV_SCRUB_CANARY").is_none(),
            "parent secret env var leaked into confined command"
        );
        assert_eq!(env_map["PYTHONNOUSERSITE"], "1");
        assert_eq!(env_map["PYTHONSAFEPATH"], "1");
        assert_eq!(env_map["PYTHONDONTWRITEBYTECODE"], "1");
        assert!(env_map["TMPDIR"].as_str().unwrap_or("").contains("spark_job_"));
        Ok(())
    }

    #[tokio::test]
    async fn test_layer1_multiturn_continuity_and_sliding_history() -> Result<()> {
        // 1. continue_turn preserves conversation across REPL prompts without calling reset()
        let scripted = vec![
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "turn 1 ok"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 40,
                generated_tokens: 10,
            },
            GenerationResult {
                text: r#"{"action": "final_answer", "payload": "turn 2 ok"}"#.into(),
                stop_reason: StopReason::EndOfTurn,
                prompt_tokens: 55,
                generated_tokens: 10,
            },
        ];
        let (handle, _worker) = InferenceHandle::spawn(MockInferenceEngine::new(4096, scripted))?;
        let agent = LocalSparkAgent::new(handle);
        let cancel = Arc::new(AtomicBool::new(false));

        let mut s1 = agent.continue_turn("First REPL prompt", cancel.clone()).await?;
        assert_eq!(s1.run_until_yield(2).await?, AgentOutcome::Success("turn 1 ok".into()));
        drop(s1);

        // If continue_turn had called reset(), MockInferenceEngine would rewind current_step to 0
        // and return "turn 1 ok" again instead of advancing to "turn 2 ok".
        let mut s2 = agent.continue_turn("Second REPL prompt", cancel).await?;
        assert_eq!(s2.run_until_yield(2).await?, AgentOutcome::Success("turn 2 ok".into()));

        // 2. EvrUniversalEngine sliding history keeps index 0 (system + L0) byte-identical under ceiling
        let mut cfg = evr_engine::EvrUniversalConfig::default();
        cfg.max_history_chars = 160;
        cfg.max_history_turns = 4;
        let mut engine = evr_engine::EvrUniversalEngine::new(cfg);
        let sys_l0 = "SYSTEM_PREFIX_L0_MEMORY";
        engine.append_delta_messages(&format!(
            "<|im_start|>system\n{sys_l0}<|im_end|>\n<|im_start|>user\nfirst_old_turn_padding_aaaaaaaaaaaaaaaaaaaaaaaaaa<|im_end|>\n"
        ));
        engine.append_delta_messages(
            "<|im_start|>assistant\nold_reply_bbbbbbbbbbbbbbbbbbbbbbbbbb<|im_end|>\n",
        );
        engine.append_delta_messages(
            "<|im_start|>user\nsecond_turn_cccccccccccccccccccccccccc<|im_end|>\n",
        );
        engine.append_delta_messages(
            "<|im_start|>user\nlatest_turn_dddddddddddddddddddddddddd<|im_end|>\n",
        );
        let snap = engine.history_snapshot();
        assert_eq!(snap[0], ("system".to_string(), sys_l0.to_string()));
        let total_chars: usize = snap.iter().map(|(_, c)| c.len()).sum();
        assert!(total_chars <= 160, "history exceeded char ceiling: {total_chars}");
        assert!(snap.last().unwrap().1.contains("latest_turn"));
        assert!(
            !snap.iter().any(|(_, c)| c.contains("first_old_turn")),
            "oldest turn should have been evicted"
        );
        Ok(())
    }
}
