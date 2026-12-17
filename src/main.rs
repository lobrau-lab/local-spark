#[cfg(feature = "llama-cpp")]
pub mod llama_engine;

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
}

impl LocalSparkAgent {
    pub fn new(inference: InferenceHandle) -> Self {
        let mut agent = Self {
            inference,
            tools: BTreeMap::new(),
            template: ChatTemplate::default(),
            sampling: SamplingConfig::default(),
            system_prompt: String::new(),
        };
        agent.rebuild_system_prompt();
        agent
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

        self.system_prompt = format!(
            "You are Local Spark, a private on-device agent.\n\
            Available Tools:\n{tool_manifest}\n\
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
        })
    }
}

pub struct Session<'a> {
    agent: &'a LocalSparkAgent,
    _lease: SessionLease,
    cancel: Arc<AtomicBool>,
    next_user_delta: String,
}

impl<'a> Session<'a> {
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

            if gen_result.stop_reason == StopReason::MaxTokens {
                return Err(anyhow!("Model output exceeded token budget mid-turn; cache desynchronized"));
            }

            let decision = match parse_agent_decision(&gen_result.text) {
                Ok(d) => d,
                Err(err) => {
                    self.next_user_delta = format!(
                        "{}{}",
                        self.agent.template.format_turn(
                            self.agent.template.user_role,
                            &format!("JSON parsing error: {err}. Output valid JSON only.")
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

                    let observation = match self.agent.tools.get(&tool_call.name) {
                        Some(tool) => {
                            if tool.requires_approval() {
                                let approved = self.request_approval_async(&tool_call).await?;
                                if !approved {
                                    "Tool execution rejected by user.".to_string()
                                } else if self.cancel.load(Ordering::Relaxed) {
                                    return Ok(AgentOutcome::Cancelled);
                                } else {
                                    match tool.execute(tool_call.arguments).await {
                                        Ok(res) => res,
                                        Err(err) => format!("Execution failure: {err}"),
                                    }
                                }
                            } else {
                                match tool.execute(tool_call.arguments).await {
                                    Ok(res) => res,
                                    Err(err) => format!("Execution failure: {err}"),
                                }
                            }
                        }
                        None => format!("Error: Tool '{}' not recognized.", tool_call.name),
                    };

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

#[tokio::main]
async fn main() -> Result<()> {
    let workspace = std::env::current_dir()?;
    let sandbox = Arc::new(PathSandbox::new(&workspace)?);

    let scripted = vec![
        GenerationResult {
            text: r#"{"action": "ask_user", "payload": "Confirm target directory to proceed."}"#.into(),
            stop_reason: StopReason::EndOfTurn,
            prompt_tokens: 50,
            generated_tokens: 20,
        },
        GenerationResult {
            text: r#"{"action": "final_answer", "payload": "All systems operational."}"#.into(),
            stop_reason: StopReason::EndOfTurn,
            prompt_tokens: 30,
            generated_tokens: 15,
        },
    ];

    let engine = MockInferenceEngine::new(4096, scripted);
    let (inference, _worker) = InferenceHandle::spawn(engine)?;
    let mut agent = LocalSparkAgent::new(inference);

    agent.register_tool(Box::new(ScopedReadFile::new(sandbox.clone())));
    agent.register_tool(Box::new(ScopedWriteFile::new(sandbox.clone())));

    let cancel = Arc::new(AtomicBool::new(false));
    let mut session = agent.start("Check system status", cancel).await?;

    match session.run_until_yield(5).await? {
        AgentOutcome::NeedsClarification(q) => {
            println!("[Clarification]: {q}");
            println!("[User Reply]: 'Approved for /tmp'");
            match session.resume("Approved for /tmp", 5).await? {
                AgentOutcome::Success(ans) => println!("[Success]: {ans}"),
                other => println!("[Unexpected outcome]: {other:?}"),
            }
        }
        AgentOutcome::Success(ans) => println!("[Success]: {ans}"),
        AgentOutcome::Cancelled => println!("[Cancelled]"),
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
}
