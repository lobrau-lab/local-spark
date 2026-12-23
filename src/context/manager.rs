use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use crate::session_store::{now_iso_utc, ToolRecordSummary};

use super::budget::{
    classify_usage_band, enforce_budget_invariant, estimate_tokens, truncate_to_token_budget,
};
use super::compaction::{compact_turns_into_task_memory, extract_file_paths};
use super::memory::{ProjectMemory, TaskMemoryStore};
use super::prompt::{
    format_recent_conversation, format_retrieved_section, format_task_memory_section,
};
use super::retrieval::{IndexDocument, RetrievalIndex, RetrievalQuery};
use super::types::{
    AssembledContext, CompactionBand, ContextBudget, ContextExcerpt, ConversationTurn,
    StructuredTaskMemory, TokenBreakdown,
};

/// Deterministic Rust ContextManager: owns token budgets, transcript indexing, structured task summaries,
/// compaction triggers (`<60%`, `60-75%`, `75-90%`, `>90%`), SQLite FTS5 retrieval, and labeled prompt assembly.
pub struct ContextManager {
    workspace: PathBuf,
    project_id: String,
    session_id: String,
    budget: ContextBudget,
    project_memory: ProjectMemory,
    task_store: TaskMemoryStore,
    retrieval: RetrievalIndex,
    active_task: StructuredTaskMemory,
    recent_turns: Vec<ConversationTurn>,
    turn_seq: usize,
    last_breakdown: Option<TokenBreakdown>,
    last_band: CompactionBand,
    compactions_count: usize,
    active_token: Option<String>,
}

impl ContextManager {
    pub fn new(
        workspace: PathBuf,
        session_id: String,
        budget: ContextBudget,
        active_token: Option<String>,
    ) -> Self {
        let canon = workspace.canonicalize().unwrap_or(workspace);
        let project_id = canon.display().to_string();
        let project_memory = ProjectMemory::new(canon.clone());
        let task_store = TaskMemoryStore::new(canon.clone());
        let retrieval = RetrievalIndex::open_for_workspace(&canon);
        let active_task = task_store.load_session_task_memory(&session_id);

        let mgr = Self {
            workspace: canon,
            project_id,
            session_id,
            budget,
            project_memory,
            task_store,
            retrieval,
            active_task,
            recent_turns: Vec::new(),
            turn_seq: 0,
            last_breakdown: None,
            last_band: CompactionBand::Normal,
            compactions_count: 0,
            active_token,
        };
        mgr.seed_workspace_reference_docs();
        mgr
    }

    fn seed_workspace_reference_docs(&self) {
        for (rel, content) in self.project_memory.load_workspace_reference(4096) {
            let entry_id = format!("wsdoc:{}:{rel}", self.project_id);
            let _ = self.retrieval.upsert_document(
                &IndexDocument {
                    entry_id: &entry_id,
                    project: &self.project_id,
                    session_id: &self.session_id,
                    task_id: "workspace_seed",
                    memory_type: "workspace_doc",
                    file_path: &rel,
                    heading: &rel,
                    tags: "workspace,manifest",
                    role: "reference",
                    content: &content,
                },
                self.active_token.as_deref(),
            );
        }
        let pm = self.project_memory.load_bounded(8192);
        if !pm.trim().is_empty() {
            let entry_id = format!("projmem:{}", self.project_id);
            let _ = self.retrieval.upsert_document(
                &IndexDocument {
                    entry_id: &entry_id,
                    project: &self.project_id,
                    session_id: &self.session_id,
                    task_id: "project_memory",
                    memory_type: "project_memory",
                    file_path: ".spark/project-memory.md",
                    heading: "Project Memory",
                    tags: "project,memory",
                    role: "reference",
                    content: &pm,
                },
                self.active_token.as_deref(),
            );
        }
    }

    pub fn set_session_id(&mut self, session_id: String) {
        self.session_id = session_id;
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Switches active context to `session_id`, clearing previous recent turns and loading
    /// only the target session's persisted task summary (never workspace-global summaries).
    pub fn load_session(&mut self, session_id: String) {
        self.session_id = session_id;
        self.recent_turns.clear();
        self.active_task = self.task_store.load_session_task_memory(&self.session_id);
        self.turn_seq = 0;
        self.last_breakdown = None;
        self.last_band = CompactionBand::Normal;
    }

    pub fn budget(&self) -> &ContextBudget {
        &self.budget
    }

    pub fn active_task(&self) -> &StructuredTaskMemory {
        &self.active_task
    }

    pub fn recent_turns(&self) -> &[ConversationTurn] {
        &self.recent_turns
    }

    pub fn compactions_count(&self) -> usize {
        self.compactions_count
    }

    pub fn indexed_count(&self) -> usize {
        self.retrieval.indexed_count()
    }

    /// Explicitly promotes an operator-approved fact to `.spark/project-memory.md` and indexes it in SQLite FTS5.
    pub fn promote_project_fact(&self, fact: &str) -> Result<PathBuf> {
        let path = self
            .project_memory
            .promote_fact_explicit(fact, self.active_token.as_deref())?;
        self.seed_workspace_reference_docs();
        Ok(path)
    }

    /// Clears active recent conversation and in-memory task state (`/clear`),
    /// preserving `.spark/sessions/*.jsonl` and `.spark/index.sqlite`.
    pub fn clear_active_state(&mut self) {
        self.recent_turns.clear();
        self.active_task = StructuredTaskMemory::default();
        self.last_breakdown = None;
        self.last_band = CompactionBand::Normal;
    }

    /// Records a completed user or assistant turn into active turns, SQLite FTS5 index, and task memory files.
    pub fn record_turn(
        &mut self,
        role: &str,
        content: &str,
        task_id: Option<&str>,
        tools: &[ToolRecordSummary],
    ) {
        self.turn_seq += 1;
        let turn_idx = self.turn_seq;
        let ts = now_iso_utc();
        let turn = ConversationTurn {
            turn_index: turn_idx,
            role: role.to_string(),
            content: content.to_string(),
            task_id: task_id.map(str::to_string),
            timestamp: ts,
        };
        self.recent_turns.push(turn);

        // Update structured task memory incrementally from tool activity and file references
        for fp in extract_file_paths(content) {
            if !self.active_task.active_files.contains(&fp) {
                self.active_task.active_files.push(fp);
            }
        }
        for t in tools {
            for fp in extract_file_paths(&t.target) {
                if !self.active_task.active_files.contains(&fp) {
                    self.active_task.active_files.push(fp);
                }
            }
            let entry = format!("{}({}) -> {}", t.tool, t.target, t.result);
            if t.policy == "denied" || t.result.starts_with("failed") {
                if !self.active_task.failed.contains(&entry) {
                    self.active_task.failed.push(entry);
                }
            } else if !self.active_task.completed.contains(&entry) {
                self.active_task.completed.push(entry);
            }
        }
        let _ = self.task_store.save_atomic(
            &self.session_id,
            &self.active_task,
            self.active_token.as_deref(),
        );

        let entry_id = format!("turn:{}:{turn_idx}", self.session_id);
        let first_file = extract_file_paths(content)
            .into_iter()
            .next()
            .unwrap_or_default();
        let _ = self.retrieval.upsert_document(
            &IndexDocument {
                entry_id: &entry_id,
                project: &self.project_id,
                session_id: &self.session_id,
                task_id: task_id.unwrap_or(""),
                memory_type: "transcript",
                file_path: &first_file,
                heading: role,
                tags: role,
                role,
                content,
            },
            self.active_token.as_deref(),
        );
    }

    /// Assembles a strictly token-bounded, section-labeled prompt for `current_request`,
    /// automatically triggering selective retrieval (`60-75%`), older-turn compaction (`>75%`),
    /// or mandatory stop-and-compact (`>90%`), and failing closed if the request itself overflows the budget.
    pub fn assemble_for_request(
        &mut self,
        system_raw: &str,
        policy_raw: &str,
        current_request: &str,
        summarizer: Option<&dyn Fn(&str) -> Result<String>>,
        cancel: Option<&AtomicBool>,
    ) -> Result<AssembledContext> {
        let sys_cap = self.budget.system_policy_cap_tokens;
        let system = truncate_to_token_budget(system_raw, (sys_cap * 3 / 4).max(128));
        let policy = truncate_to_token_budget(policy_raw, (sys_cap / 4).max(64));
        let proj_mem_raw = self.project_memory.load_bounded(8192);
        let project_memory =
            truncate_to_token_budget(&proj_mem_raw, self.budget.project_memory_cap_tokens);

        let system_tokens = estimate_tokens(&system);
        let policy_tokens = estimate_tokens(&policy);
        let project_memory_tokens = estimate_tokens(&project_memory);
        let current_request_tokens = estimate_tokens(current_request);

        // Initial retrieval pass (up to 4 excerpts) excluding active recent turn texts
        let exclude: Vec<String> = self
            .recent_turns
            .iter()
            .map(|t| t.content.clone())
            .collect();
        let mut retrieved = self.retrieval.search(&RetrievalQuery {
            query_text: current_request,
            project: &self.project_id,
            session_id: Some(&self.session_id),
            memory_type: None,
            limit: 4,
            exclude_contents: &exclude,
        });
        trim_excerpts_to_budget(&mut retrieved, self.budget.retrieved_cap_tokens);

        let mut task_mem_str = truncate_to_token_budget(
            &format_task_memory_section(&self.active_task),
            self.budget.task_memory_cap_tokens,
        );
        let recent_raw_tokens = estimate_tokens(&format_recent_conversation(&self.recent_turns));
        let retrieved_raw_tokens = estimate_tokens(&format_retrieved_section(&retrieved));
        let task_raw_tokens = estimate_tokens(&task_mem_str);

        let initial_projected = system_tokens
            + policy_tokens
            + project_memory_tokens
            + task_raw_tokens
            + retrieved_raw_tokens
            + recent_raw_tokens
            + current_request_tokens
            + 64; // Section header overhead

        let (_ratio, band) = classify_usage_band(&self.budget, initial_projected);
        let mut compacted_this_turn = false;

        match band {
            CompactionBand::Normal => {}
            CompactionBand::SelectiveRetrieval => {
                // 60-75%: retrieve more selectively (top 2) and drop oldest turns if >6
                retrieved.truncate(2);
                trim_excerpts_to_budget(&mut retrieved, self.budget.retrieved_cap_tokens / 2);
                if self.recent_turns.len() > 6 {
                    let drop_n = self.recent_turns.len() - 6;
                    let evicted: Vec<ConversationTurn> =
                        self.recent_turns.drain(0..drop_n).collect();
                    self.active_task = compact_turns_into_task_memory(
                        &self.active_task,
                        &evicted,
                        summarizer,
                        self.active_token.as_deref(),
                        cancel,
                    );
                    compacted_this_turn = true;
                    self.compactions_count += 1;
                }
            }
            CompactionBand::CompactOlderTurns => {
                // 75-90%: compact older half of turns into structured task memory
                retrieved.truncate(2);
                trim_excerpts_to_budget(&mut retrieved, self.budget.retrieved_cap_tokens / 2);
                if self.recent_turns.len() > 2 {
                    let keep = (self.recent_turns.len() / 2).clamp(2, 4);
                    let split = self.recent_turns.len() - keep;
                    let evicted: Vec<ConversationTurn> =
                        self.recent_turns.drain(0..split).collect();
                    self.active_task = compact_turns_into_task_memory(
                        &self.active_task,
                        &evicted,
                        summarizer,
                        self.active_token.as_deref(),
                        cancel,
                    );
                    compacted_this_turn = true;
                    self.compactions_count += 1;
                }
            }
            CompactionBand::MandatoryCompactBeforeSend => {
                // >90%: stop and compact aggressively before continuing
                retrieved.truncate(1);
                trim_excerpts_to_budget(&mut retrieved, self.budget.retrieved_cap_tokens / 3);
                if !self.recent_turns.is_empty() {
                    let keep = self.recent_turns.len().min(1);
                    let split = self.recent_turns.len().saturating_sub(keep);
                    if split > 0 {
                        let evicted: Vec<ConversationTurn> =
                            self.recent_turns.drain(0..split).collect();
                        self.active_task = compact_turns_into_task_memory(
                            &self.active_task,
                            &evicted,
                            summarizer,
                            self.active_token.as_deref(),
                            cancel,
                        );
                        compacted_this_turn = true;
                        self.compactions_count += 1;
                    }
                }
            }
        }

        task_mem_str = truncate_to_token_budget(
            &format_task_memory_section(&self.active_task),
            self.budget.task_memory_cap_tokens,
        );
        let mut task_summary_tokens = estimate_tokens(&task_mem_str);
        let mut retrieved_tokens = estimate_tokens(&format_retrieved_section(&retrieved));

        // Trim recent_turns further if needed so total strictly fits max_input_tokens
        let max_in = self.budget.max_input_tokens();
        while !self.recent_turns.is_empty() {
            let fixed_overhead = system_tokens
                + policy_tokens
                + project_memory_tokens
                + task_summary_tokens
                + current_request_tokens
                + 64;
            let rec_tok = estimate_tokens(&format_recent_conversation(&self.recent_turns));
            if fixed_overhead + retrieved_tokens + rec_tok <= max_in {
                break;
            }
            let evicted_one: Vec<ConversationTurn> = self.recent_turns.drain(0..1).collect();
            self.active_task = compact_turns_into_task_memory(
                &self.active_task,
                &evicted_one,
                None,
                self.active_token.as_deref(),
                cancel,
            );
            compacted_this_turn = true;
            task_mem_str = truncate_to_token_budget(
                &format_task_memory_section(&self.active_task),
                self.budget.task_memory_cap_tokens,
            );
            task_summary_tokens = estimate_tokens(&task_mem_str);
        }

        // Persist task memory and index summary AFTER all eviction paths (selective, threshold, overflow)
        if compacted_this_turn {
            let _ = self.task_store.save_atomic(
                &self.session_id,
                &self.active_task,
                self.active_token.as_deref(),
            );
            let sum_doc = format_task_memory_section(&self.active_task);
            let sum_id = format!("summary:{}", self.session_id);
            let summary_rel = format!(".spark/summaries/{}.summary.json", self.session_id);
            let _ = self.retrieval.upsert_document(
                &IndexDocument {
                    entry_id: &sum_id,
                    project: &self.project_id,
                    session_id: &self.session_id,
                    task_id: "compacted_summary",
                    memory_type: "task_summary",
                    file_path: &summary_rel,
                    heading: "Task Summary",
                    tags: "summary,compaction",
                    role: "summary",
                    content: &sum_doc,
                },
                self.active_token.as_deref(),
            );
        }

        let fixed_overhead = system_tokens
            + policy_tokens
            + project_memory_tokens
            + task_summary_tokens
            + current_request_tokens
            + 64;

        // If still tight, drop retrieved excerpts before failing closed
        let recent_conversation_tokens =
            estimate_tokens(&format_recent_conversation(&self.recent_turns));
        while !retrieved.is_empty()
            && fixed_overhead + retrieved_tokens + recent_conversation_tokens > max_in
        {
            retrieved.pop();
            retrieved_tokens = estimate_tokens(&format_retrieved_section(&retrieved));
        }

        let total_input_tokens = system_tokens
            + policy_tokens
            + project_memory_tokens
            + task_summary_tokens
            + retrieved_tokens
            + recent_conversation_tokens
            + current_request_tokens
            + 64;

        let mut assembled = AssembledContext {
            system,
            policy,
            project_memory,
            task_memory: task_mem_str,
            retrieved_evidence: retrieved,
            recent_messages: self.recent_turns.clone(),
            current_request: current_request.to_string(),
            estimated_tokens: total_input_tokens,
            breakdown: TokenBreakdown {
                system_tokens,
                policy_tokens,
                project_memory_tokens,
                task_summary_tokens,
                retrieved_tokens,
                recent_conversation_tokens,
                current_request_tokens,
                reserved_output_tokens: self.budget.reserved_output_tokens,
                total_input_tokens,
                safe_context_budget: self.budget.safe_context_budget,
            },
            band,
            compacted_this_turn,
        };

        // Exact serialized prompt budget verification against rendered static + turn text.
        let measure_serialized = |ctx: &AssembledContext| -> usize {
            let static_str = super::prompt::render_static_system_prompt(
                &ctx.system,
                &ctx.policy,
                &ctx.project_memory,
            );
            let turn_str = super::prompt::render_turn_prompt(ctx);
            estimate_tokens(&static_str) + estimate_tokens(&turn_str)
        };
        let mut serialized_tokens = measure_serialized(&assembled);
        while serialized_tokens > max_in && !assembled.retrieved_evidence.is_empty() {
            assembled.retrieved_evidence.pop();
            serialized_tokens = measure_serialized(&assembled);
        }
        while serialized_tokens > max_in && !assembled.recent_messages.is_empty() {
            assembled.recent_messages.remove(0);
            serialized_tokens = measure_serialized(&assembled);
        }
        let final_total = total_input_tokens.max(serialized_tokens);
        // Fail closed rather than overflowing the model request!
        enforce_budget_invariant(&self.budget, final_total)?;

        assembled.estimated_tokens = final_total;
        assembled.breakdown.retrieved_tokens =
            estimate_tokens(&format_retrieved_section(&assembled.retrieved_evidence));
        assembled.breakdown.recent_conversation_tokens =
            estimate_tokens(&format_recent_conversation(&assembled.recent_messages));
        assembled.breakdown.total_input_tokens = final_total;

        self.last_breakdown = Some(assembled.breakdown.clone());
        self.last_band = band;

        Ok(assembled)
    }

    pub fn describe(&self) -> String {
        let idx_status = if self.retrieval.is_available() {
            format!("sqlite-fts5 ({} docs)", self.retrieval.indexed_count())
        } else {
            "offline-local".to_string()
        };
        let budget_str = match &self.last_breakdown {
            Some(b) => format!(
                "{}/{} in (+{} out reserve, {:.0}% · {})",
                b.total_input_tokens,
                self.budget.max_input_tokens(),
                b.reserved_output_tokens,
                b.usage_ratio() * 100.0,
                self.last_band.label()
            ),
            None => format!(
                "0/{} in (+{} out reserve · {})",
                self.budget.max_input_tokens(),
                self.budget.reserved_output_tokens,
                self.last_band.label()
            ),
        };
        format!(
            "Rust ContextManager · {budget_str} · {idx_status} · compactions: {} · active files: {}",
            self.compactions_count,
            self.active_task.active_files.len()
        )
    }

    pub fn render_detailed_status(&self) -> String {
        let mut out = String::new();
        out.push_str("ContextManager (Rust deterministic)\n");
        out.push_str(&format!("  workspace: {}\n", self.workspace.display()));
        out.push_str(&format!("  session: {}\n", self.session_id));
        out.push_str(&format!(
            "  safe budget: {} tokens (max input: {}, output reserve: {})\n",
            self.budget.safe_context_budget,
            self.budget.max_input_tokens(),
            self.budget.reserved_output_tokens
        ));
        out.push_str(&format!("  compaction band: {}\n", self.last_band.label()));
        out.push_str(&format!(
            "  recent active turns: {} │ compactions run: {}\n",
            self.recent_turns.len(),
            self.compactions_count
        ));
        out.push_str(&format!(
            "  sqlite FTS5 index: {} ({} indexed records)\n",
            self.retrieval.db_path().display(),
            self.retrieval.indexed_count()
        ));
        if let Some(ref b) = self.last_breakdown {
            out.push_str(&format!(
                "  last prompt tokens: {} total in (sys={}, policy={}, proj_mem={}, task_mem={}, retrieved={}, recent={}, req={})\n",
                b.total_input_tokens,
                b.system_tokens,
                b.policy_tokens,
                b.project_memory_tokens,
                b.task_summary_tokens,
                b.retrieved_tokens,
                b.recent_conversation_tokens,
                b.current_request_tokens
            ));
        }
        let tm_summary = format_task_memory_section(&self.active_task);
        if tm_summary.is_empty() {
            out.push_str("  task memory: (empty)");
        } else {
            out.push_str(&format!(
                "  task memory:\n    {}",
                tm_summary.replace('\n', "\n    ")
            ));
        }
        out
    }
}

fn trim_excerpts_to_budget(excerpts: &mut Vec<ContextExcerpt>, cap_tokens: usize) {
    let mut used = 0usize;
    let mut kept = Vec::new();
    for mut ex in excerpts.drain(..) {
        if used >= cap_tokens {
            break;
        }
        let rem = cap_tokens - used;
        ex.content = truncate_to_token_budget(&ex.content, rem.min(220));
        let tok = estimate_tokens(&ex.content);
        if tok > 0 && used + tok <= cap_tokens {
            used += tok;
            kept.push(ex);
        }
    }
    *excerpts = kept;
}
