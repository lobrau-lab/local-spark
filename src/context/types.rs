use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionBand {
    Normal,
    SelectiveRetrieval,
    CompactOlderTurns,
    MandatoryCompactBeforeSend,
}

impl CompactionBand {
    pub fn label(self) -> &'static str {
        match self {
            CompactionBand::Normal => "NORMAL (<60%)",
            CompactionBand::SelectiveRetrieval => "SELECTIVE (60-75%)",
            CompactionBand::CompactOlderTurns => "COMPACT_OLDER (75-90%)",
            CompactionBand::MandatoryCompactBeforeSend => "MANDATORY_COMPACT (>90%)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBudget {
    pub safe_context_budget: usize,
    pub reserved_output_tokens: usize,
    pub system_policy_cap_tokens: usize,
    pub project_memory_cap_tokens: usize,
    pub task_memory_cap_tokens: usize,
    pub retrieved_cap_tokens: usize,
    pub selective_threshold: f32,
    pub compact_threshold: f32,
    pub hard_stop_threshold: f32,
}

impl ContextBudget {
    pub fn for_context_window(n_ctx: usize, max_output_tokens: usize) -> Self {
        // 85.5% safe ceiling aligned with Apple Silicon 32GB UMA governor
        let safe_budget = ((n_ctx as f64) * 0.855).round() as usize;
        let safe_context_budget = safe_budget.max(max_output_tokens + 512);
        let max_in = safe_context_budget.saturating_sub(max_output_tokens);
        Self {
            safe_context_budget,
            reserved_output_tokens: max_output_tokens,
            system_policy_cap_tokens: (max_in / 5).clamp(256, 2048),
            project_memory_cap_tokens: (max_in / 8).clamp(128, 1200),
            task_memory_cap_tokens: (max_in / 6).clamp(160, 1500),
            retrieved_cap_tokens: (max_in / 6).clamp(128, 1500),
            selective_threshold: 0.60,
            compact_threshold: 0.75,
            hard_stop_threshold: 0.90,
        }
    }

    pub fn max_input_tokens(&self) -> usize {
        self.safe_context_budget
            .saturating_sub(self.reserved_output_tokens)
    }
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self::for_context_window(16_384, 1_024)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRange {
    pub first: usize,
    pub last: usize,
}

/// Structured fact-preserving task summary (never unstructured conversation prose).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredTaskMemory {
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub completed: Vec<String>,
    #[serde(default)]
    pub failed: Vec<String>,
    #[serde(default)]
    pub active_files: Vec<String>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default)]
    pub next_actions: Vec<String>,
    #[serde(default)]
    pub source_turn_range: Option<TurnRange>,
    #[serde(default)]
    pub unverified_model_summary: bool,
}

impl StructuredTaskMemory {
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
            && self.decisions.is_empty()
            && self.constraints.is_empty()
            && self.completed.is_empty()
            && self.failed.is_empty()
            && self.active_files.is_empty()
            && self.open_questions.is_empty()
            && self.next_actions.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextExcerpt {
    pub source_id: String,
    pub session_id: String,
    pub memory_type: String,
    pub file_path: Option<String>,
    pub heading: Option<String>,
    pub content: String,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub turn_index: usize,
    pub role: String,
    pub content: String,
    pub task_id: Option<String>,
    pub timestamp: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenBreakdown {
    pub system_tokens: usize,
    pub policy_tokens: usize,
    pub project_memory_tokens: usize,
    pub task_summary_tokens: usize,
    pub retrieved_tokens: usize,
    pub recent_conversation_tokens: usize,
    pub current_request_tokens: usize,
    pub reserved_output_tokens: usize,
    pub total_input_tokens: usize,
    pub safe_context_budget: usize,
}

impl TokenBreakdown {
    pub fn usage_ratio(&self) -> f32 {
        let max_in = self
            .safe_context_budget
            .saturating_sub(self.reserved_output_tokens)
            .max(1);
        (self.total_input_tokens as f32) / (max_in as f32)
    }
}

#[derive(Debug, Clone)]
pub struct AssembledContext {
    pub system: String,
    pub policy: String,
    pub project_memory: String,
    pub task_memory: String,
    pub retrieved_evidence: Vec<ContextExcerpt>,
    pub recent_messages: Vec<ConversationTurn>,
    pub current_request: String,
    pub estimated_tokens: usize,
    pub breakdown: TokenBreakdown,
    pub band: CompactionBand,
    pub compacted_this_turn: bool,
}
