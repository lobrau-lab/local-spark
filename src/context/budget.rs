use anyhow::{anyhow, Result};

use super::types::{CompactionBand, ContextBudget};

/// Conservative deterministic local token estimator (works offline without a live `evrd` tokenizer).
/// Accounts for BPE word splits, punctuation/JSON syntax tokens, and a UTF-8 byte floor (`ceil(bytes / 3)`).
pub fn estimate_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let byte_floor = (trimmed.len() + 2) / 3;
    let mut piece_est = 0usize;
    let mut word_chars = 0usize;

    for ch in trimmed.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            word_chars += 1;
            if word_chars >= 5 {
                piece_est += 1;
                word_chars = 0;
            }
        } else {
            if word_chars > 0 {
                piece_est += 1;
                word_chars = 0;
            }
            if !ch.is_whitespace() {
                piece_est += 1;
            }
        }
    }
    if word_chars > 0 {
        piece_est += 1;
    }
    piece_est.max(byte_floor).max(1)
}

/// Truncates `text` deterministically on a UTF-8 character boundary so `estimate_tokens(out) <= max_tokens`.
pub fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    // Binary search largest valid char boundary that fits within `max_tokens`
    let char_indices: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .collect();
    let mut lo = 0usize;
    let mut hi = char_indices.len().saturating_sub(1);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let candidate = &text[..char_indices[mid]];
        if estimate_tokens(candidate) <= max_tokens.saturating_sub(2).max(1) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let end_byte = char_indices[lo];
    if end_byte >= text.len() {
        text.to_string()
    } else if end_byte == 0 {
        String::new()
    } else {
        format!("{}…", text[..end_byte].trim_end())
    }
}

/// Classifies projected input token usage against `budget.max_input_tokens()`.
pub fn classify_usage_band(
    budget: &ContextBudget,
    projected_input_tokens: usize,
) -> (f32, CompactionBand) {
    let max_in = budget.max_input_tokens().max(1);
    let ratio = (projected_input_tokens as f32) / (max_in as f32);
    let band = if ratio > budget.hard_stop_threshold {
        CompactionBand::MandatoryCompactBeforeSend
    } else if ratio > budget.compact_threshold {
        CompactionBand::CompactOlderTurns
    } else if ratio >= budget.selective_threshold {
        CompactionBand::SelectiveRetrieval
    } else {
        CompactionBand::Normal
    };
    (ratio, band)
}

/// Enforces `input_tokens + reserved_output_tokens <= safe_context_budget`.
pub fn enforce_budget_invariant(budget: &ContextBudget, input_tokens: usize) -> Result<()> {
    let total = input_tokens.saturating_add(budget.reserved_output_tokens);
    if total > budget.safe_context_budget {
        return Err(anyhow!(
            "Context budget exceeded: input_tokens ({input_tokens}) + reserved_output_tokens ({}) = {total} > safe_context_budget ({}). Transcript preserved; run /clear or shorten the request.",
            budget.reserved_output_tokens,
            budget.safe_context_budget
        ));
    }
    Ok(())
}
