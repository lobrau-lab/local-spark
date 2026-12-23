use anyhow::Result;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::extract_balanced_json;
use crate::session_store::redact_secrets;

use super::types::{ConversationTurn, StructuredTaskMemory, TurnRange};

const MAX_ITEMS_PER_BUCKET: usize = 12;
const MAX_ITEM_CHARS: usize = 180;

/// Compacts `evicted_turns` into `existing` `StructuredTaskMemory`.
/// Uses an optional `evrd` structured JSON summarizer if provided, not cancelled, and valid;
/// otherwise falls back cleanly to deterministic fact extraction (never failing on unreachable
/// `evrd`, malformed JSON, or mid-compaction cancellation).
pub fn compact_turns_into_task_memory(
    existing: &StructuredTaskMemory,
    evicted_turns: &[ConversationTurn],
    summarizer: Option<&dyn Fn(&str) -> Result<String>>,
    active_token: Option<&str>,
    cancel: Option<&AtomicBool>,
) -> StructuredTaskMemory {
    if evicted_turns.is_empty() {
        return existing.clone();
    }

    let first_idx = evicted_turns.first().map(|t| t.turn_index).unwrap_or(1);
    let last_idx = evicted_turns
        .last()
        .map(|t| t.turn_index)
        .unwrap_or(first_idx);

    let merged_range = match &existing.source_turn_range {
        Some(prev) => TurnRange {
            first: prev.first.min(first_idx),
            last: prev.last.max(last_idx),
        },
        None => TurnRange {
            first: first_idx,
            last: last_idx,
        },
    };

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    // 1. Optional semantic summarization via evrd (schema-validated, skipped/discarded if cancelled)
    if !is_cancelled() {
        if let Some(summarize_fn) = summarizer {
            let prompt = build_summarization_prompt(existing, evicted_turns);
            if let Ok(raw_resp) = summarize_fn(&prompt) {
                if !is_cancelled() {
                    if let Some(json_str) = extract_balanced_json(&raw_resp) {
                        if let Ok(parsed) = serde_json::from_str::<StructuredTaskMemory>(json_str) {
                            let mut merged = merge_task_memories(existing, &parsed, active_token);
                            merged.source_turn_range = Some(merged_range);
                            merged.unverified_model_summary = true;
                            return merged;
                        }
                    }
                }
            }
        }
    }

    // 2. Deterministic Rust fact extraction (offline-safe, zero prose bloat)
    let extracted = extract_deterministic_facts(evicted_turns, active_token);
    let mut merged = merge_task_memories(existing, &extracted, active_token);
    merged.source_turn_range = Some(merged_range);
    merged
}

fn build_summarization_prompt(
    existing: &StructuredTaskMemory,
    evicted_turns: &[ConversationTurn],
) -> String {
    let prev_json = serde_json::to_string(existing).unwrap_or_else(|_| "{}".to_string());
    let mut turn_log = String::new();
    for t in evicted_turns {
        let clipped: String = t.content.chars().take(400).collect();
        turn_log.push_str(&format!(
            "[Turn {} · {}]: {}\n",
            t.turn_index, t.role, clipped
        ));
    }
    format!(
        "Summarize the conversation turns into concise facts (NOT prose). \
         Output ONLY a single JSON object matching keys: \
         facts, decisions, constraints, completed, failed, active_files, open_questions, next_actions.\n\
         Existing summary:\n{prev_json}\n\nTurns to compact:\n{turn_log}"
    )
}

fn extract_deterministic_facts(
    turns: &[ConversationTurn],
    active_token: Option<&str>,
) -> StructuredTaskMemory {
    let mut mem = StructuredTaskMemory::default();

    for t in turns {
        let clean = redact_secrets(&t.content, active_token);
        for raw_line in clean.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            for file in extract_file_paths(line) {
                push_bounded(&mut mem.active_files, &file);
            }
            let low = line.to_ascii_lowercase();
            if low.contains("must ")
                || low.contains("do not ")
                || low.contains("never ")
                || low.contains("constraint")
            {
                push_bounded(&mut mem.constraints, line);
            } else if low.contains("decided")
                || low.contains("using ")
                || low.contains("selected ")
                || low.contains("ruling:")
            {
                push_bounded(&mut mem.decisions, line);
            } else if low.contains("execution failure")
                || low.contains("failed (")
                || low.contains("blocked by rulecore")
            {
                push_bounded(&mut mem.failed, line);
            } else if low.contains("committed")
                || low.contains("completed (")
                || low.contains("exported session")
            {
                push_bounded(&mut mem.completed, line);
            } else if t.role == "user" && line.ends_with('?') {
                push_bounded(&mut mem.open_questions, line);
            } else if t.role == "user" && mem.facts.len() < MAX_ITEMS_PER_BUCKET {
                push_bounded(
                    &mut mem.facts,
                    &format!("User request (turn {}): {line}", t.turn_index),
                );
            }
        }
    }
    mem
}

pub fn extract_file_paths(text: &str) -> Vec<String> {
    const EXTS: &[&str] = &[
        ".rs", ".py", ".toml", ".json", ".jsonl", ".md", ".sh", ".sqlite", ".yaml", ".yml",
    ];
    let mut found = Vec::new();
    for tok in text.split_whitespace() {
        let clean = tok.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | ',' | ';' | ':'
            )
        });
        if clean.len() < 3 || clean.starts_with("http://") || clean.starts_with("https://") {
            continue;
        }
        if EXTS.iter().any(|ext| clean.ends_with(ext))
            || clean.starts_with("src/")
            || clean.starts_with("scripts/")
        {
            found.push(clean.to_string());
        }
    }
    found
}

fn push_bounded(vec: &mut Vec<String>, item: &str) {
    let single = item.replace(['\r', '\n'], " ");
    let trimmed = single.trim();
    if trimmed.is_empty() {
        return;
    }
    let clipped = if trimmed.chars().count() > MAX_ITEM_CHARS {
        format!(
            "{}…",
            trimmed.chars().take(MAX_ITEM_CHARS - 1).collect::<String>()
        )
    } else {
        trimmed.to_string()
    };
    if !vec.iter().any(|x| x == &clipped) {
        vec.push(clipped);
        if vec.len() > MAX_ITEMS_PER_BUCKET {
            let excess = vec.len() - MAX_ITEMS_PER_BUCKET;
            vec.drain(0..excess);
        }
    }
}

pub fn merge_task_memories(
    a: &StructuredTaskMemory,
    b: &StructuredTaskMemory,
    active_token: Option<&str>,
) -> StructuredTaskMemory {
    let merge_list = |la: &[String], lb: &[String]| -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for s in la.iter().chain(lb.iter()) {
            let red = redact_secrets(s, active_token);
            let mut clipped = red.trim().to_string();
            if clipped.chars().count() > MAX_ITEM_CHARS {
                clipped = format!(
                    "{}…",
                    clipped.chars().take(MAX_ITEM_CHARS - 1).collect::<String>()
                );
            }
            if !clipped.is_empty() && seen.insert(clipped.clone()) {
                out.push(clipped);
            }
        }
        if out.len() > MAX_ITEMS_PER_BUCKET {
            let excess = out.len() - MAX_ITEMS_PER_BUCKET;
            out.drain(0..excess);
        }
        out
    };

    StructuredTaskMemory {
        facts: merge_list(&a.facts, &b.facts),
        decisions: merge_list(&a.decisions, &b.decisions),
        constraints: merge_list(&a.constraints, &b.constraints),
        completed: merge_list(&a.completed, &b.completed),
        failed: merge_list(&a.failed, &b.failed),
        active_files: merge_list(&a.active_files, &b.active_files),
        open_questions: merge_list(&a.open_questions, &b.open_questions),
        next_actions: merge_list(&a.next_actions, &b.next_actions),
        source_turn_range: b
            .source_turn_range
            .clone()
            .or_else(|| a.source_turn_range.clone()),
        unverified_model_summary: a.unverified_model_summary || b.unverified_model_summary,
    }
}
