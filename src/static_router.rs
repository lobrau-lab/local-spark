use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Compact core rules baked into every inference turn (~45 tokens).
/// Keeps ponytail principles, verification, and self-tool creation active
/// without wasting context window on verbose skill documents.
pub const COMPACT_INFERENCE_CORE_RULES: &str = "\
Core directive (ponytail): take the simplest, shortest, minimal solution that works. \
Use standard library/built-ins before custom code; avoid unnecessary abstractions or new dependencies. \
Never weaken security, validation, or error handling. \
Verify changes with real tool checks before claiming done. \
When a reusable workspace tool is missing, create it via create_tool (never bypass PathSandbox/RuleCore).";

/// Relative workspace path where user-defined static decision rules are persisted.
pub const STATIC_RULES_REL_PATH: &str = ".spark/static_rules.json";
/// Maximum size of the static rules file read through PathSandbox.
const MAX_STATIC_RULES_BYTES: u64 = 128 * 1024;
/// Maximum size of a workspace skill markdown file read through PathSandbox.
const MAX_SKILL_BYTES: u64 = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchKind {
    /// Exact trimmed, lowercased match.
    Exact,
    /// Prompt starts with pattern (case-insensitive).
    Prefix,
    /// Prompt contains all comma-separated or array patterns (case-insensitive).
    ContainsAll,
    /// Prompt contains any of the listed keywords/phrases (case-insensitive).
    KeywordsAny,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticRule {
    pub id: String,
    pub match_kind: MatchKind,
    pub patterns: Vec<String>,
    /// If any of these substrings appear, skip this rule and escalate to LLM.
    #[serde(default)]
    pub block_keywords: Vec<String>,
    pub response: String,
    /// Higher runs first.
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub hits: u64,
    #[serde(default)]
    pub builtin: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticRuleMatch {
    pub rule_id: String,
    pub response: String,
    pub estimated_tokens_saved: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticRouterTelemetry {
    pub total_rules: usize,
    pub enabled_rules: usize,
    pub user_rules: usize,
    pub llm_bypassed: u64,
    pub estimated_tokens_saved: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedRulesFile {
    #[serde(default)]
    rules: Vec<StaticRule>,
}

/// Deterministic zero-LLM `if`/`elif` decision cascade evaluated before inference.
/// Intercepts settled decisions, locked configs, operational introspection, and
/// user-added static rules persisted in `.spark/static_rules.json`.
pub struct StaticDecisionRouter {
    rules: Vec<StaticRule>,
    llm_bypassed: u64,
    estimated_tokens_saved: u64,
    workspace_root: Option<std::path::PathBuf>,
}

impl Default for StaticDecisionRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl StaticDecisionRouter {
    pub fn new() -> Self {
        let mut router = Self {
            rules: builtin_static_rules(),
            llm_bypassed: 0,
            estimated_tokens_saved: 0,
            workspace_root: None,
        };
        router.sort_rules();
        router
    }

    pub fn attach_workspace(&mut self, workspace_root: &Path) -> Result<usize> {
        self.workspace_root = Some(workspace_root.to_path_buf());
        self.rules = builtin_static_rules();
        let loaded = self.load_workspace_rules_inner(workspace_root)?;
        self.sort_rules();
        Ok(loaded)
    }

    fn load_workspace_rules_inner(&mut self, workspace_root: &Path) -> Result<usize> {
        let sandbox = crate::PathSandbox::new(workspace_root)?;
        let raw = match sandbox.read_to_string_bounded(STATIC_RULES_REL_PATH, MAX_STATIC_RULES_BYTES)
        {
            Ok(s) => s,
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("No such file")
                    || msg.contains("not found")
                    || msg.contains("ENOENT")
                    || msg.contains("os error 2")
                {
                    return Ok(0);
                }
                return Err(e);
            }
        };
        let parsed: PersistedRulesFile = serde_json::from_str(&raw)
            .map_err(|e| anyhow!("invalid {}: {}", STATIC_RULES_REL_PATH, e))?;
        let mut count = 0usize;
        for mut r in parsed.rules {
            if r.id.trim().is_empty() || r.patterns.is_empty() || r.response.trim().is_empty() {
                continue;
            }
            r.builtin = false;
            self.rules.retain(|existing| existing.id != r.id);
            self.rules.push(r);
            count += 1;
        }
        Ok(count)
    }

    pub fn save_workspace_rules(&self) -> Result<()> {
        let Some(root) = &self.workspace_root else {
            return Err(anyhow!("no workspace attached to static router"));
        };
        let sandbox = crate::PathSandbox::new(root)?;
        let user_rules: Vec<StaticRule> = self
            .rules
            .iter()
            .filter(|r| !r.builtin)
            .cloned()
            .collect();
        let payload = PersistedRulesFile { rules: user_rules };
        let json = serde_json::to_string_pretty(&payload)?;
        sandbox.write_atomic(STATIC_RULES_REL_PATH, json.as_bytes())
    }

    fn sort_rules(&mut self) {
        self.rules.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    /// Evaluates the deterministic if/elif cascade against a raw user prompt.
    /// Returns `Some(StaticRuleMatch)` if handled without LLM, or `None` to escalate to inference.
    // SHORTCUT:
    // Ceiling: Exact/prefix/substring rule matching is brittle on paraphrased queries.
    // Upgrade path: Add optional regex or embedding fallback only when measured rule-miss rates justify it.
    pub fn evaluate(&mut self, prompt: &str) -> Option<StaticRuleMatch> {
        let norm = prompt.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return None;
        }
        // Never intercept explicit slash commands (handled by UI command parser).
        if norm.starts_with('/') {
            return None;
        }

        let matched_idx = self.rules.iter().position(|rule| {
            if !rule.enabled {
                return false;
            }
            // Escalation guard: any blocked keyword forces LLM fallback.
            if rule
                .block_keywords
                .iter()
                .any(|kw| !kw.is_empty() && norm.contains(&kw.to_ascii_lowercase()))
            {
                return false;
            }
            match rule.match_kind {
                MatchKind::Exact => rule
                    .patterns
                    .iter()
                    .any(|p| norm == p.trim().to_ascii_lowercase()),
                MatchKind::Prefix => rule
                    .patterns
                    .iter()
                    .any(|p| norm.starts_with(&p.trim().to_ascii_lowercase())),
                MatchKind::ContainsAll => {
                    !rule.patterns.is_empty()
                        && rule
                            .patterns
                            .iter()
                            .all(|p| norm.contains(&p.trim().to_ascii_lowercase()))
                }
                MatchKind::KeywordsAny => rule
                    .patterns
                    .iter()
                    .any(|p| norm.contains(&p.trim().to_ascii_lowercase())),
            }
        })?;

        let saved = 220u64 + (norm.len() as u64 / 4);
        let rule = &mut self.rules[matched_idx];
        rule.hits += 1;
        let rule_id = rule.id.clone();
        let response = rule.response.clone();
        self.llm_bypassed += 1;
        self.estimated_tokens_saved += saved;

        Some(StaticRuleMatch {
            rule_id,
            response,
            estimated_tokens_saved: saved,
        })
    }

    pub fn add_rule(
        &mut self,
        id: String,
        match_kind: MatchKind,
        patterns: Vec<String>,
        response: String,
        block_keywords: Vec<String>,
        priority: i32,
    ) -> Result<()> {
        let id = id.trim().to_string();
        if id.is_empty() {
            return Err(anyhow!("rule id cannot be empty"));
        }
        if patterns.is_empty() || patterns.iter().all(|p| p.trim().is_empty()) {
            return Err(anyhow!("rule must include at least one non-empty pattern"));
        }
        if response.trim().is_empty() {
            return Err(anyhow!("rule response cannot be empty"));
        }
        self.rules.retain(|r| r.id != id);
        self.rules.push(StaticRule {
            id,
            match_kind,
            patterns: patterns
                .into_iter()
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect(),
            block_keywords: block_keywords
                .into_iter()
                .map(|b| b.trim().to_string())
                .filter(|b| !b.is_empty())
                .collect(),
            response: response.trim().to_string(),
            priority,
            enabled: true,
            hits: 0,
            builtin: false,
        });
        self.sort_rules();
        if self.workspace_root.is_some() {
            self.save_workspace_rules()?;
        }
        Ok(())
    }

    pub fn remove_rule(&mut self, id: &str) -> Result<bool> {
        let before = self.rules.len();
        if self.rules.iter().any(|r| r.id == id && r.builtin) {
            return Err(anyhow!("cannot remove built-in rule '{}'", id));
        }
        self.rules.retain(|r| r.id != id);
        let removed = self.rules.len() != before;
        if removed && self.workspace_root.is_some() {
            self.save_workspace_rules()?;
        }
        Ok(removed)
    }

    pub fn rules(&self) -> &[StaticRule] {
        &self.rules
    }

    pub fn telemetry(&self) -> StaticRouterTelemetry {
        let total_rules = self.rules.len();
        let enabled_rules = self.rules.iter().filter(|r| r.enabled).count();
        let user_rules = self.rules.iter().filter(|r| !r.builtin).count();
        StaticRouterTelemetry {
            total_rules,
            enabled_rules,
            user_rules,
            llm_bypassed: self.llm_bypassed,
            estimated_tokens_saved: self.estimated_tokens_saved,
        }
    }

    pub fn format_summary(&self) -> String {
        let t = self.telemetry();
        let mut out = format!(
            "Static Decision Router (0-LLM if/elif cascade)\n  Rules: {} total ({} enabled, {} user-defined)\n  Bypassed: {} turns (~{} tokens saved)\n",
            t.total_rules, t.enabled_rules, t.user_rules, t.llm_bypassed, t.estimated_tokens_saved
        );
        for r in &self.rules {
            let kind = match r.match_kind {
                MatchKind::Exact => "exact",
                MatchKind::Prefix => "prefix",
                MatchKind::ContainsAll => "all",
                MatchKind::KeywordsAny => "any",
            };
            let origin = if r.builtin { "builtin" } else { "user" };
            out.push_str(&format!(
                "  - [{}] {} (p={}, {}, hits={}): {}\n",
                origin,
                r.id,
                r.priority,
                kind,
                r.hits,
                r.patterns.join(" | ")
            ));
        }
        out.push_str(
            "  Usage: /router list | /router stats | /router test <prompt> | /router add <id> => <pattern> => <response> | /router rm <id>",
        );
        out
    }
}

fn builtin_static_rules() -> Vec<StaticRule> {
    vec![
        StaticRule {
            id: "builtin.ping".to_string(),
            match_kind: MatchKind::Exact,
            patterns: vec![
                "ping".to_string(),
                "are you there".to_string(),
                "are you up".to_string(),
                "spark status".to_string(),
            ],
            block_keywords: vec![],
            response: "Spark is online and ready (0-LLM static router). Use /health or /status for full diagnostics.".to_string(),
            priority: 100,
            enabled: true,
            hits: 0,
            builtin: true,
        },
        StaticRule {
            id: "builtin.sandbox_boundary".to_string(),
            match_kind: MatchKind::Exact,
            patterns: vec![
                "what is your sandbox".to_string(),
                "where can you write".to_string(),
                "filesystem boundary".to_string(),
            ],
            block_keywords: vec!["edit".to_string(), "change".to_string(), "code".to_string()],
            response: "Spark is confined to the active workspace via PathSandbox (openat + O_NOFOLLOW) and Seatbelt command profiles. Mutating tools (write_file, edit_file, move_file, delete_file, create_tool, run_custom_tool) require approval and pass RuleCore fail-closed checks.".to_string(),
            priority: 90,
            enabled: true,
            hits: 0,
            builtin: true,
        },
        StaticRule {
            id: "builtin.delete_policy".to_string(),
            match_kind: MatchKind::Exact,
            patterns: vec![
                "how does delete_file work".to_string(),
                "is delete_file permanent".to_string(),
            ],
            block_keywords: vec!["delete ".to_string()],
            response: "delete_file performs a soft-delete inside the workspace by moving the target file into .spark/trash/<unix_ts>_<name> via renameat. It rejects directories, symlinks, and paths outside the workspace.".to_string(),
            priority: 85,
            enabled: true,
            hits: 0,
            builtin: true,
        },
        StaticRule {
            id: "builtin.router_help".to_string(),
            match_kind: MatchKind::Exact,
            patterns: vec![
                "what happened to the growing abstract if statements".to_string(),
                "static router help".to_string(),
                "how do static rules work".to_string(),
            ],
            block_keywords: vec![],
            response: "The growing abstract if-statement cascade is active in src/static_router.rs (StaticDecisionRouter). It runs before inference to answer settled decisions at 0 LLM tokens and persists user rules in .spark/static_rules.json. Use /router list or /router add <id> => <pattern> => <response>.".to_string(),
            priority: 95,
            enabled: true,
            hits: 0,
            builtin: true,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicroSkill {
    pub id: String,
    pub triggers: Vec<String>,
    /// Short, token-efficient instruction injected only when triggered.
    pub hint: String,
    pub builtin: bool,
}

/// Registry of micro-skills loaded on demand by keyword matching so unused
/// skills never consume context tokens during inference.
pub struct SkillRegistry {
    skills: Vec<MicroSkill>,
}

impl Default for SkillRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillRegistry {
    pub fn new() -> Self {
        Self {
            skills: builtin_micro_skills(),
        }
    }

    pub fn attach_workspace(&mut self, workspace_root: &Path) -> usize {
        self.skills = builtin_micro_skills();
        let Ok(sandbox) = crate::PathSandbox::new(workspace_root) else {
            return 0;
        };
        let skills_dir = workspace_root.join(".spark").join("skills");
        let Ok(entries) = std::fs::read_dir(&skills_dir) else {
            return 0;
        };
        let mut loaded = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let rel = format!(".spark/skills/{}", file_name);
            let Ok(content) = sandbox.read_to_string_bounded(&rel, MAX_SKILL_BYTES) else {
                continue;
            };
            let id = file_name.trim_end_matches(".md").to_string();
            let (triggers, hint) = parse_workspace_skill(&id, &content);
            self.skills.retain(|s| s.id != id);
            self.skills.push(MicroSkill {
                id,
                triggers,
                hint,
                builtin: false,
            });
            loaded += 1;
        }
        loaded
    }

    /// Returns at most `max_skills` matched skill hints for a given prompt.
    // SHORTCUT:
    // Ceiling: Naive keyword matching with a flat two-skill cap can collide on shared words or miss synonyms.
    // Upgrade path: Switch to tag-based scoring when the skill catalog grows past ~20 skills.
    pub fn match_for_prompt(&self, prompt: &str, max_skills: usize) -> Option<String> {
        let norm = prompt.to_ascii_lowercase();
        if norm.trim().is_empty() || max_skills == 0 {
            return None;
        }
        let mut matched = Vec::new();
        for s in &self.skills {
            if s.triggers
                .iter()
                .any(|kw| !kw.is_empty() && norm.contains(&kw.to_ascii_lowercase()))
            {
                matched.push(format!("[skill:{}] {}", s.id, s.hint));
                if matched.len() >= max_skills {
                    break;
                }
            }
        }
        if matched.is_empty() {
            None
        } else {
            Some(matched.join("\n"))
        }
    }

    pub fn list(&self) -> &[MicroSkill] {
        &self.skills
    }

    pub fn format_summary(&self) -> String {
        let mut by_origin: BTreeMap<&str, Vec<&MicroSkill>> = BTreeMap::new();
        for s in &self.skills {
            let key = if s.builtin { "builtin" } else { "workspace" };
            by_origin.entry(key).or_default().push(s);
        }
        let mut out = format!(
            "Skill Registry ({} micro-skills; loaded on demand to save context)\n",
            self.skills.len()
        );
        for (origin, items) in by_origin {
            for s in items {
                out.push_str(&format!(
                    "  - [{}] {} (triggers: {})\n",
                    origin,
                    s.id,
                    s.triggers.join(", ")
                ));
            }
        }
        out.push_str("  Add custom skills as .spark/skills/<name>.md (optional first line: triggers: a, b, c)");
        out
    }
}

fn parse_workspace_skill(id: &str, content: &str) -> (Vec<String>, String) {
    let mut lines = content.lines();
    let first = lines.next().unwrap_or("");
    if let Some(rest) = first.strip_prefix("triggers:") {
        let triggers: Vec<String> = rest
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect();
        let body = lines.collect::<Vec<_>>().join("\n").trim().to_string();
        let hint = truncate_chars(&body, 360);
        return (
            if triggers.is_empty() {
                vec![id.replace('-', " ")]
            } else {
                triggers
            },
            hint,
        );
    }
    (
        vec![id.replace('-', " "), id.to_string()],
        truncate_chars(content.trim(), 360),
    )
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars).collect();
        format!("{}…", prefix.trim_end())
    }
}

fn builtin_micro_skills() -> Vec<MicroSkill> {
    vec![
        MicroSkill {
            id: "ponytail".to_string(),
            triggers: vec!["ponytail", "lazy", "simplest", "minimal", "yagni", "over-engineer"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Delete/reuse before writing. Prefer stdlib/native features over new deps. One clean function over premature layers.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "static-router".to_string(),
            triggers: vec!["static rule", "if statement", "decision router", "zero-llm", "bypass llm"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Use /router add <id> => <pattern> => <response> to persist deterministic 0-LLM rules in .spark/static_rules.json.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "self-tool".to_string(),
            triggers: vec!["create tool", "new tool", "build a tool", "custom tool", "script tool"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Prefer create_tool for reusable deterministic helpers inside the workspace; inspect SHA-256 allowlist pinning via /tools.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "debug-fix".to_string(),
            triggers: vec!["bug", "panic", "crash", "error", "failing test", "broken", "fix"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Reproduce first with read_file/grep/run_command, identify exact root cause, make the smallest targeted edit, and re-verify.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "code-review".to_string(),
            triggers: vec!["review", "audit", "diff", "security", "vulnerability"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Focus on real bugs, boundary checks, symlink/path traversal, error handling, and unverified assumptions. Skip nitpicks.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "refactor-min".to_string(),
            triggers: vec!["refactor", "cleanup", "clean up", "simplify", "tighten"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Preserve public behavior and tests; remove dead code and flatten nesting without changing unrelated files.".to_string(),
            builtin: true,
        },
        MicroSkill {
            id: "obsidian-audit".to_string(),
            triggers: vec!["obsidian", "vault", "orphan note", "backlink", "wiki link"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            hint: "Use obsidian_vault_readonly for read-only vault analysis; never mutate vault notes without explicit approval.".to_string(),
            builtin: true,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_static_router_exact_and_guard_fallback() {
        let mut router = StaticDecisionRouter::new();
        let hit = router.evaluate("PING").expect("exact case-insensitive match");
        assert_eq!(hit.rule_id, "builtin.ping");
        assert!(hit.estimated_tokens_saved > 0);
        assert_eq!(router.telemetry().llm_bypassed, 1);

        // Slash commands never match static router.
        assert!(router.evaluate("/help").is_none());

        // Block keywords escalate to LLM.
        router
            .add_rule(
                "user.deploy".to_string(),
                MatchKind::KeywordsAny,
                vec!["deploy".to_string()],
                "Deploy target is staging.".to_string(),
                vec!["debug".to_string(), "error".to_string()],
                50,
            )
            .unwrap();
        assert!(router.evaluate("where do we deploy?").is_some());
        assert!(router.evaluate("deploy error on staging").is_none());
    }

    #[test]
    fn test_static_router_persistence_roundtrip() {
        let dir = tempdir().unwrap();
        {
            let mut router = StaticDecisionRouter::new();
            router.attach_workspace(dir.path()).unwrap();
            router
                .add_rule(
                    "user.port".to_string(),
                    MatchKind::Exact,
                    vec!["what port".to_string()],
                    "Local server runs on port 11434.".to_string(),
                    vec![],
                    80,
                )
                .unwrap();
        }
        let mut router2 = StaticDecisionRouter::new();
        let loaded = router2.attach_workspace(dir.path()).unwrap();
        assert_eq!(loaded, 1);
        let hit = router2.evaluate("what port").expect("persisted rule loaded");
        assert_eq!(hit.rule_id, "user.port");
        assert!(hit.response.contains("11434"));
    }

    #[test]
    fn test_skill_registry_on_demand_matching() {
        let reg = SkillRegistry::new();
        assert!(reg.match_for_prompt("hello world", 2).is_none());
        let matched = reg
            .match_for_prompt("please fix this failing test in ponytail mode", 2)
            .expect("should match debug-fix and ponytail");
        assert!(matched.contains("[skill:ponytail]"));
        assert!(matched.contains("[skill:debug-fix]"));
    }
}
