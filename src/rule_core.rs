use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sandbox_cmd;
use crate::ToolCall;

/// Deterministic policy effect ordered by strict security precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    MandatoryDeny,
    Deny,
    RequireApproval,
    Allow,
}

impl Effect {
    /// Lower rank wins: MandatoryDeny (0) > Deny (1) > RequireApproval (2) > Allow (3).
    pub fn precedence_rank(self) -> u8 {
        match self {
            Effect::MandatoryDeny => 0,
            Effect::Deny => 1,
            Effect::RequireApproval => 2,
            Effect::Allow => 3,
        }
    }

    pub fn is_denied(self) -> bool {
        matches!(self, Effect::MandatoryDeny | Effect::Deny)
    }
}

/// Typed, JSON-serializable rule condition DSL (inspired by 1agent's declarative JSON rules).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", content = "value", rename_all = "snake_case")]
pub enum Condition {
    All(Vec<Condition>),
    Any(Vec<Condition>),
    Not(Box<Condition>),
    ToolEquals(String),
    ToolClassEquals(String),
    PathPresent(bool),
    PathWithinWorkspace(bool),
    PathIsSensitive(bool),
    PathHasExtension(String),
    ArgBytesExceeds(usize),
    CommandAllowed(bool),
    HasValidApproval(bool),
    BeforeEpochSecs(u64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rule {
    pub id: String,
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub conditions: Vec<Condition>,
    pub effect: Effect,
    pub reason: String,
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub expires_at: Option<u64>,
    #[serde(default)]
    pub depends_on: Vec<String>,
}

fn default_true() -> bool {
    true
}

fn default_version() -> u32 {
    1
}

/// Snapshot of a proposed tool action evaluated at an execution boundary.
#[derive(Debug, Clone)]
pub struct ActionContext {
    pub action_id: String,
    pub tool_name: String,
    pub tool_class: String,
    pub path: Option<String>,
    pub path_within_workspace: bool,
    pub path_is_sensitive: bool,
    pub arg_bytes: usize,
    pub command_allowed: bool,
    pub command_reason: Option<String>,
    pub has_valid_approval: bool,
    pub now_epoch_secs: u64,
}

impl ActionContext {
    pub fn from_tool_call(
        tool_call: &ToolCall,
        workspace_root: &Path,
        has_valid_approval: bool,
    ) -> Self {
        let now = unix_now_secs();
        let tool_class = match tool_call.name.as_str() {
            "write_file" | "edit_file" | "move_file" | "delete_file" | "create_tool"
            | "run_custom_tool" => "mutating",
            "run_command" => "verifier",
            "web_search" => "network_readonly",
            "read_file" | "list_dir" | "grep" | "obsidian_vault_readonly" => "diagnostic_readonly",
            _ => "unknown",
        }
        .to_string();

        let path = tool_call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let (path_within_workspace, path_is_sensitive) = match path.as_deref() {
            Some(p) => {
                let p_obj = Path::new(p);
                let is_abs = p_obj.is_absolute() || p.starts_with('/');
                let has_parent_escape = p_obj
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir));
                let within = !is_abs && !has_parent_escape;
                let sensitive = sandbox_cmd::is_read_denied(p);
                (within, sensitive)
            }
            None => (true, false),
        };

        let arg_bytes = tool_call
            .arguments
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.len())
            .or_else(|| {
                tool_call
                    .arguments
                    .get("new_string")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len())
            })
            .or_else(|| {
                tool_call
                    .arguments
                    .get("python_code")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len())
            })
            .or_else(|| {
                tool_call
                    .arguments
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len())
            })
            .unwrap_or(0);

        let (command_allowed, command_reason) = if tool_call.name == "run_command" {
            let argv: Vec<String> = tool_call
                .arguments
                .get("argv")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let pol = sandbox_cmd::authorize_command(&argv, workspace_root);
            (pol.allowed, Some(pol.reason))
        } else {
            (true, None)
        };

        let canonical_fingerprint = serde_json::json!({
            "tool": &tool_call.name,
            "arguments": &tool_call.arguments,
            "tool_class": &tool_class,
        })
        .to_string();
        let action_id = sandbox_cmd::sha256_hex(canonical_fingerprint.as_bytes())[..16].to_string();

        Self {
            action_id,
            tool_name: tool_call.name.clone(),
            tool_class,
            path,
            path_within_workspace,
            path_is_sensitive,
            arg_bytes,
            command_allowed,
            command_reason,
            has_valid_approval,
            now_epoch_secs: now,
        }
    }

    pub fn context_hash(&self) -> String {
        let payload = serde_json::json!({
            "action_id": &self.action_id,
            "tool_name": &self.tool_name,
            "tool_class": &self.tool_class,
            "path": &self.path,
            "path_within_workspace": self.path_within_workspace,
            "path_is_sensitive": self.path_is_sensitive,
            "arg_bytes": self.arg_bytes,
            "command_allowed": self.command_allowed,
            "has_valid_approval": self.has_valid_approval,
        })
        .to_string();
        sandbox_cmd::sha256_hex(payload.as_bytes())
    }
}

impl Condition {
    pub fn matches(&self, ctx: &ActionContext) -> bool {
        match self {
            Condition::All(list) => list.iter().all(|c| c.matches(ctx)),
            Condition::Any(list) => list.iter().any(|c| c.matches(ctx)),
            Condition::Not(inner) => !inner.matches(ctx),
            Condition::ToolEquals(name) => ctx.tool_name == *name,
            Condition::ToolClassEquals(cls) => ctx.tool_class == *cls,
            Condition::PathPresent(expected) => ctx.path.is_some() == *expected,
            Condition::PathWithinWorkspace(expected) => ctx.path_within_workspace == *expected,
            Condition::PathIsSensitive(expected) => ctx.path_is_sensitive == *expected,
            Condition::PathHasExtension(ext) => ctx
                .path
                .as_deref()
                .and_then(|p| Path::new(p).extension())
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case(ext.trim_start_matches('.')))
                .unwrap_or(false),
            Condition::ArgBytesExceeds(limit) => ctx.arg_bytes > *limit,
            Condition::CommandAllowed(expected) => ctx.command_allowed == *expected,
            Condition::HasValidApproval(expected) => ctx.has_valid_approval == *expected,
            Condition::BeforeEpochSecs(deadline) => ctx.now_epoch_secs < *deadline,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicySet {
    pub version: String,
    pub rules: Vec<Rule>,
}

impl PolicySet {
    /// Built-in fail-closed policy for Local Spark.
    pub fn default_spark_policy() -> Self {
        Self {
            version: "spark-rulecore-v1".to_string(),
            rules: vec![
                Rule {
                    id: "sec_deny_sensitive_path".into(),
                    priority: 1000,
                    enabled: true,
                    scope: "filesystem".into(),
                    conditions: vec![Condition::PathIsSensitive(true)],
                    effect: Effect::MandatoryDeny,
                    reason: "Access to sensitive secret/credential paths is prohibited.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "sec_deny_workspace_escape".into(),
                    priority: 1000,
                    enabled: true,
                    scope: "filesystem".into(),
                    conditions: vec![
                        Condition::PathPresent(true),
                        Condition::PathWithinWorkspace(false),
                    ],
                    effect: Effect::MandatoryDeny,
                    reason: "Absolute paths and '..' traversal outside workspace are prohibited."
                        .into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "sec_deny_oversized_write".into(),
                    priority: 950,
                    enabled: true,
                    scope: "resource".into(),
                    conditions: vec![
                        Condition::ToolClassEquals("mutating".into()),
                        Condition::ArgBytesExceeds(1024 * 1024),
                    ],
                    effect: Effect::MandatoryDeny,
                    reason: "Write payload exceeds 1 MB safety budget.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "sec_deny_blocked_command".into(),
                    priority: 950,
                    enabled: true,
                    scope: "execution".into(),
                    conditions: vec![
                        Condition::ToolEquals("run_command".into()),
                        Condition::CommandAllowed(false),
                    ],
                    effect: Effect::MandatoryDeny,
                    reason: "Command rejected by sandbox_cmd allowlist policy.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "approve_mutating_file_ops".into(),
                    priority: 500,
                    enabled: true,
                    scope: "approval".into(),
                    conditions: vec![
                        Condition::ToolClassEquals("mutating".into()),
                        Condition::HasValidApproval(false),
                    ],
                    effect: Effect::RequireApproval,
                    reason: "Mutating file operations require explicit operator approval.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "approve_allowed_commands".into(),
                    priority: 500,
                    enabled: true,
                    scope: "approval".into(),
                    conditions: vec![
                        Condition::ToolEquals("run_command".into()),
                        Condition::CommandAllowed(true),
                        Condition::HasValidApproval(false),
                    ],
                    effect: Effect::RequireApproval,
                    reason: "Confined command execution requires explicit operator approval."
                        .into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "allow_approved_mutating_or_cmd".into(),
                    priority: 200,
                    enabled: true,
                    scope: "execution".into(),
                    conditions: vec![
                        Condition::Any(vec![
                            Condition::ToolClassEquals("mutating".into()),
                            Condition::ToolEquals("run_command".into()),
                        ]),
                        Condition::HasValidApproval(true),
                    ],
                    effect: Effect::Allow,
                    reason: "Operator-approved workspace action authorized.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "allow_workspace_readonly".into(),
                    priority: 100,
                    enabled: true,
                    scope: "filesystem".into(),
                    conditions: vec![
                        Condition::ToolClassEquals("diagnostic_readonly".into()),
                        Condition::PathWithinWorkspace(true),
                        Condition::PathIsSensitive(false),
                    ],
                    effect: Effect::Allow,
                    reason: "Workspace-scoped read-only diagnostic tool permitted.".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
                Rule {
                    id: "allow_public_web_search".into(),
                    priority: 90,
                    enabled: true,
                    scope: "network".into(),
                    conditions: vec![Condition::ToolClassEquals("network_readonly".into())],
                    effect: Effect::Allow,
                    reason: "Bounded public web search is permitted without workspace access."
                        .into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec![],
                },
            ],
        }
    }

    /// Loads an optional JSON policy overlay from `<workspace>/.spark/rules.json`.
    /// Uses descriptor-relative `PathSandbox` (`openat` + `O_NOFOLLOW`) to reject
    /// intermediate `.spark` or leaf symlinks and validates cyclic rule dependencies.
    pub fn load_workspace_overlay(workspace_root: &Path) -> Result<Option<Self>> {
        let path = workspace_root.join(".spark").join("rules.json");
        if std::fs::symlink_metadata(&path).is_err() {
            return Ok(None);
        }
        let sandbox = crate::PathSandbox::new(workspace_root)?;
        let raw = sandbox
            .read_to_string_bounded(".spark/rules.json", 64 * 1024)
            .map_err(|e| anyhow!("Refusing non-regular or symlinked policy file: {e}"))?;
        let parsed: PolicySet = serde_json::from_str(&raw)?;
        parsed.validate_acyclic()?;
        Ok(Some(parsed))
    }

    /// Validates that `depends_on` references form a DAG (no cycles, no missing targets).
    pub fn validate_acyclic(&self) -> Result<()> {
        let by_id: HashMap<&str, &Rule> = self.rules.iter().map(|r| (r.id.as_str(), r)).collect();
        let mut state: HashMap<&str, u8> = HashMap::new(); // 0=unvisited, 1=visiting, 2=done

        fn dfs<'a>(
            id: &'a str,
            by_id: &HashMap<&'a str, &'a Rule>,
            state: &mut HashMap<&'a str, u8>,
        ) -> Result<()> {
            match state.get(id).copied().unwrap_or(0) {
                1 => return Err(anyhow!("Cyclic rule dependency detected involving '{id}'")),
                2 => return Ok(()),
                _ => {}
            }
            let rule = by_id
                .get(id)
                .ok_or_else(|| anyhow!("Rule depends on unknown rule '{id}'"))?;
            state.insert(id, 1);
            for dep in &rule.depends_on {
                dfs(dep.as_str(), by_id, state)?;
            }
            state.insert(id, 2);
            Ok(())
        }

        for rule in &self.rules {
            dfs(rule.id.as_str(), &by_id, &mut state)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub decision_id: String,
    pub action_id: String,
    pub policy_version: String,
    pub context_hash: String,
    pub matched_rules: Vec<String>,
    pub decision: Effect,
    pub reason: String,
    pub timestamp: u64,
}

/// Deterministic policy evaluation engine with durable JSONL decision ledger.
pub struct RuleCore {
    policy: PolicySet,
    ledger_path: Option<PathBuf>,
    ledger_lock: Mutex<()>,
}

impl RuleCore {
    pub fn with_default_policy() -> Self {
        Self {
            policy: PolicySet::default_spark_policy(),
            ledger_path: None,
            ledger_lock: Mutex::new(()),
        }
    }

    pub fn new(policy: PolicySet, ledger_path: Option<PathBuf>) -> Result<Self> {
        policy.validate_acyclic()?;
        Ok(Self {
            policy,
            ledger_path,
            ledger_lock: Mutex::new(()),
        })
    }

    pub fn summary(&self) -> String {
        let enabled = self.policy.rules.iter().filter(|rule| rule.enabled).count();
        format!(
            "{} · {enabled}/{} enabled · fail-closed precedence · ledger {}",
            self.policy.version,
            self.policy.rules.len(),
            if self.ledger_path.is_some() {
                "on"
            } else {
                "off"
            }
        )
    }

    /// Merges optional workspace overlay rules on top of the immutable built-in security rules.
    /// Built-in MandatoryDeny rules can never be removed by a workspace overlay.
    pub fn attach_workspace(&mut self, workspace_root: &Path) {
        let mut combined = PolicySet::default_spark_policy();
        if let Ok(Some(overlay)) = PolicySet::load_workspace_overlay(workspace_root) {
            let mut merged: BTreeMap<String, Rule> = combined
                .rules
                .into_iter()
                .map(|r| (r.id.clone(), r))
                .collect();
            for rule in overlay.rules {
                let protected = merged
                    .get(&rule.id)
                    .map(|r| r.effect == Effect::MandatoryDeny)
                    .unwrap_or(false);
                if !protected {
                    merged.insert(rule.id.clone(), rule);
                }
            }
            combined.rules = merged.into_values().collect();
            combined.version = format!("{}+{}", combined.version, overlay.version);
        }
        if combined.validate_acyclic().is_ok() {
            self.policy = combined;
        }
        let ledger_dir = workspace_root.join(".spark");
        if std::fs::create_dir_all(&ledger_dir).is_ok() {
            self.ledger_path = Some(ledger_dir.join("decision_ledger.jsonl"));
        }
    }

    /// Evaluates an action against all enabled, non-expired rules using strict precedence:
    /// MandatoryDeny > Deny > RequireApproval > Allow > Default Deny.
    pub fn evaluate(&self, ctx: &ActionContext) -> DecisionRecord {
        let active_rules: Vec<&Rule> = self
            .policy
            .rules
            .iter()
            .filter(|r| {
                r.enabled
                    && r.expires_at
                        .map(|exp| ctx.now_epoch_secs < exp)
                        .unwrap_or(true)
            })
            .collect();

        // First pass: check local conditions for every active rule.
        let mut raw_matched: HashSet<&str> = HashSet::new();
        for r in &active_rules {
            if r.conditions.iter().all(|c| c.matches(ctx)) {
                raw_matched.insert(r.id.as_str());
            }
        }

        // Second pass: keep only rules whose `depends_on` chain also matched.
        let mut matched: Vec<&Rule> = active_rules
            .into_iter()
            .filter(|r| {
                raw_matched.contains(r.id.as_str())
                    && r.depends_on
                        .iter()
                        .all(|dep| raw_matched.contains(dep.as_str()))
            })
            .collect();

        // Deterministic sort: precedence rank ASC, priority DESC, rule id ASC.
        matched.sort_by(|a, b| {
            a.effect
                .precedence_rank()
                .cmp(&b.effect.precedence_rank())
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| a.id.cmp(&b.id))
        });

        let matched_ids: Vec<String> = matched.iter().map(|r| r.id.clone()).collect();
        let (decision, reason) = if let Some(winner) = matched.first() {
            let reason = if winner.id == "sec_deny_blocked_command" {
                ctx.command_reason
                    .clone()
                    .unwrap_or_else(|| winner.reason.clone())
            } else {
                winner.reason.clone()
            };
            (winner.effect, reason)
        } else {
            (
                Effect::Deny,
                format!(
                    "default_deny: no matching allow rule for tool '{}'",
                    ctx.tool_name
                ),
            )
        };

        let context_hash = ctx.context_hash();
        let decision_id_input = format!(
            "{}:{}:{}:{:?}",
            self.policy.version, ctx.action_id, context_hash, decision
        );
        let decision_id = sandbox_cmd::sha256_hex(decision_id_input.as_bytes())[..16].to_string();

        let record = DecisionRecord {
            decision_id,
            action_id: ctx.action_id.clone(),
            policy_version: self.policy.version.clone(),
            context_hash,
            matched_rules: matched_ids,
            decision,
            reason,
            timestamp: ctx.now_epoch_secs,
        };

        self.append_ledger(&record);
        record
    }

    fn append_ledger(&self, record: &DecisionRecord) {
        let Some(path) = &self.ledger_path else {
            return;
        };
        let _guard = match self.ledger_lock.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if let Ok(line) = serde_json::to_string(record) {
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments,
        }
    }

    #[test]
    fn test_default_deny_for_unknown_tool() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let core = RuleCore::with_default_policy();
        let ctx = ActionContext::from_tool_call(
            &call("exfiltrate", serde_json::json!({})),
            ws.path(),
            false,
        );
        let rec = core.evaluate(&ctx);
        assert_eq!(rec.decision, Effect::Deny);
        assert!(rec.reason.contains("default_deny"));
        assert!(rec.matched_rules.is_empty());
        Ok(())
    }

    #[test]
    fn test_mandatory_deny_overrides_allow_and_approval() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let core = RuleCore::with_default_policy();
        // Even with has_valid_approval=true, sensitive .env path MUST be MandatoryDeny.
        let ctx = ActionContext::from_tool_call(
            &call(
                "write_file",
                serde_json::json!({"path": ".env", "content": "SECRET=1"}),
            ),
            ws.path(),
            true,
        );
        let rec = core.evaluate(&ctx);
        assert_eq!(rec.decision, Effect::MandatoryDeny);
        assert!(rec
            .matched_rules
            .contains(&"sec_deny_sensitive_path".to_string()));

        // Absolute path escape MUST be MandatoryDeny.
        let ctx2 = ActionContext::from_tool_call(
            &call("read_file", serde_json::json!({"path": "/etc/passwd"})),
            ws.path(),
            false,
        );
        assert_eq!(core.evaluate(&ctx2).decision, Effect::MandatoryDeny);
        Ok(())
    }

    #[test]
    fn test_mutating_requires_approval_until_approved() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let core = RuleCore::with_default_policy();
        let tc = call(
            "write_file",
            serde_json::json!({"path": "src/ok.rs", "content": "fn main(){}"}),
        );

        let unapproved = ActionContext::from_tool_call(&tc, ws.path(), false);
        assert_eq!(core.evaluate(&unapproved).decision, Effect::RequireApproval);

        let approved = ActionContext::from_tool_call(&tc, ws.path(), true);
        assert_eq!(core.evaluate(&approved).decision, Effect::Allow);
        Ok(())
    }

    #[test]
    fn test_expired_rule_cannot_authorize() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let policy = PolicySet {
            version: "test-v1".into(),
            rules: vec![Rule {
                id: "expired_allow".into(),
                priority: 100,
                enabled: true,
                scope: "test".into(),
                conditions: vec![Condition::ToolEquals("custom_tool".into())],
                effect: Effect::Allow,
                reason: "temporary allow".into(),
                version: 1,
                expires_at: Some(1_000),
                depends_on: vec![],
            }],
        };
        let core = RuleCore::new(policy, None)?;
        let ctx = ActionContext::from_tool_call(
            &call("custom_tool", serde_json::json!({})),
            ws.path(),
            false,
        );
        let rec = core.evaluate(&ctx);
        assert_eq!(
            rec.decision,
            Effect::Deny,
            "expired allow rule must fall back to default deny"
        );
        Ok(())
    }

    #[test]
    fn test_cyclic_dependency_rejected() {
        let policy = PolicySet {
            version: "cyclic".into(),
            rules: vec![
                Rule {
                    id: "a".into(),
                    priority: 1,
                    enabled: true,
                    scope: "test".into(),
                    conditions: vec![],
                    effect: Effect::Allow,
                    reason: "a".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec!["b".into()],
                },
                Rule {
                    id: "b".into(),
                    priority: 1,
                    enabled: true,
                    scope: "test".into(),
                    conditions: vec![],
                    effect: Effect::Allow,
                    reason: "b".into(),
                    version: 1,
                    expires_at: None,
                    depends_on: vec!["a".into()],
                },
            ],
        };
        assert!(policy.validate_acyclic().is_err());
    }

    #[test]
    fn test_determinism_and_durable_ledger() -> Result<()> {
        let ws = tempfile::tempdir()?;
        let ledger = ws.path().join("decision_ledger.jsonl");
        let core = RuleCore::new(PolicySet::default_spark_policy(), Some(ledger.clone()))?;
        let ctx = ActionContext::from_tool_call(
            &call("read_file", serde_json::json!({"path": "Cargo.toml"})),
            ws.path(),
            false,
        );
        let r1 = core.evaluate(&ctx);
        let r2 = core.evaluate(&ctx);
        assert_eq!(r1.decision, Effect::Allow);
        assert_eq!(r1.decision_id, r2.decision_id);
        assert_eq!(r1.context_hash, r2.context_hash);

        let lines: Vec<String> = std::fs::read_to_string(&ledger)?
            .lines()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(lines.len(), 2);
        Ok(())
    }
}
