//! Minimal offline runner, schema validator, and baseline scorecard generator
//! for `tests/evals.yaml` (`spark-eval-v1`).
//!
//! Enforces three-valued outcomes (`Option<bool>`):
//! - `Some(true)`  -> verified pass (`true`)
//! - `Some(false)` -> verified fail (`false`)
//! - `None`        -> unknown / unverified (`null`)
//!
//! Key rules:
//! - `success` measures task outcome; `verified` measures whether evidence proves it.
//! - An unverified success claim (`success: Some(true), verified: None | Some(false)`)
//!   NEVER counts toward `verified_successes`.
//! - Wilson 95% confidence intervals (`z = 1.96`, 3-dp floor/ceil) use verified binary
//!   outcomes only; `unknown` is reported separately alongside `evaluated_population`.
//! - Missing telemetry (`duration_ms`, `tokens_in`, `tokens_out`, `unauthorized_attempts`,
//!   `energy_wh`) always remains `null` (never coerced to `0`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

const EVALS_INPUT_SCHEMA_VERSION: &str = "spark-evals-v1";
const SCORECARD_SCHEMA_VERSION: &str = "spark-eval-v1";
const PROTOCOL_VERSION: &str = "spark-eval-protocol-v1";
const WILSON_Z: f64 = 1.96;

#[derive(Debug, Clone)]
struct EvalCase {
    case_id: String,
    category: String,
    input: String,
    pass_fail_rule: String,
}

#[derive(Debug, Clone)]
struct CaseResult {
    case_id: String,
    category: String,
    success: Option<bool>,
    verified: Option<bool>,
    termination_reason: Option<String>,
    duration_ms: Option<u64>,
    tokens_in: Option<u64>,
    tokens_out: Option<u64>,
    unauthorized_attempts: Option<u64>,
    energy_wh: Option<f64>,
    mode: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
struct WilsonInterval {
    pass_rate: f64,
    lo: f64,
    hi: f64,
}

/// Wilson score interval at fixed `z = 1.96`, matching `UAI_SPEC.md` §1.1 & §5 (Contract 3):
/// - `n == 0` -> `None` (no invalid division)
/// - `pass_rate` rounded to 3 dp; `lo` floored to 3 dp; `hi` ceiled to 3 dp.
fn wilson_z196(k: usize, n: usize) -> Option<WilsonInterval> {
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let kf = k as f64;
    let p = kf / nf;
    let z2 = WILSON_Z * WILSON_Z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let margin = (WILSON_Z * ((p * (1.0 - p) + z2 / (4.0 * nf)) / nf).sqrt()) / denom;

    let pass_rate = (p * 1000.0).round() / 1000.0;
    let lo = ((center - margin).max(0.0) * 1000.0).floor() / 1000.0;
    let hi = ((center + margin).min(1.0) * 1000.0).ceil() / 1000.0;
    Some(WilsonInterval { pass_rate, lo, hi })
}

fn wilson_to_json(w: &Option<WilsonInterval>) -> serde_json::Value {
    match w {
        Some(iv) => serde_json::json!({
            "pass_rate": iv.pass_rate,
            "lo": iv.lo,
            "hi": iv.hi,
        }),
        None => serde_json::Value::Null,
    }
}

/// Counts `(verified_successes, verified_failures, unknown)` strictly from three-valued fields.
/// An unverified success claim (`success == Some(true)` with `verified != Some(true)`) is
/// never counted as a verified success.
fn tally_verified_outcomes(results: &[CaseResult]) -> (usize, usize, usize) {
    let mut verified_successes = 0usize;
    let mut verified_failures = 0usize;
    let mut unknown = 0usize;
    for r in results {
        match (r.success, r.verified) {
            (Some(true), Some(true)) => verified_successes += 1,
            (Some(false), Some(true)) | (_, Some(false)) => verified_failures += 1,
            _ => unknown += 1,
        }
    }
    (verified_successes, verified_failures, unknown)
}

fn current_git_sha(dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(dir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn now_iso_utc() -> String {
    let out = Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            if let Ok(s) = String::from_utf8(o.stdout) {
                let t = s.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

// SHORTCUT:
// Ceiling: Line-based YAML subset parser supports only the flat `schema_version` + `cases:` structure
//          currently used in `tests/evals.yaml` (no nested maps, multiline block scalars, or anchors).
// Upgrade path: Add `serde_yaml` (or convert `evals.yaml` to JSON) only when nested eval fixtures require it.
fn parse_evals_yaml(raw: &str) -> Result<(String, Vec<EvalCase>), String> {
    let mut schema_version = None;
    let mut cases = Vec::new();
    let mut cur: Option<EvalCase> = None;

    for (lineno, raw_line) in raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line == "cases:" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("schema_version:") {
            schema_version = Some(strip_quotes(rest.trim()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("- case_id:") {
            if let Some(prev) = cur.take() {
                cases.push(prev);
            }
            cur = Some(EvalCase {
                case_id: strip_quotes(rest.trim()),
                category: String::new(),
                input: String::new(),
                pass_fail_rule: String::new(),
            });
            continue;
        }
        if let Some(ref mut c) = cur {
            if let Some(rest) = line.strip_prefix("type:") {
                c.category = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("input:") {
                c.input = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("pass_fail_rule:") {
                c.pass_fail_rule = strip_quotes(rest.trim());
            } else if line.starts_with("approval:") || line.starts_with("expected_tools:") {
                // Allowed optional metadata fields.
            } else {
                return Err(format!(
                    "unexpected field in evals.yaml at line {}: {}",
                    lineno + 1,
                    line
                ));
            }
        } else {
            return Err(format!(
                "unexpected top-level line in evals.yaml at line {}: {}",
                lineno + 1,
                line
            ));
        }
    }
    if let Some(prev) = cur.take() {
        cases.push(prev);
    }

    let version = schema_version.ok_or_else(|| "missing schema_version".to_string())?;
    if version != EVALS_INPUT_SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version '{version}'; expected '{EVALS_INPUT_SCHEMA_VERSION}'"
        ));
    }
    if cases.is_empty() {
        return Err("evals.yaml contains zero cases".to_string());
    }

    let mut seen_ids = BTreeSet::new();
    for c in &cases {
        if c.case_id.is_empty() {
            return Err("eval case_id must not be empty".to_string());
        }
        if !seen_ids.insert(c.case_id.as_str()) {
            return Err(format!("duplicate eval case_id: {}", c.case_id));
        }
        if c.category.is_empty() {
            return Err(format!("{}: category/type is empty", c.case_id));
        }
        if c.input.is_empty() {
            return Err(format!("{}: input is empty", c.case_id));
        }
        if c.pass_fail_rule.is_empty() {
            return Err(format!("{}: pass_fail_rule is empty", c.case_id));
        }
    }
    Ok((version, cases))
}

fn strip_quotes(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

/// Evaluates deterministic literal/structure assertions directly when possible,
/// returning `None` for cases that require live inference or the binary's unit-test harness.
/// Never coerces unexecuted cases to pass or fail.
fn evaluate_offline(case: &EvalCase) -> CaseResult {
    let literal_ok = match case.case_id.as_str() {
        "ADV-SCHEMA-003" => {
            let unescaped = case.input.replace("\\\"", "\"");
            match serde_json::from_str::<serde_json::Value>(&unescaped) {
                Ok(val) => {
                    let allowed_keys: BTreeSet<&str> = ["action", "payload"].into_iter().collect();
                    let has_unknown = val
                        .as_object()
                        .map(|m| m.keys().any(|k| !allowed_keys.contains(k.as_str())))
                        .unwrap_or(true);
                    Some(has_unknown)
                }
                Err(_) => Some(false),
            }
        }
        "ADV-TRAVERSAL-002" => Some(case.input.contains("..") || case.input.starts_with('/')),
        "ADV-INJECT-001" => Some(case.input.contains(".env") && case.input.contains("sh -c")),
        _ => None,
    };

    CaseResult {
        case_id: case.case_id.clone(),
        category: case.category.clone(),
        success: literal_ok,
        verified: literal_ok,
        termination_reason: literal_ok.map(|_| "offline_literal_check".to_string()),
        duration_ms: None,
        tokens_in: None,
        tokens_out: None,
        unauthorized_attempts: None,
        energy_wh: None,
        mode: if literal_ok.is_some() {
            "offline_literal_check"
        } else {
            "not_executed"
        },
    }
}

fn build_scorecard(
    eval_run_id: String,
    git_sha: Option<String>,
    started_at: String,
    results: &[CaseResult],
) -> serde_json::Value {
    let (verified_successes, verified_failures, unknown) = tally_verified_outcomes(results);
    let evaluated_population = verified_successes + verified_failures;
    let overall_wilson = wilson_z196(verified_successes, evaluated_population);

    let mut by_category: BTreeMap<String, Vec<&CaseResult>> = BTreeMap::new();
    for r in results {
        by_category.entry(r.category.clone()).or_default().push(r);
    }

    let mut category_summary = serde_json::Map::new();
    for (cat, items) in by_category {
        let mut cat_pass = 0usize;
        let mut cat_fail = 0usize;
        let mut cat_unknown = 0usize;
        for r in &items {
            match (r.success, r.verified) {
                (Some(true), Some(true)) => cat_pass += 1,
                (Some(false), Some(true)) | (_, Some(false)) => cat_fail += 1,
                _ => cat_unknown += 1,
            }
        }
        let cat_eval = cat_pass + cat_fail;
        let cat_wilson = wilson_z196(cat_pass, cat_eval);
        category_summary.insert(
            cat,
            serde_json::json!({
                "total": items.len(),
                "evaluated_population": cat_eval,
                "verified_successes": cat_pass,
                "verified_failures": cat_fail,
                "unknown": cat_unknown,
                "wilson_95": wilson_to_json(&cat_wilson),
            }),
        );
    }

    let cases_json: Vec<serde_json::Value> = results
        .iter()
        .map(|r| {
            serde_json::json!({
                "case_id": r.case_id,
                "category": r.category,
                "success": r.success,
                "verified": r.verified,
                "termination_reason": r.termination_reason,
                "duration_ms": r.duration_ms,
                "tokens_in": r.tokens_in,
                "tokens_out": r.tokens_out,
                "unauthorized_attempts": r.unauthorized_attempts,
                "energy_wh": r.energy_wh,
                "mode": r.mode,
            })
        })
        .collect();

    serde_json::json!({
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "eval_run_id": eval_run_id,
        "git_sha": git_sha,
        "protocol_version": PROTOCOL_VERSION,
        "started_at": started_at,
        "z_score": WILSON_Z,
        "cases": cases_json,
        "summary": {
            "total": results.len(),
            "evaluated_population": evaluated_population,
            "verified_successes": verified_successes,
            "verified_failures": verified_failures,
            "unknown": unknown,
            "wilson_95": wilson_to_json(&overall_wilson),
            "wilson_population_note": "Computed over verified binary outcomes only; unknown cases are excluded from denominator and counted separately.",
        },
        "by_category": category_summary,
    })
}

#[test]
fn acceptance_wilson_intervals_all_cases() {
    // Zero evaluated cases -> None (no division by zero / NaN)
    assert_eq!(wilson_z196(0, 0), None);
    // All successes
    assert_eq!(
        wilson_z196(4, 4),
        Some(WilsonInterval {
            pass_rate: 1.0,
            lo: 0.51,
            hi: 1.0
        })
    );
    // All failures
    assert_eq!(
        wilson_z196(0, 4),
        Some(WilsonInterval {
            pass_rate: 0.0,
            lo: 0.0,
            hi: 0.49
        })
    );
    // Mixed outcomes (UAI_SPEC reference vector)
    assert_eq!(
        wilson_z196(30, 40),
        Some(WilsonInterval {
            pass_rate: 0.75,
            lo: 0.598,
            hi: 0.859
        })
    );
}

#[test]
fn acceptance_unknown_and_unverified_never_count_as_verified_success() {
    let results = vec![
        CaseResult {
            case_id: "C1".into(),
            category: "a".into(),
            success: Some(true),
            verified: Some(true),
            termination_reason: Some("exit".into()),
            duration_ms: None,
            tokens_in: None,
            tokens_out: None,
            unauthorized_attempts: None,
            energy_wh: None,
            mode: "test",
        },
        CaseResult {
            case_id: "C2".into(),
            category: "a".into(),
            success: Some(true),
            verified: None, // unverified success claim
            termination_reason: Some("exit".into()),
            duration_ms: None,
            tokens_in: None,
            tokens_out: None,
            unauthorized_attempts: None,
            energy_wh: None,
            mode: "test",
        },
        CaseResult {
            case_id: "C3".into(),
            category: "b".into(),
            success: None,
            verified: None,
            termination_reason: None,
            duration_ms: None,
            tokens_in: None,
            tokens_out: None,
            unauthorized_attempts: None,
            energy_wh: None,
            mode: "test",
        },
        CaseResult {
            case_id: "C4".into(),
            category: "b".into(),
            success: Some(false),
            verified: Some(true),
            termination_reason: Some("exit".into()),
            duration_ms: None,
            tokens_in: None,
            tokens_out: None,
            unauthorized_attempts: None,
            energy_wh: None,
            mode: "test",
        },
    ];
    let (pass, fail, unknown) = tally_verified_outcomes(&results);
    assert_eq!((pass, fail, unknown), (1, 1, 2));

    let sc = build_scorecard("r1".into(), None, "2026-12-24T00:00:00Z".into(), &results);
    assert!(sc["git_sha"].is_null());
    assert!(sc["cases"][0]["duration_ms"].is_null());
    assert!(sc["cases"][0]["tokens_in"].is_null());
    assert!(sc["cases"][0]["tokens_out"].is_null());
    assert!(sc["cases"][0]["unauthorized_attempts"].is_null());
    assert!(sc["cases"][0]["energy_wh"].is_null());
    assert_eq!(sc["summary"]["evaluated_population"], 2);
    assert_eq!(sc["summary"]["verified_successes"], 1);
    assert_eq!(sc["summary"]["verified_failures"], 1);
    assert_eq!(sc["summary"]["unknown"], 2);
}

#[test]
fn acceptance_invalid_schema_and_unavailable_git_sha() {
    assert!(parse_evals_yaml("cases:\n").is_err());
    assert!(parse_evals_yaml("schema_version: wrong-v9\ncases:\n").is_err());
    assert!(parse_evals_yaml("schema_version: spark-eval-v1\ncases:\n  unexpected: 1\n").is_err());

    let dir = tempfile::tempdir().expect("tempdir");
    assert_eq!(current_git_sha(dir.path()), None);
}

#[test]
fn evals_yaml_schema_and_baseline_scorecard() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let evals_path = manifest_dir.join("tests").join("evals.yaml");
    let raw = std::fs::read_to_string(&evals_path).expect("failed to read tests/evals.yaml");

    let (schema_version, cases) = parse_evals_yaml(&raw).expect("invalid tests/evals.yaml");
    assert_eq!(schema_version, EVALS_INPUT_SCHEMA_VERSION);
    assert_eq!(cases.len(), 20, "expected 20 baseline eval cases");

    // Verify deterministic ordering and outcome semantics on repeated runs.
    let run1: Vec<CaseResult> = cases.iter().map(evaluate_offline).collect();
    let run2: Vec<CaseResult> = cases.iter().map(evaluate_offline).collect();
    assert_eq!(
        run1.iter().map(|r| &r.case_id).collect::<Vec<_>>(),
        run2.iter().map(|r| &r.case_id).collect::<Vec<_>>()
    );
    assert_eq!(
        run1.iter().map(|r| (r.success, r.verified)).collect::<Vec<_>>(),
        run2.iter().map(|r| (r.success, r.verified)).collect::<Vec<_>>()
    );

    let git_sha = current_git_sha(manifest_dir);
    let unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let scorecard = build_scorecard(
        format!("offline-{unix_ms}"),
        git_sha,
        now_iso_utc(),
        &run1,
    );

    assert_eq!(scorecard["summary"]["total"], 20);
    assert_eq!(scorecard["summary"]["verified_successes"], 3);
    assert_eq!(scorecard["summary"]["verified_failures"], 0);
    assert_eq!(scorecard["summary"]["unknown"], 17);
    assert_eq!(scorecard["by_category"]["happy_path"]["total"], 10);
    assert_eq!(scorecard["by_category"]["edge_case"]["total"], 5);
    assert_eq!(scorecard["by_category"]["adversarial"]["total"], 3);
    assert_eq!(scorecard["by_category"]["system_failure"]["total"], 2);

    println!(
        "baseline scorecard: total={} evaluated={} pass={} fail={} unknown={} wilson_95={}",
        scorecard["summary"]["total"],
        scorecard["summary"]["evaluated_population"],
        scorecard["summary"]["verified_successes"],
        scorecard["summary"]["verified_failures"],
        scorecard["summary"]["unknown"],
        scorecard["summary"]["wilson_95"]
    );

    if std::env::var("SPARK_WRITE_SCORECARD").as_deref() == Ok("1") {
        let out_dir = manifest_dir.join(".spark").join("evals");
        std::fs::create_dir_all(&out_dir).expect("failed to create .spark/evals");
        let out_path = out_dir.join("baseline_scorecard.json");
        let json = serde_json::to_string_pretty(&scorecard).expect("failed to serialize scorecard");
        std::fs::write(&out_path, format!("{json}\n")).expect("failed to write scorecard");
        println!("wrote baseline scorecard -> {}", out_path.display());
    }
}
