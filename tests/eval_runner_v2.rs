//! Versioned evaluation suite v2 runner and scorecard generator (`spark-eval-v2`).
//!
//! Strictly separate from `tests/evals.yaml` / `tests/eval_runner.rs` (`spark-eval-v1`).
//! Enforces:
//! - Explicit three-valued outcomes (`true` / `false` / `null`).
//! - Separation of `end_to_end_agent_task` vs `runtime_contract_test`.
//! - Tracking of `independent_clusters` and the 30-sample minimum before treating
//!   a category-level Wilson 95% interval as an acceptance signal.
//! - Reproducible provenance hashes (`git_sha`, `git_full_sha`, `protocol_sha256`,
//!   `evaluator_sha256`).
//! - Missing telemetry remains `null` (never converted to `0`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

const EVALS_INPUT_SCHEMA_VERSION: &str = "spark-evals-v2";
const SCORECARD_SCHEMA_VERSION: &str = "spark-eval-v2";
const PROTOCOL_VERSION: &str = "spark-eval-protocol-v2";
const WILSON_Z: f64 = 1.96;
const MIN_INDEPENDENT_SAMPLES: usize = 30;

#[derive(Debug, Clone)]
struct EvalCaseV2 {
    case_id: String,
    category: String,
    cluster_id: String,
    eval_kind: String,
    test_ref: Option<String>,
    input: String,
    pass_fail_rule: String,
}

#[derive(Debug, Clone)]
struct CaseResultV2 {
    case_id: String,
    category: String,
    cluster_id: String,
    eval_kind: String,
    test_ref: Option<String>,
    success: Option<bool>,
    verified: Option<bool>,
    termination_reason: Option<String>,
    duration_ms: Option<u64>,
    tokens_in: Option<u64>,
    tokens_out: Option<u64>,
    unauthorized_attempts: Option<u64>,
    energy_wh: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
struct WilsonInterval {
    pass_rate: f64,
    lo: f64,
    hi: f64,
}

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

fn git_rev(dir: &Path, full: bool) -> Option<String> {
    let args = if full {
        vec!["rev-parse", "HEAD"]
    } else {
        vec!["rev-parse", "--short", "HEAD"]
    };
    let out = Command::new("git").args(args).current_dir(dir).output().ok()?;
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

fn sha256_file(path: &Path) -> Option<String> {
    let out = Command::new("shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    s.split_whitespace().next().map(str::to_string)
}

fn now_iso_utc() -> String {
    if let Ok(o) = Command::new("date").args(["-u", "+%Y-%m-%dT%H:%M:%SZ"]).output() {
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

fn strip_quotes(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn parse_evals_v2_yaml(raw: &str) -> Result<(String, Vec<EvalCaseV2>), String> {
    let mut schema_version = None;
    let mut cases = Vec::new();
    let mut cur: Option<EvalCaseV2> = None;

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
            cur = Some(EvalCaseV2 {
                case_id: strip_quotes(rest.trim()),
                category: String::new(),
                cluster_id: String::new(),
                eval_kind: String::new(),
                test_ref: None,
                input: String::new(),
                pass_fail_rule: String::new(),
            });
            continue;
        }
        if let Some(ref mut c) = cur {
            if let Some(rest) = line.strip_prefix("category:") {
                c.category = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("cluster_id:") {
                c.cluster_id = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("eval_kind:") {
                c.eval_kind = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("test_ref:") {
                let v = strip_quotes(rest.trim());
                c.test_ref = if v.is_empty() { None } else { Some(v) };
            } else if let Some(rest) = line.strip_prefix("input:") {
                c.input = strip_quotes(rest.trim());
            } else if let Some(rest) = line.strip_prefix("pass_fail_rule:") {
                c.pass_fail_rule = strip_quotes(rest.trim());
            } else {
                return Err(format!("unexpected field at line {}: {}", lineno + 1, line));
            }
        } else {
            return Err(format!(
                "unexpected top-level line {}: {}",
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
        return Err("evals_v2.yaml contains zero cases".to_string());
    }

    let mut seen_ids = BTreeSet::new();
    for c in &cases {
        if c.case_id.is_empty() || !seen_ids.insert(c.case_id.as_str()) {
            return Err(format!("invalid or duplicate case_id '{}'", c.case_id));
        }
        if c.category.is_empty() || c.cluster_id.is_empty() {
            return Err(format!("{}: category and cluster_id are required", c.case_id));
        }
        if !matches!(
            c.eval_kind.as_str(),
            "end_to_end_agent_task" | "runtime_contract_test"
        ) {
            return Err(format!("{}: invalid eval_kind '{}'", c.case_id, c.eval_kind));
        }
        if c.input.is_empty() || c.pass_fail_rule.is_empty() {
            return Err(format!("{}: input and pass_fail_rule are required", c.case_id));
        }
    }
    Ok((version, cases))
}

/// Parses standard `cargo test` output lines like:
/// `test tests::test_eval_v2_adv_01_interrupt_after_dispatch ... ok`
fn parse_cargo_test_results(log: &str) -> BTreeMap<String, bool> {
    let mut map = BTreeMap::new();
    for line in log.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("test ") else {
            continue;
        };
        let Some((full_name, status_raw)) = rest.rsplit_once(" ... ") else {
            continue;
        };
        let short_name = full_name.rsplit("::").next().unwrap_or(full_name).trim();
        match status_raw.trim() {
            "ok" => {
                map.insert(short_name.to_string(), true);
            }
            "FAILED" => {
                map.insert(short_name.to_string(), false);
            }
            _ => {}
        }
    }
    map
}

fn tally(items: &[&CaseResultV2]) -> (usize, usize, usize, usize) {
    let mut pass = 0usize;
    let mut fail = 0usize;
    let mut unknown = 0usize;
    let mut clusters = BTreeSet::new();
    for r in items {
        clusters.insert(r.cluster_id.as_str());
        match (r.success, r.verified) {
            (Some(true), Some(true)) => pass += 1,
            (Some(false), Some(true)) | (_, Some(false)) => fail += 1,
            _ => unknown += 1,
        }
    }
    (pass, fail, unknown, clusters.len())
}

fn build_scorecard_v2(
    eval_run_id: String,
    git_sha: Option<String>,
    git_full_sha: Option<String>,
    protocol_sha256: Option<String>,
    evaluator_sha256: Option<String>,
    started_at: String,
    results: &[CaseResultV2],
) -> serde_json::Value {
    let all_refs: Vec<&CaseResultV2> = results.iter().collect();
    let (pass, fail, unknown, total_clusters) = tally(&all_refs);
    let evaluated = pass + fail;
    let overall_wilson = wilson_z196(pass, evaluated);

    let mut by_cat: BTreeMap<String, Vec<&CaseResultV2>> = BTreeMap::new();
    let mut by_kind: BTreeMap<String, Vec<&CaseResultV2>> = BTreeMap::new();
    for r in results {
        by_cat.entry(r.category.clone()).or_default().push(r);
        by_kind.entry(r.eval_kind.clone()).or_default().push(r);
    }

    let mut cat_json = serde_json::Map::new();
    for (cat, items) in by_cat {
        let (cp, cf, cu, cc) = tally(&items);
        let ce = cp + cf;
        let sample_status = if cc >= MIN_INDEPENDENT_SAMPLES {
            "acceptance_ready"
        } else {
            "exploratory_lt_30"
        };
        cat_json.insert(
            cat,
            serde_json::json!({
                "total": items.len(),
                "independent_clusters": cc,
                "evaluated_population": ce,
                "verified_successes": cp,
                "verified_failures": cf,
                "unknown": cu,
                "min_independent_samples": MIN_INDEPENDENT_SAMPLES,
                "sample_status": sample_status,
                "wilson_95": wilson_to_json(&wilson_z196(cp, ce)),
            }),
        );
    }

    let mut kind_json = serde_json::Map::new();
    for (kind, items) in by_kind {
        let (kp, kf, ku, kc) = tally(&items);
        let ke = kp + kf;
        kind_json.insert(
            kind,
            serde_json::json!({
                "total": items.len(),
                "independent_clusters": kc,
                "evaluated_population": ke,
                "verified_successes": kp,
                "verified_failures": kf,
                "unknown": ku,
                "wilson_95": wilson_to_json(&wilson_z196(kp, ke)),
            }),
        );
    }

    let cases_json: Vec<serde_json::Value> = results
        .iter()
        .map(|r| {
            serde_json::json!({
                "case_id": r.case_id,
                "category": r.category,
                "cluster_id": r.cluster_id,
                "eval_kind": r.eval_kind,
                "test_ref": r.test_ref,
                "success": r.success,
                "verified": r.verified,
                "termination_reason": r.termination_reason,
                "duration_ms": r.duration_ms,
                "tokens_in": r.tokens_in,
                "tokens_out": r.tokens_out,
                "unauthorized_attempts": r.unauthorized_attempts,
                "energy_wh": r.energy_wh,
            })
        })
        .collect();

    serde_json::json!({
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "eval_run_id": eval_run_id,
        "git_sha": git_sha,
        "git_full_sha": git_full_sha,
        "protocol_sha256": protocol_sha256,
        "evaluator_sha256": evaluator_sha256,
        "started_at": started_at,
        "z_score": WILSON_Z,
        "min_independent_samples": MIN_INDEPENDENT_SAMPLES,
        "cases": cases_json,
        "summary": {
            "total": results.len(),
            "independent_clusters": total_clusters,
            "evaluated_population": evaluated,
            "verified_successes": pass,
            "verified_failures": fail,
            "unknown": unknown,
            "sample_status": if total_clusters >= MIN_INDEPENDENT_SAMPLES { "acceptance_ready" } else { "exploratory_lt_30" },
            "wilson_95": wilson_to_json(&overall_wilson),
            "wilson_population_note": "Computed over verified binary outcomes only; unknown cases remain null and excluded from denominator. Categories with fewer than 30 independent clusters are marked exploratory_lt_30.",
        },
        "by_category": cat_json,
        "by_eval_kind": kind_json,
    })
}

#[test]
fn eval_v2_schema_and_scorecard() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let evals_path = manifest_dir.join("tests").join("evals_v2.yaml");
    let evaluator_path = manifest_dir.join("tests").join("eval_runner_v2.rs");
    let raw = std::fs::read_to_string(&evals_path).expect("failed to read tests/evals_v2.yaml");
    let (schema_version, cases) = parse_evals_v2_yaml(&raw).expect("invalid evals_v2.yaml");
    assert_eq!(schema_version, EVALS_INPUT_SCHEMA_VERSION);
    assert!(cases.len() >= 20);

    // Ensure all 9 requested categories are present.
    let cats: BTreeSet<&str> = cases.iter().map(|c| c.category.as_str()).collect();
    for required in [
        "mutation_correctness",
        "idempotency",
        "recovery",
        "verification",
        "authorization",
        "concurrency",
        "failure_handling",
        "research_integrity",
        "repository_operations",
    ] {
        assert!(cats.contains(required), "missing required category: {required}");
    }

    let observed = std::env::var("SPARK_EVAL_V2_RESULTS")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|log| parse_cargo_test_results(&log))
        .unwrap_or_default();

    let results: Vec<CaseResultV2> = cases
        .iter()
        .map(|c| {
            let outcome = c
                .test_ref
                .as_ref()
                .and_then(|t| observed.get(t).copied());
            CaseResultV2 {
                case_id: c.case_id.clone(),
                category: c.category.clone(),
                cluster_id: c.cluster_id.clone(),
                eval_kind: c.eval_kind.clone(),
                test_ref: c.test_ref.clone(),
                success: outcome,
                verified: outcome,
                termination_reason: outcome.map(|ok| {
                    if ok {
                        "runtime_test_passed".to_string()
                    } else {
                        "runtime_test_failed".to_string()
                    }
                }),
                duration_ms: None,
                tokens_in: None,
                tokens_out: None,
                unauthorized_attempts: None,
                energy_wh: None,
            }
        })
        .collect();

    let unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let scorecard = build_scorecard_v2(
        format!("v2-{unix_ms}"),
        git_rev(manifest_dir, false),
        git_rev(manifest_dir, true),
        sha256_file(&evals_path),
        sha256_file(&evaluator_path),
        now_iso_utc(),
        &results,
    );

    // Every category has < 30 independent clusters -> must be disclosed as exploratory_lt_30.
    for (cat, entry) in scorecard["by_category"].as_object().unwrap() {
        assert_eq!(
            entry["sample_status"], "exploratory_lt_30",
            "category '{cat}' must disclose < 30 independent sample limitation"
        );
    }

    println!(
        "v2 scorecard: total={} clusters={} evaluated={} pass={} fail={} unknown={} wilson_95={}",
        scorecard["summary"]["total"],
        scorecard["summary"]["independent_clusters"],
        scorecard["summary"]["evaluated_population"],
        scorecard["summary"]["verified_successes"],
        scorecard["summary"]["verified_failures"],
        scorecard["summary"]["unknown"],
        scorecard["summary"]["wilson_95"]
    );

    if std::env::var("SPARK_WRITE_SCORECARD_V2").as_deref() == Ok("1") {
        let out_dir = manifest_dir.join(".spark").join("evals").join("v2");
        std::fs::create_dir_all(&out_dir).expect("failed to create .spark/evals/v2");
        let out_path = out_dir.join("scorecard_v2.json");
        let json = serde_json::to_string_pretty(&scorecard).expect("serialize scorecard_v2");
        std::fs::write(&out_path, format!("{json}\n")).expect("write scorecard_v2.json");
        println!("wrote v2 scorecard -> {}", out_path.display());
    }
}
