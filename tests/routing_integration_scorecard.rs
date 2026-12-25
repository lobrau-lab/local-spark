//! Separate Step 6F live routing integration scorecard (`spark-routing-integration-v1`).
//!
//! Keeps `tests/routing_eval_runner.rs`, `tests/evals.yaml`, `tests/evals_v2.yaml`,
//! and `.spark/evals/baseline_scorecard.json` completely untouched.
//! Never fabricates measurements or converts missing values to `0`.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

const SCHEMA_VERSION: &str = "spark-routing-integration-v1";
const POLICY_VERSION: &str = "spark-router-policy-v1";

fn git_sha(dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(dir)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8(out.stdout).ok())
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_integration_scorecard(records: &[serde_json::Value], sha: Option<String>) -> serde_json::Value {
    let mut routes_dispatched = 0usize;
    let mut verified_successes = 0usize;
    let mut verified_failures = 0usize;
    let mut unknown_outcomes = 0usize;
    let mut backend_dist: BTreeMap<String, usize> = BTreeMap::new();
    let mut mem_errs: Vec<f64> = Vec::new();
    let mut lat_errs: Vec<f64> = Vec::new();
    let mut tokens_in_sum: u64 = 0;
    let mut tokens_in_count: usize = 0;
    let mut tokens_out_sum: u64 = 0;
    let mut tokens_out_count: usize = 0;
    let mut energy_sum: f64 = 0.0;
    let mut energy_count: usize = 0;

    for r in records {
        if r.get("selected_backend").and_then(|v| v.as_str()).is_some()
            && r.get("observed_latency_ms").and_then(|v| v.as_f64()).is_some()
        {
            routes_dispatched += 1;
        }
        if let Some(b) = r.get("selected_backend").and_then(|v| v.as_str()) {
            *backend_dist.entry(b.to_string()).or_default() += 1;
        }
        match r.get("verified_outcome").and_then(|v| v.as_bool()) {
            Some(true) => verified_successes += 1,
            Some(false) => verified_failures += 1,
            None => unknown_outcomes += 1,
        }
        if let (Some(pred), Some(obs)) = (
            r.get("predicted_memory_bytes").and_then(|v| v.as_u64()),
            r.get("observed_memory_bytes").and_then(|v| v.as_u64()),
        ) {
            mem_errs.push((pred as f64 - obs as f64).abs());
        }
        if let (Some(pred), Some(obs)) = (
            r.get("predicted_latency_ms").and_then(|v| v.as_f64()),
            r.get("observed_latency_ms").and_then(|v| v.as_f64()),
        ) {
            lat_errs.push((pred - obs).abs());
        }
        if let Some(ti) = r.get("tokens_in").and_then(|v| v.as_u64()) {
            tokens_in_sum = tokens_in_sum.saturating_add(ti);
            tokens_in_count += 1;
        }
        if let Some(to) = r.get("tokens_out").and_then(|v| v.as_u64()) {
            tokens_out_sum = tokens_out_sum.saturating_add(to);
            tokens_out_count += 1;
        }
        if let Some(ewh) = r.get("energy_wh").and_then(|v| v.as_f64()) {
            energy_sum += ewh;
            energy_count += 1;
        }
    }

    let opt_mean = |xs: &[f64]| -> serde_json::Value {
        if xs.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::json!(xs.iter().sum::<f64>() / xs.len() as f64)
        }
    };

    serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "routing_policy_version": POLICY_VERSION,
        "git_sha": sha,
        "routes_attempted": records.len(),
        "routes_dispatched": routes_dispatched,
        "verified_successes": verified_successes,
        "verified_failures": verified_failures,
        "unknown_outcomes": unknown_outcomes,
        "backend_distribution": backend_dist,
        "memory_prediction_error_bytes": opt_mean(&mem_errs),
        "latency_prediction_error_ms": opt_mean(&lat_errs),
        "tokens_in_total": if tokens_in_count == 0 { serde_json::Value::Null } else { serde_json::json!(tokens_in_sum) },
        "tokens_out_total": if tokens_out_count == 0 { serde_json::Value::Null } else { serde_json::json!(tokens_out_sum) },
        "energy_wh_total": if energy_count == 0 { serde_json::Value::Null } else { serde_json::json!(energy_sum) },
        "superiority_claim_allowed": false,
    })
}

#[test]
fn routing_integration_scorecard_contract() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let log_path = manifest_dir.join(".spark/routing/decisions.jsonl");
    let records: Vec<serde_json::Value> = if log_path.exists() {
        std::fs::read_to_string(&log_path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    } else {
        Vec::new()
    };
    let sc = build_integration_scorecard(&records, git_sha(manifest_dir));
    assert_eq!(sc["schema_version"], SCHEMA_VERSION);
    assert_eq!(sc["superiority_claim_allowed"], false);

    if std::env::var("SPARK_WRITE_ROUTING_INTEGRATION_SCORECARD").as_deref() == Ok("1") {
        let out_dir = manifest_dir.join(".spark/evals/routing");
        std::fs::create_dir_all(&out_dir).expect("create .spark/evals/routing");
        let out_path = out_dir.join("integration_scorecard_v1.json");
        std::fs::write(
            &out_path,
            format!("{}\n", serde_json::to_string_pretty(&sc).unwrap()),
        )
        .expect("write integration_scorecard_v1.json");
        println!("wrote integration scorecard -> {}", out_path.display());
    }
    println!("integration_scorecard={sc}");
}
