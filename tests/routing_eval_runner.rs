//! Separate Step 6 routing evaluation suite (`spark-routing-eval-v1`).
//!
//! Keeps `tests/evals.yaml`, `.spark/evals/baseline_scorecard.json`, `tests/evals_v2.yaml`,
//! and `tests/eval_runner_v2.rs` completely untouched.
//! Measures verified outcome rate alongside predicted-vs-observed resource error
//! without ever coercing missing telemetry to `0`.

use std::path::Path;
use std::process::Command;

const SCHEMA_VERSION: &str = "spark-routing-eval-v1";
const POLICY_VERSION: &str = "spark-router-policy-v1";
const WILSON_Z: f64 = 1.96;
const MIN_SAMPLES: usize = 30;

fn wilson_z196(k: usize, n: usize) -> Option<(f64, f64, f64)> {
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let p = k as f64 / nf;
    let z2 = WILSON_Z * WILSON_Z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let margin = (WILSON_Z * ((p * (1.0 - p) + z2 / (4.0 * nf)) / nf).sqrt()) / denom;
    Some((
        (p * 1000.0).round() / 1000.0,
        ((center - margin).max(0.0) * 1000.0).floor() / 1000.0,
        ((center + margin).min(1.0) * 1000.0).ceil() / 1000.0,
    ))
}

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

fn summarize_routing_records(records: &[serde_json::Value]) -> serde_json::Value {
    let mut verified_pass = 0usize;
    let mut verified_fail = 0usize;
    let mut unknown = 0usize;
    let mut mem_abs_errors: Vec<f64> = Vec::new();
    let mut lat_abs_errors: Vec<f64> = Vec::new();

    for r in records {
        match r.get("verified_outcome").and_then(|v| v.as_bool()) {
            Some(true) => verified_pass += 1,
            Some(false) => verified_fail += 1,
            None => unknown += 1,
        }
        if let (Some(pred), Some(obs)) = (
            r.get("predicted_memory_bytes").and_then(|v| v.as_u64()),
            r.get("observed_memory_bytes").and_then(|v| v.as_u64()),
        ) {
            mem_abs_errors.push((pred as f64 - obs as f64).abs());
        }
        if let (Some(pred), Some(obs)) = (
            r.get("predicted_latency_ms").and_then(|v| v.as_f64()),
            r.get("observed_latency_ms").and_then(|v| v.as_f64()),
        ) {
            lat_abs_errors.push((pred - obs).abs());
        }
    }

    let evaluated = verified_pass + verified_fail;
    let mean_mem_err = if mem_abs_errors.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(mem_abs_errors.iter().sum::<f64>() / mem_abs_errors.len() as f64)
    };
    let mean_lat_err = if lat_abs_errors.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(lat_abs_errors.iter().sum::<f64>() / lat_abs_errors.len() as f64)
    };

    serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "routing_policy_version": POLICY_VERSION,
        "total_routes": records.len(),
        "evaluated_population": evaluated,
        "verified_successes": verified_pass,
        "verified_failures": verified_fail,
        "unknown": unknown,
        "sample_status": if evaluated >= MIN_SAMPLES { "acceptance_ready" } else { "exploratory_lt_30" },
        "wilson_95": wilson_z196(verified_pass, evaluated).map(|(p, lo, hi)| serde_json::json!({"pass_rate": p, "lo": lo, "hi": hi})),
        "mean_memory_abs_error_bytes": mean_mem_err,
        "mean_latency_abs_error_ms": mean_lat_err,
    })
}

#[test]
fn routing_eval_preserves_nulls_and_computes_prediction_error() {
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

    let summary = summarize_routing_records(&records);
    assert_eq!(summary["schema_version"], SCHEMA_VERSION);
    if records.is_empty() {
        assert_eq!(summary["evaluated_population"], 0);
        assert!(summary["wilson_95"].is_null());
        assert!(summary["mean_memory_abs_error_bytes"].is_null());
        assert!(summary["mean_latency_abs_error_ms"].is_null());
    }

    // Synthetic check verifying error calculation and null preservation.
    let sample = vec![
        serde_json::json!({
            "verified_outcome": true,
            "predicted_memory_bytes": 5_000_000_000u64,
            "observed_memory_bytes": 4_800_000_000u64,
            "predicted_latency_ms": 500.0,
            "observed_latency_ms": 550.0,
        }),
        serde_json::json!({
            "verified_outcome": serde_json::Value::Null,
            "predicted_memory_bytes": 5_000_000_000u64,
            "observed_memory_bytes": serde_json::Value::Null,
            "predicted_latency_ms": serde_json::Value::Null,
            "observed_latency_ms": serde_json::Value::Null,
        }),
    ];
    let s = summarize_routing_records(&sample);
    assert_eq!(s["evaluated_population"], 1);
    assert_eq!(s["verified_successes"], 1);
    assert_eq!(s["unknown"], 1);
    assert_eq!(s["mean_memory_abs_error_bytes"], 200_000_000.0);
    assert_eq!(s["mean_latency_abs_error_ms"], 50.0);
    assert_eq!(s["sample_status"], "exploratory_lt_30");

    println!(
        "routing_eval git_sha={:?} summary={}",
        git_sha(manifest_dir),
        summary
    );
}
