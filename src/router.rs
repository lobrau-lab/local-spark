//! Step 6 — Deterministic Intelligence Router and Predictive Resource Management.
//!
//! Optimizes verified task outcomes, NOT model preference or benchmark claims.
//! Strictly separates:
//! - Declared capabilities vs. measured performance (`Option<...>` — never coerced to `0`).
//! - Routing requirements vs. authority (`RuleCore` remains authoritative).
//! - Predictive resource admission before dispatch (`UnknownResources` never masquerades as `Admit`).
//! - Versioned routing policy & objective weights (`ROUTING_POLICY_VERSION`).
//!
//! No automatic model downloads, no multi-agent orchestration, no network discovery
//! beyond explicitly configured providers.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub const ROUTING_POLICY_VERSION: &str = "spark-router-policy-v1";
pub const ROUTING_LEDGER_REL_PATH: &str = ".spark/routing/decisions.jsonl";

// ==========================================
// 6A — Backend Capability Registry
// ==========================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyClass {
    /// Must execute strictly on local device (no remote egress).
    LocalOnly,
    /// Approved private LAN/self-hosted endpoint.
    PrivateLan,
    /// External/cloud endpoint permitted.
    ExternalAllowed,
}

impl PrivacyClass {
    /// Returns true if a backend with `self` privacy satisfies a task requiring `required`.
    pub fn satisfies(self, required: PrivacyClass) -> bool {
        match required {
            PrivacyClass::LocalOnly => matches!(self, PrivacyClass::LocalOnly),
            PrivacyClass::PrivateLan => {
                matches!(self, PrivacyClass::LocalOnly | PrivacyClass::PrivateLan)
            }
            PrivacyClass::ExternalAllowed => true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CapabilityEvidence {
    pub source: String,
    pub observed_at: String,
    /// Explicitly tracks whether acceleration (e.g., Metal, ANE) was verified rather than assumed.
    pub verified_accelerator: Option<String>,
}

/// First-order KV cache geometry for memory estimation.
/// Formula: `M_KV = 2 * L * H_kv * D_h * T * B`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct KvCacheGeometry {
    pub layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub bytes_per_element: u64,
}

/// First-order KV cache memory estimate using checked/saturating integer arithmetic.
pub fn estimate_kv_cache_bytes(geometry: &KvCacheGeometry, context_tokens: u64) -> u64 {
    2u64.saturating_mul(geometry.layers)
        .saturating_mul(geometry.kv_heads)
        .saturating_mul(geometry.head_dim)
        .saturating_mul(context_tokens)
        .saturating_mul(geometry.bytes_per_element)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BackendCapabilities {
    pub backend_id: String,
    pub model_id: String,
    pub available: bool,
    pub privacy_class: PrivacyClass,
    pub supports_tools: bool,
    pub supported_modalities: Vec<Modality>,
    pub max_context_tokens: u64,
    pub max_output_tokens: u64,
    /// Declared/estimated model weights memory footprint.
    pub estimated_memory_bytes: u64,
    /// Runtime + working overhead estimate for admission control.
    pub runtime_overhead_bytes: u64,
    pub working_buffer_bytes: u64,
    pub kv_geometry: Option<KvCacheGeometry>,
    /// Measured values — strictly `None` when not yet measured (never coerced to `0`).
    pub measured_memory_bytes: Option<u64>,
    pub measured_latency_ms: Option<f64>,
    pub measured_energy_wh: Option<f64>,
    /// Measured verified task success rate in `[0.0, 1.0]` over verified outcomes only.
    pub measured_verified_rate: Option<f64>,
    pub measured_sample_count: u64,
    pub capability_evidence: CapabilityEvidence,
}

pub const DEFAULT_MLX_SERVE_PORT: u16 = 8000;
pub const DEFAULT_EVR_GATEWAY_PORT: u16 = 8080;
pub const DEFAULT_MLX_SERVE_BACKEND_ID: &str = "mlx-serve-local-8000";
pub const DEFAULT_EVR_GATEWAY_ID: &str = "evr-gateway-8080";

impl BackendCapabilities {
    /// Initial explicitly configured local MLX-Serve inference backend (`127.0.0.1:8000`).
    /// Distinct from the EVR gateway (`127.0.0.1:8080`).
    /// Does NOT assume Neural Engine usage merely because it runs on Apple silicon.
    pub fn default_local_evr(model_id: impl Into<String>, observed_at: impl Into<String>) -> Self {
        Self {
            backend_id: DEFAULT_MLX_SERVE_BACKEND_ID.to_string(),
            model_id: model_id.into(),
            available: true,
            privacy_class: PrivacyClass::LocalOnly,
            supports_tools: true,
            supported_modalities: vec![Modality::Text],
            max_context_tokens: 8192,
            max_output_tokens: 2048,
            estimated_memory_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB conservative estimate
            runtime_overhead_bytes: 512 * 1024 * 1024,      // 512 MiB
            working_buffer_bytes: 256 * 1024 * 1024,        // 256 MiB
            kv_geometry: Some(KvCacheGeometry {
                layers: 28,
                kv_heads: 4,
                head_dim: 128,
                bytes_per_element: 2,
            }),
            measured_memory_bytes: None,
            measured_latency_ms: None,
            measured_energy_wh: None,
            measured_verified_rate: None,
            measured_sample_count: 0,
            capability_evidence: CapabilityEvidence {
                source: format!("configured_inference_backend:{DEFAULT_MLX_SERVE_BACKEND_ID}"),
                observed_at: observed_at.into(),
                verified_accelerator: None, // Never assume ANE without evidence.
            },
        }
    }

    pub fn supports_all_modalities(&self, required: &[Modality]) -> bool {
        required
            .iter()
            .all(|m| self.supported_modalities.contains(m))
    }

    /// Updates measured performance from an observed, executed task outcome.
    /// Keeps missing measurements `None`; never silently assumes performance improvements.
    pub fn record_observation(
        &mut self,
        observed_memory_bytes: Option<u64>,
        observed_latency_ms: Option<f64>,
        observed_energy_wh: Option<f64>,
        verified_outcome: Option<bool>,
        observed_at: impl Into<String>,
    ) {
        if let Some(mem) = observed_memory_bytes {
            self.measured_memory_bytes = Some(mem);
        }
        if let Some(lat) = observed_latency_ms {
            if lat.is_finite() && lat >= 0.0 {
                self.measured_latency_ms = Some(match self.measured_latency_ms {
                    Some(prev) => (prev * 0.7) + (lat * 0.3),
                    None => lat,
                });
            }
        }
        if let Some(energy) = observed_energy_wh {
            if energy.is_finite() && energy >= 0.0 {
                self.measured_energy_wh = Some(match self.measured_energy_wh {
                    Some(prev) => (prev * 0.7) + (energy * 0.3),
                    None => energy,
                });
            }
        }
        if let Some(ok) = verified_outcome {
            let n = self.measured_sample_count as f64;
            let val = if ok { 1.0 } else { 0.0 };
            let next_rate = match self.measured_verified_rate {
                Some(prev) => ((prev * n) + val) / (n + 1.0),
                None => val,
            };
            self.measured_verified_rate = Some(next_rate);
            self.measured_sample_count = self.measured_sample_count.saturating_add(1);
        }
        self.capability_evidence.observed_at = observed_at.into();
    }
}

#[derive(Debug, Clone, Default)]
pub struct CapabilityRegistry {
    backends: BTreeMap<String, BackendCapabilities>,
}

impl CapabilityRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, cap: BackendCapabilities) {
        let key = format!("{}::{}", cap.backend_id, cap.model_id);
        self.backends.insert(key, cap);
    }

    pub fn get(&self, backend_id: &str, model_id: &str) -> Option<&BackendCapabilities> {
        self.backends.get(&format!("{backend_id}::{model_id}"))
    }

    pub fn get_mut(&mut self, backend_id: &str, model_id: &str) -> Option<&mut BackendCapabilities> {
        self.backends.get_mut(&format!("{backend_id}::{model_id}"))
    }

    pub fn candidates(&self) -> Vec<&BackendCapabilities> {
        self.backends.values().collect()
    }
}

// ==========================================
// 6B — Deterministic Task Classifier
// ==========================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskClass {
    SimpleReasoning,
    ComplexReasoning,
    Coding,
    RepositoryAnalysis,
    Research,
    StructuredExtraction,
    Multimodal,
    Creative,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TaskRequirements {
    pub class: TaskClass,
    /// `None` means unknown requirement (never coerced to a permissive default).
    pub context_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub required_modalities: Vec<Modality>,
    pub requires_tools: bool,
    pub privacy_class: PrivacyClass,
    pub deadline_ms: Option<u64>,
}

/// Deterministic keyword-and-modality classifier for Spark tasks.
/// Does NOT grant or alter authority (`RuleCore` remains authoritative).
pub fn classify_task(
    prompt: &str,
    input_modalities: &[Modality],
    privacy_class: PrivacyClass,
    context_tokens: Option<u64>,
    output_tokens: Option<u64>,
    deadline_ms: Option<u64>,
) -> TaskRequirements {
    let lower = prompt.to_ascii_lowercase();
    let has_non_text = input_modalities.iter().any(|m| *m != Modality::Text);

    let (class, requires_tools) = if has_non_text {
        (TaskClass::Multimodal, false)
    } else if lower.contains("refactor")
        || lower.contains("repository")
        || lower.contains("codebase")
        || lower.contains("audit repo")
        || lower.contains("multi-file")
    {
        (TaskClass::RepositoryAnalysis, true)
    } else if lower.contains("implement")
        || lower.contains("rust")
        || lower.contains("python")
        || lower.contains("compile")
        || lower.contains("unit test")
        || lower.contains("edit_file")
        || lower.contains("write_file")
        || lower.contains("bug")
        || lower.contains("patch")
    {
        (TaskClass::Coding, true)
    } else if lower.contains("extract json")
        || lower.contains("structured")
        || lower.contains("schema")
        || lower.contains("parse ")
        || lower.contains("csv")
    {
        (TaskClass::StructuredExtraction, false)
    } else if lower.contains("search ")
        || lower.contains("cite ")
        || lower.contains("sources")
        || lower.contains("research")
        || lower.contains("verify online")
    {
        (TaskClass::Research, true)
    } else if lower.contains("poem")
        || lower.contains("story")
        || lower.contains("essay")
        || lower.contains("draft ")
        || lower.contains("creative")
    {
        (TaskClass::Creative, false)
    } else if lower.contains("prove")
        || lower.contains("derive")
        || lower.contains("trade-off")
        || lower.contains("architecture")
        || lower.contains("analyze")
        || lower.len() > 280
    {
        (TaskClass::ComplexReasoning, false)
    } else {
        (TaskClass::SimpleReasoning, false)
    };

    let required_modalities = if input_modalities.is_empty() {
        vec![Modality::Text]
    } else {
        input_modalities.to_vec()
    };

    TaskRequirements {
        class,
        context_tokens,
        output_tokens,
        required_modalities,
        requires_tools,
        privacy_class,
        deadline_ms,
    }
}

// ==========================================
// 6C — Predictive Resource Admission Controller
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceBudget {
    /// `None` means telemetry unavailable — admission must return `UnknownResources`.
    pub available_memory_bytes: Option<u64>,
    pub safety_reserve_bytes: u64,
    pub min_context_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceEstimate {
    pub model_bytes: u64,
    pub kv_bytes: u64,
    pub runtime_bytes: u64,
    pub working_bytes: u64,
    pub reserve_bytes: u64,
    pub total_required_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "decision", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AdmissionDecision {
    Admit {
        allocated_context_tokens: u64,
    },
    AdmitWithReducedContext {
        requested_context_tokens: u64,
        allocated_context_tokens: u64,
    },
    Defer {
        reason: String,
    },
    RejectInsufficientResources {
        required_bytes: u64,
        available_bytes: u64,
    },
    UnknownResources {
        reason: String,
    },
}

impl AdmissionDecision {
    pub fn is_admitted(&self) -> bool {
        matches!(
            self,
            Self::Admit { .. } | Self::AdmitWithReducedContext { .. }
        )
    }
}

pub fn estimate_required_memory(
    cap: &BackendCapabilities,
    allocated_context_tokens: u64,
    reserve_bytes: u64,
) -> Option<ResourceEstimate> {
    let model_bytes = cap.measured_memory_bytes.unwrap_or(cap.estimated_memory_bytes);
    let kv_geom = cap.kv_geometry.as_ref()?;
    let kv_bytes = estimate_kv_cache_bytes(kv_geom, allocated_context_tokens);
    let runtime_bytes = cap.runtime_overhead_bytes;
    let working_bytes = cap.working_buffer_bytes;
    let total_required_bytes = model_bytes
        .saturating_add(kv_bytes)
        .saturating_add(runtime_bytes)
        .saturating_add(working_bytes)
        .saturating_add(reserve_bytes);
    Some(ResourceEstimate {
        model_bytes,
        kv_bytes,
        runtime_bytes,
        working_bytes,
        reserve_bytes,
        total_required_bytes,
    })
}

/// Evaluates whether `cap` can be safely admitted under `budget` for `req`.
/// Never allows unknown resource availability to masquerade as sufficient capacity.
pub fn evaluate_admission(
    cap: &BackendCapabilities,
    req: &TaskRequirements,
    budget: &ResourceBudget,
) -> (AdmissionDecision, Option<ResourceEstimate>) {
    let Some(available) = budget.available_memory_bytes else {
        return (
            AdmissionDecision::UnknownResources {
                reason: "available_memory_bytes unavailable".to_string(),
            },
            None,
        );
    };

    let Some(requested_ctx) = req.context_tokens else {
        return (
            AdmissionDecision::UnknownResources {
                reason: "required context_tokens unknown".to_string(),
            },
            None,
        );
    };

    let target_ctx = requested_ctx.min(cap.max_context_tokens);
    let Some(full_est) = estimate_required_memory(cap, target_ctx, budget.safety_reserve_bytes)
    else {
        return (
            AdmissionDecision::UnknownResources {
                reason: "backend kv_geometry unavailable".to_string(),
            },
            None,
        );
    };

    if requested_ctx <= cap.max_context_tokens && full_est.total_required_bytes <= available {
        return (
            AdmissionDecision::Admit {
                allocated_context_tokens: requested_ctx,
            },
            Some(full_est),
        );
    }

    if budget.min_context_tokens < requested_ctx && budget.min_context_tokens <= cap.max_context_tokens
    {
        if let Some(min_est) =
            estimate_required_memory(cap, budget.min_context_tokens, budget.safety_reserve_bytes)
        {
            if min_est.total_required_bytes <= available {
                let mut lo = budget.min_context_tokens;
                let mut hi = target_ctx;
                let mut best = lo;
                let mut best_est = min_est;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    if let Some(est) =
                        estimate_required_memory(cap, mid, budget.safety_reserve_bytes)
                    {
                        if est.total_required_bytes <= available {
                            best = mid;
                            best_est = est;
                            if mid == u64::MAX {
                                break;
                            }
                            lo = mid + 1;
                        } else {
                            if mid == 0 {
                                break;
                            }
                            hi = mid - 1;
                        }
                    } else {
                        break;
                    }
                }
                return (
                    AdmissionDecision::AdmitWithReducedContext {
                        requested_context_tokens: requested_ctx,
                        allocated_context_tokens: best,
                    },
                    Some(best_est),
                );
            }
        }
    }

    (
        AdmissionDecision::RejectInsufficientResources {
            required_bytes: full_est.total_required_bytes,
            available_bytes: available,
        },
        Some(full_est),
    )
}

// ==========================================
// 6D — Deterministic Performance-Aware Selection
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoutingWeights {
    pub version: String,
    pub latency: f64,
    pub resource_cost: f64,
    pub energy: f64,
    pub reliability_penalty: f64,
}

impl Default for RoutingWeights {
    fn default() -> Self {
        Self {
            version: ROUTING_POLICY_VERSION.to_string(),
            latency: 0.25,
            resource_cost: 0.20,
            energy: 0.10,
            reliability_penalty: 0.45,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RejectedCandidate {
    pub backend_id: String,
    pub model_id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RouteDecision {
    pub policy_version: String,
    pub selected_backend: Option<String>,
    pub selected_model: Option<String>,
    pub admission_decision: AdmissionDecision,
    pub predicted_memory_bytes: Option<u64>,
    pub predicted_latency_ms: Option<f64>,
    pub objective_score: Option<f64>,
    pub omitted_factors: Vec<String>,
    pub rejected: Vec<RejectedCandidate>,
}

/// Computes normalized objective score `J(m) = w_l L + w_c C + w_e E + w_r R` (lower is better).
/// Missing measurements are NEVER substituted with `0`; they are omitted and listed in
/// `omitted_factors` so callers can inspect characterization completeness.
fn compute_objective_score(
    cap: &BackendCapabilities,
    est: &ResourceEstimate,
    weights: &RoutingWeights,
) -> (Option<f64>, Vec<String>) {
    let mut weighted_sum = 0.0;
    let mut weight_total = 0.0;
    let mut omitted = Vec::new();

    if let Some(lat) = cap.measured_latency_ms {
        let norm_lat = (lat / 10_000.0).min(1.0);
        weighted_sum += weights.latency * norm_lat;
        weight_total += weights.latency;
    } else {
        omitted.push("measured_latency_ms".to_string());
    }

    let norm_cost = (est.total_required_bytes as f64 / (32.0 * 1024.0 * 1024.0 * 1024.0)).min(1.0);
    weighted_sum += weights.resource_cost * norm_cost;
    weight_total += weights.resource_cost;

    if let Some(energy) = cap.measured_energy_wh {
        let norm_energy = (energy / 1.0).min(1.0);
        weighted_sum += weights.energy * norm_energy;
        weight_total += weights.energy;
    } else {
        omitted.push("measured_energy_wh".to_string());
    }

    if let Some(rate) = cap.measured_verified_rate {
        let penalty = (1.0 - rate).clamp(0.0, 1.0);
        weighted_sum += weights.reliability_penalty * penalty;
        weight_total += weights.reliability_penalty;
    } else {
        omitted.push("measured_verified_rate".to_string());
    }

    if weight_total <= 0.0 {
        (None, omitted)
    } else {
        (Some(weighted_sum / weight_total), omitted)
    }
}

/// Deterministic eligibility filter followed by measured-performance ranking.
/// Tie-breaking is strictly lexicographical by `(backend_id, model_id)`.
pub fn select_backend(
    registry: &CapabilityRegistry,
    req: &TaskRequirements,
    budget: &ResourceBudget,
    weights: &RoutingWeights,
) -> RouteDecision {
    let mut rejected = Vec::new();
    let mut eligible: Vec<(&BackendCapabilities, AdmissionDecision, ResourceEstimate, f64, Vec<String>)> =
        Vec::new();

    for cap in registry.candidates() {
        if !cap.available {
            rejected.push(RejectedCandidate {
                backend_id: cap.backend_id.clone(),
                model_id: cap.model_id.clone(),
                reason: "backend_unavailable".to_string(),
            });
            continue;
        }
        if !cap.supports_all_modalities(&req.required_modalities) {
            rejected.push(RejectedCandidate {
                backend_id: cap.backend_id.clone(),
                model_id: cap.model_id.clone(),
                reason: "unsupported_modality".to_string(),
            });
            continue;
        }
        if req.requires_tools && !cap.supports_tools {
            rejected.push(RejectedCandidate {
                backend_id: cap.backend_id.clone(),
                model_id: cap.model_id.clone(),
                reason: "tools_unsupported".to_string(),
            });
            continue;
        }
        if !cap.privacy_class.satisfies(req.privacy_class) {
            rejected.push(RejectedCandidate {
                backend_id: cap.backend_id.clone(),
                model_id: cap.model_id.clone(),
                reason: "privacy_violation".to_string(),
            });
            continue;
        }
        if let Some(out_tok) = req.output_tokens {
            if out_tok > cap.max_output_tokens {
                rejected.push(RejectedCandidate {
                    backend_id: cap.backend_id.clone(),
                    model_id: cap.model_id.clone(),
                    reason: "output_capacity_exceeded".to_string(),
                });
                continue;
            }
        }
        if let (Some(deadline), Some(lat)) = (req.deadline_ms, cap.measured_latency_ms) {
            if lat > deadline as f64 {
                rejected.push(RejectedCandidate {
                    backend_id: cap.backend_id.clone(),
                    model_id: cap.model_id.clone(),
                    reason: "latency_exceeds_deadline".to_string(),
                });
                continue;
            }
        }

        let (admission, est_opt) = evaluate_admission(cap, req, budget);
        if !admission.is_admitted() {
            rejected.push(RejectedCandidate {
                backend_id: cap.backend_id.clone(),
                model_id: cap.model_id.clone(),
                reason: format!("{admission:?}"),
            });
            continue;
        }
        let est = est_opt.unwrap();
        let (score_opt, omitted) = compute_objective_score(cap, &est, weights);
        if let Some(score) = score_opt {
            eligible.push((cap, admission, est, score, omitted));
        }
    }

    if eligible.is_empty() {
        let admission_decision = if budget.available_memory_bytes.is_none() || req.context_tokens.is_none()
        {
            AdmissionDecision::UnknownResources {
                reason: "resource_or_context_unknown".to_string(),
            }
        } else {
            AdmissionDecision::RejectInsufficientResources {
                required_bytes: 0,
                available_bytes: budget.available_memory_bytes.unwrap_or(0),
            }
        };
        return RouteDecision {
            policy_version: weights.version.clone(),
            selected_backend: None,
            selected_model: None,
            admission_decision,
            predicted_memory_bytes: None,
            predicted_latency_ms: None,
            objective_score: None,
            omitted_factors: Vec::new(),
            rejected,
        };
    }

    eligible.sort_by(|a, b| {
        let diff = a.3 - b.3;
        if diff.abs() > 1e-12 {
            a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal)
        } else {
            (a.0.backend_id.as_str(), a.0.model_id.as_str())
                .cmp(&(b.0.backend_id.as_str(), b.0.model_id.as_str()))
        }
    });

    let (cap, admission, est, score, omitted) = eligible.remove(0);
    RouteDecision {
        policy_version: weights.version.clone(),
        selected_backend: Some(cap.backend_id.clone()),
        selected_model: Some(cap.model_id.clone()),
        admission_decision: admission,
        predicted_memory_bytes: Some(est.total_required_bytes),
        predicted_latency_ms: cap.measured_latency_ms,
        objective_score: Some(score),
        omitted_factors: omitted,
        rejected,
    }
}

// ==========================================
// 6E — EVR Routing Telemetry & Measured Feedback
// ==========================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RoutingRecord {
    pub route_id: String,
    pub trace_id: String,
    pub task_id: String,
    pub selected_backend: Option<String>,
    pub selected_model: Option<String>,
    pub routing_policy_version: String,
    pub admission_decision: AdmissionDecision,
    pub predicted_memory_bytes: Option<u64>,
    pub observed_memory_bytes: Option<u64>,
    pub predicted_latency_ms: Option<f64>,
    pub observed_latency_ms: Option<f64>,
    pub tokens_in: Option<u64>,
    pub tokens_out: Option<u64>,
    pub verified_outcome: Option<bool>,
    pub energy_wh: Option<f64>,
}

impl RoutingRecord {
    pub fn from_decision(
        route_id: impl Into<String>,
        trace_id: impl Into<String>,
        task_id: impl Into<String>,
        decision: &RouteDecision,
    ) -> Self {
        Self {
            route_id: route_id.into(),
            trace_id: trace_id.into(),
            task_id: task_id.into(),
            selected_backend: decision.selected_backend.clone(),
            selected_model: decision.selected_model.clone(),
            routing_policy_version: decision.policy_version.clone(),
            admission_decision: decision.admission_decision.clone(),
            predicted_memory_bytes: decision.predicted_memory_bytes,
            observed_memory_bytes: None,
            predicted_latency_ms: decision.predicted_latency_ms,
            observed_latency_ms: None,
            tokens_in: None,
            tokens_out: None,
            verified_outcome: None,
            energy_wh: None,
        }
    }
}

/// Appends one JSONL routing decision record to `<workspace>/.spark/routing/decisions.jsonl`.
pub fn append_routing_record(workspace_root: &Path, rec: &RoutingRecord) -> std::io::Result<()> {
    let path = workspace_root.join(ROUTING_LEDGER_REL_PATH);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let line = serde_json::to_string(rec)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writeln!(f, "{line}")?;
    Ok(())
}

// ==========================================
// Step 6 Acceptance Tests
// ==========================================

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cap(backend: &str, model: &str) -> BackendCapabilities {
        let mut c = BackendCapabilities::default_local_evr(model, "2026-12-24T12:00:00Z");
        c.backend_id = backend.to_string();
        c
    }

    fn default_budget(avail_gib: u64) -> ResourceBudget {
        ResourceBudget {
            available_memory_bytes: Some(avail_gib * 1024 * 1024 * 1024),
            safety_reserve_bytes: 512 * 1024 * 1024,
            min_context_tokens: 512,
        }
    }

    #[test]
    fn test_router_1_unavailable_backend_never_selected() {
        let mut reg = CapabilityRegistry::new();
        let mut down = mk_cap("b-down", "m1");
        down.available = false;
        reg.register(down);

        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        assert_eq!(dec.selected_backend, None);
        assert!(dec.rejected.iter().any(|r| r.reason == "backend_unavailable"));
    }

    #[test]
    fn test_router_2_unsupported_modality_rejected() {
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("text-only", "m1"));

        let req = classify_task("describe photo", &[Modality::Image], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        assert_eq!(dec.selected_backend, None);
        assert!(dec.rejected.iter().any(|r| r.reason == "unsupported_modality"));
    }

    #[test]
    fn test_router_3_context_exceeds_capacity_reduces_or_rejects() {
        let mut reg = CapabilityRegistry::new();
        let cap = mk_cap("local", "m1");
        reg.register(cap);

        let req = classify_task("analyze long text", &[Modality::Text], PrivacyClass::LocalOnly, Some(16384), None, None);
        let dec = select_backend(&reg, &req, &default_budget(8), &RoutingWeights::default());
        match dec.admission_decision {
            AdmissionDecision::AdmitWithReducedContext {
                requested_context_tokens,
                allocated_context_tokens,
            } => {
                assert_eq!(requested_context_tokens, 16384);
                assert!(allocated_context_tokens <= 8192);
                assert!(allocated_context_tokens >= 512);
            }
            other => panic!("expected AdmitWithReducedContext, got {other:?}"),
        }
    }

    #[test]
    fn test_router_4_memory_prediction_exceeds_budget_rejected() {
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("local", "m1"));

        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(2), &RoutingWeights::default());
        assert_eq!(dec.selected_backend, None);
        assert!(!dec.admission_decision.is_admitted());
    }

    #[test]
    fn test_router_5_missing_resource_telemetry_preserves_unknown() {
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("local", "m1"));

        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let unknown_budget = ResourceBudget {
            available_memory_bytes: None,
            safety_reserve_bytes: 512 * 1024 * 1024,
            min_context_tokens: 512,
        };
        let dec = select_backend(&reg, &req, &unknown_budget, &RoutingWeights::default());
        assert_eq!(dec.selected_backend, None);
        assert!(matches!(dec.admission_decision, AdmissionDecision::UnknownResources { .. }));
    }

    #[test]
    fn test_router_6_deterministic_selection_prefers_verified_reliability() {
        let mut reg = CapabilityRegistry::new();
        let mut fast_unreliable = mk_cap("b-fast", "m-fast");
        fast_unreliable.measured_latency_ms = Some(200.0);
        fast_unreliable.measured_verified_rate = Some(0.2);
        fast_unreliable.measured_sample_count = 10;

        let mut reliable = mk_cap("b-rel", "m-rel");
        reliable.measured_latency_ms = Some(800.0);
        reliable.measured_verified_rate = Some(0.95);
        reliable.measured_sample_count = 10;

        reg.register(fast_unreliable);
        reg.register(reliable);

        let req = classify_task("implement rust parser", &[Modality::Text], PrivacyClass::LocalOnly, Some(2048), None, None);
        let dec1 = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        let dec2 = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        assert_eq!(dec1.selected_backend.as_deref(), Some("b-rel"));
        assert_eq!(dec1, dec2);
    }

    #[test]
    fn test_router_7_equal_candidates_stable_tie_break() {
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("z-backend", "m1"));
        reg.register(mk_cap("a-backend", "m1"));

        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        assert_eq!(dec.selected_backend.as_deref(), Some("a-backend"));
    }

    #[test]
    fn test_router_8_missing_measurements_not_substituted_with_zero() {
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("local", "m1"));

        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        assert!(dec.omitted_factors.contains(&"measured_latency_ms".to_string()));
        assert!(dec.omitted_factors.contains(&"measured_energy_wh".to_string()));
        assert!(dec.omitted_factors.contains(&"measured_verified_rate".to_string()));
        assert_eq!(dec.predicted_latency_ms, None);
    }

    #[test]
    fn test_router_9_record_observation_and_kv_estimate() {
        let mut cap = mk_cap("local", "m1");
        let geom = cap.kv_geometry.clone().unwrap();
        assert_eq!(estimate_kv_cache_bytes(&geom, 1024), 58_720_256);

        cap.record_observation(Some(4_500_000_000), Some(420.0), None, Some(true), "2026-12-24T12:05:00Z");
        assert_eq!(cap.measured_memory_bytes, Some(4_500_000_000));
        assert_eq!(cap.measured_latency_ms, Some(420.0));
        assert_eq!(cap.measured_energy_wh, None);
        assert_eq!(cap.measured_verified_rate, Some(1.0));
        assert_eq!(cap.measured_sample_count, 1);
    }

    #[test]
    fn test_router_10_privacy_and_policy_version_trace() {
        let mut reg = CapabilityRegistry::new();
        let mut ext = mk_cap("cloud", "m-cloud");
        ext.privacy_class = PrivacyClass::ExternalAllowed;
        reg.register(ext);

        let mut weights = RoutingWeights::default();
        weights.version = "spark-router-policy-v2-test".to_string();
        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &weights);
        assert_eq!(dec.selected_backend, None);
        assert_eq!(dec.policy_version, "spark-router-policy-v2-test");
        assert!(dec.rejected.iter().any(|r| r.reason == "privacy_violation"));
    }

    #[test]
    fn test_router_11_routing_record_jsonl_preserves_nulls() {
        let td = tempfile::tempdir().unwrap();
        let mut reg = CapabilityRegistry::new();
        reg.register(mk_cap("local", "m1"));
        let req = classify_task("hello", &[Modality::Text], PrivacyClass::LocalOnly, Some(1024), None, None);
        let dec = select_backend(&reg, &req, &default_budget(16), &RoutingWeights::default());
        let rec = RoutingRecord::from_decision("r-1", "tr-1", "tk-1", &dec);
        append_routing_record(td.path(), &rec).unwrap();

        let raw = std::fs::read_to_string(td.path().join(ROUTING_LEDGER_REL_PATH)).unwrap();
        let val: serde_json::Value = serde_json::from_str(raw.trim()).unwrap();
        assert_eq!(val["routing_policy_version"], ROUTING_POLICY_VERSION);
        assert!(val["observed_memory_bytes"].is_null());
        assert!(val["observed_latency_ms"].is_null());
        assert!(val["tokens_in"].is_null());
        assert!(val["tokens_out"].is_null());
        assert!(val["verified_outcome"].is_null());
        assert!(val["energy_wh"].is_null());
    }
}
