use crate::{CacheDriftOracle, GenerationResult, InferenceEngine, SamplingConfig, StopReason};
use anyhow::{anyhow, Context, Result};
use encoding_rs::UTF_8;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::collections::HashSet;
use std::mem::ManuallyDrop;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone)]
pub struct LlamaEngineConfig {
    pub model_path: PathBuf,
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_gpu_layers: u32,
    pub max_new_tokens: usize,
    pub turn_stop_markers: Vec<String>,
}

impl Default for LlamaEngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("./models/model.gguf"),
            n_ctx: 8192,
            n_batch: 512,
            n_ubatch: 512,
            n_gpu_layers: 99,
            max_new_tokens: 1024,
            turn_stop_markers: vec![
                "<|im_end|>".to_string(),
                "<|eot_id|>".to_string(),
                "<end_of_turn>".to_string(),
            ],
        }
    }
}

struct LoadedRuntime {
    // ManuallyDrop guarantees ctx is dropped exactly once BEFORE model_ptr and backend_ptr.
    ctx: ManuallyDrop<LlamaContext<'static>>,
    model_ptr: *mut LlamaModel,
    backend_ptr: *mut LlamaBackend,
    turn_stop_tokens: HashSet<LlamaToken>,
}

// SAFETY: LoadedRuntime is owned exclusively by the single dedicated OS inference thread
// spawned by InferenceHandle::spawn and is never shared across threads.
unsafe impl Send for LoadedRuntime {}

impl Drop for LoadedRuntime {
    fn drop(&mut self) {
        unsafe {
            ManuallyDrop::drop(&mut self.ctx);
            drop(Box::from_raw(self.model_ptr));
            drop(Box::from_raw(self.backend_ptr));
        }
    }
}

pub struct LlamaCppEngine {
    cfg: LlamaEngineConfig,
    runtime: Option<LoadedRuntime>,
    n_past: usize,
    cache_dirty: bool,
}

impl LlamaCppEngine {
    pub fn new(cfg: LlamaEngineConfig) -> Self {
        Self {
            cfg,
            runtime: None,
            n_past: 0,
            cache_dirty: false,
        }
    }

    pub fn last_logits(&self) -> Result<&[f32]> {
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| anyhow!("LlamaCppEngine not initialized"))?;
        Ok(rt.ctx.get_logits_ith(-1))
    }

    fn build_sampler(n_vocab: i32, sampling: &SamplingConfig) -> LlamaSampler {
        let penalties = LlamaSampler::penalties(n_vocab, 64, sampling.repeat_penalty, 0.0, 0.0);

        if sampling.temperature <= 0.0 {
            LlamaSampler::chain_simple([penalties, LlamaSampler::greedy()])
        } else {
            LlamaSampler::chain_simple([
                penalties,
                LlamaSampler::top_k(sampling.top_k),
                LlamaSampler::top_p(sampling.top_p, 1),
                LlamaSampler::temp(sampling.temperature),
                LlamaSampler::dist(sampling.seed as u32),
            ])
        }
    }

    fn prefill_tokens(
        ctx: &mut LlamaContext<'_>,
        tokens: &[LlamaToken],
        n_batch: usize,
        n_past: &mut usize,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        let mut batch = LlamaBatch::new(n_batch, 1);
        let total = tokens.len();

        for (chunk_idx, chunk) in tokens.chunks(n_batch).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }

            batch.clear();
            let base_offset = chunk_idx * n_batch;

            for (i, &tok) in chunk.iter().enumerate() {
                let global_idx = base_offset + i;
                let pos = (*n_past + global_idx) as i32;
                let is_last_overall = global_idx == total - 1;
                batch
                    .add(tok, pos, &[0], is_last_overall)
                    .map_err(|e| anyhow!("Batch add error at pos {pos}: {e}"))?;
            }

            ctx.decode(&mut batch)
                .map_err(|e| anyhow!("Prefill decode failed: {e}"))?;
        }

        *n_past += total;
        Ok(true)
    }
}

impl InferenceEngine for LlamaCppEngine {
    fn init(&mut self) -> Result<()> {
        if self.runtime.is_some() {
            return Ok(());
        }

        let n_ctx = NonZeroU32::new(self.cfg.n_ctx)
            .ok_or_else(|| anyhow!("n_ctx must be greater than 0"))?;

        let backend = Box::new(
            LlamaBackend::init().map_err(|e| anyhow!("LlamaBackend init failed: {e}"))?,
        );
        let backend_ptr = Box::into_raw(backend);

        let model_params = LlamaModelParams::default().with_n_gpu_layers(self.cfg.n_gpu_layers);
        let model = unsafe {
            LlamaModel::load_from_file(&*backend_ptr, &self.cfg.model_path, &model_params)
        };

        let model = match model {
            Ok(m) => Box::new(m),
            Err(e) => {
                unsafe { drop(Box::from_raw(backend_ptr)) };
                return Err(anyhow!(
                    "Failed to load GGUF '{}': {e}",
                    self.cfg.model_path.display()
                ));
            }
        };
        let model_ptr = Box::into_raw(model);

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_batch(self.cfg.n_batch)
            .with_n_ubatch(self.cfg.n_ubatch);

        let ctx = unsafe { (*model_ptr).new_context(&*backend_ptr, ctx_params) };
        let ctx = match ctx {
            Ok(c) => c,
            Err(e) => {
                unsafe {
                    drop(Box::from_raw(model_ptr));
                    drop(Box::from_raw(backend_ptr));
                }
                return Err(anyhow!("Failed to create LlamaContext: {e}"));
            }
        };

        let mut turn_stop_tokens = HashSet::new();
        for marker in &self.cfg.turn_stop_markers {
            if let Ok(toks) = unsafe { (*model_ptr).str_to_token(marker, AddBos::Never) } {
                if toks.len() == 1 {
                    turn_stop_tokens.insert(toks[0]);
                }
            }
        }

        self.runtime = Some(LoadedRuntime {
            ctx: ManuallyDrop::new(ctx),
            model_ptr,
            backend_ptr,
            turn_stop_tokens,
        });
        self.n_past = 0;
        self.cache_dirty = false;
        Ok(())
    }

    fn step_generate(
        &mut self,
        user_side_delta: &str,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
    ) -> Result<GenerationResult> {
        if self.cache_dirty {
            return Err(anyhow!(
                "KV cache is in a dirty/cancelled state; caller must call reset() before stepping"
            ));
        }

        if cancel.load(Ordering::Relaxed) {
            return Ok(GenerationResult {
                text: String::new(),
                stop_reason: StopReason::Cancelled,
                prompt_tokens: 0,
                generated_tokens: 0,
            });
        }

        let n_batch = self.cfg.n_batch as usize;
        let max_new = self.cfg.max_new_tokens;
        let n_ctx = self.cfg.n_ctx as usize;

        let rt = self
            .runtime
            .as_mut()
            .ok_or_else(|| anyhow!("LlamaCppEngine not initialized"))?;
        let model: &LlamaModel = unsafe { &*rt.model_ptr };

        let add_bos = if self.n_past == 0 {
            AddBos::Always
        } else {
            AddBos::Never
        };

        let prompt_toks = model
            .str_to_token(user_side_delta, add_bos)
            .map_err(|e| anyhow!("Tokenization failed: {e}"))?;
        let prompt_len = prompt_toks.len();

        let projected_total = self.n_past + prompt_len + max_new;
        let safety_ceiling = n_ctx * 80 / 100;
        if projected_total > safety_ceiling {
            return Err(anyhow!(
                "Context budget exceeded before prefill: projected {} > 80% ceiling {} (n_past={}, prompt={}, max_new={})",
                projected_total,
                safety_ceiling,
                self.n_past,
                prompt_len,
                max_new
            ));
        }

        if prompt_len > 0 {
            let completed = Self::prefill_tokens(
                &mut rt.ctx,
                &prompt_toks,
                n_batch,
                &mut self.n_past,
                cancel,
            )?;
            if !completed {
                self.cache_dirty = true;
                return Ok(GenerationResult {
                    text: String::new(),
                    stop_reason: StopReason::Cancelled,
                    prompt_tokens: prompt_len,
                    generated_tokens: 0,
                });
            }
        }

        let mut sampler = Self::build_sampler(model.n_vocab(), sampling);
        let mut utf8_decoder = UTF_8.new_decoder();
        let mut output_text = String::new();
        let mut generated_tokens = 0usize;
        let mut step_batch = LlamaBatch::new(1, 1);

        for _ in 0..max_new {
            if cancel.load(Ordering::Relaxed) {
                self.cache_dirty = true;
                return Ok(GenerationResult {
                    text: output_text,
                    stop_reason: StopReason::Cancelled,
                    prompt_tokens: prompt_len,
                    generated_tokens,
                });
            }

            let token = sampler.sample(&rt.ctx, -1);
            sampler.accept(token);
            generated_tokens += 1;

            let is_turn_end =
                model.is_eog_token(token) || rt.turn_stop_tokens.contains(&token);

            step_batch.clear();
            step_batch
                .add(token, self.n_past as i32, &[0], !is_turn_end)
                .map_err(|e| anyhow!("Step batch add failed: {e}"))?;
            rt.ctx
                .decode(&mut step_batch)
                .map_err(|e| anyhow!("Step decode failed: {e}"))?;
            self.n_past += 1;

            if is_turn_end {
                return Ok(GenerationResult {
                    text: output_text,
                    stop_reason: StopReason::EndOfTurn,
                    prompt_tokens: prompt_len,
                    generated_tokens,
                });
            }

            let piece = model
                .token_to_piece(token, &mut utf8_decoder, true, None)
                .context("Failed to decode token piece to UTF-8")?;
            output_text.push_str(&piece);
        }

        self.cache_dirty = true;
        Ok(GenerationResult {
            text: output_text,
            stop_reason: StopReason::MaxTokens,
            prompt_tokens: prompt_len,
            generated_tokens,
        })
    }

    fn reset(&mut self) {
        if let Some(rt) = &mut self.runtime {
            rt.ctx.clear_kv_cache();
        }
        self.n_past = 0;
        self.cache_dirty = false;
    }

    fn n_ctx(&self) -> usize {
        self.cfg.n_ctx as usize
    }

    fn n_past(&self) -> usize {
        self.n_past
    }
}

#[cfg(test)]
mod hw_tests {
    use super::*;

    #[test]
    #[ignore = "Requires local GGUF model path via SPARK_TEST_GGUF"]
    fn test_real_backend_kv_cache_logit_congruence() -> Result<()> {
        let model_path = std::env::var("SPARK_TEST_GGUF")
            .context("Set SPARK_TEST_GGUF to path of a local GGUF file")?;

        let cfg = LlamaEngineConfig {
            model_path: PathBuf::from(model_path),
            n_ctx: 2048,
            n_batch: 256,
            n_ubatch: 256,
            n_gpu_layers: 0,
            max_new_tokens: 16,
            ..Default::default()
        };

        let sampling = SamplingConfig {
            temperature: 0.0,
            seed: 42,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);

        let mut cached_engine = LlamaCppEngine::new(cfg.clone());
        cached_engine.init()?;

        let turn1 = "<|im_start|>user\nReply with the word OK.<|im_end|>\n<|im_start|>assistant\n";
        let res1 = cached_engine.step_generate(turn1, &sampling, &cancel)?;
        assert_eq!(res1.stop_reason, StopReason::EndOfTurn);

        let turn2 = "<|im_start|>user\nNow reply with DONE.<|im_end|>\n<|im_start|>assistant\n";
        let _res2 = cached_engine.step_generate(turn2, &sampling, &cancel)?;
        let cached_logits = cached_engine.last_logits()?.to_vec();

        let full_transcript = format!("{turn1}{}<|im_end|>\n{turn2}", res1.text);
        let mut uncached_engine = LlamaCppEngine::new(LlamaEngineConfig {
            max_new_tokens: 16,
            ..cfg
        });
        uncached_engine.init()?;
        let _ = uncached_engine.step_generate(&full_transcript, &sampling, &cancel)?;
        let uncached_logits = uncached_engine.last_logits()?;

        let oracle = CacheDriftOracle::new(1e-5);
        oracle.assert_logits_congruent(2, &cached_logits, uncached_logits)?;

        Ok(())
    }
}
