//! Ascend DFlash block-draft model for greedy speculative decoding.
//!
//! The drafter is a 5-layer Qwen3-style transformer that consumes target
//! hidden states captured at `target_layer_ids`, projects them with `fc` +
//! `hidden_norm`, and runs non-causal block attention over the committed
//! context KV plus a `block_size` in-fill block. Proposals are the argmax of
//! block positions `1..block_size` (anchor-drop layout).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use half::bf16;
use serde_json::Value;

use super::Model;
use super::ModelOptions;
use super::TokenInput;
use super::config::Config;
use super::model::alloc_nz_weight;
use super::model::upload_packed_nz;
use super::model::upload_packed_nz_strided;
use crate::device::Buffer;
use crate::device::Device;
use crate::ops;

#[derive(Clone, Debug)]
pub(crate) struct DFlashConfig {
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab_size: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) max_position_embeddings: usize,
    pub(crate) block_size: usize,
    pub(crate) mask_token_id: u32,
    pub(crate) target_layer_ids: Vec<usize>,
    num_target_layers: Option<usize>,
}

fn get_usize(obj: &Value, key: &str) -> Option<usize> {
    obj.get(key).and_then(Value::as_u64).map(|v| v as usize)
}
fn get_f32(obj: &Value, key: &str) -> Option<f32> {
    obj.get(key).and_then(Value::as_f64).map(|v| v as f32)
}
fn get_u32(obj: &Value, key: &str) -> Option<u32> {
    obj.get(key).and_then(Value::as_u64).map(|v| v as u32)
}

impl DFlashConfig {
    pub(crate) fn is_dflash_checkpoint(path: &str) -> Result<bool> {
        let raw: Value = serde_json::from_slice(&std::fs::read(format!("{path}/config.json"))?)?;
        let arch = raw
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("DFlashDraftModel")));
        Ok(arch || raw.get("dflash_config").is_some() || raw.get("block_size").is_some())
    }

    pub(crate) fn from_file(path: &str) -> Result<Self> {
        let raw: Value = serde_json::from_slice(&std::fs::read(format!("{path}/config.json"))?)?;
        Self::from_json(&raw)
    }

    pub(crate) fn from_json(raw: &Value) -> Result<Self> {
        let geom = raw
            .get("transformer_layer_config")
            .filter(|v| v.is_object())
            .unwrap_or(raw);
        let inner = raw.get("dflash_config").filter(|v| v.is_object());
        let hidden_size = get_usize(geom, "hidden_size").context("missing hidden_size")?;
        let intermediate_size =
            get_usize(geom, "intermediate_size").context("missing intermediate_size")?;
        let num_hidden_layers =
            get_usize(geom, "num_hidden_layers").context("missing num_hidden_layers")?;
        let num_attention_heads =
            get_usize(geom, "num_attention_heads").context("missing num_attention_heads")?;
        let num_key_value_heads =
            get_usize(geom, "num_key_value_heads").context("missing num_key_value_heads")?;
        let head_dim = get_usize(geom, "head_dim").context("missing head_dim")?;
        let vocab_size = get_usize(geom, "vocab_size").context("missing vocab_size")?;
        let rms_norm_eps = get_f32(geom, "rms_norm_eps").context("missing rms_norm_eps")?;
        let rope_theta = get_f32(geom, "rope_theta")
            .or_else(|| {
                geom.get("rope_parameters")
                    .and_then(|p| get_f32(p, "rope_theta"))
            })
            .context("missing rope_theta")?;
        let max_position_embeddings = get_usize(geom, "max_position_embeddings").unwrap_or(40960);
        let block_size = inner
            .and_then(|v| get_usize(v, "block_size"))
            .or_else(|| get_usize(raw, "block_size"))
            .context("missing block_size")?;
        let mask_token_id = inner
            .and_then(|v| get_u32(v, "mask_token_id"))
            .or_else(|| get_u32(raw, "mask_token_id"))
            .context("missing mask_token_id")?;
        let target_layer_ids = if let Some(ids) = inner
            .and_then(|v| v.get("target_layer_ids"))
            .and_then(Value::as_array)
        {
            ids.iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Option<Vec<_>>>()
                .context("invalid dflash_config.target_layer_ids")?
        } else if let Some(ids) = raw.get("target_layer_ids").and_then(Value::as_array) {
            ids.iter()
                .map(|v| v.as_u64().map(|x| x as usize))
                .collect::<Option<Vec<_>>>()
                .context("invalid target_layer_ids")?
        } else if let Some(ids) = raw
            .get("aux_hidden_state_layer_ids")
            .and_then(Value::as_array)
        {
            ids.iter()
                .map(|v| v.as_u64().and_then(|x| (x as usize).checked_sub(1)))
                .collect::<Option<Vec<_>>>()
                .context("invalid aux_hidden_state_layer_ids")?
        } else {
            bail!("drafter config missing target_layer_ids");
        };
        let num_target_layers = get_usize(raw, "num_target_layers");

        // This build implements the plain anchor-drop DFlash backbone only.
        for (name, value) in [
            ("conv_kernel_size", raw.get("conv_kernel_size")),
            ("conv_group_size", raw.get("conv_group_size")),
        ] {
            ensure!(
                value.is_none_or(Value::is_null),
                "DFlash2 convolution ({name}) is not supported on Ascend yet"
            );
        }
        if let Some(inner) = inner {
            for key in [
                "conv_kernel_size",
                "conv_group_size",
                "selector_rank",
                "selected_prefix_code_bridge",
                "selected_prefix_feature_layers",
            ] {
                ensure!(
                    inner.get(key).is_none_or(Value::is_null),
                    "DFlash2/DSpine field {key} is not supported on Ascend yet"
                );
            }
        }
        for key in [
            "selector_rank",
            "markov_rank",
            "num_anchors",
            "code_bridge_second_pass",
        ] {
            ensure!(
                raw.get(key)
                    .is_none_or(|v| v.is_null() || v.as_u64() == Some(0)),
                "DFlash field {key} is not supported on Ascend yet"
            );
        }
        ensure!(
            !raw.get("sample_from_anchor")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            "anchor-first drafts are not supported on Ascend yet"
        );
        ensure!(
            !raw.get("use_sliding_window")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            "sliding-window DFlash drafts are not supported on Ascend yet"
        );
        ensure!(
            geom.get("sliding_window").is_none_or(Value::is_null),
            "sliding-window DFlash drafts are not supported on Ascend yet"
        );
        ensure!(
            !raw.get("attention_bias")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                && !geom
                    .get("attention_bias")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            "attention bias is not supported"
        );
        ensure!(
            raw.get("layer_types")
                .and_then(Value::as_array)
                .is_none_or(|a| a.iter().all(|v| v.as_str() == Some("full_attention"))),
            "only full_attention draft layers are supported"
        );
        ensure!(
            raw.get("hidden_act")
                .and_then(Value::as_str)
                .is_none_or(|x| x == "silu"),
            "only SiLU is supported"
        );
        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            block_size,
            mask_token_id,
            target_layer_ids,
            num_target_layers,
        })
    }

    pub(crate) fn validate_for_target(&self, target: &Config) -> Result<()> {
        ensure!(
            self.hidden_size == target.hidden_size,
            "DFlash hidden_size {} != target {}",
            self.hidden_size,
            target.hidden_size
        );
        ensure!(
            self.num_target_layers
                .is_none_or(|n| n == target.num_hidden_layers),
            "DFlash num_target_layers {:?} != target {}",
            self.num_target_layers,
            target.num_hidden_layers
        );
        ensure!(
            self.num_attention_heads == target.num_attention_heads
                && self.num_key_value_heads == target.num_key_value_heads
                && self.head_dim == target.head_dim,
            "DFlash attention geometry does not match target"
        );
        ensure!(
            self.vocab_size == target.vocab_size,
            "DFlash vocab_size {} != target {}",
            self.vocab_size,
            target.vocab_size
        );
        ensure!(
            self.rope_theta.to_bits() == target.rope_theta.to_bits(),
            "DFlash rope_theta {} != target {}",
            self.rope_theta,
            target.rope_theta
        );
        ensure!(
            self.max_position_embeddings >= target.max_position_embeddings,
            "DFlash max_position_embeddings {} < target {}",
            self.max_position_embeddings,
            target.max_position_embeddings
        );
        ensure!(self.block_size >= 2, "DFlash block_size must be >= 2");
        ensure!(
            self.target_layer_ids.len() == self.num_hidden_layers,
            "DFlash target_layer_ids length {} != draft layers {}",
            self.target_layer_ids.len(),
            self.num_hidden_layers
        );
        ensure!(
            self.target_layer_ids.windows(2).all(|p| p[0] < p[1]),
            "DFlash target_layer_ids must be strictly increasing"
        );
        ensure!(
            self.target_layer_ids
                .iter()
                .all(|&l| l < target.num_hidden_layers),
            "DFlash target_layer_ids out of range"
        );
        ensure!(
            self.mask_token_id < self.vocab_size as u32,
            "DFlash mask_token_id {} outside vocab {}",
            self.mask_token_id,
            self.vocab_size
        );
        ensure!(
            self.head_dim.is_multiple_of(16) && self.head_dim.is_multiple_of(32),
            "DFlash head_dim must be 32-aligned for RoPE/attention"
        );
        ensure!(
            self.intermediate_size.is_multiple_of(16)
                && (self.num_attention_heads * self.head_dim).is_multiple_of(16)
                && (self.num_key_value_heads * self.head_dim).is_multiple_of(16),
            "DFlash projection dims must be 16-aligned for NZ packing"
        );
        Ok(())
    }
}

struct DFlashLayer {
    input_norm: Arc<Buffer<bf16>>,
    post_norm: Arc<Buffer<bf16>>,
    q_norm: Arc<Buffer<bf16>>,
    k_norm: Arc<Buffer<bf16>>,
    q: Arc<Buffer<bf16>>,
    k: Arc<Buffer<bf16>>,
    v: Arc<Buffer<bf16>>,
    o: Arc<Buffer<bf16>>,
    gate_up: Arc<Buffer<bf16>>,
    down: Arc<Buffer<bf16>>,
    k_cache: Buffer<bf16>,
    v_cache: Buffer<bf16>,
}

struct DFlashScratch {
    max_rows: usize,
    max_mat_rows: usize,
    ids: Buffer<u32>,
    hidden: Buffer<bf16>,
    hidden2: Buffer<bf16>,
    norm: Buffer<bf16>,
    q: Buffer<bf16>,
    k: Buffer<bf16>,
    v: Buffer<bf16>,
    qn: Buffer<bf16>,
    kn: Buffer<bf16>,
    qr: Buffer<bf16>,
    kr: Buffer<bf16>,
    attn: Buffer<bf16>,
    o: Buffer<bf16>,
    gate_up: Buffer<bf16>,
    act: Buffer<bf16>,
    logits_norm: Buffer<bf16>,
    logits: Buffer<bf16>,
    predictions: Buffer<u32>,
    selection: Buffer<u32>,
    selected: Buffer<bf16>,
    pos_i64: Buffer<i64>,
    pos_i32: Buffer<i32>,
    idx_i32: Buffer<i32>,
    proj_a: Buffer<bf16>,
    proj_b: Buffer<bf16>,
    proj_tmp: Buffer<bf16>,
    ctx_hidden: Buffer<bf16>,
    mk: Buffer<bf16>,
    mv: Buffer<bf16>,
    mkn: Buffer<bf16>,
    mkr: Buffer<bf16>,
    mq_dummy: Buffer<bf16>,
    mq_dummy_in: Buffer<bf16>,
}

impl DFlashScratch {
    fn new(
        device: &Device,
        cfg: &DFlashConfig,
        options: ModelOptions,
        decodable_vocab: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let max_rows = options.slots * cfg.block_size;
        let max_mat_rows = options.chunk_size.max(options.slots);
        let max_pos = max_rows.max(max_mat_rows);
        Ok(Self {
            max_rows,
            max_mat_rows,
            ids: device.alloc(max_rows)?,
            hidden: device.alloc(max_rows * h)?,
            hidden2: device.alloc(max_rows * h)?,
            norm: device.alloc(max_rows * h)?,
            q: device.alloc(max_rows * q_dim)?,
            k: device.alloc(max_rows * kv_dim)?,
            v: device.alloc(max_rows * kv_dim)?,
            qn: device.alloc(max_rows * q_dim)?,
            kn: device.alloc(max_rows * kv_dim)?,
            qr: device.alloc(max_rows * q_dim)?,
            kr: device.alloc(max_rows * kv_dim)?,
            attn: device.alloc(max_rows * q_dim)?,
            o: device.alloc(max_rows * h)?,
            gate_up: device.alloc(max_rows * 2 * inter)?,
            act: device.alloc(max_rows * inter)?,
            logits_norm: device.alloc(max_rows * h)?,
            logits: device.alloc(max_rows * decodable_vocab)?,
            predictions: device.alloc(max_rows)?,
            selection: device.alloc(max_rows)?,
            selected: device.alloc(max_rows * h)?,
            pos_i64: device.alloc(max_pos)?,
            pos_i32: device.alloc(max_pos)?,
            idx_i32: device.alloc(max_pos)?,
            proj_a: device.alloc(max_mat_rows * h)?,
            proj_b: device.alloc(max_mat_rows * h)?,
            proj_tmp: device.alloc(max_mat_rows * h)?,
            ctx_hidden: device.alloc(max_mat_rows * h)?,
            mk: device.alloc(max_mat_rows * kv_dim)?,
            mv: device.alloc(max_mat_rows * kv_dim)?,
            mkn: device.alloc(max_mat_rows * kv_dim)?,
            mkr: device.alloc(max_mat_rows * kv_dim)?,
            mq_dummy: device.alloc(max_mat_rows * kv_dim)?,
            mq_dummy_in: device.from_slice(&vec![bf16::ZERO; max_mat_rows * kv_dim])?,
        })
    }
}

pub(crate) struct DFlashDraft {
    device: Device,
    config: DFlashConfig,
    options: ModelOptions,
    fc: Vec<Buffer<bf16>>,
    hidden_norm: Arc<Buffer<bf16>>,
    norm: Arc<Buffer<bf16>>,
    layers: Vec<DFlashLayer>,
    cos_sin: Buffer<bf16>,
    scratch: DFlashScratch,
    committed_len: Vec<usize>,
    draft_ctx: usize,
    warmed: bool,
}

impl DFlashDraft {
    pub(crate) fn config(&self) -> &DFlashConfig {
        &self.config
    }
    pub(crate) fn reset_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.options.slots, "slot out of range");
        self.committed_len[slot] = 0;
        Ok(())
    }
    pub(crate) fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
        ensure!(slot < self.options.slots, "slot out of range");
        ensure!(
            position <= self.draft_ctx,
            "draft position {position} exceeds draft cache {}",
            self.draft_ctx
        );
        self.committed_len[slot] = position;
        Ok(())
    }

    pub(crate) fn load(target: &Model, path: &str, options: ModelOptions) -> Result<Self> {
        let config = DFlashConfig::from_file(path)
            .with_context(|| format!("load DFlash config from {path}"))?;
        config.validate_for_target(target.config_ref())?;
        ensure!(
            options.slots > 0 && options.chunk_size > 0 && options.max_context > 0,
            "invalid draft model options"
        );
        let device = target.device_handle();
        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let inter = config.intermediate_size;
        let ncap = config.target_layer_ids.len();
        let draft_ctx = (options.max_context + config.block_size).div_ceil(16) * 16;
        let cache_len = options.slots * draft_ctx * kv_dim;

        let mut files = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect::<Vec<_>>();
        files.sort();
        ensure!(!files.is_empty(), "no safetensors weights in {path}");

        let mut expected: HashMap<String, Vec<usize>> = HashMap::new();
        expected.insert("fc.weight".into(), vec![h, h * ncap]);
        expected.insert("hidden_norm.weight".into(), vec![h]);
        expected.insert("norm.weight".into(), vec![h]);
        for l in 0..config.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("self_attn.q_proj", vec![q_dim, h]),
                ("self_attn.k_proj", vec![kv_dim, h]),
                ("self_attn.v_proj", vec![kv_dim, h]),
                ("self_attn.o_proj", vec![h, q_dim]),
                ("self_attn.q_norm", vec![config.head_dim]),
                ("self_attn.k_norm", vec![config.head_dim]),
                ("mlp.gate_proj", vec![inter, h]),
                ("mlp.up_proj", vec![inter, h]),
                ("mlp.down_proj", vec![h, inter]),
            ] {
                expected.insert(format!("layers.{l}.{name}.weight"), shape);
            }
        }
        let mut weights: HashMap<String, Arc<Buffer<bf16>>> = HashMap::new();
        let fc_parts: Vec<Buffer<bf16>> = (0..ncap)
            .map(|_| alloc_nz_weight(&device, h, h))
            .collect::<Result<Vec<_>>>()?;
        let mut fc_seen = vec![false; ncap];
        let mut stage: Vec<u8> = Vec::new();
        let inter_blocks = inter / 16;
        let mut gate_up_parts: HashMap<usize, (Buffer<bf16>, [bool; 2])> = HashMap::new();
        let mut gate_up_done = vec![false; config.num_hidden_layers];

        for file in files {
            let handle = std::fs::File::open(&file)?;
            let map = unsafe { memmap2::MmapOptions::new().map(&handle)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            for name in tensors.names() {
                let Some(shape) = expected.get(name) else {
                    continue;
                };
                ensure!(
                    !weights.contains_key(name)
                        || name.ends_with(".mlp.gate_proj.weight")
                        || name.ends_with(".mlp.up_proj.weight"),
                    "duplicate DFlash tensor {name}"
                );
                let t = tensors.tensor(name)?;
                ensure!(
                    t.shape() == shape.as_slice() && t.dtype() == safetensors::Dtype::BF16,
                    "DFlash tensor {name}: expected BF16 {shape:?}, got {:?} {:?}",
                    t.dtype(),
                    t.shape()
                );
                if name == "fc.weight" {
                    for (i, seen) in fc_seen.iter_mut().enumerate() {
                        ensure!(!*seen, "duplicate fc.weight");
                        upload_packed_nz_strided(
                            &fc_parts[i],
                            0,
                            t.data(),
                            h * ncap,
                            i * h,
                            h,
                            h,
                            &mut stage,
                        )?;
                        *seen = true;
                    }
                    continue;
                }
                if name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight")
                {
                    let layer = name
                        .split('.')
                        .nth(1)
                        .and_then(|v| v.parse::<usize>().ok())
                        .context("DFlash gate/up layer index")?;
                    let part = usize::from(name.ends_with(".mlp.up_proj.weight"));
                    if !gate_up_parts.contains_key(&layer) {
                        let buf = device.alloc::<bf16>(2 * inter_blocks * (h / 16) * 16 * 16)?;
                        gate_up_parts.insert(layer, (buf, [false; 2]));
                    }
                    let entry = gate_up_parts.get_mut(&layer).expect("gate/up entry");
                    ensure!(!entry.1[part], "duplicate {name}");
                    upload_packed_nz(
                        &entry.0,
                        part * inter_blocks,
                        t.data(),
                        inter,
                        h,
                        &mut stage,
                    )?;
                    entry.1[part] = true;
                    continue;
                }
                let is_linear = name.ends_with(".self_attn.q_proj.weight")
                    || name.ends_with(".self_attn.k_proj.weight")
                    || name.ends_with(".self_attn.v_proj.weight")
                    || name.ends_with(".self_attn.o_proj.weight")
                    || name.ends_with(".mlp.down_proj.weight");
                let buf = if is_linear {
                    let buf = alloc_nz_weight(&device, shape[0], shape[1])?;
                    upload_packed_nz(&buf, 0, t.data(), shape[0], shape[1], &mut stage)?;
                    buf
                } else {
                    device.from_bytes(t.data())?
                };
                weights.insert(name.to_string(), Arc::new(buf));
            }
            // Drain completed gate/up pairs from this shard.
            for l in 0..config.num_hidden_layers {
                if !gate_up_done[l] {
                    if let Some((_, done)) = gate_up_parts.get(&l) {
                        if done[0] && done[1] {
                            let (buf, _) = gate_up_parts.remove(&l).expect("gate/up pair");
                            weights.insert(format!("layers.{l}.mlp.gate_up.weight"), Arc::new(buf));
                            gate_up_done[l] = true;
                        }
                    }
                }
            }
            unsafe {
                let _ = map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
            }
        }
        for l in 0..config.num_hidden_layers {
            if !gate_up_done[l] {
                if let Some((_, done)) = gate_up_parts.get(&l) {
                    if done[0] && done[1] {
                        let (buf, _) = gate_up_parts.remove(&l).expect("gate/up pair");
                        weights.insert(format!("layers.{l}.mlp.gate_up.weight"), Arc::new(buf));
                        gate_up_done[l] = true;
                    }
                }
            }
            ensure!(gate_up_done[l], "missing DFlash gate/up for layer {l}");
        }
        for name in expected.keys() {
            if name == "fc.weight"
                || name.ends_with(".mlp.gate_proj.weight")
                || name.ends_with(".mlp.up_proj.weight")
            {
                continue;
            }
            ensure!(weights.contains_key(name), "missing DFlash tensor {name}");
        }
        ensure!(fc_seen.iter().all(|&x| x), "missing fc.weight");
        let hidden_norm = weights.remove("hidden_norm.weight").unwrap();
        let norm = weights.remove("norm.weight").unwrap();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let mut take = |name: &str| {
                weights
                    .remove(&format!("layers.{l}.{name}.weight"))
                    .unwrap_or_else(|| panic!("missing DFlash layer {l} {name}"))
            };
            layers.push(DFlashLayer {
                input_norm: take("input_layernorm"),
                post_norm: take("post_attention_layernorm"),
                q_norm: take("self_attn.q_norm"),
                k_norm: take("self_attn.k_norm"),
                q: take("self_attn.q_proj"),
                k: take("self_attn.k_proj"),
                v: take("self_attn.v_proj"),
                o: take("self_attn.o_proj"),
                gate_up: take("mlp.gate_up"),
                down: take("mlp.down_proj"),
                k_cache: device.alloc(cache_len)?,
                v_cache: device.alloc(cache_len)?,
            });
        }
        // RoPE table for RopeWithSinCosCache: row = [cos(dim/2) | sin(dim/2)].
        let dim = config.head_dim;
        let mut table = vec![bf16::ZERO; draft_ctx * dim];
        for pos in 0..draft_ctx {
            for d in 0..dim / 2 {
                let freq = 1.0 / (config.rope_theta as f64).powf((2 * d) as f64 / dim as f64);
                let a = pos as f64 * freq;
                table[pos * dim + d] = bf16::from_f32(a.cos() as f32);
                table[pos * dim + dim / 2 + d] = bf16::from_f32(a.sin() as f32);
            }
        }
        let cos_sin = device.from_slice(&table)?;
        let scratch = DFlashScratch::new(&device, &config, options, target.output_vocab_size())?;
        log::info!(
            "Ascend DFlash draft: layers={} hidden={} block={} capture_layers={:?} draft_ctx={} cache={} MiB",
            config.num_hidden_layers,
            config.hidden_size,
            config.block_size,
            config.target_layer_ids,
            draft_ctx,
            (2 * cache_len * 2 * config.num_hidden_layers) / (1024 * 1024)
        );
        let _ = Path::new(path);
        let draft = Self {
            device,
            config,
            options,
            fc: fc_parts,
            hidden_norm,
            norm,
            layers,
            cos_sin,
            scratch,
            committed_len: vec![0; options.slots],
            draft_ctx,
            warmed: false,
        };
        Ok(draft)
    }

    /// Warm rope on the thread that will run target forwards (the warmup is
    /// per-thread/process state; doing it on the loading thread is not enough).
    pub(crate) fn ensure_warmed(&mut self) -> Result<()> {
        if !self.warmed {
            self.warm_rope()?;
            self.warmed = true;
        }
        Ok(())
    }

    /// CANN 9.2.1's `aclnnFusedInferAttentionScoreV4` (target attention) leaves
    /// `aclnnRopeWithSinCosCache` producing a partially rotated result for
    /// shapes that were never launched before the first attention call.
    /// Pre-initializing the exact fixed shapes used below (materialize uses
    /// `max_mat_rows x nkv`, propose uses `max_rows x nq`) keeps later rope
    /// calls correct after any number of target forwards.
    fn warm_rope(&mut self) -> Result<()> {
        let device = self.device.clone();
        let dim = self.config.head_dim;
        let nq = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let max_rows = self.scratch.max_rows;
        let max_mat_rows = self.scratch.max_mat_rows;
        let max_pos = self.scratch.pos_i64.len();
        let zeros_pos = vec![0i64; max_pos];
        self.scratch.pos_i64.write(&zeros_pos)?;
        let s = &mut self.scratch;
        // Materialize shape: q_heads == kv_heads == nkv.
        let kz = vec![bf16::ZERO; max_mat_rows * nkv * dim];
        s.mq_dummy_in.write(&kz)?;
        s.mkn.write(&kz)?;
        ops::rope(
            &device,
            &s.mq_dummy_in,
            &s.mkn,
            &mut s.mq_dummy,
            &mut s.mkr,
            &s.pos_i64,
            &self.cos_sin,
            max_mat_rows,
            nkv,
            nkv,
            dim,
            self.draft_ctx,
        )?;
        // Propose shape: q_heads == nq, kv_heads == nkv.
        let qz = vec![bf16::ZERO; max_rows * nq * dim];
        let kz2 = vec![bf16::ZERO; max_rows * nkv * dim];
        s.qn.write(&qz)?;
        s.kn.write(&kz2)?;
        ops::rope(
            &device,
            &s.qn,
            &s.kn,
            &mut s.qr,
            &mut s.kr,
            &s.pos_i64,
            &self.cos_sin,
            max_rows,
            nq,
            nkv,
            dim,
            self.draft_ctx,
        )?;
        device.flush_deferred()?;
        Ok(())
    }

    pub(crate) fn propose(
        &mut self,
        target: &Model,
        seeds: &[TokenInput],
        max_drafts: usize,
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(!seeds.is_empty(), "DFlash propose needs seeds");
        let bs = self.config.block_size;
        let k = max_drafts.min(bs - 1);
        ensure!(k > 0, "DFlash propose needs at least one draft");
        let rows = seeds.len() * bs;
        let out_rows = seeds.len() * k;
        ensure!(
            rows <= self.scratch.max_rows,
            "DFlash batch exceeds scratch"
        );
        for seed in seeds {
            ensure!(seed.slot < self.options.slots, "seed slot out of range");
            ensure!(
                self.committed_len[seed.slot] == seed.position,
                "DFlash seed position {} != committed {} for slot {}",
                seed.position,
                self.committed_len[seed.slot],
                seed.slot
            );
            ensure!(
                seed.position + bs <= self.draft_ctx,
                "DFlash block exceeds draft cache"
            );
        }
        let h = self.config.hidden_size;
        let dim = self.config.head_dim;
        let nq = self.config.num_attention_heads;
        let nkv = self.config.num_key_value_heads;
        let q_dim = nq * dim;
        let kv_dim = nkv * dim;
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let device = self.device.clone();

        let mut ids_h = vec![self.config.mask_token_id; rows];
        let mut pos64 = Vec::with_capacity(rows);
        let mut pos32 = Vec::with_capacity(rows);
        let mut idx32 = Vec::with_capacity(rows);
        for (i, seed) in seeds.iter().enumerate() {
            ids_h[i * bs] = seed.token;
            for j in 0..bs {
                let p = seed.position + j;
                pos64.push(p as i64);
                pos32.push(p as i32);
                idx32.push((seed.slot * self.draft_ctx + p) as i32);
            }
        }
        let rope_rows = self.scratch.max_rows;
        let s = &mut self.scratch;
        let layers = &mut self.layers;
        s.ids.write(&ids_h)?;
        s.pos_i64.write(&pos64)?;
        s.pos_i32.write(&pos32)?;
        s.idx_i32.write(&idx32)?;
        target.embed_into(&s.ids, &mut s.hidden, rows)?;
        for layer in layers.iter_mut() {
            ops::norm(
                &device,
                &s.hidden,
                &layer.input_norm,
                &mut s.norm,
                rows,
                h,
                eps,
            )?;
            ops::gemm_nz(&device, &layer.q, &s.norm, &mut s.q, rows, q_dim, h)?;
            ops::gemm_nz(&device, &layer.k, &s.norm, &mut s.k, rows, kv_dim, h)?;
            ops::gemm_nz(&device, &layer.v, &s.norm, &mut s.v, rows, kv_dim, h)?;
            ops::norm(&device, &s.q, &layer.q_norm, &mut s.qn, rows * nq, dim, eps)?;
            ops::norm(
                &device,
                &s.k,
                &layer.k_norm,
                &mut s.kn,
                rows * nkv,
                dim,
                eps,
            )?;
            ops::rope(
                &device,
                &s.qn,
                &s.kn,
                &mut s.qr,
                &mut s.kr,
                &s.pos_i64,
                &self.cos_sin,
                rope_rows,
                nq,
                nkv,
                dim,
                self.draft_ctx,
            )?;
            ops::cache_flat(
                &device,
                &s.kr,
                &s.v,
                &mut layer.k_cache,
                &mut layer.v_cache,
                &s.idx_i32,
                rows,
                nkv,
                dim,
                self.draft_ctx,
                self.options.slots,
            )?;
            for (i, seed) in seeds.iter().enumerate() {
                ops::attention_noncausal(
                    &device,
                    &s.qr,
                    &layer.k_cache,
                    &layer.v_cache,
                    &mut s.attn,
                    i * bs,
                    bs,
                    seed.slot,
                    seed.position + bs,
                    rows,
                    nq,
                    nkv,
                    dim,
                    self.draft_ctx,
                    self.options.slots,
                )?;
            }
            ops::gemm_nz(&device, &layer.o, &s.attn, &mut s.o, rows, h, q_dim)?;
            ops::add(&device, &s.hidden, &s.o, &mut s.hidden2, rows * h)?;
            std::mem::swap(&mut s.hidden, &mut s.hidden2);
            ops::norm(
                &device,
                &s.hidden,
                &layer.post_norm,
                &mut s.norm,
                rows,
                h,
                eps,
            )?;
            ops::gemm_nz(
                &device,
                &layer.gate_up,
                &s.norm,
                &mut s.gate_up,
                rows,
                2 * inter,
                h,
            )?;
            ops::swiglu(&device, &s.gate_up, &mut s.act, rows, inter)?;
            ops::gemm_nz(&device, &layer.down, &s.act, &mut s.o, rows, h, inter)?;
            ops::add(&device, &s.hidden, &s.o, &mut s.hidden2, rows * h)?;
            std::mem::swap(&mut s.hidden, &mut s.hidden2);
        }
        // Only draft positions 1..=k are verified, so gather those rows before
        // the final norm and LM head instead of projecting all block_size rows.
        let mut sel_ids = Vec::with_capacity(out_rows);
        for i in 0..seeds.len() {
            for t in 1..=k {
                sel_ids.push((i * bs + t) as u32);
            }
        }
        s.selection.write(&sel_ids)?;
        ops::embedding(
            &device,
            &s.hidden,
            &s.selection,
            &mut s.selected,
            out_rows,
            h,
            rows,
        )?;
        ops::norm(
            &device,
            &s.selected,
            &self.norm,
            &mut s.logits_norm,
            out_rows,
            h,
            eps,
        )?;
        target.head_into(&s.logits_norm, &mut s.logits, out_rows)?;
        ops::top1(
            &device,
            &s.logits,
            &mut s.predictions,
            out_rows,
            target.output_vocab_size(),
        )?;
        device.flush_deferred()?;
        let preds = self.scratch.predictions.read(out_rows)?;
        let mut out = Vec::with_capacity(seeds.len());
        for i in 0..seeds.len() {
            out.push(preds[i * k..(i + 1) * k].to_vec());
        }
        Ok(out)
    }

    /// Materialize target-captured hidden states for every row in `input`
    /// (prefill chunks and verify spans) into the draft context KV cache.
    pub(crate) fn materialize_from_capture(
        &mut self,
        target: &Model,
        input: &[TokenInput],
    ) -> Result<()> {
        let rows = input.len();
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            rows <= self.scratch.max_mat_rows,
            "DFlash materialize rows {rows} exceed scratch {}",
            self.scratch.max_mat_rows
        );
        let h = self.config.hidden_size;
        let dim = self.config.head_dim;
        let nkv = self.config.num_key_value_heads;
        let kv_dim = nkv * dim;
        let eps = self.config.rms_norm_eps;
        let device = self.device.clone();
        let mut pos64 = Vec::with_capacity(rows);
        let mut pos32 = Vec::with_capacity(rows);
        let mut idx32 = Vec::with_capacity(rows);
        for t in input {
            ensure!(t.slot < self.options.slots, "materialize slot out of range");
            ensure!(
                t.position < self.draft_ctx,
                "materialize position {} exceeds draft cache {}",
                t.position,
                self.draft_ctx
            );
            pos64.push(t.position as i64);
            pos32.push(t.position as i32);
            idx32.push((t.slot * self.draft_ctx + t.position) as i32);
        }
        let ncap = self.fc.len();
        let rope_rows = self.scratch.max_mat_rows;
        let s = &mut self.scratch;
        s.pos_i64.write(&pos64)?;
        s.pos_i32.write(&pos32)?;
        s.idx_i32.write(&idx32)?;
        let cap0 = target.captured_layer(0)?;
        ops::gemm_nz(&device, &self.fc[0], cap0, &mut s.proj_a, rows, h, h)?;
        for i in 1..ncap {
            let cap = target.captured_layer(i)?;
            ops::gemm_nz(&device, &self.fc[i], cap, &mut s.proj_tmp, rows, h, h)?;
            ops::add(&device, &s.proj_a, &s.proj_tmp, &mut s.proj_b, rows * h)?;
            std::mem::swap(&mut s.proj_a, &mut s.proj_b);
        }
        ops::norm(
            &device,
            &s.proj_a,
            &self.hidden_norm,
            &mut s.ctx_hidden,
            rows,
            h,
            eps,
        )?;
        let layers = &mut self.layers;
        for layer in layers.iter_mut() {
            ops::gemm_nz(&device, &layer.k, &s.ctx_hidden, &mut s.mk, rows, kv_dim, h)?;
            ops::gemm_nz(&device, &layer.v, &s.ctx_hidden, &mut s.mv, rows, kv_dim, h)?;
            ops::norm(
                &device,
                &s.mk,
                &layer.k_norm,
                &mut s.mkn,
                rows * nkv,
                dim,
                eps,
            )?;
            ops::rope(
                &device,
                &s.mq_dummy_in,
                &s.mkn,
                &mut s.mq_dummy,
                &mut s.mkr,
                &s.pos_i64,
                &self.cos_sin,
                rope_rows,
                nkv,
                nkv,
                dim,
                self.draft_ctx,
            )?;
            ops::cache_flat(
                &device,
                &s.mkr,
                &s.mv,
                &mut layer.k_cache,
                &mut layer.v_cache,
                &s.idx_i32,
                rows,
                nkv,
                dim,
                self.draft_ctx,
                self.options.slots,
            )?;
        }
        // Materialize reads target capture buffers and shared scratch
        // (`pos_i64`/`idx_i32`) that the next forward/proposal overwrites;
        // synchronize before returning so those async ops cannot race them.
        device.flush_deferred()?;
        for t in input {
            let slot = t.slot;
            self.committed_len[slot] = self.committed_len[slot].max(t.position + 1);
        }
        Ok(())
    }
}
