use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use half::bf16;
use rayon::prelude::*;

use super::config::Config;
use crate::device::Buffer;
use crate::device::Device;
use crate::ops;

type Weight = Arc<Buffer<bf16>>;
/// Layer index -> (combined device NZ buffer, per-part written flags: gate/up).
type GateUpParts = HashMap<usize, (Buffer<bf16>, [bool; 2])>;
/// Layer index -> (combined device NZ buffer, per-part written flags: q/k/v).
type QkvParts = HashMap<usize, (Buffer<bf16>, [bool; 3])>;
struct Layer {
    input_norm: Weight,
    post_norm: Weight,
    qkv: Weight,
    o: Weight,
    q_norm: Weight,
    k_norm: Weight,
    gate_up: Weight,
    down: Weight,
    keys: Buffer<bf16>,
    values: Buffer<bf16>,
}
#[derive(Clone, Copy, Debug)]
pub struct ModelOptions {
    pub device: usize,
    pub max_context: usize,
    pub slots: usize,
    /// Total physical KV blocks in the shared paged pool (0..kv_blocks).
    pub kv_blocks: usize,
    pub chunk_size: usize,
    /// Max prefill rows admitted in a step that also carries decode rows.
    pub prefill_budget: usize,
    /// Reuse cached full-block prompt prefixes across requests.
    pub prefix_cache: bool,
    /// Cap on total verify rows per speculative step (0 = no cap).
    pub spec_row_budget: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct TokenInput {
    pub token: u32,
    pub slot: usize,
    pub position: usize,
}
struct Scratch {
    ids: Buffer<u32>,
    selection: Buffer<u32>,
    hidden: Buffer<bf16>,
    norm: Buffer<bf16>,
    residual: Buffer<bf16>,
    projected: Buffer<bf16>,
    qkv: Buffer<bf16>,
    qn: Buffer<bf16>,
    cos_sin_rows: Buffer<bf16>,
    rope_idx: Buffer<u32>,
    kv_index: Buffer<i64>,
    block_table: Buffer<i32>,
    attn: Buffer<bf16>,
    gate_up: Buffer<bf16>,
    activation: Buffer<bf16>,
    selected: Buffer<bf16>,
    logits: Buffer<bf16>,
    predictions: Buffer<u32>,
}
struct Capture {
    layers: Vec<usize>,
    buffers: Vec<Buffer<bf16>>,
    zeros: Buffer<bf16>,
}
pub struct Model {
    device: Device,
    config: Config,
    options: ModelOptions,
    layers: Vec<Layer>,
    embedding: Weight,
    head: Weight,
    final_norm: Weight,
    rope_cache: Arc<Buffer<bf16>>,
    /// Causal mask for PromptFlashAttentionV3, fixed `[2048, 2048]` int8
    /// (the compressed mask sparse_mode=3 requires, valid for any context).
    mask: Buffer<i8>,
    scratch: Scratch,
    lengths: Vec<usize>,
    /// Per-logical-slot list of physical KV block ids (paged pool).
    slot_blocks: Vec<Vec<i32>>,
    last_output_rows: usize,
    poisoned: bool,
    block_size: usize,
    blocks_per_slot: usize,
    block_num: usize,
    capture: Option<Capture>,
}
fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).context("model size overflow")
    })
}
fn sum(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(0usize, |a, &b| {
        a.checked_add(b).context("model size overflow")
    })
}
/// Weight matrices are stored `[out, in]` in the checkpoint; ACLNN MatMul wants
/// `[in, out]`, so transpose while the host copy is still hot.
fn is_linear(name: &str) -> bool {
    [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ]
    .iter()
    .any(|s| name.ends_with(&format!("{s}.weight")))
}
/// Transpose blocks `nb0..nb0+count` of a row-major BF16 `[n, k]` weight and
/// pack them into FRACTAL_NZ storage `[ceil(n/16), ceil(k/16)*16, 16]` for an
/// ACLNN `[k, n]` weight, writing into `dst` (length `count * block_bytes`).
/// `n` and `k` are the checkpoint's `[out, in]` dims; the NZ blocks of two
/// parts can be concatenated when their `k` matches (q/k/v, gate/up).
fn pack_transposed_nz_blocks_strided_into(
    dst: &mut [u8],
    src: &[u8],
    src_row_elems: usize,
    src_col0: usize,
    n: usize,
    k: usize,
    nb0: usize,
    count: usize,
) {
    const TILE: usize = 16;
    let nblocks = n.div_ceil(TILE);
    let kpad = k.div_ceil(TILE) * TILE;
    let block_bytes = kpad * TILE * 2;
    debug_assert!(nb0 + count <= nblocks);
    debug_assert_eq!(dst.len(), count * block_bytes);
    if count == 0 || block_bytes == 0 {
        return;
    }
    let kblocks = k.div_ceil(TILE);
    dst.par_chunks_mut(block_bytes)
        .enumerate()
        .for_each(|(bi, block)| {
            let nb = nb0 + bi;
            let n0 = nb * TILE;
            let nrows = (n - n0).min(TILE);
            let mut tile = [0u16; TILE * TILE];
            for kb in 0..kblocks {
                let k0 = kb * TILE;
                let kcols = (k - k0).min(TILE);
                tile.fill(0);
                for j in 0..nrows {
                    let src_off = ((n0 + j) * src_row_elems + src_col0 + k0) * 2;
                    let row = &src[src_off..src_off + kcols * 2];
                    for (kk, elem) in row.chunks_exact(2).enumerate() {
                        tile[kk * TILE + j] = u16::from_le_bytes([elem[0], elem[1]]);
                    }
                }
                for kk in 0..kcols {
                    let dst_off = (k0 + kk) * TILE * 2;
                    let mut out = [0u8; TILE * 2];
                    for j in 0..TILE {
                        out[j * 2..j * 2 + 2].copy_from_slice(&tile[kk * TILE + j].to_le_bytes());
                    }
                    block[dst_off..dst_off + TILE * 2].copy_from_slice(&out);
                }
            }
        });
}

/// Stream a row-major BF16 `[n, k]` weight into `dst` as FRACTAL_NZ, starting
/// at NZ block `dst_block_off`. Host memory is bounded by a ~16 MiB staging
/// buffer so multi-GB checkpoints load without cgroup reclaim/swap churn.
pub(super) fn upload_packed_nz_strided(
    dst: &Buffer<bf16>,
    dst_block_off: usize,
    src: &[u8],
    src_row_elems: usize,
    src_col0: usize,
    n: usize,
    k: usize,
    stage: &mut Vec<u8>,
) -> Result<()> {
    const TILE: usize = 16;
    const STAGE_BYTES: usize = 16 << 20;
    let nblocks = n.div_ceil(TILE);
    let kpad = k.div_ceil(TILE) * TILE;
    let block_bytes = kpad * TILE * 2;
    if nblocks == 0 || block_bytes == 0 {
        return Ok(());
    }
    let blocks_per_chunk = (STAGE_BYTES / block_bytes).max(1);
    let chunk_bytes = blocks_per_chunk * block_bytes;
    if stage.len() < chunk_bytes {
        stage.resize(chunk_bytes, 0);
    }
    let mut nb0 = 0;
    while nb0 < nblocks {
        let count = (nblocks - nb0).min(blocks_per_chunk);
        let bytes = count * block_bytes;
        pack_transposed_nz_blocks_strided_into(
            &mut stage[..bytes],
            src,
            src_row_elems,
            src_col0,
            n,
            k,
            nb0,
            count,
        );
        let off_bytes = (dst_block_off + nb0) * block_bytes;
        dst.write_bytes_at(off_bytes, &stage[..bytes])?;
        nb0 += count;
    }
    Ok(())
}

pub(super) fn upload_packed_nz(
    dst: &Buffer<bf16>,
    dst_block_off: usize,
    src: &[u8],
    n: usize,
    k: usize,
    stage: &mut Vec<u8>,
) -> Result<()> {
    upload_packed_nz_strided(dst, dst_block_off, src, k, 0, n, k, stage)
}

pub(super) fn alloc_nz_weight(device: &Device, n: usize, k: usize) -> Result<Buffer<bf16>> {
    let nblocks = n.div_ceil(16);
    let kpad = k.div_ceil(16) * 16;
    device.alloc::<bf16>(nblocks * kpad * 16)
}

fn rope_cache_table(
    device: &Device,
    context: usize,
    dim: usize,
    theta: f32,
) -> Result<Buffer<bf16>> {
    // QkvRmsNormRopeCache takes per-row cos/sin of width dim (half rotation
    // uses duplicated halves). Rows 0..context are cos(pos); rows
    // context..2*context are sin(pos).
    let mut table = vec![bf16::ZERO; 2 * context * dim];
    for pos in 0..context {
        for d in 0..dim / 2 {
            let freq = 1.0 / (theta as f64).powf((2 * d) as f64 / dim as f64);
            let angle = pos as f64 * freq;
            let c = bf16::from_f32(angle.cos() as f32);
            let s = bf16::from_f32(angle.sin() as f32);
            table[pos * dim + d] = c;
            table[pos * dim + d + dim / 2] = c;
            table[(context + pos) * dim + d] = s;
            table[(context + pos) * dim + d + dim / 2] = s;
        }
    }
    device.from_slice(&table)
}

/// Paged KV cache geometry: each slot owns `blocks_per_slot` blocks of
/// `block_size` tokens; `block_size` is 16-aligned (<= 1024).
pub(crate) fn kv_layout(context: usize) -> (usize, usize, usize) {
    let block_size = (context.min(1024) / 16 * 16).max(16);
    let blocks_per_slot = context.div_ceil(block_size);
    (block_size, blocks_per_slot, blocks_per_slot * block_size)
}
impl Model {
    pub fn load(path: impl AsRef<Path>, options: ModelOptions) -> Result<Self> {
        let path = path.as_ref();
        let path_str = path.to_str().context("non-UTF8 model path")?;
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        super::config::probe_config_json(&raw)?;
        super::config::refuse_unsupported_variants(&raw)?;
        ensure!(
            !raw.get("attention_bias")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            "attention bias is not supported"
        );
        ensure!(
            !raw.get("use_sliding_window")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            "sliding attention is not supported"
        );
        ensure!(
            raw.get("layer_types").is_none_or(|x| x.is_null()
                || x.as_array()
                    .is_some_and(|a| a.iter().all(|v| v.as_str() == Some("full_attention")))),
            "only full_attention layers are supported"
        );
        ensure!(
            raw.get("hidden_act")
                .and_then(serde_json::Value::as_str)
                .is_none_or(|x| x == "silu"),
            "only SiLU is supported"
        );
        let mut c = Config::from_file(path_str)?;
        for v in [
            c.hidden_size,
            c.intermediate_size,
            c.num_hidden_layers,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.vocab_size,
        ] {
            ensure!(v > 0 && i32::try_from(v).is_ok(), "invalid model dimension");
        }
        ensure!(
            c.head_dim == 128,
            "Ascend first release supports Qwen3 head_dim=128"
        );
        ensure!(
            c.rope_theta.is_finite()
                && c.rope_theta > 0.
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.,
            "invalid Qwen3 numerical config"
        );
        ensure!(
            (1..=64).contains(&options.slots)
                && (1..=2048).contains(&options.chunk_size)
                && (1..=2048).contains(&options.prefill_budget),
            "slots must be 1..64, chunk size and prefill budget 1..2048"
        );
        ensure!(
            (1..=8192).contains(&options.max_context)
                && options.max_context <= c.max_position_embeddings,
            "context exceeds the backend/checkpoint limit"
        );
        let (_, min_blocks_per_slot, _) = kv_layout(options.max_context);
        ensure!(
            options.kv_blocks >= min_blocks_per_slot && options.kv_blocks <= 1_048_576,
            "kv_blocks must be >= blocks per request ({min_blocks_per_slot}) and <= 1048576"
        );
        c.decodable_vocab =
            pegainfer_frontend::decodable_vocab::decodable_vocab_width(path_str)?.min(c.vocab_size);
        ensure!(c.decodable_vocab > 0, "empty decodable vocabulary");
        let (h, i, q, k) = (
            c.hidden_size,
            c.intermediate_size,
            product(&[c.num_attention_heads, c.head_dim])?,
            product(&[c.num_key_value_heads, c.head_dim])?,
        );
        let (q_dim, k_dim) = (q, k);
        ensure!(
            i32::try_from(q).is_ok() && i32::try_from(k).is_ok(),
            "projection dimension exceeds HIP ABI"
        );
        let mut specs = HashMap::<String, Vec<usize>>::new();
        specs.insert("model.embed_tokens.weight".into(), vec![c.vocab_size, h]);
        specs.insert("model.norm.weight".into(), vec![h]);
        if !c.tie_word_embeddings {
            specs.insert("lm_head.weight".into(), vec![c.vocab_size, h]);
        }
        for layer in 0..c.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![k, h]),
                ("self_attn.v_proj", vec![k, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("self_attn.q_norm", vec![c.head_dim]),
                ("self_attn.k_norm", vec![c.head_dim]),
                ("mlp.gate_proj", vec![i, h]),
                ("mlp.up_proj", vec![i, h]),
                ("mlp.down_proj", vec![h, i]),
            ] {
                specs.insert(format!("model.layers.{layer}.{name}.weight"), shape);
            }
        }
        let device = Device::new(options.device)?;
        let info = device.info()?;
        log::info!("Ascend Qwen3: SoC {} device {}", info.soc, info.device_id);
        let weight_bytes = specs
            .values()
            .try_fold(0usize, |s, d| sum(&[s, product(&[product(d)?, 2])?]))?;
        let (block_size, blocks_per_slot, _padded_context) = kv_layout(options.max_context);
        let block_num = options.kv_blocks;
        let kv_elements = product(&[block_num, block_size, k])?;
        let max_rows = options.chunk_size.max(options.slots);
        let row_bytes = product(&[
            max_rows,
            sum(&[
                product(&[7, h])?,
                product(&[5, q])?,
                product(&[5, k])?,
                product(&[4, i])?,
            ])?,
            2,
        ])?;
        let logits_bytes = product(&[options.slots, c.decodable_vocab, 2])?;
        let scratch_bytes = sum(&[row_bytes, logits_bytes])?;
        let budget = sum(&[
            weight_bytes,
            product(&[kv_elements, 4, c.num_hidden_layers])?,
            scratch_bytes,
            512 << 20,
        ])?;
        log::info!(
            "Ascend Qwen3: SoC {} device {} slots={} kv_blocks={} context={} chunk={} prefill_budget={} estimated_bytes={budget}",
            info.soc,
            info.device_id,
            options.slots,
            options.kv_blocks,
            options.max_context,
            options.chunk_size,
            options.prefill_budget
        );
        let mut files = std::fs::read_dir(path)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect::<Vec<_>>();
        files.sort();
        ensure!(
            !files.is_empty(),
            "no safetensors weights in {}",
            path.display()
        );
        ensure!(
            i % 16 == 0 && q_dim % 16 == 0 && k_dim % 16 == 0,
            "qkv/gate_up dims must be 16-aligned for NZ packing"
        );
        let mut weights = HashMap::<String, Weight>::new();
        let mut gate_up_parts = GateUpParts::new();
        let mut qkv_parts = QkvParts::new();
        let mut tied_head: Option<Buffer<bf16>> = None;
        let mut stage: Vec<u8> = Vec::new();
        let kpad_h = h.div_ceil(16) * 16;
        let i_blocks = i / 16;
        let q_blocks = q_dim / 16;
        let k_blocks = k_dim / 16;
        // Upload a completed gate/up pair as soon as both halves are seen.
        let fuse_ready_pairs =
            |weights: &mut HashMap<String, Weight>, parts: &mut GateUpParts| -> Result<()> {
                let ready = parts
                    .iter()
                    .filter(|(_, (_, done))| done[0] && done[1])
                    .map(|(l, _)| *l)
                    .collect::<Vec<_>>();
                for l in ready {
                    let (combined, _) = parts
                        .remove(&l)
                        .with_context(|| format!("missing gate/up for layer {l}"))?;
                    weights.insert(
                        format!("model.layers.{l}.mlp.gate_up.weight"),
                        Arc::new(combined),
                    );
                }
                Ok(())
            };
        // Same streaming fuse for q/k/v projections into one [h, q+2k] NZ weight.
        let fuse_ready_qkv =
            |weights: &mut HashMap<String, Weight>, parts: &mut QkvParts| -> Result<()> {
                let ready = parts
                    .iter()
                    .filter(|(_, (_, done))| done[0] && done[1] && done[2])
                    .map(|(l, _)| *l)
                    .collect::<Vec<_>>();
                for l in ready {
                    let (combined, _) = parts
                        .remove(&l)
                        .with_context(|| format!("missing qkv for layer {l}"))?;
                    weights.insert(
                        format!("model.layers.{l}.self_attn.qkv.weight"),
                        Arc::new(combined),
                    );
                }
                Ok(())
            };
        for file in files {
            let handle = std::fs::File::open(&file)?;
            // Checkpoints must remain immutable for the lifetime of this mapping.
            let map = unsafe { memmap2::MmapOptions::new().map(&handle)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            for name in tensors.names() {
                if let Some(shape) = specs.get(name) {
                    ensure!(!weights.contains_key(name), "duplicate tensor {name}");
                    let t = tensors.tensor(name)?;
                    ensure!(
                        t.shape() == shape && t.dtype() == safetensors::Dtype::BF16,
                        "tensor {name}: expected BF16 {shape:?}, got {:?} {:?}",
                        t.dtype(),
                        t.shape()
                    );
                    let qkv_part = name.ends_with(".self_attn.q_proj.weight")
                        || name.ends_with(".self_attn.k_proj.weight")
                        || name.ends_with(".self_attn.v_proj.weight");
                    if qkv_part {
                        let layer = name
                            .split('.')
                            .nth(2)
                            .and_then(|value| value.parse::<usize>().ok())
                            .context("qkv layer index")?;
                        let (part_idx, out_dim, start_block) = if name.ends_with("q_proj.weight") {
                            (0usize, q_dim, 0usize)
                        } else if name.ends_with("k_proj.weight") {
                            (1, k_dim, q_blocks)
                        } else {
                            (2, k_dim, q_blocks + k_blocks)
                        };
                        if !qkv_parts.contains_key(&layer) {
                            let total_blocks = q_blocks + 2 * k_blocks;
                            let buf = device.alloc::<bf16>(total_blocks * kpad_h * 16)?;
                            qkv_parts.insert(layer, (buf, [false; 3]));
                        }
                        let entry = qkv_parts.get_mut(&layer).expect("qkv entry");
                        ensure!(!entry.1[part_idx], "duplicate {name}");
                        upload_packed_nz(&entry.0, start_block, t.data(), out_dim, h, &mut stage)?;
                        entry.1[part_idx] = true;
                        continue;
                    }
                    let gate_or_up = name.ends_with(".mlp.gate_proj.weight")
                        || name.ends_with(".mlp.up_proj.weight");
                    if gate_or_up {
                        let layer = name
                            .split('.')
                            .nth(2)
                            .and_then(|value| value.parse::<usize>().ok())
                            .context("gate/up layer index")?;
                        let part_idx = usize::from(name.ends_with(".mlp.up_proj.weight"));
                        if !gate_up_parts.contains_key(&layer) {
                            let buf = device.alloc::<bf16>(2 * i_blocks * kpad_h * 16)?;
                            gate_up_parts.insert(layer, (buf, [false; 2]));
                        }
                        let entry = gate_up_parts.get_mut(&layer).expect("gate/up entry");
                        ensure!(!entry.1[part_idx], "duplicate {name}");
                        upload_packed_nz(
                            &entry.0,
                            part_idx * i_blocks,
                            t.data(),
                            i,
                            h,
                            &mut stage,
                        )?;
                        entry.1[part_idx] = true;
                        continue;
                    }
                    let buffer = if name == "lm_head.weight" {
                        let buf = alloc_nz_weight(&device, c.decodable_vocab, h)?;
                        upload_packed_nz(&buf, 0, t.data(), c.decodable_vocab, h, &mut stage)?;
                        buf
                    } else if is_linear(name) {
                        let buf = alloc_nz_weight(&device, shape[0], shape[1])?;
                        upload_packed_nz(&buf, 0, t.data(), shape[0], shape[1], &mut stage)?;
                        buf
                    } else {
                        if name == "model.embed_tokens.weight" && c.tie_word_embeddings {
                            let buf = alloc_nz_weight(&device, c.decodable_vocab, h)?;
                            upload_packed_nz(&buf, 0, t.data(), c.decodable_vocab, h, &mut stage)?;
                            tied_head = Some(buf);
                        }
                        device.from_bytes(t.data())?
                    };
                    weights.insert(name.to_string(), Arc::new(buffer));
                }
            }
            // Drain pairs completed by this shard before reading the next one.
            fuse_ready_pairs(&mut weights, &mut gate_up_parts)?;
            fuse_ready_qkv(&mut weights, &mut qkv_parts)?;
            // The shard is fully consumed: drop its page-cache pages so a
            // 32 GiB pod can stream multi-GB checkpoints without reclaim churn.
            unsafe {
                let _ = map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
            }
        }
        for name in specs.keys() {
            if name.ends_with(".mlp.gate_proj.weight")
                || name.ends_with(".mlp.up_proj.weight")
                || name.ends_with(".self_attn.q_proj.weight")
                || name.ends_with(".self_attn.k_proj.weight")
                || name.ends_with(".self_attn.v_proj.weight")
            {
                continue;
            }
            ensure!(weights.contains_key(name), "missing tensor {name}");
        }
        // Whatever the shards left incomplete (split across files).
        fuse_ready_pairs(&mut weights, &mut gate_up_parts)?;
        fuse_ready_qkv(&mut weights, &mut qkv_parts)?;
        for l in 0..c.num_hidden_layers {
            if !weights.contains_key(&format!("model.layers.{l}.mlp.gate_up.weight")) {
                bail!("missing gate/up for layer {l}");
            }
            if !weights.contains_key(&format!("model.layers.{l}.self_attn.qkv.weight")) {
                bail!("missing qkv for layer {l}");
            }
        }
        let embedding = weights.remove("model.embed_tokens.weight").unwrap();
        let head = if c.tie_word_embeddings {
            Arc::new(tied_head.context("missing tied embedding head")?)
        } else {
            weights.remove("lm_head.weight").unwrap()
        };
        let final_norm = weights.remove("model.norm.weight").unwrap();
        let mut layers = Vec::new();
        for l in 0..c.num_hidden_layers {
            let mut take = |name: &str| {
                weights
                    .remove(&format!("model.layers.{l}.{name}.weight"))
                    .unwrap()
            };
            layers.push(Layer {
                input_norm: take("input_layernorm"),
                post_norm: take("post_attention_layernorm"),
                qkv: take("self_attn.qkv"),
                o: take("self_attn.o_proj"),
                q_norm: take("self_attn.q_norm"),
                k_norm: take("self_attn.k_norm"),
                gate_up: take("mlp.gate_up"),
                down: take("mlp.down_proj"),
                keys: device.alloc(kv_elements)?,
                values: device.alloc(kv_elements)?,
            });
        }
        let nqkv_dim = product(&[
            c.num_attention_heads + 2 * c.num_key_value_heads,
            c.head_dim,
        ])?;
        let scratch = Scratch {
            ids: device.alloc(max_rows)?,
            selection: device.alloc(max_rows)?,
            hidden: device.alloc(max_rows * h)?,
            norm: device.alloc(max_rows * h)?,
            residual: device.alloc(max_rows * h)?,
            projected: device.alloc(max_rows * h)?,
            qkv: device.alloc(max_rows * nqkv_dim)?,
            qn: device.alloc(max_rows * q)?,
            cos_sin_rows: device.alloc(max_rows * 2 * c.head_dim)?,
            rope_idx: device.alloc(max_rows * 2)?,
            kv_index: device.alloc(max_rows)?,
            block_table: device.alloc(max_rows * blocks_per_slot)?,
            attn: device.alloc(max_rows * q)?,
            gate_up: device.alloc(max_rows * 2 * i)?,
            activation: device.alloc(max_rows * i)?,
            selected: device.alloc(max_rows * h)?,
            logits: device.alloc(max_rows * c.decodable_vocab)?,
            predictions: device.alloc(max_rows)?,
        };
        let rope_cache = rope_cache_table(&device, options.max_context, c.head_dim, c.rope_theta)?;
        // PFA V3 sparse_mode=3 requires the fixed compressed [2048, 2048]
        // causal mask: any other side fails ACLNN mask validation with
        // 561103 (validated in aclnn-smoke: [4096, 4096] is rejected even for
        // short queries). The compressed mask covers any context length.
        let mask_dim = 2048;
        let mut causal = vec![0i8; mask_dim * mask_dim];
        for i in 0..mask_dim {
            let row = i * mask_dim;
            for j in (i + 1)..mask_dim {
                causal[row + j] = 1;
            }
        }
        let mask = device.from_slice(&causal)?;
        device.synchronize()?;
        Ok(Self {
            device,
            config: c,
            options,
            layers,
            embedding,
            head,
            final_norm,
            rope_cache: Arc::new(rope_cache),
            mask,
            scratch,
            lengths: vec![0; options.slots],
            slot_blocks: (0..options.slots)
                .map(|s| {
                    (0..blocks_per_slot)
                        .map(|k| (s * blocks_per_slot + k) as i32)
                        .filter(|&b| (b as usize) < block_num)
                        .collect::<Vec<i32>>()
                })
                .collect(),
            last_output_rows: 0,
            poisoned: false,
            block_size,
            blocks_per_slot,
            block_num,
            capture: None,
        })
    }
    pub fn options(&self) -> ModelOptions {
        self.options
    }
    pub(crate) fn device_handle(&self) -> Device {
        self.device.clone()
    }
    pub(crate) fn config_ref(&self) -> &Config {
        &self.config
    }
    /// Gather target embedding rows into `out` (`[rows, hidden]`).
    pub(crate) fn embed_into(
        &self,
        ids: &Buffer<u32>,
        out: &mut Buffer<bf16>,
        rows: usize,
    ) -> Result<()> {
        ops::embedding(
            &self.device,
            &self.embedding,
            ids,
            out,
            rows,
            self.config.hidden_size,
            self.config.vocab_size,
        )
    }
    /// Project `[rows, hidden]` through the target LM head into logits.
    pub(crate) fn head_into(
        &self,
        x: &Buffer<bf16>,
        out: &mut Buffer<bf16>,
        rows: usize,
    ) -> Result<()> {
        ops::gemm_nz(
            &self.device,
            &self.head,
            x,
            out,
            rows,
            self.config.decodable_vocab,
            self.config.hidden_size,
        )
    }
    /// Capture the residual-stream hidden state after the given target layers
    /// on every forward. Used by the DFlash draft context materialization.
    pub(crate) fn enable_capture(&mut self, layers: &[usize]) -> Result<()> {
        ensure!(!layers.is_empty(), "empty capture layer list");
        ensure!(
            layers.windows(2).all(|pair| pair[0] < pair[1]),
            "capture layers must be strictly increasing"
        );
        ensure!(
            layers.iter().all(|&l| l < self.config.num_hidden_layers),
            "capture layer out of range"
        );
        let max_rows = self.options.chunk_size.max(self.options.slots);
        let mut buffers = Vec::with_capacity(layers.len());
        for _ in layers {
            buffers.push(
                self.device
                    .alloc::<bf16>(max_rows * self.config.hidden_size)?,
            );
        }
        let zeros = self
            .device
            .from_slice(&vec![bf16::ZERO; max_rows * self.config.hidden_size])?;
        self.capture = Some(Capture {
            layers: layers.to_vec(),
            buffers,
            zeros,
        });
        Ok(())
    }
    pub(crate) fn captured_layer(&self, idx: usize) -> Result<&Buffer<bf16>> {
        self.capture
            .as_ref()
            .and_then(|c| c.buffers.get(idx))
            .ok_or_else(|| anyhow::anyhow!("capture layer {idx} not enabled"))
    }
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    pub fn output_vocab_size(&self) -> usize {
        self.config.decodable_vocab
    }
    pub fn eos_ids(&self) -> &[u32] {
        &self.config.stop_token_ids
    }
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            !self.poisoned,
            "model has a failed GPU step; reload it before reuse"
        );
        ensure!(slot < self.options.slots, "slot out of range");
        self.device.synchronize()?;
        self.lengths[slot] = 0;
        Ok(())
    }
    /// Start a slot's next KV append at `position` (used after a prefix-cache
    /// hit so only the uncached suffix is prefilled).
    pub fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
        ensure!(slot < self.options.slots, "slot out of range");
        ensure!(
            position < self.options.max_context,
            "slot position out of range"
        );
        self.lengths[slot] = position;
        Ok(())
    }
    /// KV geometry: `(block_size, max_blocks_per_request, total_blocks)`.
    pub fn kv_geometry(&self) -> (usize, usize, usize) {
        (self.block_size, self.blocks_per_slot, self.block_num)
    }
    /// Assign the physical KV blocks backing a logical slot. The scheduler's
    /// block pool calls this on admission; ids must be in `0..block_num`.
    pub fn set_slot_blocks(&mut self, slot: usize, blocks: &[i32]) -> Result<()> {
        ensure!(slot < self.options.slots, "slot out of range");
        ensure!(
            !blocks.is_empty() && blocks.len() <= self.blocks_per_slot,
            "slot block table length {} outside 1..={}",
            blocks.len(),
            self.blocks_per_slot
        );
        ensure!(
            blocks
                .iter()
                .all(|&b| b >= 0 && (b as usize) < self.block_num),
            "slot block id out of range"
        );
        self.slot_blocks[slot] = blocks.to_vec();
        Ok(())
    }
    /// Append a ragged batch; every slot's positions must extend its current prefix.
    /// `outputs` selects rows whose next-token logits the caller needs.
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &mut self,
        rows: usize,
        outputs_len: usize,
        host_slots: &[i32],
        host_positions: &[i32],
        temps: &mut Vec<usize>,
    ) -> Result<()> {
        let s = &mut self.scratch;
        let c = &self.config;
        let d = &self.device;
        let rope_table = Arc::clone(&self.rope_cache);
        let mask = &self.mask;
        let mut capture = self.capture.as_mut();
        let (h, i, q) = (
            c.hidden_size,
            c.intermediate_size,
            product(&[c.num_attention_heads, c.head_dim])?,
        );
        let nq = c.num_attention_heads;
        let nk = c.num_key_value_heads;
        let dim = c.head_dim;
        let nqkv_dim = (nq + 2 * nk) * dim;
        let context = self.options.max_context;
        let block_size = self.block_size;
        let blocks_per_slot = self.blocks_per_slot;
        let block_num = self.block_num;
        ops::embedding(
            d,
            &self.embedding,
            &s.ids,
            &mut s.hidden,
            rows,
            h,
            c.vocab_size,
        )?;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let step = || -> Result<()> {
                // The MLP residual of the previous layer is still in
                // s.residual / s.projected. Fuse its add with this layer's
                // input norm; layer 0 takes the embedding hidden state.
                if idx == 0 {
                    ops::norm(
                        d,
                        &s.hidden,
                        &layer.input_norm,
                        &mut s.norm,
                        rows,
                        h,
                        c.rms_norm_eps,
                    )?;
                } else {
                    ops::add_norm(
                        d,
                        &s.residual,
                        &s.projected,
                        &layer.input_norm,
                        &mut s.hidden,
                        &mut s.norm,
                        rows,
                        h,
                        c.rms_norm_eps,
                    )?;
                    if let Some(cap) = capture.as_deref_mut() {
                        if let Some(pos) = cap.layers.iter().position(|&l| l == idx - 1) {
                            ops::add(d, &s.hidden, &cap.zeros, &mut cap.buffers[pos], rows * h)?;
                        }
                    }
                }
                ops::gemm_nz(d, &layer.qkv, &s.norm, &mut s.qkv, rows, nqkv_dim, h)?;
                // Gather per-row cos/sin (cos rows then sin rows) from the
                // combined rotary table.
                ops::embedding(
                    d,
                    &rope_table,
                    &s.rope_idx,
                    &mut s.cos_sin_rows,
                    2 * rows,
                    dim,
                    2 * context,
                )?;
                ops::qkv_rms_norm_rope_cache(
                    d,
                    &s.qkv,
                    &layer.q_norm,
                    &layer.k_norm,
                    &s.cos_sin_rows,
                    &s.kv_index,
                    &mut s.qn,
                    &mut layer.keys,
                    &mut layer.values,
                    rows,
                    nq,
                    nk,
                    dim,
                    c.rms_norm_eps,
                    block_size,
                    block_num,
                )?;
                // Attention: contiguous single-token runs batch into one
                // decode FIA call; longer same-slot runs are prefill calls.
                let mut r = 0usize;
                while r < rows {
                    let mut e = r + 1;
                    while e < rows
                        && host_slots[e] == host_slots[r]
                        && host_positions[e] == host_positions[e - 1] + 1
                    {
                        e += 1;
                    }
                    if e - r > 1 {
                        let seq_kv = i64::from(host_positions[e - 1]) + 1;
                        ops::attention_fia_prefill(
                            d,
                            &s.qn,
                            &layer.keys,
                            &layer.values,
                            &mut s.attn,
                            &s.block_table,
                            mask,
                            r,
                            e - r,
                            seq_kv,
                            rows,
                            nq,
                            nk,
                            dim,
                            block_size,
                            blocks_per_slot,
                            block_num,
                            temps,
                        )?;
                        r = e;
                    } else {
                        let start = r;
                        let mut batch = 0usize;
                        let mut seqs = Vec::new();
                        while r < rows {
                            if r + 1 < rows
                                && host_slots[r + 1] == host_slots[r]
                                && host_positions[r + 1] == host_positions[r] + 1
                            {
                                break;
                            }
                            batch += 1;
                            seqs.push(i64::from(host_positions[r]) + 1);
                            r += 1;
                            if r >= rows {
                                break;
                            }
                        }
                        ops::attention_fia_decode(
                            d,
                            &s.qn,
                            &layer.keys,
                            &layer.values,
                            &mut s.attn,
                            &s.block_table,
                            start,
                            batch,
                            &seqs,
                            rows,
                            nq,
                            nk,
                            dim,
                            block_size,
                            blocks_per_slot,
                            block_num,
                            temps,
                        )?;
                    }
                }
                ops::gemm_nz(d, &layer.o, &s.attn, &mut s.projected, rows, h, q)?;
                ops::add_norm(
                    d,
                    &s.hidden,
                    &s.projected,
                    &layer.post_norm,
                    &mut s.residual,
                    &mut s.norm,
                    rows,
                    h,
                    c.rms_norm_eps,
                )?;
                ops::gemm_nz(d, &layer.gate_up, &s.norm, &mut s.gate_up, rows, 2 * i, h)?;
                ops::swiglu(d, &s.gate_up, &mut s.activation, rows, i)?;
                ops::gemm_nz(d, &layer.down, &s.activation, &mut s.projected, rows, h, i)?;
                // Leave residual+projected for the next layer's AddRmsNorm,
                // or for the final AddRmsNorm after the loop.
                Ok(())
            };
            let mut step = step;
            step().with_context(|| format!("Ascend Qwen3 layer {idx}"))?;
        }
        ops::add_norm(
            d,
            &s.residual,
            &s.projected,
            &self.final_norm,
            &mut s.hidden,
            &mut s.norm,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        if let Some(cap) = capture {
            if let Some(pos) = cap
                .layers
                .iter()
                .position(|&l| l == c.num_hidden_layers - 1)
            {
                ops::add(d, &s.hidden, &cap.zeros, &mut cap.buffers[pos], rows * h)?;
            }
        }
        ops::embedding(
            d,
            &s.norm,
            &s.selection,
            &mut s.selected,
            outputs_len,
            h,
            rows,
        )?;
        ops::gemm_nz(
            d,
            &self.head,
            &s.selected,
            &mut s.logits,
            outputs_len,
            c.decodable_vocab,
            h,
        )?;
        ops::top1(
            d,
            &s.logits,
            &mut s.predictions,
            outputs_len,
            c.decodable_vocab,
        )?;
        Ok(())
    }

    pub fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        ensure!(
            !self.poisoned,
            "model has a failed GPU step; reload it before reuse"
        );
        let rows = input.len();
        ensure!(
            rows > 0 && rows <= self.options.chunk_size.max(self.options.slots),
            "forward exceeds row capacity"
        );
        ensure!(
            !outputs.is_empty() && outputs.len() <= rows && outputs.iter().all(|&r| r < rows),
            "invalid output row selection"
        );
        ensure!(
            outputs.len() <= self.options.chunk_size.max(self.options.slots),
            "output row count exceeds row capacity"
        );
        let mut next = self.lengths.clone();
        for t in input {
            ensure!(
                t.slot < self.options.slots
                    && t.position < self.options.max_context
                    && (t.token as usize) < self.config.vocab_size,
                "token/slot/position out of bounds"
            );
            ensure!(
                t.position == next[t.slot],
                "noncontiguous KV append for slot {}: got {}, expected {}",
                t.slot,
                t.position,
                next[t.slot]
            );
            ensure!(
                (t.position / self.block_size) < self.slot_blocks[t.slot].len(),
                "position {} exceeds assigned KV blocks for slot {}",
                t.position,
                t.slot
            );
            next[t.slot] += 1;
        }
        // Any subsequent error may leave partially written KV. Validation errors
        // above are recoverable; GPU execution errors require a fresh model.
        self.poisoned = true;
        self.last_output_rows = 0;
        let context = self.options.max_context;
        let blocks_per_slot = self.blocks_per_slot;
        {
            let s = &mut self.scratch;
            s.ids
                .write(&input.iter().map(|t| t.token).collect::<Vec<_>>())?;
            s.selection
                .write(&outputs.iter().map(|&r| r as u32).collect::<Vec<_>>())?;
            let mut ridx = Vec::with_capacity(2 * rows);
            for t in input {
                ridx.push(t.position as u32);
            }
            for t in input {
                ridx.push((context + t.position) as u32);
            }
            s.rope_idx.write(&ridx)?;
            let kids = input
                .iter()
                .map(|t| {
                    let blocks = &self.slot_blocks[t.slot];
                    let bi = t.position / self.block_size;
                    let off = t.position % self.block_size;
                    blocks[bi] as i64 * self.block_size as i64 + off as i64
                })
                .collect::<Vec<_>>();
            s.kv_index.write(&kids)?;
            let mut bt = Vec::with_capacity(rows * blocks_per_slot);
            for t in input {
                let blocks = &self.slot_blocks[t.slot];
                for k in 0..blocks_per_slot {
                    bt.push(blocks.get(k).copied().unwrap_or(0));
                }
            }
            s.block_table.write(&bt)?;
        }
        let host_slots = input.iter().map(|t| t.slot as i32).collect::<Vec<_>>();
        let host_positions = input.iter().map(|t| t.position as i32).collect::<Vec<_>>();
        let mut temps: Vec<usize> = Vec::new();
        let result = self.run_layers(
            rows,
            outputs.len(),
            &host_slots,
            &host_positions,
            &mut temps,
        );
        if let Err(err) = result {
            for t in temps {
                crate::device::destroy_int_array(t);
            }
            return Err(err);
        }
        // One synchronization per forward; individual ops no longer sync.
        let flushed = self.device.flush_deferred();
        let ids = self.scratch.predictions.read(outputs.len());
        for t in temps {
            crate::device::destroy_int_array(t);
        }
        flushed?;
        let ids = ids?;
        self.lengths = next;
        self.last_output_rows = outputs.len();
        self.poisoned = false;
        Ok(ids)
    }
    pub fn logits(&self) -> Result<Vec<Vec<f32>>> {
        ensure!(!self.poisoned, "logits unavailable after a failed GPU step");
        let width = self.config.decodable_vocab;
        let values = self.scratch.logits.read(self.last_output_rows * width)?;
        Ok(values
            .chunks(width)
            .map(|row| row.iter().map(|x| x.to_f32()).collect())
            .collect())
    }
}
