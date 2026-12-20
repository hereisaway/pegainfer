use std::collections::BTreeSet;

use clap::Args;
use clap::FromArgMatches;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::KvCapacity;
use pegainfer_frontend::engine::LaunchedEngine;
use pegainfer_frontend::engine::spawn_scheduler;
use pegainfer_frontend::model_line::CliError;
use pegainfer_frontend::model_line::LaunchContext;
use pegainfer_frontend::model_line::ModelLine;

use super::DFlashConfig;
use super::DFlashDraft;
use super::Model;
use super::ModelOptions;
use super::scheduler::AscendScheduler;
use super::scheduler::DraftModel;
use super::scheduler::ExecutorModel;
pub static MODEL_LINE: AscendQwen3Line = AscendQwen3Line;
pub struct AscendQwen3Line;
#[derive(Args)]
struct AscendArgs {
    /// Maximum prompt + completion length per request, reserved in every slot.
    #[arg(long, default_value_t = 4096)]
    ascend_max_context: usize,
    /// Number of simultaneous requests; each owns a fixed KV reservation.
    #[arg(long, default_value_t = 4)]
    ascend_slots: usize,
    /// Maximum rows per eager prefill/decode step.
    #[arg(long, default_value_t = 512)]
    ascend_chunk_size: usize,
    /// Maximum prefill rows in a step that also carries decode rows.
    #[arg(long, default_value_t = 128)]
    ascend_prefill_budget: usize,
    /// Total physical KV blocks in the paged pool (default: slots x blocks per request).
    #[arg(long)]
    ascend_kv_blocks: Option<usize>,
    /// Optional Qwen3 draft model path for greedy speculative decoding.
    #[arg(long)]
    ascend_draft_model_path: Option<String>,
    /// Draft tokens proposed per verify step when a draft model is set.
    #[arg(long, default_value_t = 3)]
    ascend_spec_tokens: usize,
    /// Cap on total verify rows per speculative step (0 = no cap).
    #[arg(long, default_value_t = 80)]
    ascend_spec_row_budget: usize,
}
impl ModelLine for AscendQwen3Line {
    fn name(&self) -> &'static str {
        "Qwen3 Ascend"
    }
    fn probe(&self, value: &serde_json::Value) -> Result<(), String> {
        super::config::probe_config_json(value).map_err(|e| e.to_string())
    }
    fn augment_cli(&self, cmd: clap::Command) -> clap::Command {
        <AscendArgs as clap::Args>::augment_args(cmd)
    }
    fn consumed_shared_args(&self) -> &'static [&'static str] {
        &["device_ordinal", "tp_size", "cuda_graph", "no_prefix_cache"]
    }
    fn serve_plan(
        &self,
        _ctx: &LaunchContext<'_>,
    ) -> Result<pegainfer_frontend::model_line::ServePlan, CliError> {
        Ok(pegainfer_frontend::model_line::ServePlan {
            extend_router: Some(pegainfer_frontend::vllm::greedy_text_routes),
            ..Default::default()
        })
    }
    fn validate(
        &self,
        ctx: &LaunchContext<'_>,
        provided: &BTreeSet<String>,
    ) -> Result<(), CliError> {
        if ctx.shared.tp_size != 1 {
            return Err(CliError::rule("Ascend first release requires --tp-size=1"));
        }
        if provided.contains("cuda_graph") && ctx.shared.cuda_graph {
            return Err(CliError::rule(
                "Ascend first release is eager; use --cuda-graph=false",
            ));
        }
        Ok(())
    }
    fn launch(&self, ctx: &LaunchContext<'_>) -> anyhow::Result<LaunchedEngine> {
        let args = AscendArgs::from_arg_matches(ctx.matches)?;
        let (block_size, blocks_per_slot, _) = super::model::kv_layout(args.ascend_max_context);
        let kv_blocks = args
            .ascend_kv_blocks
            .unwrap_or(args.ascend_slots * blocks_per_slot);
        let draft_path = args.ascend_draft_model_path.as_deref();
        let draft_is_dflash = match draft_path {
            Some(path) => DFlashConfig::is_dflash_checkpoint(path)?,
            None => false,
        };
        if let Some(path) = draft_path {
            if draft_is_dflash {
                let cfg = DFlashConfig::from_file(path)?;
                anyhow::ensure!(
                    (1..=cfg.block_size.saturating_sub(1).max(1))
                        .contains(&args.ascend_spec_tokens),
                    "ascend-spec-tokens must be 1..={} for a block-{} DFlash draft",
                    cfg.block_size.saturating_sub(1),
                    cfg.block_size
                );
            } else {
                anyhow::ensure!(
                    (1..=8).contains(&args.ascend_spec_tokens),
                    "ascend-spec-tokens must be 1..=8"
                );
            }
            if !ctx.shared.no_prefix_cache {
                log::info!(
                    "Ascend speculative decoding disables the prefix cache (draft KV is not cached)"
                );
            }
            log::info!(
                "Ascend draft model: {path} ({} , spec_tokens={})",
                if draft_is_dflash {
                    "DFlash block drafter"
                } else {
                    "autoregressive Qwen3 drafter"
                },
                args.ascend_spec_tokens
            );
        }
        let o = ModelOptions {
            device: ctx.shared.device_ordinal,
            max_context: args.ascend_max_context,
            slots: args.ascend_slots,
            kv_blocks,
            chunk_size: args.ascend_chunk_size,
            prefill_budget: args.ascend_prefill_budget,
            prefix_cache: !ctx.shared.no_prefix_cache && draft_path.is_none(),
            spec_row_budget: args.ascend_spec_row_budget,
        };
        let mut model = Model::load(&ctx.shared.model_path, o)?;
        let draft = match draft_path {
            Some(path) if draft_is_dflash => {
                let d = DFlashDraft::load(&model, path, o)?;
                model.enable_capture(&d.config().target_layer_ids)?;
                Some(DraftModel::DFlash(d))
            }
            Some(path) => {
                let d = Model::load(path, o)?;
                anyhow::ensure!(
                    d.vocab_size() == model.vocab_size(),
                    "draft model vocab size {} != target {}",
                    d.vocab_size(),
                    model.vocab_size()
                );
                Some(DraftModel::Auto(d))
            }
            None => None,
        };
        let spec_tokens = if draft.is_some() {
            args.ascend_spec_tokens
        } else {
            0
        };
        if ctx.shared.cuda_graph {
            log::info!(
                "Using eager execution: the shared cuda_graph default is ignored by the Ascend backend"
            );
        }
        log::info!(
            "Ascend profile: BF16, TP1, eager, greedy, paged KV blocks; prefix cache {}; spec_tokens={}",
            if o.prefix_cache {
                "enabled"
            } else {
                "disabled"
            },
            spec_tokens
        );
        let scheduler = spawn_scheduler(
            "qwen3-ascend",
            AscendScheduler::new(ExecutorModel::new(model, draft, spec_tokens)),
        );
        Ok(Engine {
            schedulers: vec![scheduler],
            info: EngineInfo {
                kv_capacity: Some(KvCapacity {
                    total_blocks: o.kv_blocks,
                    block_size,
                }),
                servable_len: Some(o.max_context as u32),
                max_num_seqs: None,
            },
            lora: None,
        }
        .into())
    }
}
