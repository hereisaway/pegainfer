use std::collections::HashMap;
use std::collections::VecDeque;

use anyhow::Result;
use anyhow::ensure;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;

use super::DFlashDraft;
use super::Model;
use super::ModelOptions;
use super::TokenInput;

// The scheduler contract can be exercised without initializing a GPU, including
// cancellation during forward and fatal execution errors. Numeric qualification
// continues to use the real Model and the independent HF golden oracle.
pub(super) trait Executor: Send {
    fn options(&self) -> ModelOptions;
    fn vocab_size(&self) -> usize;
    fn eos_ids(&self) -> &[u32];
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>>;
    fn kv_geometry(&self) -> (usize, usize, usize);
    fn set_slot_blocks(&mut self, slot: usize, blocks: &[i32]) -> Result<()>;
    fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()>;
    /// Number of draft tokens proposed per verify step (0 = no speculative decoding).
    fn spec_tokens(&self) -> usize {
        0
    }
    /// Run one draft-model forward step (mirrors `forward`).
    fn draft_forward(&mut self, _input: &[TokenInput], _outputs: &[usize]) -> Result<Vec<u32>> {
        anyhow::bail!("no draft model configured")
    }
    /// Advance the draft model's KV over prefill rows that the target just ran.
    fn mirror_prefill(&mut self, _input: &[TokenInput]) -> Result<()> {
        Ok(())
    }
    /// Whether the draft model proposes a whole block in one forward (DFlash)
    /// instead of autoregressive per-token draft forwards.
    fn block_draft(&self) -> bool {
        false
    }
    /// One block-draft proposal round: one seed (slot/position/current token)
    /// per active request, returning per-seed candidate tokens.
    fn draft_block(
        &mut self,
        _seeds: &[TokenInput],
        _max_drafts: usize,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        Ok(None)
    }
    /// Materialize target-captured hidden states into the draft context KV
    /// after a target forward (DFlash only).
    fn after_target_forward(&mut self, _input: &[TokenInput]) -> Result<()> {
        Ok(())
    }
}

impl Executor for Model {
    fn options(&self) -> ModelOptions {
        Self::options(self)
    }
    fn vocab_size(&self) -> usize {
        Self::vocab_size(self)
    }
    fn eos_ids(&self) -> &[u32] {
        Self::eos_ids(self)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        Self::reset_slot(self, slot)
    }
    fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        Self::forward(self, input, outputs)
    }
    fn kv_geometry(&self) -> (usize, usize, usize) {
        Self::kv_geometry(self)
    }
    fn set_slot_blocks(&mut self, slot: usize, blocks: &[i32]) -> Result<()> {
        Self::set_slot_blocks(self, slot, blocks)
    }
    fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
        Self::set_slot_position(self, slot, position)
    }
}
pub(super) enum DraftModel {
    Auto(Model),
    DFlash(DFlashDraft),
}
pub(super) struct ExecutorModel {
    target: Model,
    draft: Option<DraftModel>,
    spec_tokens: usize,
}
impl ExecutorModel {
    pub(super) fn new(target: Model, draft: Option<DraftModel>, spec_tokens: usize) -> Self {
        Self {
            target,
            draft,
            spec_tokens,
        }
    }
}
impl Executor for ExecutorModel {
    fn options(&self) -> ModelOptions {
        self.target.options()
    }
    fn vocab_size(&self) -> usize {
        self.target.vocab_size()
    }
    fn eos_ids(&self) -> &[u32] {
        self.target.eos_ids()
    }
    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.target.reset_slot(slot)?;
        match self.draft.as_mut() {
            Some(DraftModel::Auto(d)) => d.reset_slot(slot)?,
            Some(DraftModel::DFlash(d)) => d.reset_slot(slot)?,
            None => {}
        }
        Ok(())
    }
    fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        if let Some(DraftModel::DFlash(d)) = self.draft.as_mut() {
            d.ensure_warmed()?;
        }
        self.target.forward(input, outputs)
    }
    fn kv_geometry(&self) -> (usize, usize, usize) {
        self.target.kv_geometry()
    }
    fn set_slot_blocks(&mut self, slot: usize, blocks: &[i32]) -> Result<()> {
        self.target.set_slot_blocks(slot, blocks)?;
        if let Some(DraftModel::Auto(d)) = self.draft.as_mut() {
            d.set_slot_blocks(slot, blocks)?;
        }
        Ok(())
    }
    fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
        self.target.set_slot_position(slot, position)?;
        match self.draft.as_mut() {
            Some(DraftModel::Auto(d)) => d.set_slot_position(slot, position)?,
            Some(DraftModel::DFlash(d)) => d.set_slot_position(slot, position)?,
            None => {}
        }
        Ok(())
    }
    fn spec_tokens(&self) -> usize {
        if self.draft.is_some() {
            self.spec_tokens
        } else {
            0
        }
    }
    fn block_draft(&self) -> bool {
        matches!(self.draft, Some(DraftModel::DFlash(_)))
    }
    fn draft_forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        match self.draft.as_mut() {
            Some(DraftModel::Auto(d)) => d.forward(input, outputs),
            Some(DraftModel::DFlash(_)) => {
                anyhow::bail!("block draft model does not support autoregressive draft_forward")
            }
            None => anyhow::bail!("no draft model configured"),
        }
    }
    fn draft_block(
        &mut self,
        seeds: &[TokenInput],
        max_drafts: usize,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        match self.draft.as_mut() {
            Some(DraftModel::DFlash(d)) => {
                d.ensure_warmed()?;
                Ok(Some(d.propose(&self.target, seeds, max_drafts)?))
            }
            _ => Ok(None),
        }
    }
    fn mirror_prefill(&mut self, input: &[TokenInput]) -> Result<()> {
        if let Some(DraftModel::Auto(d)) = self.draft.as_mut() {
            let outputs = [input.len() - 1];
            d.forward(input, &outputs)?;
        }
        Ok(())
    }
    fn after_target_forward(&mut self, input: &[TokenInput]) -> Result<()> {
        if let Some(DraftModel::DFlash(d)) = self.draft.as_mut() {
            d.ensure_warmed()?;
            d.materialize_from_capture(&self.target, input)?;
        }
        Ok(())
    }
}
struct Active {
    id: RequestId,
    request: Request,
    slot: usize,
    cursor: usize,
    generated: usize,
    last: u32,
    blocks: Vec<i32>,
    /// Per-block cache key: `Some(hash)` iff the block is resident in the
    /// prefix cache (matcher-owned or registered after being fully prefilled).
    hashes: Vec<Option<u128>>,
    /// Chain hash of each full prompt block (valid for `0..prompt_block_hashes.len()`).
    prompt_block_hashes: Vec<u128>,
    /// Chain hash per fully written block (prompt + decode tokens).
    chain: Vec<u128>,
    /// Emitted tokens in order (positions `prompt_len..` of the KV stream).
    generated_tokens: Vec<u32>,
    /// Blocks whose hash already existed (owned by another request) -> freed on release.
    skipped: Vec<bool>,
    matched_blocks: usize,
    /// False after preemption until the request is re-armed with KV blocks.
    armed: bool,
    /// While >0 the request is recomputing positions `cursor..recompute_until`
    /// (prompt + already emitted tokens) into fresh blocks.
    recompute_until: usize,
    /// Token positions whose KV has been written (prefix blocks count as written).
    kv_written: usize,
    spec_proposed: usize,
    spec_accepted: usize,
}
struct PrefixEntry {
    id: i32,
    refs: usize,
    tick: u64,
}

/// Deterministic 128-bit chained hash of one full block of prompt tokens.
fn block_hash(parent: u128, tokens: &[u32]) -> u128 {
    let mut h = parent ^ 0x9e3779b97f4a7c1500000100000001b3u128;
    for &t in tokens {
        h ^= t as u128;
        h = h.wrapping_mul(0x00000100000001b3);
        h ^= h >> 29;
    }
    let mut x = h;
    x ^= x >> 32;
    x = x.wrapping_mul(0x9e3779b97f4a7c15);
    x ^= x >> 32;
    x
}
pub(super) struct AscendScheduler<M = Model> {
    model: M,
    waiting: VecDeque<QueuedRequest>,
    active: Vec<Active>,
    free: Vec<usize>,
    free_blocks: Vec<usize>,
    block_size: usize,
    blocks_per_slot: usize,
    total_blocks: usize,
    prefix_enabled: bool,
    prefix_entries: HashMap<u128, PrefixEntry>,
    evictor: VecDeque<(u128, u64)>,
    tick: u64,
}
impl<M: Executor> AscendScheduler<M> {
    pub(super) fn new(model: M) -> Self {
        let slots = model.options().slots;
        let (block_size, blocks_per_slot, block_num) = model.kv_geometry();
        let prefix_enabled = model.options().prefix_cache;
        Self {
            model,
            waiting: VecDeque::new(),
            active: Vec::new(),
            free: (0..slots).rev().collect(),
            free_blocks: (0..block_num).rev().collect(),
            block_size,
            blocks_per_slot,
            total_blocks: block_num,
            prefix_enabled,
            prefix_entries: HashMap::new(),
            evictor: VecDeque::new(),
            tick: 0,
        }
    }
    /// Evict unreferenced cached prefix blocks (LRU) until `need` free blocks exist.
    fn evict_for(&mut self, need: usize) {
        while self.free_blocks.len() < need {
            let Some((h, t)) = self.evictor.pop_front() else {
                break;
            };
            let valid = matches!(
                self.prefix_entries.get(&h),
                Some(e) if e.refs == 0 && e.tick == t
            );
            if valid {
                if let Some(e) = self.prefix_entries.remove(&h) {
                    log::info!("Ascend prefix-cache evict block {}", e.id);
                    self.free_blocks.push(e.id as usize);
                }
            }
        }
    }
    /// Preempt one armed active request with the most blocks: release its KV
    /// blocks and mark it for recompute (position 0, prompt + emitted tokens).
    /// Grow one request's private block list on demand (lazy decode allocation).
    fn ensure_request_blocks(&mut self, idx: usize, want: usize) -> bool {
        while self.active[idx].blocks.len() < want {
            self.evict_for(1);
            if self.free_blocks.is_empty() && !self.preempt_one_except(idx) {
                return false;
            }
            let Some(b) = self.free_blocks.pop() else {
                return false;
            };
            let a = &mut self.active[idx];
            a.blocks.push(b as i32);
            a.hashes.push(None);
            a.skipped.push(false);
        }
        let slot = self.active[idx].slot;
        let blocks = self.active[idx].blocks.clone();
        self.model.set_slot_blocks(slot, &blocks).is_ok()
    }
    fn preempt_one_except(&mut self, exclude: usize) -> bool {
        let Some(idx) = self
            .active
            .iter()
            .enumerate()
            .filter(|(i, a)| *i != exclude && a.armed && !a.blocks.is_empty())
            .max_by_key(|(_, a)| (a.generated_tokens.is_empty(), a.blocks.len()))
            .map(|(i, _)| i)
        else {
            return false;
        };
        Self::release_blocks(
            &mut self.prefix_entries,
            &mut self.free_blocks,
            &mut self.evictor,
            &mut self.tick,
            &self.active[idx],
        );
        let a = &mut self.active[idx];
        let prompt_len = a.request.prompt_tokens.len();
        // If tokens were already emitted, recompute only up to the position
        // before the last emitted token: the decode step that writes it (and
        // produces the next logits) follows normally.
        a.recompute_until = if a.generated_tokens.is_empty() {
            prompt_len.max(1)
        } else {
            (prompt_len + a.generated_tokens.len() - 1).max(1)
        };
        a.armed = false;
        a.cursor = 0;
        a.kv_written = 0;
        a.blocks.clear();
        a.hashes.clear();
        a.skipped.clear();
        a.chain.clear();
        a.prompt_block_hashes.clear();
        a.matched_blocks = 0;
        true
    }
    /// Try to re-arm preempted active requests (recompute their whole stream)
    /// before admitting new work.
    fn arm_preempted(&mut self) {
        for idx in 0..self.active.len() {
            let (armed, recompute_until, slot) = {
                let a = &self.active[idx];
                (a.armed, a.recompute_until, a.slot)
            };
            if armed {
                continue;
            }
            let need = recompute_until.div_ceil(self.block_size).max(1);
            if need > self.blocks_per_slot {
                continue;
            }
            self.evict_for(need);
            if self.free_blocks.len() < need {
                continue;
            }
            let mut blocks = Vec::with_capacity(need);
            for _ in 0..need {
                blocks.push(self.free_blocks.pop().expect("checked free blocks") as i32);
            }
            if self.model.set_slot_blocks(slot, &blocks).is_err()
                || self.model.set_slot_position(slot, 0).is_err()
            {
                self.free_blocks.extend(blocks.iter().map(|&b| b as usize));
                continue;
            }
            let a = &mut self.active[idx];
            a.blocks = blocks;
            a.hashes = vec![None; need];
            a.skipped = vec![false; need];
            a.chain.clear();
            a.prompt_block_hashes.clear();
            a.matched_blocks = 0;
            a.cursor = 0;
            a.armed = true;
        }
    }
    /// Release every block of a finished/aborted request. Registered blocks
    /// keep their physical page cached at refcount 0; ephemeral blocks return
    /// straight to the free list.
    fn release_blocks(
        entries: &mut HashMap<u128, PrefixEntry>,
        free_blocks: &mut Vec<usize>,
        evictor: &mut VecDeque<(u128, u64)>,
        tick: &mut u64,
        a: &Active,
    ) {
        for (i, &b) in a.blocks.iter().enumerate() {
            match a.hashes.get(i).copied().flatten() {
                Some(h) => {
                    if let Some(e) = entries.get_mut(&h) {
                        if e.id == b {
                            e.refs = e.refs.saturating_sub(1);
                            if e.refs == 0 {
                                *tick += 1;
                                e.tick = *tick;
                                evictor.push_back((h, *tick));
                            }
                        }
                    }
                }
                None => free_blocks.push(b as usize),
            }
        }
    }
    fn step_spec(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let opts = self.model.options();
        let cap = opts.chunk_size.max(opts.slots);
        let spec_k = self.model.spec_tokens();
        struct SpecPlan {
            idx: usize,
            slot: usize,
            pos: usize,
            k: usize,
            last: u32,
            drafts: Vec<u32>,
            out_base: usize,
        }
        // Bound the per-step draft count so the verify rows fit the row capacity.
        let eligible_count = self
            .active
            .iter()
            .filter(|a| {
                a.armed && a.recompute_until == 0 && a.cursor == a.request.prompt_tokens.len()
            })
            .count();
        let max_k_allowed = if eligible_count == 0 {
            0
        } else {
            let mut m = spec_k.min(cap / eligible_count - 1);
            if opts.spec_row_budget > 0 {
                m = m.min((opts.spec_row_budget / eligible_count).saturating_sub(1));
            }
            m
        };
        let mut plans: Vec<SpecPlan> = Vec::new();
        for idx in 0..self.active.len() {
            let (eligible, slot, pos, last, remaining) = {
                let a = &self.active[idx];
                let eligible =
                    a.armed && a.recompute_until == 0 && a.cursor == a.request.prompt_tokens.len();
                let pos = a.cursor + a.generated.saturating_sub(1);
                let remaining = a.request.max_tokens.saturating_sub(a.generated);
                (eligible, a.slot, pos, a.last, remaining)
            };
            if !eligible || remaining == 0 {
                continue;
            }
            let mut k = max_k_allowed
                .min(remaining.saturating_sub(1))
                .min(opts.max_context.saturating_sub(1 + pos));
            let mut want = pos / self.block_size + 1;
            if k > 0 {
                want = (pos + k) / self.block_size + 1;
            }
            if want > self.blocks_per_slot {
                k = 0;
                want = pos / self.block_size + 1;
            }
            if self.active[idx].blocks.len() < want && !self.ensure_request_blocks(idx, want) {
                continue;
            }
            plans.push(SpecPlan {
                idx,
                slot,
                pos,
                k,
                last,
                drafts: Vec::with_capacity(k),
                out_base: 0,
            });
        }
        // Draft proposal: block drafters (DFlash) propose a whole block in one
        // forward; autoregressive drafters run K batched draft forwards (no
        // trailing sync forward; plans that accept all K drafts get a sync
        // forward after verify).
        let max_k = plans.iter().map(|p| p.k).max().unwrap_or(0);
        if max_k > 0 {
            let seed_plans: Vec<usize> = plans
                .iter()
                .enumerate()
                .filter(|(_, p)| p.k > 0)
                .map(|(i, _)| i)
                .collect();
            let seeds: Vec<TokenInput> = seed_plans
                .iter()
                .map(|&pi| {
                    let p = &plans[pi];
                    TokenInput {
                        token: p.last,
                        slot: p.slot,
                        position: p.pos,
                    }
                })
                .collect();
            if let Some(block) = self.model.draft_block(&seeds, max_k)? {
                ensure!(
                    block.len() == seeds.len(),
                    "block draft returned {} proposals for {} seeds",
                    block.len(),
                    seeds.len()
                );
                for (bi, &pi) in seed_plans.iter().enumerate() {
                    let k = plans[pi].k.min(block[bi].len());
                    plans[pi].k = k;
                    plans[pi].drafts.extend_from_slice(&block[bi][..k]);
                }
            } else {
                for t in 0..max_k {
                    let mut rows = Vec::new();
                    let mut row_plans = Vec::new();
                    for (pi, p) in plans.iter().enumerate() {
                        if p.k <= t {
                            continue;
                        }
                        let token = if t == 0 { p.last } else { p.drafts[t - 1] };
                        rows.push(TokenInput {
                            token,
                            slot: p.slot,
                            position: p.pos + t,
                        });
                        row_plans.push(pi);
                    }
                    if rows.is_empty() {
                        break;
                    }
                    let outputs: Vec<usize> = (0..rows.len()).collect();
                    let toks = self.model.draft_forward(&rows, &outputs)?;
                    for (&pi, tok) in row_plans.iter().zip(toks) {
                        plans[pi].drafts.push(tok);
                    }
                }
            }
        }
        // Target verify rows (k+1 consecutive positions per plan).
        let mut input: Vec<TokenInput> = Vec::new();
        let mut outputs: Vec<usize> = Vec::new();
        for p in plans.iter_mut() {
            p.out_base = outputs.len();
            for r in 0..=p.k {
                let token = if r == 0 { p.last } else { p.drafts[r - 1] };
                input.push(TokenInput {
                    token,
                    slot: p.slot,
                    position: p.pos + r,
                });
                outputs.push(input.len() - 1);
            }
        }
        let decode_rows = input.len();
        let prefill_cap = if decode_rows == 0 {
            opts.chunk_size
        } else {
            opts.prefill_budget.min(opts.chunk_size)
        };
        let mut prefill_left = cap.saturating_sub(input.len()).min(prefill_cap);
        let prefill_end_of = |a: &Active| -> usize {
            if a.recompute_until > 0 {
                a.recompute_until
            } else {
                a.request.prompt_tokens.len()
            }
        };
        let prefills = self
            .active
            .iter()
            .filter(|a| a.armed && a.cursor < prefill_end_of(a))
            .count();
        let share = prefill_left.checked_div(prefills).unwrap_or(0);
        let mut prefill_rows: Vec<TokenInput> = Vec::new();
        let mut prefill_outputs: Vec<(usize, usize)> = Vec::new();
        let mut prefill_counts = vec![0usize; self.active.len()];
        for (idx, a) in self.active.iter_mut().enumerate() {
            if !a.armed {
                continue;
            }
            let prefill_end = prefill_end_of(a);
            if a.cursor >= prefill_end {
                continue;
            }
            let prompt_len = a.request.prompt_tokens.len();
            let take = share.max(1).min(prefill_end - a.cursor).min(prefill_left);
            prefill_left -= take;
            for pos in a.cursor..a.cursor + take {
                let token = if pos < prompt_len {
                    a.request.prompt_tokens[pos]
                } else {
                    a.generated_tokens[pos - prompt_len]
                };
                let row = TokenInput {
                    token,
                    slot: a.slot,
                    position: pos,
                };
                input.push(row);
                prefill_rows.push(row);
            }
            prefill_counts[idx] = take;
            a.cursor += take;
            if take > 0 && a.cursor == prefill_end {
                if a.recompute_until > 0 {
                    let had_generated = a.generated > 0;
                    a.recompute_until = 0;
                    a.cursor = prompt_len;
                    if !had_generated {
                        outputs.push(input.len() - 1);
                        prefill_outputs.push((outputs.len() - 1, idx));
                    }
                } else {
                    outputs.push(input.len() - 1);
                    prefill_outputs.push((outputs.len() - 1, idx));
                }
            }
        }
        if input.is_empty() {
            return Ok(());
        }
        let scoring = if outputs.is_empty() {
            vec![input.len() - 1]
        } else {
            outputs.clone()
        };
        let tokens = self.model.forward(&input, &scoring)?;
        self.model.after_target_forward(&input)?;
        if !prefill_rows.is_empty() {
            self.model.mirror_prefill(&prefill_rows)?;
        }
        for idx in 0..self.active.len() {
            self.active[idx].kv_written += prefill_counts[idx];
        }
        let mut finished = vec![false; self.active.len()];
        if !outputs.is_empty() {
            // Accept/reject per plan, then sync the draft KV for plans that
            // accepted every draft (their last draft token has not been written
            // into the draft KV yet).
            let mut accepted_counts = vec![0usize; plans.len()];
            let mut sync_rows: Vec<TokenInput> = Vec::new();
            for (pi, p) in plans.iter().enumerate() {
                let a_idx = p.idx;
                let id = self.active[a_idx].id;
                if ledger.is_aborted(id) {
                    continue;
                }
                let preds = &tokens[p.out_base..p.out_base + p.k + 1];
                let mut accepted = 0usize;
                while accepted < p.k && preds[accepted] == p.drafts[accepted] {
                    accepted += 1;
                }
                accepted_counts[pi] = accepted;
                if accepted == p.k && !self.model.block_draft() {
                    let token = if p.k == 0 { p.last } else { p.drafts[p.k - 1] };
                    sync_rows.push(TokenInput {
                        token,
                        slot: p.slot,
                        position: p.pos + p.k,
                    });
                }
            }
            if !sync_rows.is_empty() {
                let sync_outputs: Vec<usize> = (0..sync_rows.len()).collect();
                self.model.draft_forward(&sync_rows, &sync_outputs)?;
            }
            for (pi, p) in plans.iter().enumerate() {
                let a_idx = p.idx;
                if finished[a_idx] {
                    continue;
                }
                let id = self.active[a_idx].id;
                if ledger.is_aborted(id) {
                    ledger.retire(id);
                    finished[a_idx] = true;
                    continue;
                }
                let preds = &tokens[p.out_base..p.out_base + p.k + 1];
                let accepted = accepted_counts[pi];
                let new_pos = p.pos + accepted + 1;
                self.model.set_slot_position(p.slot, new_pos)?;
                self.active[a_idx].spec_proposed += p.k;
                self.active[a_idx].spec_accepted += accepted;
                let mut emitted_count = 0usize;
                {
                    let a = &mut self.active[a_idx];
                    let mut emitted: Vec<u32> = Vec::with_capacity(accepted + 1);
                    emitted.extend_from_slice(&p.drafts[..accepted]);
                    emitted.push(preds[accepted]);
                    for tok in emitted {
                        if ledger.is_aborted(a.id) {
                            ledger.retire(a.id);
                            finished[a_idx] = true;
                            break;
                        }
                        a.last = tok;
                        a.generated += 1;
                        a.generated_tokens.push(tok);
                        ledger.push_tokens(a.id, &[tok], &[]);
                        emitted_count += 1;
                        let stop = a
                            .request
                            .stop_policy
                            .classify(tok, |id| self.model.eos_ids().contains(&id));
                        if let Some(cause) = stop {
                            ledger.finish_with_cause(a.id, FinishReason::Stop, Some(cause));
                            finished[a_idx] = true;
                            break;
                        }
                        if a.generated >= a.request.max_tokens {
                            ledger.finish(a.id, FinishReason::Length);
                            finished[a_idx] = true;
                            break;
                        }
                    }
                }
                self.active[a_idx].kv_written += emitted_count;
            }
            for &(out_pos, a_idx) in &prefill_outputs {
                if finished[a_idx] {
                    continue;
                }
                let token = tokens[out_pos];
                let a = &mut self.active[a_idx];
                if ledger.is_aborted(a.id) {
                    ledger.retire(a.id);
                    finished[a_idx] = true;
                    continue;
                }
                a.last = token;
                a.generated += 1;
                a.generated_tokens.push(token);
                ledger.push_tokens(a.id, &[token], &[]);
                let stop = a
                    .request
                    .stop_policy
                    .classify(token, |id| self.model.eos_ids().contains(&id));
                if let Some(cause) = stop {
                    ledger.finish_with_cause(a.id, FinishReason::Stop, Some(cause));
                    finished[a_idx] = true;
                } else if a.generated >= a.request.max_tokens {
                    ledger.finish(a.id, FinishReason::Length);
                    finished[a_idx] = true;
                }
            }
        }
        if self.prefix_enabled {
            let bs = self.block_size;
            for idx in 0..self.active.len() {
                let a = &mut self.active[idx];
                let prompt_len = a.request.prompt_tokens.len();
                let done = a.kv_written / bs;
                while a.chain.len() < done {
                    let i = a.chain.len();
                    let start = i * bs;
                    let mut tokens = Vec::with_capacity(bs);
                    for p in start..start + bs {
                        if p < prompt_len {
                            tokens.push(a.request.prompt_tokens[p]);
                        } else {
                            tokens
                                .push(a.generated_tokens.get(p - prompt_len).copied().unwrap_or(0));
                        }
                    }
                    let parent = a.chain.last().copied().unwrap_or(0);
                    let h = block_hash(parent, &tokens);
                    a.chain.push(h);
                }
                for i in a.matched_blocks..done.min(a.blocks.len()) {
                    if a.hashes[i].is_some() || a.skipped[i] {
                        continue;
                    }
                    let h = a.chain[i];
                    if self.prefix_entries.contains_key(&h) {
                        a.skipped[i] = true;
                        continue;
                    }
                    let bid = a.blocks[i];
                    self.tick += 1;
                    self.prefix_entries.insert(
                        h,
                        PrefixEntry {
                            id: bid,
                            refs: 1,
                            tick: self.tick,
                        },
                    );
                    a.hashes[i] = Some(h);
                }
            }
        }
        let mut keep = Vec::new();
        for (idx, a) in self.active.drain(..).enumerate() {
            if finished[idx] {
                if a.spec_proposed > 0 {
                    log::info!(
                        "spec decode: proposed={} accepted={} ({:.1}%)",
                        a.spec_proposed,
                        a.spec_accepted,
                        100.0 * a.spec_accepted as f64 / a.spec_proposed as f64
                    );
                }
                self.model.reset_slot(a.slot)?;
                self.free.push(a.slot);
                Self::release_blocks(
                    &mut self.prefix_entries,
                    &mut self.free_blocks,
                    &mut self.evictor,
                    &mut self.tick,
                    &a,
                );
            } else {
                keep.push(a);
            }
        }
        self.active = keep;
        Ok(())
    }
    fn unsupported(&self, r: &Request) -> Option<String> {
        if !r.params.is_greedy() {
            return Some("Ascend first release supports greedy sampling (temperature=0)".into());
        }
        if r.logprobs.is_some() || r.prompt_logprobs.is_some() {
            return Some(
                "Ascend first release does not support HTTP logprobs/prompt echo scoring".into(),
            );
        }
        if r.lora_adapter.is_some() || r.kv_transfer_params.is_some() {
            return Some("Ascend first release does not support LoRA or KV transfer".into());
        }
        if r.prompt_tokens.is_empty() || r.max_tokens == 0 {
            return Some("empty prompt or max_tokens=0".into());
        }
        if r.prompt_tokens
            .iter()
            .any(|&x| x as usize >= self.model.vocab_size())
        {
            return Some("prompt token outside model vocabulary".into());
        }
        None
    }
}
impl<M: Executor> Scheduler for AscendScheduler<M> {
    fn submit(&mut self, r: QueuedRequest) {
        self.waiting.push_back(r);
    }
    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            num_running_reqs: self.active.len() as _,
            num_waiting_reqs: self.waiting.len() as _,
            kv_used_blocks: (self.total_blocks - self.free_blocks.len()) as _,
            kv_total_blocks: self.total_blocks as _,
            ..Default::default()
        }
    }
    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let mut keep = Vec::new();
        for a in self.active.drain(..) {
            if ledger.is_aborted(a.id) {
                ledger.retire(a.id);
                self.model.reset_slot(a.slot)?;
                self.free.push(a.slot);
                Self::release_blocks(
                    &mut self.prefix_entries,
                    &mut self.free_blocks,
                    &mut self.evictor,
                    &mut self.tick,
                    &a,
                );
            } else {
                keep.push(a);
            }
        }
        self.active = keep;
        self.arm_preempted();
        let mut waiting = VecDeque::new();
        while let Some(q) = self.waiting.pop_front() {
            if ledger.is_aborted(q.id) {
                ledger.retire(q.id);
                continue;
            }
            if let Some(feature) = self.unsupported(&q.request) {
                ledger.reject(q.id, RejectReason::Unsupported { feature });
                continue;
            }
            let r = &q.request;
            let limit = self.model.options().max_context;
            if r.prompt_tokens.len().saturating_add(r.max_tokens) > limit {
                ledger.reject(
                    q.id,
                    RejectReason::ContextLength {
                        prompt_tokens: r.prompt_tokens.len(),
                        max_tokens: r.max_tokens,
                        limit,
                    },
                );
                continue;
            }
            let prompt_len = r.prompt_tokens.len();
            let need_total = prompt_len
                .saturating_add(r.max_tokens)
                .div_ceil(self.block_size);
            ensure!(
                need_total > 0 && need_total <= self.blocks_per_slot,
                "request would need {need_total} KV blocks (max {})",
                self.blocks_per_slot
            );
            // Lazy allocation: reserve only the prompt's blocks at admission;
            // decode blocks grow on demand as positions cross block boundaries.
            let need = prompt_len.div_ceil(self.block_size);
            if self.free.is_empty() {
                waiting.push_back(q);
                continue;
            }
            // Prefix cache: chain-hash full prompt blocks and match the longest
            // cached prefix, never covering the whole prompt (the last prompt
            // token must still run to produce the first logits).
            let mut prompt_block_hashes = Vec::new();
            if self.prefix_enabled {
                let mut parent = 0u128;
                for chunk in r.prompt_tokens.chunks(self.block_size) {
                    if chunk.len() < self.block_size {
                        break;
                    }
                    let h = block_hash(parent, chunk);
                    prompt_block_hashes.push(h);
                    parent = h;
                }
            }
            let mut matched_blocks_ids: Vec<i32> = Vec::new();
            let mut matched_hashes: Vec<u128> = Vec::new();
            for (i, &h) in prompt_block_hashes.iter().enumerate() {
                if (i + 1) * self.block_size >= prompt_len {
                    break;
                }
                match self.prefix_entries.get(&h) {
                    Some(e) => {
                        matched_blocks_ids.push(e.id);
                        matched_hashes.push(h);
                    }
                    None => break,
                }
            }
            let matched_blocks = matched_blocks_ids.len();
            let matched_tokens = matched_blocks * self.block_size;
            let private_need = need - matched_blocks;
            self.evict_for(private_need);
            let mut attempts = 0;
            while self.free_blocks.len() < private_need && attempts < 64 {
                attempts += 1;
                if !self.preempt_one_except(usize::MAX) {
                    break;
                }
                self.evict_for(private_need);
            }
            if self.free_blocks.len() < private_need {
                waiting.push_back(q);
                continue;
            }
            let slot = self.free.pop().expect("checked free slot");
            let mut blocks = matched_blocks_ids;
            let mut hashes: Vec<Option<u128>> = matched_hashes.iter().map(|&h| Some(h)).collect();
            for _ in 0..private_need {
                let b = self.free_blocks.pop().expect("checked free blocks") as i32;
                blocks.push(b);
                hashes.push(None);
            }
            let mut allocate_err = self.model.set_slot_blocks(slot, &blocks).err();
            if allocate_err.is_none() {
                allocate_err = self.model.set_slot_position(slot, matched_tokens).err();
            }
            if let Some(err) = allocate_err {
                self.free.push(slot);
                self.free_blocks
                    .extend(blocks[matched_blocks..].iter().map(|&b| b as usize));
                return Err(err);
            }
            for &h in &matched_hashes {
                self.tick += 1;
                if let Some(e) = self.prefix_entries.get_mut(&h) {
                    e.refs += 1;
                    e.tick = self.tick;
                }
            }
            ledger.admit(q.id);
            if matched_tokens > 0 {
                ledger.set_cached_tokens(q.id, matched_tokens);
            }
            let skipped = vec![false; blocks.len()];
            self.active.push(Active {
                id: q.id,
                request: q.request,
                slot,
                cursor: matched_tokens,
                generated: 0,
                last: 0,
                blocks,
                hashes,
                chain: prompt_block_hashes.clone(),
                prompt_block_hashes,
                generated_tokens: Vec::new(),
                skipped,
                matched_blocks,
                armed: true,
                recompute_until: 0,
                kv_written: matched_tokens,
                spec_proposed: 0,
                spec_accepted: 0,
            });
        }
        self.waiting = waiting;
        if self.active.is_empty() {
            return Ok(());
        }
        if self.model.spec_tokens() > 0 {
            return self.step_spec(ledger);
        }
        let opts = self.model.options();
        let cap = opts.chunk_size.max(opts.slots);
        let mut input = Vec::new();
        let mut outputs = Vec::new();
        let mut owners = Vec::new();
        let mut row_counts = vec![0usize; self.active.len()];
        // Decode rows first, then fair shares of prefill. All selected rows execute
        // in a single ragged batch; causal masking uses each row's own position.
        for idx in 0..self.active.len() {
            let (eligible, last, slot, pos, want) = {
                let a = &self.active[idx];
                let eligible =
                    a.armed && a.recompute_until == 0 && a.cursor == a.request.prompt_tokens.len();
                let pos = a.cursor + a.generated.saturating_sub(1);
                let want = pos / self.block_size + 1;
                (eligible, a.last, a.slot, pos, want)
            };
            if !eligible || want > self.blocks_per_slot {
                continue;
            }
            if self.active[idx].blocks.len() < want && !self.ensure_request_blocks(idx, want) {
                continue; // KV pressure: leave this decode row to a later step
            }
            outputs.push(input.len());
            owners.push(idx);
            row_counts[idx] += 1;
            input.push(TokenInput {
                token: last,
                slot,
                position: pos,
            });
        }
        let decode_rows = input.len();
        // Decode-aware prefill budget: a mixed step (decode rows present) caps
        // prefill at `prefill_budget` so decodes are not stalled; a pure-prefill
        // step may use the full `chunk_size`.
        let prefill_cap = if decode_rows == 0 {
            opts.chunk_size
        } else {
            opts.prefill_budget.min(opts.chunk_size)
        };
        let mut prefill_left = cap.saturating_sub(input.len()).min(prefill_cap);
        let prefill_end_of = |a: &Active| -> usize {
            if a.recompute_until > 0 {
                a.recompute_until
            } else {
                a.request.prompt_tokens.len()
            }
        };
        let prefills = self
            .active
            .iter()
            .filter(|a| a.armed && a.cursor < prefill_end_of(a))
            .count();
        let share = prefill_left.checked_div(prefills).unwrap_or(0);
        for (idx, a) in self.active.iter_mut().enumerate() {
            if !a.armed {
                continue;
            }
            let prefill_end = prefill_end_of(a);
            if a.cursor >= prefill_end {
                continue;
            }
            let prompt_len = a.request.prompt_tokens.len();
            let take = share.max(1).min(prefill_end - a.cursor).min(prefill_left);
            prefill_left -= take;
            for pos in a.cursor..a.cursor + take {
                let token = if pos < prompt_len {
                    a.request.prompt_tokens[pos]
                } else {
                    a.generated_tokens[pos - prompt_len]
                };
                input.push(TokenInput {
                    token,
                    slot: a.slot,
                    position: pos,
                });
            }
            row_counts[idx] += take;
            a.cursor += take;
            if take > 0 && a.cursor == prefill_end {
                if a.recompute_until > 0 {
                    let had_generated = a.generated > 0;
                    a.recompute_until = 0;
                    a.cursor = prompt_len;
                    if !had_generated {
                        outputs.push(input.len() - 1);
                        owners.push(idx);
                    }
                } else {
                    outputs.push(input.len() - 1);
                    owners.push(idx);
                }
            }
        }
        if input.is_empty() {
            return Ok(());
        }
        // A pure intermediate prefill still advances state; discard its one scored row.
        let scoring = if outputs.is_empty() {
            vec![input.len() - 1]
        } else {
            outputs.clone()
        };
        let tokens = self.model.forward(&input, &scoring)?;
        for (idx, a) in self.active.iter_mut().enumerate() {
            a.kv_written += row_counts[idx];
        }
        // Register fully written blocks (prompt AND decode tokens): once a
        // block has `block_size` tokens written, chain-hash it and publish it
        // in the prefix cache (refcount starts at 1: this request owns it).
        if self.prefix_enabled {
            let bs = self.block_size;
            for idx in 0..self.active.len() {
                let a = &mut self.active[idx];
                let prompt_len = a.request.prompt_tokens.len();
                let done = a.kv_written / bs;
                while a.chain.len() < done {
                    let i = a.chain.len();
                    let start = i * bs;
                    let mut tokens = Vec::with_capacity(bs);
                    for p in start..start + bs {
                        if p < prompt_len {
                            tokens.push(a.request.prompt_tokens[p]);
                        } else {
                            tokens
                                .push(a.generated_tokens.get(p - prompt_len).copied().unwrap_or(0));
                        }
                    }
                    let parent = a.chain.last().copied().unwrap_or(0);
                    let h = block_hash(parent, &tokens);
                    a.chain.push(h);
                }
                for i in a.matched_blocks..done.min(a.blocks.len()) {
                    if a.hashes[i].is_some() || a.skipped[i] {
                        continue;
                    }
                    let h = a.chain[i];
                    if self.prefix_entries.contains_key(&h) {
                        a.skipped[i] = true;
                        continue;
                    }
                    let bid = a.blocks[i];
                    self.tick += 1;
                    self.prefix_entries.insert(
                        h,
                        PrefixEntry {
                            id: bid,
                            refs: 1,
                            tick: self.tick,
                        },
                    );
                    a.hashes[i] = Some(h);
                }
            }
        }
        let mut finished = vec![false; self.active.len()];
        for (token, idx) in tokens.into_iter().zip(owners) {
            let a = &mut self.active[idx];
            if ledger.is_aborted(a.id) {
                ledger.retire(a.id);
                finished[idx] = true;
                continue;
            }
            a.last = token;
            a.generated += 1;
            a.generated_tokens.push(token);
            ledger.push_tokens(a.id, &[token], &[]);
            let stop = a
                .request
                .stop_policy
                .classify(token, |id| self.model.eos_ids().contains(&id));
            if let Some(cause) = stop {
                ledger.finish_with_cause(a.id, FinishReason::Stop, Some(cause));
                finished[idx] = true;
            } else if a.generated >= a.request.max_tokens {
                ledger.finish(a.id, FinishReason::Length);
                finished[idx] = true;
            }
        }
        let mut keep = Vec::new();
        for (idx, a) in self.active.drain(..).enumerate() {
            if finished[idx] {
                self.model.reset_slot(a.slot)?;
                self.free.push(a.slot);
                Self::release_blocks(
                    &mut self.prefix_entries,
                    &mut self.free_blocks,
                    &mut self.evictor,
                    &mut self.tick,
                    &a,
                );
            } else {
                keep.push(a);
            }
        }
        self.active = keep;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use std::time::Instant;

    use pegainfer_frontend::engine::RequestControl;
    use pegainfer_frontend::engine::StepOutputs;
    use pegainfer_frontend::engine::StopPolicy;
    use pegainfer_frontend::engine::Terminal;
    use pegainfer_frontend::engine::drive;
    use pegainfer_frontend::engine::scheduler_pair;

    use super::*;

    #[derive(Default)]
    struct Observed {
        batches: Vec<Vec<(usize, usize)>>,
        resets: Vec<usize>,
        block_assignments: Vec<(usize, Vec<i32>)>,
        positions: Vec<(usize, usize)>,
        abort_during_forward: Option<Arc<RequestControl>>,
        fail: bool,
    }
    struct TestExecutor {
        options: ModelOptions,
        observed: Arc<Mutex<Observed>>,
        lengths: Vec<usize>,
    }
    impl Executor for TestExecutor {
        fn options(&self) -> ModelOptions {
            self.options
        }
        fn vocab_size(&self) -> usize {
            128
        }
        fn eos_ids(&self) -> &[u32] {
            &[99]
        }
        fn reset_slot(&mut self, slot: usize) -> Result<()> {
            self.observed.lock().unwrap().resets.push(slot);
            self.lengths[slot] = 0;
            Ok(())
        }
        fn kv_geometry(&self) -> (usize, usize, usize) {
            let (block_size, blocks_per_slot, _) =
                crate::qwen3::model::kv_layout(self.options.max_context);
            (block_size, blocks_per_slot, self.options.kv_blocks)
        }
        fn set_slot_blocks(&mut self, slot: usize, blocks: &[i32]) -> Result<()> {
            self.observed
                .lock()
                .unwrap()
                .block_assignments
                .push((slot, blocks.to_vec()));
            Ok(())
        }
        fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
            self.observed
                .lock()
                .unwrap()
                .positions
                .push((slot, position));
            self.lengths[slot] = position;
            Ok(())
        }
        fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
            let mut state = self.observed.lock().unwrap();
            if let Some(control) = state.abort_during_forward.take() {
                control.abort();
            }
            if state.fail {
                anyhow::bail!("injected forward failure");
            }
            assert!(!input.is_empty());
            assert!(input.len() <= self.options.chunk_size.max(self.options.slots));
            for token in input {
                assert_eq!(
                    token.position, self.lengths[token.slot],
                    "noncontiguous request KV"
                );
                self.lengths[token.slot] += 1;
            }
            assert!(outputs.iter().all(|&row| row < input.len()));
            state
                .batches
                .push(input.iter().map(|row| (row.slot, row.position)).collect());
            Ok(vec![42; outputs.len()])
        }
    }
    fn request(prompt: usize, max_tokens: usize) -> Request {
        Request {
            prompt_tokens: vec![3; prompt],
            params: pegainfer_frontend::sampler::SamplingParams::default(),
            history_tokens: None,
            history_marks: vec![],
            stop_policy: StopPolicy::default(),
            max_tokens,
            lora_adapter: None,
            kv_transfer_params: None,
            logprobs: None,
            prompt_logprobs: None,
            trace_parent: None,
            client_label: None,
        }
    }
    fn executor(
        slots: usize,
        chunk_size: usize,
        max_context: usize,
    ) -> (TestExecutor, Arc<Mutex<Observed>>) {
        let state = Arc::new(Mutex::new(Observed::default()));
        let (_, blocks_per_slot, _) = crate::qwen3::model::kv_layout(max_context);
        (
            TestExecutor {
                options: ModelOptions {
                    slots,
                    kv_blocks: slots * blocks_per_slot,
                    chunk_size,
                    prefill_budget: 128,
                    max_context,
                    prefix_cache: false,
                    spec_row_budget: 80,
                    device: 0,
                },
                observed: state.clone(),
                lengths: vec![0; slots],
            },
            state,
        )
    }
    fn receive(receiver: &mut tokio::sync::mpsc::UnboundedReceiver<StepOutputs>) -> StepOutputs {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(step) = receiver.try_recv() {
                return step;
            }
            assert!(Instant::now() < deadline, "scheduler made no progress");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    #[test]
    fn rejects_unsupported_and_over_context_requests_before_forward() {
        let (model, observed) = executor(1, 2, 8);
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        let mut invalid = request(1, 1);
        invalid.params.temperature = 0.5;
        handle.submit(invalid);
        handle.submit(request(8, 1));
        handle.submit(request(0, 1));
        handle.submit(request(1, 0));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut rejected = 0;
        while rejected < 4 {
            for update in receive(&mut steps).updates {
                assert!(update.tokens.is_empty());
                if let Some(terminal) = update.terminal {
                    assert!(matches!(terminal, Terminal::Rejected { .. }));
                    rejected += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        assert!(observed.lock().unwrap().batches.is_empty());
    }
    #[test]
    fn ragged_chunks_decode_and_waiting_requests_reuse_slots() {
        let (model, observed) = executor(2, 3, 32);
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        for prompt in [1, 11, 3, 7] {
            handle.submit(request(prompt, 3));
        }
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let (mut finished, mut tokens) = (0, 0);
        while finished < 4 {
            for update in receive(&mut steps).updates {
                tokens += update.tokens.len();
                if let Some(terminal) = update.terminal {
                    assert!(matches!(
                        terminal,
                        Terminal::Finished {
                            reason: FinishReason::Length,
                            ..
                        }
                    ));
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = observed.lock().unwrap();
        assert_eq!(tokens, 12);
        assert_eq!(state.resets.len(), 4);
        assert!(state.batches.iter().any(|batch| batch.len() == 3));
        assert!(
            state
                .batches
                .iter()
                .flatten()
                .any(|&(_, position)| position >= 11)
        );
    }
    #[test]
    fn cancellation_before_and_during_forward_reclaims_slot() {
        let (model, observed) = executor(1, 2, 32);
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        let before = handle.submit(request(4, 2));
        before.abort();
        let during = Arc::new(handle.submit(request(2, 2)));
        observed.lock().unwrap().abort_during_forward = Some(during.clone());
        let normal = handle.submit(request(2, 2));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        loop {
            let step = receive(&mut steps);
            assert!(
                step.updates
                    .iter()
                    .all(|update| update.id != before.id() && update.id != during.id())
            );
            if step
                .updates
                .iter()
                .any(|update| update.id == normal.id() && update.terminal.is_some())
            {
                break;
            }
        }
        drop(handle);
        join.join().unwrap();
        assert_eq!(observed.lock().unwrap().resets, [0, 0]);
    }
    #[test]
    fn fatal_forward_failure_answers_active_and_waiting_accounts() {
        let (model, observed) = executor(1, 2, 32);
        observed.lock().unwrap().fail = true;
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        handle.submit(request(2, 2));
        handle.submit(request(2, 2));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut failed = 0;
        while failed < 2 {
            for update in receive(&mut steps).updates {
                assert!(update.tokens.is_empty());
                if let Some(terminal) = update.terminal {
                    assert!(matches!(terminal, Terminal::Failed { .. }));
                    failed += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
    }

    #[test]
    fn mixed_step_caps_prefill_at_prefill_budget() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 2,
                kv_blocks: 2,
                chunk_size: 16,
                prefill_budget: 4,
                max_context: 64,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 2],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        handle.submit(request(8, 2));
        handle.submit(request(20, 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 2 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        let slot0 = |b: &Vec<(usize, usize)>| b.iter().filter(|&&(s, _)| s == 0).count();
        let slot1 = |b: &Vec<(usize, usize)>| b.iter().filter(|&&(s, _)| s == 1).count();
        // While the slot-0 request decodes (one row per step), prefill on slot 1
        // is capped at prefill_budget = 4.
        for b in &state.batches {
            if slot0(b) == 1 {
                assert!(
                    slot1(b) <= 4,
                    "mixed step carried {} prefill rows",
                    slot1(b)
                );
            }
        }
        assert!(state.batches.iter().any(|b| slot0(b) == 1 && slot1(b) == 4));
        // The pure-prefill first step used chunk_size (shared 16 / 2 = 8 > 4).
        assert!(state.batches.iter().any(|b| slot1(b) == 8));
    }

    #[test]
    fn pure_prefill_step_uses_full_chunk_not_mixed_budget() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 1,
                kv_blocks: 1,
                chunk_size: 16,
                prefill_budget: 4,
                max_context: 64,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 1],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        let only = handle.submit(request(20, 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut done = false;
        while !done {
            for update in receive(&mut steps).updates {
                if update.id == only.id() && update.terminal.is_some() {
                    done = true;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        assert_eq!(state.batches[0].len(), 16);
    }

    #[test]
    fn block_pool_limits_admission_before_slots() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 3,
                kv_blocks: 3,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 3],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // block_size=1024, blocks_per_request=2: prompts need ceil((p+max)/1024).
        handle.submit(request(1200, 1)); // 2 blocks
        handle.submit(request(100, 1)); // 1 block
        handle.submit(request(100, 1)); // 1 block -> waits for blocks (3 total)
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 3 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        for batch in &state.batches {
            let mut slots: Vec<usize> = batch.iter().map(|&(s, _)| s).collect();
            slots.sort_unstable();
            slots.dedup();
            assert!(
                slots.len() <= 2,
                "batch held {} distinct slots with only 3 KV blocks",
                slots.len()
            );
        }
        assert_eq!(state.block_assignments[0].1.len(), 2);
        assert_eq!(state.block_assignments[1].1.len(), 1);
        let first: std::collections::HashSet<i32> =
            state.block_assignments[0].1.iter().copied().collect();
        let second: std::collections::HashSet<i32> =
            state.block_assignments[1].1.iter().copied().collect();
        assert!(first.is_disjoint(&second));
    }

    #[test]
    fn prefix_cache_skips_matched_full_blocks() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 1,
                kv_blocks: 2,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: true,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 1],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // Two identical 1200-token prompts on one slot: the second one must hit
        // the cached 1024-token block registered by the first.
        handle.submit(request(1200, 1));
        handle.submit(request(1200, 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        let mut cached_counts = Vec::new();
        while finished < 2 {
            for update in receive(&mut steps).updates {
                if let Some(n) = update.cached_tokens {
                    cached_counts.push(n);
                }
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        assert_eq!(cached_counts, vec![1024]);
        let state = state.lock().unwrap();
        assert_eq!(state.positions[0], (0, 0));
        assert_eq!(state.positions[1], (0, 1024));
        assert_eq!(state.block_assignments.len(), 2);
        assert_eq!(state.block_assignments.len(), 2);
        assert_eq!(state.block_assignments[0].1.len(), 2);
        assert_eq!(state.block_assignments[1].1.len(), 2);
        assert_eq!(
            state.block_assignments[0].1[0],
            state.block_assignments[1].1[0]
        );
        // First request's rows are positions 0..1200; every row after that is
        // the second request's suffix (>= 1024), so no cached token was re-prefilled.
        let mut seen = 0usize;
        for b in &state.batches {
            if seen >= 1200 {
                assert!(
                    b.iter().all(|&(_, p)| p >= 1024),
                    "second request re-prefilled cached rows: {b:?}"
                );
            }
            seen += b.len();
        }
        assert!(seen > 1200, "second request suffix was prefilled");
    }

    fn request_with(tokens: Vec<u32>, max_tokens: usize) -> Request {
        let mut r = request(0, max_tokens);
        r.prompt_tokens = tokens;
        r
    }

    #[test]
    fn decode_filled_blocks_are_cached_and_reused() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 1,
                kv_blocks: 2,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: true,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 1],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // A: 1000-token prompt + 40 generated tokens. Block 0 (1024 tokens)
        // fills only during decode (positions 1000..1023 are generated tokens).
        handle.submit(request_with(vec![3; 1000], 40));
        // B: prompt = A's prompt + first 30 generated tokens (token 42), so its
        // first full block is exactly A's decode-filled block 0.
        let mut b_prompt = vec![3u32; 1000];
        b_prompt.extend(std::iter::repeat_n(42u32, 30));
        handle.submit(request_with(b_prompt, 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 2 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        assert_eq!(state.positions[0], (0, 0));
        assert_eq!(state.positions[1], (0, 1024));
        assert_eq!(
            state.block_assignments[1].1[0],
            state.block_assignments[0].1[0]
        );
    }

    #[test]
    fn eviction_uses_lru_and_reuses_oldest_cached_block() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 1,
                kv_blocks: 3,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: true,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 1],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        handle.submit(request_with(vec![3; 1200], 1));
        handle.submit(request_with(vec![4; 1200], 1));
        handle.submit(request_with(vec![5; 1200], 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 3 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        let assignments = &state.block_assignments;
        assert_eq!(assignments.len(), 3);
        let hidden = assignments[0].1[0];
        let second_hidden = assignments[1].1[0];
        // Request 3 needed 2 free blocks while only 1 was free: the oldest cached
        // block (from request 1) is evicted and reused; request 2's stays cached.
        assert!(assignments[2].1.contains(&hidden));
        assert!(!assignments[2].1.contains(&second_hidden));
    }

    #[test]
    fn exact_multiple_block_prompt_drops_last_cached_block() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 1,
                kv_blocks: 4,
                chunk_size: 128,
                prefill_budget: 128,
                max_context: 4096,
                prefix_cache: true,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 1],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // Prompt is exactly 2 blocks (2048 tokens): only block 0 may be matched;
        // block 1 must run again to produce the first-token logits.
        handle.submit(request_with(vec![3; 2048], 1));
        handle.submit(request_with(vec![3; 2048], 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 2 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        assert_eq!(state.positions[0], (0, 0));
        assert_eq!(state.positions[1], (0, 1024));
    }

    #[test]
    fn preemption_recomputes_without_duplicating_tokens() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 3,
                kv_blocks: 3,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 3],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // Needs 2 blocks; B (1) and C (1) cannot all fit in 3 blocks, so C's
        // admission preempts A (most blocks) and A later recomputes.
        let a = handle.submit(request_with(vec![3; 1200], 2));
        let b = handle.submit(request_with(vec![4; 100], 2));
        let c = handle.submit(request_with(vec![5; 100], 2));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        let mut a_tokens = 0usize;
        while finished < 3 {
            for update in receive(&mut steps).updates {
                if update.id == a.id() {
                    a_tokens += update.tokens.len();
                }
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        assert_eq!(a_tokens, 2, "recompute must not duplicate emitted tokens");
        let _ = (b, c);
        let state = state.lock().unwrap();
        assert!(
            state.block_assignments.len() >= 4,
            "expected A, B, C + re-armed A assignments, got {}",
            state.block_assignments.len()
        );
    }

    #[test]
    fn lazy_decode_allocation_admits_three_requests_in_three_blocks() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 3,
                kv_blocks: 3,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 1025,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 3],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // Each request reserves only its 1 prompt block at admission; with the
        // old prompt+max_tokens reservation each needed 2 blocks (3*2 > 3).
        for _ in 0..3 {
            handle.submit(request_with(vec![3; 100], 925));
        }
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        while finished < 3 {
            for update in receive(&mut steps).updates {
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        let state = state.lock().unwrap();
        assert_eq!(state.block_assignments.len(), 3);
        assert!(state.block_assignments.iter().all(|(_, b)| b.len() == 1));
    }

    #[test]
    fn preemption_after_generated_tokens_recomputes_and_continues() {
        let state = Arc::new(Mutex::new(Observed::default()));
        let model = TestExecutor {
            options: ModelOptions {
                slots: 2,
                kv_blocks: 2,
                chunk_size: 64,
                prefill_budget: 64,
                max_context: 2048,
                prefix_cache: false,
                spec_row_budget: 80,
                device: 0,
            },
            observed: state.clone(),
            lengths: vec![0; 2],
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        // A keeps 1 block and decodes; B occupies the second block and finishes;
        // C (needs 2 blocks) then preempts A while A has already emitted tokens.
        let a = handle.submit(request_with(vec![3; 10], 50));
        let b = handle.submit(request_with(vec![4; 100], 5));
        let c = handle.submit(request_with(vec![5; 1200], 1));
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut finished = 0;
        let (mut a_tokens, mut b_tokens, mut c_tokens) = (0usize, 0usize, 0usize);
        while finished < 3 {
            for update in receive(&mut steps).updates {
                if update.id == a.id() {
                    a_tokens += update.tokens.len();
                } else if update.id == b.id() {
                    b_tokens += update.tokens.len();
                } else if update.id == c.id() {
                    c_tokens += update.tokens.len();
                }
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        assert_eq!((a_tokens, b_tokens, c_tokens), (50, 5, 1));
    }

    struct SpecTestExecutor {
        options: ModelOptions,
        spec: usize,
        target_len: Vec<usize>,
        draft_len: Vec<usize>,
        draft_calls: Arc<AtomicUsize>,
    }
    impl SpecTestExecutor {
        fn pred(slot: usize, pos: usize) -> u32 {
            (((slot * 37 + (pos + 1) * 13 + 5) % 90) + 1) as u32
        }
        fn draft_pred(slot: usize, pos: usize) -> u32 {
            let p = Self::pred(slot, pos);
            if (slot + pos) % 7 == 0 {
                (p % 90) + 1
            } else {
                p
            }
        }
    }
    impl Executor for SpecTestExecutor {
        fn options(&self) -> ModelOptions {
            self.options
        }
        fn vocab_size(&self) -> usize {
            128
        }
        fn eos_ids(&self) -> &[u32] {
            &[99]
        }
        fn reset_slot(&mut self, slot: usize) -> Result<()> {
            self.target_len[slot] = 0;
            self.draft_len[slot] = 0;
            Ok(())
        }
        fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
            assert!(!input.is_empty());
            for t in input {
                assert_eq!(t.position, self.target_len[t.slot], "target noncontiguous");
                assert!(t.position < self.options.max_context);
                self.target_len[t.slot] += 1;
            }
            Ok(outputs
                .iter()
                .map(|&r| Self::pred(input[r].slot, input[r].position))
                .collect())
        }
        fn kv_geometry(&self) -> (usize, usize, usize) {
            let (bs, bps, _) = crate::qwen3::model::kv_layout(self.options.max_context);
            (bs, bps, self.options.kv_blocks)
        }
        fn set_slot_blocks(&mut self, _slot: usize, _blocks: &[i32]) -> Result<()> {
            Ok(())
        }
        fn set_slot_position(&mut self, slot: usize, position: usize) -> Result<()> {
            assert!(position < self.options.max_context);
            self.target_len[slot] = position;
            self.draft_len[slot] = position;
            Ok(())
        }
        fn spec_tokens(&self) -> usize {
            self.spec
        }
        fn draft_forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
            assert!(!input.is_empty());
            self.draft_calls.fetch_add(1, Ordering::Relaxed);
            for t in input {
                assert_eq!(t.position, self.draft_len[t.slot], "draft noncontiguous");
                assert!(t.position < self.options.max_context);
                self.draft_len[t.slot] += 1;
            }
            Ok(outputs
                .iter()
                .map(|&r| Self::draft_pred(input[r].slot, input[r].position))
                .collect())
        }
        fn mirror_prefill(&mut self, input: &[TokenInput]) -> Result<()> {
            self.draft_calls.fetch_add(1, Ordering::Relaxed);
            for t in input {
                assert_eq!(
                    t.position, self.draft_len[t.slot],
                    "draft prefill noncontiguous"
                );
                assert!(t.position < self.options.max_context);
                self.draft_len[t.slot] += 1;
            }
            Ok(())
        }
    }
    fn run_spec_case(spec: usize) -> (Vec<Vec<u32>>, usize) {
        let (_, bps, _) = crate::qwen3::model::kv_layout(64);
        let options = ModelOptions {
            slots: 2,
            kv_blocks: 2 * bps,
            chunk_size: 8,
            prefill_budget: 8,
            max_context: 64,
            prefix_cache: false,
            spec_row_budget: 80,
            device: 0,
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let model = SpecTestExecutor {
            options,
            spec,
            target_len: vec![0; 2],
            draft_len: vec![0; 2],
            draft_calls: calls.clone(),
        };
        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        let ids = [
            handle.submit(request_with(vec![3; 20], 30)).id(),
            handle.submit(request_with(vec![7; 13], 25)).id(),
        ];
        let join = std::thread::spawn(move || drive(AscendScheduler::new(model), backend));
        let mut out: Vec<Vec<u32>> = vec![Vec::new(), Vec::new()];
        let mut finished = 0;
        while finished < 2 {
            for update in receive(&mut steps).updates {
                for (i, id) in ids.iter().enumerate() {
                    if update.id == *id {
                        out[i].extend_from_slice(&update.tokens);
                    }
                }
                if update.terminal.is_some() {
                    finished += 1;
                }
            }
        }
        drop(handle);
        join.join().unwrap();
        (out, calls.load(Ordering::Relaxed))
    }
    #[test]
    fn speculative_decode_matches_greedy_and_rolls_back_kv() {
        let (base, base_calls) = run_spec_case(0);
        let (spec, spec_calls) = run_spec_case(3);
        assert_eq!(base_calls, 0);
        assert!(spec_calls > 0);
        assert_eq!(base[0].len(), 30);
        assert_eq!(base[1].len(), 25);
        assert_eq!(spec, base, "speculative greedy must match baseline tokens");
    }
}
