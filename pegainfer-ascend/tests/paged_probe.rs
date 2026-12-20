use anyhow::Result;
use pegainfer_ascend::qwen3::Model;
use pegainfer_ascend::qwen3::ModelOptions;
use pegainfer_ascend::qwen3::TokenInput;

fn run_prompt(model: &mut Model, prompt: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
    model.reset_slot(0)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < prompt.len() {
        let end = (pos + 512).min(prompt.len());
        let rows: Vec<TokenInput> = (pos..end)
            .map(|p| TokenInput {
                token: prompt[p],
                slot: 0,
                position: p,
            })
            .collect();
        let ids = model.forward(&rows, &[rows.len() - 1])?;
        out = ids;
        pos = end;
    }
    let logits = model.logits()?.remove(0);
    let mut next = out[0];
    let mut generated = vec![next];
    for step in 0..3 {
        let id = model.forward(
            &[TokenInput {
                token: next,
                slot: 0,
                position: prompt.len() + step,
            }],
            &[0],
        )?;
        next = id[0];
        generated.push(next);
    }
    Ok((generated, logits))
}

#[test]
#[ignore = "requires an Ascend device and PEGAINFER_TEST_MODEL_PATH"]
fn paged_blocks_match_contiguous_mapping() -> Result<()> {
    let path = std::env::var("PEGAINFER_TEST_MODEL_PATH")?;
    let mut model = Model::load(
        path,
        ModelOptions {
            device: 0,
            max_context: 4096,
            slots: 2,
            kv_blocks: 8,
            chunk_size: 512,
            prefill_budget: 128,
            prefix_cache: false,
            spec_row_budget: 80,
        },
    )?;
    let prompt: Vec<u32> = (0..1500).map(|i| ((i % 50) + 10) as u32).collect();
    let a = run_prompt(&mut model, &prompt)?;
    model.set_slot_blocks(0, &[5, 2])?;
    let b = run_prompt(&mut model, &prompt)?;
    assert_eq!(
        a.0, b.0,
        "greedy tokens differ between contiguous and paged block maps"
    );
    let max_diff =
        a.1.iter()
            .zip(&b.1)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "first-token logits differ: max_abs {max_diff}"
    );
    Ok(())
}
