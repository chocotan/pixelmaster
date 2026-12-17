use super::*;

fn patches() -> Vec<SparseDeltaPatch> {
    [[19, 3, 89, 90], [0, 31, 71, 70], [24, 63, 95, 105], [110, 9, 118, 11], [3, 3, 3, 9]]
        .into_iter().enumerate().map(|(i, rect)| {
            let len = (rect[2] - rect[0]) as usize * (rect[3] - rect[1]) as usize * 3;
            SparseDeltaPatch { rect, delta: (0..len).map(|p|
                [0.0, -0.0, 0.03125, -0.073, 0.1234567, 1e-20][(p + i) % 6]).collect(),
                body_mask: None, wocan_mask: None, multihead_masks: None, high_freq_rgb: None }
        }).collect()
}

#[test]
fn parallel_normalization_preserves_every_bit_and_roi_summation_order() -> Result<()> {
    let weights: Vec<Vec<f32>> = patches().iter().enumerate().map(|(i, p)|
        (0..p.delta.len() / 3).map(|x| [0.0, 0.1, 0.3, 1e-7, 0.75, 1.0][(x + i) % 6]).collect()
    ).collect();
    // Scalar pixel oracle visits the original ROI order, including zero/threshold weights.
    for qsf in [true, false] {
        for feather in [true, false] {
            let input = patches();
            let mut expected = patches();
            let meta: Vec<_> = input.iter().map(|p| PatchOverlapMeta { rect: p.rect,
                off_x: 7, off_y: 9, full_rw: (p.rect[2] - p.rect[0]) as usize + 13,
                full_rh: (p.rect[3] - p.rect[1]) as usize + 17 }).collect();
            for (i, output) in expected.iter_mut().enumerate() {
                let [l, t, r, b] = output.rect;
                let width = (r - l) as usize;
                for y in t..b {
                    for x in l..r {
                        let pixel = (y - t) as usize * width + (x - l) as usize;
                        if qsf && weights[i][pixel] <= 0.0 { continue; }
                        let mut sum = 0.0f32;
                        for (j, source) in input.iter().enumerate() {
                            let [sl, st, sr, sb] = source.rect;
                            if x < sl || x >= sr || y < st || y >= sb { continue; }
                            let sp = (y - st) as usize * (sr - sl) as usize + (x - sl) as usize;
                            let w = if qsf { weights[j][sp] } else {
                                if source.delta[sp * 3..sp * 3 + 3].iter().all(|&v| v == 0.0) { continue; }
                                if feather { patch_feather_weight(meta[j].off_x + (x - sl) as usize,
                                    meta[j].off_y + (y - st) as usize, meta[j].full_rw, meta[j].full_rh) }
                                else { 1.0 }
                            };
                            sum += w;
                        }
                        if sum > if qsf { 1e-6 } else { 1.0001 } {
                            let inv = 1.0 / sum;
                            for c in 0..3 { output.delta[pixel * 3 + c] *= inv; }
                        }
                    }
                }
            }
            for threads in [1, 4] {
                let mut actual = patches();
                rayon::ThreadPoolBuilder::new().num_threads(threads).build()?.install(|| {
                    if qsf { normalize_qsf_patches(&mut actual, &weights); }
                    else { normalize_overlapping_patches(&mut actual, &meta, feather); }
                });
                for (a, e) in actual.iter().zip(&expected) {
                    assert_eq!(a.delta.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        e.delta.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "qsf={qsf} feather={feather} threads={threads} rect={:?}", a.rect);
                }
            }
        }
    }
    Ok(())
}
