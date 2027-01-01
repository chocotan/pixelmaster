//! Eye symmetry must keep its two reference choices independent through SDK preview.
use crate::qa;

use anyhow::{ensure, Result};
use image::{Rgba, RgbaImage};
use pm_sdk::{Recipe, Session};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;

struct Portrait {
    name: &'static str,
    // Eye centers on the 1500px preview, in display order.
    eyes: [[u32; 2]; 2],
    radius: u32,
}

fn preview(session: &mut Session, [master, level, size, reference]: [u8; 4]) -> Result<RgbaImage> {
    let mut recipe = Recipe::default();
    recipe.params.eye_sym = master.into();
    recipe.params.eye_sym_hori = level.into();
    recipe.params.eye_sym_size = size.into();
    recipe.params.eye_sym_ref = reference.into();
    qa::preview(session, &recipe, EDGE)
}

impl Portrait {
    // Stationary eye in the horizontal and automatic aperture passes (0 left, 1 right).
    fn check(&self, out: &Path, references: Option<[usize; 2]>, full: bool) -> Result<()> {
        let mut session = qa::session(&qa::photo(&format!("{}.jpg", self.name))?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        let mut cases = vec![("both", "眼睛对称", [100, 100, 100, 0])];
        if references.is_some() {
            cases.extend([
                ("level", "水平对称", [100, 100, 0, 0]),
                ("level1", "参考左眼不影响水平对称", [100, 100, 0, 1]),
                ("level2", "参考右眼不影响水平对称", [100, 100, 0, 2]),
                ("size", "大小对称自动选择开合较大眼", [100, 0, 100, 0]),
                ("left", "大小对称参考左眼", [100, 0, 100, 1]),
                ("right", "大小对称参考右眼", [100, 0, 100, 2]),
            ]);
            if full {
                cases.extend([
                    ("half", "眼睛对称半档", [50, 100, 100, 0]),
                    ("level50", "水平对称半档", [100, 50, 0, 0]),
                    ("size50", "大小对称半档", [100, 0, 50, 0]),
                    ("off", "两个子项归零", [100, 0, 0, 2]),
                    ("reset", "主项归零", [0, 100, 100, 1]),
                ]);
            }
        }
        let mut level = None;
        let mut size = None;
        let mut sums = [0u64; 3];
        for (tag, label, params) in cases {
            let frame = preview(&mut session, params)?;
            ensure!(
                base.dimensions() == frame.dimensions(),
                "preview dimensions changed"
            );
            let mut changed = [0u32; 2];
            let mut spill = 0;
            let mut sum = 0u64;
            for (x, y, p) in base.enumerate_pixels() {
                let q = frame.get_pixel(x, y);
                let delta = [0, 1, 2].map(|c| p[c].abs_diff(q[c]));
                let mut local = false;
                for (i, [cx, cy]) in self.eyes.into_iter().enumerate() {
                    if x.abs_diff(cx) <= self.radius && y.abs_diff(cy) <= self.radius {
                        local = true;
                        changed[i] += u32::from(delta.iter().any(|d| *d >= 3));
                    }
                }
                if local {
                    sum += delta.into_iter().map(u64::from).sum::<u64>();
                } else {
                    spill += u32::from(delta.iter().any(|d| *d >= 3));
                }
            }
            let [left, right] = changed;
            let active = left + right >= 8;
            let ok = if let Some([level_ref, size_ref]) = references {
                match tag {
                    "both" => {
                        sums[0] = sum;
                        active
                    }
                    "level" => {
                        sums[1] = sum;
                        level = Some(frame.clone());
                        active && changed[level_ref] == 0
                    }
                    "level1" | "level2" => level.as_ref() == Some(&frame),
                    "size" => {
                        sums[2] = sum;
                        size = Some(frame.clone());
                        active && changed[size_ref] == 0
                    }
                    "left" | "right" => {
                        let reference = usize::from(tag == "right");
                        let same_auto = size.as_ref() == Some(&frame);
                        active && changed[reference] == 0 && same_auto == (reference == size_ref)
                    }
                    "half" => active && sum < sums[0],
                    "level50" => active && sum < sums[1],
                    "size50" => active && sum < sums[2],
                    "off" | "reset" => frame == base,
                    _ => unreachable!(),
                }
            } else {
                frame == base
            };
            let id = format!("{}.{}", self.name, tag);
            let [[lx, ly], [rx, ry]] = self.eyes;
            let pad = self.radius + 8;
            let (w, h) = (rx - lx + 2 * pad, ry.abs_diff(ly) + 2 * pad);
            let (x0, y0) = (lx - pad, ly.min(ry) - pad);
            RgbaImage::from_fn(w * 3, h, |x, y| {
                let a = base.get_pixel(x0 + x % w, y0 + y);
                let b = frame.get_pixel(x0 + x % w, y0 + y);
                match x / w {
                    0 => *a,
                    1 => *b,
                    _ => {
                        let [r, g, b] = [0, 1, 2].map(|i| a[i].abs_diff(b[i]).saturating_mul(8));
                        Rgba([r, g, b, 255])
                    }
                }
            })
            .save(out.join(format!("{id}.png")))?;
            qa::record(
                out,
                &id,
                if references.is_none() {
                    "眨眼保护"
                } else {
                    label
                },
                ok && spill == 0,
                json!({"params":params,"eyes":self.eyes,"radius":self.radius,"reference_indices":references,
                       "changed_ge3":changed,"spill_ge3":spill,"eye_sum_rgb":sum,"baseline_rgb_sum":sums,
                       "board":format!("{id}.png"),"difference_gain":8}),
            )?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyesym() -> Result<()> {
    qa::run("eyesym", |out| {
        Portrait {
            name: "DSC00697",
            eyes: [[422, 544], [605, 556]],
            radius: 83,
        }
        .check(out, Some([0, 0]), true)?;
        // Eye width and aperture order disagree. One reference must govern both dimensions.
        Portrait {
            name: "DSC07526",
            eyes: [[455, 479], [532, 491]],
            radius: 38,
        }
        .check(out, Some([1, 0]), false)?;
        // Second subject in profile must remain untouched.
        Portrait {
            name: "DSC09210",
            eyes: [[586, 292], [684, 288]],
            radius: 48,
        }
        .check(out, Some([1, 1]), false)?;
        Portrait {
            name: "DSC05368",
            eyes: [[451, 469], [518, 452]],
            radius: 32,
        }
        .check(out, None, false)
    })
}
