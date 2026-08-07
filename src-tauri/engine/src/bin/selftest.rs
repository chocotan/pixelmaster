//! PixelMaster engine self-test — functional assertions on the GPU grading pipeline.
//!
//! Each case renders known input pixels through the real pipeline and asserts
//! channel-level relationships (direction, range, neutrality). This is the
//! regression net for color semantics (WB/HSL/tone/levels/curve/vibrance).
//!
//! Usage: cargo run -p pm-engine --release --bin selftest

use anyhow::Result;
use pm_engine::{AdjustParams, Engine, InpaintPatch};

static mut FAILURES: usize = 0;

fn check(name: &str, cond: bool, detail: String) {
    if cond {
        println!("  PASS  {name}");
    } else {
        println!("  FAIL  {name}  ({detail})");
        unsafe { FAILURES += 1 };
    }
}

#[derive(Clone, Copy)]
struct Px(f32, f32, f32);

/// Render solid-color tiles (each 128px wide) through the pipeline, return output RGB per tile.
fn probe(engine: &Engine, colors: &[Px], params: &AdjustParams) -> Vec<(u8, u8, u8)> {
    let n = colors.len();
    let (w, h) = (128 * n as u32, 512u32);
    let mut px = Vec::with_capacity((w * h * 8) as usize);
    for _y in 0..h {
        for c in colors {
            for _x in 0..128 {
                for v in [c.0, c.1, c.2, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
    engine.load_source_pixels(w, h, &px);
    let f = engine.render_rgba(w, h, params).unwrap();
    (0..n)
        .map(|i| {
            let off = ((256 * w + i as u32 * 128 + 64) * 4) as usize;
            (f.rgba[off], f.rgba[off + 1], f.rgba[off + 2])
        })
        .collect()
}

fn main() -> Result<()> {
    pollster::block_on(async {
        let engine = Engine::new().await?;
        let grey = Px(0.5, 0.5, 0.5);
        let red = Px(0.8, 0.1, 0.1);
        let d = AdjustParams::default();

        println!("== identity (defaults) ==");
        let out = probe(&engine, &[grey, red, Px(0.2, 0.4, 0.9)], &d);
        check(
            "grey neutral",
            (out[0].0 as i32 - 128).abs() <= 2 && (out[0].2 as i32 - 128).abs() <= 2,
            format!("{:?}", out[0]),
        );
        check(
            "red preserved",
            out[1].0 > 195 && out[1].1 < 35,
            format!("{:?}", out[1]),
        );
        check(
            "blue preserved",
            out[2].2 > 220 && out[2].0 < 60,
            format!("{:?}", out[2]),
        );

        println!("== LaMa patch atlas ==");
        let (pw, ph) = (128u32, 128u32);
        let mut source_pixels = Vec::with_capacity((pw * ph * 8) as usize);
        for y in 0..ph {
            for x in 0..pw {
                for value in [x as f32 / 127.0, y as f32 / 127.0, 0.2, 1.0] {
                    source_pixels.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(pw, ph, &source_pixels);
        let patch_base = engine.render_rgba(pw, ph, &d).unwrap();
        engine.set_inpaint_patches(&[]).unwrap();
        let patch_empty = engine.render_rgba(pw, ph, &d).unwrap();
        check(
            "empty inpaint patch set is identity",
            patch_empty.rgba == patch_base.rgba,
            "empty atlas changed pixels".into(),
        );
        let readback_roi = engine.read_source_roi_rgb8(7, 9, 13, 11).unwrap();
        let expected_red = (7.0f32 / 127.0 * 255.0).round() as i32;
        check(
            "source ROI readback handles padded rows",
            readback_roi.dimensions() == (13, 11)
                && (readback_roi.get_pixel(0, 0)[0] as i32 - expected_red).abs() <= 1,
            format!("pixel {:?}", readback_roi.get_pixel(0, 0).0),
        );
        let solid_patch = |rect: [u32; 4], color: [u8; 3]| InpaintPatch {
            rect,
            rgba: (0..rect[2] * rect[3])
                .flat_map(|_| [color[0], color[1], color[2], 255])
                .collect(),
        };
        let red_patch = solid_patch([32, 32, 48, 48], [255, 0, 0]);
        engine
            .set_inpaint_patches(std::slice::from_ref(&red_patch))
            .unwrap();
        let patched = engine.render_rgba(pw, ph, &d).unwrap();
        let pixel = |frame: &pm_engine::Frame, x: u32, y: u32| {
            let index = ((y * pw + x) * 4) as usize;
            [
                frame.rgba[index],
                frame.rgba[index + 1],
                frame.rgba[index + 2],
            ]
        };
        check(
            "single inpaint patch only changes its ROI",
            pixel(&patched, 45, 45)[0] > 245
                && pixel(&patched, 45, 45)[1] < 5
                && pixel(&patched, 8, 8) == pixel(&patch_base, 8, 8),
            format!(
                "inside {:?}, outside {:?}",
                pixel(&patched, 45, 45),
                pixel(&patched, 8, 8)
            ),
        );
        let rejected_patch = InpaintPatch {
            rect: [0, 0, 4, 4],
            rgba: vec![0; 3],
        };
        let rejected = engine.set_inpaint_patches(&[rejected_patch]);
        let after_rejected = engine.render_rgba(pw, ph, &d).unwrap();
        check(
            "invalid inpaint upload preserves previous atlas",
            rejected.is_err() && after_rejected.rgba == patched.rgba,
            "invalid update replaced the active atlas".into(),
        );

        let masked_rect = [8, 12, 32, 20];
        let mut masked_rgba = vec![0u8; (masked_rect[2] * masked_rect[3] * 4) as usize];
        for y in 0..masked_rect[3] {
            for x in 0..masked_rect[2] {
                let index = ((y * masked_rect[2] + x) * 4) as usize;
                masked_rgba[index..index + 3].copy_from_slice(&[255, 0, 255]);
                if (10..22).contains(&x) && (5..15).contains(&y) {
                    masked_rgba[index + 3] = 255;
                }
            }
        }
        engine
            .set_inpaint_patches(&[InpaintPatch {
                rect: masked_rect,
                rgba: masked_rgba,
            }])
            .unwrap();
        let masked_frame = engine.render_rgba(pw, ph, &d).unwrap();
        let mut outside_mask_identical = true;
        let mut changed_inside_mask = 0usize;
        for y in 0..ph {
            for x in 0..pw {
                let local_x = x as i32 - masked_rect[0] as i32;
                let local_y = y as i32 - masked_rect[1] as i32;
                let inside_mask = (10..22).contains(&local_x) && (5..15).contains(&local_y);
                let index = ((y * pw + x) * 4) as usize;
                let same = masked_frame.rgba[index..index + 4] == patch_base.rgba[index..index + 4];
                if inside_mask {
                    changed_inside_mask += usize::from(!same);
                } else {
                    outside_mask_identical &= same;
                }
            }
        }
        check(
            "transparent inpaint pixels and ROI exterior are exact identity",
            outside_mask_identical && changed_inside_mask == 120,
            format!("outside={outside_mask_identical}, inside changed={changed_inside_mask}/120"),
        );
        engine.set_inpaint_patches(&[]).unwrap();
        let cleared_patch = engine.render_rgba(pw, ph, &d).unwrap();
        check(
            "clearing non-empty inpaint atlas restores full-frame identity",
            cleared_patch.rgba == patch_base.rgba,
            "cleared atlas changed full frame".into(),
        );

        let midtone_patch = solid_patch([80, 32, 16, 16], [64, 128, 192]);
        engine.set_inpaint_patches(&[midtone_patch]).unwrap();
        let midtone = engine.render_rgba(pw, ph, &d).unwrap();
        let midtone_pixel = pixel(&midtone, 86, 38);
        check(
            "inpaint atlas preserves display-sRGB midtones",
            midtone_pixel
                .iter()
                .zip([64u8, 128, 192])
                .all(|(actual, expected)| (*actual as i32 - expected as i32).abs() <= 2),
            format!("midtone {:?}", midtone_pixel),
        );
        let green_patch = solid_patch([48, 48, 48, 48], [0, 255, 0]);
        engine
            .set_inpaint_patches(&[red_patch.clone(), green_patch])
            .unwrap();
        let overlap = engine.render_rgba(pw, ph, &d).unwrap();
        check(
            "later overlapping inpaint patch wins",
            pixel(&overlap, 56, 56)[1] > 245
                && pixel(&overlap, 56, 56)[0] < 5
                && pixel(&overlap, 40, 40)[0] > 245,
            format!(
                "overlap {:?}, first {:?}",
                pixel(&overlap, 56, 56),
                pixel(&overlap, 40, 40)
            ),
        );
        let blue_patch = solid_patch([54, 54, 12, 20], [0, 0, 255]);
        engine.set_inpaint_patches(&[blue_patch]).unwrap();
        let mut warp_face = [0.0f32; 32];
        warp_face[0..4].copy_from_slice(&[0.1, 0.1, 0.9, 0.9]);
        engine.set_faces(&[warp_face]);
        engine.set_mask(pw, ph, &vec![255u8; (pw * ph * 4) as usize]);
        let mut patch_anchor = [[0.0f32; 4]; 64];
        patch_anchor[0] = [0.46, 0.5, 0.52, 0.5];
        engine.set_anchors(&[patch_anchor]);
        let warped_patch = engine.render_rgba(pw, ph, &d).unwrap();
        check(
            "inpaint patch follows inverse-warp source coordinates",
            pixel(&warped_patch, 67, 64)[2] > 220,
            format!("target {:?}", pixel(&warped_patch, 67, 64)),
        );
        engine.set_inpaint_patches(&[]).unwrap();
        engine.set_anchors(&[]);
        engine.set_faces(&[]);
        engine.set_mask(1, 1, &[0, 0, 0, 0]);

        let mut checker_source = Vec::with_capacity((pw * ph * 8) as usize);
        for y in 0..ph {
            for x in 0..pw {
                let value = if (x + y) % 2 == 0 { 0.08 } else { 0.92 };
                for channel in [value, value, value, 1.0] {
                    checker_source.extend_from_slice(&half::f16::from_f32(channel).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(pw, ph, &checker_source);
        engine
            .set_inpaint_patches(&[solid_patch([32, 32, 64, 64], [128, 128, 128])])
            .unwrap();
        let sharpened_repair = engine
            .render_rgba(
                pw,
                ph,
                &AdjustParams {
                    sharpen: 100.0,
                    ..d
                },
            )
            .unwrap();
        let repair_a = pixel(&sharpened_repair, 60, 60);
        let repair_b = pixel(&sharpened_repair, 61, 60);
        check(
            "sharpen does not reintroduce pre-inpaint source detail",
            repair_a
                .iter()
                .chain(repair_b.iter())
                .all(|value| (*value as i32 - 128).abs() <= 3),
            format!("adjacent repaired pixels {repair_a:?} {repair_b:?}"),
        );
        engine.set_inpaint_patches(&[]).unwrap();

        println!("== white balance direction (Lightroom semantics) ==");
        let cool = probe(
            &engine,
            &[grey],
            &AdjustParams {
                kelvin: 2500.0,
                ..d
            },
        )[0];
        check(
            "2500K bluer (b > r)",
            cool.2 > cool.0,
            format!("{:?}", cool),
        );
        let warm = probe(
            &engine,
            &[grey],
            &AdjustParams {
                kelvin: 9000.0,
                ..d
            },
        )[0];
        check(
            "9000K warmer (r > b)",
            warm.0 > warm.2,
            format!("{:?}", warm),
        );
        let mag = probe(&engine, &[grey], &AdjustParams { tint: 50.0, ..d })[0];
        check(
            "tint+ magenta (g < r,b)",
            mag.1 < mag.0 && mag.1 < mag.2,
            format!("{:?}", mag),
        );
        let grn = probe(&engine, &[grey], &AdjustParams { tint: -50.0, ..d })[0];
        check(
            "tint- green (g > r,b)",
            grn.1 > grn.0 && grn.1 > grn.2,
            format!("{:?}", grn),
        );

        println!("== HSL hue shift range ==");
        let mut hsl = [[0.0f32; 3]; 8];
        hsl[0][0] = 100.0; // red sector hue +max -> toward orange, NOT green
        let o = probe(&engine, &[red], &AdjustParams { hsl, ..d })[0];
        check(
            "red hue +100 => orange-ish (g rises, r>g, b low)",
            o.1 > 40 && o.0 > o.1 && o.2 < 60,
            format!("{:?}", o),
        );
        hsl[0][0] = -100.0; // toward magenta
        let o = probe(&engine, &[red], &AdjustParams { hsl, ..d })[0];
        check(
            "red hue -100 => magenta-ish (b rises, r>b, g low)",
            o.2 > 40 && o.0 > o.2 && o.1 < 60,
            format!("{:?}", o),
        );
        hsl = [[0.0; 3]; 8];
        hsl[0][1] = -100.0; // red sector desaturate
        let o = probe(&engine, &[red], &AdjustParams { hsl, ..d })[0];
        check(
            "red sat -100 => near grey",
            (o.0 as i32 - o.1 as i32).abs() < 30 && (o.1 as i32 - o.2 as i32).abs() < 30,
            format!("{:?}", o),
        );

        println!("== 4-zone tone ==");
        let bright = Px(0.9, 0.9, 0.9);
        let dark = Px(0.1, 0.1, 0.1);
        let out = probe(
            &engine,
            &[bright, dark],
            &AdjustParams { whites: 60.0, ..d },
        );
        check(
            "whites+60 lifts bright",
            out[0].0 > 235,
            format!("{:?}", out[0]),
        );
        check(
            "whites+60 barely touches dark",
            out[1].0 < 40,
            format!("{:?}", out[1]),
        );
        let out = probe(
            &engine,
            &[bright, dark],
            &AdjustParams { blacks: 60.0, ..d },
        );
        check(
            "blacks+60 lifts dark",
            out[1].0 > 30,
            format!("{:?}", out[1]),
        );
        check(
            "blacks+60 barely touches bright",
            out[0].0 > 215,
            format!("{:?}", out[0]),
        );

        println!("== levels ==");
        let o = probe(
            &engine,
            &[Px(0.1, 0.1, 0.1)],
            &AdjustParams {
                levels_in_black: 0.2,
                ..d
            },
        )[0];
        check(
            "in-black 0.2 crushes 0.1 to ~0",
            o.0 < 12,
            format!("{:?}", o),
        );
        let o = probe(
            &engine,
            &[Px(0.0, 0.0, 0.0)],
            &AdjustParams {
                levels_out_black: 0.2,
                ..d
            },
        )[0];
        check(
            "out-black 0.2 lifts 0 to ~0.2",
            (o.0 as i32 - 51).abs() < 8,
            format!("{:?}", o),
        );

        println!("== vibrance protects saturated pixels ==");
        let out = probe(
            &engine,
            &[Px(0.5, 0.45, 0.45), Px(0.9, 0.1, 0.1)], // low-sat vs high-sat
            &AdjustParams {
                vibrance: 80.0,
                ..d
            },
        );
        let spread = |o: (u8, u8, u8)| o.0 as f32 - o.2 as f32;
        // 相对增量：低饱和像素的饱和度提升比例应远大于高饱和像素
        let rel_low = (spread(out[0]) - 12.75) / 12.75;
        let rel_high = (spread(out[1]) - 204.0) / 204.0;
        check(
            "low-sat gains proportionally more than high-sat",
            rel_low > rel_high * 3.0 && rel_low > 0.3,
            format!("rel_low {rel_low:.2} vs rel_high {rel_high:.2}"),
        );

        println!("== custom curve ==");
        engine.set_curve_points(0, &[(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)]);
        let o = probe(&engine, &[grey], &d)[0];
        check(
            "curve (0.5->0.8) lifts grey",
            o.0 > 175 && o.0 < 225,
            format!("{:?}", o),
        );
        engine.set_curve(pm_engine::CurvePreset::Linear);
        let o = probe(&engine, &[grey], &d)[0];
        check(
            "linear curve restores identity",
            (o.0 as i32 - 128).abs() <= 2,
            format!("{:?}", o),
        );
        // per-channel curve: pull R channel down at 0.5 -> grey shifts cyan-ish (g,b > r)
        engine.set_curve_points(1, &[(0.0, 0.0), (0.5, 0.25), (1.0, 1.0)]);
        let o = probe(&engine, &[grey], &d)[0];
        check(
            "R channel curve (0.5->0.25) lowers red only",
            o.0 < 80 && o.1 > 110 && o.2 > 110,
            format!("{:?}", o),
        );
        engine.set_curve_points(1, &[(0.0, 0.0), (1.0, 1.0)]);
        let o = probe(&engine, &[grey], &d)[0];
        check(
            "R channel reset restores identity",
            (o.0 as i32 - 128).abs() <= 2,
            format!("{:?}", o),
        );

        println!("== sharpen (mip unsharp) ==");
        // half-black/half-white split: sharpen must increase edge contrast
        let (w, h) = (512u32, 512u32);
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for _y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0.2f32 } else { 0.8f32 };
                for c in [v, v, v, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        let base = engine.render_rgba(w, h, &d).unwrap();
        let sharp = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    sharpen: 100.0,
                    ..d
                },
            )
            .unwrap();
        let at = |f: &pm_engine::Frame, x: u32| f.rgba[((256 * w + x) * 4) as usize];
        let base_edge = at(&base, 256) as i32 - at(&base, 255) as i32;
        let sharp_edge = at(&sharp, 256) as i32 - at(&sharp, 255) as i32;
        check(
            "sharpen steepens edge gradient",
            sharp_edge > base_edge,
            format!("base {base_edge} vs sharp {sharp_edge}"),
        );

        println!("== skin smoothing ==");
        // skin-tone noise field, whole-image face bbox, kps far outside
        let (w, h) = (512u32, 512u32);
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for y in 0..h {
            for x in 0..w {
                let n = (((x * 7919 + y * 104729) % 1000) as f32 / 1000.0 - 0.5) * 0.16;
                let base_skin = if x < w / 2 {
                    [0.8, 0.6, 0.5]
                } else {
                    [0.48, 0.35, 0.28]
                };
                let v = [base_skin[0] + n, base_skin[1] + n, base_skin[2] + n, 1.0];
                for c in v {
                    px.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        let mut face = [0.0f32; 32];
        face[0..4].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
        for k in 0..5 {
            face[4 + k * 2] = -1.0;
            face[5 + k * 2] = -1.0;
        }
        engine.set_faces(&[face]);
        let patch_std = |f: &pm_engine::Frame| {
            let mut vals = Vec::new();
            for y in 200..264u32 {
                for x in 160..224u32 {
                    vals.push(f.rgba[((y * w + x) * 4) as usize] as f32);
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt()
        };
        let base = engine.render_rgba(w, h, &d).unwrap();
        let smooth = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    skin_smooth: 100.0,
                    ..d
                },
            )
            .unwrap();
        let smooth_keep = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    skin_smooth: 100.0,
                    keep_texture: 100.0,
                    ..d
                },
            )
            .unwrap();
        let (sb, ss, sk) = (
            patch_std(&base),
            patch_std(&smooth),
            patch_std(&smooth_keep),
        );
        check(
            "skin_smooth reduces variance but retains texture floor",
            ss < sb * 0.75 && ss > sb * 0.20 && sk > ss,
            format!("std {sb:.1} -> {ss:.1}, keep100 {sk:.1}"),
        );
        let column_mean = |frame: &pm_engine::Frame, x: u32| {
            (160..352u32)
                .map(|y| frame.rgba[((y * w + x) * 4) as usize] as f32)
                .sum::<f32>()
                / 192.0
        };
        let base_skin_edge = (column_mean(&base, 244) - column_mean(&base, 268)).abs();
        let smooth_skin_edge = (column_mean(&smooth, 244) - column_mean(&smooth, 268)).abs();
        check(
            "joint bilateral preserves hard skin edge",
            smooth_skin_edge > base_skin_edge * 0.85,
            format!("edge {base_skin_edge:.1}->{smooth_skin_edge:.1}"),
        );

        println!("== semantic skin regions ==");
        let mut face_mask = vec![0u8; (w * h * 4) as usize];
        for y in 128..384u32 {
            for x in 128..384u32 {
                face_mask[((y * w + x) * 4) as usize] = 255;
            }
        }
        engine.set_mask(w, h, &face_mask);
        let base = engine.render_rgba(w, h, &d).unwrap();
        let bright = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    face_bright: 100.0,
                    ..d
                },
            )
            .unwrap();
        let p = |f: &pm_engine::Frame, x: u32, y: u32| f.rgba[((y * w + x) * 4) as usize];
        let center_gain = p(&bright, 256, 256) as i32 - p(&base, 256, 256) as i32;
        let outside_gain = p(&bright, 64, 64) as i32 - p(&base, 64, 64) as i32;
        check(
            "face brightens only semantic skin mask",
            center_gain > 20 && outside_gain.abs() <= 1,
            format!("center +{center_gain}, outside {outside_gain}"),
        );

        println!("== face highlight rolloff ==");
        let levels = [0.20f32, 0.50, 0.90, 1.0];
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for _y in 0..h {
            for x in 0..w {
                let v = levels[(x / (w / 4)).min(3) as usize];
                for c in [v, v, v, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        engine.set_faces(&[face]);
        let full_skin_mask = vec![255u8; (w * h * 4) as usize];
        engine.set_mask(w, h, &full_skin_mask);
        let base_steps = engine.render_rgba(w, h, &d).unwrap();
        let bright_steps = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    face_bright: 100.0,
                    ..d
                },
            )
            .unwrap();
        let samples = [64u32, 192, 320, 448];
        let gains: Vec<i32> = samples
            .iter()
            .map(|&x| p(&bright_steps, x, 256) as i32 - p(&base_steps, x, 256) as i32)
            .collect();
        check(
            "face highlight rolloff stays monotonic without clipping",
            samples
                .windows(2)
                .all(|pair| p(&bright_steps, pair[0], 256) < p(&bright_steps, pair[1], 256))
                && gains[2] < gains[1]
                && p(&bright_steps, 448, 256) < 255,
            format!("gains {gains:?}, top {}", p(&bright_steps, 448, 256)),
        );
        let fb_zero = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    skin_texture: 1.0,
                    face_bright: 0.0,
                    ..d
                },
            )
            .unwrap();
        check(
            "face_bright=0 leaves white highlight unchanged",
            p(&fb_zero, 448, 256) == p(&base_steps, 448, 256),
            format!("{}->{}", p(&base_steps, 448, 256), p(&fb_zero, 448, 256)),
        );

        println!("== body skin uniformity ==");
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for y in 0..h {
            for x in 0..w {
                let n = (((x * 3571 + y * 2377) % 1000) as f32 / 1000.0 - 0.5) * 0.24;
                for v in [0.70 + n, 0.55 - n, 0.45, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        engine.set_faces(&[]);
        let mut body_mask = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in w / 2..w {
                body_mask[(y * w + x) as usize] = 255;
            }
        }
        engine.set_body_mask(w, h, &body_mask);
        let base = engine.render_rgba(w, h, &d).unwrap();
        let uniform = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let chroma_std = |f: &pm_engine::Frame, x0: u32, x1: u32| {
            let mut vals = Vec::new();
            for y in 160..352u32 {
                for x in x0..x1 {
                    let i = ((y * w + x) * 4) as usize;
                    vals.push(f.rgba[i] as f32 - f.rgba[i + 1] as f32);
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt()
        };
        let base_left = chroma_std(&base, 64, 192);
        let out_left = chroma_std(&uniform, 64, 192);
        let base_right = chroma_std(&base, 320, 448);
        let out_right = chroma_std(&uniform, 320, 448);
        check(
            "body uniform reduces masked chroma variance only",
            out_right < base_right * 0.65 && (out_left - base_left).abs() < 1.0,
            format!("right {base_right:.1}->{out_right:.1}, left {base_left:.1}->{out_left:.1}"),
        );
        let mut face_a = [0.0f32; 32];
        let mut face_b = [0.0f32; 32];
        face_a[0..4].copy_from_slice(&[0.10, 0.05, 0.20, 0.15]);
        face_b[0..4].copy_from_slice(&[0.70, 0.05, 0.80, 0.15]);
        face_a[28..32].copy_from_slice(&[0.75, 0.55, 0.45, 1.0]);
        face_b[28..32].copy_from_slice(&[0.55, 0.42, 0.35, 1.0]);
        engine.set_faces(&[face_a, face_b]);
        let scoped = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    active_face: 0.0,
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let scoped_right = chroma_std(&scoped, 320, 448);
        check(
            "single-face mode does not edit global multi-person body mask",
            (scoped_right - base_right).abs() < 1.0,
            format!("right {base_right:.1}->{scoped_right:.1}"),
        );

        let mut instance_mask = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let channel = usize::from(x >= w / 2);
                instance_mask[((y * w + x) * 4) as usize + channel] = 255;
            }
        }
        face_a[28..32].copy_from_slice(&[0.85, 0.35, 0.25, 1.0]);
        face_b[28..32].copy_from_slice(&[0.35, 0.65, 0.45, 1.0]);
        engine.set_faces(&[face_a, face_b]);
        engine.set_body_instances(w, h, &instance_mask, [0, 1, -1, -1]);
        let per_person = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let mean_rg = |frame: &pm_engine::Frame, x0: u32, x1: u32| {
            let mut total = 0.0f32;
            let mut count = 0.0f32;
            for y in 160..352u32 {
                for x in x0..x1 {
                    let offset = ((y * w + x) * 4) as usize;
                    total += frame.rgba[offset] as f32 - frame.rgba[offset + 1] as f32;
                    count += 1.0;
                }
            }
            total / count
        };
        let base_left_rg = mean_rg(&base, 64, 192);
        let base_right_rg = mean_rg(&base, 320, 448);
        let person_left_rg = mean_rg(&per_person, 64, 192);
        let person_right_rg = mean_rg(&per_person, 320, 448);
        check(
            "per-person body slots use their own face references",
            person_left_rg > base_left_rg + 4.0 && person_right_rg < base_right_rg - 4.0,
            format!(
                "left {base_left_rg:.1}->{person_left_rg:.1}, right {base_right_rg:.1}->{person_right_rg:.1}"
            ),
        );
        let active_left = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    active_face: 0.0,
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let active_left_l = mean_rg(&active_left, 64, 192);
        let active_left_r = mean_rg(&active_left, 320, 448);
        check(
            "activeFace edits only its body instance channel",
            active_left_l > base_left_rg + 4.0 && (active_left_r - base_right_rg).abs() < 1.0,
            format!(
                "left {base_left_rg:.1}->{active_left_l:.1}, right {base_right_rg:.1}->{active_left_r:.1}"
            ),
        );

        engine.set_body_instances(w, h, &instance_mask, [1, 0, -1, -1]);
        let reverse_active = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    active_face: 0.0,
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let reverse_left = mean_rg(&reverse_active, 64, 192);
        let reverse_right = mean_rg(&reverse_active, 320, 448);
        check(
            "non-identity body slots follow face mapping",
            (reverse_left - base_left_rg).abs() < 1.0 && reverse_right > base_right_rg + 4.0,
            format!(
                "left {base_left_rg:.1}->{reverse_left:.1}, right {base_right_rg:.1}->{reverse_right:.1}"
            ),
        );

        let mut face_c = [0.0f32; 32];
        face_c[0..4].copy_from_slice(&[0.45, 0.05, 0.55, 0.15]);
        face_c[28..32].copy_from_slice(&[0.90, 0.25, 0.20, 1.0]);
        let mut three_person_mask = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let channel = ((x * 3 / w).min(2)) as usize;
                three_person_mask[((y * w + x) * 4) as usize + channel] = 255;
            }
        }
        engine.set_faces(&[face_a, face_b, face_c]);
        engine.set_body_instances(w, h, &three_person_mask, [0, 1, 2, -1]);
        let active_third = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    active_face: 2.0,
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let third_left = mean_rg(&active_third, 64, 128);
        let third_right = mean_rg(&active_third, 384, 448);
        check(
            "third RGBA body channel binds to its face",
            (third_left - mean_rg(&base, 64, 128)).abs() < 1.0
                && third_right > mean_rg(&base, 384, 448) + 4.0,
            format!("left {third_left:.1}, third {third_right:.1}"),
        );

        engine.set_body_instances(w, h, &instance_mask, [-1; 4]);
        let unbound = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        check(
            "unbound body instances remain unchanged",
            (mean_rg(&unbound, 64, 192) - base_left_rg).abs() < 1.0
                && (mean_rg(&unbound, 320, 448) - base_right_rg).abs() < 1.0,
            "unbound slots produced no body edit".into(),
        );

        engine.set_body_instances(w, h, &instance_mask, [0, 1, -1, -1]);
        engine.set_faces(&[]);
        let cleared_faces = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        check(
            "clearing faces disables person body slots",
            (mean_rg(&cleared_faces, 64, 192) - base_left_rg).abs() < 1.0
                && (mean_rg(&cleared_faces, 320, 448) - base_right_rg).abs() < 1.0,
            "empty FaceData produced no body edit".into(),
        );
        engine.set_body_mask(1, 1, &[0]);
        engine.set_faces(&[face_a, face_b]);
        engine.set_body_mask(w, h, &body_mask);
        let legacy_after_instances = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        let legacy_scoped_after_instances = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    active_face: 0.0,
                    body_skin_uniform: 100.0,
                    ..d
                },
            )
            .unwrap();
        check(
            "instance to legacy transition restores safe legacy behavior",
            chroma_std(&legacy_after_instances, 320, 448) < base_right * 0.7
                && (chroma_std(&legacy_scoped_after_instances, 320, 448) - base_right).abs() < 1.0,
            "legacy mode and multi-face scope recovered".into(),
        );
        engine.set_faces(&[]);
        engine.set_mask(1, 1, &[0, 0, 0, 0]);
        engine.set_body_mask(1, 1, &[0]);

        println!("== liquify warp locality ==");
        check(
            "fragment consumes cached field without anchor storage",
            pm_engine::shader::ADJUST.contains("warp_field_tex")
                && !pm_engine::shader::ADJUST.contains("var<storage, read> anchors"),
            "ADJUST binding contract".into(),
        );
        engine.set_anchors(&[]);
        // Horizontal gradient exposes unintended far-field movement: a global
        // IDW shifts the whole face box, while a local warp must leave far pixels unchanged.
        let (w, h) = (512u32, 512u32);
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let v = y as f32 / (h - 1) as f32;
                for c in [u, v, 0.25, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        let mut face = [0.0f32; 32];
        face[0..4].copy_from_slice(&[0.2, 0.2, 0.8, 0.8]);
        engine.set_faces(&[face]);
        let baseline = engine.render_rgba(w, h, &d).unwrap();
        let mut anchors = [[0.0f32; 4]; 64];
        anchors[0] = [0.46, 0.5, 0.52, 0.5];
        let generation_before = engine.warp_generation();
        engine.set_anchors(&[anchors]);
        let generation_after = engine.warp_generation();
        engine.set_anchors(&[anchors]);
        let generation_cached = engine.warp_generation();
        check(
            "identical anchors reuse cached warp field",
            generation_after == generation_before + 1 && generation_cached == generation_after,
            format!("generation {generation_before}->{generation_after}->{generation_cached}"),
        );
        engine.load_source_pixels(w, h, &px);
        engine.set_faces(&[face]);
        engine.set_anchors(&[anchors]);
        let generation_new_source = engine.warp_generation();
        check(
            "new source generation rebuilds warp field",
            generation_new_source == generation_cached + 1,
            format!("generation {generation_cached}->{generation_new_source}"),
        );
        let f = engine.render_rgba(w, h, &d).unwrap();
        let channel_at = |frame: &pm_engine::Frame, x: u32, y: u32, channel: usize| {
            frame.rgba[((y * w + x) * 4) as usize + channel]
        };
        let at = |frame: &pm_engine::Frame, x: u32| channel_at(frame, x, 256, 0);
        let source = at(&baseline, 235); // original source at 0.46
        let moved = at(&f, 266); // target at 0.52 should sample source 0.46
        let far_before = at(&baseline, 435);
        let far_after = at(&f, 435);
        check(
            "warp moves target near source",
            (moved as i32 - source as i32).abs() < 8,
            format!("source {source} moved {moved}"),
        );
        check(
            "warp preserves far-field pixels",
            (far_after as i32 - far_before as i32).abs() <= 1,
            format!("far {far_before}->{far_after}"),
        );
        let mut outside_max_error = 0i32;
        for y in 0..h {
            for x in 0..w {
                if x >= 102 && x <= 410 && y >= 102 && y <= 410 {
                    continue;
                }
                for channel in 0..3 {
                    let before = channel_at(&baseline, x, y, channel) as i32;
                    let after = channel_at(&f, x, y, channel) as i32;
                    outside_max_error = outside_max_error.max((after - before).abs());
                }
            }
        }
        check(
            "warp leaves the complete face-box exterior unchanged",
            outside_max_error <= 1,
            format!("outside max error {outside_max_error}"),
        );

        let mut vertical = [[0.0f32; 4]; 64];
        vertical[0] = [0.5, 0.46, 0.5, 0.52];
        engine.set_anchors(&[vertical]);
        let vertical_frame = engine.render_rgba(w, h, &d).unwrap();
        let vertical_source = channel_at(&baseline, 256, 235, 1);
        let vertical_moved = channel_at(&vertical_frame, 256, 266, 1);
        check(
            "warp moves vertical target near source",
            (vertical_moved as i32 - vertical_source as i32).abs() < 8,
            format!("source {vertical_source} moved {vertical_moved}"),
        );
        engine.set_anchors(&[anchors]);

        // Masks live in source-image coordinates and must follow the same
        // inverse warp as pixels. Face-box pixels with no semantic class reject warp.
        let zero_semantic = vec![0u8; (w * h * 4) as usize];
        engine.set_mask(w, h, &zero_semantic);
        let zero_semantic_frame = engine.render_rgba(w, h, &d).unwrap();
        check(
            "zero semantic class rejects liquify",
            (at(&zero_semantic_frame, 266) as i32 - at(&baseline, 266) as i32).abs() <= 1,
            format!(
                "target {}->{}",
                at(&baseline, 266),
                at(&zero_semantic_frame, 266)
            ),
        );

        // The source stripe lands at the target anchor.
        let mut warped_mask = vec![0u8; (w * h * 4) as usize];
        for y in 240..273u32 {
            for x in 228..244u32 {
                warped_mask[((y * w + x) * 4) as usize] = 255;
            }
            // B marks target as face content so warp is allowed, but R remains
            // zero there; face_bright only succeeds if R is sampled at warped uv.
            for x in 252..281u32 {
                warped_mask[((y * w + x) * 4 + 2) as usize] = 255;
            }
        }
        engine.set_mask(w, h, &warped_mask);
        let warped_base = engine.render_rgba(w, h, &d).unwrap();
        let gated_move = at(&warped_base, 266);
        check(
            "face-content mask permits liquify",
            (gated_move as i32 - source as i32).abs() < 8,
            format!("source {source} moved {gated_move}"),
        );
        let warped_bright = engine
            .render_rgba(
                w,
                h,
                &AdjustParams {
                    face_bright: 100.0,
                    ..d
                },
            )
            .unwrap();
        let aligned_gain = at(&warped_bright, 266) as i32 - at(&warped_base, 266) as i32;
        check(
            "semantic mask follows liquify coordinates",
            aligned_gain > 8,
            format!("target gain {aligned_gain}"),
        );

        let mut hair_mask = vec![0u8; (w * h * 4) as usize];
        for y in 240..273u32 {
            for x in 252..281u32 {
                let i = ((y * w + x) * 4) as usize;
                hair_mask[i] = 255; // control: this region is otherwise warpable face content
                hair_mask[i + 3] = 128;
            }
        }
        engine.set_mask(w, h, &hair_mask);
        let hair_protected = engine.render_rgba(w, h, &d).unwrap();
        let original_target = at(&baseline, 266);
        let protected_target = at(&hair_protected, 266);
        check(
            "semantic hair blocks liquify",
            (protected_target as i32 - original_target as i32).abs() <= 1,
            format!("target {original_target}->{protected_target}"),
        );

        let mut lip_mask = vec![0u8; (w * h * 4) as usize];
        for y in 240..273u32 {
            for x in 252..281u32 {
                lip_mask[((y * w + x) * 4 + 3) as usize] = 255;
            }
        }
        engine.set_mask(w, h, &lip_mask);
        let lip_warped = engine.render_rgba(w, h, &d).unwrap();
        check(
            "semantic lips permit liquify",
            (at(&lip_warped, 266) as i32 - source as i32).abs() < 8,
            format!("source {source} moved {}", at(&lip_warped, 266)),
        );

        engine.set_mask(1, 1, &[0, 0, 0, 0]);
        let mut regular = [[0.0f32; 4]; 64];
        regular[0] = [0.34, 0.34, 0.38, 0.34];
        regular[1] = [0.66, 0.34, 0.70, 0.34];
        regular[2] = [0.34, 0.66, 0.38, 0.66];
        regular[3] = [0.66, 0.66, 0.70, 0.66];
        engine.set_anchors(&[regular]);
        let regular_confidence = engine.warp_min_confidence().unwrap();
        let regular_frame = engine.render_rgba(w, h, &d).unwrap();
        let regular_delta = at(&baseline, 256) as i32 - at(&regular_frame, 256) as i32;
        check(
            "regular multi-anchor MLS stays valid and moves pixels",
            regular_confidence > 0.95 && regular_delta > 1,
            format!("confidence {regular_confidence:.3}, center delta {regular_delta}"),
        );

        let mut crossing = [[0.0f32; 4]; 64];
        crossing[0] = [0.28, 0.44, 0.68, 0.44];
        crossing[1] = [0.72, 0.56, 0.32, 0.56];
        crossing[2] = [0.42, 0.30, 0.42, 0.70];
        crossing[3] = [0.58, 0.70, 0.58, 0.30];
        engine.set_anchors(&[crossing]);
        let minimum_confidence = engine.warp_min_confidence().unwrap();
        let protected_crossing = engine.render_rgba(w, h, &d).unwrap();
        let mut maximum_drop = 0i32;
        for x in 1..w {
            let previous = at(&protected_crossing, x - 1) as i32;
            let current = at(&protected_crossing, x) as i32;
            maximum_drop = maximum_drop.max(previous - current);
        }
        check(
            "Jacobian validation attenuates crossing anchors",
            minimum_confidence < 0.95 && maximum_drop <= 3,
            format!("min confidence {minimum_confidence:.3}, max reverse step {maximum_drop}"),
        );

        let generation_before_clear = engine.warp_generation();
        engine.set_anchors(&[]);
        let cleared = engine.render_rgba(w, h, &d).unwrap();
        let generation_after_clear = engine.warp_generation();
        check(
            "empty anchors disable warp without dispatch",
            generation_after_clear == generation_before_clear
                && engine.warp_min_confidence().unwrap() == 1.0
                && (at(&cleared, 266) as i32 - at(&baseline, 266) as i32).abs() <= 1,
            format!(
                "generation {generation_before_clear}->{generation_after_clear}, target {}->{}",
                at(&baseline, 266),
                at(&cleared, 266)
            ),
        );
        let zero_anchors = [[0.0f32; 4]; 64];
        engine.set_anchors(&[zero_anchors]);
        let zero_cleared = engine.render_rgba(w, h, &d).unwrap();
        check(
            "all-zero anchors remain disabled",
            engine.warp_generation() == generation_after_clear
                && (at(&zero_cleared, 266) as i32 - at(&baseline, 266) as i32).abs() <= 1,
            format!("target {}", at(&zero_cleared, 266)),
        );
        engine.set_anchors(&[anchors]);
        check(
            "re-enabling anchors rebuilds once after clear",
            engine.warp_generation() == generation_after_clear + 1,
            format!(
                "generation {}->{}",
                generation_after_clear,
                engine.warp_generation()
            ),
        );

        let make_rect_source = |rw: u32, rh: u32| {
            let mut pixels = Vec::with_capacity((rw * rh * 8) as usize);
            for y in 0..rh {
                for x in 0..rw {
                    let u = x as f32 / (rw - 1) as f32;
                    let v = y as f32 / (rh - 1) as f32;
                    for channel in [u, v, 0.25, 1.0] {
                        pixels.extend_from_slice(&half::f16::from_f32(channel).to_le_bytes());
                    }
                }
            }
            pixels
        };
        let before_aspect = engine.warp_generation();
        let landscape = make_rect_source(512, 256);
        engine.load_source_pixels(512, 256, &landscape);
        engine.set_faces(&[face]);
        engine.set_anchors(&[anchors]);
        let landscape_generation = engine.warp_generation();
        let landscape_field = engine.warp_field_size();
        let portrait = make_rect_source(256, 512);
        engine.load_source_pixels(256, 512, &portrait);
        engine.set_faces(&[face]);
        engine.set_anchors(&[anchors]);
        let portrait_generation = engine.warp_generation();
        let portrait_field = engine.warp_field_size();
        check(
            "aspect changes rebuild proportional warp fields",
            landscape_generation == before_aspect + 1
                && portrait_generation == landscape_generation + 1
                && landscape_field == (512, 256)
                && portrait_field == (256, 512),
            format!(
                "generation {before_aspect}->{landscape_generation}->{portrait_generation}, fields {landscape_field:?}/{portrait_field:?}"
            ),
        );
        engine.set_anchors(&[]);

        unsafe {
            if FAILURES > 0 {
                println!("\n{FAILURES} test(s) FAILED");
                std::process::exit(1);
            }
        }
        println!("\nall tests passed");
        Ok(())
    })
}
