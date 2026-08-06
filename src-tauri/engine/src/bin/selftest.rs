//! PixelMaster engine self-test — functional assertions on the GPU grading pipeline.
//!
//! Each case renders known input pixels through the real pipeline and asserts
//! channel-level relationships (direction, range, neutrality). This is the
//! regression net for color semantics (WB/HSL/tone/levels/curve/vibrance).
//!
//! Usage: cargo run -p pm-engine --release --bin selftest

use anyhow::Result;
use pm_engine::{AdjustParams, Engine};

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
        engine.set_faces(&[]);
        engine.set_mask(1, 1, &[0, 0, 0, 0]);
        engine.set_body_mask(1, 1, &[0]);

        println!("== liquify warp locality ==");
        engine.set_anchors(&[]);
        // Horizontal gradient exposes unintended far-field movement: a global
        // IDW shifts the whole face box, while a local warp must leave far pixels unchanged.
        let (w, h) = (512u32, 512u32);
        let mut px = Vec::with_capacity((w * h * 8) as usize);
        for _y in 0..h {
            for x in 0..w {
                let v = x as f32 / (w - 1) as f32;
                for c in [v, v, v, 1.0] {
                    px.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &px);
        let mut face = [0.0f32; 32];
        face[0..4].copy_from_slice(&[0.0, 0.0, 1.0, 1.0]);
        engine.set_faces(&[face]);
        let baseline = engine.render_rgba(w, h, &d).unwrap();
        let mut anchors = [[0.0f32; 4]; 64];
        anchors[0] = [0.46, 0.5, 0.52, 0.5];
        engine.set_anchors(&[anchors]);
        let f = engine.render_rgba(w, h, &d).unwrap();
        let at = |frame: &pm_engine::Frame, x: u32| frame.rgba[((256 * w + x) * 4) as usize];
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

        // Masks live in source-image coordinates and must follow the same
        // inverse warp as pixels. The source stripe lands at the target anchor.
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
        engine.set_mask(1, 1, &[0, 0, 0, 0]);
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
