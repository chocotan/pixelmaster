//! Isolated signed eye controls and L/R edits on the real preview path.
use crate::qa;

use anyhow::{ensure, Result};
use image::{Rgba, RgbaImage};
use pm_engine::presets::{EditPreset, PresetGroups};
use pm_sdk::{ExportOptions, Recipe};
use serde_json::json;
use std::path::Path;

const EDGE: u32 = 1500;
const FEATURES: [(&str, &str); 10] = [
    ("eyeSize", "整体大小"),
    ("pupilSize", "眼瞳大小"),
    ("eyeHeight", "眼高"),
    ("eyeWidth", "眼宽"),
    ("eyeDist", "眼距"),
    ("eyePos", "眼位"),
    ("eyeCornerIn", "内眼角"),
    ("eyeCornerOut", "外眼角"),
    ("eyeLidDown", "眼睑下至"),
    ("eyeTilt", "眼部倾斜"),
];

// Hand-checked eye windows, including the outermost lash on both sides.
// Separate inactive-eye interiors from the narrow strip over the nose bridge.
struct Scene {
    name: &'static str,
    eyes: [[u32; 2]; 2],
    half_width: u32,
}

impl Scene {
    fn measure(&self, base: &RgbaImage, on: &RgbaImage) -> Result<([usize; 2], usize)> {
        ensure!(base.dimensions() == on.dimensions(), "preview changed size");
        let mut changed = [0; 2];
        let mut spill = 0;
        for (x, y, p) in base.enumerate_pixels() {
            let q = on.get_pixel(x, y);
            if (0..3).all(|ch| p[ch].abs_diff(q[ch]) < 3) {
                continue;
            }
            let mut local = false;
            for (i, &[cx, cy]) in self.eyes.iter().enumerate() {
                let (dx, dy) = (x.abs_diff(cx), y.abs_diff(cy));
                if dx <= self.half_width && dy <= self.half_width / 2 {
                    changed[i] += 1;
                }
                // Exclude the complete eye warp footprint from the protection check.
                local |= dx <= 2 * self.half_width && dy <= 2 * self.half_width;
            }
            spill += usize::from(!local);
        }
        Ok((changed, spill))
    }

    fn tile(&self, out: &Path, id: &str, base: &RgbaImage, on: &RgbaImage) -> Result<()> {
        let x0 = self.eyes[0][0] - 2 * self.half_width;
        let y0 = self.eyes[0][1].min(self.eyes[1][1]) - 2 * self.half_width;
        let w = self.eyes[1][0] - self.eyes[0][0] + 4 * self.half_width;
        let h = 4 * self.half_width + self.eyes[1][1].abs_diff(self.eyes[0][1]);
        RgbaImage::from_fn(3 * w, h, |x, y| {
            let a = base.get_pixel(x0 + x % w, y0 + y);
            let b = on.get_pixel(x0 + x % w, y0 + y);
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
        Ok(())
    }

    fn eyewear(&self, out: &Path) -> Result<()> {
        // Upper arcs of both thin wire rims on a face with prominent eye makeup.
        let samples = [
            [434, 553],
            [445, 552],
            [459, 553],
            [465, 555],
            [547, 538],
            [554, 533],
            [564, 528],
            [572, 525],
            [580, 524],
            [593, 525],
            [602, 528],
        ];
        let mut session = qa::session(&qa::photo(&format!("{}.jpg", self.name))?)?;
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        ensure!(
            base.dimensions() == (1000, 1500),
            "invalid eyewear reference dimensions"
        );
        for (key, label) in FEATURES {
            let id = format!("{}.{key}.rim", self.name);
            let mut recipe = Recipe::default();
            recipe.params = serde_json::from_value(json!({(key):100}))?;
            let on = qa::preview(&mut session, &recipe, EDGE)?;
            let mut peak = 0;
            for [x, y] in samples {
                for j in y - 1..=y + 1 {
                    for i in x - 1..=x + 1 {
                        for ch in 0..3 {
                            peak =
                                peak.max(base.get_pixel(i, j)[ch].abs_diff(on.get_pixel(i, j)[ch]));
                        }
                    }
                }
            }
            self.tile(out, &id, &base, &on)?;
            qa::record(
                out,
                &id,
                &format!("{label}保护镜框"),
                peak <= 1,
                json!({"rim_peak":peak,"samples":samples,"board":format!("{id}.png"),"difference_gain":8}),
            )?;
        }
        Ok(())
    }

    fn render(&self, out: &Path, full: bool) -> Result<()> {
        let mut session = qa::session(&qa::photo(&format!("{}.jpg", self.name))?)?;
        let gpu = session.probe_backend()?;
        eprintln!(
            "eyeshape renderer={} device={}",
            gpu.backend, gpu.device_name
        );
        let base = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        for (key, label) in FEATURES {
            if !full && !["pupilSize", "eyeHeight", "eyeWidth"].contains(&key) {
                continue;
            }
            let mut modes = vec![("", -100.), ("", 100.)];
            if full {
                modes.extend([("Left", 100.), ("Right", 100.)]);
                if ["pupilSize", "eyeHeight", "eyeWidth"].contains(&key) {
                    modes.extend([("", 20.), ("", 50.)]);
                }
                if key == "pupilSize" {
                    modes.push(("", 0.2));
                }
            }
            let mut negative = None;
            for (side, amount) in modes {
                let param = format!("{key}{side}");
                let id = format!("{}.{param}.{amount}", self.name);
                let mut params = json!({(param):amount});
                if !side.is_empty() && key == "eyeDist" {
                    params["reshapeSidesVersion"] = json!(1);
                }
                let mut recipe = Recipe::default();
                recipe.params = serde_json::from_value(params)?;
                let on = qa::preview(&mut session, &recipe, EDGE)?;
                let (changed, spill) = self.measure(&base, &on)?;
                self.tile(out, &id, &base, &on)?;
                let active = [side != "Right", side != "Left"];
                let distinct = amount != 100. || !side.is_empty() || negative.as_ref() != Some(&on);
                let response = (0..2).all(|i| {
                    if active[i] {
                        changed[i] >= 4
                    } else {
                        changed[i] == 0
                    }
                });
                qa::record(
                    out,
                    &id,
                    label,
                    response && distinct && spill == 0,
                    json!({"eyes":self.eyes,"active":active,"changed_ge3":changed,"spill_ge3":spill,
                        "distinct_poles":distinct,"amount":amount,"board":format!("{id}.png"),"difference_gain":8}),
                )?;
                if amount < 0. {
                    negative = Some(on);
                }
            }
        }
        let reset = qa::preview(&mut session, &Recipe::default(), EDGE)?;
        qa::record(
            out,
            &format!("{}.reset", self.name),
            "归零后恢复原图",
            base == reset,
            json!({"preview":base.dimensions()}),
        )?;
        if full {
            let mut combo = Recipe::default();
            let p = &mut combo.params;
            p.eye_size = 30.;
            p.eye_height = 60.;
            p.eye_width = 40.;
            p.eye_tilt = 55.;
            p.eye_pos = 60.;
            p.eye_dist = 50.;
            p.pupil_size = 50.;
            p.eye_corner_in_left = 40.;
            p.eye_corner_in_right = -35.;
            p.eye_corner_out = 50.;
            p.eye_lid_down = 55.;
            let (width, height) =
                image::image_dimensions(qa::photo(&format!("{}.jpg", self.name))?)?;
            let edge = width.max(height);
            let original = qa::preview(&mut session, &Recipe::default(), edge)?;
            let preview = qa::preview(&mut session, &combo, edge)?;
            let file = out.join("DSC01881-mixed.png");
            session.export(
                &combo,
                ExportOptions {
                    path: file.clone(),
                    format: "png".into(),
                    include_metadata: false,
                    ..Default::default()
                },
            )?;
            let exported = image::open(file)?.into_rgba8();
            let mismatch = preview
                .pixels()
                .zip(exported.pixels())
                .filter(|(a, b)| a != b)
                .count();
            let effect = original
                .pixels()
                .zip(preview.pixels())
                .filter(|(a, b)| a != b)
                .count();
            qa::record(
                out,
                "DSC01881.mixed",
                "十项联动含左右分调，原尺寸预览与 PNG 导出一致",
                effect > 0 && preview.dimensions() == (width, height) && preview == exported,
                json!({"changed":effect,"mismatch":mismatch,"export":exported.dimensions(),"preview":preview.dimensions()}),
            )?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires local models and wgpu"]
fn eyeshape() -> Result<()> {
    qa::run("eyeshape", |out| {
        let base = Recipe::default();
        let mut p = base.params;
        p.pupil_size = -80.;
        p.pupil_size_left = -60.;
        p.pupil_size_right = -100.;
        let preset = EditPreset::capture_modular(
            "Eyes".into(),
            None,
            p,
            base.curves.clone(),
            PresetGroups::RESHAPE,
        )?;
        for amount in [0., 50., 100., 150.] {
            let (p, _) = preset.apply_with_strength(base.params, &base.curves, false, amount)?;
            let actual = [p.pupil_size, p.pupil_size_left, p.pupil_size_right];
            let expected = [-80., -60., -100.].map(|value| (value * amount / 100_f32).max(-100.));
            qa::record(
                out,
                &format!("pupil.preset.{amount}"),
                "瞳孔负档与左右分调随预设强度变化",
                actual == expected,
                json!({"actual":actual,"expected":expected}),
            )?;
        }
        Scene {
            name: "DSC01881",
            eyes: [[438, 389], [559, 396]],
            half_width: 40,
        }
        .render(out, true)?;
        Scene {
            name: "DSC00393",
            eyes: [[778, 388], [932, 391]],
            half_width: 48,
        }
        .render(out, false)?;
        Scene {
            name: "DSC06729",
            eyes: [[460, 578], [572, 564]],
            half_width: 42,
        }
        .eyewear(out)
    })
}
