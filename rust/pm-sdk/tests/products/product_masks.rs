//! Exercise the desktop custom:N mask document and the matching local exposure row.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_render_contract::{
    CustomMaskColorSpace, CustomMaskComponent as Component, CustomMaskDocument as Document,
    CustomMaskGeometry as Shape, CustomMaskOperation as Op, CustomMaskSlot as Slot,
    CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_AI_RECORDS, LOCAL_ADJUSTMENT_VALUE_COUNT,
};
use pm_sdk::{ExportOptions, Recipe, SdkConfig, Session};
use serde_json::json;
use std::path::Path;

const WIDTH: u32 = 384;
const HEIGHT: u32 = 256;

// Separate flat patches give unambiguous sRGB samples and independent protected regions.
fn chart(path: &Path) -> Result<()> {
    RgbImage::from_fn(WIDTH, HEIGHT, |x, _| {
        Rgb(match x / 48 {
            6 => [188, 64, 64],
            7 => [64, 64, 188],
            i => [[42, 96, 128, 178, 218, 250][i as usize]; 3],
        })
    })
    .save(path)?;
    Ok(())
}

fn mask(geometry: Shape) -> Slot {
    let mut slot = Slot::default();
    append(&mut slot, Op::Add, geometry);
    slot
}

fn append(slot: &mut Slot, operation: Op, geometry: Shape) {
    slot.components.push(Component {
        operation,
        geometry,
    });
    slot.refresh_semantic_intact();
}

fn brush(feather: f32, density: f32) -> Shape {
    Shape::Brush {
        points: vec![[0.25, 0.25], [0.50, 0.25], [0.50, 0.75]],
        radius: 0.09375, // 24 px on the shorter edge
        feather,
        density,
    }
}

fn linear(feather: f32) -> Shape {
    Shape::Linear {
        start: [0.25, 0.5],
        end: [0.75, 0.5],
        feather,
        density: 1.,
    }
}

fn radial(cx: f32) -> Shape {
    Shape::Radial {
        center: [cx, 0.5],
        radii: [0.25, 0.125],
        feather: 0.,
        density: 1.,
    }
}

fn exposure(recipe: &mut Recipe, slot: usize, ev: f32) {
    recipe.params.lt_adjustment_bank
        [(LOCAL_ADJUSTMENT_AI_RECORDS + slot) * LOCAL_ADJUSTMENT_VALUE_COUNT] = ev;
}

fn apply(session: &Session, doc: &Document, recipe: &Recipe) -> Result<String> {
    let json = serde_json::to_string(doc)?;
    let crop = serde_json::to_string(&recipe.params.crop)?;
    ensure!(
        session.apply_custom_masks(&json, Some(&crop))?,
        "mask rejected"
    );
    Ok(json)
}

fn save_delta(out: &Path, id: &str, base: &RgbaImage, on: &RgbaImage) -> Result<()> {
    ensure!(base.dimensions() == on.dimensions(), "preview size changed");
    on.save(out.join(format!("{id}.png")))?;
    RgbImage::from_fn(on.width(), on.height(), |x, y| {
        let a = base.get_pixel(x, y);
        let b = on.get_pixel(x, y);
        Rgb(std::array::from_fn(|c| {
            a[c].abs_diff(b[c]).saturating_mul(4)
        }))
    })
    .save(out.join(format!("{id}-diff4.png")))?;
    Ok(())
}

// Check hand-picked coordinates independently of the SDK's own overlay. The desktop
// shows full coverage at alpha 140. Each probe averages an 8x8 patch at its centre.
struct Canvas<'a> {
    session: &'a mut Session,
    out: &'a Path,
    base: RgbaImage,
    recipe: Recipe,
}

impl Canvas<'_> {
    fn check(
        &mut self,
        id: &str,
        label: &str,
        slot: Slot,
        probes: &[(u32, u32, u8)],
    ) -> Result<RgbaImage> {
        let mut doc = Document::default();
        doc.slots[0] = slot;
        let json = apply(self.session, &doc, &self.recipe)?;
        // Render before requesting a diagnostic overlay so its rasterization cannot hide stale pixels.
        let on = qa::preview(self.session, &self.recipe, WIDTH)?;
        save_delta(self.out, id, &self.base, &on)?;
        let frame = self.session.custom_mask_overlay_for_params(
            &json,
            0,
            &self.recipe.params,
            Some(&self.out.join("chart.png")),
        )?;
        let present = frame.is_some();
        let overlay = if let Some(frame) = frame {
            RgbaImage::from_raw(frame.width, frame.height, frame.rgba).context("invalid overlay")?
        } else {
            RgbaImage::new(WIDTH, HEIGHT)
        };
        ensure!(overlay.dimensions() == (WIDTH, HEIGHT), "overlay extent");
        overlay.save(self.out.join(format!("{id}-overlay.png")))?;
        let mut evidence = vec![];
        let mut ok = present;
        for &(cx, cy, expected) in probes {
            let mut alpha = 0u32;
            let mut drop = 0i32;
            let mut peak = 0u8;
            for y in cy - 4..cy + 4 {
                for x in cx - 4..cx + 4 {
                    alpha += u32::from(overlay[(x, y)][3]);
                    for c in 0..3 {
                        let a = self.base[(x, y)][c];
                        let b = on[(x, y)][c];
                        drop += i32::from(a) - i32::from(b);
                        peak = peak.max(a.abs_diff(b));
                    }
                }
            }
            let mean_alpha = alpha as f64 / 64.;
            let mean_drop = drop as f64 / 192.;
            ok &= (mean_alpha - f64::from(expected)).abs() <= 4.
                && if expected == 0 {
                    peak <= 1
                } else {
                    mean_drop > f64::from(expected) * 0.04
                };
            evidence.push(json!({"xy":[cx,cy], "expected_alpha":expected, "alpha":mean_alpha, "drop":mean_drop, "max_abs":peak}));
        }
        let mut protected = 0;
        let mut outside_peak = 0;
        let mut changed = 0;
        for ((a, b), alpha) in self.base.pixels().zip(on.pixels()).zip(overlay.pixels()) {
            ok &= a[3] == b[3];
            let peak = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
            changed += usize::from(peak > 2);
            if alpha[3] == 0 {
                protected += 1;
                outside_peak = outside_peak.max(peak);
            }
        }
        qa::record(
            self.out,
            id,
            label,
            ok && changed >= 64 && outside_peak <= 2,
            json!({"probes":evidence,"overlay":present,"changed":changed,"protected":protected,"outside_peak":outside_peak}),
        )?;
        Ok(on)
    }

    fn restore(&mut self, id: &str, label: &str, slot: Slot) -> Result<()> {
        let mut doc = Document::default();
        doc.slots[0] = slot;
        let json = apply(self.session, &doc, &self.recipe)?;
        let restored = qa::preview(self.session, &self.recipe, WIDTH)?;
        let absent = self
            .session
            .custom_mask_overlay_for_params(&json, 0, &self.recipe.params, None)?
            .is_none();
        let exact = self.base == restored;
        if !exact {
            save_delta(self.out, id, &self.base, &restored)?;
        }
        qa::record(
            self.out,
            id,
            label,
            exact && absent,
            json!({"exact_rgba":exact,"overlay_absent":absent}),
        )
    }
}

#[test]
#[ignore = "requires wgpu"]
fn masks() -> Result<()> {
    qa::run("masks", |out| {
        let path = out.join("chart.png");
        chart(&path)?;
        let mut session = Session::new(SdkConfig::default())?;
        session.open(&path)?;
        let base = qa::preview(&mut session, &Recipe::default(), WIDTH)?;
        ensure!(base.dimensions() == (WIDTH, HEIGHT));
        base.save(out.join("base.png"))?;
        let mut recipe = Recipe::default();
        exposure(&mut recipe, 0, -1.);
        let mut c = Canvas {
            session: &mut session,
            out,
            base,
            recipe,
        };

        let brush_probes = [
            (96, 64, 140),
            (144, 64, 140),
            (192, 144, 140),
            (144, 128, 0),
            (96, 96, 0),
            (226, 184, 0),
        ];
        let painted = c.check(
            "brush",
            "画笔连续笔迹与短边半径",
            mask(brush(0., 1.)),
            &brush_probes,
        )?;
        c.check(
            "brush_feather",
            "画笔羽化",
            mask(brush(0.5, 1.)),
            &[(144, 64, 140), (144, 82, 70), (144, 94, 0)],
        )?;
        let half = c.check(
            "brush_density",
            "画笔密度",
            mask(brush(0., 0.5)),
            &[(144, 64, 70), (192, 145, 70), (144, 128, 0)],
        )?;
        let stroke = mask(brush(0., 1.));
        let scaled = c.check(
            "amount",
            "图层不透明度",
            Slot {
                amount: 0.5,
                ..stroke.clone()
            },
            &[(144, 64, 70), (144, 128, 0)],
        )?;
        qa::record(
            out,
            "strength",
            "半密度与半不透明度的实际衰减",
            half == scaled
                && painted[(144, 64)][0] < half[(144, 64)][0]
                && half[(144, 64)][0] < c.base[(144, 64)][0],
            json!({"base":c.base[(144,64)][0],"half":half[(144,64)][0],"full":painted[(144,64)][0],"equivalent":half==scaled}),
        )?;
        c.restore(
            "hide",
            "隐藏图层恢复原图",
            Slot {
                visible: false,
                ..stroke.clone()
            },
        )?;
        let restored = c.check("show", "重新显示图层", stroke.clone(), &brush_probes)?;
        qa::record(
            out,
            "show_exact",
            "隐藏后重显无漂移",
            painted == restored,
            json!({"exact_rgba":painted==restored}),
        )?;
        c.restore(
            "amount_zero",
            "不透明度归零",
            Slot {
                amount: 0.,
                ..stroke.clone()
            },
        )?;

        c.check(
            "linear",
            "线性渐变起点、过渡与终点",
            mask(linear(1.)),
            &[
                (72, 128, 140),
                (144, 128, 118),
                (192, 128, 70),
                (240, 128, 22),
                (312, 128, 0),
            ],
        )?;
        let ellipse = mask(radial(0.375));
        let ellipse_probes = [
            (144, 128, 140),
            (72, 128, 140),
            (224, 128, 140),
            (144, 72, 0),
            (270, 128, 0),
        ];
        c.check("radial", "径向椭圆长短轴", ellipse.clone(), &ellipse_probes)?;
        c.check(
            "rotation",
            "径向椭圆顺时针旋转",
            mask(Shape::RotatedRadial {
                center: [0.375, 0.5],
                radii: [0.25, 0.125],
                angle: std::f32::consts::FRAC_PI_4,
                feather: 0.,
                density: 1.,
            }),
            &[
                (144, 128, 140),
                (196, 180, 140),
                (92, 76, 140),
                (196, 76, 0),
                (92, 180, 0),
                (224, 128, 0),
            ],
        )?;
        c.check(
            "invert",
            "整层反相",
            Slot {
                invert: true,
                ..ellipse.clone()
            },
            &[(144, 128, 0), (72, 128, 0), (144, 72, 140), (272, 128, 140)],
        )?;
        let mut inverted = ellipse.clone();
        append(&mut inverted, Op::Add, Shape::InvertPrevious);
        append(&mut inverted, Op::Subtract, brush(0., 1.));
        c.check(
            "invert_erase",
            "反相后擦除",
            inverted,
            &[(144, 128, 0), (144, 64, 0), (144, 32, 140), (312, 128, 140)],
        )?;

        let mut composite = ellipse;
        append(&mut composite, Op::Add, brush(0., 1.));
        c.check(
            "add",
            "画笔叠加径向范围",
            composite.clone(),
            &[
                (144, 64, 140),
                (72, 128, 140),
                (192, 128, 140),
                (312, 128, 0),
            ],
        )?;
        append(
            &mut composite,
            Op::Subtract,
            Shape::Brush {
                points: vec![[0.375, 0.5]],
                radius: 0.0625,
                feather: 0.,
                density: 1.,
            },
        );
        c.check(
            "subtract",
            "单点擦除保留两侧",
            composite.clone(),
            &[
                (144, 64, 140),
                (72, 128, 140),
                (144, 128, 0),
                (192, 128, 140),
                (312, 128, 0),
            ],
        )?;
        append(&mut composite, Op::Intersect, linear(0.));
        let on = c.check(
            "intersect",
            "复合范围与线性半平面取交集",
            composite,
            &[
                (144, 64, 140),
                (72, 128, 140),
                (144, 128, 0),
                (208, 128, 0),
                (312, 128, 0),
            ],
        )?;
        let region = c
            .session
            .render_region(&c.recipe, 52, 48, 180, 130, false)?;
        let crop = image::imageops::crop_imm(&on, 52, 48, 180, 130).to_image();
        qa::record(
            out,
            "region",
            "复合蒙版与原尺寸区域一致",
            region.rgba == *crop.as_raw() && (region.width, region.height) == crop.dimensions(),
            json!({"extent":[region.width,region.height],"exact_rgba":region.rgba==*crop.as_raw()}),
        )?;
        let export = out.join("intersect-export.png");
        c.session.export(
            &c.recipe,
            ExportOptions {
                path: export.clone(),
                format: "png".into(),
                ..Default::default()
            },
        )?;
        let decoded = image::open(export)?.to_rgba8();
        qa::record(
            out,
            "export",
            "复合蒙版无损导出与预览一致",
            decoded == on,
            json!({"exact_rgba":decoded==on}),
        )?;

        let sample = c
            .session
            .pick_custom_mask_sample(312. / 384., 0.5, &c.recipe.params)?;
        let [r, g, b, luma] = sample;
        qa::record(
            out,
            "picker",
            "取样返回原始线性 RGB 与亮度",
            (r - 0.503).abs() < 0.002
                && (g - 0.0513).abs() < 0.002
                && (b - 0.0513).abs() < 0.002
                && (luma - 0.1473).abs() < 0.002,
            json!({"srgb":[188,64,64],"linear_rgb_luma":sample}),
        )?;
        let color = mask(Shape::ColorRange {
            color_space: CustomMaskColorSpace::LinearSrgb,
            rgb: [r, g, b],
            tolerance: 0.03,
            feather: 0.,
            density: 1.,
        });
        c.check(
            "color",
            "颜色范围仅命中取样色",
            color.clone(),
            &[(312, 128, 140), (360, 128, 0), (120, 128, 0), (72, 128, 0)],
        )?;
        let after = c
            .session
            .pick_custom_mask_sample(312. / 384., 0.5, &c.recipe.params)?;
        qa::record(
            out,
            "picker_immutable",
            "局部调整不污染再次取样",
            sample == after,
            json!({"before":sample,"after":after}),
        )?;
        for (id, label, lower, upper, feather, alpha) in [
            (
                "luminance",
                "自定义亮度上下界",
                0.19,
                0.24,
                0.,
                [0, 0, 140, 0, 0, 0],
            ),
            (
                "shadows",
                "暗部区域预设",
                0.,
                0.32,
                0.35,
                [140, 140, 140, 99, 0, 0],
            ),
            (
                "midtones",
                "中灰区域预设",
                0.25,
                0.72,
                0.35,
                [40, 95, 136, 140, 140, 35],
            ),
            (
                "highlights",
                "亮部区域预设",
                0.65,
                1.,
                0.35,
                [0, 0, 0, 52, 140, 140],
            ),
        ] {
            let probes = alpha
                .into_iter()
                .enumerate()
                .map(|(i, a)| (24 + i as u32 * 48, 128, a))
                .collect::<Vec<_>>();
            c.check(
                id,
                label,
                mask(Shape::LuminanceRange {
                    lower,
                    upper,
                    feather,
                    density: 1.,
                }),
                &probes,
            )?;
        }
        c.restore("delete", "删除全部蒙版清除旧选区", Slot::default())?;

        // First and last slots carry opposite EV signs. Empty intermediate slots must stay neutral.
        let mut doc = Document::default();
        let last = CUSTOM_MASK_SLOTS - 1;
        doc.slots[0] = stroke;
        doc.slots[last] = color;
        exposure(&mut c.recipe, last, 1.);
        apply(c.session, &doc, &c.recipe)?;
        let both = qa::preview(c.session, &c.recipe, WIDTH)?;
        save_delta(out, "slots", &c.base, &both)?;
        let left = both[(144, 64)] == painted[(144, 64)];
        let right = i32::from(both[(312, 128)][1]) - i32::from(c.base[(312, 128)][1]);
        let outside = both[(264, 128)] == c.base[(264, 128)];
        qa::record(
            out,
            "slots",
            "首尾图层独立调节且无串色",
            left && right > 5 && outside,
            json!({"first_unchanged":left,"last_green_gain":right,"protected":outside,"last_index":last}),
        )?;
        c.restore("clear_slots", "删除多层后无缓存残留", Slot::default())?;
        Ok(())
    })
}
