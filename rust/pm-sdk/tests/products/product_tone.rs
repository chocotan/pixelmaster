//! Desktop Color / Tone / Detail / Effects. Full-size, model-free PNG through the
//! public Session, including the controls which only work under a parent slider.
use crate::qa;

use anyhow::{ensure, Context, Result};
use image::{Rgba, RgbaImage as Image};
use pm_sdk::{AdjustParams, ExportOptions, Recipe, Session};
use serde_json::json;
use std::path::Path;

const W: u32 = 768;
const H: u32 = 512;
const GRAYS: [u8; 10] = [0, 24, 48, 80, 112, 128, 176, 208, 244, 255];
const SIGNED: &[f32] = &[-80., -35., 0., 35., 80.];
const AMOUNT: &[f32] = &[0., 45., 90.];

fn chart() -> Image {
    // A gray wedge, neutral and chromatic noise, medium and fine bars, color
    // patches, and identical rising steps at the center and right edge.
    Image::from_fn(W, H, |x, y| {
        let rgb = match (x, y) {
            (0..48, 0..48) => [232; 3],
            (0..48, 464..) => [24; 3],
            (64..704, 64..128) => [GRAYS[(x / 64 - 1) as usize]; 3],
            (96..192, 160..352) => [mono_level(x, y); 3],
            (192..288, 160..352) => {
                let n = if ((x / 3 + y / 3) % 2) == 0 { 18 } else { -18 };
                [(128 + n) as u8, (128 - n / 4) as u8, (128 - n) as u8]
            }
            (336..432, 232..280) => [if x < 384 { 64 } else { 192 }; 3],
            (480..576, 160..352) => [if (x / 12) % 2 == 0 { 108 } else { 148 }; 3],
            (576..672, 160..352) => [if (x / 3) % 2 == 0 { 112 } else { 144 }; 3],
            (672.., 160..352) => [if x < 720 { 64 } else { 192 }; 3],
            (64..224, 384..448) => [90, 140, 180],
            (224..384, 384..448) => [180, 140, 90],
            (384..544, 384..448) => [28, 80, 225],
            (544..704, 384..448) => [246, 86, 35],
            _ => [128; 3],
        };
        let alpha = if y < 16 { (x / 3) as u8 } else { 255 };
        Rgba([rgb[0], rgb[1], rgb[2], alpha])
    })
}

fn mono_level(x: u32, y: u32) -> u8 {
    108 + ((x * 73 + y * 37 + x * y * 13) % 41) as u8
}

type Area = [u32; 4]; // x, y, width, height, excluding boundaries between patches
const FLAT: Area = [304, 166, 160, 48];
const COOL: Area = [96, 400, 96, 32];
const WARM: Area = [256, 400, 96, 32];
const MONO_NOISE: Area = [108, 176, 72, 160];
const COLOR_NOISE: Area = [204, 176, 72, 160];
const MEDIUM: Area = [492, 184, 72, 144];
const FINE: Area = [588, 184, 72, 144];
const CORNER: Area = [740, 480, 20, 20];
const LIGHT_CORNER: Area = [8, 20, 20, 20];
const DARK_CORNER: Area = [8, 472, 20, 20];
const EDGE: Area = [720, 240, 20, 32];
type Rgb = [f64; 3];

fn rgb(img: &Image, x: u32, y: u32) -> Rgb {
    let [r, g, b, _] = img.get_pixel(x, y).0;
    [r, g, b].map(f64::from)
}
fn luma([r, g, b]: Rgb) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}
fn chroma([r, g, b]: Rgb) -> f64 {
    r.max(g).max(b) - r.min(g).min(b)
}
fn mean(img: &Image, [x, y, w, h]: Area, sample: impl Fn(Rgb) -> f64) -> f64 {
    let mut sum = 0.;
    for yy in y..y + h {
        for xx in x..x + w {
            sum += sample(rgb(img, xx, yy));
        }
    }
    sum / (w * h) as f64
}
fn deviation(img: &Image, a: Area) -> f64 {
    let center = mean(img, a, luma);
    mean(img, a, |p| (luma(p) - center).powi(2)).sqrt()
}
fn grain_gradient(img: &Image) -> f64 {
    let [x, y, w, h] = FLAT;
    let mut sum = 0.;
    for yy in y..y + h {
        for xx in x..x + w {
            sum += (luma(rgb(img, xx, yy)) - luma(rgb(img, xx + 1, yy))).abs();
        }
    }
    sum / (w * h) as f64
}
fn wedge(img: &Image, index: u32) -> f64 {
    mean(img, [80 + index * 64, 80, 32, 32], luma)
}
fn gray_cast(img: &Image) -> f64 {
    (0..10)
        .map(|i| mean(img, [80 + i * 64, 80, 32, 32], chroma))
        .fold(0., f64::max)
}
fn flat_error(img: &Image) -> f64 {
    mean(img, FLAT, |p| (luma(p) - 128.).abs())
}
fn center_error(img: &Image) -> f64 {
    (366..402)
        .map(|x| {
            let expected = if x < 384 { 64. } else { 192. };
            rgb(img, x, 256)
                .into_iter()
                .map(|v| (v - expected).abs())
                .fold(0., f64::max)
        })
        .fold(0., f64::max)
}

type Probe = (&'static str, f64, fn(&Image) -> f64);
const NEUTRAL: Probe = ("灰阶最大色差", 1., gray_cast);
const UNIFORM: Probe = ("中灰平场平均绝对亮度误差", 1., flat_error);
const CENTER: Probe = ("中心边缘最大通道误差", 1., center_error);
const BLACK: Probe = ("纯黑亮度", 1., |i| wedge(i, 0));

struct Bench<'a> {
    out: &'a Path,
    session: Session,
    base: Image,
}

impl Bench<'_> {
    fn frame(&mut self, update: impl FnOnce(&mut AdjustParams)) -> Result<Image> {
        let mut recipe = Recipe::default();
        update(&mut recipe.params);
        let image = qa::preview(&mut self.session, &recipe, W)?;
        ensure!(image.dimensions() == (W, H), "unexpected preview size");
        Ok(image)
    }

    // One ascending physical signal per control. A minus sign means less noise,
    // haze or luminance is the desired response. All metrics precede display scaling.
    fn check(
        &mut self,
        id: &str,
        name: &str,
        levels: &[f32],
        set: impl Fn(&mut AdjustParams, f32),
        (signal, step, measure): Probe,
        (protection, tolerance, error): Probe,
    ) -> Result<()> {
        let mut values = Vec::new();
        let mut errors = Vec::new();
        let mut alpha_equal = true;
        // Two rows per control. Every column is a level (left to right).
        // The top is the result and the bottom is |result - neutral| ×8.
        let mut strip = Image::new(W / 4 * levels.len() as u32, H / 2);
        for (index, &level) in levels.iter().enumerate() {
            let img = self.frame(|p| set(p, level))?;
            values.push(measure(&img));
            errors.push(error(&img).abs());
            alpha_equal &= img.as_raw().iter().skip(3).step_by(4).eq(self
                .base
                .as_raw()
                .iter()
                .skip(3)
                .step_by(4));
            for y in 0..H / 4 {
                for x in 0..W / 4 {
                    let [a, b, c, _] = img.get_pixel(x * 4, y * 4).0;
                    let original = self.base.get_pixel(x * 4, y * 4).0;
                    let dx = x + index as u32 * (W / 4);
                    strip.put_pixel(dx, y, Rgba([a, b, c, 255]));
                    strip.put_pixel(
                        dx,
                        y + H / 4,
                        Rgba([
                            a.abs_diff(original[0]).saturating_mul(8),
                            b.abs_diff(original[1]).saturating_mul(8),
                            c.abs_diff(original[2]).saturating_mul(8),
                            255,
                        ]),
                    );
                }
            }
        }
        let file = format!("{id}.png");
        strip.save(self.out.join(&file))?;
        let ordered = values.windows(2).all(|w| w[1] - w[0] >= step);
        qa::record(
            self.out,
            id,
            name,
            ordered,
            json!({"levels": levels, "signal":signal, "values":values, "min_step":step, "strip":file}),
        )?;
        qa::record(
            self.out,
            &format!("{id}_protect"),
            &format!("{name}保护"),
            alpha_equal && errors.iter().all(|e| *e <= tolerance),
            json!({"levels":levels, "guard":protection, "errors":errors, "max_allowed":tolerance, "alpha_equal":alpha_equal}),
        )?;
        let reset = self.frame(|_| {})?;
        qa::record(
            self.out,
            &format!("{id}_reset"),
            &format!("{name}复位"),
            reset == self.base,
            json!({"rgba_exact":reset == self.base}),
        )
    }

    fn colors(&mut self) -> Result<()> {
        self.bypass(
            "ohno_neutral",
            "相对色温和色调归零后 Ohno 保持原图",
            |p| {
                p.wb_model_version = 1;
            },
        )?;
        for (version, t, g) in [
            (0, "temperature", "tint"),
            (1, "ohno_temperature", "ohno_tint"),
        ] {
            self.check(
                t,
                if version == 0 {
                    "色温"
                } else {
                    "Ohno 色温"
                },
                SIGNED,
                |p, v| {
                    p.wb_model_version = version;
                    p.temperature = v;
                },
                ("中灰红减蓝", 3., |i| mean(i, FLAT, |[r, _, b]| r - b)),
                BLACK,
            )?;
            self.check(
                g,
                if version == 0 {
                    "色调"
                } else {
                    "Ohno 色调"
                },
                SIGNED,
                |p, v| {
                    p.wb_model_version = version;
                    p.tint = v;
                },
                ("中灰品红减绿", 2., |i| {
                    mean(i, FLAT, |[r, g, b]| (r + b) / 2. - g)
                }),
                BLACK,
            )?;
        }
        let classic = self.frame(|p| p.temperature = 50.)?;
        let ohno = self.frame(|p| {
            p.temperature = 50.;
            p.wb_model_version = 1;
        })?;
        let gap = (mean(&ohno, FLAT, chroma) - mean(&classic, FLAT, chroma)).abs();
        qa::record(
            self.out,
            "wb_model_version",
            "白平衡算法切换",
            gap >= 2.,
            json!({"temperature":50,"chroma_gap":gap}),
        )?;
        self.check(
            "saturation",
            "饱和度",
            SIGNED,
            |p, v| p.saturation = v,
            ("冷色块色度", 4., |i| mean(i, COOL, chroma)),
            NEUTRAL,
        )?;
        self.check(
            "vibrance",
            "自然饱和度",
            SIGNED,
            |p, v| p.vibrance = v,
            ("冷色块色度", 2., |i| mean(i, COOL, chroma)),
            NEUTRAL,
        )?;
        let boosted = self.frame(|p| p.vibrance = 80.)?;
        let cool = mean(&boosted, COOL, chroma) - mean(&self.base, COOL, chroma);
        let warm = mean(&boosted, WARM, chroma) - mean(&self.base, WARM, chroma);
        qa::record(
            self.out,
            "vibrance_skin",
            "自然饱和度对等色度暖肤色的增幅较小",
            cool > warm + 2. && warm >= -1.,
            json!({"cool_gain":cool,"warm_gain":warm,"vibrance":80}),
        )
    }

    fn tone(&mut self) -> Result<()> {
        self.check(
            "exposure",
            "曝光",
            &[-1.5, -0.5, 0., 0.5, 1.5],
            |p, v| p.exposure = v,
            ("中灰亮度", 6., |i| wedge(i, 5)),
            NEUTRAL,
        )?;
        self.check(
            "brightness",
            "亮度",
            SIGNED,
            |p, v| p.brightness = v,
            ("中灰亮度", 10., |i| wedge(i, 5)),
            ("黑白端点误差", 1., |i| {
                wedge(i, 0) + 255. - wedge(i, 9)
            }),
        )?;
        self.check(
            "blacks",
            "黑色",
            SIGNED,
            |p, v| p.blacks = v,
            ("暗灰亮度", 1., |i| wedge(i, 2)),
            ("近白亮度变化", 3., |i| wedge(i, 8) - 244.),
        )?;
        self.check(
            "dehaze",
            "去雾",
            SIGNED,
            |p, v| p.dehaze = v,
            ("负中灰亮度", 3., |i| -wedge(i, 5)),
            // Dehaze works around the airlight level, so guard against
            // near-white moving as much as the midtones (global darkening).
            ("近白与中灰亮度变化比", 0.15, |i| {
                (wedge(i, 8) - 244.) / (wedge(i, 5) - 128.).abs().max(1.)
            }),
        )?;
        for hdr in [false, true] {
            self.check(
                if hdr { "sdr_contrast" } else { "contrast" },
                if hdr { "SDR 对比度" } else { "对比度" },
                SIGNED,
                |p, v| {
                    p.hdr_enabled = hdr;
                    if hdr {
                        p.sdr_contrast = v
                    } else {
                        p.contrast = v
                    }
                },
                ("亮灰与暗灰亮度差", 5., |i| {
                    wedge(i, 6) - wedge(i, 2)
                }),
                NEUTRAL,
            )?;
            self.check(
                if hdr { "sdr_highlights" } else { "highlights" },
                if hdr { "SDR 高光" } else { "高光" },
                SIGNED,
                |p, v| {
                    p.hdr_enabled = hdr;
                    if hdr {
                        p.sdr_highlights = v
                    } else {
                        p.highlights = v
                    }
                },
                ("亮灰亮度", 3., |i| wedge(i, 6)),
                ("暗灰亮度变化", 4., |i| wedge(i, 2) - 48.),
            )?;
            self.check(
                if hdr { "sdr_shadows" } else { "shadows" },
                if hdr { "SDR 阴影" } else { "阴影" },
                SIGNED,
                |p, v| {
                    p.hdr_enabled = hdr;
                    if hdr {
                        p.sdr_shadows = v
                    } else {
                        p.shadows = v
                    }
                },
                ("暗灰亮度", 1., |i| wedge(i, 2)),
                ("亮灰亮度变化", 5., |i| wedge(i, 7) - 208.),
            )?;
            self.check(
                if hdr { "sdr_whites" } else { "whites" },
                if hdr { "SDR 白色" } else { "白色" },
                SIGNED,
                |p, v| {
                    p.hdr_enabled = hdr;
                    if hdr {
                        p.sdr_whites = v
                    } else {
                        p.whites = v
                    }
                },
                ("亮灰亮度", 2., |i| wedge(i, 6)),
                ("近黑亮度变化", 4., |i| wedge(i, 1) - 24.),
            )?;
            self.check(
                if hdr { "sdr_clarity" } else { "clarity" },
                if hdr { "SDR 清晰度" } else { "清晰度" },
                SIGNED,
                |p, v| {
                    p.hdr_enabled = hdr;
                    if hdr {
                        p.sdr_clarity = v
                    } else {
                        p.clarity = v
                    }
                },
                ("中频条纹亮度标准差", 0.5, |i| deviation(i, MEDIUM)),
                UNIFORM,
            )?;
        }
        self.check(
            "sdr_brightness",
            "SDR 亮度",
            SIGNED,
            |p, v| {
                p.hdr_enabled = true;
                p.sdr_brightness = v;
            },
            ("中灰亮度", 4., |i| wedge(i, 5)),
            NEUTRAL,
        )?;
        let mapped = self.frame(|p| p.tone_mapping_mode = 1)?;
        let grays: Vec<_> = (0..10).map(|k| wedge(&mapped, k)).collect();
        qa::record(
            self.out,
            "tone_mapping_mode",
            "ALDRT 映射保留灰阶并压缩高光",
            grays.windows(2).all(|w| w[1] > w[0]) && grays[9] < 253. && gray_cast(&mapped) <= 2.,
            json!({"input":GRAYS,"output":grays,"cast":gray_cast(&mapped)}),
        )
    }

    fn detail(&mut self) -> Result<()> {
        self.check(
            "texture",
            "纹理",
            SIGNED,
            |p, v| p.texture = v,
            ("细条纹明暗差", 1., |i| {
                let mut sum = 0.;
                for x in (588..660).step_by(6) {
                    sum += luma(rgb(i, x + 3, 248)) - luma(rgb(i, x, 248));
                }
                sum / 12.
            }),
            UNIFORM,
        )?;
        self.check(
            "sharpen",
            "锐化数量",
            &[0., 70., 150.],
            |p, v| p.sharpen = v,
            ("细条纹亮度标准差", 1., |i| deviation(i, FINE)),
            UNIFORM,
        )?;
        self.check(
            "sharpen_radius",
            "锐化半径",
            &[0.5, 1.5, 3.],
            |p, v| {
                p.sharpen = 120.;
                p.sharpen_radius = v;
            },
            ("中频条纹亮度标准差", 0.25, |i| {
                deviation(i, MEDIUM)
            }),
            UNIFORM,
        )?;
        self.check(
            "sharpen_detail",
            "锐化细节",
            AMOUNT,
            |p, v| {
                p.sharpen = 120.;
                p.sharpen_detail = v;
            },
            ("细条纹亮度标准差", 0.25, |i| deviation(i, FINE)),
            UNIFORM,
        )?;
        self.check(
            "sharpen_masking",
            "锐化蒙版",
            AMOUNT,
            |p, v| {
                p.sharpen = 120.;
                p.sharpen_masking = v;
            },
            ("负弱纹理亮度标准差", 0.25, |i| {
                -deviation(i, MONO_NOISE)
            }),
            UNIFORM,
        )?;
        // A 1px filter should protect the white patch's high-gradient outer
        // corners, and never reach into the plateaus beyond a medium step.
        let edge_guard: Probe = ("白块外角与台阶两侧平台最大误差", 2., |i| {
            (255. - luma(rgb(i, 703, 127)))
                .abs()
                .max((luma(rgb(i, 721, 256)) - 192.).abs())
                .max((luma(rgb(i, 718, 256)) - 64.).abs())
        });
        self.check(
            "noise_reduction",
            "祛亮度噪点",
            AMOUNT,
            |p, v| p.noise_reduction = v,
            ("负灰噪标准差", 0.4, |i| -deviation(i, MONO_NOISE)),
            edge_guard,
        )?;
        self.check(
            "noise_reduction_detail",
            "亮度细节",
            AMOUNT,
            |p, v| {
                p.noise_reduction = 90.;
                p.noise_reduction_detail = v;
            },
            ("保留灰噪细节标准差", 0.1, |i| {
                deviation(i, MONO_NOISE)
            }),
            edge_guard,
        )?;
        self.check(
            "noise_reduction_contrast",
            "亮度对比",
            AMOUNT,
            |p, v| {
                p.noise_reduction = 90.;
                p.noise_reduction_contrast = v;
            },
            ("保留灰噪细节标准差", 0.1, |i| {
                deviation(i, MONO_NOISE)
            }),
            edge_guard,
        )?;
        let chroma_guard: Probe = ("灰噪最大单像素亮度变化", 1., |i| {
            let [x, y, w, h] = MONO_NOISE;
            let mut max_error: f64 = 0.;
            for yy in y..y + h {
                for xx in x..x + w {
                    let expected = f64::from(mono_level(xx, yy));
                    max_error = max_error.max((luma(rgb(i, xx, yy)) - expected).abs());
                }
            }
            max_error
        });
        self.check(
            "color_noise",
            "祛颜色噪点",
            AMOUNT,
            |p, v| p.color_noise = v,
            ("负彩噪色度", 1., |i| -mean(i, COLOR_NOISE, chroma)),
            chroma_guard,
        )?;
        self.check(
            "color_noise_detail",
            "颜色细节",
            AMOUNT,
            |p, v| {
                p.color_noise = 75.;
                p.color_noise_detail = v;
            },
            ("保留彩噪色度", 0.2, |i| mean(i, COLOR_NOISE, chroma)),
            chroma_guard,
        )?;
        self.check(
            "color_noise_smoothness",
            "颜色平滑",
            AMOUNT,
            |p, v| {
                p.color_noise = 65.;
                p.color_noise_smoothness = v;
            },
            ("负彩噪色度", 0.2, |i| -mean(i, COLOR_NOISE, chroma)),
            chroma_guard,
        )
    }

    fn effects(&mut self) -> Result<()> {
        self.check(
            "vignette",
            "暗角大小",
            SIGNED,
            |p, v| p.vignette = v,
            ("右下角亮度", 3., |i| mean(i, CORNER, luma)),
            CENTER,
        )?;
        self.check(
            "vignette_roundness",
            "暗角圆度",
            SIGNED,
            |p, v| {
                p.vignette = -80.;
                p.vignette_roundness = v;
            },
            ("负长轴边缘亮度", 1., |i| {
                -mean(i, [30, 226, 32, 60], luma)
            }),
            CENTER,
        )?;
        self.check(
            "vignette_feather",
            "暗角羽化",
            AMOUNT,
            |p, v| {
                p.vignette = -80.;
                p.vignette_feather = v;
            },
            ("负过渡带内侧亮度", 1., |i| {
                -mean(i, [54, 226, 32, 60], luma)
            }),
            CENTER,
        )?;
        self.check(
            "vignette_mid",
            "暗角中点",
            AMOUNT,
            |p, v| {
                p.vignette = -80.;
                p.vignette_mid = v;
            },
            ("长轴边缘亮度", 1., |i| {
                mean(i, [30, 226, 32, 60], luma)
            }),
            CENTER,
        )?;
        self.check(
            "vignette_highlights",
            "暗角高光对比度",
            AMOUNT,
            |p, v| {
                p.vignette = -80.;
                p.vignette_highlights = v;
            },
            ("高光角亮度", 5., |i| mean(i, LIGHT_CORNER, luma)),
            CENTER,
        )?;
        let mut styles = Vec::new();
        for style in [0., 1., 2.] {
            let frame = self.frame(|p| {
                p.vignette = 90.;
                p.vignette_style = style;
            })?;
            styles.push([
                mean(&frame, CORNER, luma),
                mean(&frame, DARK_CORNER, luma),
                center_error(&frame),
            ]);
        }
        let distinct = (0..3).all(|i| {
            (0..i).all(|j| {
                (styles[i][0] - styles[j][0])
                    .abs()
                    .max((styles[i][1] - styles[j][1]).abs())
                    >= 2.
            })
        });
        qa::record(
            self.out,
            "vignette_style",
            "三种暗角样式单独提亮边角并保护中心",
            distinct
                && styles
                    .iter()
                    .all(|s| s[0] > 132. && s[1] > 28. && s[2] <= 1.),
            json!({"columns":["corner","dark_corner","center_error"],"styles":styles}),
        )?;

        for version in [0, 1] {
            self.check(
                if version == 0 {
                    "grain_amount"
                } else {
                    "gaussian_grain_amount"
                },
                if version == 0 {
                    "颗粒效果"
                } else {
                    "高斯胶片颗粒效果"
                },
                AMOUNT,
                |p, v| {
                    p.grain_version = version;
                    p.grain_amount = v;
                },
                ("平场亮度标准差", 1., |i| deviation(i, FLAT)),
                ("平场直流漂移", 1., |i| mean(i, FLAT, luma) - 128.),
            )?;
            self.check(
                if version == 0 {
                    "grain_size"
                } else {
                    "gaussian_grain_size"
                },
                if version == 0 {
                    "颗粒大小"
                } else {
                    "高斯胶片颗粒大小"
                },
                &[10., 50., 100.],
                |p, v| {
                    p.grain_version = version;
                    p.grain_amount = 80.;
                    p.grain_size = v / 25.;
                },
                ("负相邻像素亮度差与标准差之比", 0.01, |i| {
                    -grain_gradient(i) / deviation(i, FLAT).max(0.01)
                }),
                NEUTRAL,
            )?;
            self.check(
                if version == 0 {
                    "grain_roughness"
                } else {
                    "gaussian_grain_roughness"
                },
                if version == 0 {
                    "颗粒粗糙度"
                } else {
                    "高斯胶片颗粒粗糙度"
                },
                AMOUNT,
                |p, v| {
                    p.grain_version = version;
                    p.grain_amount = 80.;
                    p.grain_size = 4.;
                    p.grain_roughness = v;
                },
                ("相邻像素亮度绝对差", 0.5, grain_gradient),
                NEUTRAL,
            )?;
        }
        let grain = self.frame(|p| p.grain_amount = 80.)?;
        let film = self.frame(|p| {
            p.grain_amount = 80.;
            p.grain_version = 1;
        })?;
        let repeat = self.frame(|p| {
            p.grain_amount = 80.;
            p.grain_version = 1;
        })?;
        let distinct = grain
            .pixels()
            .zip(film.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            self.out,
            "grain_version",
            "颗粒引擎可切换且重复渲染稳定",
            distinct > (W * H / 2) as usize && film == repeat,
            json!({"different_pixels":distinct,"repeat_exact":film==repeat}),
        )?;
        self.check(
            "fade",
            "胶片褪色",
            AMOUNT,
            |p, v| p.fade = v,
            ("黑位抬升与白位压低之和", 10., |i| {
                wedge(i, 0) + 255. - wedge(i, 9)
            }),
            NEUTRAL,
        )?;
        self.check(
            "soft_glow",
            "高光柔光",
            AMOUNT,
            |p, v| p.soft_glow = v,
            ("亮灰亮度", 2., |i| wedge(i, 7)),
            ("暗灰亮度变化", 1., |i| wedge(i, 2) - 48.),
        )?;
        self.check(
            "color_dispersion",
            "光学色散",
            AMOUNT,
            |p, v| p.color_dispersion = v,
            ("右边缘蓝减红", 5., |i| {
                mean(i, EDGE, |[r, _, b]| b - r)
            }),
            // On an even canvas the optical center lies between four pixels.
            // Red and blue have subpixel offsets there. Green has none.
            ("中心与外圈边缘绿色通道最大误差", 1., |i| {
                [384, 720]
                    .into_iter()
                    .map(|x| {
                        (rgb(i, x - 1, 256)[1] - 64.)
                            .abs()
                            .max((rgb(i, x, 256)[1] - 192.).abs())
                    })
                    .fold(0., f64::max)
            }),
        )?;
        self.check(
            "radial_blur",
            "径向模糊",
            AMOUNT,
            |p, v| p.radial_blur = v,
            ("右边缘沿半径向外的暗部扩散", 2., |i| {
                192. - mean(i, EDGE, luma)
            }),
            CENTER,
        )
    }

    fn bypass(&mut self, id: &str, name: &str, set: impl FnOnce(&mut AdjustParams)) -> Result<()> {
        let img = self.frame(set)?;
        let changed = self
            .base
            .pixels()
            .zip(img.pixels())
            .filter(|(a, b)| a != b)
            .count();
        qa::record(
            self.out,
            id,
            name,
            changed == 0,
            json!({"changed_pixels":changed}),
        )
    }

    fn dependencies(&mut self) -> Result<()> {
        self.bypass(
            "sharpen_off",
            "锐化关停后半径细节和蒙版不改图",
            |p| {
                p.sharpen_radius = 3.;
                p.sharpen_detail = 100.;
                p.sharpen_masking = 75.;
            },
        )?;
        self.bypass("denoise_off", "降噪关停后细节设置不改图", |p| {
            p.color_noise_detail = 0.;
            p.color_noise_smoothness = 100.;
            p.noise_reduction_detail = 100.;
            p.noise_reduction_contrast = 70.;
        })?;
        self.bypass(
            "vignette_off",
            "暗角关停后样式和局部参数不改图",
            |p| {
                p.vignette_style = 2.;
                p.vignette_roundness = 100.;
                p.vignette_mid = 0.;
                p.vignette_feather = 0.;
                p.vignette_highlights = 90.;
            },
        )?;
        self.bypass(
            "grain_off",
            "颗粒关停后引擎大小粗糙度不改图",
            |p| {
                p.grain_size = 4.;
                p.grain_version = 1;
                p.grain_roughness = 100.;
            },
        )?;
        self.bypass("sdr_off", "HDR 关停后 SDR 微调不改图", sdr_adjustments)?;
        self.bypass("hdr_preview", "HDR 余量不改变普通预览", |p| {
            p.hdr_enabled = true;
            p.hdr_max_ev = 5.;
        })
    }

    fn export_exr(&mut self, recipe: &Recipe, filename: &str) -> Result<(Vec<[f32; 4]>, f32)> {
        let path = self.out.join(filename);
        let result = self.session.export(
            recipe,
            ExportOptions {
                path: path.clone(),
                format: "exr".into(),
                ..Default::default()
            },
        )?;
        let hdr = exr::prelude::read_first_rgba_layer_from_file(
            &path,
            |size, _| (size, vec![[0f32; 4]; size.area()]),
            |(size, pixels), pos, (r, g, b, a): (f32, f32, f32, f32)| {
                pixels[pos.y() * size.x() + pos.x()] = [r, g, b, a]
            },
        )?;
        let (size, pixels) = hdr.layer_data.channel_data.pixels;
        ensure!(
            (size.x(), size.y()) == (W as usize, H as usize),
            "EXR dimensions"
        );
        let metadata = result.hdr_color_metadata.context("missing EXR metadata")?;
        ensure!(
            metadata.reference_white_nits == 100. && metadata.transfer == "linear",
            "EXR transfer"
        );
        Ok((pixels, metadata.peak_linear))
    }

    // Negative EV once switched channels of the same white pixel between
    // the SDR and HDR branches. Compare the same gray wedge on both encoders.
    fn negative_ev(&mut self) -> Result<()> {
        let mut r = Recipe::default();
        r.params.exposure = -1.5;
        let preview = qa::preview(&mut self.session, &r, W)?;
        let path = self.out.join("negative-ev.png");
        self.session.export(
            &r,
            ExportOptions {
                path: path.clone(),
                format: "png".into(),
                ..Default::default()
            },
        )?;
        let png = image::open(path)?.into_rgba8();
        ensure!(png.dimensions() == (W, H), "PNG dimensions");
        let png_error = preview
            .as_raw()
            .iter()
            .zip(png.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(u8::MAX);
        qa::record(
            self.out,
            "negative_ev_png",
            "负曝光预览与 PNG 全图一致",
            png_error <= 1 && gray_cast(&png) <= 1.,
            json!({"ev":-1.5,"preview_white":rgb(&preview,672,96),"png_white":rgb(&png,672,96),
                "max_rgba_error":png_error,"png_gray_cast":gray_cast(&png)}),
        )?;
        r.params.hdr_enabled = true;
        let (hdr, _) = self.export_exr(&r, "negative-ev.exr")?;
        let encode = |v: f32| {
            if v <= 0.0031308 {
                v * 12.92
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            }
        };
        let mut max_error: f32 = 0.;
        let mut max_cast: f32 = 0.;
        let mut levels = Vec::new();
        for n in 0..10 {
            let x = 96 + 64 * n;
            let [r, g, b, _] = hdr[(W * 96 + x) as usize];
            let srgb = [r, g, b].map(|v| encode(v) * 255.);
            let reference = rgb(&png, x, 96);
            for (v, p) in srgb.into_iter().zip(reference) {
                max_error = max_error.max((v - p as f32).abs());
                max_cast = max_cast.max((v - srgb[1]).abs());
            }
            levels.push(srgb[1]);
        }
        qa::record(
            self.out,
            "negative_ev_exr",
            "负曝光 EXR 灰阶保持中性、有序且与 PNG 对齐",
            max_cast <= 1. && max_error <= 1. && levels.windows(2).all(|pair| pair[1] > pair[0]),
            json!({"ev":-1.5,"exr_gray_srgb":levels,"max_gray_cast":max_cast,"max_png_error":max_error}),
        )
    }

    fn hdr(&mut self) -> Result<()> {
        let mut peaks = Vec::new();
        let mut declared = Vec::new();
        let mut previous = None;
        let mut exact = false;
        let mut valid = true;
        // The unbounded test highlight is below +1 EV. The intermediate cap
        // must intersect that signal to make clipping observable.
        for (ev, tuned) in [(0., false), (0.5, false), (5., false), (5., true)] {
            let mut r = Recipe::default();
            // The raster itself is SDR. Strong local contrast on the white step
            // creates over-white detail, so the EXR cap is observable on real RGB.
            r.params.hdr_enabled = true;
            r.params.hdr_max_ev = ev;
            r.params.texture = 100.;
            r.params.sharpen = 150.;
            if tuned {
                sdr_adjustments(&mut r.params);
            }
            let (pixels, metadata_peak) =
                self.export_exr(&r, &format!("ev{ev}-sdr-{tuned}.exr"))?;
            let cap = ev.exp2();
            valid &= metadata_peak == cap;
            valid &= pixels.len() == (W * H) as usize
                && pixels.iter().all(|p| {
                    p[..3].iter().all(|v| (0.0..=cap).contains(v)) && (0.0..=1.0).contains(&p[3])
                });
            if tuned {
                exact = previous.as_ref() == Some(&pixels);
            } else {
                peaks.push(
                    pixels
                        .iter()
                        .flat_map(|p| &p[..3])
                        .copied()
                        .fold(0f32, f32::max),
                );
                declared.push(metadata_peak);
                previous = Some(pixels);
            }
        }
        qa::record(
            self.out,
            "hdr_max_ev",
            "HDR 高光余量限制线性 EXR 的峰值",
            valid && peaks[0] == 1. && peaks[1] == declared[1] && peaks[2] > peaks[1] + 0.05,
            json!({"ev":[0,0.5,5],"peak_linear":declared,"decoded_peaks":peaks,"valid":valid}),
        )?;
        qa::record(
            self.out,
            "sdr_export",
            "SDR 微调不污染 HDR 输出",
            exact,
            json!({"rgba_f32_exact":exact}),
        )
    }
}

fn sdr_adjustments(p: &mut AdjustParams) {
    p.sdr_brightness = 40.;
    p.sdr_contrast = -60.;
    p.sdr_highlights = 70.;
    p.sdr_shadows = -30.;
    p.sdr_whites = -90.;
    p.sdr_clarity = 50.;
}

#[test]
#[ignore = "requires wgpu"]
fn tone() -> Result<()> {
    qa::run("tone", |out| {
        let input = out.join("chart.png");
        let source = chart();
        source.save(&input)?;
        let mut session = qa::session(&input)?;
        let base = qa::preview(&mut session, &Recipe::default(), W)?;
        ensure!(base.dimensions() == (W, H), "unexpected chart size");
        let caps = session.capabilities();
        base.save(out.join("neutral.png"))?;
        let gray_error = GRAYS
            .iter()
            .enumerate()
            .map(|(k, v)| (wedge(&base, k as u32) - *v as f64).abs())
            .fold(0., f64::max);
        let alpha_error = source
            .pixels()
            .zip(base.pixels())
            .map(|(s, b)| s[3].abs_diff(b[3]))
            .max();
        qa::record(
            out,
            "chart_neutral",
            "中性图卡灰阶和透明度保真",
            gray_error <= 1. && alpha_error == Some(0),
            json!({"gray_error":gray_error,"max_alpha_error":alpha_error,"renderer":caps.renderer_identity,
                   "models_configured":caps.models_configured}),
        )?;
        let mut bench = Bench { session, out, base };
        bench.colors()?;
        bench.tone()?;
        bench.detail()?;
        bench.effects()?;
        bench.dependencies()?;
        bench.negative_ev()?;
        bench.hdr()?;
        bench.bypass("reset", "整组调节与导出后复位", |_| {})
    })
}
