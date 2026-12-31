mod overlay;
mod panel;

use crate::render::{self, Worker};
use anyhow::Result;
use pm_engine::{
    auto_geometry::{self, AutoPerspective},
    crop::{drag_crop, CropAspect, CropHandle, CropRect, CropSettings, SourceSize},
    project::PhotoEntry,
    AdjustParams,
};
use pm_render_contract::geometry::orient_keystone_from_affine;
use pm_sdk::{PreviewOptions, Recipe, Session};
use std::sync::mpsc::{self, Receiver, TryRecvError};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Guide {
    Thirds,
    Grid,
    Diagonal,
    Golden,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Auto {
    Level,
    Both,
    Vertical,
    Horizontal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Cancel,
    Auto(Auto),
}

// A draft belongs to one Editor. Dropping it also disconnects its pending geometry estimate.
pub struct Composition {
    pub params: AdjustParams,
    pub(crate) canvas_rewound: bool,
    pub(crate) rendered_lens: [f32; 3],
    source: SourceSize,
    unrotated_rect: CropRect,
    custom_subcrop: bool,
    guide: Guide,
    ruler: bool,
    pub(crate) guided_mode: bool,
    pub(crate) guided_lines: Vec<auto_geometry::GuidedLine>,
    error: Option<String>,
    pending: Option<(Auto, Receiver<Result<AutoPerspective>>)>,
    panel: panel::PanelState,
    overlay: overlay::Overlay,
}

fn is_full_frame_crop(crop: CropSettings, source: SourceSize) -> bool {
    if crop.rect == CropRect::default() {
        return true;
    }
    let full = CropSettings {
        rect: CropRect::default(),
        ..crop
    };
    let Ok(fitted) = full.constrained(source) else {
        return false;
    };
    let a = crop.rect;
    let b = fitted.rect;
    (a.x - b.x).abs() <= 1e-3
        && (a.y - b.y).abs() <= 1e-3
        && (a.width - b.width).abs() <= 1e-3
        && (a.height - b.height).abs() <= 1e-3
}

pub(crate) fn canonical_aspect(aspect: CropAspect) -> CropAspect {
    let CropAspect::Custom { width, height } = aspect else {
        return aspect;
    };
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return aspect;
    }
    let r = width / height;
    const STANDARD: &[(f64, CropAspect)] = &[
        (1.0, CropAspect::Square),
        (3.0 / 2.0, CropAspect::ThreeTwo),
        (2.0 / 3.0, CropAspect::Custom { width: 2.0, height: 3.0 }),
        (4.0 / 3.0, CropAspect::FourThree),
        (3.0 / 4.0, CropAspect::Custom { width: 3.0, height: 4.0 }),
        (4.0 / 5.0, CropAspect::FourFive),
        (5.0 / 4.0, CropAspect::Custom { width: 5.0, height: 4.0 }),
        (5.0 / 7.0, CropAspect::FiveSeven),
        (7.0 / 5.0, CropAspect::Custom { width: 7.0, height: 5.0 }),
        (8.5 / 11.0, CropAspect::EightFiveEleven),
        (11.0 / 8.5, CropAspect::Custom { width: 11.0, height: 8.5 }),
        (16.0 / 9.0, CropAspect::SixteenNine),
        (9.0 / 16.0, CropAspect::Custom { width: 9.0, height: 16.0 }),
        (16.0 / 10.0, CropAspect::SixteenTen),
        (10.0 / 16.0, CropAspect::Custom { width: 10.0, height: 16.0 }),
        (25.0 / 35.0, CropAspect::Custom { width: 25.0, height: 35.0 }),
        (35.0 / 25.0, CropAspect::Custom { width: 35.0, height: 25.0 }),
        (33.0 / 48.0, CropAspect::Custom { width: 33.0, height: 48.0 }),
        (48.0 / 33.0, CropAspect::Custom { width: 48.0, height: 33.0 }),
        (35.0 / 49.0, CropAspect::Custom { width: 35.0, height: 49.0 }),
        (49.0 / 35.0, CropAspect::Custom { width: 49.0, height: 35.0 }),
        (3.5 / 5.0, CropAspect::Custom { width: 3.5, height: 5.0 }),
        (5.0 / 3.5, CropAspect::Custom { width: 5.0, height: 3.5 }),
    ];
    for &(target, canonical) in STANDARD {
        if ((r / target) - 1.0).abs() <= 1e-4 {
            return canonical;
        }
    }
    aspect
}

impl Composition {
    pub fn new(mut params: AdjustParams, source: SourceSize) -> Self {
        if params.crop == CropSettings::default() {
            params.crop.aspect = CropAspect::Original;
        } else {
            params.crop.aspect = canonical_aspect(params.crop.aspect);
        }
        let full_frame = is_full_frame_crop(params.crop, source);
        let unrotated_rect = if full_frame {
            CropRect::default()
        } else {
            params.crop.rect
        };
        let rendered_lens = Self::oriented_lens_for(&params, source);
        Self {
            source,
            canvas_rewound: false,
            rendered_lens,
            unrotated_rect,
            custom_subcrop: !full_frame,
            params,
            guide: Guide::Thirds,
            ruler: false,
            guided_mode: false,
            guided_lines: Vec::new(),
            error: None,
            pending: None,
            panel: Default::default(),
            overlay: Default::default(),
        }
    }

    pub fn cycle_guide(&mut self) {
        self.guide = match self.guide {
            Guide::Thirds => Guide::Grid,
            Guide::Grid => Guide::Diagonal,
            Guide::Diagonal => Guide::Golden,
            Guide::Golden => Guide::None,
            Guide::None => Guide::Thirds,
        };
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    pub fn scene(
        &self,
        texture: egui::TextureId,
        work: egui::Rect,
        dpi: f32,
    ) -> (egui::Rect, egui::Mesh) {
        let crop = self.params.crop;
        let full = CropSettings {
            quarter_turns: crop.quarter_turns,
            flip_h: crop.flip_h,
            flip_v: crop.flip_v,
            ..Default::default()
        };
        let frame = full
            .frame(self.source)
            .expect("validated source and orientation");
        let dimensions = egui::vec2(frame.native_width as f32, frame.native_height as f32);
        let fit = (work.size() / dimensions).min_elem().min(dpi.recip());
        let rect = egui::Rect::from_center_size(work.center(), dimensions * fit);
        let degrees = if crop.flip_h != crop.flip_v {
            -crop.straighten
        } else {
            crop.straighten
        };
        let rotation = egui::emath::Rot2::from_angle(degrees.to_radians() as f32);
        let mut mesh = egui::Mesh::with_texture(texture);
        let unit = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.));
        mesh.add_rect_with_uv(rect, unit, egui::Color32::WHITE);
        for v in &mut mesh.vertices {
            let [u, vv] = frame.source_to_output([
                v.uv.x as f64 * self.source.width as f64,
                v.uv.y as f64 * self.source.height as f64,
            ]);
            let point = rect.lerp_inside(egui::vec2(u as f32, vv as f32));
            v.pos = rect.center() + rotation * (point - rect.center());
        }
        (rect, mesh)
    }

    pub(crate) fn oriented_lens_for(params: &AdjustParams, source: SourceSize) -> [f32; 3] {
        let orientation = CropSettings {
            quarter_turns: params.crop.quarter_turns,
            flip_h: params.crop.flip_h,
            flip_v: params.crop.flip_v,
            ..Default::default()
        };
        let (kv, kh) = match orientation.frame(source) {
            Ok(frame) if orientation != CropSettings::default() => orient_keystone_from_affine(
                params.keystone_v,
                params.keystone_h,
                frame.halide_affine(),
                [source.width as f32, source.height as f32],
            ),
            _ => (params.keystone_v, params.keystone_h),
        };
        [kv, kh, params.distortion]
    }

    pub fn lens(&self) -> [f32; 3] {
        Self::oriented_lens_for(&self.params, self.source)
    }

    // The canvas applies quarter turns, flips and straightening to the full texture.
    // Orient `(keystone_v, keystone_h)` into sensor axes here so `crop: Default` preview matches
    // committed S1's `orient_keystone_from_affine` 1:1 across 90°/180°/270° turns and flips.
    pub fn preview(&self) -> AdjustParams {
        let [keystone_v, keystone_h, distortion] = self.lens();
        AdjustParams {
            crop: CropSettings::default(),
            keystone_v,
            keystone_h,
            distortion,
            ..self.params
        }
    }

    fn set_rect(&mut self, crop: CropSettings) {
        match crop.frame(self.source) {
            Ok(_) => {
                self.params.crop = crop;
                self.unrotated_rect = crop.rect;
                self.error = None;
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn set_user_rect(&mut self, crop: CropSettings) {
        self.set_rect(crop);
        if self.error.is_none() {
            self.custom_subcrop = !is_full_frame_crop(self.params.crop, self.source);
            if !self.custom_subcrop {
                self.unrotated_rect = CropRect::default();
            }
        }
    }

    fn fit(&mut self, crop: CropSettings) {
        match crop.constrained(self.source) {
            Ok(next) => {
                self.params.crop = next;
                self.unrotated_rect = crop.rect;
                self.error = None;
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn aspect(&mut self, aspect: CropAspect) {
        let cur = self.params.crop;
        if aspect == CropAspect::Free {
            // Unlocking a fixed ratio must keep the current crop box in place, never reset to full frame.
            if let Ok(_) = (CropSettings { aspect, ..cur }).frame(self.source) {
                self.params.crop.aspect = CropAspect::Free;
                self.error = None;
            }
            return;
        }
        if !self.custom_subcrop {
            self.fit(CropSettings {
                aspect,
                rect: CropRect::default(),
                ..cur
            });
            return;
        }
        let Ok(Some(mut ratio)) = aspect.ratio(self.source, cur.quarter_turns) else {
            return;
        };
        if cur.quarter_turns % 2 == 1 {
            ratio = 1.0 / ratio;
        }
        let norm_ratio = ratio * self.source.height as f64 / self.source.width as f64;
        let r = cur.rect;
        let cx = r.x + r.width * 0.5;
        let cy = r.y + r.height * 0.5;
        let area = (r.width * r.height).max(1e-6);
        let mut width = (area * norm_ratio).sqrt();
        let mut height = (area / norm_ratio).sqrt();
        let over = width.max(height);
        if over > 1.0 {
            width /= over;
            height /= over;
        }
        let candidate = CropSettings {
            aspect,
            rect: CropRect {
                x: (cx - width * 0.5).clamp(0.0, (1.0 - width).max(0.0)),
                y: (cy - height * 0.5).clamp(0.0, (1.0 - height).max(0.0)),
                width,
                height,
            },
            ..cur
        };
        // Nudge the center inside rotated straighten bounds before `constrained` so off-center
        // subject crops do not snap back to image center when straightened.
        let nudged = drag_crop(candidate, CropHandle::Move, [0.0, 0.0], self.source)
            .unwrap_or(candidate);
        self.fit(nudged);
        self.unrotated_rect = self.params.crop.rect;
    }

    pub(crate) fn swap(&mut self) {
        let crop = self.params.crop;
        match crop.aspect.ratio(self.source, crop.quarter_turns) {
            Ok(Some(ratio)) => {
                let swapped = match crop.aspect {
                    CropAspect::Square => CropAspect::Square,
                    CropAspect::ThreeTwo => CropAspect::Custom {
                        width: 2.,
                        height: 3.,
                    },
                    CropAspect::FourThree => CropAspect::Custom {
                        width: 3.,
                        height: 4.,
                    },
                    CropAspect::FourFive => CropAspect::Custom {
                        width: 5.,
                        height: 4.,
                    },
                    CropAspect::FiveSeven => CropAspect::Custom {
                        width: 7.,
                        height: 5.,
                    },
                    CropAspect::EightFiveEleven => CropAspect::Custom {
                        width: 11.,
                        height: 8.5,
                    },
                    CropAspect::SixteenNine => CropAspect::Custom {
                        width: 9.,
                        height: 16.,
                    },
                    CropAspect::SixteenTen => CropAspect::Custom {
                        width: 10.,
                        height: 16.,
                    },
                    CropAspect::Custom { width, height } => {
                        canonical_aspect(CropAspect::Custom {
                            width: height,
                            height: width,
                        })
                    }
                    _ => canonical_aspect(CropAspect::Custom {
                        width: 1.,
                        height: ratio,
                    }),
                };
                self.aspect(swapped);
            }
            Ok(None) => {
                let rect = crop.rect;
                let ratio = self.source.width as f64 / self.source.height as f64;
                let (w, h) = (rect.height / ratio, rect.width * ratio);
                let scale = w.max(h).max(1.);
                let (width, height) = (w / scale, h / scale);
                let candidate = CropSettings {
                    rect: CropRect {
                        x: (rect.x + (rect.width - width) * 0.5).clamp(0., 1. - width),
                        y: (rect.y + (rect.height - height) * 0.5).clamp(0., 1. - height),
                        width,
                        height,
                    },
                    ..crop
                };
                let nudged = drag_crop(candidate, CropHandle::Move, [0.0, 0.0], self.source)
                    .unwrap_or(candidate);
                self.fit(nudged);
                if self.custom_subcrop {
                    self.unrotated_rect = self.params.crop.rect;
                }
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn rotate(&mut self, clockwise: bool) {
        match self.params.crop.rotate_quarter(clockwise, self.source) {
            Ok(mut crop) => {
                crop.aspect = canonical_aspect(crop.aspect);
                self.params.crop = crop;
                if self.custom_subcrop {
                    self.unrotated_rect = crop.rect;
                } else {
                    self.unrotated_rect = CropRect::default();
                }
                self.error = None;
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn angle(&mut self, degrees: f64) {
        // Refit against the last hand-set rectangle, not the result of the previous slider tick.
        self.fit(CropSettings {
            rect: self.unrotated_rect,
            straighten: degrees.clamp(-45., 45.),
            ..self.params.crop
        });
    }

    fn reset_crop_box(&mut self) {
        self.custom_subcrop = false;
        self.fit(CropSettings {
            aspect: CropAspect::Original,
            rect: CropRect::default(),
            ..self.params.crop
        });
    }

    fn reset_rotation(&mut self) {
        while self.params.crop.quarter_turns != 0 {
            self.rotate(false);
        }
        self.fit(CropSettings {
            rect: if self.custom_subcrop {
                self.unrotated_rect
            } else {
                CropRect::default()
            },
            aspect: self.params.crop.aspect,
            ..Default::default()
        });
        self.ruler = false;
    }

    fn reset(&mut self) {
        self.custom_subcrop = false;
        self.set_rect(CropSettings {
            aspect: CropAspect::Original,
            ..Default::default()
        });
        self.unrotated_rect = CropRect::default();
        self.params.keystone_v = 0.;
        self.params.keystone_h = 0.;
        self.params.distortion = 0.;
        self.ruler = false;
        self.guided_mode = false;
        self.guided_lines.clear();
    }

    pub fn apply(&mut self, photo: &mut PhotoEntry) -> bool {
        if self.busy() {
            return false;
        }
        if let Err(err) = self.params.crop.frame(self.source) {
            self.error = Some(err);
            return false;
        }
        let untouched_original = self.params.crop
            == CropSettings {
                aspect: CropAspect::Original,
                ..Default::default()
            };
        photo.params.crop = if untouched_original {
            CropSettings::default()
        } else {
            self.params.crop
        };
        photo.params.keystone_h = self.params.keystone_h;
        photo.params.keystone_v = self.params.keystone_v;
        photo.params.distortion = self.params.distortion;
        true
    }

    pub fn estimate(&mut self, mode: Auto, worker: &Worker, source: u64, photo: &PhotoEntry) {
        if self.busy() {
            return;
        }
        self.error = None;
        self.ruler = false;
        let (reply, receiver) = mpsc::channel();
        let mut recipe = render::recipe(photo);
        recipe.params = self.params;
        crate::beauty::sanitize_active_face(&mut recipe.params, None);
        match worker.submit(render::Command::Geometry {
            source,
            recipe: Box::new(recipe),
            mode,
            reply,
        }) {
            Ok(()) => self.pending = Some((mode, receiver)),
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    pub fn poll(&mut self) {
        let Some((mode, receiver)) = &self.pending else {
            return;
        };
        let mode = *mode;
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                Err(anyhow::anyhow!("{}", crate::i18n::tr("校正任务已中断")))
            }
        };
        self.pending = None;
        match result {
            Ok(value) => {
                if matches!(mode, Auto::Level | Auto::Both) {
                    let crop = self.params.crop;
                    let sign = if crop.flip_h != crop.flip_v { -1. } else { 1. };
                    self.angle((value.straighten * 100.).round() * sign / 100.);
                }
                if matches!(mode, Auto::Both | Auto::Vertical) {
                    self.params.keystone_v = value.keystone_v.clamp(-100., 100.) as f32;
                }
                if matches!(mode, Auto::Both | Auto::Horizontal) {
                    self.params.keystone_h = value.keystone_h.clamp(-100., 100.) as f32;
                }
            }
            Err(err) => {
                self.error = Some(if crate::i18n::is_en() {
                    format!("Auto-correction failed: {err:#}")
                } else {
                    format!("校正失败：{err:#}")
                });
            }
        }
    }
}

impl Auto {
    pub fn run(self, session: &mut Session, mut recipe: Recipe) -> Result<AutoPerspective> {
        recipe.params.crop.rect = CropRect::default();
        recipe.params.crop.aspect = CropAspect::Free;
        recipe.params.crop.straighten = 0.;
        if self == Self::Level {
            return Ok(AutoPerspective {
                straighten: session.auto_straighten(&recipe)?,
                keystone_h: 0.,
                keystone_v: 0.,
            });
        }
        recipe.params.keystone_h = 0.;
        recipe.params.keystone_v = 0.;
        let frame = session.render_preview(
            &recipe,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        let mode = match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
            _ => "auto",
        };
        auto_geometry::estimate_perspective(&frame.rgba, frame.width, frame.height, mode)
    }
}
