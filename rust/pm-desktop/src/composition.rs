mod overlay;
mod panel;

use crate::render::{self, Worker};
use anyhow::Result;
use pm_engine::{
    auto_geometry::{self, AutoPerspective},
    crop::{CropAspect, CropRect, CropSettings, SourceSize},
    project::PhotoEntry,
    AdjustParams,
};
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
    Confirm,
    Cancel,
    Auto(Auto),
}

// A draft belongs to one Editor. Dropping it also disconnects its pending geometry estimate.
pub struct Composition {
    pub params: AdjustParams,
    source: SourceSize,
    unrotated_rect: CropRect,
    guide: Guide,
    ruler: bool,
    error: Option<String>,
    pending: Option<(Auto, Receiver<Result<AutoPerspective>>)>,
    panel: panel::PanelState,
    overlay: overlay::Overlay,
}

impl Composition {
    pub fn new(mut params: AdjustParams, source: SourceSize) -> Self {
        if params.crop == CropSettings::default() {
            params.crop.aspect = CropAspect::Original;
        }
        Self {
            source,
            unrotated_rect: params.crop.rect,
            params,
            guide: Guide::Thirds,
            ruler: false,
            error: None,
            pending: None,
            panel: Default::default(),
            overlay: Default::default(),
        }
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

    pub fn lens(&self) -> [f32; 3] {
        [
            self.params.keystone_v,
            self.params.keystone_h,
            self.params.distortion,
        ]
    }

    // The canvas applies quarter turns, flips and straightening to the full texture.
    pub fn preview(&self) -> AdjustParams {
        AdjustParams {
            crop: CropSettings::default(),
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

    fn fit(&mut self, crop: CropSettings) {
        match crop.constrained(self.source) {
            Ok(next) => {
                self.set_rect(next);
                self.unrotated_rect = crop.rect;
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn aspect(&mut self, aspect: CropAspect) {
        self.fit(CropSettings {
            aspect,
            rect: CropRect::default(),
            ..self.params.crop
        });
    }

    fn swap(&mut self) {
        let crop = self.params.crop;
        match crop.aspect.ratio(self.source, crop.quarter_turns) {
            Ok(Some(ratio)) => self.aspect(match crop.aspect {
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
                CropAspect::Custom { width, height } => CropAspect::Custom {
                    width: height,
                    height: width,
                },
                _ => CropAspect::Custom {
                    width: 1.,
                    height: ratio,
                },
            }),
            Ok(None) => {
                let rect = crop.rect;
                let ratio = self.source.width as f64 / self.source.height as f64;
                let (w, h) = (rect.height / ratio, rect.width * ratio);
                let scale = w.max(h).max(1.);
                let (width, height) = (w / scale, h / scale);
                self.fit(CropSettings {
                    rect: CropRect {
                        x: (rect.x + (rect.width - width) * 0.5).clamp(0., 1. - width),
                        y: (rect.y + (rect.height - height) * 0.5).clamp(0., 1. - height),
                        width,
                        height,
                    },
                    ..crop
                });
            }
            Err(err) => self.error = Some(err),
        }
    }

    fn rotate(&mut self, clockwise: bool) {
        match self.params.crop.rotate_quarter(clockwise, self.source) {
            Ok(crop) => self.params.crop = crop,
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

    fn reset_rotation(&mut self) {
        if self.params.crop.quarter_turns % 2 == 1 {
            self.rotate(false);
        }
        self.fit(CropSettings {
            rect: self.unrotated_rect,
            aspect: self.params.crop.aspect,
            ..Default::default()
        });
        self.ruler = false;
    }

    fn reset(&mut self) {
        self.set_rect(CropSettings {
            aspect: CropAspect::Original,
            ..Default::default()
        });
        self.params.keystone_v = 0.;
        self.params.keystone_h = 0.;
        self.params.distortion = 0.;
        self.ruler = false;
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
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("校正任务已中断")),
        };
        self.pending = None;
        match result {
            Ok(value) => {
                if matches!(mode, Auto::Level | Auto::Both) {
                    let crop = self.params.crop;
                    let sign = if crop.flip_h != crop.flip_v { -1. } else { 1. };
                    self.angle((value.straighten * 10.).round() * sign / 10.);
                }
                if matches!(mode, Auto::Both | Auto::Vertical) {
                    self.params.keystone_v = value.keystone_v.clamp(-100., 100.) as f32;
                }
                if matches!(mode, Auto::Both | Auto::Horizontal) {
                    self.params.keystone_h = value.keystone_h.clamp(-100., 100.) as f32;
                }
            }
            Err(err) => self.error = Some(format!("校正失败：{err:#}")),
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
