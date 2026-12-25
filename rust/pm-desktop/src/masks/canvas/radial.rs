//! Rotation is measured in oriented source pixels. Rotating normalized UVs would
//! skew an ellipse on every non-square photograph.
use super::{min_radius, Geometry, Handle, View};
use anyhow::Result;
use egui::{emath::Rot2, vec2, Pos2, Vec2};

#[derive(Clone, Copy)]
pub(super) struct Radial {
    pub center: [f32; 2],
    radii: Vec2,
    angle: f32,
    pub feather: f32,
    density: f32,
    size: Vec2,
}

impl Radial {
    pub fn new(view: &View, geometry: &Geometry) -> Option<Self> {
        let (center, radii, angle, feather, density) = match *geometry {
            Geometry::Radial {
                center,
                radii,
                feather,
                density,
            } => (center, radii, 0., feather, density),
            Geometry::RotatedRadial {
                center,
                radii,
                angle,
                feather,
                density,
            } => (center, radii, angle, feather, density),
            _ => return None,
        };
        let size = vec2(view.source.width as f32, view.source.height as f32);
        Some(Self {
            center,
            radii: Vec2::from(radii) * size,
            angle,
            feather,
            density,
            size,
        })
    }

    pub fn middle(self) -> f32 {
        1. - 0.5 * self.feather
    }

    pub fn point(self, direction: Vec2) -> [f32; 2] {
        let offset = Rot2::from_angle(self.angle) * (self.radii * direction);
        (Vec2::from(self.center) + offset / self.size).into()
    }

    fn local(self, xy: [f32; 2]) -> Vec2 {
        let offset = (Vec2::from(xy) - Vec2::from(self.center)) * self.size;
        Rot2::from_angle(-self.angle) * offset
    }

    pub fn moved(
        mut self,
        view: &View,
        handle: Handle,
        origin: Pos2,
        p: Pos2,
        shift: bool,
    ) -> Result<Geometry> {
        let a = self.local(view.source(origin)?);
        let b = self.local(view.source(p)?);
        let start = (a / self.radii).length();
        let end = (b / self.radii).length();
        let min = vec2(min_radius(self.size.x), min_radius(self.size.y)) * self.size;
        let scale = |s: f32| {
            s.clamp(
                (min / self.radii).max_elem(),
                (self.size / self.radii).min_elem(),
            )
        };
        match handle {
            Handle::Center => {
                let delta = Rot2::from_angle(self.angle) * (b - a);
                self.center = (Vec2::from(self.center) + delta / self.size)
                    .clamp(Vec2::ZERO, Vec2::splat(1.))
                    .into();
            }
            Handle::Rotate => {
                if a.length_sq() > 0. && b.length_sq() > 0. {
                    let mut angle = self.angle + b.angle() - a.angle();
                    if shift {
                        let step = 15.0_f32.to_radians();
                        angle = (angle / step).round() * step;
                    }
                    self.angle = angle.sin().atan2(angle.cos());
                }
            }
            Handle::Radius(_) if shift => self.radii *= scale(end / start.max(1e-6)),
            Handle::Radius(axis) => {
                let change = (b[axis] - a[axis]) * a[axis].signum() / self.middle();
                self.radii[axis] = (self.radii[axis] + change).clamp(min[axis], self.size[axis]);
            }
            Handle::Scale => self.radii *= scale(end / start.max(1e-6)),
            Handle::Feather { outer } => {
                // The rendered falloff occupies [1-feather, 1]. Move the two
                // boundaries symmetrically, keeping the 50% contour fixed.
                let mid = self.middle();
                let delta = if outer { end - start } else { start - end };
                let factor = scale((1. + delta).clamp(mid, 2. * mid));
                self.radii *= factor;
                self.feather = (2. * (1. - mid / factor)).clamp(0., 1.);
            }
            _ => unreachable!("non-radial handle"),
        }
        let center = self.center;
        let radii = (self.radii / self.size)
            .clamp(min / self.size, Vec2::splat(1.))
            .into();
        let (angle, feather, density) = (self.angle, self.feather, self.density);
        Ok(if angle == 0. {
            Geometry::Radial {
                center,
                radii,
                feather,
                density,
            }
        } else {
            Geometry::RotatedRadial {
                center,
                radii,
                angle,
                feather,
                density,
            }
        })
    }
}
