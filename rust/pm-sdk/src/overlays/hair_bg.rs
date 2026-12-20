//! Published background-editor state for the hair parser grid. No semantic background fallback.
use super::hair_skin::HairPlan;
use anyhow::{ensure, Context, Result};
use std::sync::{Arc, Mutex};

/// The editor's published byte raster. `to_hp` maps global editor pixel coordinates
/// (local coordinates plus `origin`) to the installed analysis proxy, in pixel units.
/// Pixel centres are at (x + .5, y + .5). Revisions increase within one installation.
#[derive(Clone, Debug)]
pub struct ModifyPlane {
    pub size: [usize; 2],
    pub stride: usize,
    pub origin: [i32; 2],
    pub bytes: Arc<[u8]>,
    pub to_hp: [[f32; 3]; 2],
    pub revision: u64,
}

#[derive(Clone, Debug, Default)]
pub enum BgModify {
    #[default]
    Disabled,
    Missing,
    Ready(ModifyPlane),
}

impl ModifyPlane {
    fn validate(&self) -> Result<()> {
        let [w, h] = self.size;
        ensure!(
            self.revision != 0,
            "hair background revision must be positive"
        );
        ensure!(
            w > 0 && h > 0 && self.stride >= w,
            "invalid hair background raster"
        );
        for (origin, len) in self.origin.into_iter().zip(self.size) {
            origin
                .checked_add(i32::try_from(len)?)
                .context("hair background bounds overflow")?;
        }
        let len = self
            .stride
            .checked_mul(h)
            .context("hair background length overflow")?;
        ensure!(
            (len - (self.stride - w)..=len).contains(&self.bytes.len()),
            "invalid hair background byte length"
        );
        let [[a, b, _], [c, d, _]] = self.to_hp.map(|r| r.map(f64::from));
        ensure!(
            self.to_hp.iter().flatten().all(|v| v.is_finite()) && a * d != b * c,
            "invalid hair background transform"
        );
        Ok(())
    }
}

/// Inverse-map HP centres with bilinear interpolation and zero outside the editor ROI.
/// Input is already published: never reapply the editor's binary threshold here.
pub fn align_bg_to_hp(bg: &ModifyPlane, [w, h]: [usize; 2]) -> Result<Vec<u8>> {
    bg.validate()?;
    let n = w.checked_mul(h).context("hair grid size overflow")?;
    ensure!(
        n > 0 && n as u64 <= pm_render_contract::MAX_PREVIEW_PIXELS,
        "invalid hair grid extent"
    );
    let [[a, b, tx], [c, d, ty]] = bg.to_hp.map(|r| r.map(f64::from));
    let det = a * d - b * c;
    let [ox, oy] = bg.origin.map(f64::from);
    let [sw, sh] = bg.size;
    let get = |x: i64, y: i64| {
        if x < 0 || y < 0 || x >= sw as i64 || y >= sh as i64 {
            0.0
        } else {
            f64::from(bg.bytes[y as usize * bg.stride + x as usize])
        }
    };
    let mut out = vec![0; n];
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let v = y as f64 + 0.5 - ty;
        for (x, byte) in row.iter_mut().enumerate() {
            let u = x as f64 + 0.5 - tx;
            let sx = (d * u - b * v) / det - ox - 0.5;
            let sy = (a * v - c * u) / det - oy - 0.5;
            if sx <= -1. || sy <= -1. || sx >= sw as f64 || sy >= sh as f64 {
                continue;
            }
            let (i, j) = (sx.floor() as i64, sy.floor() as i64);
            let (dx, dy) = (sx - i as f64, sy - j as f64);
            let at = |k| get(i, k) * (1. - dx) + get(i + 1, k) * dx;
            *byte = (at(j) * (1. - dy) + at(j + 1) * dy).round_ties_even() as u8;
        }
    }
    Ok(out)
}

#[derive(Default)]
pub(crate) struct HairState {
    install: u64,
    revision: u64,
    state: BgModify,
    pub(super) plan: Mutex<Option<(u64, Arc<HairPlan>)>>,
}

impl HairState {
    pub(crate) fn enabled(&self) -> bool {
        !matches!(self.state, BgModify::Disabled)
    }

    pub(crate) fn reinstalled(&mut self) {
        let state = if self.enabled() {
            BgModify::Missing
        } else {
            BgModify::Disabled
        };
        *self = Self {
            state,
            ..Default::default()
        };
    }

    pub(crate) fn cache_key(&self) -> Option<(u64, u64, bool)> {
        self.enabled().then_some((
            self.install,
            self.revision,
            matches!(self.state, BgModify::Ready(_)),
        ))
    }

    pub(crate) fn background(&self, install: u64) -> Result<Option<&ModifyPlane>> {
        match &self.state {
            BgModify::Disabled => Ok(None),
            BgModify::Missing => {
                anyhow::bail!("hair background modification enabled but plane missing")
            }
            BgModify::Ready(plane) => {
                ensure!(
                    install == self.install,
                    "stale hair background modification plane"
                );
                Ok(Some(plane))
            }
        }
    }
}

impl crate::Session {
    /// Bind an editor publication to `session.gingiva_snapshot()?.install()`.
    /// Use `Missing` while an enabled editor has no verified publication.
    pub fn set_hair_bg_modify(&mut self, install: u64, state: BgModify) -> Result<()> {
        ensure!(
            install == self.gingiva_snapshot()?.install(),
            "stale hair background installation"
        );
        let old = &self.doc.hair;
        let mut revision = if old.install == install {
            old.revision
        } else {
            0
        };
        if let BgModify::Ready(plane) = &state {
            plane.validate()?;
            ensure!(plane.revision > revision, "stale hair background revision");
            revision = plane.revision;
        }
        self.doc.hair = HairState {
            install,
            revision,
            state,
            ..Default::default()
        };
        self.sync.base_preview_cache = None;
        self.sync.base_preview_artifact = None;
        self.histogram_cache = None;
        self.retouch.invalidate_active_photo_preserving_l2();
        Ok(())
    }
}
