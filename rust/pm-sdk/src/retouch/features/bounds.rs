//! Per-owner rectangles in the analysis proxy, independent of the 17 bank
//! channels used to sample an ROI after projection.
use super::{Context, MaskMode, Roi};
use pm_render_contract::semantics::{Bank, LocalToneSemantic as Sem};

/// A byte equal to this floor is outside the scan support.
pub(super) const BOUNDS_FLOOR_U8: u8 = 12;

#[derive(Clone, Copy)]
pub(super) enum BoundsClass {
    Clothes,
    FaceSkin,
    BodySkin,
    Hair,
}

impl BoundsClass {
    const ALL: [Self; 4] = [Self::Clothes, Self::FaceSkin, Self::BodySkin, Self::Hair];

    const fn channel(self) -> Sem {
        match self {
            Self::Clothes => Sem::Clothes,
            Self::FaceSkin => Sem::FaceSkin,
            Self::BodySkin => Sem::BodySkin,
            Self::Hair => Sem::Hair,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProxyRect([usize; 4]);

/// Continuous source boundaries, not landmark centre indices.
pub(super) struct SourceRect(pub(super) [f64; 4]);

impl ProxyRect {
    pub(super) fn edges(self) -> [usize; 4] {
        self.0
    }

    pub(super) fn is_empty(self) -> bool {
        let [l, t, r, b] = self.0;
        l >= r || t >= b
    }

    fn include(&mut self, x: usize, y: usize) {
        let [l, t, r, b] = &mut self.0;
        *l = (*l).min(x);
        *t = (*t).min(y);
        *r = (*r).max(x + 1);
        *b = (*b).max(y + 1);
    }

    pub(super) fn in_source(self, context: &Context) -> Option<SourceRect> {
        if self.is_empty() {
            return None;
        }
        let a = &context.analysis;
        let [l, t, r, b] = self.0;
        let (w, h) = (a.proxy_width as f64, a.proxy_height as f64);
        Some(SourceRect([
            l as f64 * a.source_width as f64 / w,
            t as f64 * a.source_height as f64 / h,
            r as f64 * a.source_width as f64 / w,
            b as f64 * a.source_height as f64 / h,
        ]))
    }
}

/// Only the validated bank can create these owners. A slot may have no face
/// attached and still own body or garment content.
pub(super) struct OwnerBounds {
    slot: usize,
    regions: [ProxyRect; BoundsClass::ALL.len()],
}

impl OwnerBounds {
    pub(super) fn scan(bank: Bank<'_>, width: usize, height: usize) -> Vec<Self> {
        (0..bank.slots())
            .map(|slot| {
                let mut regions = [ProxyRect([width, height, 0, 0]); BoundsClass::ALL.len()];
                let [l, t, r, b] = bank.rect(slot);
                for y in t..b {
                    for x in l..r {
                        let pixel = bank.slot(y * width + x, slot);
                        for class in BoundsClass::ALL {
                            if pixel[class.channel().as_usize()] > BOUNDS_FLOOR_U8 {
                                regions[class as usize].include(x, y);
                            }
                        }
                    }
                }
                Self { slot, regions }
            })
            .collect()
    }

    pub(super) fn slot(&self) -> usize {
        self.slot
    }

    pub(super) fn rect(&self, class: BoundsClass) -> ProxyRect {
        self.regions[class as usize]
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = [usize; 4]> + '_ {
        self.regions.iter().map(|rect| rect.edges())
    }

    /// The region used to frame a crop may differ from its sampling channel.
    pub(super) fn projected_roi(
        &self,
        context: &Context,
        class: BoundsClass,
        expansion: f64,
        channel: Sem,
    ) -> Option<Roi> {
        let source = self.rect(class).in_source(context)?;
        let rect = context.project(source.0, expansion)?;
        Some(self.standard_roi(rect, channel))
    }

    pub(super) fn standard_roi(&self, rect: [u32; 4], channel: Sem) -> Roi {
        Roi {
            rect,
            slot: self.slot,
            semantic: channel.as_usize(),
            iris: false,
            mode: MaskMode::Standard,
        }
    }
}

impl Context {
    pub(super) fn selected_owners(&self) -> impl Iterator<Item = (&OwnerBounds, i32)> {
        self.owner_bounds.iter().filter_map(move |owner| {
            let face_id = self.slot_faces[owner.slot()];
            self.face_selected(face_id).then_some((owner, face_id))
        })
    }
}
