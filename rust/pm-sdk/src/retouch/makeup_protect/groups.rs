//! Entry images belong to edit groups. Never restore an intentional beard
//! removal against an earlier wrinkle group's input.
use crate::retouch::features::Context;
use crate::retouch::registry::{
    is_makeup_protected_stage, stage_exec_pos, StageId, COUNT, EXEC_ORDER, MAKEUP_PROTECT_ANCHOR,
};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::retouch) enum Layer {
    Makeup,
    Beard,
}

impl Layer {
    pub(in crate::retouch) const ORDER: [Self; 2] = [Self::Makeup, Self::Beard];

    pub(in crate::retouch) fn enabled(self, ctx: &Context) -> bool {
        match self {
            Self::Makeup => ctx.is_makeup_protect_enabled(),
            Self::Beard => ctx.is_beard_protect_enabled(),
        }
    }

    pub(in crate::retouch) fn protects(self, stage: usize) -> bool {
        if !is_makeup_protected_stage(stage) {
            return false;
        }
        match self {
            Self::Makeup => true,
            Self::Beard => {
                let rank = stage_exec_pos(stage);
                rank <= stage_exec_pos(StageId::MarionetteLines.index())
                    || rank >= stage_exec_pos(StageId::FaceTexturedSmooth.index())
            }
        }
    }

    pub(in crate::retouch) fn ends_group(self, stage: usize) -> bool {
        stage == StageId::FaceMole.index()
            || stage == MAKEUP_PROTECT_ANCHOR.index()
            || (self == Self::Beard && stage == StageId::MarionetteLines.index())
    }

    pub(in crate::retouch) fn coverage(self, ctx: &Context, x: f64, y: f64) -> f32 {
        match self {
            Self::Makeup => ctx.makeup_protection(x, y),
            Self::Beard => ctx.beard_protection(x, y),
        }
    }

    pub(in crate::retouch) fn has_consumer(self, strengths: &[f32; COUNT]) -> bool {
        EXEC_ORDER
            .iter()
            .any(|&s| strengths[s] != 0. && self.protects(s))
    }

    #[cfg(feature = "wgpu-backend")]
    pub(in crate::retouch) fn active(
        ctx: Option<&Context>,
        strengths: &[f32; COUNT],
    ) -> impl Iterator<Item = Self> {
        let active = Self::ORDER
            .map(|layer| ctx.is_some_and(|c| layer.enabled(c)) && layer.has_consumer(strengths));
        Self::ORDER
            .into_iter()
            .zip(active)
            .filter_map(|(layer, on)| on.then_some(layer))
    }
}

#[derive(Clone)]
enum Entry {
    Base,
    Saved(Arc<Vec<u8>>),
}

impl Entry {
    fn capture(stage: usize, strengths: &[f32; COUNT], rgb: &[f32]) -> Self {
        if EXEC_ORDER[..stage_exec_pos(stage)]
            .iter()
            .all(|&s| strengths[s] == 0.)
        {
            return Self::Base;
        }
        let mut entry = vec![0; rgb.len() / 3 * 4];
        entry
            .par_chunks_mut(8192 * 4)
            .zip(rgb.par_chunks(8192 * 3))
            .for_each(|(dst, src)| {
                for (p, q) in dst.chunks_exact_mut(4).zip(src.chunks_exact(3)) {
                    for c in 0..3 {
                        p[c] = (q[c] * 255.).round() as u8;
                    }
                }
            });
        Self::Saved(Arc::new(entry))
    }
}

#[derive(Default)]
pub(in crate::retouch) struct GroupRestore {
    entries: [Option<Entry>; Layer::ORDER.len()],
}

impl GroupRestore {
    pub(in crate::retouch) fn pending(&self) -> bool {
        self.entries.iter().any(Option::is_some)
    }

    pub(in crate::retouch) fn begin(
        &mut self,
        stage: usize,
        strengths: &[f32; COUNT],
        ctx: Option<&Context>,
        rgb: &[f32],
    ) {
        let Some(ctx) = ctx else { return };
        let mut snapshot = None;
        for (entry, layer) in self.entries.iter_mut().zip(Layer::ORDER) {
            if entry.is_none() && layer.enabled(ctx) && layer.protects(stage) {
                // When both layers start together, share their immutable entry.
                *entry = Some(
                    snapshot
                        .get_or_insert_with(|| Entry::capture(stage, strengths, rgb))
                        .clone(),
                );
            }
        }
    }

    /// Visit boundaries even when a group's last slider is disabled.
    pub(in crate::retouch) fn finish(
        &mut self,
        stage: usize,
        ctx: Option<&Context>,
        rgb: &mut [f32],
        base: &[u8],
        width: usize,
        origin: [usize; 2],
    ) {
        for (entry, layer) in self.entries.iter_mut().zip(Layer::ORDER) {
            if !layer.ends_group(stage) {
                continue;
            }
            let (Some(entry), Some(ctx)) = (entry.take(), ctx) else {
                continue;
            };
            let pre = match &entry {
                Entry::Base => base,
                Entry::Saved(pixels) => pixels.as_slice(),
            };
            restore(layer, ctx, rgb, pre, width, origin);
        }
    }
}

/// Work in the byte domain used by the GPU compositor. Full protection
/// restores the exact entry byte. Do not round unmodified pixels or touch alpha.
fn restore(
    layer: Layer,
    context: &Context,
    rgb: &mut [f32],
    pre: &[u8],
    width: usize,
    [x0, y0]: [usize; 2],
) {
    debug_assert_eq!(rgb.len() / 3 * 4, pre.len());
    let ox = context.origin[0] as f64 + x0 as f64;
    let oy = context.origin[1] as f64 + y0 as f64;
    let apply = |(dy, (row, src)): (usize, (&mut [f32], &[u8]))| {
        for x in 0..width {
            let m = (layer.coverage(context, ox + x as f64, oy + dy as f64) * 255.).round() as u8;
            if m == 0 {
                continue;
            }
            let m = if m == 255 { 256 } else { u32::from(m) };
            for c in 0..3 {
                let post = &mut row[x * 3 + c];
                let p = u32::from((*post * 255.).round() as u8);
                let b = u32::from(src[x * 4 + c]);
                if p != b {
                    *post = (((256 - m) * p + m * b) >> 8) as f32 / 255.;
                }
            }
        }
    };
    if [x0, y0] == [0, 0] {
        rgb.par_chunks_exact_mut(width * 3)
            .zip(pre.par_chunks_exact(width * 4))
            .enumerate()
            .for_each(apply);
    } else {
        rgb.chunks_exact_mut(width * 3)
            .zip(pre.chunks_exact(width * 4))
            .enumerate()
            .for_each(apply);
    }
}

#[cfg(test)]
pub(crate) fn apply_global_makeup_restore(
    rgb: &mut [f32],
    base_rgba: &[u8],
    width: usize,
    height: usize,
    context: &Context,
) {
    debug_assert_eq!(rgb.len(), width * height * 3);
    debug_assert_eq!(base_rgba.len(), width * height * 4);
    if context.is_makeup_protect_enabled() {
        restore(Layer::Makeup, context, rgb, base_rgba, width, [0, 0]);
    }
}
