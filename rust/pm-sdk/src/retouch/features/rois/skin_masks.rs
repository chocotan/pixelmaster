use std::sync::Arc;

use anyhow::{Context as _, Result};
use pm_ai::body_parser::{
    LocalToneSemantic, LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
};
use rayon::prelude::*;

use super::semantic_sample::FACIAL_FEATURE_PROTECTION;
use crate::retouch::dsp::bilinear;
use crate::retouch::features::{Context, PrebuiltSkinMasks};
use crate::retouch::Pixels;

impl Context {
    /// Background preparation: build both preview skin masks for the context's own geometry so the
    /// first foreground request does not pay the per-pixel warped-source sampling.
    pub(in crate::retouch) fn prebuild_skin_masks(
        &self,
        w: u32,
        h: u32,
        active_face: f32,
    ) -> Result<()> {
        let masks = self.build_skin_masks(w, h, active_face, true, true)?;
        *self
            .prebuilt_skin
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(PrebuiltSkinMasks {
            width: w,
            height: h,
            active_face_bits: active_face.to_bits(),
            masks,
        });
        Ok(())
    }

    /// Same result as `build_skin_masks`; reuses a matching background build (origin `[0, 0]` only,
    /// identical canvas size and active face) exactly once, otherwise computes on the foreground.
    pub(in crate::retouch) fn skin_masks_for(
        &self,
        w: u32,
        h: u32,
        active_face: f32,
        need_all_skin: bool,
        need_face_skin: bool,
    ) -> Result<[Option<Pixels>; 2]> {
        if self.origin == [0, 0] {
            let prebuilt = self
                .prebuilt_skin
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            if let Some(pre) = prebuilt.filter(|pre| {
                pre.width == w && pre.height == h && pre.active_face_bits == active_face.to_bits()
            }) {
                let [all, face] = pre.masks;
                return Ok([
                    all.filter(|_| need_all_skin),
                    face.filter(|_| need_face_skin),
                ]);
            }
        }
        self.build_skin_masks(w, h, active_face, need_all_skin, need_face_skin)
    }

    fn warp_proxy_mask_into_memory(
        &self,
        out: &mut Option<Pixels>,
        proxy: &[f32],
        w: usize,
        pw: usize,
        ph: usize,
    ) -> Result<()> {
        let Some(Pixels::Memory(buf)) = out else {
            return Ok(());
        };
        let buf = Arc::get_mut(buf).context("new skin mask must be uniquely owned")?;
        let origin = self.origin;
        let src_w = self.analysis.source_width as f64;
        let src_h = self.analysis.source_height as f64;
        buf.par_chunks_exact_mut(w).enumerate().for_each(|(py, row)| {
            let cy = (py as u32 + origin[1]) as f64;
            for (px, dst) in row.iter_mut().enumerate() {
                let cx = (px as u32 + origin[0]) as f64;
                let xy = self.output_to_warped_source(cx, cy);
                let mx = xy[0] * pw as f64 / src_w - 0.5;
                let my = xy[1] * ph as f64 / src_h - 0.5;
                *dst = bilinear(mx, my, pw, ph, |x, y| proxy[y * pw + x]);
            }
        });
        Ok(())
    }

    pub(in crate::retouch) fn build_skin_masks(
        &self,
        w: u32,
        h: u32,
        active_face: f32,
        need_all_skin: bool,
        need_face_skin: bool,
    ) -> Result<[Option<Pixels>; 2]> {
        if !need_all_skin && !need_face_skin {
            return Ok([None, None]);
        }
        let a = &self.analysis;
        let bank = a.local_tone_bank.as_deref().context("missing semantic bank")?;
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        let selected_slot = if active_face >= 0.0 {
            a.slot_faces
                .iter()
                .position(|face| *face == active_face as i32)
        } else {
            None
        };
        let mut proxy_all = if need_all_skin { vec![0.0f32; pw * ph] } else { Vec::new() };
        let mut proxy_face = if need_face_skin { vec![0.0f32; pw * ph] } else { Vec::new() };
        for i in 0..pw * ph {
            let base = i * LOCAL_TONE_CHANNELS;
            let mut all_skin = 0u8;
            let mut face_skin = 0u8;
            let mut prot = 0u8;
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let sbase = base + slot * LOCAL_TONE_SEMANTICS;
                let fs = bank[sbase + LocalToneSemantic::FaceSkin as usize]
                    .max(bank[sbase + LocalToneSemantic::NeckSkin as usize]);
                face_skin = face_skin.max(fs);
                if need_all_skin {
                    all_skin = all_skin
                        .max(fs)
                        .max(bank[sbase + LocalToneSemantic::AllSkin as usize])
                        .max(bank[sbase + LocalToneSemantic::BodySkin as usize]);
                }
                for semantic in FACIAL_FEATURE_PROTECTION {
                    prot = prot.max(bank[sbase + semantic as usize]);
                }
            }
            let mp = if self.makeup_protect && i < self.makeup_proxy.len() {
                self.makeup_proxy[i]
            } else {
                0.0
            };
            let keep = (1.0 - (prot as f32 / 255.0)) * (1.0 - mp);
            if need_all_skin {
                proxy_all[i] = (all_skin as f32 / 255.0) * keep;
            }
            if need_face_skin {
                proxy_face[i] = (face_skin as f32 / 255.0) * keep;
            }
        }
        let n = w as usize * h as usize;
        let mut out_all = if need_all_skin { Some(Pixels::new(n)?) } else { None };
        let mut out_face = if need_face_skin { Some(Pixels::new(n)?) } else { None };
        let all_in_mem = matches!(out_all, None | Some(Pixels::Memory(_)));
        let face_in_mem = matches!(out_face, None | Some(Pixels::Memory(_)));
        if all_in_mem && face_in_mem {
            let wu = w as usize;
            self.warp_proxy_mask_into_memory(&mut out_all, &proxy_all, wu, pw, ph)?;
            self.warp_proxy_mask_into_memory(&mut out_face, &proxy_face, wu, pw, ph)?;
        } else {
            let mut row_all = if need_all_skin { vec![0.0f32; w as usize] } else { Vec::new() };
            let mut row_face = if need_face_skin { vec![0.0f32; w as usize] } else { Vec::new() };
            for py in 0..h {
                let cy = (py + self.origin[1]) as f64;
                for px in 0..w {
                    let cx = (px + self.origin[0]) as f64;
                    let xy = self.output_to_warped_source(cx, cy);
                    let mx = xy[0] * pw as f64 / a.source_width as f64 - 0.5;
                    let my = xy[1] * ph as f64 / a.source_height as f64 - 0.5;
                    if need_all_skin {
                        row_all[px as usize] =
                            bilinear(mx, my, pw, ph, |x, y| proxy_all[y * pw + x]);
                    }
                    if need_face_skin {
                        row_face[px as usize] =
                            bilinear(mx, my, pw, ph, |x, y| proxy_face[y * pw + x]);
                    }
                }
                if let Some(m) = &mut out_all {
                    m.write(py as usize * w as usize, &row_all)?;
                }
                if let Some(m) = &mut out_face {
                    m.write(py as usize * w as usize, &row_face)?;
                }
            }
        }
        Ok([out_all, out_face])
    }
}
