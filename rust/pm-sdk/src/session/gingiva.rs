//! Image boundary 80036000. Provider records belong to one oriented full-frame
//! analysis install. In particular, face positions are not provider identities.
use super::*;
use pm_ai::warp::gingiva::{
    degrees, native_inputs, prepare_face, validate_input, validate_size, FaceOutcome, Landmarks,
};
use pm_ai::warp::{dense::WarpSelection, DenseWarpField, GingivaPrefix, LiquifyParams};
use pm_render_contract::geometry::{GingivaPlan, UpperLipField};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GingivaSnapshot {
    install: u64,
    stage_rev: u64,
    source: Option<[u8; 32]>,
    export_generation: Option<u64>,
    size: [u32; 2],
    face_ids: Vec<u64>,
}

impl GingivaSnapshot {
    pub fn install(&self) -> u64 {
        self.install
    }
    pub fn stage_rev(&self) -> u64 {
        self.stage_rev
    }
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    /// Opaque IDs in analysis order. Never persist across installs.
    pub fn face_ids(&self) -> &[u64] {
        &self.face_ids
    }
}

#[derive(Clone, Debug)]
pub struct GingivaInput {
    pub face_id: u64,
    pub data: Landmarks,
}

#[derive(Default)]
pub(crate) struct GingivaState {
    install: u64,
    stage_rev: u64,
    prefix: GingivaPrefix,
    inputs: Option<Records>,
}

impl GingivaState {
    pub(crate) fn revision(&self) -> Option<u64> {
        self.inputs.as_ref().map(|records| records.revision)
    }

    /// A recipe-only reader cannot reconstruct an external provider's draw
    /// or its decision to gate the draw.
    pub(super) fn uses_external_inputs(&self, params: &AdjustParams) -> bool {
        self.inputs
            .as_ref()
            .is_some_and(|r| r.native_selection.is_none())
            && degrees(
                params.gum_reduce,
                params.gum_reduce_left,
                params.gum_reduce_right,
            )
            .is_ok_and(|d| d != [0.; 2])
    }
}

struct Records {
    native_selection: Option<(f32, u64)>,
    verified_at: Option<GingivaSnapshot>,
    revision: u64,
    faces: Vec<Option<FaceInput>>,
}

struct FaceInput {
    data: Landmarks,
    digest: [u8; 32],
}

impl FaceInput {
    /// Hash the immutable provider payload once, without copying the oral image.
    fn new(data: Landmarks) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"gingiva/face/v1\0");
        for v in data
            .q
            .iter()
            .chain(&data.p)
            .flatten()
            .chain(&data.visibility)
        {
            hash.update(v.to_le_bytes());
        }
        hash.update(data.confidence.to_le_bytes());
        hash.update(data.yaw_radians.to_le_bytes());
        hash.update([u8::from(data.oral.is_some())]);
        if let Some(mask) = &data.oral {
            for dimension in mask.size {
                hash.update(dimension.to_le_bytes());
            }
            for v in mask.uv_rows.iter().flatten() {
                hash.update(v.to_le_bytes());
            }
            hash.update(mask.rgba.as_ref());
        }
        Self {
            data,
            digest: hash.finalize().into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GingivaKey {
    // Local freshness and reusable content have different lifetimes.
    revision: u64,
    pub(crate) digest: [u8; 32],
}

// Invert src = dst + field(dst). Mesh points use edge-origin coordinates,
// while sample_at_source takes integer texel centers.
fn post_prefix(data: &Landmarks, field: &DenseWarpField) -> Result<Landmarks> {
    let mut moved = data.clone();
    for point in moved.q.iter_mut().chain(&mut moved.p) {
        let [x, y] = *point;
        for _ in 0..16 {
            let (dx, dy) = field.sample_at_source(point[0] - 0.5, point[1] - 0.5);
            let next = [x - dx, y - dy];
            if (point[0] - next[0]).abs().max((point[1] - next[1]).abs()) <= 0.005 {
                break;
            }
            *point = next;
        }
        let (dx, dy) = field.sample_at_source(point[0] - 0.5, point[1] - 0.5);
        anyhow::ensure!(
            (point[0] + dx - x).abs().max((point[1] + dy - y).abs()) <= 0.01,
            "cannot map control point through upper lip field"
        );
    }
    Ok(moved)
}

// Reserve disjoint ranges for installs and their ordered face IDs, including
// identical-payload reinstalls and sessions that reopen the same photo.
fn reserve(count: u64) -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
        id.checked_add(count)
    })
    .map_err(|_| anyhow::anyhow!("RemoveGingiva identity space exhausted"))
}

impl Session {
    pub(crate) fn new_gingiva_install(&mut self, count: usize) -> Result<GingivaState> {
        let install = reserve(
            u64::try_from(count)?
                .checked_add(1)
                .context("face count overflow")?,
        )?;
        self.clear_gingiva_plan()?;
        Ok(GingivaState {
            install,
            stage_rev: install,
            ..Default::default()
        })
    }

    pub fn gingiva_snapshot(&self) -> Result<GingivaSnapshot> {
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("RemoveGingiva requires analysis")?;
        let state = &self.doc.gingiva;
        anyhow::ensure!(
            state.install != 0,
            "RemoveGingiva requires installed analysis"
        );
        let size = [analysis.source_width, analysis.source_height];
        validate_size(size)?;
        if let Some(image) = &self.doc.decoded {
            anyhow::ensure!(
                size == [image.width, image.height],
                "RemoveGingiva source size mismatch"
            );
        }
        // The install is issued after decoding (including EXIF rotation/mirror).
        Ok(GingivaSnapshot {
            install: state.install,
            stage_rev: state.stage_rev,
            source: self.doc.source_sha256,
            export_generation: self.doc.export_generation,
            size,
            face_ids: (1..=analysis.context.faces.len())
                .map(|i| state.install + i as u64)
                .collect(),
        })
    }

    /// Replace the batch atomically. Missing records are allowed only for faces
    /// that are not selected when a nonzero effect is prepared.
    pub fn set_verified_gingiva_inputs(
        &mut self,
        at: &GingivaSnapshot,
        faces: Vec<GingivaInput>,
    ) -> Result<()> {
        anyhow::ensure!(
            at == &self.gingiva_snapshot()?,
            "stale RemoveGingiva snapshot"
        );
        let mut ordered = vec![None; at.face_ids.len()];
        for GingivaInput { face_id, data } in faces {
            let index = at
                .face_ids
                .binary_search(&face_id)
                .map_err(|_| anyhow::anyhow!("unknown RemoveGingiva face {face_id}"))?;
            anyhow::ensure!(
                ordered[index].is_none(),
                "duplicate RemoveGingiva face {face_id}"
            );
            validate_input(&data)
                .map_err(|e| anyhow::anyhow!("RemoveGingiva face {face_id}: {e}"))?;
            ordered[index] = Some(data);
        }
        self.replace_gingiva(Some(at.clone()), ordered, None)
    }

    /// Trusted positional compatibility only. This cannot prove face identity
    /// and does not authorize a verified draw.
    pub fn set_gingiva_inputs(&mut self, faces: Vec<Option<Landmarks>>) -> Result<()> {
        let at = self.gingiva_snapshot()?;
        anyhow::ensure!(
            faces.len() == at.face_ids.len(),
            "RemoveGingiva face count mismatch"
        );
        for (id, data) in at.face_ids.iter().zip(&faces) {
            if let Some(data) = data {
                validate_input(data)
                    .map_err(|e| anyhow::anyhow!("RemoveGingiva face {id}: {e}"))?;
            }
        }
        self.replace_gingiva(None, faces, None)
    }

    fn replace_gingiva(
        &mut self,
        verified_at: Option<GingivaSnapshot>,
        faces: Vec<Option<Landmarks>>,
        native_selection: Option<(f32, u64)>,
    ) -> Result<()> {
        let revision = reserve(1)?;
        self.clear_gingiva_plan()?;
        self.doc.gingiva.inputs = Some(Records {
            native_selection,
            verified_at,
            revision,
            faces: faces
                .into_iter()
                .map(|face| face.map(FaceInput::new))
                .collect(),
        });
        self.invalidate_gingiva_caches();
        Ok(())
    }

    fn invalidate_gingiva_caches(&mut self) {
        self.invalidate_global_histogram();
        self.sync.last_geometry_sig.clear();
        self.sync.base_preview_cache = None;
        self.sync.base_preview_artifact = None;
        self.retouch.invalidate_active_photo_preserving_l2();
    }

    fn clear_gingiva_plan(&mut self) -> Result<()> {
        if self.sync.gingiva_key.is_some() {
            self.engine
                .as_deref()
                .context("renderer unavailable")?
                .set_gingiva_plan(None)?;
            self.sync.gingiva_key = None;
            self.invalidate_gingiva_caches();
        }
        Ok(())
    }

    pub(super) fn prepare_gingiva(&mut self, p: &mut AdjustParams) -> Result<()> {
        let prefix = GingivaPrefix::for_controls(&crate::masks::liquify_params_from_adjust(p));
        if self.doc.gingiva.prefix != prefix {
            self.clear_gingiva_plan()?;
            self.doc.gingiva.stage_rev = reserve(1)?;
            self.doc.gingiva.prefix = prefix;
            self.doc.gingiva.inputs = None;
        }
        if let Err(error) = self.publish_gingiva(p) {
            self.clear_gingiva_plan()
                .with_context(|| format!("{error:#}; failed to restore RemoveGingiva source"))?;
            return Err(error);
        }
        if self.sync.gingiva_key.is_none() {
            // No G1 draw means no source replacement. Keep the early controls
            // in the ordinary S1 inverse, even when nonzero trims were gated.
            // This is the renderer's request copy, never the saved recipe.
            p.gum_reduce = 0.0;
            p.gum_reduce_left = 0.0;
            p.gum_reduce_right = 0.0;
        }
        Ok(())
    }

    fn publish_gingiva(&mut self, p: &AdjustParams) -> Result<()> {
        let degree = degrees(p.gum_reduce, p.gum_reduce_left, p.gum_reduce_right)?;
        if degree == [0.0; 2] {
            return self.clear_gingiva_plan();
        }
        let at = self.gingiva_snapshot()?;
        anyhow::ensure!(
            !at.face_ids.is_empty(),
            "RemoveGingiva requires a detected face"
        );
        let selected = p.active_face;
        let active = p
            .face_selection()
            .with_context(|| format!("invalid RemoveGingiva face {selected}"))?
            .index();
        anyhow::ensure!(
            active.is_none_or(|i| i < at.face_ids.len()),
            "invalid RemoveGingiva face {selected}"
        );
        let analysis = self
            .doc
            .analysis
            .clone()
            .context("RemoveGingiva requires analysis")?;
        let policy = crate::retouch::role_routing::policy_from_params(p);
        let role_key = crate::retouch::role_routing::role_policy_key(p);
        // Freeze the role sidecar once for the provider, G0 and G1. A later
        // classification must not change the draw after its key was computed.
        let warp = WarpSelection::resolve(&analysis, active, &policy);
        let scale = |index| match warp.role_scales() {
            Some(scales) => scales
                .iter()
                .find(|(i, _)| *i == index)
                .map_or(0., |&(_, s)| s),
            None if active.is_some_and(|i| i != index) => 0.,
            None => 1.,
        };
        // A role change can exclude every face while the sliders remain active.
        if (0..at.face_ids.len()).all(|i| scale(i) == 0.0) {
            return self.clear_gingiva_plan();
        }
        let selection = (selected, role_key);
        if self.doc.gingiva.inputs.as_ref().is_none_or(|r| {
            r.native_selection.is_some_and(|previous| {
                previous != selection
                    || r.faces
                        .iter()
                        .enumerate()
                        .any(|(i, face)| face.is_none() && scale(i) != 0.)
            })
        }) {
            let mut faces = vec![None; at.face_ids.len()];
            for (index, &face_id) in at.face_ids.iter().enumerate() {
                if scale(index) == 0.0 {
                    continue;
                }
                let data = native_inputs(&analysis, index)
                    .with_context(|| format!("RemoveGingiva face {face_id}: native provider"))?;
                faces[index] = Some(data);
            }
            self.replace_gingiva(Some(at.clone()), faces, Some(selection))?;
        }
        let records = self
            .doc
            .gingiva
            .inputs
            .as_ref()
            .filter(|r| r.verified_at.as_ref() == Some(&at))
            .with_context(|| {
                format!(
                    "RemoveGingiva face {}: missing or stale verified Q/P inputs",
                    at.face_ids[active.unwrap_or(0)]
                )
            })?;
        // Face IDs and install revisions are process-local. Use analysis order
        // and effective role scales for the reusable identity of the G0/G1 draw.
        let prefix = self.doc.gingiva.prefix;
        let mut hash = Sha256::new();
        hash.update(b"gingiva/draw/v1\0");
        hash.update(selected.to_le_bytes());
        hash.update(role_key.to_le_bytes());
        for v in degree
            .into_iter()
            .chain([prefix.smile, prefix.smile_3d, prefix.upper_lip])
        {
            hash.update(v.to_le_bytes());
        }
        let mut selected_faces = Vec::new();
        for (index, id) in at.face_ids.iter().enumerate() {
            let factor = scale(index);
            if factor == 0. {
                continue;
            }
            let face = records.faces[index]
                .as_ref()
                .with_context(|| format!("RemoveGingiva face {id}: missing verified Q/P inputs"))?;
            hash.update((index as u64).to_le_bytes());
            hash.update(factor.to_le_bytes());
            hash.update(face.digest);
            selected_faces.push((id, factor, &face.data));
        }
        let key = GingivaKey {
            revision: records.revision,
            digest: hash.finalize().into(),
        };
        if self.sync.gingiva_key == Some(key) && !self.sync.last_geometry_sig.is_empty() {
            return Ok(());
        }
        // G0 composes smile before upper lip. G1 reads both post-G0 landmarks
        // and source-space masks through this same inverse field.
        let prefix_field = if prefix.active() {
            Some(
                warp.build(
                    &LiquifyParams {
                        smile: prefix.smile,
                        smile_3d: prefix.smile_3d,
                        upper_lip: prefix.upper_lip,
                        ..Default::default()
                    },
                    768,
                )?
                .field,
            )
        } else {
            None
        };
        let mut faces = Vec::new();
        for (id, factor, data) in selected_faces {
            let moved = prefix_field
                .as_ref()
                .map(|field| post_prefix(data, field))
                .transpose()
                .with_context(|| format!("RemoveGingiva face {id}: upper lip"))?;
            let data = moved.as_ref().unwrap_or(data);
            match prepare_face(data, degree.map(|d| d * factor), at.size)
                .map_err(|e| anyhow::anyhow!("RemoveGingiva face {id}: {e:#}"))?
            {
                FaceOutcome::Drawable(face) => {
                    eprintln!("[pm-sdk] RemoveGingiva face {id} drawable: vertices={} triangles={} strength={} oral={}x{}",
                        face.source.len(), face.indices.len() / 3, face.strength,
                        data.oral.as_ref().unwrap().size[0], data.oral.as_ref().unwrap().size[1]);
                    faces.push(face);
                }
                FaceOutcome::Gated(reason) => {
                    eprintln!("[pm-sdk] RemoveGingiva face {id} gated: {reason}")
                }
            }
        }
        if faces.is_empty() {
            return self.clear_gingiva_plan();
        }
        let plan = GingivaPlan {
            source_size: at.size,
            upper_lip: prefix_field.map(|field| UpperLipField {
                size: [field.width, field.height],
                xy: field.xy,
            }),
            faces,
        };
        plan.validate().map_err(anyhow::Error::msg)?;
        self.engine
            .as_deref()
            .context("renderer unavailable")?
            .set_gingiva_plan(Some(&plan))?;
        self.sync.gingiva_key = Some(key);
        self.invalidate_gingiva_caches();
        Ok(())
    }
}
