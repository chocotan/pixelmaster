//! Each active zone owns an execution record. All zones reading the same
//! input share the prediction and the latest completed projection.
use super::{
    alignment::Alignment, cache::FaceRun, FaceWrinkle323, Wrinkle323Zone, Wrinkles323Stage,
    POU_ZONE_COUNT,
};
use crate::retouch::params::SparseSubParams;
use crate::retouch::registry::{COUNT, EXEC_ORDER_IDS};
use crate::CancellationToken;
use anyhow::{Context as _, Result};
use std::sync::{Arc, Mutex, OnceLock};

type Gains = [f32; POU_ZONE_COUNT];
type GainKey = [u32; POU_ZONE_COUNT];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct InputKey {
    pub signature: u64,
    pub model: [u8; 32],
    pub full: [u32; 2],
}

pub(super) struct InputFace {
    pub alignment: Alignment,
    pub run: Arc<FaceRun>,
    pub role_scale: f32,
}

impl InputFace {
    fn correction(&self, gains: &Gains) -> Vec<i16> {
        let mask = self.run.prediction.masks.combined(gains);
        self.alignment.project_delta(
            &self.run.prediction.residual,
            &mask,
            &self.run.eye_512,
            &self.run.skin_gate,
        )
    }

    fn bytes(&self) -> u64 {
        let run = &self.run;
        run.prediction.masks.bytes()
            + run.roi_src.len() as u64
            + ((run.prediction.residual.len() + run.skin_gate.len() + run.eye_512.len()) * 4) as u64
    }
}

struct Shared {
    key: InputKey,
    faces: Vec<InputFace>,
    /// Limited to stages in one cache. Hold this lock only to obtain or
    /// replace a snapshot. Never hold it during projection or cancellation.
    projected: Mutex<Option<(GainKey, Arc<Wrinkles323Stage>)>>,
}

impl Shared {
    fn lookup(&self, key: GainKey) -> Option<Arc<Wrinkles323Stage>> {
        let snapshot = self.projected.lock().unwrap_or_else(|e| e.into_inner());
        snapshot
            .as_ref()
            .filter(|(k, _)| *k == key)
            .map(|(_, stage)| Arc::clone(stage))
    }

    fn prepare(
        &self,
        zone: Wrinkle323Zone,
        gains: &Gains,
        cancel: &CancellationToken,
    ) -> Result<GainKey> {
        cancel.check()?;
        let key = gains.map(f32::to_bits);
        let hit = self.lookup(key).is_some();
        pm_ai::portrait_trace::event("wrinkles_joint_projection", || {
            serde_json::json!({
                "owner": zone.to_stage_id().component_id(),
                "faces": self.faces.len(),
                "gains": gains,
                "selector_bytes": self.faces.iter().map(|f| f.run.prediction.masks.bytes()).sum::<u64>(),
                "hit": hit,
            })
        });
        if hit {
            return Ok(key);
        }
        let mut faces = Vec::with_capacity(self.faces.len());
        for input in &self.faces {
            cancel.check()?;
            let correction = input.correction(gains);
            let mut out_roi = vec![0; input.run.roi_src.len()];
            super::write_correction(
                &mut out_roi,
                &input.run.roi_src,
                &correction,
                input.role_scale,
            );
            // The projection consumes only source and output RGB. Retaining
            // the temporary q16 correction would duplicate it per active face.
            faces.push(FaceWrinkle323 {
                rect: input.alignment.rect,
                roi_src: Arc::clone(&input.run.roi_src),
                out_roi,
            });
        }
        cancel.check()?;
        let stage = Arc::new(Wrinkles323Stage {
            faces,
            full: self.key.full,
        });
        let old = self
            .projected
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace((key, stage));
        drop(old);
        Ok(key)
    }

    fn bytes(&self) -> u64 {
        let inputs: u64 = self.faces.iter().map(InputFace::bytes).sum();
        let snapshot = self.projected.lock().unwrap_or_else(|e| e.into_inner());
        inputs
            + snapshot.as_ref().map_or(0, |(_, stage)| {
                stage
                    .faces
                    .iter()
                    .map(|f| f.out_roi.len() as u64)
                    .sum::<u64>()
            })
    }
}

pub(in crate::retouch) struct WrinkleMaterial {
    zone: Wrinkle323Zone,
    shared: Arc<Shared>,
    project_key: Option<GainKey>,
    stats: OnceLock<(usize, usize, u8)>,
}

impl WrinkleMaterial {
    pub(super) fn new(zone: Wrinkle323Zone, key: InputKey, faces: Vec<InputFace>) -> Self {
        Self::bind(
            zone,
            Arc::new(Shared {
                key,
                faces,
                projected: Mutex::new(None),
            }),
        )
    }

    fn bind(zone: Wrinkle323Zone, shared: Arc<Shared>) -> Self {
        Self {
            zone,
            shared,
            project_key: None,
            stats: OnceLock::new(),
        }
    }

    pub(super) fn rebind(&self, zone: Wrinkle323Zone, key: InputKey) -> Option<Self> {
        (key == self.shared.key).then(|| Self::bind(zone, Arc::clone(&self.shared)))
    }

    pub(in crate::retouch) fn same_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.shared.bytes()
    }

    /// Full-strength single-zone diagnostics are evaluated only when tracing.
    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        *self.stats.get_or_init(|| {
            let mut gains = [0.0; POU_ZONE_COUNT];
            let (primary, side) = self.zone.mask_indices();
            gains[primary] = 1.0;
            if let Some(side) = side {
                gains[side] = 1.0;
            }
            let mut active = 0;
            let mut peak = 0;
            for face in &self.shared.faces {
                let correction = face.correction(&gains);
                for px in correction.chunks_exact(3) {
                    let magnitude = px[0].abs().max(px[1].abs()).max(px[2].abs());
                    let v = ((i32::from(magnitude) + 8) >> 4).min(255) as u8;
                    active += usize::from(v != 0);
                    peak = peak.max(v);
                }
            }
            (self.shared.faces.len(), active, peak)
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.project_key = None;
        let mut owner = None;
        let mut gains = [0.0; POU_ZONE_COUNT];
        for id in EXEC_ORDER_IDS {
            let Some(candidate) = Wrinkle323Zone::from_stage_id(id) else {
                continue;
            };
            let degree = strengths[id.index()];
            if degree <= 0.0 {
                continue;
            }
            let (a, b) = candidate.gains(degree, sub);
            if a == 0.0 && b == 0.0 {
                continue;
            }
            owner.get_or_insert(candidate);
            let (primary, side) = candidate.mask_indices();
            gains[primary] = a;
            if let Some(side) = side {
                gains[side] = b;
            }
        }

        if owner == Some(self.zone) {
            self.project_key = Some(self.shared.prepare(self.zone, &gains, cancel)?);
        }
        Ok(())
    }

    /// Only the first effective stage emits the joint correction. All active
    /// stages keep their own dependency, cancellation and coverage records.
    pub(in crate::retouch) fn project_with(
        &self,
        project: impl FnOnce(&Wrinkles323Stage) -> Result<()>,
    ) -> Result<()> {
        let Some(key) = self.project_key else {
            return Ok(());
        };
        let output = self
            .shared
            .lookup(key)
            .context("missing current wrinkle projection")?;
        project(&output)
    }
}
