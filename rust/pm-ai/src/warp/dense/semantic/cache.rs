//! Cache the strongest requested view for each analysis/owner/grid, independently of slider gain.
//! Slots are cheap. Projection and filtering happen after releasing the global LRU lock.
use super::{PhotoAnalysis, SemanticWarpGuard};
use crate::warp::{dense::warp_analysis_identity, LiquifyParams};
use pm_cache::SmallLru;
use std::sync::{Arc, Mutex, OnceLock};

const GUARD_CACHE_CAPACITY: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuardCacheKey {
    analysis_id: [u64; 2],
    proxy_width: u32,
    proxy_height: u32,
    field_w: usize,
    field_h: usize,
    active_face: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Demand {
    /// The native mouth mesh and 106-point compatibility path can coexist in one photo.
    /// Include their union, plus the hand pins used by both relaxation passes.
    Smile,
    /// The other face operations share the original full set of views.
    Complete,
}

impl Demand {
    fn for_liquify(params: &LiquifyParams) -> Self {
        if params.smile == 0.0 && params.smile_3d == 0.0 {
            return Self::Complete;
        }
        // Check the complete effective face signature, even for very small nonzero
        // mixed controls. Some sub-mesh thresholds are lower than organ_active's.
        // Eye symmetry's configuration cannot move anything with its master off.
        let rest = LiquifyParams {
            smile: 0.0,
            smile_3d: 0.0,
            eye_sym_hori: 0.0,
            eye_sym_size: 0.0,
            eye_sym_ref: 0.0,
            ..*params
        };
        if rest
            .face_sig_bits()
            .into_iter()
            .all(|bits| f32::from_bits(bits) == 0.0)
        {
            Self::Smile
        } else {
            Self::Complete
        }
    }

    pub(super) fn complete(self) -> bool {
        self == Self::Complete
    }
}

struct Slot {
    demand: Demand,
    // A completed None denotes verified absence of portrait coverage for this key.
    // A panicking initializer leaves the cell uninitialized and retryable.
    ready: OnceLock<Option<Arc<SemanticWarpGuard>>>,
}

fn acquire(key: GuardCacheKey, demand: Demand) -> Arc<Slot> {
    static CACHE: OnceLock<Mutex<SmallLru<GuardCacheKey, Arc<Slot>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(GUARD_CACHE_CAPACITY)));
    let mut entries = cache.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = entries.get(&key) {
        if slot.demand.complete() || slot.demand == demand {
            return Arc::clone(slot);
        }
    }
    // An upgrade replaces the partial slot. Its current readers keep their Arc,
    // and completion of an older build cannot overwrite the new view.
    let slot = Arc::new(Slot {
        demand,
        ready: OnceLock::new(),
    });
    let evicted = entries.insert(key, Arc::clone(&slot));
    drop(entries);
    drop(evicted);
    slot
}

impl SemanticWarpGuard {
    pub(in crate::warp::dense) fn from_analysis_cached(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Arc<Self>> {
        Self::cached(analysis, field_w, field_h, active_face, Demand::Complete)
    }

    pub(in crate::warp::dense) fn for_liquify(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
        params: &LiquifyParams,
    ) -> Option<Arc<Self>> {
        Self::cached(
            analysis,
            field_w,
            field_h,
            active_face,
            Demand::for_liquify(params),
        )
    }

    fn cached(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
        demand: Demand,
    ) -> Option<Arc<Self>> {
        let bank = analysis.bank()?;
        let key = GuardCacheKey {
            analysis_id: warp_analysis_identity(analysis),
            proxy_width: analysis.proxy_width,
            proxy_height: analysis.proxy_height,
            field_w,
            field_h,
            active_face,
        };
        let slot = acquire(key, demand);
        let trace = std::env::var_os("PM_WARP_PREPARE_TRACE").is_some();
        let was_ready = slot.ready.get().is_some();
        let mut producer = false;
        let result = slot.ready.get_or_init(|| {
            // Any caller may initialize the shared slot. A smile request that joins a
            // complete build must honor the stronger request if it gets here first.
            producer = true;
            Self::from_analysis(analysis, bank, field_w, field_h, active_face, slot.demand)
                .map(Arc::new)
        });
        if trace {
            let event = if producer {
                "build"
            } else if was_ready {
                "hit"
            } else {
                "join"
            };
            let bytes = result.as_deref().map_or(0, Self::plane_payload_bytes);
            eprintln!(
                "[pm-ai] warp_guard event={event} demand={:?} requested={demand:?} \
                 size={field_w}x{field_h} active_face={active_face:?} plane_bytes={bytes}",
                slot.demand,
            );
        }
        result.clone()
    }

    /// Element bytes of the prepared semantic planes. Excludes filter scratch, Vec
    /// capacity, and the separately installed FaceLift limits. This is not process RSS.
    fn plane_payload_bytes(&self) -> usize {
        fn bytes<T>(planes: &[&[T]]) -> usize {
            planes
                .iter()
                .map(|plane| std::mem::size_of_val(*plane))
                .sum()
        }
        let common = bytes::<f32>(&[
            &self.small_face_allow,
            &self.teeth_lock,
            &self.solid_occ,
            &self.bg_pure,
            &self.eyewear.glasses_lock,
            &self.eyewear.glasses_bin,
            self.eyewear.eye_glasses_lock.as_deref().unwrap_or_default(),
        ]) + self.hand_pin_mask.len();
        let Some(shape) = &self.shapes else {
            return common;
        };
        common
            + bytes::<f32>(&[
                &shape.contour_allow,
                &shape.jaw.face_slim_allow,
                &shape.jaw.head_narrow_keep,
                &shape.head.face_core_lock,
                &shape.head.head_allow,
                &shape.cheek.allow,
                &shape.cheek.source_keep,
                &shape.fluency.allow,
                &shape.fluency.source_keep,
                &shape.person_fg,
                &shape.organ_lock,
                &shape.hair_map,
                &shape.eye_lock,
                &shape.eyes_raw,
                &shape.brow_lock,
                &shape.bg_lock,
                &shape.face_skin_map,
                &shape.chin_occ,
                &shape.chin_material,
                &shape.hand_occ_keep,
                &shape.face_slim_src_keep,
                &shape.hand_soft,
                &shape.headwear,
            ])
            + bytes::<u8>(&[
                &shape.jaw.face_slim_pin,
                &shape.jaw.jaw_keep,
                &shape.jaw.lift_contact,
            ])
    }
}
