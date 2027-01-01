//! Per-analysis semantic mask cache (tight-bbox 12 MiB soft-budget `CroppedPlane` LRU, coarse
//! 16×16 tile occupancy maps, skin-union bitmask LRU) and `FrameViewport` coordinate projection.

use crate::masks::OutputToSourceMapper;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::{LocalToneSemantic, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS};
use pm_cache::{ByteBudgetLru, SmallLru};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use pm_render_contract::semantics::{Bank, FACE_PROTECTION};

const OVL_TILE: usize = 16;
const SKIN_UNION_CACHE_LIMIT: usize = 4;
/// Soft byte budget (12 MiB) for extracted `CroppedPlane` entries; an oversized single plane is
/// retained (as the sole entry) rather than rejected or dropped, matching original behavior.
const SEMANTIC_PLANE_CACHE_MAX_BYTES: usize = 12 * 1024 * 1024;
const OVERLAY_ANALYSIS_REGISTRY_LIMIT: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotSelection {
    All,
    Selected(usize),
    Unmapped,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PlaneKey {
    slot: usize,
    sem: usize,
    skin_picker: bool,
}

// Reject spill from BodySkin/NeckSkin inside the same owner's facial features
// and across foreground edges. Apply the soft mask before bilinear sampling.
fn picker_coverage(bank: Bank<'_>, i: usize, slot: usize, sem: usize) -> u8 {
    let pixel = bank.slot(i, slot);
    let skin = pixel[sem];
    if skin == 0 {
        return 0;
    }
    let mut protect = bank
        .background(i)
        .max(pixel[LocalToneSemantic::Hair.as_usize()])
        .max(pixel[LocalToneSemantic::Clothes.as_usize()]);
    for feature in FACE_PROTECTION {
        protect = protect.max(pixel[feature.as_usize()]);
    }
    ((u16::from(skin) * u16::from(255 - protect) + 127) / 255) as u8
}

/// Tight bounding-box crop of a single `(slot, semantic)` mask plane from `local_tone_bank`.
/// Every pixel outside `[x0..x0+w, y0..y0+h]` is guaranteed `0` by `build_semantic_bounds`, so
/// cropped storage is bit-exact with full-frame planes while cutting memory & extraction cost 10-1000x.
pub(super) struct CroppedPlane {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    data: Vec<u8>,
}

impl CroppedPlane {
    #[inline]
    fn get(&self, x: usize, y: usize) -> u8 {
        let lx = x.wrapping_sub(self.x0);
        let ly = y.wrapping_sub(self.y0);
        if lx < self.w && ly < self.h {
            self.data[ly * self.w + lx]
        } else {
            0
        }
    }

    #[inline]
    fn sample_corners(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> (u8, u8, u8, u8) {
        let x_end = self.x0 + self.w;
        let y_end = self.y0 + self.h;
        if x1 < self.x0 || x0 >= x_end || y1 < self.y0 || y0 >= y_end {
            return (0, 0, 0, 0);
        }
        if x0 >= self.x0 && x1 < x_end && y0 >= self.y0 && y1 < y_end {
            let lx0 = x0 - self.x0;
            let lx1 = x1 - self.x0;
            let r0 = (y0 - self.y0) * self.w;
            let r1 = (y1 - self.y0) * self.w;
            (
                self.data[r0 + lx0],
                self.data[r0 + lx1],
                self.data[r1 + lx0],
                self.data[r1 + lx1],
            )
        } else {
            (
                self.get(x0, y0),
                self.get(x1, y0),
                self.get(x0, y1),
                self.get(x1, y1),
            )
        }
    }
}

/// Precomputed per-slot tight normalized bounds `[u0, v0, u1, v1]` for all 17 semantics in one
/// `PhotoAnalysis::local_tone_bank`. Cached per immutable `Arc<PhotoAnalysis>` via `Weak` owner
/// verification so repeated frames pay ~0.001ms with zero ABA or in-place mutation risk.
pub(super) struct CachedSemanticBounds {
    /// `slot_mask[sem]` has bit `slot` set iff channel `(slot, sem)` has any non-zero byte.
    pub(super) slot_mask: [u64; LOCAL_TONE_SEMANTICS],
    /// `bounds[slot][sem]` is `[min_x, min_y, max_x, max_y]` in proxy pixels (`min_x > max_x` if empty).
    bounds: [[[u32; 4]; LOCAL_TONE_SEMANTICS]; LOCAL_TONE_PERSON_SLOTS],
    /// Soft byte-budgeted LRU (12 MiB soft budget; retains an oversized single entry rather than
    /// rejecting/dropping it) of extracted contiguous 1-byte-per-pixel semantic planes.
    planes: Mutex<ByteBudgetLru<PlaneKey, Arc<CroppedPlane>>>,
    /// Memory-bounded LRU (max 4 slot masks) of per-pixel `(FaceSkin | BodySkin | NeckSkin)`
    /// plane bitmasks (`u16`) + coarse 16×16 tile occupancy.
    skin_union: Mutex<SmallLru<u64, Arc<(Vec<u16>, Vec<u8>)>>>,
    pw: usize,
    ph: usize,
    tw: usize,
    th: usize,
}

impl CachedSemanticBounds {
    pub(super) fn skin_union_and_tiles(
        &self,
        bank: Bank<'_>,
        skin_slots: u64,
    ) -> Arc<(Vec<u16>, Vec<u8>)> {
        let key = skin_slots;
        let hit = {
            let mut guard = self
                .skin_union
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            guard.get(&key).cloned()
        };
        if let Some(hit) = hit {
            return hit;
        }
        let n = self.pw * self.ph;
        let mut masks = vec![0u16; n];
        let mut tiles = vec![0u8; self.tw * self.th];
        let mut plane_idx = 0u32;
        for &sem in &[
            LocalToneSemantic::FaceSkin as usize,
            LocalToneSemantic::BodySkin as usize,
            LocalToneSemantic::NeckSkin as usize,
        ] {
            let mut bits = self.slot_mask[sem] & skin_slots;
            while bits != 0 {
                let slot = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let plane = self.plane(bank, slot, sem, true);
                let bit = 1u16 << plane_idx;
                plane_idx += 1;
                for ly in 0..plane.h {
                    let y = plane.y0 + ly;
                    let trow = (y / OVL_TILE) * self.tw;
                    let dst_row = y * self.pw;
                    let src_row = ly * plane.w;
                    for lx in 0..plane.w {
                        if plane.data[src_row + lx] != 0 {
                            let x = plane.x0 + lx;
                            masks[dst_row + x] |= bit;
                            tiles[trow + (x / OVL_TILE)] = 1;
                        }
                    }
                }
            }
        }
        let built = Arc::new((masks, tiles));
        let (result, evicted, unused_built) = {
            let mut guard = self
                .skin_union
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some(existing) = guard.get(&key).cloned() {
                (existing, None, Some(built))
            } else {
                let evicted = guard.insert(key, built.clone());
                (built, evicted, None)
            }
        };
        drop(evicted);
        drop(unused_built);
        result
    }

    #[inline]
    pub(super) fn tile_any_nonzero(
        &self,
        tiles: &[u8],
        u_min: f32,
        v_min: f32,
        u_max: f32,
        v_max: f32,
    ) -> bool {
        let pw_f = self.pw as f32;
        let ph_f = self.ph as f32;
        let fx0 = (u_min * pw_f - 0.5)
            .clamp(0.0, (self.pw - 1) as f32)
            .floor() as usize;
        let fx1 = ((u_max * pw_f - 0.5)
            .clamp(0.0, (self.pw - 1) as f32)
            .floor() as usize
            + 1)
            .min(self.pw - 1);
        let fy0 = (v_min * ph_f - 0.5)
            .clamp(0.0, (self.ph - 1) as f32)
            .floor() as usize;
        let fy1 = ((v_max * ph_f - 0.5)
            .clamp(0.0, (self.ph - 1) as f32)
            .floor() as usize
            + 1)
            .min(self.ph - 1);
        let tx0 = fx0 / OVL_TILE;
        let tx1 = fx1 / OVL_TILE;
        let ty0 = fy0 / OVL_TILE;
        let ty1 = fy1 / OVL_TILE;
        for ty in ty0..=ty1 {
            let row = ty * self.tw;
            for tx in tx0..=tx1 {
                if tiles[row + tx] != 0 {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn slots_and_bounds(
        &self,
        sems: &[usize],
        selection: SlotSelection,
    ) -> (u64, Option<[f32; 4]>) {
        let allowed_mask = match selection {
            SlotSelection::Selected(s) if s < LOCAL_TONE_PERSON_SLOTS => 1u64 << s,
            SlotSelection::Selected(_) | SlotSelection::Unmapped => return (0, None),
            SlotSelection::All => u64::MAX,
        };
        let mut active_slots = 0u64;
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for &sem in sems {
            let sm = self.slot_mask[sem] & allowed_mask;
            active_slots |= sm;
            let mut bits = sm;
            while bits != 0 {
                let slot = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let b = self.bounds[slot][sem];
                if b[0] <= b[2] {
                    min_x = min_x.min(b[0]);
                    min_y = min_y.min(b[1]);
                    max_x = max_x.max(b[2]);
                    max_y = max_y.max(b[3]);
                }
            }
        }
        if active_slots == 0 || min_x > max_x {
            return (0, None);
        }
        let inv_w = 1.0 / self.pw.max(1) as f32;
        let inv_h = 1.0 / self.ph.max(1) as f32;
        let u0 = ((min_x as f32 - 1.0) * inv_w).clamp(0.0, 1.0);
        let v0 = ((min_y as f32 - 1.0) * inv_h).clamp(0.0, 1.0);
        let u1 = ((max_x as f32 + 2.0) * inv_w).clamp(0.0, 1.0);
        let v1 = ((max_y as f32 + 2.0) * inv_h).clamp(0.0, 1.0);
        (active_slots, Some([u0, v0, u1, v1]))
    }

    fn plane(
        &self,
        bank: Bank<'_>,
        slot: usize,
        sem: usize,
        skin_picker: bool,
    ) -> Arc<CroppedPlane> {
        let b = self.bounds[slot][sem];
        if b[0] > b[2] || b[1] > b[3] {
            return Arc::new(CroppedPlane {
                x0: 0,
                y0: 0,
                w: 0,
                h: 0,
                data: Vec::new(),
            });
        }
        let key = PlaneKey {
            slot,
            sem,
            skin_picker,
        };
        ByteBudgetLru::get_or_insert_with(&self.planes, key, || {
            let x0 = b[0] as usize;
            let y0 = b[1] as usize;
            let w = (b[2] as usize).saturating_sub(x0) + 1;
            let h = (b[3] as usize).saturating_sub(y0) + 1;
            let n = w * h;
            let mut data = Vec::with_capacity(n);
            let ch = slot * LOCAL_TONE_SEMANTICS + sem;
            for y in y0..y0 + h {
                let row_base = y * self.pw + x0;
                for x in 0..w {
                    data.push(if skin_picker {
                        picker_coverage(bank, row_base + x, slot, sem)
                    } else {
                        bank.byte(row_base + x, ch)
                    });
                }
            }
            (Arc::new(CroppedPlane { x0, y0, w, h, data }), n)
        })
    }

    pub(super) fn collect_planes(
        &self,
        bank: Bank<'_>,
        sem: usize,
        active_slots: u64,
    ) -> Vec<Arc<CroppedPlane>> {
        self.collect(bank, sem, active_slots, false)
    }

    pub(super) fn collect_picker_planes(
        &self,
        bank: Bank<'_>,
        sem: usize,
        active_slots: u64,
    ) -> Vec<Arc<CroppedPlane>> {
        self.collect(bank, sem, active_slots, true)
    }

    fn collect(
        &self,
        bank: Bank<'_>,
        sem: usize,
        active_slots: u64,
        skin_picker: bool,
    ) -> Vec<Arc<CroppedPlane>> {
        let mut out = Vec::with_capacity(active_slots.count_ones() as usize);
        let mut bits = active_slots;
        while bits != 0 {
            let slot = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out.push(self.plane(bank, slot, sem, skin_picker));
        }
        out
    }
}

#[derive(Clone)]
struct WeakAnalysisOwner {
    ptr: usize,
    weak: Weak<PhotoAnalysis>,
}

impl WeakAnalysisOwner {
    fn from_arc(analysis: &Arc<PhotoAnalysis>) -> Self {
        Self {
            ptr: Arc::as_ptr(analysis) as usize,
            weak: Arc::downgrade(analysis),
        }
    }

    fn is_dead(&self) -> bool {
        self.weak.strong_count() == 0
    }
}

impl PartialEq for WeakAnalysisOwner {
    fn eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr && self.weak.ptr_eq(&other.weak)
    }
}

type OverlayAnalysisCell = Arc<OnceLock<Arc<CachedSemanticBounds>>>;
type OverlayAnalysisRegistry = SmallLru<WeakAnalysisOwner, OverlayAnalysisCell>;

static OVERLAY_ANALYSIS_REGISTRY: OnceLock<Mutex<OverlayAnalysisRegistry>> = OnceLock::new();

fn prune_dead_analysis_owners(guard: &mut OverlayAnalysisRegistry) -> Vec<OverlayAnalysisCell> {
    if !guard.iter().any(|(owner, _)| owner.is_dead()) {
        return Vec::new();
    }
    let dead_keys: Vec<WeakAnalysisOwner> = guard
        .iter()
        .filter(|(owner, _)| owner.is_dead())
        .map(|(owner, _)| owner.clone())
        .collect();
    let mut pruned = Vec::with_capacity(dead_keys.len());
    for dead in &dead_keys {
        if let Some(cell) = guard.remove(dead) {
            pruned.push(cell);
        }
    }
    pruned
}

/// Register an immutable `Arc<PhotoAnalysis>` so repeated overlay passes hit its exact
/// semantic bounds/planes in O(1) via `Weak::upgrade` + `ptr::eq` (zero ABA/mutation risk).
pub(crate) fn register_analysis_handle(analysis: &Arc<PhotoAnalysis>) {
    let reg = OVERLAY_ANALYSIS_REGISTRY
        .get_or_init(|| Mutex::new(SmallLru::new(OVERLAY_ANALYSIS_REGISTRY_LIMIT)));
    let key = WeakAnalysisOwner::from_arc(analysis);
    let (pruned, evicted) = {
        let mut guard = reg.lock().unwrap_or_else(|poison| poison.into_inner());
        let pruned = prune_dead_analysis_owners(&mut guard);
        let evicted = if guard.get(&key).is_some() {
            None
        } else {
            guard.insert(key, Arc::new(OnceLock::new()))
        };
        (pruned, evicted)
    };
    drop(pruned);
    drop(evicted);
}

fn build_semantic_bounds(bank: Bank<'_>, pw: usize, ph: usize) -> Arc<CachedSemanticBounds> {
    let mut slot_mask = [0u64; LOCAL_TONE_SEMANTICS];
    let mut bounds =
        [[[u32::MAX, u32::MAX, 0, 0]; LOCAL_TONE_SEMANTICS]; LOCAL_TONE_PERSON_SLOTS];
    for slot in 0..bank.slots() {
        let [l, t, r, b] = bank.rect(slot);
        let sb = &mut bounds[slot];
        let bit = 1u64 << slot;
        for y in t..b {
            let yu = y as u32;
            for x in l..r {
                let xu = x as u32;
                let pixel = bank.slot(y * pw + x, slot);
                for sem in 0..LOCAL_TONE_SEMANTICS {
                    if pixel[sem] != 0 {
                        slot_mask[sem] |= bit;
                        let b = &mut sb[sem];
                        if xu < b[0] {
                            b[0] = xu;
                        }
                        if yu < b[1] {
                            b[1] = yu;
                        }
                        if xu > b[2] {
                            b[2] = xu;
                        }
                        if yu > b[3] {
                            b[3] = yu;
                        }
                    }
                }
            }
        }
    }
    let planes = Mutex::new(ByteBudgetLru::new(SEMANTIC_PLANE_CACHE_MAX_BYTES));
    let tw = pw.div_ceil(OVL_TILE);
    let th = ph.div_ceil(OVL_TILE);
    Arc::new(CachedSemanticBounds {
        slot_mask,
        bounds,
        planes,
        skin_union: Mutex::new(SmallLru::new(SKIN_UNION_CACHE_LIMIT)),
        pw,
        ph,
        tw,
        th,
    })
}

pub(super) fn cached_semantic_bounds_for_analysis(
    analysis: &PhotoAnalysis,
    bank: Bank<'_>,
    pw: usize,
    ph: usize,
) -> Arc<CachedSemanticBounds> {
    if let Some(reg) = OVERLAY_ANALYSIS_REGISTRY.get() {
        let (cell, pruned) = {
            let mut guard = reg.lock().unwrap_or_else(|poison| poison.into_inner());
            let pruned = prune_dead_analysis_owners(&mut guard);
            let matched = guard.iter().find_map(|(owner, _)| {
                let live = owner.weak.upgrade()?;
                if std::ptr::eq(live.as_ref(), analysis)
                    && live.proxy_width as usize == pw
                    && live.proxy_height as usize == ph
                    && live.local_tone_bank.as_deref().is_some_and(|b| std::ptr::eq(b, bank.bytes()))
                {
                    Some(owner.clone())
                } else {
                    None
                }
            });
            let cell = matched.and_then(|key| guard.get(&key).cloned());
            (cell, pruned)
        };
        drop(pruned);
        if let Some(cell) = cell {
            return cell
                .get_or_init(|| build_semantic_bounds(bank, pw, ph))
                .clone();
        }
    }
    // Unregistered borrowed `&PhotoAnalysis` (e.g. stack-local or mutated test fixture):
    // build locally without cross-call pointer caching so ABA / mutation can never happen.
    build_semantic_bounds(bank, pw, ph)
}

#[inline]
pub(super) fn face_slot_mask(
    analysis: &PhotoAnalysis,
    face_idx: usize,
    allowed_slots: u64,
) -> u64 {
    let faces = analysis.slot_faces();
    if let Some(slot) = faces.iter().position(|&f| f == face_idx as i32) {
        (1u64 << slot) & allowed_slots
    } else if faces.iter().all(|&f| f < 0) && analysis.context.faces.len() <= 1 && allowed_slots.is_power_of_two() {
        allowed_slots
    } else {
        0
    }
}

#[inline]
pub(super) fn sample_planes_at(
    planes: &[Arc<CroppedPlane>],
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    tx: f32,
    ty: f32,
) -> f32 {
    let mut best = 0.0f32;
    let itx = 1.0 - tx;
    let ity = 1.0 - ty;
    for plane in planes {
        let (b00, b10, b01, b11) = plane.sample_corners(x0, y0, x1, y1);
        if (b00 | b10 | b01 | b11) == 0 {
            continue;
        }
        if (b00 & b10 & b01 & b11) == 255 {
            return 1.0;
        }
        let top = (b00 as f32 / 255.0) * itx + (b10 as f32 / 255.0) * tx;
        let bottom = (b01 as f32 / 255.0) * itx + (b11 as f32 / 255.0) * tx;
        let val = top * ity + bottom * ty;
        if val > best {
            best = val;
        }
    }
    best
}

#[inline]
pub(super) fn sample_planes_masked_at(
    planes: &[Arc<CroppedPlane>],
    mut active_bits: u16,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    tx: f32,
    ty: f32,
) -> f32 {
    let mut best = 0.0f32;
    let itx = 1.0 - tx;
    let ity = 1.0 - ty;
    while active_bits != 0 {
        let p = active_bits.trailing_zeros() as usize;
        active_bits &= active_bits - 1;
        let (b00, b10, b01, b11) = planes[p].sample_corners(x0, y0, x1, y1);
        if (b00 | b10 | b01 | b11) == 0 {
            continue;
        }
        if (b00 & b10 & b01 & b11) == 255 {
            return 1.0;
        }
        let top = (b00 as f32 / 255.0) * itx + (b10 as f32 / 255.0) * tx;
        let bottom = (b01 as f32 / 255.0) * itx + (b11 as f32 / 255.0) * tx;
        let val = top * ity + bottom * ty;
        if val > best {
            best = val;
        }
    }
    best
}

#[inline]
pub(super) fn plane_bilinear_coords(
    pw: usize,
    ph: usize,
    u: f32,
    v: f32,
) -> (usize, usize, usize, usize, f32, f32) {
    let fx = (u * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
    let fy = (v * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
    (x0, y0, x1, y1, fx - x0 as f32, fy - y0 as f32)
}

/// Output frame/region viewport and coordinate projection context shared by overlay passes.
pub(super) struct FrameViewport {
    fw: usize,
    fh: usize,
    pub(super) pw: usize,
    pub(super) ph: usize,
    ox_f: f32,
    oy_f: f32,
    reg_wf: f32,
    reg_hf: f32,
    full_wf: f32,
    full_hf: f32,
    pub(super) src_wf: f32,
    pub(super) src_hf: f32,
    pub(super) mapper: OutputToSourceMapper,
    has_mapper: bool,
}

impl FrameViewport {
    pub(super) fn new(
        frame_w: u32,
        frame_h: u32,
        origin_x: u32,
        origin_y: u32,
        region_w: u32,
        region_h: u32,
        full_w: u32,
        full_h: u32,
        analysis: &PhotoAnalysis,
        mapper: OutputToSourceMapper,
    ) -> Self {
        let has_mapper = !mapper.is_identity();
        Self {
            fw: frame_w as usize,
            fh: frame_h as usize,
            pw: analysis.proxy_width as usize,
            ph: analysis.proxy_height as usize,
            ox_f: origin_x as f32,
            oy_f: origin_y as f32,
            reg_wf: region_w.max(1) as f32,
            reg_hf: region_h.max(1) as f32,
            full_wf: full_w.max(1) as f32,
            full_hf: full_h.max(1) as f32,
            src_wf: analysis.source_width.max(1) as f32,
            src_hf: analysis.source_height.max(1) as f32,
            mapper,
            has_mapper,
        }
    }

    #[inline]
    pub(super) fn row_bytes(&self) -> usize {
        self.fw * 4
    }

    #[inline]
    pub(super) fn pixel_u(&self, x: usize) -> f32 {
        (self.ox_f + (x as f32 + 0.5) * (self.reg_wf / self.fw as f32)) / self.full_wf
    }

    #[inline]
    pub(super) fn pixel_v(&self, y: usize) -> f32 {
        (self.oy_f + (y as f32 + 0.5) * (self.reg_hf / self.fh as f32)) / self.full_hf
    }

    /// Project a normalized source bounding box `[u0, v0, u1, v1]` into current output frame pixel
    /// bounds `(fx0, fx1, fy0, fy1)`. Uses `OutputToSourceMapper::fast_project_source_rect_norm`
    /// when nonlinear geometry/warps are active so localized overlays never fall back to full-frame scans.
    pub(super) fn project_source_box_to_frame(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
    ) -> (usize, usize, usize, usize) {
        let (ou0, ov0, ou1, ov1, pad_px) = if !self.has_mapper {
            (u0, v0, u1, v1, 0.0f32)
        } else {
            match self.mapper.fast_project_source_rect_norm(u0, v0, u1, v1) {
                Ok(Some([l, t, r, b])) => (l, t, r, b, 3.0f32),
                Ok(None) => return (0, 0, 0, 0),
                Err(_) => return (0, self.fw, 0, self.fh),
            }
        };
        let fx0 = (((ou0 * self.full_wf - self.ox_f) * self.fw as f32 / self.reg_wf) - pad_px)
            .floor()
            .max(0.0) as usize;
        let fx1 = (((ou1 * self.full_wf - self.ox_f) * self.fw as f32 / self.reg_wf) + pad_px)
            .ceil()
            .min(self.fw as f32) as usize;
        let fy0 = (((ov0 * self.full_hf - self.oy_f) * self.fh as f32 / self.reg_hf) - pad_px)
            .floor()
            .max(0.0) as usize;
        let fy1 = (((ov1 * self.full_hf - self.oy_f) * self.fh as f32 / self.reg_hf) + pad_px)
            .ceil()
            .min(self.fh as f32) as usize;
        if fx0 >= fx1 || fy0 >= fy1 {
            (0, 0, 0, 0)
        } else {
            (fx0, fx1, fy0, fy1)
        }
    }
}
