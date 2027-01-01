use super::{lut::tables, MoistureParams};
use crate::passes::portrait_beauty::resource_plan::MaskCoverage;
use anyhow::{ensure, Result};
#[derive(Clone, Debug)]
pub struct BufferImage {
    pub width: u32,
    pub height: u32,
    pub words: u32,
    pub first: usize,
    pub last: usize,
    pub slot: usize,
}
impl BufferImage {
    pub fn bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * u64::from(self.words) * 4
    }
}
#[derive(Clone, Debug)]
pub struct BufferSlot {
    pub bytes: u64,
}
#[derive(Clone, Debug)]
pub(super) struct Stage {
    pub module: usize,
    pub entry: &'static str,
    pub level: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub inputs: [Option<usize>; 6],
    pub output: Option<usize>,
}
#[derive(Clone, Debug)]
pub struct MoisturePlan {
    pub width: u32,
    pub height: u32,
    pub padded: [u32; 2],
    // The packed pyramid follows the source axes. Public extents and textures
    // stay in display order so rotating a non-square image uses the same bytes.
    pub(crate) orientation: u32,
    pub(super) phase: [u32; 2],
    pub images: Vec<BufferImage>,
    pub slots: Vec<BufferSlot>,
    pub(super) stages: Vec<Stage>,
}
impl MoisturePlan {
    pub fn new(
        width: u32,
        height: u32,
        p: &MoistureParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        Self::for_canvas([width, height], [width, height], [0, 0], None, p, coverage)
    }

    pub(crate) fn for_canvas(
        [width, height]: [u32; 2],
        canvas: [u32; 2],
        origin: [u32; 2],
        crop_affine: Option<[f32; 6]>,
        p: &MoistureParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        p.validate()?;
        ensure!(width > 0 && height > 0, "S3 moisture empty canvas");
        ensure!(
            width.max(height) <= 16384 && u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 moisture source envelope exceeded"
        );
        // A mirror or quarter-turn changes which end of a display axis
        // anchors the even taps. Arbitrary straighten angles stay in display
        // order. The grid must not switch on the face when the independent
        // body slider is raised. Bits 0/1 reverse display x/y, bit 2 transposes.
        let orientation = match crop_affine {
            Some([a, b, _, d, e, _]) if !p.is_identity() => {
                let tol = a.abs().max(b.abs()).max(d.abs()).max(e.abs()) * 1e-6;
                if a.abs() <= tol && e.abs() <= tol && b.abs() > tol && d.abs() > tol {
                    4 | u32::from(d < 0.) | (u32::from(b < 0.) << 1)
                } else if b.abs() <= tol && d.abs() <= tol {
                    u32::from(a < 0.) | (u32::from(e < 0.) << 1)
                } else {
                    0
                }
            }
            _ => 0,
        };
        // A reversed window may end on an arbitrary pan coordinate. Extend
        // the leading halo to the preceding global 64px pyramid boundary.
        let phase = std::array::from_fn(|i| {
            if orientation == 0 {
                0
            } else if orientation & (1 << i) == 0 {
                origin[i] % 64
            } else {
                canvas[i].saturating_sub(origin[i]).saturating_sub([width, height][i]) % 64
            }
        });
        let mut plan = Self {
            width,
            height,
            orientation,
            phase,
            padded: [(width + phase[0]).div_ceil(64) * 64, (height + phase[1]).div_ceil(64) * 64],
            images: vec![],
            slots: vec![],
            stages: vec![],
        };
        if p.is_identity() || coverage == MaskCoverage::Empty {
            return Ok(plan);
        }
        let mut original = [0usize; 5];
        let mut masks = [None; 5];
        for lv in 0..5 {
            let w = plan.padded[0] >> lv;
            let h = plan.padded[1] >> lv;
            let id = plan.image(w, h, 2);
            original[lv] = id;
            plan.stage(
                0,
                if lv == 0 { "build" } else { "down" },
                lv as u32,
                0,
                w,
                h,
                if lv == 0 {
                    [None; 6]
                } else {
                    [Some(original[lv - 1]), None, None, None, None, None]
                },
                Some(id),
            );
        }
        for lv in 1..5 {
            let w = plan.padded[0] >> lv;
            let h = plan.padded[1] >> lv;
            let init = plan.image(w, h, 1);
            let refined = plan.image(w, h, 1);
            let final_mask = plan.image(w, h, 1);
            plan.stage(
                1,
                "init",
                lv as u32,
                0,
                w,
                h,
                [
                    Some(original[lv]),
                    Some(original[if lv == 4 { 4 } else { lv + 1 }]),
                    None,
                    None,
                    None,
                    None,
                ],
                Some(init),
            );
            plan.stage(
                1,
                "refine",
                lv as u32,
                0,
                w,
                h,
                [Some(init), None, None, None, None, None],
                Some(refined),
            );
            plan.stage(
                1,
                "clean",
                lv as u32,
                0,
                w,
                h,
                [Some(refined), None, None, None, None, None],
                Some(final_mask),
            );
            masks[lv] = Some(final_mask);
        }
        let lv = 4;
        let w = plan.padded[0] >> lv;
        let h = plan.padded[1] >> lv;
        let first = plan.image(w, h, 2);
        plan.stage(
            2,
            "top",
            4,
            0,
            w,
            h,
            [Some(original[4]), None, None, None, None, None],
            Some(first),
        );
        let direction = plan.direction(first, masks[4].unwrap(), 4);
        let mut processed = plan.image(w, h, 2);
        plan.stage(
            2,
            "directed",
            4,
            0,
            w,
            h,
            [
                Some(original[4]),
                Some(original[4]),
                Some(first),
                None,
                masks[4],
                Some(direction),
            ],
            Some(processed),
        );
        for lv in (1..4).rev() {
            let w = plan.padded[0] >> lv;
            let h = plan.padded[1] >> lv;
            let mut current = original[lv];
            if lv >= 2 {
                let dir = plan.direction(current, masks[lv].unwrap(), lv);
                current = plan.image(w, h, 2);
                plan.stage(
                    2,
                    "directed",
                    lv as u32,
                    1,
                    w,
                    h,
                    [
                        Some(original[lv]),
                        Some(original[lv + 1]),
                        Some(original[lv]),
                        None,
                        masks[lv],
                        Some(dir),
                    ],
                    Some(current),
                );
            }
            let next = plan.image(w, h, 2);
            plan.stage(
                3,
                "up",
                lv as u32,
                0,
                w,
                h,
                [
                    Some(original[lv]),
                    Some(current),
                    Some(original[lv + 1]),
                    Some(processed),
                    masks[lv],
                    None,
                ],
                Some(next),
            );
            processed = next;
        }
        plan.stage(
            3,
            "finish",
            0,
            0,
            width,
            height,
            [
                Some(original[0]),
                Some(original[1]),
                Some(processed),
                Some(processed),
                None,
                None,
            ],
            None,
        );
        plan.allocate();
        Ok(plan)
    }
    fn image(&mut self, w: u32, h: u32, words: u32) -> usize {
        let id = self.images.len();
        self.images.push(BufferImage {
            width: w,
            height: h,
            words,
            first: usize::MAX,
            last: 0,
            slot: 0,
        });
        id
    }
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        module: usize,
        entry: &'static str,
        level: u32,
        flags: u32,
        width: u32,
        height: u32,
        inputs: [Option<usize>; 6],
        output: Option<usize>,
    ) {
        let index = self.stages.len();
        for id in inputs.into_iter().flatten().chain(output) {
            let image = &mut self.images[id];
            image.first = image.first.min(index);
            image.last = image.last.max(index);
        }
        self.stages.push(Stage {
            module,
            entry,
            level,
            flags,
            width,
            height,
            inputs,
            output,
        });
    }
    fn direction(&mut self, source: usize, mask: usize, level: usize) -> usize {
        let (w, h) = (self.images[source].width, self.images[source].height);
        let init = self.image(w, h, 1);
        self.stage(
            2,
            "direction",
            level as u32,
            0,
            w,
            h,
            [Some(source), None, None, None, Some(mask), None],
            Some(init),
        );
        if tables().levels[level][1] == 0 && w >= 5 && h >= 5 {
            let out = self.image(w, h, 1);
            self.stage(
                2,
                "majority",
                level as u32,
                0,
                w,
                h,
                [Some(init), None, None, None, Some(mask), None],
                Some(out),
            );
            out
        } else {
            init
        }
    }
    fn allocate(&mut self) {
        let mut order: Vec<_> = (0..self.images.len()).collect();
        order.sort_by_key(|id| self.images[*id].first);
        let mut ends: Vec<usize> = vec![];
        for id in order {
            let image = &self.images[id];
            let bytes = image.bytes();
            let slot = (0..ends.len())
                .filter(|i| ends[*i] < image.first)
                .min_by_key(|i| self.slots[*i].bytes.abs_diff(bytes));
            let slot = slot.unwrap_or_else(|| {
                ends.push(0);
                self.slots.push(BufferSlot { bytes });
                ends.len() - 1
            });
            self.slots[slot].bytes = self.slots[slot].bytes.max(bytes);
            ends[slot] = image.last;
            self.images[id].slot = slot;
        }
    }
    /// Local convolution/filter support radius (<= 191 px at level 0) with local x>>1
    /// next-level guide indexing across the 64-aligned 5-level pyramid.
    pub fn local_filter_radius(&self) -> u32 {
        if self.is_identity() {
            0
        } else {
            191
        }
    }
    pub fn dependency(&self)->MoistureDependency {if self.is_identity() {MoistureDependency::Identity} else {MoistureDependency::FullCanvasOriginalPyramidGuide {local_filter_radius:191,pyramid_phase:64}}}
    pub fn requires_full_canvas(&self)->bool {!self.is_identity()}
    pub fn asset_bytes(&self)->u64 {if self.is_identity() {0} else {super::MOISTURE_TABLE_BYTES}}
    pub fn temporary_bytes(&self) -> u64 {
        self.slots.iter().map(|s| s.bytes).sum()
    }
    /// Readonly native ORIGINAL packed YUV build/down schedule, before mask/filter stages.
    pub fn original_pyramid_stages(&self) -> impl Iterator<Item = (&'static str, u32, &BufferImage)> {
        self.stages.iter().take(5).map(|s| (s.entry, s.level, &self.images[s.output.unwrap()]))
    }
    /// Readonly complete native DAG, including repeated directed passes. The tuple
    /// is (module, entry, level, flags, extent, image inputs, image output).
    pub fn stage_metadata(&self) -> impl ExactSizeIterator<Item = (usize, &'static str, u32, u32, [u32; 2], [Option<usize>; 6], Option<usize>)> + '_ {
        self.stages.iter().map(|s| (s.module, s.entry, s.level, s.flags, [s.width, s.height], s.inputs, s.output))
    }
    pub fn dispatches(&self) -> usize {
        self.stages.len()
    }
    pub fn is_identity(&self) -> bool {
        self.stages.is_empty()
    }
}
/// Complete dependency class, not a tile halo estimate.
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub enum MoistureDependency {Identity,FullCanvasOriginalPyramidGuide {local_filter_radius:u32,pyramid_phase:u32}}
pub struct MoistureResources<'a> {
    pub buffers: Vec<&'a wgpu::Buffer>,
    pub tables:&'a wgpu::Buffer,
    pub table_revision:u64,
}
impl MoistureResources<'_> {
    pub(super) fn validate(&self, p: &MoisturePlan) -> Result<()> {
        ensure!(self.table_revision>0&&self.tables.size()==super::MOISTURE_TABLE_BYTES&&self.tables.usage().contains(wgpu::BufferUsages::STORAGE),"S3 moisture missing/invalid fixed tables");
        ensure!(self.buffers.iter().all(|buffer|*buffer!=self.tables),"S3 moisture fixed tables alias writable scratch");
        ensure!(
            self.buffers.len() == p.slots.len(),
            "S3 moisture physical buffer count mismatch"
        );
        for (buffer, slot) in self.buffers.iter().zip(&p.slots) {
            ensure!(
                buffer.size() >= slot.bytes && buffer.usage().contains(wgpu::BufferUsages::STORAGE),
                "S3 moisture packed buffer capacity/usage mismatch"
            );
        }
        for a in 0..p.images.len() {
            for b in a + 1..p.images.len() {
                let x = &p.images[a];
                let y = &p.images[b];
                if x.first <= y.last && y.first <= x.last {
                    ensure!(
                        self.buffers[x.slot] != self.buffers[y.slot],
                        "S3 moisture live images alias"
                    );
                }
            }
        }
        Ok(())
    }
}
