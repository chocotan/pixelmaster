use super::Uniform;
use anyhow::{ensure, Result};
use pm_render_contract::{BayerMetadata, MappingDescriptor};
use wgpu::util::DeviceExt;

pub const MAX_REGION_EDGE: u32 = 1024;
pub(super) const INPUT_BYTES: u64 = 4 * 512 * 512 * 4;
pub(super) const PREDICTION_BYTES: u64 = 3 * 1024 * 1024 * 4;
const RAW_BYTES: u64 = 1024 * 1024 * 2;
const PARTIAL_BYTES: u64 = (1024 * 12 + 4) * 4;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RawJobKey {
    pub source_id: u64,
    pub source_revision: u64,
    pub ai_revision: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourcePlan {
    pub raw_bytes: u64,
    pub pattern_bytes: u64,
    pub input_bytes: u64,
    pub prediction_bytes: u64,
    pub finished_bytes: u64,
    pub accumulator_bytes: u64,
    pub base_bytes: u64,
    pub cleaned_bytes: u64,
    pub blended_bytes: u64,
    pub scratch_bytes: u64,
    /// All owned GPU data, including uniform/partials/gain, excluding drivers and readback.
    pub total_bytes: u64,
    /// One reusable staging allocation suffices; caller must reserve this separately.
    pub readback_bytes: u64,
}
#[derive(Clone, Debug)]
pub struct PreparedRaw {
    pub(super) descriptor: MappingDescriptor,
    pub(super) metadata: BayerMetadata,
    pub(super) uniform: Uniform,
    pub(super) indices: Vec<usize>,
    pub(super) grid: Vec<[u32; 2]>,
    pub(super) plan: ResourcePlan,
}
impl PreparedRaw {
    /// `roi` is relative to metadata.crop in oriented developed coordinates.
    /// The inverse-oriented accumulator window bounds memory independently of sensor size.
    pub fn new(
        descriptor: MappingDescriptor,
        metadata: &BayerMetadata,
        roi: [u32; 4],
    ) -> Result<Self> {
        metadata.validate(descriptor)?;
        let [x, y, w, h] = roi;
        ensure!(
            w > 0
                && h > 0
                && w <= MAX_REGION_EDGE
                && h <= MAX_REGION_EDGE
                && u64::from(x) + u64::from(w) <= u64::from(metadata.crop[2])
                && u64::from(y) + u64::from(h) <= u64::from(metadata.crop[3]),
            "RAW developed ROI exceeds crop or tile limit"
        );
        let output = [metadata.crop[0] + x, metadata.crop[1] + y, w, h];
        let inverse = |ox: u32, oy: u32| {
            let (mut sx, mut sy) = if metadata.orientation & 4 != 0 {
                (oy, ox)
            } else {
                (ox, oy)
            };
            if metadata.orientation & 1 != 0 {
                sx = descriptor.width - 1 - sx;
            }
            if metadata.orientation & 2 != 0 {
                sy = descriptor.height - 1 - sy;
            }
            [sx, sy]
        };
        let a = inverse(output[0], output[1]);
        let b = inverse(output[0] + w - 1, output[1] + h - 1);
        let region = [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[0].abs_diff(b[0]) + 1,
            a[1].abs_diff(b[1]) + 1,
        ];
        let grid = metadata.tiles(descriptor.width, descriptor.height);
        let indices = grid
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                let tx = i64::from(t[0]) * 2 - i64::from(metadata.red_offset[0]);
                let ty = i64::from(t[1]) * 2 - i64::from(metadata.red_offset[1]);
                (tx < i64::from(region[0] + region[2])
                    && ty < i64::from(region[1] + region[3])
                    && tx + 1024 > i64::from(region[0])
                    && ty + 1024 > i64::from(region[1]))
                .then_some(i)
            })
            .collect::<Vec<_>>();
        ensure!(!indices.is_empty(), "RAW ROI has no canonical tiles");
        let bytes = u64::from(w) * u64::from(h) * 16;
        let pattern_bytes = (metadata.black_pattern.len().max(1) * 4) as u64;
        let scratch_bytes = PARTIAL_BYTES + 16 + std::mem::size_of::<Uniform>() as u64;
        let total_bytes = RAW_BYTES
            + pattern_bytes
            + INPUT_BYTES
            + 2 * PREDICTION_BYTES
            + 4 * bytes
            + scratch_bytes;
        let plan = ResourcePlan {
            raw_bytes: RAW_BYTES,
            pattern_bytes,
            input_bytes: INPUT_BYTES,
            prediction_bytes: PREDICTION_BYTES,
            finished_bytes: PREDICTION_BYTES,
            accumulator_bytes: bytes,
            base_bytes: bytes,
            cleaned_bytes: bytes,
            blended_bytes: bytes,
            scratch_bytes,
            total_bytes,
            readback_bytes: INPUT_BYTES.max(PREDICTION_BYTES).max(bytes),
        };
        let uniform = Uniform {
            source: [
                descriptor.width,
                descriptor.height,
                metadata.black_pattern_width.max(1),
                metadata.black_pattern_height.max(1),
            ],
            tile: [0; 4],
            edges: [0, 0, u32::from(metadata.orientation), 0],
            region,
            output,
            cfa: std::array::from_fn(|i| u32::from(metadata.cfa_channels[i / 2][i % 2])),
            levels: [metadata.black as f32, metadata.white_level as f32, 0.0, 0.0],
            black: metadata.channel_black.map(|v| v as f32),
            wb: metadata.daylight_wb,
            camera: metadata.rgb_cam,
        };
        Ok(Self {
            descriptor,
            metadata: metadata.clone(),
            uniform,
            indices,
            grid,
            plan,
        })
    }
    pub(crate) fn replay_compatible(&self, next: &Self) -> bool {
        self.descriptor == next.descriptor && self.metadata == next.metadata && self.plan == next.plan
    }
    pub fn descriptor(&self) -> MappingDescriptor {
        self.descriptor
    }
    pub fn metadata(&self) -> &BayerMetadata {
        &self.metadata
    }
    pub fn resource_plan(&self) -> &ResourcePlan {
        &self.plan
    }
    pub fn tile_indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn accumulator_region(&self) -> [u32; 4] {
        self.uniform.region
    }
    pub fn output_region(&self) -> [u32; 4] {
        self.uniform.output
    }
    pub fn tile_origin(&self, index: usize) -> Result<[u32; 2]> {
        self.grid
            .get(index)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("RAW tile index exceeds canonical grid"))
    }
    pub(super) fn tile_uniform(&self, index: usize) -> Result<Uniform> {
        let [x, y] = self.tile_origin(index)?;
        let last = self.grid.last().unwrap();
        let mut u = self.uniform;
        u.tile = [x as i32, y as i32, i32::from(x > 0), i32::from(x < last[0])];
        u.edges[0] = u32::from(y > 0);
        u.edges[1] = u32::from(y < last[1]);
        Ok(u)
    }
}
pub struct GpuTensor<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub shape: [u32; 4],
    pub byte_len: u64,
}
/// One output ROI and one reusable model tile; no per-dispatch data allocations.
pub struct RawResources {
    pub(super) prepared: PreparedRaw,
    pub(super) raw: wgpu::Buffer,
    pub(super) pattern: wgpu::Buffer,
    pub(super) input: wgpu::Buffer,
    pub(super) prediction: wgpu::Buffer,
    pub(super) partial: wgpu::Buffer,
    pub(super) gain: wgpu::Buffer,
    pub(super) finished: wgpu::Buffer,
    pub(super) acc: wgpu::Buffer,
    pub(super) base: wgpu::Buffer,
    pub(super) cleaned: wgpu::Buffer,
    pub(super) blended: wgpu::Buffer,
    pub(super) uniform: wgpu::Buffer,
    pub(super) key: Option<RawJobKey>,
    pub(super) next: usize,
    pub(super) pending: Option<usize>,
    pub(super) developed: bool,
}
impl RawResources {
    /// Caller reserves the total before invoking; no image allocation on budget/limit failure.
    pub fn new(device: &wgpu::Device, prepared: PreparedRaw, reserved_bytes: u64) -> Result<Self> {
        let p = &prepared.plan;
        ensure!(
            reserved_bytes >= p.total_bytes,
            "RAW caller reservation is insufficient"
        );
        let sizes = [
            p.raw_bytes,
            p.pattern_bytes,
            p.input_bytes,
            p.prediction_bytes,
            p.finished_bytes,
            p.accumulator_bytes,
            p.base_bytes,
            p.cleaned_bytes,
            p.blended_bytes,
            PARTIAL_BYTES,
            16,
        ];
        ensure!(
            sizes.iter().all(
                |n| *n <= u64::from(device.limits().max_storage_buffer_binding_size)
                    && *n <= device.limits().max_buffer_size
            ),
            "RAW buffer exceeds device storage limits"
        );
        let buffer = |size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("caller-budgeted reusable RAW data"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let pattern = if prepared.metadata.black_pattern.is_empty() {
            vec![0]
        } else {
            prepared.metadata.black_pattern.clone()
        };
        Ok(Self {
            raw: buffer(p.raw_bytes),
            pattern: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RAW integer black pattern"),
                contents: bytemuck::cast_slice(&pattern),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            input: buffer(p.input_bytes),
            prediction: buffer(p.prediction_bytes),
            partial: buffer(PARTIAL_BYTES),
            gain: buffer(16),
            finished: buffer(p.finished_bytes),
            acc: buffer(p.accumulator_bytes),
            base: buffer(p.base_bytes),
            cleaned: buffer(p.cleaned_bytes),
            blended: buffer(p.blended_bytes),
            uniform: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RAW typed parameters"),
                contents: bytemuck::bytes_of(&prepared.uniform),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            prepared,
            key: None,
            next: 0,
            pending: None,
            developed: false,
        })
    }
    pub fn prepared(&self) -> &PreparedRaw {
        &self.prepared
    }
    pub(crate) fn retarget_replay(&mut self, prepared: PreparedRaw) -> Result<()> {
        ensure!(self.pending.is_none() && self.prepared.replay_compatible(&prepared),
            "RAW replay workspace mapping/metadata/buffer layout changed");
        self.prepared = prepared;
        Ok(())
    }
    pub(super) fn check_key(&self, key: RawJobKey) -> Result<()> {
        ensure!(self.key == Some(key), "stale RAW source/AI revision");
        Ok(())
    }
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: RawJobKey,
    ) -> Result<wgpu::SubmissionIndex> {
        ensure!(
            key.source_id == self.prepared.descriptor.source_id
                && key.source_revision == self.prepared.descriptor.revision
                && key.ai_revision > 0,
            "RAW source identity/revision differs from mapping"
        );
        let mut e = device.create_command_encoder(&Default::default());
        e.clear_buffer(&self.acc, 0, None);
        let submission = queue.submit([e.finish()]);
        self.key = Some(key);
        self.next = 0;
        self.pending = None;
        self.developed = false;
        Ok(submission)
    }
    pub fn model_input(&self, key: RawJobKey) -> Result<GpuTensor<'_>> {
        self.check_key(key)?;
        ensure!(self.pending.is_some(), "RAW tile not prepared");
        Ok(GpuTensor {
            buffer: &self.input,
            shape: [1, 4, 512, 512],
            byte_len: INPUT_BYTES,
        })
    }
    pub fn finished_tile(&self, key: RawJobKey) -> Result<GpuTensor<'_>> {
        self.check_key(key)?;
        ensure!(
            self.next > 0 && self.pending.is_none(),
            "RAW tile not finished"
        );
        Ok(GpuTensor {
            buffer: &self.finished,
            shape: [1, 3, 1024, 1024],
            byte_len: PREDICTION_BYTES,
        })
    }
    pub fn gain_buffer(&self, key: RawJobKey) -> Result<&wgpu::Buffer> {
        self.finished_tile(key)?;
        Ok(&self.gain)
    }
    pub fn accumulator(&self, key: RawJobKey) -> Result<&wgpu::Buffer> {
        self.check_key(key)?;
        Ok(&self.acc)
    }
    pub fn cleaned(&self, key: RawJobKey) -> Result<&wgpu::Buffer> {
        self.check_key(key)?;
        ensure!(self.developed, "RAW developed base is incomplete");
        Ok(&self.cleaned)
    }
}
