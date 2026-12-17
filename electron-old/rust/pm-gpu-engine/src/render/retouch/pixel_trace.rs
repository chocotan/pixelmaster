//! Temporary Task133 sparse observations; no submission or pre-readback synchronization here.
use anyhow::{ensure, Context, Result};
use std::{
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const BASE: [u32; 2] = [1365, 2048];
const DISPLAY: [u32; 2] = [1161, 1741];
const SOURCE: [[u32; 2]; 8] = [
    [805, 1272],
    [806, 1272],
    [805, 1273],
    [806, 1273],
    [658, 1750],
    [659, 1750],
    [658, 1751],
    [659, 1751],
];
const SCRATCH: [[u32; 2]; 4] = [[685, 1272], [685, 1273], [560, 1750], [560, 1751]];
const FINAL: [[u32; 2]; 2] = [[685, 1082], [560, 1488]];
const BUFFER_SIZE: u64 = 4096;
const HEADER_SIZE: usize = 32;
static NEXT_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Work,
    Quantized,
    Horizontal,
    Display,
}

impl Stage {
    fn index(self) -> usize {
        self as usize
    }
    fn points(self) -> &'static [[u32; 2]] {
        match self {
            Self::Work | Self::Quantized => &SOURCE,
            Self::Horizontal => &SCRATCH,
            Self::Display => &FINAL,
        }
    }
    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Work | Self::Horizontal => wgpu::TextureFormat::Rgba32Float,
            _ => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
    fn pixel_bytes(self) -> usize {
        match self {
            Self::Work | Self::Horizontal => 16,
            _ => 4,
        }
    }
    fn buffer_offset(self, point: usize) -> u64 {
        (self.index() * 256 + point * 16) as u64
    }
}
const STAGES: [Stage; 4] = [
    Stage::Work,
    Stage::Quantized,
    Stage::Horizontal,
    Stage::Display,
];

pub(super) struct PixelTrace {
    root: PathBuf,
    seq: u64,
    buffer: wgpu::Buffer,
    captured: u32,
    work_origin: [u32; 2],
}

impl PixelTrace {
    pub(super) fn new(
        device: &wgpu::Device,
        base: [u32; 2],
        output: [u32; 2],
        display: [u32; 2],
    ) -> Result<Option<Self>> {
        if base != BASE || display != DISPLAY {
            return Ok(None);
        }
        let Some(root) = std::env::var_os("PM_RETOUCH_PIXEL_TRACE_DIR") else {
            return Ok(None);
        };
        let root = PathBuf::from(root);
        ensure!(
            root.is_absolute(),
            "PM_RETOUCH_PIXEL_TRACE_DIR must be an explicit absolute QA directory"
        );
        ensure!(
            output == BASE,
            "pixel trace requires canonical 1365x2048 pre-resize output"
        );
        Ok(Some(Self {
            root,
            seq: NEXT_SEQ.fetch_add(1, Ordering::Relaxed),
            captured: 0,
            work_origin: [0, 0],
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Task133 sparse pixel trace"),
                size: BUFFER_SIZE,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }))
    }

    pub(super) fn copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        stage: Stage,
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(
            texture.format() == stage.format()
                && texture.usage().contains(wgpu::TextureUsages::COPY_SRC),
            "pixel trace texture format/usage mismatch"
        );
        for (i, &[x, y]) in stage.points().iter().enumerate() {
            let x = x.checked_add(origin[0]).context("pixel trace x overflow")?;
            let y = y.checked_add(origin[1]).context("pixel trace y overflow")?;
            ensure!(
                x < texture.width() && y < texture.height(),
                "pixel trace coordinate outside texture"
            );
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    ..texture.as_image_copy()
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: stage.buffer_offset(i),
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.captured |= 1 << stage.index();
        if matches!(stage, Stage::Work) {
            self.work_origin = origin;
        }
        Ok(())
    }

    // Call only AFTER the original staging.read_rgba returns: its submission is already complete.
    pub(super) fn finish(self, device: &wgpu::Device) -> Result<()> {
        let slice = self.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .context("pixel trace map callback disconnected")??;
        let mapped = slice.get_mapped_range();
        let packed = pack(&mapped, self.seq, std::process::id(), self.captured);
        drop(mapped);
        self.buffer.unmap();
        let pid = std::process::id();
        let stem = format!("pixel-{pid}-{:06}", self.seq);
        let json = format!(concat!(
            "{{\n  \"version\":1,\"seq\":{},\"pid\":{},\"binary\":\"{}.bin\",\n",
            "  \"base_extent\":[1365,2048],\"output_extent\":[1365,2048],\"display_extent\":[1161,1741],\n",
            "  \"work_origin\":{:?},\"captured_stage_mask\":{},\n",
            "  \"header\":{{\"size\":32,\"magic\":\"PMPIX133\",\"byte_order\":\"little\",\"fields\":\"magic[8],version:u32,header_size:u32,seq:u64,pid:u32,stage_mask:u32\"}},\n",
            "  \"stages\":[\n",
            "    {{\"name\":\"work_before_quantization\",\"bit\":1,\"format\":\"RGBA32Float\",\"offset\":32,\"length\":128,\"points\":{:?}}},\n",
            "    {{\"name\":\"out_u8_before_resize\",\"bit\":2,\"format\":\"RGBA8Unorm\",\"offset\":160,\"length\":32,\"points\":{:?}}},\n",
            "    {{\"name\":\"horizontal_after_resize_read_only\",\"bit\":4,\"format\":\"RGBA32Float\",\"offset\":192,\"length\":64,\"points\":{:?}}},\n",
            "    {{\"name\":\"display_after_resize\",\"bit\":8,\"format\":\"RGBA8Unorm\",\"offset\":256,\"length\":8,\"points\":{:?}}}\n",
            "  ],\n  \"missing_stage\":\"zero payload; consult stage mask (empty ops has no work stage)\",\n",
            "  \"copy_layout\":{{\"buffer_size\":4096,\"stage_stride\":256,\"point_stride\":16,\"bytes_per_row\":256}},\n",
            "  \"synchronization\":\"original encoder and original staging submission; map only after staging.read_rgba\"\n}}\n"
        ), self.seq, pid, stem, self.work_origin, self.captured, SOURCE, SOURCE, SCRATCH, FINAL);
        std::fs::create_dir_all(&self.root).context("create pixel trace QA directory")?;
        for (suffix, data) in [("bin", packed.as_slice()), ("json", json.as_bytes())] {
            let path = self.root.join(format!("{stem}.{suffix}"));
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .with_context(|| format!("create pixel trace {}", path.display()))?;
            file.write_all(data)
                .with_context(|| format!("write pixel trace {}", path.display()))?;
        }
        Ok(())
    }
}

fn pack(mapped: &[u8], seq: u64, pid: u32, captured: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(264);
    bytes.extend_from_slice(b"PMPIX133");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    bytes.extend_from_slice(&seq.to_le_bytes());
    bytes.extend_from_slice(&pid.to_le_bytes());
    bytes.extend_from_slice(&captured.to_le_bytes());
    for stage in STAGES {
        for i in 0..stage.points().len() {
            let offset = stage.buffer_offset(i) as usize;
            if captured & (1 << stage.index()) != 0 {
                bytes.extend_from_slice(&mapped[offset..offset + stage.pixel_bytes()]);
            } else {
                bytes.resize(bytes.len() + stage.pixel_bytes(), 0);
            }
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_and_packed_layout() {
        // The area filter touches exactly the supplied 2x2 footprints for each display pixel.
        let mut source = Vec::new();
        let mut scratch = Vec::new();
        for [x, y] in FINAL {
            let lo_x = (x as f64 * BASE[0] as f64 / DISPLAY[0] as f64).floor() as u32;
            let hi_x =
                (((x + 1) as f64 * BASE[0] as f64 / DISPLAY[0] as f64 - 1e-9).floor()) as u32;
            let lo_y = (y as f64 * BASE[1] as f64 / DISPLAY[1] as f64).floor() as u32;
            let hi_y =
                (((y + 1) as f64 * BASE[1] as f64 / DISPLAY[1] as f64 - 1e-9).floor()) as u32;
            assert_eq!([hi_x - lo_x, hi_y - lo_y], [1, 1]);
            source.extend([[lo_x, lo_y], [hi_x, lo_y], [lo_x, hi_y], [hi_x, hi_y]]);
            scratch.extend([[x, lo_y], [x, hi_y]]);
        }
        assert_eq!(source, SOURCE);
        assert_eq!(scratch, SCRATCH);
        let mut mapped = vec![0xcc; BUFFER_SIZE as usize];
        let mut expected = Vec::new();
        let mut previous_end = 0;
        for stage in STAGES {
            for i in 0..stage.points().len() {
                let offset = stage.buffer_offset(i) as usize;
                assert_eq!(offset % 16, 0);
                assert!(offset >= previous_end);
                previous_end = offset + stage.pixel_bytes();
                assert!(previous_end <= BUFFER_SIZE as usize);
                let value = (stage.index() * 8 + i) as u8;
                mapped[offset..previous_end].fill(value);
                expected.extend(std::iter::repeat_n(value, stage.pixel_bytes()));
            }
        }
        let packed = pack(&mapped, 17, 23, 15);
        assert_eq!(packed.len(), 264);
        assert_eq!(&packed[..8], b"PMPIX133");
        assert_eq!(u32::from_le_bytes(packed[12..16].try_into().unwrap()), 32);
        assert_eq!(u64::from_le_bytes(packed[16..24].try_into().unwrap()), 17);
        assert_eq!(&packed[32..], expected);
        let absent_work = pack(&mapped, 17, 23, 14);
        assert!(absent_work[32..160].iter().all(|&b| b == 0));
        assert_eq!(&absent_work[160..], &packed[160..]);
    }
}
