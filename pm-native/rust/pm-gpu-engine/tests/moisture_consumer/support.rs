use anyhow::{ensure, Result};
use pm_gpu_engine::{
    export::{
        moisture_consumer::*, moisture_pyramid::*, portrait_checkpoint::*, SourceDescriptor,
        SourceReader, SourceWindow,
    },
    passes::portrait_beauty::correction::CorrectionKey,
};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};
pub fn root() -> PathBuf {
    std::env::var_os("PM_MOISTURE_QA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/moisture-consumer")
        })
}
pub fn epoch(
    w: u32,
    h: u32,
    mw: u32,
    mh: u32,
    projection: MaskProjection,
    face: f32,
    body: f32,
) -> ConsumerEpoch {
    let extent = RenderExtent {
        width: w,
        height: h,
    };
    ConsumerEpoch {
        pyramid: PyramidEpoch {
            prepared: CheckpointEpoch {
                key: CorrectionKey {
                    source_id: 7,
                    source_revision: 2,
                    mask_revision: 3,
                    geometry_revision: 4,
                    repair_revision: 5,
                    canvas: [w, h],
                },
                analysis_revision: 6,
                prepared_revision: 8,
                mip_level: 0,
                mip_revision: 9,
                mip_extent: extent,
            },
            working_revision: 10,
            upstream_params: [11; 32],
            upstream_arithmetic: [12; 32],
        },
        mask: SourceDescriptor {
            extent: RenderExtent {
                width: mw,
                height: mh,
            },
            identity: (7, 3),
            encoding: SourceEncoding::GammaSrgb,
            element_type: ElementType::U8,
        },
        fields: Some(SourceDescriptor {
            extent,
            identity: (7, 4),
            encoding: SourceEncoding::LinearSrgb,
            element_type: ElementType::F32,
        }),
        projection,
        amount_bits: [face.to_bits(), body.to_bits()],
        output_revision: 13,
        device_revision: 14,
        source_hash: [15; 32],
        rules8_current: [16; 32],
        provider_hash: [17; 32],
        model_hash: [18; 32],
        shader_hash: [19; 32],
    }
}
pub fn pin_epoch(e: &mut ConsumerEpoch, directory: &Path) {
    fn bytes_hash(bytes: &[u8]) -> [u8; 32] {
        use std::{
            io::Write,
            process::{Command, Stdio},
        };
        let mut child = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        decode(&String::from_utf8(output.stdout).unwrap()[..64])
    }
    fn decode(text: &str) -> [u8; 32] {
        std::array::from_fn(|i| u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).unwrap())
    }
    fn file_hash(path: &Path) -> [u8; 32] {
        let output = std::process::Command::new("sha256sum")
            .arg(path)
            .output()
            .unwrap();
        assert!(output.status.success(), "cannot pin {}", path.display());
        decode(&String::from_utf8(output.stdout).unwrap()[..64])
    }
    let manifest = fs::read_to_string(root().join("native-manifest.json")).unwrap();
    let input_manifest = if directory.file_name().unwrap() == "actual-100mp" {
        fs::read_to_string(directory.join("inputs.json")).unwrap()
    } else {
        manifest.clone()
    };
    let checked_hash = |path: &Path, expected: &str| {
        let hash = file_hash(path);
        let text = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert!(
            expected.contains(&text),
            "unpinned Native/input identity {}",
            path.display()
        );
        hash
    };
    let mut inputs = Vec::new();
    for name in ["working.rgba8", "mask.rgba8", "fields.f32"] {
        inputs.extend(checked_hash(&directory.join(name), &input_manifest));
    }
    for path in [
        root().join("native-provider.h"),
        root().join("moisture-consumer-native"),
        root().join("project/rust/pm-halide-worker/halide/runtime/portraiture_water.h"),
    ] {
        checked_hash(&path, &manifest);
    }
    e.source_hash = bytes_hash(&inputs);
    let project = root().join("project");
    e.rules8_current = file_hash(&project.join("docs/wgpu-rust-migration-plan.md"));
    e.model_hash = file_hash(&project.join("config/model-manifest.json"));
    e.provider_hash = file_hash(&root().join("provider.json"));
    e.shader_hash = bytes_hash(
        pm_gpu_engine::export::moisture_consumer::actual_shader_sources()
            .unwrap()
            .concat()
            .as_bytes(),
    );
}
#[derive(Default)]
pub struct Ledger {
    pub state: Mutex<(u64, u64)>,
    pub limits: Mutex<(u64, u64)>,
}
impl Ledger {
    pub fn unlimited() -> Self {
        Self {
            limits: Mutex::new((u64::MAX, u64::MAX)),
            ..Default::default()
        }
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let limit = *self.limits.lock().unwrap();
        ensure!(
            m.host_bytes <= limit.0.saturating_sub(state.0)
                && m.spool_bytes <= limit.1.saturating_sub(state.1),
            "cumulative shared host/disk quota"
        );
        state.0 += m.host_bytes;
        state.1 += m.spool_bytes;
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        let mut state = self.state.lock().unwrap();
        state.0 -= m.host_bytes;
        state.1 -= m.spool_bytes;
    }
}
pub struct FileReader {
    pub file: File,
    pub path: PathBuf,
    pub descriptor: SourceDescriptor,
    pub bpp: usize,
    modified: SystemTime,
    pub reads: u64,
    pub max_pixels: u64,
    pub fail_after: Option<u64>,
    pub revise_after: Option<u64>,
}
impl FileReader {
    pub fn new(path: &Path, descriptor: SourceDescriptor, bpp: usize) -> Self {
        let file = File::open(path).unwrap();
        let modified = file.metadata().unwrap().modified().unwrap();
        Self {
            file,
            path: path.to_owned(),
            descriptor,
            bpp,
            modified,
            reads: 0,
            max_pixels: 0,
            fail_after: None,
            revise_after: None,
        }
    }
}
impl VerifiedReader for FileReader {
    fn verify(&self) -> Result<()> {
        let a = self.file.metadata()?;
        let b = fs::symlink_metadata(&self.path)?;
        ensure!(
            b.is_file()
                && a.len() == self.descriptor.extent.pixels() * self.bpp as u64
                && b.len() == a.len()
                && a.modified()? == self.modified
                && b.modified()? == self.modified,
            "fixture missing/modified/short read"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            ensure!(
                a.dev() == b.dev() && a.ino() == b.ino() && a.nlink() == 1,
                "fixture path identity changed"
            );
        }
        Ok(())
    }
}
impl SourceReader for FileReader {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.verify()?;
        self.reads += 1;
        ensure!(self.fail_after != Some(self.reads), "injected reader IO");
        w.validate(self.descriptor.extent)?;
        ensure!(
            d.len() == w.extent.pixels() as usize * self.bpp,
            "reader length"
        );
        self.max_pixels = self.max_pixels.max(w.extent.pixels());
        for (dy, row) in d
            .chunks_exact_mut(w.extent.width as usize * self.bpp)
            .enumerate()
        {
            self.file.seek(SeekFrom::Start(
                ((u64::from(w.origin[1]) + dy as u64) * u64::from(self.descriptor.extent.width)
                    + u64::from(w.origin[0]))
                    * self.bpp as u64,
            ))?;
            self.file.read_exact(row)?;
        }
        if self.revise_after == Some(self.reads) {
            self.descriptor.identity.1 += 1;
        }
        self.verify()
    }
}
pub fn read_tile(path: &Path, full: RenderExtent, w: SourceWindow, bpp: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    let mut bytes = vec![0; w.extent.pixels() as usize * bpp];
    for (dy, row) in bytes
        .chunks_exact_mut(w.extent.width as usize * bpp)
        .enumerate()
    {
        f.seek(SeekFrom::Start(
            ((u64::from(w.origin[1]) + dy as u64) * u64::from(full.width) + u64::from(w.origin[0]))
                * bpp as u64,
        ))
        .unwrap();
        f.read_exact(row).unwrap();
    }
    bytes
}
pub fn private(path: &Path) -> PathBuf {
    fs::create_dir_all(path).unwrap();
    assert!(
        fs::read_dir(path).unwrap().next().is_none(),
        "dirty private {}",
        path.display()
    );
    path.to_owned()
}

/// QA artifacts are copied from the bounded reader, never a private backing path.
pub fn write_spool_tile(file: &mut File, extent: RenderExtent, window: SourceWindow, bpp: usize, bytes: &[u8]) {
    use std::io::Write;
    assert_eq!(bytes.len(),window.extent.pixels() as usize*bpp);
    for (dy,row) in bytes.chunks_exact(window.extent.width as usize*bpp).enumerate() {
        file.seek(SeekFrom::Start(((u64::from(window.origin[1])+dy as u64)*u64::from(extent.width)+u64::from(window.origin[0]))*bpp as u64)).unwrap();
        file.write_all(row).unwrap();
    }
}
