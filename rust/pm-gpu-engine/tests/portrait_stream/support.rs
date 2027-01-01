use crate::{
    export::{
        moisture_consumer::VerifiedReader,
        portrait_checkpoint::{CheckpointEpoch, CheckpointLedger, CheckpointMemory},
        SourceDescriptor, SourceReader, SourceWindow,
    },
    passes::portrait_beauty::{
        composition::CompositionPlan, correction::CorrectionKey, statistics::*,
    },
    portrait_stream::*,
    uniforms::{beauty::BeautyParams, skin::ActiveFace},
};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

pub fn qa() -> PathBuf {
    std::env::var_os("PM_PORTRAIT_STREAM_QA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/portrait-stream")
        })
}
pub fn root() -> PathBuf {
    std::env::var_os("PM_PORTRAIT_STREAM_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}
pub fn fixtures() -> PathBuf {
    root().join("ml/qa/wgpu-phase2/portrait/composition/oracle-v2")
}
pub fn hash(path: &Path) -> [u8; 32] {
    let out = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    std::array::from_fn(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
}
#[derive(Default)]
pub struct Ledger {
    pub live: Mutex<CheckpointMemory>,
    pub peak: Mutex<CheckpointMemory>,
    pub deny: Mutex<bool>,
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        ensure!(!*self.deny.lock().unwrap(), "injected OOM");
        let mut l = self.live.lock().unwrap();
        let mut p = self.peak.lock().unwrap();
        l.texture_bytes += m.texture_bytes;
        l.buffer_bytes += m.buffer_bytes;
        l.host_bytes += m.host_bytes;
        l.spool_bytes += m.spool_bytes;
        p.texture_bytes = p.texture_bytes.max(l.texture_bytes);
        p.buffer_bytes = p.buffer_bytes.max(l.buffer_bytes);
        p.host_bytes = p.host_bytes.max(l.host_bytes);
        p.spool_bytes = p.spool_bytes.max(l.spool_bytes);
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        let mut l = self.live.lock().unwrap();
        l.texture_bytes -= m.texture_bytes;
        l.buffer_bytes -= m.buffer_bytes;
        l.host_bytes -= m.host_bytes;
        l.spool_bytes -= m.spool_bytes;
    }
}
pub struct Reader {
    pub d: SourceDescriptor,
    pub bpp: usize,
    pub path: PathBuf,
    file: File,
    modified: SystemTime,
    len: u64,
    pub max_read: u64,
}
impl Reader {
    pub fn open(path: &Path, d: SourceDescriptor, bpp: usize) -> Self {
        let file = File::open(path).unwrap();
        let m = file.metadata().unwrap();
        assert_eq!(m.len(), d.extent.pixels() * bpp as u64);
        Self {
            d,
            bpp,
            path: path.into(),
            file,
            modified: m.modified().unwrap(),
            len: m.len(),
            max_read: 0,
        }
    }
}
impl SourceReader for Reader {
    fn descriptor(&self) -> SourceDescriptor {
        self.d
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.verify()?;
        w.validate(self.d.extent)?;
        ensure!(
            d.len() == w.extent.pixels() as usize * self.bpp,
            "test reader byte length"
        );
        self.max_read = self.max_read.max(w.extent.pixels());
        for (dy, row) in d
            .chunks_exact_mut(w.extent.width as usize * self.bpp)
            .enumerate()
        {
            self.file.seek(SeekFrom::Start(
                ((w.origin[1] as u64 + dy as u64) * self.d.extent.width as u64
                    + w.origin[0] as u64)
                    * self.bpp as u64,
            ))?;
            self.file.read_exact(row)?;
        }
        self.verify()
    }
}
impl VerifiedReader for Reader {
    fn verify(&self) -> Result<()> {
        let a = self.file.metadata()?;
        let b = fs::symlink_metadata(&self.path)?;
        ensure!(
            b.is_file()
                && a.len() == self.len
                && b.len() == self.len
                && a.modified()? == self.modified
                && b.modified()? == self.modified,
            "reader file changed"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            ensure!(
                a.dev() == b.dev() && a.ino() == b.ino() && a.nlink() == 1,
                "reader file identity changed"
            );
        }
        Ok(())
    }
}
pub struct Semantics {
    pub reader: Reader,
    pub d: SemanticDescriptor,
}
impl SemanticReader for Semantics {
    fn descriptor(&self) -> SemanticDescriptor {
        self.d.clone()
    }
    fn verify(&self) -> Result<()> {
        self.reader.verify()
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.reader.read_window(w, d)
    }
}
pub struct Case {
    pub p: BeautyParams,
    pub source: Reader,
    pub mask: Reader,
    pub fields: Reader,
    pub occupancy: Reader,
    pub semantics: Semantics,
    pub stats: PortraitStatistics,
    pub epoch: StreamEpoch,
    pub coverage: crate::passes::portrait_beauty::resource_plan::MaskCoverage,
}
impl Case {
    fn load(line: &str) -> Self {
        use crate::export::{
            moisture_consumer::{ConsumerEpoch, MaskProjection},
            moisture_pyramid::PyramidEpoch,
        };
        use crate::passes::{
            portrait_beauty::{composition::Operation, resource_plan::MaskCoverage},
            skin_tone::{SkinMeanPixels, SkinMeanSource},
        };
        let c: Vec<_> = line.split_whitespace().collect();
        let n = |i: usize| c[i].parse::<u32>().unwrap();
        let name = c[0];
        let extent = RenderExtent {
            width: n(1),
            height: n(2),
        };
        let me = RenderExtent {
            width: n(3),
            height: n(4),
        };
        let repair = n(5) as u64;
        let values: Vec<f32> = c[6..].iter().map(|v| v.parse().unwrap()).collect();
        let p: BeautyParams = bytemuck::cast(<[f32; 24]>::try_from(values).unwrap());
        let dir = fixtures().join(name);
        let key = CorrectionKey {
            source_id: 7,
            source_revision: 2,
            mask_revision: 1,
            geometry_revision: 1,
            repair_revision: repair,
            canvas: [extent.width, extent.height],
        };
        let descriptor = |extent, revision, encoding, element_type| SourceDescriptor {
            extent,
            identity: (7, revision),
            encoding,
            element_type,
        };
        let source = Reader::open(
            &dir.join("source32.f32"),
            descriptor(extent, 2, SourceEncoding::LinearSrgb, ElementType::F32),
            16,
        );
        let mask = Reader::open(
            &dir.join("face.u8"),
            descriptor(me, 1, SourceEncoding::GammaSrgb, ElementType::U8),
            4,
        );
        let fields = Reader::open(
            &dir.join("fields.f32"),
            descriptor(extent, 1, SourceEncoding::LinearSrgb, ElementType::F32),
            16,
        );
        let occupancy = Reader::open(
            &dir.join("lookup.u8"),
            descriptor(
                if repair == 0 {
                    RenderExtent {
                        width: 1,
                        height: 1,
                    }
                } else {
                    me
                },
                repair.max(1),
                SourceEncoding::GammaSrgb,
                ElementType::U8,
            ),
            4,
        );
        let sd = SemanticDescriptor {
            extent: me,
            source_id: 7,
            revision: 1,
        };
        let semantics = Semantics {
            reader: Reader::open(
                &dir.join("semantic.u8"),
                descriptor(me, 1, SourceEncoding::GammaSrgb, ElementType::U8),
                68,
            ),
            d: sd.clone(),
        };
        let stats_key =
            StatisticsKey::new([7, 2], 1, 1, 1, ActiveFace::All, StatisticsOrigin::Original)
                .unwrap();
        let rgba = super::io::rgba(
            &fs::read(&source.path).unwrap(),
            wgpu::TextureFormat::Rgba32Float,
        );
        let face = fs::read(&mask.path).unwrap();
        let sem = fs::read(&semantics.reader.path).unwrap();
        let stats = measure_portrait_statistics(
            StatisticsSource {
                pixels: SkinMeanSource {
                    extent: key.canvas,
                    pixels: SkinMeanPixels::LinearF32(&rgba),
                },
                origin: StatisticsOrigin::Original,
            },
            Some(StatisticsMask {
                extent: [me.width, me.height],
                channels: 4,
                bytes: &face,
            }),
            Some(StatisticsMask {
                extent: [me.width, me.height],
                channels: 68,
                bytes: &sem,
            }),
            stats_key,
        )
        .unwrap()
        .unwrap();
        // Pin the statistics computed from the input canvas and masks above.
        let stats_bytes: Vec<_> = std::iter::once(stats.mean().mean_luma())
            .chain(stats.body_deltas().iter().flatten().copied())
            .flat_map(f32::to_le_bytes)
            .collect();
        let pins = StreamPins {
            source: hash(&source.path),
            provider: hash(&root().join("rust/pm-gpu-engine/src/passes/portrait_beauty/composition/mod.rs")),
            model: hash(&root().join("config/model-manifest.json")),
            executable: hash(&std::env::current_exe().unwrap()),
            assets: hash(&root().join("rust/pm-gpu-engine/assets/luts/portrait-contour-maps.bin")),
            shader: hash(&root().join("rust/pm-gpu-engine/src/shaders/s3_correction.wgsl")),
            ai_aux: hash(&mask.path),
            tensor: hash(&semantics.reader.path),
            upstream_params: pm_cache::sha256_bytes(&stats_bytes),
            rules8_current: hash(&root().join("rust/pm-render-contract/src/lib.rs")),
            device_revision: 1,
        };
        let prepared = CheckpointEpoch {
            key,
            analysis_revision: 1,
            prepared_revision: 3,
            mip_level: 0,
            mip_revision: 1,
            mip_extent: extent,
        };
        let coverage = if name.ends_with("empty-mask") {
            MaskCoverage::Empty
        } else {
            MaskCoverage::Present
        };
        let plan = CompositionPlan::new(extent.width, extent.height, &p, coverage).unwrap();
        let moisture = plan
            .operations()
            .iter()
            .any(|o| matches!(o, Operation::Moisture { .. }))
            .then(|| ConsumerEpoch {
                pyramid: PyramidEpoch {
                    prepared: prepared.clone(),
                    working_revision: 4,
                    upstream_params: pins.upstream_params,
                    upstream_arithmetic: hash(
                        &root().join("rust/pm-gpu-engine/src/shaders/s3_hlfreq_sse41.wgsl"),
                    ),
                },
                mask: mask.d,
                fields: Some(fields.d),
                projection: MaskProjection::SourceFields,
                amount_bits: [
                    p.moisturize[0].max(0.).to_bits(),
                    p.moisturize[1].max(0.).to_bits(),
                ],
                output_revision: 5,
                device_revision: 1,
                source_hash: pins.source,
                rules8_current: pins.rules8_current,
                provider_hash: pins.provider,
                model_hash: pins.model,
                shader_hash: pins.shader,
            });
        let epoch = StreamEpoch {
            prepared,
            source: source.d,
            face_body: mask.d,
            hlf_mask: None,
            fields: fields.d,
            occupancy: occupancy.d,
            semantics: Some(sd),
            statistics: stats_key,
            pins,
            params_bits: StreamEpoch::parameter_bits(&p),
            output_revision: 6,
            moisture,
        };
        Self {
            p,
            source,
            mask,
            fields,
            occupancy,
            semantics,
            stats,
            epoch,
            coverage,
        }
    }
    pub fn inputs(&mut self) -> StreamInputs<'_> {
        StreamInputs {
            source: &mut self.source,
            face_body: &mut self.mask,
            hlf_mask: None,
            fields: &mut self.fields,
            occupancy: &mut self.occupancy,
            semantics: Some(&mut self.semantics),
            statistics: Some(&self.stats),
        }
    }
    pub fn plan(&self, edge: u32) -> PortraitStreamPlan {
        PortraitStreamPlan::new(
            CompositionPlan::new(
                self.epoch.source.extent.width,
                self.epoch.source.extent.height,
                &self.p,
                self.coverage,
            )
            .unwrap(),
            self.epoch.clone(),
            edge,
        )
        .unwrap()
    }
}
pub fn case(name: &str) -> Case {
    Case::load(
        &fs::read_to_string(fixtures().join("cases.tsv"))
            .unwrap()
            .lines()
            .find(|l| l.split_whitespace().next() == Some(name))
            .unwrap(),
    )
}
pub fn ledger() -> (Arc<Ledger>, Arc<dyn CheckpointLedger>) {
    let l = Arc::new(Ledger::default());
    (l.clone(), l)
}

/// A full moisture epoch for the resource and stale-input checks. Neither
/// check reads image pixels, so the fixture needs only valid descriptors.
pub fn moisture_plan() -> PortraitStreamPlan {
    use crate::export::{
        moisture_consumer::{ConsumerEpoch, MaskProjection},
        moisture_pyramid::PyramidEpoch,
    };
    use crate::passes::portrait_beauty::resource_plan::MaskCoverage;

    let extent = RenderExtent { width: 640, height: 480 };
    let mask_extent = RenderExtent { width: 320, height: 240 };
    let prepared = CheckpointEpoch {
        key: CorrectionKey {
            source_id: 101, source_revision: 3, mask_revision: 7, geometry_revision: 9,
            repair_revision: 0, canvas: [extent.width, extent.height],
        },
        analysis_revision: 13, prepared_revision: 17,
        mip_level: 0, mip_revision: 19, mip_extent: extent,
    };
    let linear = |revision| SourceDescriptor {
        extent, identity: (101, revision), encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32,
    };
    let mask = SourceDescriptor {
        extent: mask_extent, identity: (101, 7), encoding: SourceEncoding::GammaSrgb, element_type: ElementType::U8,
    };
    let pins = StreamPins {
        source: [1;32], provider: [2;32], model: [3;32], executable: [4;32], assets: [5;32],
        shader: [6;32], ai_aux: [7;32], tensor: [8;32], upstream_params: [9;32],
        rules8_current: [10;32], device_revision: 1,
    };
    let p = BeautyParams {
        unify: [0., 0., 40., 0.],
        moisturize: [65., 35., 0., 0.],
        ..Default::default()
    };
    let plan = CompositionPlan::new(extent.width, extent.height, &p, MaskCoverage::Present).unwrap();
    let moisture = ConsumerEpoch {
        pyramid: PyramidEpoch {
            prepared: prepared.clone(), working_revision: 20,
            upstream_params: pins.upstream_params, upstream_arithmetic: [11;32],
        },
        mask, fields: Some(linear(9)), projection: MaskProjection::SourceFields,
        amount_bits: [p.moisturize[0].to_bits(), p.moisturize[1].to_bits()],
        output_revision: 21, device_revision: pins.device_revision,
        source_hash: pins.source, rules8_current: pins.rules8_current,
        provider_hash: pins.provider, model_hash: pins.model, shader_hash: pins.shader,
    };
    let epoch = StreamEpoch {
        prepared, source: linear(3), fields: linear(9), face_body: mask,
        hlf_mask: plan.uses_hlf_mask().then_some(mask),
        occupancy: SourceDescriptor {
            extent: RenderExtent { width: 1, height: 1 }, identity: (101,1), ..mask
        },
        semantics: Some(SemanticDescriptor { extent: mask_extent, source_id: 101, revision: 1 }),
        statistics: StatisticsKey::new([101,3], 13, 7, 1, ActiveFace::All, StatisticsOrigin::Original).unwrap(),
        pins, params_bits: StreamEpoch::parameter_bits(&p), output_revision: 23,
        moisture: Some(moisture),
    };
    PortraitStreamPlan::new(plan, epoch, 512).unwrap()
}
