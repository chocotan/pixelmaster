//! Paired dynamic FP32 garment guide and repair graphs.
mod cascade;
pub use cascade::{infer_on, render, render_on, ClothesWrinkleModelOutput};

use crate::{
    inference_cancellation::InferenceRun,
    session::{slots::TargetSession, standalone::StandaloneTarget},
};
use anyhow::{ensure, Context, Result};
use ort::{
    session::{Session, SessionOutputs},
    value::{TensorElementType, TensorRef, ValueType},
};
use pm_cache::FileStamp;
use std::path::Path;

#[derive(PartialEq)]
struct ModelFiles {
    guide: FileStamp,
    repair: FileStamp,
}

impl ModelFiles {
    fn capture(models_dir: &Path) -> Result<Self> {
        let stamp = |name: &str| {
            let path = models_dir.join("retouch").join(name);
            FileStamp::from_path(&path).with_context(|| format!("inspect {}", path.display()))
        };
        Ok(Self {
            guide: stamp("clothes_wrinkle_guide.onnx")?,
            repair: stamp("clothes_wrinkle_repair.onnx")?,
        })
    }
}

struct Pair {
    guide: Session,
    repair: Session,
}

static SESSIONS: TargetSession<ModelFiles, Pair> = TargetSession::new();

pub fn provider_label() -> &'static str {
    SESSIONS.provider().unwrap_or("unloaded")
}

pub fn unload_idle_sessions() -> usize {
    if SESSIONS.try_unload_idle() {
        2
    } else {
        0
    }
}

fn load_pair(files: &ModelFiles, target: &StandaloneTarget) -> Result<Pair> {
    let load =
        |file: &FileStamp, inputs: &[(&str, i64)], outputs: &[(&str, i64)]| -> Result<Session> {
            let path = &file.canonical_path;
            let model = target.load(path)?;
            for (ports, expected) in [(model.inputs(), inputs), (model.outputs(), outputs)] {
                ensure!(
                    ports.len() == expected.len(),
                    "{}: wrong port count",
                    path.display()
                );
                for &(name, channels) in expected {
                    let port = ports
                        .iter()
                        .find(|p| p.name() == name)
                        .with_context(|| format!("{}: missing {name}", path.display()))?;
                    ensure!(
                        matches!(port.dtype(), ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32 && shape[..] == [1, channels, -1, -1]),
                        "{}: expected dynamic FP32 {name} [1,{channels},H,W]",
                        path.display()
                    );
                }
            }
            Ok(model)
        };
    let guide = load(
        &files.guide,
        &[("t12", 3)],
        &[("t52", 1), ("t78", 1), ("t92", 1)],
    )?;
    let repair = load(&files.repair, &[("t26", 3), ("t98", 3)], &[("t109", 3)])?;
    Ok(Pair { guide, repair })
}

fn with_pair<T>(
    models_dir: &Path,
    target: &mut StandaloneTarget,
    run: impl FnOnce(&mut Pair, InferenceRun) -> Result<T>,
) -> Result<T> {
    let mut slot = SESSIONS.acquire_files_on(
        "clothes_wrinkle",
        target,
        || ModelFiles::capture(models_dir),
        load_pair,
        "clothes_wrinkle models or device changed during load",
    )?;
    let cached = slot.as_mut().context("missing clothes_wrinkle sessions")?;
    run(&mut cached.session, target.begin_run()?)
}

fn validate_input(name: &str, w: usize, h: usize, unit: usize, data: &[f32]) -> Result<()> {
    ensure!(
        w > 0
            && h > 0
            && w % unit == 0
            && h % unit == 0
            && w.checked_mul(h).and_then(|n| n.checked_mul(3)) == Some(data.len())
            && data.iter().all(|x| x.is_finite()),
        "clothes_wrinkle: expected finite {name} [1,3,{h},{w}] aligned to {unit}"
    );
    Ok(())
}

fn output(out: &SessionOutputs<'_>, name: &str, c: usize, w: usize, h: usize) -> Result<Vec<f32>> {
    let (shape, data) = out
        .get(name)
        .with_context(|| format!("missing clothes_wrinkle output {name}"))?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, c as i64, h as i64, w as i64]
            && data.len() == c * w * h
            && data.iter().all(|x| x.is_finite()),
        "clothes_wrinkle: expected finite {name} [1,{c},{h},{w}]"
    );
    Ok(data.to_vec())
}

fn guide(
    models_dir: &Path,
    target: &mut StandaloneTarget,
    w: usize,
    h: usize,
    nchw: &[f32],
) -> Result<[Vec<f32>; 3]> {
    validate_input("t12", w, h, 256, nchw)?;
    with_pair(models_dir, target, |pair, run| {
        let x = TensorRef::from_array_view(([1, 3, h, w], nchw))?;
        let out = pair
            .guide
            .run_with_options(ort::inputs!["t12" => x], &run.options)
            .context("clothes_wrinkle guide inference")?;
        let zero = output(&out, "t78", 1, w, h)?;
        ensure!(
            zero.iter().all(|&v| v == 0.0),
            "clothes_wrinkle: nonzero t78"
        );
        Ok([
            output(&out, "t52", 1, w, h)?,
            zero,
            output(&out, "t92", 1, w, h)?,
        ])
    })
}

fn repair(
    models_dir: &Path,
    target: &mut StandaloneTarget,
    w: usize,
    h: usize,
    nchw: &[f32],
    cond_nchw: &[f32],
) -> Result<Vec<f32>> {
    validate_input("t26", w, h, 512, nchw)?;
    validate_input("t98", w / 8, h / 8, 64, cond_nchw)?;
    with_pair(models_dir, target, |pair, run| {
        let x = TensorRef::from_array_view(([1, 3, h, w], nchw))?;
        let cond = TensorRef::from_array_view(([1, 3, h / 8, w / 8], cond_nchw))?;
        let out = pair
            .repair
            .run_with_options(ort::inputs!["t26" => x, "t98" => cond], &run.options)
            .context("clothes_wrinkle repair inference")?;
        output(&out, "t109", 3, w, h)
    })
}
