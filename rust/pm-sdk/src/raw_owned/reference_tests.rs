//! Native-v2 comparison of actual SDK-owned captured NN outputs (no extra NN).
#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use super::*;
use serde_json::{json, Value};
use std::process::Command;

fn suffix(prefix: &Path, tail: &str) -> PathBuf {
    PathBuf::from(format!("{}{tail}", prefix.display()))
}
fn values(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    ensure!(bytes.len() % 4 == 0, "F32 reference layout");
    Ok(bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect())
}
pub(super) fn float_gate(actual: &[f32], expected: &[f32]) -> Result<Value> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "float pair layout"
    );
    let mut max = 0f64;
    let mut rejected = 0;
    let mut alpha = 0;
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            actual.is_finite() && expected.is_finite(),
            "nonfinite reference pair"
        );
        let delta = (f64::from(actual) - f64::from(expected)).abs();
        max = max.max(delta);
        rejected += usize::from(delta > 3e-6 + 2e-6 * f64::from(expected).abs());
        if i % 4 == 3 {
            alpha += usize::from(actual.to_bits() != expected.to_bits());
        }
    }
    Ok(
        json!({"passed":rejected==0 && alpha==0,"max_abs":max,"rejected":rejected,
        "alpha_bit_mismatch":alpha,"absolute_gate":3e-6,"relative_gate":2e-6}),
    )
}
pub(super) fn rgba_gate(actual: &[u8], expected: &[u8], gate: f64) -> Result<Value> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "RGBA pair layout"
    );
    let mut max = 0;
    let mut square = 0f64;
    let mut alpha = 0;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        let d = a.abs_diff(b);
        max = max.max(d);
        if i % 4 == 3 {
            alpha += usize::from(d != 0);
        } else {
            square += f64::from(d).powi(2);
        }
    }
    let psnr = if square == 0. {
        999.
    } else {
        10. * (255f64.powi(2) / (square / (actual.len() / 4 * 3) as f64)).log10()
    };
    Ok(
        json!({"passed":max<=1 && psnr>=gate && alpha==0,"max_lsb":max,
        "rgb_psnr_db":psnr,"gate":gate,"alpha_mismatch":alpha}),
    )
}

pub(super) fn compare_tone(sdk: &mut Session, directory: &Path) -> Result<Value> {
    let mut recipe = crate::Recipe::default();
    recipe.params.exposure = 0.23;
    recipe.params.highlights = -17.;
    recipe.params.shadows = 11.;
    recipe.params.noise_reduction = 14.;
    recipe.params.dehaze = 7.;
    recipe.params.crop.rect = pm_engine::crop::CropRect {
        x: 0.1,
        y: 0.1,
        width: 0.8,
        height: 0.8,
    };
    let frame = sdk.render_preview(
        &recipe,
        crate::PreviewOptions {
            max_width: 256,
            max_height: 256,
            ..Default::default()
        },
    )?;
    let prefix = directory.join("native-tone-crop");
    let neutral = directory.join("native-amount-0");
    for ext in [".source.f16", ".cleaned", ".face", ".bank"] {
        fs::copy(suffix(&neutral, ext), suffix(&prefix, ext))?;
    }
    let decoded = sdk.doc.decoded.as_ref().unwrap();
    let wb = decoded.as_shot_wb.unwrap();
    let mut params = recipe.params;
    params.kelvin = wb.kelvin;
    params.tint = wb.tint;
    let mut packed = pm_engine::halide_params::HalideParameterSnapshot::new(1, params, [])?
        .with_crop_source(decoded.width, decoded.height)?
        .render_parameters();
    packed.set(
        pm_render_contract::render_parameter_index::SOURCE_RAW_DEFAULTS,
        1.,
    );
    packed.set(
        pm_render_contract::render_parameter_index::RAW_DEFAULT_GAIN,
        (-0.7f32).exp2(),
    );
    fs::write(suffix(&prefix, ".params"), packed.as_canonical_bytes())?;
    let header = [
        decoded.width,
        decoded.height,
        1,
        1,
        frame.width,
        frame.height,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    fs::write(
        suffix(&prefix, ".header"),
        header
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let native = std::env::var_os("PM_RAW_PUBLICATION_NATIVE").context("pinned Native-v2")?;
    ensure!(
        Command::new(native).arg(&prefix).status()?.success(),
        "Native-v2 tone/crop failed"
    );
    fs::write(suffix(&prefix, ".sdk.rgba8"), &frame.rgba)?;
    let metric = rgba_gate(
        &frame.rgba,
        &fs::read(suffix(&prefix, ".native.rgba8"))?,
        54.,
    )?;
    let report = json!({"name":"tone-crop-nr-dehaze","size":[frame.width,frame.height],"prefix":prefix,"metrics":metric});
    fs::write(
        suffix(&prefix, ".metrics.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}

pub(super) fn compare(
    sdk: &Session,
    amount: f32,
    actual: &[u8],
    directory: &Path,
) -> Result<Value> {
    let accepted = sdk
        .sync
        .raw_owned
        .accepted
        .as_ref()
        .context("accepted owned source")?;
    let input = &accepted.input;
    let epoch = &input.epoch;
    let raw = &input.owners.raw;
    let meta = &epoch.metadata;
    ensure!(
        meta.tiles(raw.width, raw.height).len() == 1 && meta.crop == [0, 0, 512, 512],
        "this photographic fixture is explicitly one 512x512 sensor crop"
    );
    let prefix = directory.join(format!("native-amount-{amount}"));
    fs::write(
        suffix(&prefix, ".raw-u16"),
        raw.samples
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    fs::write(
        suffix(&prefix, ".pattern"),
        meta.black_pattern
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let mut original = vec![0; 512 * 512 * 16];
    input.original.lock().unwrap().read_window(
        SourceWindow {
            origin: [0, 0],
            extent: pm_render_contract::RenderExtent {
                width: 512,
                height: 512,
            },
        },
        &mut original,
    )?;
    fs::write(suffix(&prefix, ".original"), original)?;
    let mut calibration = vec![f32::from(meta.red_offset[0]), f32::from(meta.red_offset[1])];
    calibration.extend(meta.cfa_channels.iter().flatten().map(|v| f32::from(*v)));
    calibration.push(meta.black as f32);
    calibration.extend(meta.channel_black.iter().map(|v| *v as f32));
    calibration.push(meta.white_level as f32);
    calibration.extend(meta.daylight_wb);
    calibration.extend(meta.rgb_cam.iter().flatten());
    ensure!(calibration.len() == 28, "native calibration ABI");
    fs::write(suffix(&prefix, ".calibration"), floats(&calibration))?;
    fs::write(
        suffix(&prefix, ".meta"),
        format!(
            "512 512 {} 0 0 512 512 0 0 512 512 {} {} {} 1\n0 0 0 0 0 0 0\n",
            meta.orientation,
            meta.black_pattern_width,
            meta.black_pattern_height,
            amount / 100.
        ),
    )?;
    let capture = directory.join(format!("session-{}", epoch.model.session));
    for tail in ["gpu-input", "prediction"] {
        fs::copy(
            capture.join(format!("tile-0.{tail}")),
            suffix(&prefix, &format!(".tile-0.{tail}")),
        )?;
    }
    let reference =
        std::env::var_os("PM_RAW_DENOISE_REFERENCE").context("pinned native RawLeaf reference")?;
    ensure!(
        Command::new(reference)
            .arg(&prefix)
            .arg("full")
            .status()?
            .success(),
        "native RawLeaf failed"
    );
    let spool_dir = sdk.sync.raw_owned.directory.as_ref().unwrap().path();
    let files = fs::read_dir(spool_dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    let cleaned = files
        .iter()
        .find(|p| p.to_string_lossy().ends_with(".cleaned.f32"))
        .context("cleaned F32 spool")?;
    let replay = suffix(&prefix, ".gpu-blended");
    let extent = pm_render_contract::RenderExtent { width: meta.crop[2], height: meta.crop[3] };
    let mut pixels = vec![0; extent.pixels() as usize * 16];
    accepted.lineage.read_source_window(SourceWindow { origin: [0, 0], extent }, &mut pixels)?;
    fs::copy(cleaned, suffix(&prefix, ".gpu-cleaned"))?;
    fs::write(&replay, pixels)?;
    let cleaned_gate = float_gate(
        &values(cleaned)?,
        &values(&suffix(&prefix, &reference_fixture::name(".reference-cleaned")))?,
    )?;
    let blended_gate = float_gate(
        &values(&replay)?,
        &values(&suffix(&prefix, &reference_fixture::name(".reference-blended")))?,
    )?;
    let d = sdk.doc.decoded.as_ref().unwrap();
    fs::write(suffix(&prefix, ".source.f16"), &d.pixels_f16)?;
    fs::copy(
        suffix(&prefix, &reference_fixture::name(".reference-cleaned")),
        suffix(&prefix, ".cleaned"),
    )?;
    let product = native_product(d, amount, actual, &prefix)?;
    let result = json!({"amount":amount,"prefix":prefix,"cleaned_float":cleaned_gate,
        "blended_float":blended_gate,"neutral_product":product});
    fs::write(
        suffix(&prefix, ".metrics.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    Ok(result)
}

fn native_product(d: &DecodedImage, amount: f32, actual: &[u8], prefix: &Path) -> Result<Value> {
    let wb = d.as_shot_wb.context("camera WB")?;
    let params = AdjustParams {
        ai_denoise_amount: amount,
        kelvin: wb.kelvin,
        tint: wb.tint,
        ..Default::default()
    };
    let mut packed = pm_engine::halide_params::HalideParameterSnapshot::new(1, params, [])?
        .with_crop_source(d.width, d.height)?
        .render_parameters();
    packed.set(
        pm_render_contract::render_parameter_index::SOURCE_RAW_DEFAULTS,
        1.,
    );
    packed.set(
        pm_render_contract::render_parameter_index::RAW_DEFAULT_GAIN,
        (-0.7f32).exp2(),
    );
    fs::write(suffix(prefix, ".params"), packed.as_canonical_bytes())?;
    let header = [d.width, d.height, 1, 1, 256, 256, 0, 0, 0, 0, 0, 0];
    fs::write(
        suffix(prefix, ".header"),
        header
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    fs::write(suffix(prefix, ".face"), [0u8; 4])?;
    fs::write(suffix(prefix, ".bank"), [0u8; 68])?;
    let native = std::env::var_os("PM_RAW_PUBLICATION_NATIVE")
        .context("pinned unified Native-v2 product adapter")?;
    ensure!(
        Command::new(native).arg(prefix).status()?.success(),
        "Native-v2 product failed"
    );
    fs::write(suffix(prefix, ".sdk.rgba8"), actual)?;
    rgba_gate(actual, &fs::read(suffix(prefix, ".native.rgba8"))?, 65.)
}

pub(super) fn compare_profiled(
    sdk: &Session,
    amount: f32,
    actual: &[u8],
    directory: &Path,
) -> Result<Value> {
    let original = sdk
        .sync
        .raw_owned
        .original
        .as_ref()
        .context("exact profiled original")?;
    let prefix = directory.join(format!("native-profile-amount-{amount}"));
    fs::write(suffix(&prefix, ".source.f16"), &original.pixels_f16)?;
    fs::copy(
        directory.join("profiled-cleaned.f32"),
        suffix(&prefix, ".cleaned"),
    )?;
    native_product(original, amount, actual, &prefix)
}
