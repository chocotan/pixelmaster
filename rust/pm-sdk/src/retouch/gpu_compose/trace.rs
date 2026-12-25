//! Opt-in host-only evidence at the actual GPU compositor boundary; never caches a render.
use super::*;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(0);

fn sha(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }
fn floats(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in values { digest.update(value.to_bits().to_le_bytes()); }
    format!("{:x}", digest.finalize())
}

pub(super) fn capture(
    cache: &Cache,
    planned: &[(u64, RetouchPatchDesc, RetouchAtlasHostSlices<'_>)],
    l3: Option<&Frame>,
    extent: [u32; 2],
    interactive: bool,
) -> Result<Option<PathBuf>> {
    let Some(root) = std::env::var_os("PM_RETOUCH_TRACE_DIR") else { return Ok(None); };
    let dir = PathBuf::from(root).join(format!("{:04}-{}x{}", NEXT_CAPTURE.fetch_add(1, Ordering::Relaxed), extent[0], extent[1]));
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("base.rgba"), &cache.base.rgba)?;
    if let Some(frame) = l3 { fs::write(dir.join("l3.rgba"), &frame.rgba)?; }
    let ops: Vec<_> = planned.iter().map(|(key, desc, slices)| serde_json::json!({
        "key": key.to_string(), "desc": format!("{desc:?}"), "extent": slices.extent,
        "delta": floats(slices.delta_f32), "f32Delta": slices.use_f32_delta,
        "maskF32": slices.mask_f32.map(floats), "maskU8": slices.mask_u8.map(sha),
        "bodyMask": slices.body_mask_f32.map(floats), "wocanMask": slices.wocan_mask_f32.map(floats),
        "multihead": slices.multihead_f32.map(floats), "highFreq": slices.high_freq_f32.map(floats),
    })).collect();
    fs::write(dir.join("inputs.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "cacheKey": cache.key, "baseExtent": [cache.base.width, cache.base.height],
        "baseSha256": sha(&cache.base.rgba), "l3Extent": l3.map(|f| [f.width, f.height]),
        "l3Sha256": l3.map(|f| sha(&f.rgba)), "displayExtent": extent,
        "interactive": interactive, "ops": ops,
    }))?)?;
    Ok(Some(dir))
}

pub(super) fn output(dir: Option<&Path>, rgba: &[u8]) -> Result<()> {
    if let Some(dir) = dir { fs::write(dir.join("output.rgba"), rgba)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_digests_preserve_every_byte_and_float_bit() {
        assert_ne!(sha(&[106]), sha(&[107]));
        assert_ne!(floats(&[0.0]), floats(&[-0.0]));
        assert_ne!(floats(&[1.0]), floats(&[f32::from_bits(1.0f32.to_bits() + 1)]));
        assert_eq!(floats(&[1.0, 2.0]), floats(&[1.0, 2.0]));
    }
}
