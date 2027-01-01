//! Binary alignment templates. Each adapter owns its path, aliases and model-specific pin.
use crate::anatomy::lm194;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::path::Path;

/// Both catalog preflight and the eye-bag adapter require the same alignment data.
pub const EYE_BAG_TEMPLATE_SHA256: &str =
    "1e1bca8e8b7c760e81ed76da4dec51173e0d43b3b264c4e79d21ddb02587919f";

/// Validate the original bytes before decoding interleaved little-endian (x, y) pairs.
/// Whether an absent template selects a different ABI is decided before this call.
pub fn load_pinned_lm194(path: &Path, expected_sha256: &str) -> Result<[[f32; 2]; lm194::TOTAL]> {
    let raw = std::fs::read(path)
        .with_context(|| format!("read LM194 template {}", path.display()))?;
    const BYTES: usize = lm194::TOTAL * 2 * std::mem::size_of::<f32>();
    ensure!(
        raw.len() == BYTES,
        "LM194 template size mismatch: got {}, expected {BYTES} ({})",
        raw.len(), path.display()
    );
    let sha = format!("{:x}", Sha256::digest(&raw));
    ensure!(
        sha == expected_sha256,
        "LM194 template SHA-256 mismatch: {sha} ({})",
        path.display()
    );
    let mut points = [[0.0; 2]; lm194::TOTAL];
    for (value, &bytes) in points.iter_mut().flatten().zip(raw.as_chunks::<4>().0) {
        *value = f32::from_le_bytes(bytes);
        ensure!(value.is_finite(), "non-finite LM194 template ({})", path.display());
    }
    Ok(points)
}
