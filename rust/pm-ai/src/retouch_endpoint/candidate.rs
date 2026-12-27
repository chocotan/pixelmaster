//! Process-local, single-file evaluation overrides selected before SDK sessions open.
use super::VerifiedRetouchModel;
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::OnceLock};

struct Candidate {
    stamp: pm_cache::FileStamp,
    sha256: [u8; 32],
}

fn slot(key: &str) -> Option<&'static OnceLock<Candidate>> {
    static BLEMISH: OnceLock<Candidate> = OnceLock::new();
    static EDGE: OnceLock<Candidate> = OnceLock::new();
    static GLARE: OnceLock<Candidate> = OnceLock::new();
    static GATE: OnceLock<Candidate> = OnceLock::new();
    match key {
        "teeth_blemish" => Some(&BLEMISH),
        "teeth_edge" => Some(&EDGE),
        "glasses_glare" => Some(&GLARE),
        "glasses_gate" => Some(&GATE),
        _ => None,
    }
}

pub(super) fn select(key: &str, path: &Path) -> Result<()> {
    let slot = slot(key).ok_or_else(|| anyhow::anyhow!("invalid retouch override: {key}"))?;
    let stamp = pm_cache::FileStamp::from_path(path)?;
    let sha256 = pm_cache::stream_file_sha256(&stamp.canonical_path)?;
    ensure!(
        pm_cache::FileStamp::from_path(path)? == stamp,
        "{key} changed while pinning"
    );
    slot.set(Candidate { stamp, sha256 })
        .map_err(|_| anyhow::anyhow!("{key} override already set"))
}

pub(crate) fn path(key: &str) -> Option<&'static Path> {
    Some(&slot(key)?.get()?.stamp.canonical_path)
}

pub(super) fn bytes(key: &str, verified: &VerifiedRetouchModel) -> Result<Option<Vec<u8>>> {
    let Some(pin) = slot(key).and_then(OnceLock::get) else {
        return Ok(None);
    };
    ensure!(
        verified.graph.stamp == pin.stamp && verified.external_data.is_none(),
        "{key} override changed or has external weights"
    );
    let bytes = std::fs::read(&pin.stamp.canonical_path)?;
    ensure!(
        bytes.len() as u64 == pin.stamp.byte_len
            && <[u8; 32]>::from(Sha256::digest(&bytes)) == pin.sha256,
        "{key} override integrity mismatch"
    );
    Ok(Some(bytes))
}
