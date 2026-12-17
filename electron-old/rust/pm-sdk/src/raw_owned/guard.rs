//! Parent-only checks. Publication invokes these while engine/bridge locks are held.
use super::*;
use std::time::SystemTime;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FilePin {
    path: PathBuf,
    bytes: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}
impl FilePin {
    pub(super) fn capture(path: &Path) -> Result<Self> {
        let path = fs::canonicalize(path)?;
        let meta = fs::metadata(&path)?;
        ensure!(meta.is_file(), "owned RAW input is not a regular file");
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            path,
            bytes: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            Self::capture(&self.path)? == *self,
            "owned RAW input changed: {}",
            self.path.display()
        );
        Ok(())
    }
    pub(super) fn stamp(&self) -> (u64, SystemTime) {
        (self.bytes, self.modified)
    }
    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Inputs {
    pub source: FilePin,
    pub weights: FilePin,
    pub runtime: FilePin,
    pub dcp: Option<(FilePin, i32)>,
    pub decoded: usize,
    pub original: usize,
    pub raw_meta: String,
}
impl Inputs {
    pub(super) fn same_development(&self, other: &Self) -> bool {
        self.source == other.source && self.dcp == other.dcp && self.decoded == other.decoded
            && self.original == other.original && self.raw_meta == other.raw_meta
    }
    pub(super) fn check(&self) -> Result<()> {
        self.source.check()?;
        self.weights.check()?;
        self.runtime.check()?;
        if let Some((pin, _)) = &self.dcp {
            pin.check()?;
        }
        Ok(())
    }
}

pub(super) fn raw_meta_key(meta: Option<&pm_engine::dcp::RawColorMeta>) -> String {
    // Includes the calibration used by the DCP evaluator, not just camera name.
    format!("{meta:?}")
}

pub(super) struct Guard<'a> {
    pub operation: crate::OperationStamp,
    pub session: &'a Session,
    pub inputs: &'a Inputs,
    pub epoch: &'a ImageEpoch,
    pub model_identity: &'a serde_json::Value,
    pub analysis: Option<usize>,
}
impl Guard<'_> {
    pub(super) fn check(&self, epoch: &ImageEpoch) -> Result<()> {
        self.session.cancel.check_stamp(&self.operation)?;
        ensure!(
            epoch == self.epoch,
            "owned RAW complete image epoch changed"
        );
        self.inputs.check()?;
        ensure!(
            self.session.doc.source_stamp == Some(self.inputs.source.stamp())
                && self.session.doc.path.as_deref() == Some(self.inputs.source.path.as_path())
                && self
                    .session
                    .doc
                    .decoded
                    .as_ref()
                    .map(|d| Arc::as_ptr(d) as usize)
                    == Some(self.inputs.decoded)
                && self.session.sync.raw_owned.original.as_ref().map(|d| Arc::as_ptr(d) as usize)
                    == Some(self.inputs.original)
                && raw_meta_key(self.session.doc.raw_color_meta.as_ref()) == self.inputs.raw_meta,
            "owned RAW document/development identity changed"
        );
        ensure!(
            self.session
                .doc
                .analysis
                .as_ref()
                .map(|a| Arc::as_ptr(a) as usize)
                == self.analysis,
            "owned RAW analysis changed during preparation"
        );
        let dcp = self
            .session
            .sync
            .active_dcp_key
            .as_ref()
            .map(|(p, amount)| -> Result<_> { Ok((FilePin::capture(Path::new(p))?, *amount)) })
            .transpose()?;
        ensure!(dcp == self.inputs.dcp, "owned RAW DCP identity changed");
        ensure!(
            self.model_identity["load_session_id"].as_u64() == Some(epoch.model.session)
                && parse_digest(
                    self.model_identity["weights_sha256"]
                        .as_str()
                        .context("missing loaded weights identity")?
                )? == epoch.model.weights_sha256,
            "owned RAW loaded session/weights identity changed"
        );
        // No renderer, bridge or model mutex may be reentered from this callback.
        Ok(())
    }
}

pub(super) fn parse_digest(hex: &str) -> Result<[u8; 32]> {
    ensure!(
        hex.len() == 64 && hex.is_ascii(),
        "invalid loaded model SHA-256"
    );
    let mut digest = [0; 32];
    for (byte, pair) in digest.iter_mut().zip(hex.as_bytes().chunks_exact(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
    }
    Ok(digest)
}
