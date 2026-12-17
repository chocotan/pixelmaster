//! Lossless, domain-versioned file metadata stamps for fast change detection and cache keying.

use sha2::{Digest, Sha256};
use std::fs::{self, Metadata};
use std::io;
use std::path::{Path, PathBuf};

const FILE_STAMP_DIGEST_DOMAIN: &[u8] = b"pm-cache.file_stamp.v1\0";

/// Strength of the filesystem identity captured by a [`FileStamp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StampStrength {
    /// Unix metadata stamp capturing `(dev, ino, ctime_ns, mtime_ns, byte_len)` plus lossless path bytes.
    StrongUnix,
    /// Non-Unix fallback stamp capturing `(mtime_ns, byte_len)` plus lossless path bytes.
    WeakFallback,
}

/// Canonical regular-file identity stamp validated to be non-empty.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileStamp {
    pub canonical_path: PathBuf,
    pub canonical_path_bytes: Vec<u8>,
    pub byte_len: u64,
    pub mtime_ns: i64,
    pub ctime_ns: Option<i64>,
    pub dev: Option<u64>,
    pub ino: Option<u64>,
    pub strength: StampStrength,
}

impl FileStamp {
    /// Canonicalize `path`, read filesystem metadata, and require a non-empty regular file.
    pub fn from_path(path: &Path) -> io::Result<Self> {
        let canonical = fs::canonicalize(path)?;
        let meta = fs::metadata(&canonical)?;
        Self::from_metadata(canonical, &meta)
    }

    /// Build a stamp from an already-canonicalized path and its `Metadata`, validating
    /// `meta.is_file() && meta.len() > 0`.
    pub fn from_metadata(canonical: PathBuf, meta: &Metadata) -> io::Result<Self> {
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("file stamp target is not a regular file: {}", canonical.display()),
            ));
        }
        let byte_len = meta.len();
        if byte_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("file stamp target is empty: {}", canonical.display()),
            ));
        }
        let canonical_path_bytes = path_lossless_bytes(&canonical);

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mtime_ns = meta
                .mtime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.mtime_nsec());
            let ctime_ns = meta
                .ctime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.ctime_nsec());
            Ok(Self {
                canonical_path: canonical,
                canonical_path_bytes,
                byte_len,
                mtime_ns,
                ctime_ns: Some(ctime_ns),
                dev: Some(meta.dev()),
                ino: Some(meta.ino()),
                strength: StampStrength::StrongUnix,
            })
        }

        #[cfg(not(unix))]
        {
            use std::time::UNIX_EPOCH;
            let modified = meta.modified()?;
            let mtime_ns = match modified.duration_since(UNIX_EPOCH) {
                Ok(dur) => dur.as_nanos().min(i64::MAX as u128) as i64,
                Err(err) => -(err.duration().as_nanos().min(i64::MAX as u128) as i64),
            };
            Ok(Self {
                canonical_path: canonical,
                canonical_path_bytes,
                byte_len,
                mtime_ns,
                ctime_ns: None,
                dev: None,
                ino: None,
                strength: StampStrength::WeakFallback,
            })
        }
    }

    /// Returns `true` when backed by strong Unix inode/ctime metadata.
    #[inline]
    pub const fn is_strong(&self) -> bool {
        matches!(self.strength, StampStrength::StrongUnix)
    }

    /// Returns the captured stamp strength.
    #[inline]
    pub const fn strength(&self) -> StampStrength {
        self.strength
    }

    /// Domain-versioned SHA-256 digest over all captured stamp fields (lossless canonical path
    /// bytes, byte length, timestamps, and Unix device/inode identity).
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(FILE_STAMP_DIGEST_DOMAIN);
        let strength_tag = match self.strength {
            StampStrength::StrongUnix => 1u8,
            StampStrength::WeakFallback => 2u8,
        };
        hasher.update([strength_tag]);
        hasher.update((self.canonical_path_bytes.len() as u64).to_le_bytes());
        hasher.update(&self.canonical_path_bytes);
        hasher.update(self.byte_len.to_le_bytes());
        hasher.update(self.mtime_ns.to_le_bytes());
        hash_opt_i64(&mut hasher, self.ctime_ns);
        hash_opt_u64(&mut hasher, self.dev);
        hash_opt_u64(&mut hasher, self.ino);
        hasher.finalize().into()
    }
}

fn path_lossless_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str()
            .encode_wide()
            .flat_map(u16::to_le_bytes)
            .collect()
    }
    #[cfg(not(any(unix, windows)))]
    {
        path.as_os_str().as_encoded_bytes().to_vec()
    }
}

fn hash_opt_i64(hasher: &mut Sha256, value: Option<i64>) {
    match value {
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(v.to_le_bytes());
        }
        None => {
            hasher.update([0u8]);
        }
    }
}

fn hash_opt_u64(hasher: &mut Sha256, value: Option<u64>) {
    match value {
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(v.to_le_bytes());
        }
        None => {
            hasher.update([0u8]);
        }
    }
}
