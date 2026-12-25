use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

pub const SOURCE_FINGERPRINT_SCHEMA_VERSION: u32 = 1;

/// Location-independent identity for source bytes and the revisions that affect decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceFingerprint {
    pub schema_version: u32,
    pub content_sha256: String,
    pub byte_len: u64,
    /// EXIF orientation value (1..=8); sources without a usable tag use 1.
    pub orientation: u16,
    /// Stable branch used by `pm_engine::decode_file` (for example `libraw` or `raster`).
    pub decoder_route: String,
    pub decoder_revision: String,
    pub profile_revision: String,
    pub crop_revision: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceFingerprintError {
    UnsupportedSchema(u32),
    InvalidContentSha256,
    InvalidOrientation(u16),
    EmptyRevision(&'static str),
}

impl fmt::Display for SourceFingerprintError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchema(version) => {
                write!(formatter, "unsupported source fingerprint schema {version}")
            }
            Self::InvalidContentSha256 => {
                write!(
                    formatter,
                    "content SHA-256 must be 64 lowercase hex characters"
                )
            }
            Self::InvalidOrientation(orientation) => {
                write!(
                    formatter,
                    "source orientation must be in 1..=8, got {orientation}"
                )
            }
            Self::EmptyRevision(field) => write!(formatter, "{field} must not be empty"),
        }
    }
}

impl std::error::Error for SourceFingerprintError {}

impl SourceFingerprint {
    pub fn validate(&self) -> Result<(), SourceFingerprintError> {
        if self.schema_version != SOURCE_FINGERPRINT_SCHEMA_VERSION {
            return Err(SourceFingerprintError::UnsupportedSchema(
                self.schema_version,
            ));
        }
        if self.content_sha256.len() != 64
            || !self
                .content_sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(SourceFingerprintError::InvalidContentSha256);
        }
        if !(1..=8).contains(&self.orientation) {
            return Err(SourceFingerprintError::InvalidOrientation(self.orientation));
        }
        for (field, value) in [
            ("decoderRoute", self.decoder_route.as_str()),
            ("decoderRevision", self.decoder_revision.as_str()),
            ("profileRevision", self.profile_revision.as_str()),
            ("cropRevision", self.crop_revision.as_str()),
        ] {
            if value.is_empty() {
                return Err(SourceFingerprintError::EmptyRevision(field));
            }
        }
        Ok(())
    }

    /// Stable key that excludes the absolute source path. Encoding is explicit and does not depend
    /// on JSON ordering; decoder route remains part of identity because extension changes can
    /// switch between LibRaw and raster decoding.
    pub fn cache_key(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"pixelmaster-source-fingerprint\0");
        hash_u32(&mut hasher, self.schema_version);
        hash_string(&mut hasher, &self.content_sha256);
        hasher.update(self.byte_len.to_be_bytes());
        hasher.update(self.orientation.to_be_bytes());
        hash_string(&mut hasher, &self.decoder_route);
        hash_string(&mut hasher, &self.decoder_revision);
        hash_string(&mut hasher, &self.profile_revision);
        hash_string(&mut hasher, &self.crop_revision);
        format!("{:x}", hasher.finalize())
    }

    pub fn stable_digest(&self) -> String {
        self.cache_key()
    }
}

fn hash_u32(hasher: &mut Sha256, value: u32) {
    hasher.update(value.to_be_bytes());
}

fn hash_string(hasher: &mut Sha256, value: &str) {
    hash_u32(hasher, value.len() as u32);
    hasher.update(value.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fingerprint() -> SourceFingerprint {
        SourceFingerprint {
            schema_version: SOURCE_FINGERPRINT_SCHEMA_VERSION,
            content_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .into(),
            byte_len: 42,
            orientation: 6,
            decoder_route: "libraw".into(),
            decoder_revision: "decoder-v2".into(),
            profile_revision: "display-p3-v1".into(),
            crop_revision: "raw-crop-v3".into(),
        }
    }

    #[test]
    fn fingerprint_roundtrip_preserves_stable_path_independent_key() {
        let fingerprint = fingerprint();
        fingerprint.validate().unwrap();
        let key = fingerprint.cache_key();
        assert_eq!(key.len(), 64);

        let json = serde_json::to_string(&fingerprint).unwrap();
        assert!(!json.contains("path"));
        let restored: SourceFingerprint = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, fingerprint);
        assert_eq!(restored.cache_key(), key);
        assert_eq!(restored.stable_digest(), key);
    }

    #[test]
    fn every_identity_field_changes_the_key() {
        let original = fingerprint();
        let key = original.cache_key();

        let mut variants = Vec::new();
        let mut changed = original.clone();
        changed.content_sha256.replace_range(..1, "f");
        variants.push(changed);
        let mut changed = original.clone();
        changed.byte_len += 1;
        variants.push(changed);
        let mut changed = original.clone();
        changed.orientation = 3;
        variants.push(changed);
        let mut changed = original.clone();
        changed.decoder_route.push('x');
        variants.push(changed);
        let mut changed = original.clone();
        changed.decoder_revision.push('x');
        variants.push(changed);
        let mut changed = original.clone();
        changed.profile_revision.push('x');
        variants.push(changed);
        let mut changed = original.clone();
        changed.crop_revision.push('x');
        variants.push(changed);

        assert!(variants
            .into_iter()
            .all(|variant| variant.cache_key() != key));
    }

    #[test]
    fn validation_rejects_noncanonical_hash_orientation_and_revisions() {
        let mut invalid = fingerprint();
        invalid.content_sha256 = "A".repeat(64);
        assert_eq!(
            invalid.validate(),
            Err(SourceFingerprintError::InvalidContentSha256)
        );

        let mut invalid = fingerprint();
        invalid.orientation = 0;
        assert_eq!(
            invalid.validate(),
            Err(SourceFingerprintError::InvalidOrientation(0))
        );

        let mut invalid = fingerprint();
        invalid.crop_revision.clear();
        assert_eq!(
            invalid.validate(),
            Err(SourceFingerprintError::EmptyRevision("cropRevision"))
        );
    }
}
