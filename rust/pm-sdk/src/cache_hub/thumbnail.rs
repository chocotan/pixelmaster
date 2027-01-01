//! Verified-source thumbnails and the stat-keyed fast path used by the filmstrip.
use super::{BackgroundCacheHandle, SessionCacheHub};
use anyhow::Result;
use pm_cache::{stat_file, CachePartition, PinLevel, PutBlobRequest};
use std::path::Path;

impl SessionCacheHub {
    /// Return the JPEG and whether it is available in the persistent store.
    pub(super) fn thumbnail_for_source(
        &self,
        path: &Path,
        known_sha256: Option<[u8; 32]>,
        max_edge: u32,
        stop: impl Fn() -> bool,
    ) -> Result<(Vec<u8>, bool)> {
        const MAX_BYTES: u64 = 16 * 1024 * 1024;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let Some(store) = &self.store else {
            return Ok((pm_engine::thumbnail(path, max_edge)?, false));
        };
        let source_sha256 = match known_sha256 {
            Some(sha) => sha,
            None => self.source_sha256(path)?,
        };
        let key_hex: String = source_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let route = pm_engine::source_decoder_route(path);
        let blob_key = format!("thumb-v2-{route}-{key_hex}-{max_edge}");
        let manifest = serde_json::to_vec(&serde_json::json!({
            "role": "ThumbnailJpeg",
            "source_sha256": key_hex,
            "decoder_route": route,
            "decoder_revision": pm_engine::decode::SOURCE_DECODER_REVISION,
            "max_edge": max_edge,
        }))?;
        let valid_jpeg = |bytes: &[u8]| {
            image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Jpeg)
                .into_dimensions()
                .is_ok_and(|(w, h)| w > 0 && h > 0 && w.max(h) <= max_edge)
        };
        if let Ok(Some(blob)) = store.get_blob(&blob_key, MAX_BYTES) {
            if blob.manifest_bytes == manifest && valid_jpeg(&blob.payload) {
                return Ok((blob.payload, true));
            }
        }
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let stat = stat_file(path)?;
        let jpeg = pm_engine::thumbnail(path, max_edge)?;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        anyhow::ensure!(
            pm_cache::source_token::verified_file_sha256(path, &stat)? == source_sha256,
            "source changed during thumbnail generation"
        );
        anyhow::ensure!(valid_jpeg(&jpeg), "invalid thumbnail JPEG");
        let stored = jpeg.len() as u64 <= MAX_BYTES
            && store.put_blob_with_check(PutBlobRequest {
                blob_key: &blob_key,
                partition: CachePartition::OriginalPyramidAndThumbs,
                manifest_bytes: &manifest,
                payload: &jpeg,
                pin_level: PinLevel::SoftProject,
                epoch: 1,
            }, &|| {
                anyhow::ensure!(!stop(), "thumbnail cancelled");
                Ok(())
            }).is_ok();
        Ok((jpeg, stored))
    }

    /// Fast stat-keyed thumbnail lookup/store (`SourceFileStat` + path + decoder route + revision).
    /// Avoids reading and SHA-256 hashing full 60–80 MB RAW files just to load a 384px thumbnail.
    fn thumbnail_for_source_stat(
        &self,
        path: &Path,
        max_edge: u32,
        stop: impl Fn() -> bool,
    ) -> Result<(Vec<u8>, bool)> {
        const MAX_BYTES: u64 = 16 * 1024 * 1024;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let Some(store) = &self.store else {
            return Ok((pm_engine::thumbnail(path, max_edge)?, false));
        };
        let stat = stat_file(path)?;
        let route = pm_engine::source_decoder_route(path);
        let stat_hash = pm_cache::sha256_bytes(&serde_json::to_vec(&(
            "thumb-stat-v1",
            stat.canonical_path.as_str(),
            stat.volume_id,
            stat.file_id,
            stat.byte_len,
            stat.mtime_ns,
            stat.ctime_ns,
            route,
            pm_engine::decode::SOURCE_DECODER_REVISION,
            max_edge,
        ))?);
        let key_hex: String = stat_hash.iter().map(|b| format!("{b:02x}")).collect();
        let blob_key = format!("thumb-stat-v1-{route}-{key_hex}-{max_edge}");
        let manifest = serde_json::to_vec(&serde_json::json!({
            "role": "ThumbnailJpegStat",
            "stat_hash": key_hex,
            "decoder_route": route,
            "decoder_revision": pm_engine::decode::SOURCE_DECODER_REVISION,
            "max_edge": max_edge,
        }))?;
        let valid_jpeg = |bytes: &[u8]| {
            image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Jpeg)
                .into_dimensions()
                .is_ok_and(|(w, h)| w > 0 && h > 0 && w.max(h) <= max_edge)
        };
        if let Ok(Some(blob)) = store.get_blob(&blob_key, MAX_BYTES) {
            if blob.manifest_bytes == manifest && valid_jpeg(&blob.payload) {
                return Ok((blob.payload, true));
            }
        }
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let jpeg = pm_engine::thumbnail(path, max_edge)?;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        anyhow::ensure!(
            stat_file(path)? == stat,
            "source changed during thumbnail generation"
        );
        anyhow::ensure!(valid_jpeg(&jpeg), "invalid thumbnail JPEG");
        let stored = jpeg.len() as u64 <= MAX_BYTES
            && store.put_blob_with_check(PutBlobRequest {
                blob_key: &blob_key,
                partition: CachePartition::OriginalPyramidAndThumbs,
                manifest_bytes: &manifest,
                payload: &jpeg,
                pin_level: PinLevel::SoftProject,
                epoch: 1,
            }, &|| {
                anyhow::ensure!(!stop(), "thumbnail cancelled");
                Ok(())
            }).is_ok();
        Ok((jpeg, stored))
    }
}

impl BackgroundCacheHandle {
    pub fn read_thumbnail_cached(&self, path: &Path, max_edge: u32) -> Result<Vec<u8>> {
        self.read_thumbnail_fast(path, max_edge)
    }

    pub fn read_thumbnail_fast(&self, path: &Path, max_edge: u32) -> Result<Vec<u8>> {
        self.hub
            .thumbnail_for_source_stat(path, max_edge.max(64), || false)
            .map(|(jpeg, _)| jpeg)
    }
}
