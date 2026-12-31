//! `PMCBLOB1` immutable container format with 4 MiB independent Zstd level-1 chunks,
//! per-chunk + full-payload SHA-256 verification, bounded header parsing, and atomic writes.

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const BLOB_MAGIC: [u8; 8] = *b"PMCBLOB1";
pub const BLOB_VERSION: u32 = 1;
pub const DEFAULT_CHUNK_BYTES: u32 = 4 * 1024 * 1024;
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;
pub const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;
pub const ZSTD_LEVEL: i32 = 1;
const FIXED_HEADER_BYTES: usize = 8 + 4 + 4 + 4 + 4 + 4 + 8 + 32; // 68 bytes
const CHUNK_ENTRY_BYTES: usize = 4 + 4 + 32; // 40 bytes

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CanonicalF32Digest(pub [u8; 32]);

/// Validate finiteness and normalize `-0.0` -> `+0.0` before hashing (`P0-2`).
pub fn hash_canonical_f32_slice(values: &[f32]) -> Result<CanonicalF32Digest> {
    let mut hasher = Sha256::new();
    hasher.update((values.len() as u64).to_le_bytes());
    for (idx, &v) in values.iter().enumerate() {
        ensure!(
            v.is_finite(),
            "non-finite f32 at index {idx} cannot enter persistent identity"
        );
        let normalized = if v == 0.0 { 0.0f32 } else { v };
        hasher.update(normalized.to_le_bytes());
    }
    Ok(CanonicalF32Digest(hasher.finalize().into()))
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChunkMeta {
    pub raw_len: u32,
    pub compressed_len: u32,
    pub raw_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlobHeader {
    pub version: u32,
    pub chunk_size: u32,
    pub chunk_count: u32,
    pub manifest_len: u32,
    pub logical_len: u64,
    pub logical_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedBlob {
    pub manifest_bytes: Vec<u8>,
    pub payload: Vec<u8>,
    pub logical_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct WrittenBlobInfo {
    pub final_path: PathBuf,
    pub blob_bytes: u64,
    pub logical_sha256: [u8; 32],
}

/// Write a `PMCBLOB1` file atomically using same-volume `.tmp.<pid>.<seq>` + fsync + rename + fsync(dir).
pub fn write_blob_atomic(
    final_path: &Path,
    manifest_bytes: &[u8],
    payload: &[u8],
    chunk_size_override: Option<u32>,
) -> Result<WrittenBlobInfo> {
    write_blob_atomic_with_check(final_path, manifest_bytes, payload, chunk_size_override, &|| Ok(()))
}

/// Check between bounded hashing/compression/IO batches and before atomic publication.
pub fn write_blob_atomic_with_check(
    final_path: &Path,
    manifest_bytes: &[u8],
    payload: &[u8],
    chunk_size_override: Option<u32>,
    check: &dyn Fn() -> Result<()>,
) -> Result<WrittenBlobInfo> {
    write_blob_atomic_stream_with_check(
        final_path, manifest_bytes, payload.len(), chunk_size_override, check,
        |out| { out.write_all(payload)?; Ok(()) },
    )
}

// Level-1 single-threaded 4 MiB chunks use less than this; checked after each compression.
const ZSTD_COMPRESSOR_RAM_BYTES: usize = 8 * 1024 * 1024;

/// Encoder RAM, independent of total payload size; excludes the caller's retained input.
pub fn estimate_streaming_ram_bytes(payload_len: usize) -> u64 {
    let chunk = payload_len.min(MAX_CHUNK_BYTES);
    (chunk + zstd::zstd_safe::compress_bound(chunk) + ZSTD_COMPRESSOR_RAM_BYTES) as u64
}

/// Encode directly into bounded chunks, backfilling the existing PMCBLOB1 directory on disk.
pub fn write_blob_atomic_stream_with_check(
    final_path: &Path,
    manifest_bytes: &[u8],
    payload_len: usize,
    chunk_size_override: Option<u32>,
    check: &dyn Fn() -> Result<()>,
    encode: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<WrittenBlobInfo> {
    stage_blob_with_check(final_path, manifest_bytes, payload_len, chunk_size_override, check, encode)?
        .publish(check)
}

/// The temporary inode is private until the store has serialized quota checks and publication.
pub(crate) struct StagedBlob {
    temp_path: Option<PathBuf>,
    pub(crate) info: WrittenBlobInfo,
}

impl StagedBlob {
    pub(crate) fn publish(mut self, check: &dyn Fn() -> Result<()>) -> Result<WrittenBlobInfo> {
        check()?;
        fs::rename(self.temp_path.as_ref().context("blob already published")?, &self.info.final_path)?;
        self.temp_path.take();
        fsync_dir(self.info.final_path.parent().context("blob destination requires parent")?)?;
        Ok(self.info.clone())
    }
}

impl Drop for StagedBlob {
    fn drop(&mut self) {
        if let Some(path) = self.temp_path.take() { let _ = fs::remove_file(path); }
    }
}

pub(crate) fn stage_blob_with_check(
    final_path: &Path,
    manifest_bytes: &[u8],
    payload_len: usize,
    chunk_size_override: Option<u32>,
    check: &dyn Fn() -> Result<()>,
    encode: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<StagedBlob> {
    check()?;
    ensure!(
        manifest_bytes.len() <= MAX_MANIFEST_BYTES,
        "blob manifest {} exceeds 1 MiB cap",
        manifest_bytes.len()
    );
    let chunk_size = chunk_size_override.unwrap_or(DEFAULT_CHUNK_BYTES);
    ensure!(
        chunk_size > 0 && chunk_size as usize <= MAX_CHUNK_BYTES,
        "invalid blob chunk size {chunk_size}"
    );
    let parent = final_path
        .parent()
        .context("blob destination path requires a parent directory")?;
    fs::create_dir_all(parent)?;
    let logical_len = u64::try_from(payload_len).context("payload length overflow")?;
    let chunk_count = u32::try_from(logical_len.div_ceil(chunk_size as u64))
        .context("chunk count overflow")?;
    let table_offset = (FIXED_HEADER_BYTES + 32 + manifest_bytes.len()) as u64;
    let payload_offset = table_offset + chunk_count as u64 * CHUNK_ENTRY_BYTES as u64;

    let tmp_name = format!(
        ".tmp.{}.{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let file_stem = final_path.file_name().and_then(|s| s.to_str()).unwrap_or("blob");
    let tmp_path = parent.join(format!("{file_stem}{tmp_name}"));
    let write_res = (|| -> Result<(u64, [u8; 32])> {
        check()?;
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp_path)
            .with_context(|| format!("create temp blob {}", tmp_path.display()))?;
        file.write_all(&BLOB_MAGIC)?;
        file.write_all(&BLOB_VERSION.to_le_bytes())?;
        file.write_all(&1u32.to_le_bytes())?;
        file.write_all(&chunk_size.to_le_bytes())?;
        file.write_all(&chunk_count.to_le_bytes())?;
        file.write_all(&(manifest_bytes.len() as u32).to_le_bytes())?;
        file.write_all(&logical_len.to_le_bytes())?;
        file.write_all(&[0; 32])?; // Full hash is backfilled after encoding.
        file.write_all(&sha256_bytes(manifest_bytes))?;
        file.write_all(manifest_bytes)?;
        file.set_len(payload_offset)?;
        file.seek(SeekFrom::Start(payload_offset))?;

        let capacity = payload_len.min(chunk_size as usize);
        let mut out = ChunkWriter {
            file: &mut file, check, expected_len: payload_len, written_len: 0,
            table_offset, payload_offset, chunks_written: 0,
            raw: Vec::with_capacity(capacity),
            compressed: Vec::with_capacity(zstd::zstd_safe::compress_bound(capacity)),
            capacity,
            compressor: zstd::bulk::Compressor::new(ZSTD_LEVEL)?,
            digest: Sha256::new(), error: None,
        };
        let encoded = encode(&mut out);
        // Preserve typed cancellation/errors across std::io::Write's error boundary.
        if let Some(error) = out.error.take() { return Err(error); }
        encoded?;
        ensure!(out.written_len == payload_len, "encoded blob length differs from declared length");
        out.finish_chunk()?;
        ensure!(out.chunks_written == chunk_count, "encoded blob chunk count mismatch");
        let logical_sha256: [u8; 32] = out.digest.finalize().into();
        check()?;
        file.seek(SeekFrom::Start(36))?;
        file.write_all(&logical_sha256)?;
        file.flush()?;
        file.sync_all()?;
        check()?;
        Ok((file.metadata()?.len(), logical_sha256))
    })();
    let (blob_bytes, logical_sha256) = match write_res {
        Ok(info) => info,
        Err(error) => { let _ = fs::remove_file(&tmp_path); return Err(error); }
    };
    Ok(StagedBlob {
        temp_path: Some(tmp_path),
        info: WrittenBlobInfo { final_path: final_path.to_path_buf(), blob_bytes, logical_sha256 },
    })
}

struct ChunkWriter<'a> {
    file: &'a mut File,
    check: &'a dyn Fn() -> Result<()>,
    expected_len: usize,
    written_len: usize,
    table_offset: u64,
    payload_offset: u64,
    chunks_written: u32,
    raw: Vec<u8>,
    compressed: Vec<u8>,
    capacity: usize,
    compressor: zstd::bulk::Compressor<'static>,
    digest: Sha256,
    error: Option<anyhow::Error>,
}

impl ChunkWriter<'_> {
    fn finish_chunk(&mut self) -> Result<()> {
        if self.raw.is_empty() { return Ok(()); }
        (self.check)()?;
        self.compressed.clear();
        self.compressor.compress_to_buffer(&self.raw, &mut self.compressed)?;
        ensure!(self.compressor.context_mut().sizeof() <= ZSTD_COMPRESSOR_RAM_BYTES,
            "zstd compressor exceeds reserved RAM");
        (self.check)()?;
        self.file.seek(SeekFrom::Start(self.payload_offset))?;
        self.file.write_all(&self.compressed)?;
        self.payload_offset += self.compressed.len() as u64;
        self.file.seek(SeekFrom::Start(self.table_offset + self.chunks_written as u64 * CHUNK_ENTRY_BYTES as u64))?;
        self.file.write_all(&(self.raw.len() as u32).to_le_bytes())?;
        self.file.write_all(&(self.compressed.len() as u32).to_le_bytes())?;
        self.file.write_all(&sha256_bytes(&self.raw))?;
        self.chunks_written += 1;
        self.raw.clear();
        Ok(())
    }
}

impl Write for ChunkWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let result = (|| -> Result<usize> {
            (self.check)()?;
            ensure!(bytes.len() <= self.expected_len - self.written_len,
                "encoded blob exceeds declared length");
            let count = bytes.len().min(self.capacity - self.raw.len());
            self.raw.extend_from_slice(&bytes[..count]);
            self.digest.update(&bytes[..count]);
            self.written_len += count;
            if self.raw.len() == self.capacity { self.finish_chunk()?; }
            Ok(count)
        })();
        result.map_err(|error| {
            self.error = Some(error);
            std::io::Error::other("blob chunk encoding failed")
        })
    }

    fn flush(&mut self) -> std::io::Result<()> { self.file.flush() }
}

/// Estimate conservative staging size needed before writing a blob (`payload + manifest + overhead`).
pub fn estimate_staging_bytes(manifest_len: usize, payload_len: usize) -> Result<u64> {
    let chunk_bound = payload_len / MAX_CHUNK_BYTES + 1;
    let header_and_table = FIXED_HEADER_BYTES
        .checked_add(32)
        .and_then(|v| v.checked_add(manifest_len))
        .and_then(|v| v.checked_add(chunk_bound.saturating_mul(CHUNK_ENTRY_BYTES)))
        .context("staging estimate header overflow")?;
    // Zstd worst-case expansion guard (tiny margin for incompressible blocks)
    let payload_bound = payload_len
        .checked_add(payload_len / 128 + 4096)
        .context("staging estimate payload overflow")?;
    u64::try_from(header_and_table.saturating_add(payload_bound))
        .context("staging estimate u64 overflow")
}

/// Read and strictly verify a `PMCBLOB1` blob from an already opened & shared-locked file handle.
pub fn read_blob_from_locked_file(file: &mut File, max_logical_bytes: u64) -> Result<DecodedBlob> {
    read_blob_from_locked_file_with_check(file, max_logical_bytes, &|| Ok(()))
}

pub fn read_blob_from_locked_file_with_check(
    file: &mut File,
    max_logical_bytes: u64,
    check: &dyn Fn() -> Result<()>,
) -> Result<DecodedBlob> {
    check()?;
    file.seek(SeekFrom::Start(0))?;
    let mut fixed = [0u8; FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed)
        .context("truncated PMCBLOB1 fixed header")?;
    ensure!(fixed[0..8] == BLOB_MAGIC, "invalid blob magic");
    let version = u32::from_le_bytes(fixed[8..12].try_into()?);
    ensure!(version == BLOB_VERSION, "unsupported blob version {version}");
    let compression = u32::from_le_bytes(fixed[12..16].try_into()?);
    ensure!(compression == 1, "unsupported compression mode {compression}");
    let chunk_size = u32::from_le_bytes(fixed[16..20].try_into()?);
    let chunk_count = u32::from_le_bytes(fixed[20..24].try_into()?);
    let manifest_len = u32::from_le_bytes(fixed[24..28].try_into()?);
    let logical_len = u64::from_le_bytes(fixed[28..36].try_into()?);
    let logical_sha256: [u8; 32] = fixed[36..68].try_into()?;

    ensure!(
        chunk_size > 0 && chunk_size as usize <= MAX_CHUNK_BYTES,
        "corrupt blob chunk size {chunk_size}"
    );
    ensure!(
        manifest_len as usize <= MAX_MANIFEST_BYTES,
        "manifest length {manifest_len} exceeds 1 MiB limit"
    );
    ensure!(
        logical_len <= max_logical_bytes,
        "blob logical length {logical_len} exceeds cap {max_logical_bytes}"
    );
    let expected_chunks = if logical_len == 0 {
        0u64
    } else {
        logical_len.div_ceil(chunk_size as u64)
    };
    ensure!(
        chunk_count as u64 == expected_chunks,
        "chunk_count {chunk_count} mismatches expected {expected_chunks}"
    );

    let mut manifest_sha = [0u8; 32];
    file.read_exact(&mut manifest_sha)?;
    let mut manifest_bytes = vec![0u8; manifest_len as usize];
    file.read_exact(&mut manifest_bytes)?;
    ensure!(
        sha256_bytes(&manifest_bytes) == manifest_sha,
        "manifest checksum mismatch"
    );

    let file_len = file.metadata()?.len();
    let table_bytes = (chunk_count as u64)
        .checked_mul(CHUNK_ENTRY_BYTES as u64)
        .context("chunk table size overflow")?;
    let header_end = (FIXED_HEADER_BYTES as u64)
        .checked_add(32)
        .and_then(|v| v.checked_add(manifest_len as u64))
        .and_then(|v| v.checked_add(table_bytes))
        .context("header bounds overflow")?;
    ensure!(header_end <= file_len, "blob truncated before chunk payloads");

    // One page covers 4 GiB at the default chunk size. Tiny chunks must not force an
    // allocation proportional to an untrusted directory, even for a sparse file.
    const PAGE: usize = 1024;
    let count = chunk_count as usize;
    let mut entries = Vec::with_capacity(count.min(PAGE));
    let mut reader = std::io::BufReader::new(file);
    let mut max_compressed = 0;
    let mut raw_sum = 0u64;
    let mut comp_sum = 0u64;
    for idx in 0..count {
        check()?;
        let meta = read_chunk_meta(&mut reader, chunk_size)?;
        raw_sum = raw_sum
            .checked_add(meta.raw_len as u64)
            .context("chunk raw sum overflow")?;
        comp_sum = comp_sum
            .checked_add(meta.compressed_len as u64)
            .context("chunk compressed sum overflow")?;
        max_compressed = max_compressed.max(meta.compressed_len as usize);
        if idx < PAGE {
            entries.push(meta);
        }
    }
    ensure!(raw_sum == logical_len, "chunk raw sum != logical_len");
    ensure!(
        header_end.checked_add(comp_sum) == Some(file_len),
        "blob compressed payload bounds mismatch"
    );

    check()?;
    let payload_cap = usize::try_from(logical_len).context("payload exceeds address space")?;
    let mut payload = vec![0u8; payload_cap];
    let mut digest = Sha256::new();
    let mut payload_offset = header_end;
    let workers = if count >= 4 && payload_cap >= 16 * 1024 * 1024 {
        std::thread::available_parallelism().map_or(2, usize::from).clamp(2, 4)
    } else {
        1
    };
    if workers > 1 {
        let mut comp_batch: Vec<Vec<u8>> = (0..workers).map(|_| Vec::new()).collect();
        let mut idx = 0usize;
        let mut write_off = 0usize;
        while idx < count {
            check()?;
            let batch_n = (count - idx).min(workers);
            let batch_start_off = write_off;
            let mut batch_bytes = 0usize;
            for lane in 0..batch_n {
                let c_idx = idx + lane;
                if c_idx != 0 && c_idx % PAGE == 0 {
                    reader.seek(SeekFrom::Start(header_end - table_bytes + c_idx as u64 * CHUNK_ENTRY_BYTES as u64))?;
                    entries.clear();
                    for _ in 0..PAGE.min(count - c_idx) {
                        check()?;
                        entries.push(read_chunk_meta(&mut reader, chunk_size)?);
                    }
                    reader.seek(SeekFrom::Start(payload_offset))?;
                }
                let meta = &entries[c_idx % PAGE];
                let len = meta.raw_len as usize;
                ensure!(len <= payload_cap - write_off, "chunk exceeds logical length");
                comp_batch[lane].resize(meta.compressed_len as usize, 0);
                reader.read_exact(&mut comp_batch[lane])
                    .with_context(|| format!("truncated compressed chunk {c_idx}"))?;
                payload_offset += meta.compressed_len as u64;
                write_off += len;
                batch_bytes += len;
            }
            check()?;
            let batch_dst = &mut payload[batch_start_off..write_off];
            let metas: Vec<(usize, ChunkMeta)> = (0..batch_n)
                .map(|lane| (idx + lane, entries[(idx + lane) % PAGE].clone()))
                .collect();
            let mut offset_in_batch = 0usize;
            let mut slices = Vec::with_capacity(batch_n);
            let mut rem = batch_dst;
            for (_, meta) in &metas {
                let len = meta.raw_len as usize;
                let (head, tail) = rem.split_at_mut(len);
                slices.push(head);
                rem = tail;
                offset_in_batch += len;
            }
            debug_assert_eq!(offset_in_batch, batch_bytes);
            let mut results: Vec<Result<()>> = (0..batch_n).map(|_| Ok(())).collect();
            std::thread::scope(|scope| {
                for ((slot, (c_idx, meta)), (comp, raw)) in results
                    .iter_mut()
                    .zip(metas.iter())
                    .zip(comp_batch[..batch_n].iter().zip(slices.into_iter()))
                {
                    scope.spawn(move || {
                        *slot = (|| -> Result<()> {
                            let mut dec = zstd::bulk::Decompressor::new()
                                .context("create zstd chunk decompressor")?;
                            let written = dec.decompress_to_buffer(comp, raw)
                                .with_context(|| format!("zstd decompress failed on chunk {c_idx}"))?;
                            ensure!(written == raw.len(), "decompressed chunk {c_idx} length mismatch");
                            ensure!(sha256_bytes(raw) == meta.raw_sha256, "chunk {c_idx} sha256 mismatch");
                            Ok(())
                        })();
                    });
                }
            });
            for res in results {
                res?;
            }
            check()?;
            digest.update(&payload[batch_start_off..write_off]);
            idx += batch_n;
        }
    } else {
        let mut decompressor = zstd::bulk::Decompressor::new()
            .context("create zstd chunk decompressor")?;
        let mut compressed = vec![0u8; max_compressed];
        let mut write_off = 0usize;
        for idx in 0..count {
            check()?;
            if idx != 0 && idx % PAGE == 0 {
                reader.seek(SeekFrom::Start(header_end - table_bytes + idx as u64 * CHUNK_ENTRY_BYTES as u64))?;
                entries.clear();
                for _ in 0..PAGE.min(count - idx) {
                    check()?;
                    entries.push(read_chunk_meta(&mut reader, chunk_size)?);
                }
                reader.seek(SeekFrom::Start(payload_offset))?;
            }
            let meta = &entries[idx % PAGE];
            let comp = compressed.get_mut(..meta.compressed_len as usize).context("chunk size changed")?;
            reader.read_exact(comp)
                .with_context(|| format!("truncated compressed chunk {idx}"))?;
            check()?;
            let len = meta.raw_len as usize;
            ensure!(len <= payload_cap - write_off, "chunk exceeds logical length");
            let raw = &mut payload[write_off..write_off + len];
            let written = decompressor.decompress_to_buffer(comp, raw)
                .with_context(|| format!("zstd decompress failed on chunk {idx}"))?;
            ensure!(written == len, "decompressed chunk {idx} length mismatch");
            check()?;
            ensure!(sha256_bytes(raw) == meta.raw_sha256, "chunk {idx} sha256 mismatch");
            check()?;
            digest.update(raw);
            write_off += len;
            payload_offset += meta.compressed_len as u64;
        }
    }
    check()?;
    ensure!(payload.len() == payload_cap && payload_offset == file_len, "blob payload bounds mismatch");
    ensure!(<[u8; 32]>::from(digest.finalize()) == logical_sha256, "blob full payload sha256 mismatch");

    Ok(DecodedBlob {
        manifest_bytes,
        payload,
        logical_sha256,
    })
}

fn read_chunk_meta(file: &mut impl Read, chunk_size: u32) -> Result<ChunkMeta> {
    let mut entry = [0u8; CHUNK_ENTRY_BYTES];
    file.read_exact(&mut entry)?;
    let meta = ChunkMeta {
        raw_len: u32::from_le_bytes(entry[0..4].try_into()?),
        compressed_len: u32::from_le_bytes(entry[4..8].try_into()?),
        raw_sha256: entry[8..40].try_into()?,
    };
    ensure!(meta.raw_len > 0 && meta.raw_len <= chunk_size, "invalid chunk raw_len {}", meta.raw_len);
    ensure!(meta.compressed_len > 0
        && meta.compressed_len as usize <= zstd::zstd_safe::compress_bound(meta.raw_len as usize),
        "invalid chunk compressed_len {} for raw_len {}", meta.compressed_len, meta.raw_len);
    Ok(meta)
}

pub fn fsync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        if let Ok(d) = File::open(dir) {
            d.sync_all()?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Remove orphan `.tmp.<pid>.<seq>` files under `dir` whose owner PID matches dead processes
/// (or unconditionally when `ignore_live_pids == true` during explicit maintenance tests).
pub fn sweep_orphan_temps(root: &Path, ignore_live_pids: bool) -> Result<usize> {
    if !root.exists() {
        return Ok(0);
    }
    let mut removed = 0usize;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                stack.push(path);
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(pid) = parse_temp_pid(name) {
                if !ignore_live_pids {
                    if !owner_is_dead(pid) {
                        continue;
                    }
                    // A header fragment cannot be published. Give other orphans a grace period.
                    let Ok(meta) = entry.metadata() else { continue };
                    if meta.len() >= FIXED_HEADER_BYTES as u64
                        && !meta.modified().ok().and_then(|t| t.elapsed().ok())
                            .is_some_and(|age| age >= std::time::Duration::from_secs(300))
                    {
                        continue;
                    }
                }
                if fs::remove_file(&path).is_ok() {
                    removed += 1;
                }
            }
        }
    }
    Ok(removed)
}

fn parse_temp_pid(name: &str) -> Option<u32> {
    let idx = name.rfind(".tmp.")?;
    let suffix = &name[idx + 5..];
    let (pid, sequence) = suffix.split_once('.')?;
    sequence.parse::<u64>().ok()?;
    pid.parse::<u32>().ok().filter(|pid| *pid != 0)
}

fn owner_is_dead(pid: u32) -> bool {
    if pid == std::process::id() {
        return false;
    }
    #[cfg(unix)]
    {
        let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
        // Signal zero probes existence only. EPERM and other unknowns are not death.
        unsafe { libc::kill(pid, 0) == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) }
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, id: u32) -> *mut c_void;
            fn GetExitCodeProcess(process: *mut c_void, code: *mut u32) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_INVALID_PARAMETER: i32 = 87;
        const STILL_ACTIVE: u32 = 259;
        // SAFETY: this handle is owned here and closed once after querying the exit code.
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_INVALID_PARAMETER);
            }
            let mut code = 0;
            let queried = GetExitCodeProcess(handle, &mut code) != 0;
            CloseHandle(handle);
            queried && code != STILL_ACTIVE
        }
    }
    #[cfg(not(any(unix, windows)))]
    false
}
