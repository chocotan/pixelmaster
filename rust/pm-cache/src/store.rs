//! Cross-process SQLite WAL cache store (`PMCBLOB1`), active reader leases with OS `flock`
//! protection, debounced logical access tracking (60s), and quota-enforced LRU GC.

use crate::blob::{
    estimate_staging_bytes, read_blob_from_locked_file_with_check, sweep_orphan_temps,
    stage_blob_with_check, DecodedBlob,
};
use crate::quota::{
    CachePartition, CacheQuotaBlocked, OsVolumeSpaceProbe, PinLevel, VolumeSpaceProbe,
};
use anyhow::{bail, ensure, Context, Result};
use fs4::FileExt;
use rusqlite::{params, Connection, OptionalExtension};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub const LEASE_TTL_NS: i64 = 30 * 1_000_000_000;
pub const LEASE_HEARTBEAT_NS: i64 = 5 * 1_000_000_000;
pub const ACCESS_DEBOUNCE_NS: i64 = 60 * 1_000_000_000;
static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateRecord {
    pub canonical_path: String,
    pub volume_id: u64,
    pub file_id: u64,
    pub byte_len: u64,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
    pub sample_sha256: [u8; 32],
    pub full_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutBlobRequest<'a> {
    pub blob_key: &'a str,
    pub partition: CachePartition,
    pub manifest_bytes: &'a [u8],
    pub payload: &'a [u8],
    pub pin_level: PinLevel,
    pub epoch: i64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutBlobStreamRequest<'a> {
    pub blob_key: &'a str,
    pub partition: CachePartition,
    pub manifest_bytes: &'a [u8],
    pub payload_len: usize,
    pub pin_level: PinLevel,
    pub epoch: i64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PartitionStats {
    pub active_bytes: u64,
    pub active_count: u64,
    pub cap_bytes: u64,
}

pub struct CacheStore {
    root: PathBuf,
    #[cfg(test)]
    db_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    space_probe: Arc<dyn VolumeSpaceProbe>,
    partition_caps_override: Mutex<std::collections::HashMap<CachePartition, u64>>,
    now_ns_override: Mutex<Option<i64>>,
}

impl CacheStore {
    pub fn open(root: &Path) -> Result<Self> {
        Self::open_with_probe(root, Arc::new(OsVolumeSpaceProbe))
    }

    pub fn open_with_probe(root: &Path, space_probe: Arc<dyn VolumeSpaceProbe>) -> Result<Self> {
        fs::create_dir_all(root)?;
        for partition in CachePartition::ALL {
            fs::create_dir_all(root.join(partition.subdir()))?;
        }
        let db_path = root.join(CachePartition::IndexAndControl.subdir()).join("index.sqlite3");
        let conn = Self::open_conn_at(&db_path)?;
        let store = Self {
            root: root.to_path_buf(),
            #[cfg(test)]
            db_path,
            conn: Arc::new(Mutex::new(conn)),
            space_probe,
            partition_caps_override: Mutex::new(std::collections::HashMap::new()),
            now_ns_override: Mutex::new(None),
        };
        store.init_schema()?;
        store.reconcile_startup()?;
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    // Open a fresh descriptor each time: flock must also exclude independent threads/stores.
    // Lock order is publication -> db_lock/SQLite -> nonblocking GC inode lock.
    fn publication_lock(&self, exclusive: bool) -> Result<File> {
        let file = OpenOptions::new().create(true).truncate(false).read(true).write(true)
            .open(self.root.join(CachePartition::IndexAndControl.subdir()).join("publication.lock"))?;
        if exclusive { FileExt::lock(&file)?; }
        else { FileExt::lock_shared(&file)?; }
        Ok(file)
    }

    /// Override one partition's quota ceiling cleanly in deterministic tests.
    pub fn set_partition_cap_for_test(&self, partition: CachePartition, cap_bytes: u64) {
        self.partition_caps_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(partition, cap_bytes);
    }

    /// Advance or freeze store logical clock cleanly in deterministic lease/debounce tests.
    pub fn set_now_ns_for_test(&self, now_ns: Option<i64>) {
        *self
            .now_ns_override
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = now_ns;
    }

    fn effective_cap(&self, partition: CachePartition) -> u64 {
        self.partition_caps_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&partition)
            .copied()
            .unwrap_or_else(|| partition.cap_bytes())
    }

    fn now_ns(&self) -> i64 {
        if let Some(over) = *self
            .now_ns_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
        {
            return over;
        }
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
            .unwrap_or(0)
    }

    fn open_conn_at(db_path: &Path) -> Result<Connection> {
        let conn = Connection::open(db_path)
            .with_context(|| format!("open SQLite WAL index {}", db_path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;
            PRAGMA cache_size = -16384;
            ",
        )?;
        Ok(conn)
    }

    #[cfg(test)]
    fn open_conn(&self) -> Result<Connection> {
        Self::open_conn_at(&self.db_path)
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS entries (
                blob_key TEXT PRIMARY KEY,
                partition TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                blob_bytes INTEGER NOT NULL,
                content_sha256 BLOB NOT NULL,
                soft_pin_project INTEGER NOT NULL DEFAULT 0,
                soft_pin_batch INTEGER NOT NULL DEFAULT 0,
                hard_pin_count INTEGER NOT NULL DEFAULT 0,
                last_access_ns INTEGER NOT NULL,
                created_ns INTEGER NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('active', 'deleting')),
                epoch INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_entries_partition_lru
                ON entries(partition, state, hard_pin_count, soft_pin_batch, soft_pin_project, last_access_ns);

            CREATE TABLE IF NOT EXISTS leases (
                lease_id TEXT PRIMARY KEY,
                blob_key TEXT NOT NULL,
                owner_pid INTEGER NOT NULL,
                acquired_ns INTEGER NOT NULL,
                expires_ns INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_leases_blob ON leases(blob_key, expires_ns);

            CREATE TABLE IF NOT EXISTS candidate_files (
                canonical_path TEXT PRIMARY KEY,
                volume_id INTEGER NOT NULL,
                file_id INTEGER NOT NULL,
                byte_len INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                sample_sha256 BLOB NOT NULL,
                full_sha256 BLOB NOT NULL,
                updated_ns INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_revisions (
                source BLOB PRIMARY KEY,
                issued INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS prep_manifests (
                project_epoch INTEGER NOT NULL,
                photo_id TEXT NOT NULL,
                target_epoch INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                updated_ns INTEGER NOT NULL,
                PRIMARY KEY (project_epoch, photo_id)
            );
            ",
        )?;
        Ok(())
    }

    /// Reserve a new identity without invalidating the last successful analysis.
    pub fn analysis_revision(&self, source: &[u8; 32], force: bool) -> Result<(u64, u64)> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let query = if force {
            "INSERT INTO analysis_revisions(source,issued) VALUES(?1,1)
             ON CONFLICT(source) DO UPDATE SET issued=issued+1 RETURNING active,issued"
        } else {
            "SELECT active,issued FROM analysis_revisions WHERE source=?1"
        };
        let (active, issued): (i64, i64) = conn
            .prepare_cached(query)?
            .query_row([source], |row| Ok((row.get(0)?, row.get(1)?)))
            .optional()?
            .unwrap_or_default();
        ensure!(active <= issued, "invalid analysis revision");
        Ok((active.try_into()?, issued.try_into()?))
    }

    pub fn publish_analysis_revision(&self, source: &[u8; 32], revision: u64) -> Result<()> {
        let _publication = self.publication_lock(true)?;
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let changed = conn.prepare_cached(
            "UPDATE analysis_revisions SET active=?2 WHERE source=?1 AND issued=?2 AND active<?2",
        )?.execute(params![source, i64::try_from(revision)?])?;
        ensure!(changed == 1, "analysis superseded by re-identification");
        Ok(())
    }

    /// A queue submission needs only refreshed photos, not a hash pass over the originals.
    pub fn active_analysis_revisions(&self) -> Result<std::collections::HashMap<[u8; 32], u64>> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let mut stmt = conn.prepare_cached("SELECT source,active FROM analysis_revisions WHERE active>0")?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get::<_, i64>(1)?)))?;
        rows.map(|entry| {
            let (source, generation) = entry?;
            Ok((source, u64::try_from(generation)?))
        })
        .collect()
    }

    /// Sweep dead `.tmp.*` files, prune missing blobs, and finish/restore interrupted deletions.
    pub fn reconcile_startup(&self) -> Result<()> {
        let _publication = self.publication_lock(true)?;
        let _ = sweep_orphan_temps(&self.root, false)?;
        let now = self.now_ns();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());

        // Clean expired lease rows only for non-active files; live readers still hold OS flock!
        conn.execute(
            "DELETE FROM leases WHERE expires_ns < ?1 AND owner_pid != ?2",
            params![now, std::process::id() as i64],
        )?;

        let rows: Vec<(String, String, String)> = {
            let mut stmt = conn.prepare("SELECT blob_key, rel_path, state FROM entries")?;
            let iter = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
            let mut out = Vec::new();
            for item in iter {
                out.push(item?);
            }
            out
        };

        let tx = conn.transaction()?;
        for (blob_key, rel_path, state) in rows {
            let abs = self.root.join(&rel_path);
            if !abs.exists() {
                tx.execute("DELETE FROM entries WHERE blob_key = ?1", params![blob_key])?;
                continue;
            }
            if state == "deleting" {
                // Only unlink if exclusive flock succeeds (zero live readers across processes).
                if try_unlink_with_exclusive_flock(&abs) {
                    tx.execute("DELETE FROM entries WHERE blob_key = ?1", params![blob_key])?;
                } else {
                    tx.execute(
                        "UPDATE entries SET state = 'active' WHERE blob_key = ?1",
                        params![blob_key],
                    )?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn rel_path_for(partition: CachePartition, blob_key: &str) -> String {
        let digest = crate::blob::sha256_bytes(blob_key.as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        format!("{}/{}/{}.pmcblob", partition.subdir(), &hex[..2], hex)
    }

    /// Advisory rejection before callers allocate/serialize payloads; reserves nothing and evicts nothing.
    /// `put_blob_with_check` repeats this against the current volume/cap before publication.
    pub fn preflight_blob_write(
        &self,
        partition: CachePartition,
        manifest_len: usize,
        payload_len: usize,
    ) -> Result<u64> {
        let staging_est = estimate_staging_bytes(manifest_len, payload_len)?;
        self.check_blob_write_space(partition, staging_est, staging_est.saturating_mul(2))?;
        Ok(staging_est)
    }

    fn check_blob_write_space(
        &self, partition: CachePartition, staging_est: u64, write_reserve: u64,
    ) -> Result<()> {
        let space = self.space_probe.probe(&self.root)?;
        if !space.can_reserve_after_write(write_reserve) {
            bail!(CacheQuotaBlocked {
                reason: format!(
                    "insufficient volume free space after reserving {}B (avail={}B, floor={}B)",
                    write_reserve,
                    space.available_bytes,
                    space.min_free_floor_bytes()
                ),
            });
        }
        let cap = self.effective_cap(partition);
        if staging_est > cap {
            bail!(CacheQuotaBlocked {
                reason: format!(
                    "entry size estimate {staging_est}B exceeds partition {partition:?} cap {cap}B"
                ),
            });
        }
        Ok(())
    }

    pub fn put_blob(&self, req: PutBlobRequest<'_>) -> Result<u64> {
        self.put_blob_with_check(req, &|| Ok(()))
    }

    pub fn put_blob_with_check(
        &self,
        req: PutBlobRequest<'_>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<u64> {
        self.put_blob_stream_with_check(PutBlobStreamRequest {
            blob_key: req.blob_key, partition: req.partition, manifest_bytes: req.manifest_bytes,
            payload_len: req.payload.len(), pin_level: req.pin_level, epoch: req.epoch,
        }, check, |out| { out.write_all(req.payload)?; Ok(()) })
    }

    /// Stream one complete immutable blob; quota and atomic visibility match `put_blob_with_check`.
    pub fn put_blob_stream_with_check(
        &self,
        req: PutBlobStreamRequest<'_>,
        check: &dyn Fn() -> Result<()>,
        encode: impl FnOnce(&mut dyn std::io::Write) -> Result<()>,
    ) -> Result<u64> {
        self.publish_stream(req, check, encode, None)
    }

    /// Only analysis uses first-valid-writer semantics. The decoder must not reenter this store.
    pub fn put_analysis_if_missing(
        &self,
        req: PutBlobRequest<'_>,
        source: &[u8; 32],
        generation: u64,
        max_bytes: u64,
        valid: impl Fn(&[u8]) -> bool,
    ) -> Result<u64> {
        ensure!(req.partition == CachePartition::BaseCache, "expected an analysis entry");
        ensure!(req.payload.len() as u64 <= max_bytes, "analysis exceeds read limit");
        let existing = || -> Result<Option<u64>> {
            ensure!(self.analysis_revision(source, false)?.0 == generation, "analysis superseded");
            let Some(mut lease) = self.acquire_read_lease_locked(req.blob_key)? else {
                return Ok(None);
            };
            let Ok(blob) = crate::blob::read_blob_from_locked_file(lease.file_mut(), max_bytes) else {
                return Ok(None);
            };
            if blob.logical_sha256.as_slice() == lease.content_sha256 && valid(&blob.payload) {
                return Ok(Some(lease.file_mut().metadata()?.len()));
            }
            Ok(None)
        };
        self.publish_stream(PutBlobStreamRequest {
            blob_key: req.blob_key, partition: req.partition, manifest_bytes: req.manifest_bytes,
            payload_len: req.payload.len(), pin_level: req.pin_level, epoch: req.epoch,
        }, &|| Ok(()), |out| { out.write_all(req.payload)?; Ok(()) }, Some(&existing))
    }

    fn publish_stream(
        &self,
        req: PutBlobStreamRequest<'_>,
        check: &dyn Fn() -> Result<()>,
        encode: impl FnOnce(&mut dyn std::io::Write) -> Result<()>,
        existing: Option<&dyn Fn() -> Result<Option<u64>>>,
    ) -> Result<u64> {
        check()?;
        let staging_est = self.preflight_blob_write(
            req.partition, req.manifest_bytes.len(), req.payload_len,
        )?;
        let rel_path = Self::rel_path_for(req.partition, req.blob_key);
        let abs_path = self.root.join(&rel_path);

        // Encode outside publication lock so readers and other hubs can keep working.
        check()?;
        let staged = stage_blob_with_check(
            &abs_path, req.manifest_bytes, req.payload_len, None, check, |out| {
                encode(out)?;
                // Full chunks are already on disk; reserve only the final buffered tail again.
                let tail = req.payload_len % crate::blob::DEFAULT_CHUNK_BYTES as usize;
                let remaining = if tail == 0 { 0 } else { zstd::zstd_safe::compress_bound(tail) as u64 };
                self.check_blob_write_space(req.partition, staging_est, remaining)?;
                check()
            },
        )?;
        let publication = self.publication_lock(true)?;
        check()?;
        if let Some(existing) = existing {
            if let Some(bytes) = existing()? {
                return Ok(bytes);
            }
        }
        self.check_blob_write_space(req.partition, staging_est, 0)?;
        self.ensure_partition_headroom_locked(req.partition, staging_est, Some(req.blob_key), &publication)?;
        let written = staged.publish(check)?;

        // Step 4: Commit metadata row into SQLite WAL under the same publication lock.
        let now = self.now_ns();
        let (soft_proj, soft_batch, hard_cnt) = match req.pin_level {
            PinLevel::Normal => (0i64, 0i64, 0i64),
            PinLevel::SoftProject => (1i64, 0i64, 0i64),
            PinLevel::SoftBatch => (0i64, 1i64, 0i64),
            PinLevel::HardPinned => (0i64, 0i64, 1i64),
        };

        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let tx = conn.transaction()?;
        tx.prepare_cached(
            "
            INSERT INTO entries (
                blob_key, partition, rel_path, blob_bytes, content_sha256,
                soft_pin_project, soft_pin_batch, hard_pin_count,
                last_access_ns, created_ns, state, epoch
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9, 'active', ?10)
            ON CONFLICT(blob_key) DO UPDATE SET
                partition = excluded.partition,
                rel_path = excluded.rel_path,
                blob_bytes = excluded.blob_bytes,
                content_sha256 = excluded.content_sha256,
                soft_pin_project = MAX(entries.soft_pin_project, excluded.soft_pin_project),
                soft_pin_batch = MAX(entries.soft_pin_batch, excluded.soft_pin_batch),
                hard_pin_count = MAX(entries.hard_pin_count, excluded.hard_pin_count),
                last_access_ns = excluded.last_access_ns,
                state = 'active',
                epoch = excluded.epoch
            ",
        )?.execute(
            params![
                req.blob_key,
                req.partition.as_str(),
                rel_path,
                written.blob_bytes as i64,
                written.logical_sha256.as_slice(),
                soft_proj,
                soft_batch,
                hard_cnt,
                now,
                req.epoch,
            ],
        )?;
        tx.commit()?;
        // Rename starts publication; cancellation after that point cannot turn success into failure.
        Ok(written.blob_bytes)
    }

    pub fn acquire_read_lease(&self, blob_key: &str) -> Result<Option<LeaseGuard>> {
        // Bind the row and opened inode to one completed publication, then release this lock.
        let _publication = self.publication_lock(false)?;
        self.acquire_read_lease_locked(blob_key)
    }

    fn acquire_read_lease_locked(&self, blob_key: &str) -> Result<Option<LeaseGuard>> {
        let now = self.now_ns();
        let lease_id = format!(
            "lease-{}-{}",
            std::process::id(),
            LEASE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let (rel_path, content_sha256, epoch, needs_access_touch): (String, Vec<u8>, i64, bool) = {
            let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
            let tx = conn.transaction()?;
            let row: Option<(String, String, Vec<u8>, i64, i64)> = tx
                .prepare_cached(
                    "SELECT rel_path, state, content_sha256, epoch, last_access_ns FROM entries WHERE blob_key = ?1",
                )?
                .query_row(
                    params![blob_key],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .optional()?;
            let Some((rel, state, content_sha256, epoch, last_access_ns)) = row else {
                return Ok(None);
            };
            if state != "active" {
                return Ok(None);
            }
            tx.prepare_cached(
                "INSERT INTO leases (lease_id, blob_key, owner_pid, acquired_ns, expires_ns)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?
            .execute(params![
                lease_id,
                blob_key,
                std::process::id() as i64,
                now,
                now.saturating_add(LEASE_TTL_NS)
            ])?;
            tx.commit()?;
            (
                rel,
                content_sha256,
                epoch,
                now.saturating_sub(last_access_ns) >= ACCESS_DEBOUNCE_NS,
            )
        };

        let abs_path = self.root.join(&rel_path);
        let file = match OpenOptions::new().read(true).open(&abs_path) {
            Ok(f) => f,
            Err(_) => {
                self.release_lease_row(&lease_id);
                return Ok(None);
            }
        };

        // Hold real OS shared lock so no cross-process GC deletes this file while read is active,
        // even if a reader stalls past 30s lease TTL.
        if FileExt::lock_shared(&file).is_err() {
            self.release_lease_row(&lease_id);
            return Ok(None);
        }

        // Re-check row still active after acquiring shared flock to eliminate open/GC race.
        let still_active = {
            let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
            let active = conn
                .prepare_cached("SELECT state FROM entries WHERE blob_key = ?1")?
                .query_row(params![blob_key], |r| r.get::<_, String>(0))
                .optional()?
                .is_some_and(|st| st == "active");
            active
        };
        if !still_active {
            let _ = FileExt::unlock(&file);
            self.release_lease_row(&lease_id);
            return Ok(None);
        }

        Ok(Some(LeaseGuard {
            conn: Arc::clone(&self.conn),
            lease_id,
            blob_key: blob_key.to_string(),
            content_sha256,
            epoch,
            needs_access_touch,
            file: Some(file),
        }))
    }

    pub fn get_blob(&self, blob_key: &str, max_logical_bytes: u64) -> Result<Option<DecodedBlob>> {
        self.get_blob_with_check(blob_key, max_logical_bytes, &|| Ok(()))
    }

    pub fn get_blob_with_check(
        &self,
        blob_key: &str,
        max_logical_bytes: u64,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<DecodedBlob>> {
        let decoded = self.get_leased_blob_with_check(blob_key, max_logical_bytes, check)?.map(|blob| blob.decoded);
        check()?;
        Ok(decoded)
    }

    /// The opened inode, indexed digest and publication epoch stay bound through restoration.
    pub fn get_leased_blob_with_check(
        &self, blob_key: &str, max_logical_bytes: u64, check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<LeasedBlob>> {
        check()?;
        let lease = self.acquire_read_lease(blob_key)?;
        check()?;
        let Some(mut lease) = lease else {
            return Ok(None);
        };
        let decoded = read_blob_from_locked_file_with_check(lease.file_mut(), max_logical_bytes, check)?;
        ensure!(decoded.logical_sha256.as_slice() == lease.content_sha256, "cache blob/index content digest mismatch");
        check()?;
        if lease.needs_access_touch {
            self.touch_access_debounced(blob_key)?;
            check()?;
        }
        Ok(Some(LeasedBlob { decoded, lease }))
    }

    pub fn touch_access_debounced(&self, blob_key: &str) -> Result<bool> {
        let now = self.now_ns();
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let changed = conn
            .prepare_cached(
                "UPDATE entries SET last_access_ns = ?1
                 WHERE blob_key = ?2 AND (?1 - last_access_ns) >= ?3",
            )?
            .execute(params![now, blob_key, ACCESS_DEBOUNCE_NS])?;
        Ok(changed > 0)
    }

    pub fn set_pin_level(&self, blob_key: &str, pin: PinLevel) -> Result<()> {
        let (soft_proj, soft_batch, hard_cnt) = match pin {
            PinLevel::Normal => (0i64, 0i64, 0i64),
            PinLevel::SoftProject => (1i64, 0i64, 0i64),
            PinLevel::SoftBatch => (0i64, 1i64, 0i64),
            PinLevel::HardPinned => (0i64, 0i64, 1i64),
        };
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        conn.prepare_cached(
            "UPDATE entries SET soft_pin_project = ?1, soft_pin_batch = ?2, hard_pin_count = ?3
             WHERE blob_key = ?4",
        )?
        .execute(params![soft_proj, soft_batch, hard_cnt, blob_key])?;
        Ok(())
    }

    pub fn partition_stats(&self, partition: CachePartition) -> Result<PartitionStats> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let (bytes, count): (i64, i64) = conn
            .prepare_cached(
                "SELECT COALESCE(SUM(blob_bytes), 0), COUNT(*) FROM entries WHERE partition = ?1 AND state = 'active'",
            )?
            .query_row(params![partition.as_str()], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(PartitionStats {
            active_bytes: bytes.max(0) as u64,
            active_count: count.max(0) as u64,
            cap_bytes: self.effective_cap(partition),
        })
    }

    /// Evict coldest unleased, non-hard-pinned entries (out-of-project first, then project/batch soft pins)
    /// until `partition` can accept `incoming_bytes`. Never bypasses live OS `flock`.
    pub fn ensure_partition_headroom(
        &self,
        partition: CachePartition,
        incoming_bytes: u64,
        exclude_key: Option<&str>,
    ) -> Result<()> {
        let publication = self.publication_lock(true)?;
        self.ensure_partition_headroom_locked(partition, incoming_bytes, exclude_key, &publication)
    }

    fn ensure_partition_headroom_locked(
        &self,
        partition: CachePartition,
        incoming_bytes: u64,
        exclude_key: Option<&str>,
        _publication: &File,
    ) -> Result<()> {
        let cap = self.effective_cap(partition);
        ensure!(
            incoming_bytes <= cap,
            CacheQuotaBlocked {
                reason: format!("incoming {incoming_bytes}B exceeds partition cap {cap}B"),
            }
        );
        let now = self.now_ns();
        let target_limit = cap - incoming_bytes;

        loop {
            let candidate: Option<(String, String, u64)> = {
                let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
                let active_sum: i64 = conn
                    .prepare_cached(
                        "SELECT COALESCE(SUM(blob_bytes), 0) FROM entries WHERE partition = ?1 AND state = 'active' AND (?2 IS NULL OR blob_key != ?2)",
                    )?
                    .query_row(params![partition.as_str(), exclude_key], |r| r.get(0))?;
                if (active_sum.max(0) as u64) <= target_limit {
                    return Ok(());
                }

                // Candidate selection: skip hard pins, skip entries with non-expired DB leases.
                let mut stmt = conn.prepare_cached(
                    "
                    SELECT e.blob_key, e.rel_path, e.blob_bytes
                    FROM entries e
                    WHERE e.partition = ?1
                      AND e.state = 'active'
                      AND e.hard_pin_count = 0
                      AND (?2 IS NULL OR e.blob_key != ?2)
                      AND NOT EXISTS (
                          SELECT 1 FROM leases l
                          WHERE l.blob_key = e.blob_key AND l.expires_ns >= ?3
                      )
                    ORDER BY e.soft_pin_batch ASC, e.soft_pin_project ASC, e.last_access_ns ASC
                    LIMIT 16
                    ",
                )?;
                let mut rows = stmt.query_map(params![partition.as_str(), exclude_key, now], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)? as u64))
                })?;
                rows.find_map(|item| item.ok())
            };

            let Some((victim_key, rel_path, _bytes)) = candidate else {
                bail!(CacheQuotaBlocked {
                    reason: format!(
                        "partition {:?} has no evictable entries to free {}B (limit={}B)",
                        partition, incoming_bytes, cap
                    ),
                });
            };

            // Mark `deleting` in DB first so new readers stop opening it.
            {
                let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
                conn.prepare_cached(
                    "UPDATE entries SET state = 'deleting' WHERE blob_key = ?1 AND state = 'active'",
                )?
                .execute(params![victim_key])?;
            }

            let abs = self.root.join(&rel_path);
            let unlinked = if abs.exists() {
                try_unlink_with_exclusive_flock(&abs)
            } else {
                true
            };

            let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
            if unlinked {
                conn.prepare_cached("DELETE FROM entries WHERE blob_key = ?1")?
                    .execute(params![victim_key])?;
            } else {
                // Live reader holds OS shared flock even if TTL expired -> restore active and block GC!
                conn.prepare_cached("UPDATE entries SET state = 'active' WHERE blob_key = ?1")?
                    .execute(params![victim_key])?;
                bail!(CacheQuotaBlocked {
                    reason: format!(
                        "eviction blocked by active OS file lock on {victim_key} despite lease TTL",
                    ),
                });
            }
        }
    }

    pub fn upsert_candidate_file(&self, rec: &CandidateRecord) -> Result<()> {
        let now = self.now_ns();
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        conn.prepare_cached(
            "
            INSERT INTO candidate_files (
                canonical_path, volume_id, file_id, byte_len, mtime_ns, ctime_ns,
                sample_sha256, full_sha256, updated_ns
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(canonical_path) DO UPDATE SET
                volume_id = excluded.volume_id,
                file_id = excluded.file_id,
                byte_len = excluded.byte_len,
                mtime_ns = excluded.mtime_ns,
                ctime_ns = excluded.ctime_ns,
                sample_sha256 = excluded.sample_sha256,
                full_sha256 = excluded.full_sha256,
                updated_ns = excluded.updated_ns
            ",
        )?
        .execute(params![
            rec.canonical_path,
            rec.volume_id as i64,
            rec.file_id as i64,
            rec.byte_len as i64,
            rec.mtime_ns,
            rec.ctime_ns,
            rec.sample_sha256.as_slice(),
            rec.full_sha256.as_slice(),
            now
        ])?;
        Ok(())
    }

    pub fn lookup_candidate_sha256(
        &self,
        canonical_path: &str,
        volume_id: u64,
        file_id: u64,
        byte_len: u64,
        mtime_ns: i64,
        ctime_ns: i64,
        sample_sha256: &[u8; 32],
    ) -> Result<Option<[u8; 32]>> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let row: Option<Vec<u8>> = conn
            .prepare_cached(
                "SELECT full_sha256 FROM candidate_files
                 WHERE canonical_path = ?1 AND volume_id = ?2 AND file_id = ?3
                   AND byte_len = ?4 AND mtime_ns = ?5 AND ctime_ns = ?6 AND sample_sha256 = ?7",
            )?
            .query_row(
                params![
                    canonical_path,
                    volume_id as i64,
                    file_id as i64,
                    byte_len as i64,
                    mtime_ns,
                    ctime_ns,
                    sample_sha256.as_slice()
                ],
                |r| r.get(0),
            )
            .optional()?;
        Ok(row.and_then(|v| <[u8; 32]>::try_from(v).ok()))
    }

    pub fn upsert_prep_manifest(
        &self,
        project_epoch: i64,
        photo_id: &str,
        target_epoch: i64,
        state_json: &str,
    ) -> Result<()> {
        let now = self.now_ns();
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        conn.prepare_cached(
            "
            INSERT INTO prep_manifests (project_epoch, photo_id, target_epoch, state_json, updated_ns)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(project_epoch, photo_id) DO UPDATE SET
                target_epoch = excluded.target_epoch,
                state_json = excluded.state_json,
                updated_ns = excluded.updated_ns
            WHERE excluded.target_epoch >= prep_manifests.target_epoch
            ",
        )?
        .execute(params![project_epoch, photo_id, target_epoch, state_json, now])?;
        Ok(())
    }

    pub fn load_prep_manifest(
        &self,
        project_epoch: i64,
        photo_id: &str,
    ) -> Result<Option<(i64, String)>> {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let row = conn
            .prepare_cached(
                "SELECT target_epoch, state_json FROM prep_manifests WHERE project_epoch = ?1 AND photo_id = ?2",
            )?
            .query_row(params![project_epoch, photo_id], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        Ok(row)
    }

    fn release_lease_row(&self, lease_id: &str) {
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let _ = conn
            .prepare_cached("DELETE FROM leases WHERE lease_id = ?1")
            .and_then(|mut stmt| stmt.execute(params![lease_id]));
    }
}

/// A validated payload and the actual flock/SQLite reader lease protecting its inode.
pub struct LeasedBlob {
    pub decoded: DecodedBlob,
    pub lease: LeaseGuard,
}

pub struct LeaseGuard {
    conn: Arc<Mutex<Connection>>,
    lease_id: String,
    blob_key: String,
    content_sha256: Vec<u8>,
    epoch: i64,
    needs_access_touch: bool,
    file: Option<File>,
}

impl LeaseGuard {
    pub fn epoch(&self) -> i64 { self.epoch }

    pub fn file_mut(&mut self) -> &mut File {
        self.file.as_mut().expect("lease file stays open until Drop")
    }

    pub fn blob_key(&self) -> &str {
        &self.blob_key
    }

    pub fn renew(&self, now_ns: Option<i64>) -> Result<()> {
        let now = now_ns.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
                .unwrap_or(0)
        });
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        conn.prepare_cached("UPDATE leases SET expires_ns = ?1 WHERE lease_id = ?2")?
            .execute(params![now.saturating_add(LEASE_TTL_NS), self.lease_id])?;
        Ok(())
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if let Some(f) = self.file.take() {
            let _ = FileExt::unlock(&f);
            drop(f);
        }
        let conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        let _ = conn
            .prepare_cached("DELETE FROM leases WHERE lease_id = ?1")
            .and_then(|mut stmt| stmt.execute(params![self.lease_id]));
    }
}

fn try_unlink_with_exclusive_flock(path: &Path) -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(path) else {
        return !path.exists();
    };
    if FileExt::try_lock(&file).is_err() {
        return false;
    }
    let res = fs::remove_file(path).is_ok();
    let _ = FileExt::unlock(&file);
    res
}

#[cfg(test)]
mod preflight_tests {
    use super::*;
    use crate::quota::VolumeSpace;

    struct TestProbe(AtomicU64);
    impl VolumeSpaceProbe for TestProbe {
        fn probe(&self, _: &Path) -> Result<VolumeSpace> {
            Ok(VolumeSpace { total_bytes: 500 << 30, available_bytes: self.0.load(Ordering::Acquire) })
        }
    }

    fn publication_test_dir() -> tempfile::TempDir {
        let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/tiled_async/tests");
        fs::create_dir_all(&qa).unwrap();
        tempfile::tempdir_in(qa).unwrap()
    }

    fn race_payload(seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..64 * 1024).map(|_| {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            state as u8
        }).collect()
    }

    fn wait_for(mut ready: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready() {
            assert!(std::time::Instant::now() < deadline, "publication test timed out");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn publication_process_writer() {
        let Some(root) = std::env::var_os("PM_CACHE_PUBLICATION_CHILD_ROOT") else { return; };
        let root = PathBuf::from(root);
        let role = std::env::var("PM_CACHE_PUBLICATION_CHILD_ROLE").unwrap();
        let same_key = std::env::var("PM_CACHE_PUBLICATION_CHILD_SAME_KEY").unwrap() == "true";
        let store = CacheStore::open_with_probe(&root, Arc::new(TestProbe(AtomicU64::new(200 << 30)))).unwrap();
        let payload = race_payload(if role == "a" { 1 } else { 2 });
        let cap = estimate_staging_bytes(8, payload.len()).unwrap() + 1024;
        store.set_partition_cap_for_test(CachePartition::RequestCache, cap);
        let result = store.put_blob_stream_with_check(PutBlobStreamRequest {
            blob_key: if same_key { "same-key" } else { &role }, partition: CachePartition::RequestCache,
            manifest_bytes: b"identity", payload_len: payload.len(), pin_level: PinLevel::HardPinned, epoch: 1,
        }, &|| Ok(()), |out| {
            out.write_all(&payload)?;
            fs::write(root.join(format!("ready-{role}")), b"ready")?;
            wait_for(|| root.join("release").exists());
            Ok(())
        });
        let outcome = match result {
            Ok(_) => "ok",
            Err(error) if error.is::<CacheQuotaBlocked>() => "blocked",
            Err(error) => panic!("unexpected publication failure: {error:#}"),
        };
        fs::write(root.join(format!("outcome-{role}")), outcome).unwrap();
    }

    #[test]
    fn independent_processes_serialize_quota_and_same_key_file_index_publication() {
        for same_key in [false, true] {
            let dir = publication_test_dir();
            let store = CacheStore::open_with_probe(dir.path(), Arc::new(TestProbe(AtomicU64::new(200 << 30)))).unwrap();
            let cap = estimate_staging_bytes(8, 64 * 1024).unwrap() + 1024;
            store.set_partition_cap_for_test(CachePartition::RequestCache, cap);
            let mut children: Vec<_> = ["a", "b"].into_iter().map(|role| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "store::preflight_tests::publication_process_writer", "--nocapture"])
                    .env("PM_CACHE_PUBLICATION_CHILD_ROOT", dir.path())
                    .env("PM_CACHE_PUBLICATION_CHILD_ROLE", role)
                    .env("PM_CACHE_PUBLICATION_CHILD_SAME_KEY", same_key.to_string())
                    .stdout(std::process::Stdio::null()).spawn().unwrap()
            }).collect();
            wait_for(|| ["a", "b"].iter().all(|role| dir.path().join(format!("ready-{role}")).exists()));
            // Both independent processes finish encoding before either can publish.
            fs::write(dir.path().join("release"), b"release").unwrap();
            for child in &mut children {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    if let Some(status) = child.try_wait().unwrap() { assert!(status.success()); break; }
                    if std::time::Instant::now() >= deadline { let _ = child.kill(); panic!("publication child deadlocked"); }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
            let outcomes: Vec<_> = ["a", "b"].iter().map(|role| fs::read_to_string(dir.path().join(format!("outcome-{role}"))).unwrap()).collect();
            assert_eq!(outcomes.iter().filter(|outcome| outcome.as_str() == "ok").count(), if same_key { 2 } else { 1 });
            let stats = store.partition_stats(CachePartition::RequestCache).unwrap();
            assert_eq!(stats.active_count, 1);
            assert!(stats.active_bytes <= cap, "concurrent publications exceeded cap");
            let conn = store.open_conn().unwrap();
            let (key, bytes, digest): (String, i64, Vec<u8>) = conn.query_row(
                "SELECT blob_key, blob_bytes, content_sha256 FROM entries WHERE state='active'", [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            ).unwrap();
            let blob = store.get_blob(&key, 128 * 1024).unwrap().unwrap();
            assert_eq!(blob.logical_sha256.as_slice(), digest);
            assert_eq!(fs::metadata(dir.path().join(CacheStore::rel_path_for(CachePartition::RequestCache, &key))).unwrap().len(), bytes as u64);
            assert!(blob.payload == race_payload(1) || blob.payload == race_payload(2));
        }
    }

    #[test]
    fn gc_old_inode_and_replacement_share_lock_without_nested_headroom_deadlock() {
        let dir = publication_test_dir();
        let probe = Arc::new(TestProbe(AtomicU64::new(200 << 30)));
        let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        let writer = CacheStore::open_with_probe(dir.path(), probe).unwrap();
        let old_bytes = store.put_blob(PutBlobRequest { blob_key: "replace", partition: CachePartition::RequestCache,
            manifest_bytes: b"identity", payload: b"old", pin_level: PinLevel::Normal, epoch: 1 }).unwrap();
        let publication = store.publication_lock(true).unwrap();
        let path = dir.path().join(CacheStore::rel_path_for(CachePartition::RequestCache, "replace"));
        let old_inode = File::open(&path).unwrap();
        FileExt::lock(&old_inode).unwrap();
        let (staged, ready) = std::sync::mpsc::channel();
        let (finished, done) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = writer.put_blob_stream_with_check(PutBlobStreamRequest { blob_key: "replace",
                partition: CachePartition::RequestCache, manifest_bytes: b"identity", payload_len: 11,
                pin_level: PinLevel::Normal, epoch: 2 }, &|| Ok(()), |out| {
                out.write_all(b"replacement")?; staged.send(()).unwrap(); Ok(())
            });
            finished.send(result).unwrap();
        });
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(done.recv_timeout(std::time::Duration::from_millis(100)).is_err(), "replacement must not rename while GC owns the old inode");
        FileExt::unlock(&old_inode).unwrap();
        store.set_partition_cap_for_test(CachePartition::RequestCache, old_bytes);
        store.ensure_partition_headroom_locked(CachePartition::RequestCache, old_bytes, None, &publication).unwrap();
        assert!(!path.exists());
        drop(publication);
        done.recv_timeout(std::time::Duration::from_secs(5)).unwrap().unwrap();
        worker.join().unwrap();
        let blob = store.get_blob("replace", 1024).unwrap().unwrap();
        assert_eq!(blob.payload, b"replacement");
        let conn = store.open_conn().unwrap();
        let digest: Vec<u8> = conn.query_row("SELECT content_sha256 FROM entries WHERE blob_key='replace'", [], |row| row.get(0)).unwrap();
        assert_eq!(blob.logical_sha256.as_slice(), digest);
    }

    #[test]
    fn publication_wait_cancellation_keeps_old_blob_and_reader_leases_can_drain() {
        let dir = publication_test_dir();
        let probe = Arc::new(TestProbe(AtomicU64::new(200 << 30)));
        let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        let writer = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        let reader = CacheStore::open_with_probe(dir.path(), probe).unwrap();
        store.put_blob(PutBlobRequest { blob_key: "cancel-wait", partition: CachePartition::RequestCache,
            manifest_bytes: b"identity", payload: b"old", pin_level: PinLevel::Normal, epoch: 1 }).unwrap();
        let lease = store.acquire_read_lease("cancel-wait").unwrap().unwrap();
        let publication = store.publication_lock(true).unwrap();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_cancel = cancelled.clone();
        let (staged, ready) = std::sync::mpsc::channel();
        let (finished, done) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = writer.put_blob_stream_with_check(PutBlobStreamRequest { blob_key: "cancel-wait",
                partition: CachePartition::RequestCache, manifest_bytes: b"identity", payload_len: 3,
                pin_level: PinLevel::Normal, epoch: 2 }, &|| {
                    if worker_cancel.load(Ordering::Acquire) {
                        return Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into());
                    }
                    Ok(())
                }, |out| { out.write_all(b"new")?; staged.send(()).unwrap(); Ok(()) });
            finished.send(result).unwrap();
        });
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(done.recv_timeout(std::time::Duration::from_millis(100)).is_err());
        let (read_finished, read_done) = std::sync::mpsc::channel();
        let read_worker = std::thread::spawn(move || { read_finished.send(reader.get_blob("cancel-wait", 1024)).unwrap(); });
        assert!(read_done.recv_timeout(std::time::Duration::from_millis(100)).is_err(), "reader binds its row/inode after publication lock");
        cancelled.store(true, Ordering::Release);
        drop(lease); // Lease Drop takes db_lock but must never wait on publication.
        drop(publication);
        let error = done.recv_timeout(std::time::Duration::from_secs(5)).unwrap().unwrap_err();
        assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(read_done.recv_timeout(std::time::Duration::from_secs(5)).unwrap().unwrap().unwrap().payload, b"old");
        worker.join().unwrap();
        read_worker.join().unwrap();
        assert_eq!(sweep_orphan_temps(dir.path(), true).unwrap(), 0);
        let conn = store.open_conn().unwrap();
        assert_eq!(conn.query_row("SELECT COUNT(*) FROM leases", [], |row| row.get::<_, i64>(0)).unwrap(), 0);
    }

    #[test]
    fn failed_streams_never_publish_or_replace_and_recheck_floor_after_encoding() {
        use std::io::ErrorKind;
        let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/tiled_async/tests");
        fs::create_dir_all(&qa).unwrap();
        let dir = tempfile::tempdir_in(qa).unwrap();
        let probe = Arc::new(TestProbe(AtomicU64::new(200 << 30)));
        let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        store.put_blob(PutBlobRequest { blob_key: "existing", partition: CachePartition::RequestCache,
            manifest_bytes: b"identity", payload: b"original", pin_level: PinLevel::Normal, epoch: 1 }).unwrap();
        for key in ["new", "existing"] {
            for failure in ["short", "long", "encoder", "floor", "cancel"] {
                let req = PutBlobStreamRequest { blob_key: key, partition: CachePartition::RequestCache,
                    manifest_bytes: b"identity", payload_len: 8, pin_level: PinLevel::Normal, epoch: 1 };
                let cancelled = std::cell::Cell::new(false);
                let result = store.put_blob_stream_with_check(req, &|| {
                    if cancelled.get() { return Err(std::io::Error::from(ErrorKind::Interrupted).into()); }
                    Ok(())
                }, |out| {
                    match failure {
                        "short" => out.write_all(b"short")?,
                        "long" => out.write_all(b"too long!")?,
                        "encoder" => { out.write_all(b"partial")?; bail!("encoder failed"); }
                        "floor" => { out.write_all(b"complete")?; probe.0.store(1 << 30, Ordering::Release); }
                        "cancel" => { cancelled.set(true); out.write_all(b"complete")?; }
                        _ => unreachable!(),
                    }
                    Ok(())
                });
                let error = result.unwrap_err();
                if failure == "cancel" {
                    assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), ErrorKind::Interrupted);
                }
                if failure == "floor" { assert!(error.is::<CacheQuotaBlocked>()); }
                probe.0.store(200 << 30, Ordering::Release);
                assert!(store.get_blob("new", 1024).unwrap().is_none());
                assert_eq!(store.get_blob("existing", 1024).unwrap().unwrap().payload, b"original");
                assert_eq!(store.partition_stats(CachePartition::RequestCache).unwrap().active_count, 1);
                assert_eq!(sweep_orphan_temps(dir.path(), true).unwrap(), 0, "failed streams clean their own staging");
            }
        }
        let floor = (500u64 << 30) / 20;
        let tail_bound = zstd::zstd_safe::compress_bound(8) as u64;
        for spare in [tail_bound - 1, tail_bound] {
            let result = store.put_blob_stream_with_check(PutBlobStreamRequest {
                blob_key: "floor-boundary", partition: CachePartition::RequestCache,
                manifest_bytes: b"identity", payload_len: 8, pin_level: PinLevel::Normal, epoch: 1,
            }, &|| Ok(()), |out| {
                out.write_all(b"complete")?;
                probe.0.store(floor + spare, Ordering::Release);
                Ok(())
            });
            if spare < tail_bound { assert!(result.unwrap_err().is::<CacheQuotaBlocked>()); }
            else { result.unwrap(); }
            probe.0.store(200 << 30, Ordering::Release);
        }
        assert_eq!(store.get_blob("floor-boundary", 1024).unwrap().unwrap().payload, b"complete");
    }

    #[test]
    fn advisory_preflight_never_evicts_or_reserves_and_final_put_rechecks_volume_and_cap() {
        let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/tiled_async/tests");
        fs::create_dir_all(&qa).unwrap();
        let dir = tempfile::tempdir_in(qa).unwrap();
        let probe = Arc::new(TestProbe(AtomicU64::new(200 << 30)));
        let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        let req = PutBlobRequest { blob_key: "preflight", partition: CachePartition::RequestCache, manifest_bytes: b"identity", payload: b"original", pin_level: PinLevel::Normal, epoch: 1 };
        store.put_blob(req.clone()).unwrap();
        let before = store.partition_stats(req.partition).unwrap();
        let estimate = store.preflight_blob_write(req.partition, 8, 8).unwrap();
        store.set_partition_cap_for_test(req.partition, estimate);
        assert!(store.preflight_blob_write(req.partition, 8, 8).is_ok(), "preflight does not evict to make headroom");
        assert_eq!(store.partition_stats(req.partition).unwrap().active_count, before.active_count);
        assert!(store.preflight_blob_write(req.partition, 8, 1 << 20).unwrap_err().is::<CacheQuotaBlocked>());
        probe.0.store(1 << 30, Ordering::Release);
        assert!(store.put_blob(PutBlobRequest { payload: b"replacement", ..req.clone() }).unwrap_err().is::<CacheQuotaBlocked>());
        assert_eq!(store.get_blob(req.blob_key, 1024).unwrap().unwrap().payload, b"original");
        probe.0.store(200 << 30, Ordering::Release);
        store.set_partition_cap_for_test(req.partition, 1);
        assert!(store.put_blob(req.clone()).unwrap_err().is::<CacheQuotaBlocked>());
        store.set_partition_cap_for_test(req.partition, req.partition.cap_bytes());
        store.put_blob(PutBlobRequest { payload: b"replacement", ..req.clone() }).unwrap();
        assert_eq!(store.get_blob(req.blob_key, 1024).unwrap().unwrap().payload, b"replacement");
    }
}
