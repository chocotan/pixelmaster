//! Shared cross-process cache primitives for PixelMaster (`pm-cache`).

pub mod blob;
pub mod file_stamp;
pub mod memory_cache;
pub mod quota;
pub mod single_flight;
pub mod source_token;
pub mod store;

pub use blob::{
    hash_canonical_f32_slice, read_blob_from_locked_file, sha256_bytes, sweep_orphan_temps,
    write_blob_atomic, CanonicalF32Digest, DecodedBlob, WrittenBlobInfo, BLOB_MAGIC,
    DEFAULT_CHUNK_BYTES, MAX_MANIFEST_BYTES,
};
pub use file_stamp::{FileStamp, StampStrength};
pub use memory_cache::{ByteBudgetLru, SmallLru, WeakOwnerCache};
pub use quota::{
    CachePartition, CacheQuotaBlocked, OsVolumeSpaceProbe, PinLevel, RamLruBudgets, SpoolBudget,
    SpoolReservation, VolumeSpace, VolumeSpaceProbe, GLOBAL_CACHE_CAP_BYTES,
    GLOBAL_SPOOL_CAP_BYTES, MAX_PIPELINE_CACHE_SLOT_BYTES, MIN_VOLUME_FREE_FLOOR_BYTES,
    PENDING_COMPRESS_RAM_CAP_BYTES,
};
pub use single_flight::{
    FlightControl, FlightState, JoinResult, ProducerHandle, SingleFlight, WaiterHandle,
    WaiterOutcome,
};
pub use source_token::{
    capture_verified_source_snapshot, compute_candidate_fingerprint, stat_file, stream_file_sha256,
    CandidateFingerprint, SourceChangedError, SourceFileStat, VerifiedSourceToken,
    VerifiedSourceTokenCache, VERIFIED_TOKEN_MEMORY_CAP,
};
pub use store::{
    CacheStore, CandidateRecord, LeaseGuard, PartitionStats, PutBlobRequest, ACCESS_DEBOUNCE_NS,
    LEASE_HEARTBEAT_NS, LEASE_TTL_NS,
};

#[cfg(test)]
mod tests;
