use super::{ExportPoint,JobSnapshot,JobSnapshotCurrent,Reservation};
use crate::{aux::local_controls::MaskMetadata,export::portrait_checkpoint::{CheckpointLedger,CheckpointMemory},passes::beauty_makeup::FacePose};
use anyhow::{ensure,Result};
use std::sync::Arc;
// The ORIGINAL Core producer is compiled directly from disk; no copied/forked pose math.
#[path="../../sidecars/portrait_pose.rs"]mod original;
/// Read-only hook for the same native 4x17 source-semantic pose producer used by Core.
pub fn measure_original_poses(metadata:MaskMetadata,bank:&[u8],full:[u32;2],ledger:Arc<dyn CheckpointLedger>,
    snapshot:&JobSnapshot,current:&impl JobSnapshotCurrent)->Result<[FacePose;4]> {
    ensure!(metadata.channels==68&&metadata.byte_len()?==bank.len()as u64,"pose requires the actual original semantic bank");
    pm_render_contract::RenderExtent::source(full[0],full[1])?;
    let step=(metadata.width.max(metadata.height)/512).max(1);
    let points=u64::from(metadata.width.div_ceil(step))*u64::from(metadata.height.div_ceil(step));
    let _host=Reservation::new(ledger,CheckpointMemory {host_bytes:points*128+65536,..Default::default()})?;
    current.check(snapshot,ExportPoint::BeforeGather)?;
    let poses=original::measure(metadata,bank,full)?;
    current.check(snapshot,ExportPoint::AfterGather)?;Ok(poses)
}
