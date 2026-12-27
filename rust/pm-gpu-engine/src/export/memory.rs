use super::{SourceDescriptor, SourceWindow, Tile};
use anyhow::{ensure, Context, Result};

/// Adaptive per-tile tracked GPU working budget (`384 MiB -> 256 MiB -> 192 MiB -> 128 MiB -> 96 MiB`)
/// scaled cleanly to current physical VRAM headroom while staying within `DEFAULT_TEXTURE_BUDGET`.
pub fn adaptive_export_gpu_limit(
    physical_free_bytes: Option<u64>,
    tier: &pm_render_contract::gpu_budget::GpuBudgetTierConfig,
) -> u64 {
    tier.export_vram_plan(physical_free_bytes)
        .max_tile_gpu_budget_bytes
        .clamp(64 * 1024 * 1024, crate::texture_pool::DEFAULT_TEXTURE_BUDGET)
}

/// Conservative caller ledger; include proxies, sidecars, idle pool entries and non-pool GPU buffers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResourceRequirements {
    pub resident_gpu_bytes: u64,
    /// All renderer textures/buffers except the source-window texture and readback below.
    pub working_gpu_bytes: u64,
    pub upload_staging_gpu_bytes: u64,
    pub readback_slots: u32,
    /// Existing host source/sink retention is caller-owned and declared here.
    pub resident_host_bytes: u64,
    pub working_host_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryAudit {
    pub resident_gpu_bytes: u64,
    pub source_texture_bytes: u64,
    pub working_gpu_bytes: u64,
    pub upload_staging_gpu_bytes: u64,
    pub readback_gpu_bytes: u64,
    pub tracked_gpu_bytes: u64,
    pub host_peak_bytes: u64,
}

impl MemoryAudit {
    pub fn for_tile(
        tile: Tile,
        source: SourceDescriptor,
        window: SourceWindow,
        output_bpp: u64,
        requirements: ResourceRequirements,
        gpu_limit: u64,
        host_limit: u64,
    ) -> Result<Self> {
        tile.validate()?;
        ensure!(
            gpu_limit > 0 && gpu_limit <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
            "export GPU limit exceeds global 384 MiB tracked budget"
        );
        ensure!(
            host_limit > 0 && requirements.readback_slots <= 2,
            "invalid host budget/readback slot count"
        );
        ensure!(
            output_bpp == 4 || output_bpp == 16,
            "invalid export format byte size"
        );
        let source_bytes = u64::try_from(window.byte_len(source)?)?;
        let row = u64::from(tile.render_extent.width)
            .checked_mul(output_bpp)
            .context("readback row overflow")?;
        let padded_row = row
            .checked_add(255)
            .context("readback alignment overflow")?
            / 256
            * 256;
        let readback = padded_row
            .checked_mul(u64::from(tile.render_extent.height))
            .and_then(|v| v.checked_mul(u64::from(requirements.readback_slots)))
            .context("readback slots overflow")?;
        let sum = |values: &[u64]| {
            values.iter().try_fold(0u64, |s, v| {
                s.checked_add(*v).context("export memory ledger overflow")
            })
        };
        let tracked = sum(&[
            requirements.resident_gpu_bytes,
            source_bytes,
            requirements.working_gpu_bytes,
            requirements.upload_staging_gpu_bytes,
            readback,
        ])?;
        // The module owns gather + core pixels; renderer declares its padded output/readback copies.
        let core = tile
            .region
            .extent
            .pixels()
            .checked_mul(output_bpp)
            .context("core byte overflow")?;
        let host_peak = sum(&[
            requirements.resident_host_bytes,
            requirements.working_host_bytes,
            source_bytes,
            core,
        ])?;
        ensure!(
            tracked <= gpu_limit,
            "export tile needs {tracked} tracked GPU bytes, budget is {gpu_limit}"
        );
        ensure!(
            host_peak <= host_limit,
            "export tile needs {host_peak} host bytes, budget is {host_limit}"
        );
        Ok(Self {
            resident_gpu_bytes: requirements.resident_gpu_bytes,
            source_texture_bytes: source_bytes,
            working_gpu_bytes: requirements.working_gpu_bytes,
            upload_staging_gpu_bytes: requirements.upload_staging_gpu_bytes,
            readback_gpu_bytes: readback,
            tracked_gpu_bytes: tracked,
            host_peak_bytes: host_peak,
        })
    }
}
