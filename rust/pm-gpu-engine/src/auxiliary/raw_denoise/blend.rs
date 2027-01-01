use super::{finite, RawDenoisePass, RawJobKey, RawResources};
use anyhow::{ensure, Result};

impl RawDenoisePass {
    /// Inverse crop/flip, WB and 3x4 camera matrix; outputs interleaved linear RGBA-f32.
    pub fn develop(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &mut RawResources,
        key: RawJobKey,
    ) -> Result<wgpu::SubmissionIndex> {
        r.check_key(key)?;
        ensure!(
            r.pending.is_none() && r.next == r.prepared.indices.len(),
            "incomplete RAW denoise job"
        );
        let o = r.prepared.uniform.output;
        let mut e = device.create_command_encoder(&Default::default());
        self.develop.encode(
            device,
            &mut e,
            &[&r.uniform, &r.acc, &r.cleaned],
            [o[2].div_ceil(8), o[3].div_ceil(8), 1],
        );
        let submission = queue.submit([e.finish()]);
        r.developed = true;
        Ok(submission)
    }

    /// Replay-only input transfer. This does not authorize NN lineage/publication;
    /// the parent must retain its accepted receipt-backed cleaned reader.
    pub fn blend_cleaned<'a>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &'a mut RawResources,
        key: RawJobKey,
        cleaned: &[f32],
        original: &[f32],
        amount: f32,
    ) -> Result<&'a wgpu::Buffer> {
        r.check_key(key)?;
        finite(
            cleaned,
            (r.prepared.plan.cleaned_bytes / 4) as usize,
            "retained cleaned RGBA F32",
        )?;
        finite(
            original,
            (r.prepared.plan.base_bytes / 4) as usize,
            "original RGBA F32",
        )?;
        ensure!(
            amount.is_finite() && (0.0..=1.0).contains(&amount),
            "invalid RAW replay amount"
        );
        queue.write_buffer(&r.cleaned, 0, bytemuck::cast_slice(cleaned));
        device.poll(wgpu::Maintain::Wait);
        r.developed = true;
        self.blend(device, queue, r, key, original, amount)
    }

    /// `amount` is the renderer contract's [0,1], corresponding to UI 0–100.
    /// Alpha is blended too, as in pm_denoise_blend; HDR original values are not clamped.
    pub fn blend<'a>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &'a mut RawResources,
        key: RawJobKey,
        original: &[f32],
        amount: f32,
    ) -> Result<&'a wgpu::Buffer> {
        r.cleaned(key)?;
        ensure!(
            amount.is_finite() && (0.0..=1.0).contains(&amount),
            "denoise amount must be in [0,1]"
        );
        finite(
            original,
            (r.prepared.plan.base_bytes / 4) as usize,
            "original interleaved RGBA-f32",
        )?;
        queue.write_buffer(&r.base, 0, bytemuck::cast_slice(original));
        let mut u = r.prepared.uniform;
        u.levels[2] = amount;
        queue.write_buffer(&r.uniform, 0, bytemuck::bytes_of(&u));
        let o = u.output;
        let mut e = device.create_command_encoder(&Default::default());
        self.blend.encode(
            device,
            &mut e,
            &[&r.uniform, &r.base, &r.cleaned, &r.blended],
            [o[2].div_ceil(8), o[3].div_ceil(8), 1],
        );
        queue.submit([e.finish()]);
        Ok(&r.blended)
    }
}
