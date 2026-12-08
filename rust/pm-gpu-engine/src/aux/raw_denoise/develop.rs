use super::{RawDenoisePass, RawJobKey, RawResources};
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
}
