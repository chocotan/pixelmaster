use super::{finite, RawDenoisePass, RawJobKey, RawResources};
use anyhow::{ensure, Result};
impl RawDenoisePass {
    /// RawNIND prediction is unchanged NCHW camera RGB, with its nominal millionfold gain.
    /// Reject non-finite model output before uploads, dispatches or advancing tile state.
    pub fn finish(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &mut RawResources,
        key: RawJobKey,
        index: usize,
        prediction: &[f32],
    ) -> Result<wgpu::SubmissionIndex> {
        r.check_key(key)?;
        ensure!(
            r.pending == Some(index),
            "stale or unprepared RAW prediction"
        );
        finite(prediction, 3 * 1024 * 1024, "RawNIND [1,3,1024,1024]")?;
        queue.write_buffer(&r.prediction, 0, bytemuck::cast_slice(prediction));
        let mut e = device.create_command_encoder(&Default::default());
        let bindings = [&r.uniform, &r.input, &r.prediction, &r.partial, &r.gain];
        self.gain_partial
            .encode(device, &mut e, &bindings[..4], [1024, 1, 1]);
        // The final entry does not use input/prediction, so its implicit layout is different.
        self.gain_final
            .encode_at(device, &mut e, &[&r.partial, &r.gain], [1, 1, 1], 3);
        self.finish.encode(
            device,
            &mut e,
            &[&r.input, &r.prediction, &r.gain, &r.finished],
            [128, 128, 1],
        );
        self.encode_accumulate(device, &mut e, r);
        let submission = queue.submit([e.finish()]);
        r.next += 1;
        r.pending = None;
        Ok(submission)
    }
}
