use super::{finite, RawDenoisePass, RawJobKey, RawResources};
use anyhow::{ensure, Result};

fn reflected(p: i32, n: u32) -> u32 {
    let period = 2 * (n as i32 - 1);
    let q = p.rem_euclid(period);
    if q < n as i32 {
        q as u32
    } else {
        (period - q) as u32
    }
}

impl RawDenoisePass {
    /// Stages exact U16 reflected samples only; calibration/normalization run on GPU.
    /// Source rows must satisfy BayerMetadata::validate's tight integer stride.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &mut RawResources,
        key: RawJobKey,
        index: usize,
        raw: &[u16],
    ) -> Result<wgpu::SubmissionIndex> {
        r.check_key(key)?;
        ensure!(
            r.pending.is_none() && r.prepared.indices.get(r.next) == Some(&index),
            "RAW tiles must follow the canonical ROI grid order"
        );
        let d = r.prepared.descriptor;
        ensure!(
            raw.len() as u64 == u64::from(d.width) * u64::from(d.height),
            "RAW integer mapping length differs from descriptor"
        );
        let u = r.prepared.tile_uniform(index)?;
        let offset = r.prepared.metadata.red_offset;
        let xs: Vec<_> = (0..1024)
            .map(|x| reflected(u.tile[0] * 2 - i32::from(offset[0]) + x, d.width))
            .collect();
        let ys: Vec<_> = (0..1024)
            .map(|y| reflected(u.tile[1] * 2 - i32::from(offset[1]) + y, d.height))
            .collect();
        let mut packed = Vec::with_capacity(1024 * 512);
        for sy in ys {
            for pair in xs.chunks_exact(2) {
                packed.push(
                    u32::from(raw[(sy * d.width + pair[0]) as usize])
                        | (u32::from(raw[(sy * d.width + pair[1]) as usize]) << 16),
                );
            }
        }
        queue.write_buffer(&r.raw, 0, bytemuck::cast_slice(&packed));
        // red offset is encoded separately from the canonical half-resolution tile origin.
        let mut u = u;
        u.edges[3] = u32::from(offset[0]) | (u32::from(offset[1]) << 1);
        queue.write_buffer(&r.uniform, 0, bytemuck::bytes_of(&u));
        let mut e = device.create_command_encoder(&Default::default());
        self.prepare.encode(
            device,
            &mut e,
            &[&r.uniform, &r.raw, &r.pattern, &r.input],
            [64, 64, 1],
        );
        let submission = queue.submit([e.finish()]);
        r.pending = Some(index);
        r.developed = false;
        Ok(submission)
    }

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

    fn encode_accumulate(
        &self,
        device: &wgpu::Device,
        e: &mut wgpu::CommandEncoder,
        r: &RawResources,
    ) {
        let a = r.prepared.uniform.region;
        // One invocation owns all RGBA components of a pixel. In-place addition is race-free;
        // queue ordering separates tiles and avoids a second full accumulator allocation.
        self.accumulate.encode(
            device,
            e,
            &[&r.uniform, &r.finished, &r.acc],
            [a[2].div_ceil(8), a[3].div_ceil(8), 1],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::reflected;
    #[test]
    fn reflect_101_handles_negative_and_multiple_periods() {
        assert_eq!(
            (-5..=7).map(|p| reflected(p, 4)).collect::<Vec<_>>(),
            vec![1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]
        );
        assert_eq!(
            (-3..=3).map(|p| reflected(p, 2)).collect::<Vec<_>>(),
            vec![1, 0, 1, 0, 1, 0, 1]
        );
    }
}
