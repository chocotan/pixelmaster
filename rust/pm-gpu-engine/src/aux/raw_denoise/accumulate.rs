use super::{RawDenoisePass, RawResources};
impl RawDenoisePass {
    pub(super) fn encode_accumulate(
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
