//! Sampling metadata mirrors portrait.h after Halide lowering. Keeping these
//! few scalar products on the host preserves their F32 rounding before GPU FMA.
use crate::uniforms::beauty::BeautyParams;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrequencyUniform {
    pub size: [u32; 4],
    pub face: [f32; 4],
    pub body: [f32; 4],
    pub sampling: [f32; 4],
    pub offsets: [[f32; 4]; 7],
}
unsafe impl bytemuck::Zeroable for FrequencyUniform {}
unsafe impl bytemuck::Pod for FrequencyUniform {}
impl FrequencyUniform {
    pub fn new(width: u32, height: u32, params: &BeautyParams) -> Self {
        // Actual lowered IR: (low*14+14) * (clamped_extent/(1024*7)).
        // Reassociation to (1+low)*14*scale/7 moves half-pixel taps by 1 ULP.
        let extent = (width.min(height) as f32).clamp(768., 4096.);
        let footprint = extent * ((1.0f32 / 7.) * (1.0f32 / 1024.));
        let steps = [params.face_hl[2], params.body_hl[2]]
            .map(|low| ((low * 0.01).clamp(0., 1.).mul_add(14., 14.) * footprint).clamp(1., 12.));
        let offsets = std::array::from_fn(|i| {
            let f = (i + 1) as f32 * steps[0];
            let b = (i + 1) as f32 * steps[1];
            [f, -f, b, -b]
        });
        Self {
            size: [width, height, 0, 0],
            face: params.face_hl.map(|v| (v * 0.01).clamp(0., 1.)),
            body: params.body_hl.map(|v| (v * 0.01).clamp(0., 1.)),
            sampling: [steps[0], steps[1], 0., 0.],
            offsets,
        }
    }
    pub fn surface_halo(&self) -> u32 {
        self.offsets[6][0].max(self.offsets[6][2]).ceil() as u32
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lowered_default_step_and_kernel_layout_are_exact() {
        let u = FrequencyUniform::new(127, 67, &BeautyParams::default());
        assert_eq!(u.sampling[0].to_bits(), 2.250000238418579f32.to_bits());
        assert_eq!(std::mem::size_of::<FrequencyUniform>(), 176);
        assert_eq!(u.surface_halo(), 16);
    }
}
