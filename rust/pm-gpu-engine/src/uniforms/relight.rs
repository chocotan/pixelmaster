use anyhow::{ensure, Result};

/// GPU layout for one virtual 3D portrait light slot (`std140` 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RelightLightGpu {
    /// `xyz` = view-space position (`+X` right, `+Y` up, `+Z` toward camera),
    /// `w` = light kind (`0=off, 1=point, 2=spot, 3=softbox, 4=rim`).
    pub pos_type: [f32; 4],
    /// `rgb` = linear RGB light color, `w` = intensity (`0.0..=4.0`).
    pub color_intensity: [f32; 4],
    /// `xyz` = unit spot aim direction, `w` = `cos(outer_angle)`.
    pub dir_outer: [f32; 4],
    /// `x` = `cos(inner_angle)`, `y` = softness (`0.0..=1.0`),
    /// `z` = shadow strength (`0.0..=1.0`), `w` = distance falloff (`0.0..=1.0`).
    pub cone_shadow: [f32; 4],
}
unsafe impl bytemuck::Zeroable for RelightLightGpu {}
unsafe impl bytemuck::Pod for RelightLightGpu {}

/// GPU uniform layout for `s45_portrait_relight.wgsl` (`RelightUniforms`, 320 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelightParams {
    /// `[master_amount (0..1), ambient_scale (0..2), bg_dim (0..1), delight_strength (0..1)]`
    pub global_ctrl: [f32; 4],
    /// `[sss_strength (0..1), shadow_softness (0..1), normal_strength (0..2), ao_strength (0..1)]`
    pub surface_ctrl: [f32; 4],
    /// `[tile_origin_norm.x, tile_origin_norm.y, tile_span_norm.x, tile_span_norm.y]`
    pub region: [f32; 4],
    /// `[aspect, tan_half_fov, near_z, far_z]`
    pub camera: [f32; 4],
    pub lights: [RelightLightGpu; 4],
}
unsafe impl bytemuck::Zeroable for RelightParams {}
unsafe impl bytemuck::Pod for RelightParams {}

impl Default for RelightParams {
    fn default() -> Self {
        Self {
            global_ctrl: [0.0, 0.85, 0.0, 0.25],
            surface_ctrl: [0.65, 0.5, 1.0, 0.35],
            region: [0.0, 0.0, 1.0, 1.0],
            camera: [1.5, 0.42, 0.6, 3.2],
            lights: [RelightLightGpu::default(); 4],
        }
    }
}

impl RelightParams {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.global_ctrl[0] > 1e-4
    }

    pub fn validate(&self) -> Result<()> {
        for v in self
            .global_ctrl
            .iter()
            .chain(self.surface_ctrl.iter())
            .chain(self.region.iter())
            .chain(self.camera.iter())
        {
            ensure!(v.is_finite(), "RelightParams contains non-finite scalar");
        }
        for l in &self.lights {
            for v in l
                .pos_type
                .iter()
                .chain(l.color_intensity.iter())
                .chain(l.dir_outer.iter())
                .chain(l.cone_shadow.iter())
            {
                ensure!(v.is_finite(), "RelightLightGpu contains non-finite scalar");
            }
        }
        ensure!(
            self.camera[0] > 0.0 && self.camera[1] > 0.0 && self.camera[2] > 0.0 && self.camera[3] > self.camera[2],
            "invalid RelightParams camera parameters"
        );
        Ok(())
    }
}
