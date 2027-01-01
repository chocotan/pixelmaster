//! S1 coordinates use full-source pixel boundaries; affine maps normalized canvas UV.
use anyhow::{ensure, Result};
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryParams {
    pub full_size: [u32; 2],
    pub canvas_size: [u32; 2],
    pub tile_origin: [u32; 2],
    /// [a,b,c,d,e,f]: source boundary = (a*u+b*v+c, d*u+e*v+f).
    /// Crop/rotate/flip/zoom/pan are composed by the engine crop adapter.
    pub crop_affine: Option<[f32; 6]>,
    pub distortion: f32,
    /// Source axes, after the engine crop adapter resolves quarter turns and flips.
    pub keystone_vertical: f32,
    pub keystone_horizontal: f32,
    pub long_legs: f32,
    pub portrait_blur: f32,
    /// Carry the subject through a torso edit while sampling visible background in place.
    pub protect_body_background: bool,
    pub color_dispersion: f32,
    pub chromatic_aberration: f32,
    pub radial_blur: f32,
}

impl Default for GeometryParams {
    fn default() -> Self {
        Self {
            full_size: [1, 1],
            canvas_size: [1, 1],
            tile_origin: [0, 0],
            crop_affine: None,
            distortion: 0.0,
            keystone_vertical: 0.0,
            keystone_horizontal: 0.0,
            long_legs: 0.0,
            portrait_blur: 0.0,
            protect_body_background: false,
            color_dispersion: 0.0,
            chromatic_aberration: 0.0,
            radial_blur: 0.0,
        }
    }
}

impl Hash for GeometryParams {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.full_size.hash(state);
        self.canvas_size.hash(state);
        self.tile_origin.hash(state);
        self.protect_body_background.hash(state);
        self.crop_affine.is_some().hash(state);
        let bits = |v: f32| if v == 0.0 { 0 } else { v.to_bits() };
        if let Some(affine) = self.crop_affine {
            affine.map(bits).hash(state);
        }
        self.effects().map(bits).hash(state);
    }
}

impl GeometryParams {
    pub(crate) fn needs_person_mask(&self) -> bool {
        self.portrait_blur > 0.1 || self.protect_body_background
    }

    /// Equivalent full-source resolution at the requested crop sampling density.
    /// Only the affine column lengths represent the selected image area. A 1:1
    /// crop or a quarter turn must not be mistaken for a downscaled full image.
    pub(crate) fn source_sampling_size(&self) -> [u32; 2] {
        let Some([a, b, _, d, e, _]) = self.crop_affine else {
            return self.canvas_size;
        };
        let [w, h] = self.canvas_size;
        // A full-image turn or flip only permutes the two *integer* preview
        // dimensions. Reconstructing them from one scale can round an odd
        // short side back up and move the render across S0's strict 2x cut.
        let [sw, sh] = self.full_size.map(|v| v as f32);
        if b == 0.0 && d == 0.0 && a.abs() == sw && e.abs() == sh {
            return [w, h];
        }
        if a == 0.0 && e == 0.0 && b.abs() == sw && d.abs() == sh {
            return [h, w];
        }
        let scale = (w as f64 / f64::from(a).hypot(f64::from(d)))
            .max(h as f64 / f64::from(b).hypot(f64::from(e)))
            .min(1.0);
        self.full_size.map(|size| (size as f64 * scale).round().max(1.) as u32)
    }

    fn effects(&self) -> [f32; 8] {
        [
            self.distortion,
            self.keystone_vertical,
            self.keystone_horizontal,
            self.long_legs,
            self.portrait_blur,
            self.color_dispersion,
            self.chromatic_aberration,
            self.radial_blur,
        ]
    }

    pub fn validate(&self, output_size: [u32; 2]) -> Result<()> {
        ensure!(
            self.full_size
                .into_iter()
                .chain(self.canvas_size)
                .all(|v| v > 0),
            "geometry source and canvas dimensions must be nonzero"
        );
        for i in 0..2 {
            ensure!(
                output_size[i] > 0
                    && self.tile_origin[i]
                        .checked_add(output_size[i])
                        .is_some_and(|end| end <= self.canvas_size[i]),
                "geometry tile exceeds canvas"
            );
        }
        ensure!(
            self.effects().into_iter().all(f32::is_finite),
            "non-finite geometry effect"
        );
        if let Some(a) = self.crop_affine {
            ensure!(a.into_iter().all(f32::is_finite), "non-finite crop affine");
            let det = a[0] as f64 * a[4] as f64 - a[1] as f64 * a[3] as f64;
            ensure!(det.is_finite() && det != 0.0, "singular crop affine");
        }
        Ok(())
    }

    /// Validate the core while permitting a real geometry halo outside the canvas.
    pub fn validate_with_halo(&self, output_size: [u32; 2], halo: u32) -> Result<[u32; 2]> {
        let border = halo
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("geometry halo overflow"))?;
        let core = output_size.map(|v| v.checked_sub(border).unwrap_or(0));
        self.validate(core)?;
        Ok(core)
    }

    /// vec4-only layout, shared with WGSL. Host ratios avoid device division drift.
    pub(crate) fn words(&self, source_size: [u32; 2]) -> [f32; 36] {
        let [w, h] = self.full_size.map(|v| v as f32);
        let affine = self.crop_affine.unwrap_or([w, 0.0, 0.0, 0.0, h, 0.0]);
        let mut words = [0.0; 36];
        words[0..4].copy_from_slice(&[
            w,
            h,
            self.canvas_size[0] as f32,
            self.canvas_size[1] as f32,
        ]);
        words[4..8].copy_from_slice(&[
            self.tile_origin[0] as f32,
            self.tile_origin[1] as f32,
            source_size[0] as f32 / w,
            source_size[1] as f32 / h,
        ]);
        words[8..12].copy_from_slice(&[
            affine[0],
            affine[1],
            affine[2],
            u8::from(self.crop_affine.is_some()) as f32,
        ]);
        words[12..16].copy_from_slice(&[affine[3], affine[4], affine[5], 0.0]);
        words[16..24].copy_from_slice(&self.effects());
        words[28] = u8::from(self.protect_body_background) as f32;
        words[29] = h / self.canvas_size[1] as f32;
        words[30] = 1.0 / w;
        words[31] = 1.0 / h;
        words[35] = 0.0; // S1 runtime rounding fence requires positive zero.
        // Binding resources set their coordinate ratios at encode time.
        words
    }
}
