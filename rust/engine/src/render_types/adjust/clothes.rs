//! One clothing correction has two historical encodings and four effective strengths.
use super::AdjustParams;

impl AdjustParams {
    // Legacy percentages are additive. The three rows are linked, top and bottom.
    fn legacy_clothes(&self) -> [[f32; 2]; 3] {
        [
            [self.retouch_clothes_coarse, self.retouch_clothes_detail],
            [self.retouch_clothes_top_coarse, self.retouch_clothes_top_detail],
            [self.retouch_clothes_bottom_coarse, self.retouch_clothes_bottom_detail],
        ]
    }

    fn replace_clothes(&mut self, legacy: [[f32; 2]; 3], v2: Option<[f32; 6]>) {
        [
            [self.retouch_clothes_coarse, self.retouch_clothes_detail],
            [self.retouch_clothes_top_coarse, self.retouch_clothes_top_detail],
            [self.retouch_clothes_bottom_coarse, self.retouch_clothes_bottom_detail],
        ] = legacy;
        self.retouch_clothes_v2 = v2;
    }

    /// Check the raw controls before taking products or saturating additive values.
    pub fn validate_clothes(&self) -> anyhow::Result<()> {
        let legacy = self.legacy_clothes();
        if let Some(values) = self.retouch_clothes_v2 {
            anyhow::ensure!(
                values.iter().all(|v| (0.0..=100.0).contains(v)),
                "retouchClothesV2 percentages must be finite in [0,100]"
            );
            anyhow::ensure!(
                legacy == [[0.0; 2]; 3],
                "retouchClothesV2 cannot be mixed with legacy clothing controls"
            );
        } else {
            anyhow::ensure!(
                legacy.iter().flatten().all(|v| (0.0..=100.0).contains(v)),
                "legacy clothing percentages must be finite in [0,100]"
            );
        }
        Ok(())
    }

    /// Normalized `[coarse, detail]` for top and bottom, including legacy child-only edits.
    pub fn clothes_bands(&self) -> [[f32; 2]; 2] {
        if let Some(v) = self.retouch_clothes_v2 {
            let [top, tc, td, bottom, bc, bd] = v.map(|x| x / 100.0);
            return [[top * tc, top * td], [bottom * bc, bottom * bd]];
        }
        let [[coarse, detail], top, bottom] = self.legacy_clothes();
        [top, bottom].map(|[c, d]| {
            [
                ((coarse + c) / 100.0).clamp(0.0, 1.0),
                ((detail + d) / 100.0).clamp(0.0, 1.0),
            ]
        })
    }

    /// Compare this edit once, independent of its storage version or disabled child values.
    pub fn clothes_differ(&self, other: &Self) -> bool {
        // The desktop compares percentage controls to 0.001 percentage point.
        const EPSILON: f32 = 0.001 / 100.0;
        self.clothes_bands()
            .into_iter()
            .flatten()
            .zip(other.clothes_bands().into_iter().flatten())
            .any(|(a, b)| (a - b).abs() > EPSILON)
    }

    /// Full transfers retain the original master/child values, even when disabled.
    pub fn copy_clothes_from(&mut self, source: &Self) -> anyhow::Result<()> {
        source.validate_clothes()?;
        self.validate_clothes()?;
        self.replace_clothes(source.legacy_clothes(), source.retouch_clothes_v2);
        Ok(())
    }

    /// Encode normalized effective strengths after slider edits or preset interpolation.
    pub fn set_clothes_bands(&mut self, bands: [[f32; 2]; 2]) -> anyhow::Result<()> {
        anyhow::ensure!(
            bands.iter().flatten().all(|v| (0.0..=1.0).contains(v)),
            "effective clothing strengths must be finite in [0,1]"
        );
        let [top, bottom] = bands.map(|[coarse, detail]| {
            if coarse > 0.0 || detail > 0.0 {
                [100.0, 100.0 * coarse, 100.0 * detail]
            } else {
                [0.0, 100.0, 100.0]
            }
        });
        let values = (top[0] > 0.0 || bottom[0] > 0.0)
            .then_some([top[0], top[1], top[2], bottom[0], bottom[1], bottom[2]]);
        self.replace_clothes([[0.0; 2]; 3], values);
        Ok(())
    }
}
