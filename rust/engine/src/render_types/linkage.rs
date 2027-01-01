//! Slider values are percentages. Only stereo gains leave this module in unit space.
use super::AdjustParams;

const MAX_PERCENT: f32 = 100.0;
const STEREO_ACTIVATION_PERCENT: f32 = 1.0;
const CONTOUR_FLOOR_PERCENT: f32 = 10.0;

/// Gain baked into each of the two cached lighting channels.
pub const STEREO_SOLO: f32 = 0.8;

/// Two child sliders modulated by one master. A zero child remains a real zero.
fn gated_pair(master: f32, children: [f32; 2]) -> [f32; 2] {
    let master = master.clamp(0.0, MAX_PERCENT);
    children.map(|c| master * c.clamp(0.0, MAX_PERCENT) / MAX_PERCENT)
}

impl AdjustParams {
    /// The reference skips only when both normalized gains are below
    /// 0.001. Keep any positive master when replacement is still active.
    pub fn hair_smooth_degree(&self) -> f32 {
        const MIN_GAIN: f32 = 0.001;
        if self.retouch_hair_smooth / MAX_PERCENT < MIN_GAIN
            && self.retouch_hair_remove_frizzy / MAX_PERCENT < MIN_GAIN
        {
            0.0
        } else {
            self.retouch_hair_smooth
        }
    }

    /// Background and subject use separate models. Check the activation
    /// threshold on the normalized product before adding an independent edit.
    pub fn hair_remove_degrees(&self) -> [f32; 2] {
        const MIN_GAIN: f64 = 0.001;
        let master = self.retouch_hair_remove.clamp(0., MAX_PERCENT) / MAX_PERCENT;
        [
            (self.retouch_hair_remove_bg, self.retouch_hair_flyaway),
            (self.retouch_hair_remove_person, self.retouch_hair_strand),
        ]
        .map(|(region, independent)| {
            let gain = master * (region.clamp(0., MAX_PERCENT) / MAX_PERCENT);
            let percent = if f64::from(gain) < MIN_GAIN {
                0.
            } else {
                gain * MAX_PERCENT
            };
            if independent > 0. {
                screen_percent(percent, independent)
            } else {
                percent
            }
        })
    }

    pub fn chin_degrees(&self) -> [f32; 2] {
        gated_pair(
            self.retouch_double_chin,
            [
                self.retouch_double_chin_fold,
                self.retouch_double_chin_shadow,
            ],
        )
    }

    pub fn beard_degrees(&self) -> [f32; 2] {
        let children = [self.retouch_beard_shadow, self.retouch_beard_stubble];
        gated_pair(self.retouch_beard, children)
    }

    pub(crate) fn stereo_products(&self) -> [f32; 2] {
        let master = self.neutral_gray_stereoscopic;
        let children = [self.retouch_feature_lighting, self.retouch_contour_lighting];
        if master <= STEREO_ACTIVATION_PERCENT
            || children[0].max(children[1]) <= STEREO_ACTIVATION_PERCENT
        {
            return [0.; 2];
        }
        gated_pair(master, children)
    }

    /// Keep a minimum contour gain only while the lighting effect is active.
    pub fn stereo_degrees(&self) -> [f32; 2] {
        let [features, contour] = self.stereo_products();
        if features.max(contour) > 0. {
            [features, contour.max(CONTOUR_FLOOR_PERCENT)]
        } else {
            [0.; 2]
        }
    }

    pub fn stereo_channels(&self) -> [f32; 2] {
        self.stereo_degrees().map(|x| x / MAX_PERCENT)
    }
}

/// Independent controls that accumulate toward the same endpoint.
pub fn screen_percent(a: f32, b: f32) -> f32 {
    let a = a.clamp(0.0, MAX_PERCENT);
    let b = b.clamp(0.0, MAX_PERCENT);
    (MAX_PERCENT - (MAX_PERCENT - a) * (MAX_PERCENT - b) / MAX_PERCENT).clamp(0.0, MAX_PERCENT)
}
