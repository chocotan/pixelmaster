//! 3D Portrait Relighting parameter types, studio presets, and blackbody/gel linear RGB math.

use super::AdjustParams;

/// One virtual 3D portrait light slot (`1=Point, 2=Spot, 3=Softbox, 4=Rim`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RelightSlot {
    pub enabled: bool,
    /// Light kind: `1` = Point, `2` = Spot, `3` = Softbox, `4` = Rim.
    pub kind: u8,
    /// Horizontal azimuth angle in degrees (`-180..=180`, `+` right of face).
    pub azimuth: f32,
    /// Vertical elevation angle in degrees (`-75..=85`, `+` above face).
    pub elevation: f32,
    /// Normalized distance from face anchor (`0.3..=3.0`).
    pub distance: f32,
    /// Light power percentage (`0..=200`).
    pub intensity: f32,
    /// Color temperature in Kelvin (`2000..=10000`).
    pub kelvin: f32,
    /// Gel color saturation percentage (`0..=100`).
    pub color_sat: f32,
    /// Gel color hue angle in degrees (`0..=360`).
    pub color_hue: f32,
    /// Spot cone full angle in degrees (`15..=120`).
    pub cone_angle: f32,
    /// Shadow penumbra & spotlight edge softness (`0..=100`).
    pub softness: f32,
    /// Height-field cast shadow strength (`0..=100`).
    pub shadow: f32,
    /// Inverse-square distance falloff weight (`0..=100`).
    pub falloff: f32,
    /// Aim offset relative to face anchor (`[-1..=1]`).
    pub target_offset: [f32; 2],
}

impl Default for RelightSlot {
    fn default() -> Self {
        Self {
            enabled: false,
            kind: 1,
            azimuth: 35.0,
            elevation: 30.0,
            distance: 1.2,
            intensity: 100.0,
            kelvin: 5500.0,
            color_sat: 0.0,
            color_hue: 0.0,
            cone_angle: 55.0,
            softness: 50.0,
            shadow: 60.0,
            falloff: 35.0,
            target_offset: [0.0, 0.0],
        }
    }
}

pub(crate) fn default_relight_lights() -> [RelightSlot; 4] {
    [
        // Slot 0: Key light
        RelightSlot {
            enabled: true,
            kind: 2,
            azimuth: 38.0,
            elevation: 32.0,
            distance: 1.15,
            intensity: 120.0,
            kelvin: 5500.0,
            color_sat: 0.0,
            color_hue: 0.0,
            cone_angle: 52.0,
            softness: 45.0,
            shadow: 65.0,
            falloff: 35.0,
            target_offset: [0.0, 0.0],
        },
        // Slot 1: Fill light
        RelightSlot {
            enabled: false,
            kind: 3,
            azimuth: -42.0,
            elevation: 12.0,
            distance: 1.35,
            intensity: 45.0,
            kelvin: 5800.0,
            color_sat: 0.0,
            color_hue: 0.0,
            cone_angle: 80.0,
            softness: 75.0,
            shadow: 10.0,
            falloff: 20.0,
            target_offset: [0.0, 0.0],
        },
        // Slot 2: Rim light
        RelightSlot {
            enabled: false,
            kind: 4,
            azimuth: 140.0,
            elevation: 24.0,
            distance: 1.25,
            intensity: 85.0,
            kelvin: 5200.0,
            color_sat: 0.0,
            color_hue: 0.0,
            cone_angle: 60.0,
            softness: 40.0,
            shadow: 0.0,
            falloff: 25.0,
            target_offset: [0.0, 0.0],
        },
        // Slot 3: Accent / Secondary rim
        RelightSlot {
            enabled: false,
            kind: 1,
            azimuth: -135.0,
            elevation: 20.0,
            distance: 1.3,
            intensity: 65.0,
            kelvin: 6500.0,
            color_sat: 0.0,
            color_hue: 0.0,
            cone_angle: 65.0,
            softness: 50.0,
            shadow: 0.0,
            falloff: 30.0,
            target_offset: [0.0, 0.0],
        },
    ]
}

#[inline]
fn srgb_to_linear_channel(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert Planckian color temperature (`kelvin`: `2000..=10000`) plus optional color gel
/// (`hue_deg`: `0..=360`, `sat_pct`: `0..=100`) into normalized Scene-Linear Rec.709 RGB.
pub fn relight_light_linear_rgb(kelvin: f32, hue_deg: f32, sat_pct: f32) -> [f32; 3] {
    let t = kelvin.clamp(2000.0, 10000.0) / 100.0;
    let r_srgb = if t <= 66.0 {
        1.0
    } else {
        (329.698727446 * (t - 60.0).powf(-0.1332047592) / 255.0).clamp(0.0, 1.0)
    };
    let g_srgb = if t <= 66.0 {
        ((99.4708025861 * t.ln() - 161.1195681661) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.1221695283 * (t - 60.0).powf(-0.0755148492) / 255.0).clamp(0.0, 1.0)
    };
    let b_srgb = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.5177312231 * (t - 10.0).ln() - 305.0447927307) / 255.0).clamp(0.0, 1.0)
    };

    let kelvin_lin = [
        srgb_to_linear_channel(r_srgb),
        srgb_to_linear_channel(g_srgb),
        srgb_to_linear_channel(b_srgb),
    ];

    let sat = (sat_pct / 100.0).clamp(0.0, 1.0);
    let mixed = if sat <= 1e-4 {
        kelvin_lin
    } else {
        let h = (hue_deg.rem_euclid(360.0)) / 60.0;
        let c = 1.0_f32;
        let x = 1.0 - (h % 2.0 - 1.0).abs();
        let (gr, gg, gb) = match h.floor() as i32 {
            0 => (c, x, 0.0),
            1 => (x, c, 0.0),
            2 => (0.0, c, x),
            3 => (0.0, x, c),
            4 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        let gel_lin = [
            srgb_to_linear_channel(gr),
            srgb_to_linear_channel(gg),
            srgb_to_linear_channel(gb),
        ];
        [
            kelvin_lin[0] * (1.0 - sat) + gel_lin[0] * sat,
            kelvin_lin[1] * (1.0 - sat) + gel_lin[1] * sat,
            kelvin_lin[2] * (1.0 - sat) + gel_lin[2] * sat,
        ]
    };
    let peak = mixed[0].max(mixed[1]).max(mixed[2]).max(1e-4);
    let luma = (0.2126 * mixed[0] + 0.7152 * mixed[1] + 0.0722 * mixed[2]).max(1e-4);
    let scale = (1.8 / peak).min(1.0 / luma.max(0.45));
    [mixed[0] * scale, mixed[1] * scale, mixed[2] * scale]
}

/// Apply one of the 6 built-in studio relighting presets (`1..=6`; `0` resets relight).
/// Presets:
/// - `1`: 伦勃朗光 (Rembrandt)
/// - `2`: 蝴蝶光 (Butterfly)
/// - `3`: 双侧轮廓光 (Dual Rim)
/// - `4`: 眼神补光 (Catchlight Fill)
/// - `5`: 落日暖金 (Golden Hour)
/// - `6`: 赛博双色 (Cyber Bi-Color)
pub fn apply_relight_preset(params: &mut AdjustParams, preset_id: u8) {
    let anchor = params.relight_anchor;
    if preset_id == 0 || preset_id > 6 {
        params.reset_relight();
        params.relight_anchor = anchor;
        return;
    }

    params.relight_enabled = true;
    params.relight_preset = preset_id;
    params.relight_amount = 100.0;
    params.relight_sss = 65.0;
    params.relight_normal_strength = 100.0;
    params.relight_ao = 35.0;
    params.relight_active_slot = 0;
    params.relight_lights = default_relight_lights();
    for l in &mut params.relight_lights {
        l.enabled = false;
    }

    match preset_id {
        1 => {
            // 1. 伦勃朗光 (Rembrandt): 45° key spot + weak cool fill + subtle hair rim + bg dim 35%
            params.relight_ambient = 70.0;
            params.relight_bg_dim = 35.0;
            params.relight_delight = 30.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 2,
                azimuth: 45.0,
                elevation: 38.0,
                distance: 1.15,
                intensity: 135.0,
                kelvin: 5200.0,
                cone_angle: 48.0,
                softness: 40.0,
                shadow: 80.0,
                falloff: 35.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: -50.0,
                elevation: 12.0,
                distance: 1.4,
                intensity: 30.0,
                kelvin: 6800.0,
                softness: 75.0,
                shadow: 10.0,
                falloff: 20.0,
                ..Default::default()
            };
            params.relight_lights[2] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: 145.0,
                elevation: 28.0,
                distance: 1.25,
                intensity: 45.0,
                kelvin: 5400.0,
                shadow: 0.0,
                ..Default::default()
            };
        }
        2 => {
            // 2. 蝴蝶光 (Butterfly): high front softbox + lower reflector + gentle shoulder rim
            params.relight_ambient = 85.0;
            params.relight_bg_dim = 15.0;
            params.relight_delight = 25.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: 0.0,
                elevation: 35.0,
                distance: 1.1,
                intensity: 125.0,
                kelvin: 5500.0,
                cone_angle: 70.0,
                softness: 65.0,
                shadow: 65.0,
                falloff: 30.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: 0.0,
                elevation: -35.0,
                distance: 1.2,
                intensity: 48.0,
                kelvin: 5600.0,
                softness: 85.0,
                shadow: 5.0,
                falloff: 15.0,
                ..Default::default()
            };
            params.relight_lights[2] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: 155.0,
                elevation: 25.0,
                distance: 1.25,
                intensity: 40.0,
                kelvin: 5500.0,
                shadow: 0.0,
                ..Default::default()
            };
        }
        3 => {
            // 3. 双侧轮廓光 (Dual Rim): gentle front softbox + cool left rim + warm right rim + bg dim 50%
            params.relight_ambient = 60.0;
            params.relight_bg_dim = 50.0;
            params.relight_delight = 30.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: 0.0,
                elevation: 18.0,
                distance: 1.3,
                intensity: 52.0,
                kelvin: 5500.0,
                softness: 80.0,
                shadow: 20.0,
                falloff: 20.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: -125.0,
                elevation: 20.0,
                distance: 1.15,
                intensity: 130.0,
                kelvin: 6800.0,
                color_hue: 195.0,
                color_sat: 55.0,
                shadow: 0.0,
                ..Default::default()
            };
            params.relight_lights[2] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: 125.0,
                elevation: 20.0,
                distance: 1.15,
                intensity: 135.0,
                kelvin: 3400.0,
                color_hue: 38.0,
                color_sat: 45.0,
                shadow: 0.0,
                ..Default::default()
            };
        }
        4 => {
            // 4. 眼神补光 (Catchlight Fill): bright front softbox + under-chin bounce + lifted ambient
            params.relight_ambient = 100.0;
            params.relight_bg_dim = 0.0;
            params.relight_delight = 35.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: 8.0,
                elevation: 15.0,
                distance: 1.0,
                intensity: 115.0,
                kelvin: 5600.0,
                softness: 75.0,
                shadow: 25.0,
                falloff: 25.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: -10.0,
                elevation: -25.0,
                distance: 1.2,
                intensity: 55.0,
                kelvin: 5600.0,
                softness: 85.0,
                shadow: 0.0,
                falloff: 15.0,
                ..Default::default()
            };
        }
        5 => {
            // 5. 落日暖金 (Golden Hour): low warm side key + cool sky fill + warm golden rim
            params.relight_ambient = 80.0;
            params.relight_bg_dim = 20.0;
            params.relight_delight = 25.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 2,
                azimuth: 62.0,
                elevation: 18.0,
                distance: 1.25,
                intensity: 145.0,
                kelvin: 2800.0,
                color_hue: 32.0,
                color_sat: 35.0,
                cone_angle: 65.0,
                softness: 55.0,
                shadow: 70.0,
                falloff: 35.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: -65.0,
                elevation: 25.0,
                distance: 1.4,
                intensity: 45.0,
                kelvin: 7500.0,
                color_hue: 215.0,
                color_sat: 30.0,
                softness: 85.0,
                shadow: 0.0,
                falloff: 20.0,
                ..Default::default()
            };
            params.relight_lights[2] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: 135.0,
                elevation: 22.0,
                distance: 1.2,
                intensity: 115.0,
                kelvin: 3200.0,
                color_hue: 35.0,
                color_sat: 40.0,
                shadow: 0.0,
                ..Default::default()
            };
        }
        6 => {
            // 6. 赛博双色 (Cyber Bi-Color): left magenta key + right cyan fill + cool top rim + bg dim 65%
            params.relight_ambient = 55.0;
            params.relight_bg_dim = 65.0;
            params.relight_delight = 35.0;
            params.relight_lights[0] = RelightSlot {
                enabled: true,
                kind: 2,
                azimuth: -58.0,
                elevation: 22.0,
                distance: 1.1,
                intensity: 145.0,
                kelvin: 5500.0,
                color_hue: 330.0,
                color_sat: 90.0,
                cone_angle: 60.0,
                softness: 45.0,
                shadow: 65.0,
                falloff: 35.0,
                ..Default::default()
            };
            params.relight_lights[1] = RelightSlot {
                enabled: true,
                kind: 3,
                azimuth: 62.0,
                elevation: 15.0,
                distance: 1.1,
                intensity: 135.0,
                kelvin: 6500.0,
                color_hue: 188.0,
                color_sat: 90.0,
                softness: 65.0,
                shadow: 25.0,
                falloff: 30.0,
                ..Default::default()
            };
            params.relight_lights[2] = RelightSlot {
                enabled: true,
                kind: 4,
                azimuth: 180.0,
                elevation: 48.0,
                distance: 1.2,
                intensity: 95.0,
                kelvin: 7500.0,
                color_sat: 10.0,
                shadow: 0.0,
                ..Default::default()
            };
        }
        _ => {}
    }
    params.relight_anchor = anchor;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relight_presets_and_linear_rgb_are_valid_and_resettable() {
        let mut p = AdjustParams::default();
        assert!(!p.is_relight_active());
        assert_eq!(
            std::mem::size_of::<AdjustParams>() > 0,
            true
        );

        for id in 1..=6u8 {
            apply_relight_preset(&mut p, id);
            assert!(p.is_relight_active(), "preset {id} must activate relight");
            assert_eq!(p.relight_preset, id);
            assert!(
                p.relight_lights.iter().any(|l| l.enabled && l.intensity > 0.0),
                "preset {id} must enable at least one light"
            );
            crate::render_params::validate_finite_params(&p)
                .unwrap_or_else(|e| panic!("preset {id} failed validation: {e:#}"));
        }

        let warm = relight_light_linear_rgb(2800.0, 0.0, 0.0);
        let cool = relight_light_linear_rgb(8000.0, 0.0, 0.0);
        assert!(warm[0] > warm[2], "warm 2800K must have R > B: {warm:?}");
        assert!(cool[2] > cool[0], "cool 8000K must have B > R: {cool:?}");

        let cyan = relight_light_linear_rgb(5500.0, 180.0, 100.0);
        assert!(cyan[1] > 0.8 && cyan[2] > 0.8 && cyan[0] < 0.05);

        // Continuity across sat <= 1e-4 boundary (0.0 vs 0.01% vs 0.02%) at multiple CCTs.
        for kelvin in [3000.0_f32, 5500.0, 8000.0] {
            let s0 = relight_light_linear_rgb(kelvin, 30.0, 0.0);
            let s_eps = relight_light_linear_rgb(kelvin, 30.0, 0.005);
            let s_above = relight_light_linear_rgb(kelvin, 30.0, 0.02);
            for ch in 0..3 {
                assert!(
                    (s0[ch] - s_eps[ch]).abs() < 1e-4,
                    "kelvin={kelvin} ch={ch} jump at sat=0.005: {s0:?} vs {s_eps:?}"
                );
                assert!(
                    (s0[ch] - s_above[ch]).abs() < 2e-3,
                    "kelvin={kelvin} ch={ch} jump at sat=0.02: {s0:?} vs {s_above:?}"
                );
            }
        }

        // Luminance balance: blue gel must be boosted above 1.0 (capped at 1.8) instead of 13x dimmer.
        let blue = relight_light_linear_rgb(5500.0, 240.0, 100.0);
        assert!(blue[2] > 1.75 && blue[2] <= 1.81, "expected blue peak ~1.8, got {blue:?}");

        p.reset_relight();
        assert!(!p.is_relight_active());
        assert_eq!(p.relight_preset, 0);
        assert_eq!(p.relight_amount, 0.0);
    }
}
