//! GPU numeric probe for the HSL roundtrip: fill source with known colors,
//! render through the adjust pipeline, print output pixels.

use anyhow::Result;
use pm_engine::{AdjustParams, Engine};

fn main() -> Result<()> {
    // hslprobe [kelvin] [tint] — WB semantics check on a grey pixel
    let kelvin: f32 = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let tint: f32 = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    pollster::block_on(async {
        let engine = Engine::new().await?;
        // 4 known colors: saturated blue, yellow, skin, grey
        let colors: [[f32; 4]; 4] = [
            [0.1, 0.2, 0.9, 1.0],
            [0.9, 0.8, 0.2, 1.0],
            [0.85, 0.65, 0.55, 1.0],
            [0.5, 0.5, 0.5, 1.0],
        ];
        let mut px = Vec::new();
        for c in colors {
            for v in c {
                px.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
        }
        engine.load_source_pixels(4, 1, &px);
        let params = AdjustParams { kelvin, tint, ..Default::default() };
        let f = engine.render_rgba(4, 1, &params)?;
        for (i, c) in colors.iter().enumerate() {
            let o = &f.rgba[i * 4..i * 4 + 4];
            println!(
                "in {:?} -> out ({}, {}, {})",
                &c[..3],
                o[0],
                o[1],
                o[2]
            );
        }
        Ok(())
    })
}
