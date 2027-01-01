//! Immutable measured EI/EK asset, shared with S7; uploaded once per pass.
use wgpu::util::DeviceExt;

pub(super) const GPU_BYTES: u64 = 514 * 4;
const DATA: &[u8; GPU_BYTES as usize] = include_bytes!("../../../assets/native-ei-ek.f32le");

/// Project a scene-linear sRGB picker sample into the same space as the native
/// white-balance matrix in s5_tone_local.wgsl: ProPhoto, then hue-preserving EI.
pub fn white_balance_matrix_input(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(|v| v.max(0.));
    let pp = [
        r * 0.52925831 + g * 0.33015621 + b * 0.14058548,
        r * 0.098386407 + g * 0.87345207 + b * 0.028161526,
        r * 0.016864598 + g * 0.11764175 + b * 0.86549366,
    ]
    .map(|v| v.clamp(0., 1.));
    let ei = |v: f32| {
        let pos = v * 256.;
        let i = (pos as usize).min(255);
        let f = pos - i as f32;
        let table = DATA.as_chunks::<4>().0;
        f32::from_le_bytes(table[i]) * (1. - f) + f32::from_le_bytes(table[i + 1]) * f
    };
    let lo = pp[0].min(pp[1]).min(pp[2]);
    let hi = pp[0].max(pp[1]).max(pp[2]);
    if hi - lo <= 1e-6 {
        return [ei(hi); 3];
    }
    let low = ei(lo);
    let slope = (ei(hi) - low) / (hi - lo);
    pp.map(|v| low + (v - lo) * slope)
}

pub(super) fn upload(device: &wgpu::Device) -> wgpu::Buffer {
    let values: Vec<f32> = DATA
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("S5 immutable exact EI/EK"),
        contents: bytemuck::cast_slice(&values),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_tables_have_valid_endpoints_and_monotone_samples() {
        let values: Vec<f32> = DATA.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
        for table in values.chunks_exact(257) {
            assert_eq!((table[0], table[256]), (0., 1.));
            assert!(table.iter().all(|v| v.is_finite()));
            assert!(table.windows(2).all(|v| v[0] <= v[1]));
        }
        assert_eq!(values[1].to_bits(), 0.0049592f32.to_bits());
        assert_eq!(values[258].to_bits(), 0.0031434f32.to_bits());
        assert_eq!(GPU_BYTES, 2056);
    }
}
