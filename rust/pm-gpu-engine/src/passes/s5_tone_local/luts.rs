//! Immutable measured EI/EK asset, shared with S7; uploaded once per pass.
use wgpu::util::DeviceExt;

pub(super) const GPU_BYTES: u64 = pm_render_contract::color::EI_EK_BYTES as u64;
const DATA: &[u8; GPU_BYTES as usize] = include_bytes!("../../../assets/native-ei-ek.f32le");

/// The picker uses the same EI samples as the uploaded S5 table.
pub fn white_balance_matrix_input(rgb: [f32; 3]) -> [f32; 3] {
    pm_render_contract::color::white_balance_matrix_input(rgb, DATA)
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
