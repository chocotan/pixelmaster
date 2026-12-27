use super::*;

#[test]
#[ignore = "requires explicitly selected GPU"]
fn gpu_finish_matches_cpu_preserves_alpha_and_handles_color_controls() {
    let ctx = GpuContext::new().unwrap();
    let pass = ColorPass::new(&ctx.device).unwrap();
    let (w, h) = (17, 9);
    let input = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float, false);
    let guide = texture(&ctx.device, 5, 3, wgpu::TextureFormat::Rgba32Float, false);
    let gamma: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            [
                ((i * 17) % 251) as f32 / 255.,
                ((i * 37 + 23) % 251) as f32 / 255.,
                ((i * 71 + 47) % 251) as f32 / 255.,
                (i % 7) as f32 / 6.,
            ]
        })
        .collect();
    let linear: Vec<_> = gamma
        .iter()
        .map(|v| [decode(v[0]), decode(v[1]), decode(v[2]), v[3]])
        .collect();
    upload(&ctx, &input, &linear);
    upload(&ctx, &guide, &vec![[0.5; 4]; 15]);
    let side = ColorSidecars::default();
    let mut p = ColorParams {
        canvas: [w as f32, h as f32, 0., 0.],
        ..Default::default()
    };
    let identity = render(&ctx, &pass, &input, &guide, &p, &side);
    for (i, pixel) in identity.chunks_exact(4).enumerate() {
        for c in 0..4 {
            assert_eq!(
                pixel[c],
                byte(gamma[i][c]),
                "identity pixel {i} channel {c}"
            );
        }
    }
    p.controls[2] = 67.;
    p.finish = [43., 1.7, 0.64, 0.];
    let actual = render(&ctx, &pass, &input, &guide, &p, &side);
    for (i, pixel) in actual.chunks_exact(4).enumerate() {
        let faded: [f32; 3] = std::array::from_fn(|c| {
            let v = gamma[i][c];
            mix(v, ((-0.87 * v + 1.515) * v) * v + 0.24, 0.67)
        });
        let lum = faded[0] * 0.2126 + faded[1] * 0.7152 + faded[2] * 0.0722;
        let grain = noise(i as u32 % w, i as u32 / w, lum, &p);
        for c in 0..3 {
            assert!((pixel[c] as i16 - byte(faded[c] + grain) as i16).abs() <= 1);
        }
        assert_eq!(pixel[3], byte(gamma[i][3]));
    }
    p.controls = [0.; 4];
    p.finish = [0., 1., 0.5, 0.];
    p.config[0] = 1;
    let invert = ColorSidecars {
        curves: (0..256)
            .map(|i| {
                let x = i as f32 / 255.;
                [1. - x, x, x, x]
            })
            .collect(),
        ..Default::default()
    };
    let curved = render(&ctx, &pass, &input, &guide, &p, &invert);
    for (i, pixel) in curved.chunks_exact(4).enumerate() {
        for c in 0..3 {
            assert!((pixel[c] as i16 - byte(1. - gamma[i][c]) as i16).abs() <= 1);
        }
    }
    p.config = [0; 4];
    p.grade_control[3] = 1.;
    let bw = render(&ctx, &pass, &input, &guide, &p, &side);
    assert!(bw
        .chunks_exact(4)
        .all(|v| (v[0] as i16 - v[1] as i16).abs() <= 1 && (v[1] as i16 - v[2] as i16).abs() <= 1));
    ctx.check().unwrap();
}
