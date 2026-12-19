use super::fixtures::{base, Case, FH, FW, H, SH, SW, W};
use pm_gpu_engine::passes::beauty_makeup::*;
fn active() -> MakeupParams {
    MakeupParams {
        eyelight: Default::default(),
        teeth_white: 87.,
        teeth_desaturation: 90.,
        teeth_brightness: 75.,
        eye_bright: 83.,
        eye_white: 90.,
        eye_highlight: 70.,
        eye_pupil: 85.,
        eye_red: 73.,
        silkworm: 62.,
        stereo_highlight: 67.,
        stereo_shadow: 73.,
        brow_enhance: 77.,
        eye_enhance: 80.,
        eye_saturation: -53.,
        eye_luma: 68.,
        eye_stereo: 82.,
        lip_enhance: 70.,
        lip_saturation: -63.,
        lip_luma: 59.,
        lip_stereo: 66.,
        active_face: ActiveFace::All,
    }
}
fn poses() -> [FacePose; 4] {
    let mut p = [FacePose::default(); 4];
    p[0] = FacePose {
        source_to_template: [[1200., 0., -100.], [0., 1300., -100.]],
        valid: true,
    };
    p[2] = FacePose {
        source_to_template: [[900., 50., 50.], [-30., 1000., 150.]],
        valid: true,
    };
    p
}
pub fn cases() -> Vec<Case> {
    let mut full = base();
    full.name = "all-active".into();
    full.params = active();
    full.poses = Some(poses());
    let mut result = vec![full.clone()];
    for seed in 0..24u32 {
        let mut c = full.clone();
        c.name = format!("source-mask-{seed:02}");
        if seed % 2 == 1 {
            c.params.eye_red = 0.;
        }
        c.params.active_face = ActiveFace::Index(seed % 4);
        for y in 0..H {
            for x in 0..W {
                let at = (y * W + x) as usize;
                let noise = ((x * 7919 + y * 104729 + seed * 15485863) % 65536) as f32 / 65535.;
                let v = match seed % 6 {
                    0 => [noise * 0.004, noise * 0.003, noise * 0.002],
                    1 => [0.6 + noise * 0.4, 0.55 + noise * 0.45, 0.65 + noise * 0.35],
                    2 => [
                        0.62 + noise * 0.35,
                        0.28 + noise * 0.25,
                        0.25 + noise * 0.30,
                    ],
                    3 => {
                        if (x % 13 < 2) && (y % 11 < 2) {
                            [0.99, 0.99, 0.99]
                        } else {
                            [0.04 + noise * 0.3; 3]
                        }
                    }
                    4 => [noise * 3.0, noise * 1.75, noise * 2.25],
                    _ => [
                        noise,
                        ((x * 37 + y * 97 + seed * 13) % 257) as f32 / 256.,
                        ((x * 151 + y * 11 + seed * 3) % 257) as f32 / 256.,
                    ],
                };
                for ch in 0..3 {
                    c.pixels[at][ch] = half::f16::from_f32(v[ch]).to_f32();
                }
                c.coordinates[at][0] = (x as f32 + 0.23 + seed as f32 * 0.013) / W as f32;
                c.coordinates[at][1] = (y as f32 + 0.73 - seed as f32 * 0.009) / H as f32;
            }
        }
        for y in 0..FH {
            for x in 0..FW {
                let at = ((y * FW + x) * 4) as usize;
                c.face[at + 1] = ((x + y + seed) % 4 * 85) as u8;
                c.face[at + 3] = ((x * 19 + y * 7 + seed * 29) % 256) as u8;
            }
        }
        c.semantics.fill(0);
        for y in 0..SH {
            for x in 0..SW {
                let person = (x / 5 + seed) % 4;
                let at = ((y * SW + x) * 68 + person * 17) as usize;
                for ch in [3, 6, 7, 8, 9, 12, 14, 15, 16] {
                    c.semantics[at + ch] =
                        ((x * 23 + y * 31 + ch as u32 * 37 + seed * 11) % 256) as u8;
                }
            }
        }
        result.push(c);
    }
    result
}
