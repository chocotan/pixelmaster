use super::repair::{RepairEpoch, RepairTask};
use pm_render_contract::{EyeRepair, RemoveDiagnostic, RemoveOperation};
pub const EPOCH: RepairEpoch = RepairEpoch {
    source_id: 31,
    source_revision: 7,
    inpaint_revision: 9,
};
pub struct Case {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub source: Vec<[f32; 4]>,
    pub patches: Vec<([u32; 4], Vec<u8>)>,
    pub task: RepairTask,
    pub display: Option<Vec<u8>>,
}
pub fn operation() -> RemoveOperation {
    RemoveOperation {
        source_id: EPOCH.source_id,
        source_revision: EPOCH.source_revision,
        inpaint_revision: EPOCH.inpaint_revision,
        rect: [25, 19, 38, 34],
        points: vec![[43.25, 35.75]],
        mode: 2,
        radius: 9.5,
        feather: 0.65,
        opacity: 0.83,
        offset: [21.25, -9.75],
        eye: None,
    }
}
fn scene(w: u32, h: u32, kind: u32) -> Vec<[f32; 4]> {
    (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let grain = ((x * 17 + y * 31) % 23) as f32 / 460.0;
                let mut pixel = [
                    0.07 + 0.55 * fx + grain,
                    0.11 + 0.4 * fy + grain,
                    0.08 + 0.2 * (fx + fy) + grain,
                    0.15,
                ];
                let d =
                    ((x as f32 + 0.5 - 43.25).powi(2) + (y as f32 + 0.5 - 35.75).powi(2)).sqrt();
                if kind == 1 && d < 7.0 {
                    pixel = [0.92, 0.025, 0.018, 0.6];
                }
                if kind == 2 {
                    pixel = [0.05, 0.05, 0.05, 1.0];
                    if d < 6.0 {
                        pixel = [0.9, 0.95, 0.8, 0.0];
                    }
                }
                if kind == 3 {
                    pixel = [0.16 + fx * 0.02, 0.16 + fy * 0.02, 0.16, 1.0];
                }
                if kind == 4 && ((x > 20 && x < 24 && y > 22 && y < 26) || (x < 3 && y < 4)) {
                    pixel = [0.045; 4];
                }
                pixel
            })
        })
        .collect()
}
pub fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for index in 0..31 {
        let mut op = operation();
        let mut patches = vec![];
        let mut width = 96;
        let mut height = 80;
        let mut kind = 0;
        let mut display = None;
        let name = match index {
            0 => "clone-fractional",
            1 => {
                op.mode = 1;
                "heal-gaussian"
            }
            2 => {
                op.mode = 0;
                op.points = vec![[36.2, 31.8], [45.9, 37.1], [48.5, 42.5]];
                "remove-multipoint"
            }
            3 => {
                op.opacity = 0.0;
                "opacity-zero"
            }
            4 => {
                op.feather = 0.0;
                op.opacity = 1.0;
                "clone-hard-alpha"
            }
            5 => {
                op.rect = [0, 0, 24, 23];
                op.points = vec![[0.5, 0.5]];
                op.offset = [-17.5, -12.25];
                "clone-source-border"
            }
            6 => {
                op.rect = [0, 0, 24, 23];
                op.points = vec![[2.5, 3.5]];
                op.mode = 1;
                "heal-repeat-border"
            }
            7 => {
                patches.push(([32, 24, 22, 24], vec![160; 22 * 24 * 4]));
                "prior-fractional-alpha"
            }
            8 => {
                patches.push(([30, 20, 30, 30], vec![245; 30 * 30 * 4]));
                patches.push(([39, 29, 12, 12], vec![0; 12 * 12 * 4]));
                "later-transparent-rect"
            }
            9 => {
                op.mode = 1;
                patches.push(([46, 21, 24, 28], [42, 185, 79, 255].repeat(24 * 28)));
                "heal-accepted-source"
            }
            10 => {
                op.mode = 3;
                kind = 1;
                "red-eye-detected"
            }
            11 => {
                op.mode = 3;
                kind = 1;
                op.opacity = 0.25;
                "red-eye-opacity"
            }
            12 => {
                op.mode = 3;
                kind = 3;
                "red-eye-not-found"
            }
            13 => {
                op.mode = 4;
                kind = 2;
                "pet-eye-catchlight"
            }
            14 => {
                op.mode = 4;
                kind = 2;
                "pet-eye-no-catchlight"
            }
            15 => {
                op.mode = 3;
                kind = 1;
                op.radius = 20.0;
                "red-eye-large-search"
            }
            16 => "scores-interior",
            17 => {
                op.points = vec![[2.5, 2.5]];
                "scores-invalid-border"
            }
            18 => {
                patches.push(([45, 15, 24, 40], [230, 95, 45, 255].repeat(24 * 40)));
                "scores-accepted-atlas"
            }
            19 => {
                patches.push(([30, 25, 14, 14], [80, 190, 140, 255].repeat(14 * 14)));
                "source-preview"
            }
            20 => {
                kind = 4;
                "dust-original"
            }
            21 => {
                kind = 4;
                "dust-resampled"
            }
            22 => {
                kind = 4;
                "dust-sensitivity-zero"
            }
            23 => "visualize-after-tone",
            24 => "visualize-sensitive",
            25 => {
                op.mode = 1;
                op.radius = 64.0;
                op.rect = [32, 24, 16, 16];
                "heal-radius64"
            }
            26 => {
                width = 16384;
                height = 4;
                op.rect = [16000, 0, 40, 4];
                op.points = vec![[16022.5, 1.5]];
                op.offset = [-10000.25, 0.75];
                "fp32-source-coordinates"
            }
            27 => {
                op.mode = 1;
                op.feather = 1.0;
                op.opacity = 0.08;
                "heal-faint-feather"
            }
            28 => {
                op.mode = 3;
                kind = 1;
                patches.push(([38, 30, 12, 12], [230, 20, 15, 128].repeat(12 * 12)));
                "red-eye-prior-alpha"
            }
            29 => {
                op.mode = 0;
                op.radius = 1.0;
                op.feather = 0.0;
                "remove-radius1"
            }
            _ => {
                op.mode = 4;
                kind = 3;
                "pet-eye-not-found"
            }
        };
        if op.mode >= 3 {
            op.eye = Some(EyeRepair {
                radius_y: op.radius * 0.8,
                pupil_size: 0.61,
                darken: 0.72,
                catchlight: if index == 13 {
                    Some([-0.28, -0.33])
                } else {
                    None
                },
            });
        }
        let source = scene(width, height, kind);
        let task = match index {
            16..=18 => RepairTask::Scores(op),
            19 => RepairTask::Preview([22, 18, 48, 40]),
            20..=22 => RepairTask::Dust(RemoveDiagnostic {
                source_id: EPOCH.source_id,
                source_revision: EPOCH.source_revision,
                inpaint_revision: EPOCH.inpaint_revision,
                width: if index == 21 { 57 } else { 96 },
                height: if index == 21 { 43 } else { 80 },
                sensitivity: if index == 22 { 0 } else { 88 },
                visualize: false,
            }),
            23 | 24 => {
                display = Some(
                    (0..80u32)
                        .flat_map(|y| {
                            (0..96u32).flat_map(move |x| {
                                let value = if (x as i32 - 48).pow(2) + (y as i32 - 40).pow(2) < 16
                                {
                                    15
                                } else {
                                    128 + ((x + y) % 9) as u8
                                };
                                [value, value, value, 81]
                            })
                        })
                        .collect(),
                );
                RepairTask::Visualize(RemoveDiagnostic {
                    source_id: EPOCH.source_id,
                    source_revision: EPOCH.source_revision,
                    inpaint_revision: EPOCH.inpaint_revision,
                    width: 96,
                    height: 80,
                    sensitivity: if index == 24 { 100 } else { 62 },
                    visualize: true,
                })
            }
            _ => RepairTask::Patch(op),
        };
        cases.push(Case {
            name: name.into(),
            width,
            height,
            source,
            patches,
            task,
            display,
        });
    }
    cases
}
