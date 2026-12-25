use super::*;
use crate::{body_shaping_scene::infer_feedback_scopes, AIContext};

pub(super) fn fixture(count: usize) -> (PhotoAnalysis, image::RgbImage) {
    let proxy = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([x as u8, y as u8, 11]));
    let xy = [
        [128.0, 30.0],
        [118.0, 25.0],
        [138.0, 25.0],
        [110.0, 30.0],
        [146.0, 30.0],
        [90.0, 60.0],
        [166.0, 60.0],
        [70.0, 85.0],
        [186.0, 85.0],
        [65.0, 110.0],
        [191.0, 110.0],
        [105.0, 120.0],
        [151.0, 120.0],
        [105.0, 170.0],
        [151.0, 170.0],
        [110.0, 220.0],
        [156.0, 220.0],
    ];
    let poses: Vec<_> = (0..count)
        .map(|i| PoseInstance {
            person_id: i as u8,
            instance_id: None,
            bbox: [0.0, 0.0, 256.0, 256.0],
            score: 1.0,
            reliability: 1.0,
            face_index: None,
            keypoints: xy.map(|[x, y]| [x, y, 1.0]),
        })
        .collect();
    let materials = poses
        .iter()
        .enumerate()
        .map(|(i, pose)| {
            let inputs =
                prepare_inputs(proxy.as_raw(), 256, 256, pose.bbox, &pose.keypoints).unwrap();
            BodyShapingPersonMaterial {
                pose_index: i,
                source_bbox: pose.bbox,
                proxy_bbox: pose.bbox,
                normal_condition: Some(0),
                base_fields: Some(std::array::from_fn(|code| {
                    BodyShapingFlowField::from_planar_output(
                        &inputs,
                        &[1, 2, 256, 256],
                        &vec![0.0; 2 * 256 * 256],
                        code as i64,
                    )
                    .unwrap()
                })),
                feedback_scopes: vec![],
                local_mask: None,
            }
        })
        .collect();
    (
        PhotoAnalysis {
            context: AIContext {
                poses,
                ..Default::default()
            },
            source_width: 256,
            source_height: 256,
            proxy_width: 256,
            proxy_height: 256,
            person_count: 0,
            face_mask_rgba: None,
            local_tone_bank: None,
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: vec![],
            slot_faces: [-1; 4],
            person_previews: std::array::from_fn(|_| None),
            face_flows: vec![],
            face_smooth_flows: vec![],
            body_slim_flows: vec![],
            body_shaping_materials: materials,
        },
        proxy,
    )
}

pub(super) fn set_field(field: &mut BodyShapingFlowField, dx: f32, ramp: f32) {
    let [scale, _, offset, _, _, _] = field.flow_from_source;
    let inverse = field.source_from_flow[0];
    for y in 0..256 {
        for x in 0..256 {
            let source_x = (x as f32 - offset) / scale;
            field.interleaved_xy[2 * (y * 256 + x)] = (dx + ramp * source_x) / inverse;
            field.interleaved_xy[2 * (y * 256 + x) + 1] = 0.0;
        }
    }
}
pub(super) fn feedback(a: &mut PhotoAnalysis, proxy: &image::RgbImage, dx: f32, ramp: f32) {
    infer_feedback_scopes(
        proxy,
        &a.context.poses,
        &mut a.body_shaping_materials,
        |image, pose, condition| {
            let inputs = prepare_inputs(image.as_raw(), 256, 256, pose.bbox, &pose.keypoints)?;
            let mut field = BodyShapingFlowField::from_planar_output(
                &inputs,
                &[1, 2, 256, 256],
                &vec![0.0; 2 * 256 * 256],
                condition,
            )?;
            set_field(&mut field, dx, ramp);
            Ok(field)
        },
    )
    .unwrap();
}

pub(super) fn synthetic_mesh(phase: f32) -> LocalMesh {
    let side = 12;
    let source: Vec<Point> = (0..side)
        .flat_map(|y| {
            (0..side).map(move |x| {
                [
                    1024.0 * x as f32 / (side - 1) as f32,
                    1536.0 * y as f32 / (side - 1) as f32,
                ]
            })
        })
        .collect();
    let target: Vec<Point> = source
        .iter()
        .map(|&[x, y]| {
            let weight = (x / 1024.0 * std::f32::consts::PI).sin()
                * (y / 1536.0 * std::f32::consts::PI).sin();
            [x + 8.0 * phase * weight, y - 5.0 * phase * weight]
        })
        .collect();
    let mut triangles = Vec::new();
    for y in 0..side - 1 {
        for x in 0..side - 1 {
            let a = y * side + x;
            triangles.extend([[a, a + 1, a + side], [a + 1, a + side + 1, a + side]]);
        }
    }
    let target_bins = TriangleBins::new(&target, &triangles);
    LocalMesh {
        source,
        target,
        triangles,
        target_bins,
    }
}
