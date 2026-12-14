use super::*;

const EDGE: usize = 192;

fn landmarks() -> Vec<[f32; 2]> {
    let mut lm = vec![[96.0, 30.0]; 106];
    for (a, low, b, up, x) in [(35, 33, 39, 40, 56.0), (89, 87, 93, 94, 120.0)] {
        lm[a] = [x - 16.0, 40.0];
        lm[b] = [x + 16.0, 40.0];
        lm[low] = [x, 44.0];
        lm[up] = [x, 36.0];
    }
    lm[72] = [88.0, 36.0];
    lm[80] = [88.0, 70.0];
    lm
}

#[test]
fn under_eye_safety_corridors_stay_continuous_and_exclude_eyes_nose_and_cheeks() {
    let zones = under_eye_zones(&landmarks(), EDGE);
    for gate in [&zones.eyebag_gate, &zones.dark_circle_gate] {
        for x in [56, 120] {
            for y in [30, 36, 40, 44, 70, 90] {
                assert_eq!(gate[y * EDGE + x], 0.0, "brows, eyes, lashes and cheek stay protected");
            }
            assert!(gate[54 * EDGE + x] > 0.99, "both eye interiors stay active");
        }
        for y in 36..70 {
            assert_eq!(gate[y * EDGE + 88], 0.0, "nose bridge stays protected");
        }
    }
    let mut shifted = landmarks();
    for point in &mut shifted { point[1] += 0.001; }
    let shifted = under_eye_zones(&shifted, EDGE);
    for (before, after) in [(&zones.eyebag_gate, &shifted.eyebag_gate),
        (&zones.dark_circle_gate, &shifted.dark_circle_gate), (&zones.wocan, &shifted.wocan)] {
        let max_step = before.iter().zip(after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_step < 0.001, "subpixel feather continuity: {max_step}");
    }
}

#[test]
fn eyebag_and_pretarsal_masks_keep_distinct_existing_semantics() {
    let zones = under_eye_zones(&landmarks(), EDGE);
    for x in [56, 120] {
        let pretarsal = 48 * EDGE + x;
        let bag = 59 * EDGE + x;
        assert_eq!(zones.wocan[pretarsal], 1.0);
        assert!(zones.wocan[bag] < 0.02);
        assert!(zones.eyebag_gate[bag] > 0.95);
        assert!(zones.dark_circle_gate[bag] > 0.95);
    }
}
