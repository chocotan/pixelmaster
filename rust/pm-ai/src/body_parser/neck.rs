//! Owner-local neck visibility and bounded continuation below the face crop.
use super::{BankWriter, FineSemantic, LocalToneSemantic};

/// The face parser has no hand class. Taper only NeckSkin to zero as the owner's
/// mutually exclusive hand and forearm probabilities reach a combined 50%.
/// Missing fine limb channels are zero and leave the mask unchanged.
pub(super) fn neck_visibility(fine: &[u8]) -> u8 {
    use FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
    let arm = [LeftHand, LeftLowArm, RightHand, RightLowArm]
        .into_iter()
        .fold(0u8, |total, part| total.saturating_add(fine[part as usize]));
    255 - arm.saturating_mul(2)
}

/// Extend `NeckSkin` seamlessly below `face_rect` when `FaceParser`'s `1.6x` crop clips the lower
/// neck, using the 4-connected `BodySkin` component anchored at the cut edge (bounded to the
/// anatomical lower-neck / collarbone zone and excluding `Hair`, `Clothes`, and `AllFace`).
pub(super) fn extend_lower_neck_from_body_skin(
    bank: &mut BankWriter,
    width: u32,
    slot: usize,
    slot_rect: [u32; 4],
    face_rect: [u32; 3],
    fine: &[u8],
) {
    let [x0, y0, x1, y1] = slot_rect;
    let y_bot = face_rect[1].saturating_add(face_rect[2]).min(y1);
    if y_bot >= y1 || y_bot <= y0 || face_rect[2] == 0 {
        return;
    }
    let fx0 = face_rect[0].max(x0);
    let fx1 = face_rect[0].saturating_add(face_rect[2]).min(x1);
    if fx1 <= fx0 {
        return;
    }
    let neck_ch = LocalToneSemantic::NeckSkin as usize;
    let body_ch = LocalToneSemantic::BodySkin as usize;
    let hair_ch = LocalToneSemantic::Hair as usize;
    let cloth_ch = LocalToneSemantic::Clothes as usize;
    let face_ch = LocalToneSemantic::AllFace as usize;
    let person_ch = LocalToneSemantic::WholePerson as usize;

    let seed_y0 = y_bot.saturating_sub(2).max(y0);
    let mut seed_xs = Vec::new();
    let (mut seed_min_x, mut seed_max_x) = (u32::MAX, 0u32);
    for x in fx0..fx1 {
        let mut hit = false;
        for y in seed_y0..y_bot {
            if bank.slot_mut((y * width + x) as usize, slot)[neck_ch] >= 64 {
                hit = true;
                break;
            }
        }
        if hit {
            seed_xs.push(x);
            seed_min_x = seed_min_x.min(x);
            seed_max_x = seed_max_x.max(x);
        }
    }
    if seed_xs.is_empty() {
        return;
    }

    let ext_h = ((face_rect[2] as f32 * 0.35).round() as u32).max(4);
    let max_y = y_bot.saturating_add(ext_h).min(y1);
    let pad_x = ((face_rect[2] as f32 * 0.08).round() as u32).max(4);
    let min_x = seed_min_x.saturating_sub(pad_x).max(x0);
    let max_x = seed_max_x.saturating_add(1 + pad_x).min(x1);
    if max_y <= y_bot || max_x <= min_x {
        return;
    }
    let bw = (max_x - min_x) as usize;
    let bh = (max_y - y_bot) as usize;
    let mut visited = vec![false; bw * bh];
    let mut queue = std::collections::VecDeque::new();

    // Stop flood fill at an occluding hand or forearm even though both count
    // as BodySkin. The fine channels use owner-local coordinates.
    let visibility = |x: u32, y: u32| {
        let i = ((y - y0) * (x1 - x0) + x - x0) as usize;
        neck_visibility(&fine[i * FineSemantic::COUNT..])
    };
    let is_eligible = |bank: &mut BankWriter, x: u32, y: u32| -> bool {
        let px = bank.slot_mut((y * width + x) as usize, slot);
        px[body_ch] >= 48
            && px[cloth_ch] < 128
            && px[hair_ch] < 128
            && px[face_ch] < 64
            && visibility(x, y) > 0
    };

    for x in seed_xs {
        if x >= min_x && x < max_x && is_eligible(bank, x, y_bot) {
            let idx = (x - min_x) as usize;
            if !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y_bot));
            }
        }
    }

    let total_h = (max_y - y_bot).max(1) as f32;
    while let Some((x, y)) = queue.pop_front() {
        let dy = (y - y_bot) as f32;
        let taper = if dy <= total_h * 0.80 {
            1.0
        } else {
            (1.0 - (dy - total_h * 0.80) / (total_h * 0.20).max(1.0)).clamp(0.0, 1.0)
        };
        let px = bank.slot_mut((y * width + x) as usize, slot);
        let keep = (1.0 - px[hair_ch] as f32 / 255.0)
            * (1.0 - px[cloth_ch] as f32 / 255.0)
            * (1.0 - px[face_ch] as f32 / 255.0);
        let ext = ((px[body_ch] as f32 * taper * keep).round() as u8).min(px[person_ch]);
        px[neck_ch] = px[neck_ch].max(ext.min(visibility(x, y)));

        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= min_x && nx < max_x && ny >= y_bot && ny < max_y {
                let idx = (ny - y_bot) as usize * bw + (nx - min_x) as usize;
                if !visited[idx] && is_eligible(bank, nx, ny) {
                    visited[idx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
}
