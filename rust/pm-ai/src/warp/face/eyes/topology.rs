//! Reconstruct the fixed eye strips from the correspondence of the lid
//! samples. Mirror the strip traversal when the source contour runs backwards.
type Tri = [u16; 3];

fn fan(dst: &mut Vec<Tri>, count: u16, mirror: bool) {
    for i in 1..=count {
        let next = i % count + 1;
        dst.push(if mirror { [0, next, i] } else { [0, i, next] });
    }
}

// Each edge of the first contour has a corresponding point on the next.
// Fill any intervening edges before advancing on the first contour.
fn strip(dst: &mut Vec<Tri>, path: &[u16], rail: &[u16], ties: &[usize], reverse: bool) {
    let closed = path.len() == ties.len();
    let mut k = if closed { ties[ties.len() - 1] } else { 0 };
    let mut emit = |a, b, c| dst.push(if reverse { [a, c, b] } else { [a, b, c] });
    for (i, &target) in ties.iter().enumerate() {
        let a = path[i];
        while k != target {
            let next = (k + 1) % rail.len();
            emit(a, rail[k], rail[next]);
            k = next;
        }
        emit(a, rail[k], path[(i + 1) % path.len()]);
    }
}

pub(super) fn tilt(right: bool) -> Vec<Tri> {
    let mut tris = Vec::with_capacity(27);
    fan(&mut tris, 8, right);
    strip(
        &mut tris,
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        &[1, 2, 4, 6, 7, 8, 9, 10],
        right,
    );
    tris
}

pub(super) fn movement(right: bool) -> Vec<Tri> {
    let mut tris = Vec::with_capacity(82);
    let upper = std::array::from_fn::<_, 15, _>(|i| i as u16);
    let inner = upper.map(|i| i + 15);
    let lower = upper.map(|i| if i == 0 || i == 14 { i } else { 30 + i });
    let bottom = lower.map(|i| i + 15);
    strip(
        &mut tris,
        &upper,
        &inner,
        if right {
            &[0, 1, 3, 4, 5, 6, 6, 7, 8, 8, 9, 11, 12, 14]
        } else {
            &[0, 2, 3, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 14]
        },
        true,
    );
    strip(
        &mut tris,
        &inner,
        &bottom[1..14],
        if right {
            &[0, 1, 2, 3, 5, 6, 6, 6, 7, 8, 9, 10, 11, 12]
        } else {
            &[0, 1, 2, 3, 4, 5, 5, 5, 6, 7, 9, 10, 11, 12]
        },
        true,
    );
    let mut lower_ties = [0, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 13, 14];
    if right {
        lower_ties[1] = 1;
        lower_ties[12] = 12;
    }
    strip(&mut tris, &lower, &bottom, &lower_ties, false);
    tris
}

pub(super) fn size(right: bool) -> Vec<Tri> {
    let mut tris = Vec::with_capacity(114);
    fan(&mut tris, 15, right);
    if right {
        // The upper right iris has two short chords across the fan.
        for i in [2u16, 6] {
            tris[usize::from(i - 1)] = [0, i + 2, i];
            tris[usize::from(i)] = [i, i + 2, i + 1];
        }
    }
    let iris = std::array::from_fn::<_, 15, _>(|i| i as u16 + 1);
    let lid = std::array::from_fn::<_, 28, _>(|i| i as u16 + 16);
    let shell = lid.map(|i| i + 28);
    let mut arcs = std::array::from_fn::<_, 22, _>(|i| 18 + i as u16 + 3 * (i / 11) as u16);
    let mut ties = [0, 1, 2, 4, 6, 8, 9, 10, 11, 12, 13, 15, 17, 19, 20];
    if right {
        arcs[..11].reverse();
        arcs[11..].reverse();
        ties[8] = 10;
    }
    strip(&mut tris, &iris, &arcs, &ties, right);
    // Three triangles close each pointed end of the aperture.
    for i in [0usize, 14] {
        let at = |offset: usize| lid[(i + offset) % 28];
        tris.push([at(27), at(0), at(1)]);
        if i == 0 {
            tris.push([at(1), at(26), at(27)]);
            tris.push([at(1), at(2), at(26)]);
        } else {
            tris.push([at(27), at(1), at(2)]);
            tris.push([at(26), at(27), at(2)]);
        }
    }
    strip(
        &mut tris,
        &lid,
        &shell,
        if right {
            &[
                1, 2, 3, 3, 4, 5, 6, 8, 9, 10, 11, 11, 12, 13, 15, 16, 16, 17, 18, 18, 20, 22, 24,
                24, 25, 26, 26, 27,
            ]
        } else {
            &[
                1, 2, 2, 3, 4, 4, 6, 8, 9, 10, 11, 12, 12, 13, 15, 16, 16, 17, 18, 19, 20, 23, 24,
                25, 25, 26, 27, 27,
            ]
        },
        false,
    );
    tris
}
