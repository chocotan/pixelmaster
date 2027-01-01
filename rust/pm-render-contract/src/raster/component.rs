/// Visit each 8-connected component above `threshold` with half-open bounds.
/// Consumes the foreground in place, clearing each visited pixel to zero.
pub fn for_each_component(
    plane: &mut [u8],
    w: usize,
    h: usize,
    threshold: u8,
    mut visit: impl FnMut(&[usize], [usize; 4]),
) {
    assert_eq!(w.checked_mul(h), Some(plane.len()));
    let mut pixels = Vec::new();
    for i in 0..plane.len() {
        if plane[i] <= threshold {
            continue;
        }
        plane[i] = 0;
        pixels.clear();
        pixels.push(i);
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        let mut head = 0;
        while head < pixels.len() {
            let p = pixels[head];
            head += 1;
            let (x, y) = (p % w, p / w);
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for k in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let q = j * w + k;
                    if plane[q] > threshold {
                        plane[q] = 0;
                        pixels.push(q);
                    }
                }
            }
        }
        visit(&pixels, [l, t, r, b]);
    }
}
