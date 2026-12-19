use crate::{
    person_detector::{DetectionSource, PersonBox},
    subject_ranking::{area, covers},
};
use image::GrayImage;

/// Four-connected calibrated Person foreground. Boxes use the caller's image extent.
pub struct Region {
    pub bbox: [f32; 4],
    pub fraction: f32,
    pixels: Vec<usize>,
    stride: usize,
    step: [f32; 2],
}

pub fn regions(mask: &GrayImage, width: f32, height: f32) -> Vec<Region> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let (dx, dy) = (width / w as f32, height / h as f32);
    let mut active: Vec<_> = mask.as_raw().iter().map(|&v| v >= 128).collect();
    let mut result = Vec::new();
    for start in 0..active.len() {
        if !std::mem::take(&mut active[start]) {
            continue;
        }
        let mut pixels = vec![start];
        let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
        let mut i = 0;
        while i < pixels.len() {
            let (x, y) = (pixels[i] % w, pixels[i] / w);
            i += 1;
            l = l.min(x);
            t = t.min(y);
            r = r.max(x + 1);
            b = b.max(y + 1);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < w && ny < h && std::mem::take(&mut active[ny * w + nx]) {
                    pixels.push(ny * w + nx);
                }
            }
        }
        let fraction = pixels.len() as f32 / active.len() as f32;
        if fraction >= 0.0012 {
            result.push(Region {
                bbox: [
                    l as f32 * dx,
                    t as f32 * dy,
                    (r as f32 * dx).min(width),
                    (b as f32 * dy).min(height),
                ],
                fraction,
                pixels,
                stride: w,
                step: [dx, dy],
            });
        }
    }
    result.sort_by(|a, b| b.fraction.total_cmp(&a.fraction));
    result
}

fn intersection(a: [f32; 4], b: [f32; 4]) -> f32 {
    area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

impl Region {
    pub fn owners(&self, people: &[PersonBox]) -> Vec<usize> {
        let [dx, dy] = self.step;
        let mut owners: Vec<_> = (0..people.len())
            .filter(|&i| {
                let bbox = people[i].bbox;
                if area(bbox) <= 0.0 || intersection(bbox, self.bbox) < 0.65 * area(bbox) {
                    return false;
                }
                let [l, t, r, b] = bbox;
                let x = (l / dx).floor() as usize..(r / dx).ceil() as usize;
                let y = (t / dy).floor() as usize..(b / dy).ceil() as usize;
                let n = self
                    .pixels
                    .iter()
                    .filter(|&&p| x.contains(&(p % self.stride)) && y.contains(&(p / self.stride)))
                    .count();
                n as f32 >= 0.35 * (x.len() * y.len()) as f32
            })
            .collect();
        owners.sort_by(|&i, &j| {
            let (a, b) = (&people[i], &people[j]);
            (a.score < 0.5)
                .cmp(&(b.score < 0.5))
                .then_with(|| area(b.bbox).total_cmp(&area(a.bbox)))
        });
        owners
    }

    pub fn garment_bbox(
        &self,
        people: &[PersonBox],
        owners: &[usize],
        faces: &[[f32; 4]],
    ) -> Option<[f32; 4]> {
        let (&first, rest) = owners.split_first()?;
        let body = people[first].bbox;
        let [l, t, r, b] = body;
        let [x, y, u, v] = self.bbox;
        let largest = faces.iter().map(|&f| area(f)).fold(0.0, f32::max);
        let linked: Vec<_> = faces
            .iter()
            .copied()
            .filter(|&f| covers(self.bbox, f))
            .collect();
        if linked
            .iter()
            .any(|&f| !covers(body, f) && area(f) >= 0.25 * largest)
        {
            return None;
        }
        let dominant = self.fraction >= 0.12
            && rest
                .iter()
                .all(|&i| area(body) >= 4.0 * area(people[i].bbox));
        let sleeve = linked.len() == 1
            && covers(body, linked[0])
            && x < l - 0.35 * (r - l)
            && u > r + 0.35 * (r - l)
            && rest.iter().all(|&i| people[i].score < 0.5)
            && people.iter().any(|p| {
                p.source == DetectionSource::Detector
                    && !covers(p.bbox, linked[0])
                    && intersection(p.bbox, body) > 0.0
                    && intersection(p.bbox, self.bbox) > 0.8 * area(p.bbox)
                    && area(p.bbox) < 0.5 * area(body)
            });
        (dominant || sleeve).then_some([l.min(x), t.min(y), r.max(u), b.max(v)])
    }
}
