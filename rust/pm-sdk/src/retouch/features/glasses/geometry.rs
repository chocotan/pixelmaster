//! LM142 face classifier and independently fitted LM53 eye band.
use super::super::affine::{self, bounds, inverse, nearest_valid, warp_rgb, with_halo, Affine};
use anyhow::{ensure, Result};

pub(super) const WIDTH: usize = 768;
const HEIGHT: usize = 384;
const GATE: usize = 256;

fn landmarks(points: &[[f32; 2]], full: (u32, u32)) -> Option<&[[f32; 2]]> {
    let points = points.get(..142)?;
    let pixels = (full.0 as usize).checked_mul(full.1 as usize)?;
    (pixels > 0
        && pixels <= isize::MAX as usize / 3
        && points.iter().flatten().all(|v| v.is_finite()))
    .then_some(points)
}

// Restore handedness before fitting the similarity. Its rotation handles all
// quarter turns, including a double flip. Include the reflection in both warps.
fn fit(
    points: &[[f32; 2]],
    target: &[[f32; 2]],
    origin: [u32; 2],
    mirrored: bool,
) -> Option<Affine> {
    let [ox, oy] = origin.map(f64::from);
    let sign = if mirrored { -1. } else { 1. };
    let pairs = points.iter().zip(target).map(|(&[x, y], &[u, v])| {
        (
            f64::from(x) - ox,
            (f64::from(y) - oy) * sign,
            f64::from(u),
            f64::from(v),
        )
    });
    let n = target.len() as f64;
    let (mut sx, mut sy, mut dx, mut dy) = (0., 0., 0., 0.);
    for (x, y, u, v) in pairs.clone() {
        sx += x;
        sy += y;
        dx += u;
        dy += v;
    }
    let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut var, mut dot, mut cross) = (0., 0., 0.);
    for (x, y, u, v) in pairs {
        let (x, y, u, v) = (x - sx, y - sy, u - dx, v - dy);
        var += x * x + y * y;
        dot += x * u + y * v;
        cross += x * v - y * u;
    }
    if var < n * 1e-12 {
        return None;
    }
    let (a, b) = (dot / var, cross / var);
    let det = a * a + b * b;
    if !det.is_finite() || det <= 1e-12 {
        return None;
    }
    Some([
        a,
        -b * sign,
        dx - (a * sx - b * sy),
        b,
        a * sign,
        dy - (b * sx + a * sy),
    ])
}

fn crop(rect: [u32; 4], fetch: &mut impl FnMut([u32; 4]) -> Result<Vec<u8>>) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let src = fetch(rect)?;
    ensure!(
        src.len() == (r - l) as usize * (b - t) as usize * 3,
        "Invalid glasses RGB8 crop"
    );
    Ok(src)
}

pub(super) fn gate(
    points: &[[f32; 2]],
    full: (u32, u32),
    mirrored: bool,
    fetch: &mut impl FnMut([u32; 4]) -> Result<Vec<u8>>,
) -> Result<Option<Vec<u8>>> {
    let Some(to_gate) =
        landmarks(points, full).and_then(|p| fit(p, &TPL_GATE_142, [0, 0], mirrored))
    else {
        return Ok(None);
    };
    let to_frame = inverse(to_gate);
    let limit = [full.0, full.1];
    let Some(rect) = bounds(to_frame, [0., 0., GATE as f64, GATE as f64], limit) else {
        return Ok(None);
    };
    // Only trim the fetch, not the full-frame interpolation grid.
    let rect = with_halo(rect, limit);
    let src = crop(rect, fetch)?;
    Ok(Some(warp_rgb(&src, rect, to_frame, GATE, GATE)))
}

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    to_band: Affine,
}

impl Geometry {
    pub(super) fn new(points: &[[f32; 2]], full: (u32, u32), mirrored: bool) -> Option<Self> {
        let points = &landmarks(points, full)?[..53];
        let to_frame = inverse(fit(points, &TPL_BAND_53, [0, 0], mirrored)?);
        let rect = bounds(
            to_frame,
            [0., 0., WIDTH as f64, HEIGHT as f64],
            [full.0, full.1],
        )?;
        let [l, t, r, b] = rect;
        if r - l <= 8 || b - t <= 8 {
            return None;
        }
        let to_band = fit(points, &TPL_BAND_53, [l, t], mirrored)?;
        Some(Self { rect, to_band })
    }

    pub(super) fn band(
        &self,
        fetch: &mut impl FnMut([u32; 4]) -> Result<Vec<u8>>,
    ) -> Result<(Vec<u8>, Vec<bool>)> {
        let src = crop(self.rect, fetch)?;
        let [l, t, r, b] = self.rect;
        let (w, h) = (r - l, b - t);
        let to_crop = inverse(self.to_band);
        let rgb = warp_rgb(&src, [0, 0, w, h], to_crop, WIDTH, HEIGHT);
        let valid = nearest_valid(to_crop, w, h, WIDTH, HEIGHT);
        Ok((rgb, valid))
    }

    // A partial bilinear footprint may mix a zero border into the back-warped
    // source. It must never replace the original high-frequency component.
    pub(super) fn interior(&self, x: f64, y: f64) -> bool {
        let [l, t, r, b] = self.rect;
        let (u, v) = affine::apply(self.to_band, x - f64::from(l), y - f64::from(t));
        (0.0..(WIDTH - 1) as f64).contains(&u)
            && (0.0..(HEIGHT - 1) as f64).contains(&v)
            && (f64::from(l) + 1.0..f64::from(r) - 2.0).contains(&x)
            && (f64::from(t) + 1.0..f64::from(b) - 2.0).contains(&y)
    }

    pub(super) fn sample_delta(&self, delta: &[f32], x: f64, y: f64) -> [f32; 3] {
        affine::sample_delta(
            delta,
            WIDTH,
            HEIGHT,
            self.to_band,
            x - f64::from(self.rect[0]),
            y - f64::from(self.rect[1]),
        )
    }
}

// (142, 2) raw f32 SHA-256: 448b466bb043b357…
const TPL_GATE_142: [[f32; 2]; 142] = [
    [67.02532, 92.52803],
    [77.504135, 84.595825],
    [89.9432, 84.745964],
    [102.03826, 87.99563],
    [113.185715, 92.795746],
    [110.95767, 99.578354],
    [100.23254, 95.989365],
    [88.91329, 92.95204],
    [77.56166, 91.804405],
    [191.32924, 95.02249],
    [181.6186, 86.23865],
    [169.24094, 85.39235],
    [156.95155, 88.05203],
    [145.6456, 92.68703],
    [147.58755, 99.426994],
    [158.35493, 96.00738],
    [169.73885, 93.353424],
    [181.0174, 93.03505],
    [79.23162, 110.361115],
    [86.39722, 107.02194],
    [95.07656, 106.65758],
    [103.38185, 109.52459],
    [109.32741, 115.64255],
    [101.32259, 116.194786],
    [93.04315, 116.51162],
    [85.328255, 114.42833],
    [93.991806, 111.19551],
    [87.27913, 110.25447],
    [89.26534, 105.57002],
    [94.059555, 103.68959],
    [98.88686, 105.70586],
    [100.85203, 110.51567],
    [98.78801, 115.19781],
    [93.92849, 117.07833],
    [89.18007, 115.00458],
    [94.05117, 110.37435],
    [179.30255, 112.07711],
    [172.00932, 109.155266],
    [163.51945, 108.673996],
    [155.35593, 110.980194],
    [149.16605, 116.212585],
    [157.0678, 116.76158],
    [165.12137, 117.19029],
    [172.87277, 115.527405],
    [164.64856, 112.36572],
    [170.84187, 111.73757],
    [169.07802, 106.90082],
    [164.35637, 104.718895],
    [159.45139, 106.54663],
    [157.2754, 111.31897],
    [159.05664, 116.10075],
    [163.79655, 118.170044],
    [168.65746, 116.38725],
    [164.03995, 111.53338],
    [129.33566, 110.1875],
    [128.76692, 125.39424],
    [128.18558, 140.46307],
    [127.5646, 155.30414],
    [127.101746, 167.21393],
    [118.158104, 113.75035],
    [116.870056, 124.84143],
    [115.582016, 135.93253],
    [114.29397, 147.02362],
    [108.56079, 157.25873],
    [113.15564, 163.90894],
    [117.894646, 162.35355],
    [140.0927, 114.26888],
    [140.46248, 125.53604],
    [140.83228, 136.80319],
    [141.20206, 148.07036],
    [146.14868, 158.78506],
    [141.18147, 165.01396],
    [136.69772, 163.05176],
    [101.67843, 186.18681],
    [105.324455, 183.67258],
    [109.68126, 181.59172],
    [114.46608, 179.83408],
    [119.77466, 178.76172],
    [126.51683, 180.65617],
    [133.3945, 179.36377],
    [138.32953, 180.94003],
    [142.61209, 183.22058],
    [146.46301, 185.79947],
    [149.59512, 188.70586],
    [146.94867, 193.0998],
    [144.3022, 197.49374],
    [140.37953, 200.84207],
    [136.45685, 204.1904],
    [130.8005, 205.26666],
    [125.144135, 206.34294],
    [119.48735, 204.73657],
    [113.83057, 203.13022],
    [110.092255, 199.37999],
    [106.35394, 195.62976],
    [104.01619, 190.9083],
    [105.7621, 186.84001],
    [112.27123, 186.88217],
    [119.42, 187.45212],
    [126.147964, 188.40771],
    [132.87532, 188.12354],
    [139.44283, 188.35222],
    [145.54079, 188.98438],
    [139.46227, 190.86487],
    [132.80588, 192.30026],
    [125.782715, 193.00705],
    [118.63153, 191.64926],
    [111.79828, 189.51483],
    [125.007835, 214.7919],
    [124.871544, 223.24083],
    [60.481598, 103.62539],
    [59.846687, 113.38551],
    [59.66458, 123.14361],
    [60.19972, 132.89125],
    [61.49044, 142.59808],
    [63.36978, 152.10878],
    [65.50197, 161.48584],
    [67.99112, 170.85287],
    [71.29974, 180.06113],
    [75.52702, 188.77916],
    [80.50112, 197.10251],
    [86.11873, 205.04912],
    [92.2769, 212.55626],
    [98.87422, 219.70691],
    [106.17325, 225.89195],
    [114.902756, 230.1367],
    [124.735245, 231.68979],
    [134.6277, 230.47952],
    [143.5423, 226.65283],
    [151.174, 220.93097],
    [158.22023, 214.27292],
    [164.93237, 207.2111],
    [171.03496, 199.60661],
    [176.47122, 191.51958],
    [181.1053, 182.94342],
    [184.7173, 173.77245],
    [187.62177, 164.42336],
    [190.27931, 155.03383],
    [192.83476, 145.57504],
    [194.86595, 135.90634],
    [196.21176, 126.10372],
    [196.79272, 116.192245],
    [197.03922, 106.31369],
];

// (53, 2) raw f32 SHA-256: 98955e288a62fb1d…
const TPL_BAND_53: [[f32; 2]; 53] = [
    [153.60002, 117.17447],
    [192.44543, 87.76941],
    [238.55759, 88.32602],
    [283.39453, 100.37265],
    [324.7186, 118.1669],
    [316.45917, 143.3103],
    [276.70062, 130.00577],
    [234.73969, 118.74628],
    [192.65869, 114.49194],
    [614.4, 126.42154],
    [578.4024, 93.85947],
    [532.5178, 90.72217],
    [486.9605, 100.58176],
    [445.04883, 117.763855],
    [452.24774, 142.74924],
    [492.1629, 130.07257],
    [534.3635, 120.23425],
    [576.1736, 119.053986],
    [198.8493, 183.2825],
    [225.41248, 170.90405],
    [257.5872, 169.55331],
    [288.37524, 180.18146],
    [310.4157, 202.861],
    [280.74152, 204.90817],
    [250.04926, 206.08267],
    [221.4498, 198.35983],
    [253.56595, 186.37564],
    [228.68176, 182.88715],
    [236.04474, 165.5217],
    [253.81711, 158.55084],
    [271.71216, 166.02524],
    [278.99713, 183.85544],
    [271.34567, 201.21231],
    [253.33124, 208.1835],
    [235.72864, 200.49603],
    [253.78601, 183.33157],
    [569.81665, 189.64377],
    [542.78033, 178.81235],
    [511.30798, 177.02826],
    [481.0454, 185.57745],
    [458.0993, 204.97415],
    [487.39142, 207.00931],
    [517.24634, 208.59854],
    [545.98114, 202.43417],
    [515.4936, 190.71368],
    [538.4526, 188.38507],
    [531.9138, 170.45502],
    [514.41046, 162.36655],
    [496.22748, 169.14203],
    [488.161, 186.83331],
    [494.76416, 204.55957],
    [512.3352, 212.23056],
    [530.3548, 205.62164],
];
