//! Source-space skin material. Geometry and highlights are independent of display tiles.
use anyhow::{ensure, Context, Result};
use pm_ai::{
    analyzer::{analysis_proxy, PhotoAnalysis},
    anatomy::{lm106, lm194},
    Face,
};
use pm_engine::{AdjustParams, DecodedImage};
use pm_render_contract::{
    semantics::{FineSemantic, LocalToneSemantic as S, PERSON_SLOTS},
    SkinPlane, SkinTextureBank, SkinTextureFace,
};
use std::sync::Arc;

const N: usize = 1000;
const AREA: usize = N * N;
const ORGAN_FEATHER: usize = 8;
// Rim at a hand/lens overlap can be ~8 px beyond the parsing core on
// a 250 px face. Include that gap plus one bilinear footprint on either side.
const GLASSES_MARGIN: u32 = (N * 4 / 100) as u32;
// At a thin wire frame the parser can still assign up to 250/255 to skin.
// Reserve a 99% skin core when extending protection outside the lens itself.
const SKIN_CORE: u8 = 253; // ceil(0.99 * 255)
const WEIGHTS: [f32; 4] = [0.04, 0.01, 0.02, 0.14];
const RADII: [usize; 4] = [68, 32, 31, 40];

pub(crate) fn requested(p: &AdjustParams) -> bool {
    p.skin_glow != 0.
        || p.skin_texture != 0.
        || p.skin_clarity != 0.
        || p.skin_texture_overrides.iter().any(Option::is_some)
}

// A slider change within the same cell set only changes the GPU's degrees.
struct Key {
    source: std::sync::Weak<DecodedImage>,
    analysis: std::sync::Weak<PhotoAnalysis>,
    cells: Vec<[bool; 6]>,
}

pub(crate) struct Published {
    key: Key,
    pub(crate) bank: SkinTextureBank,
}

impl crate::Session {
    pub(crate) fn sync_skin_texture(&mut self, p: &AdjustParams) -> Result<()> {
        p.validate_skin_texture()?;
        let engine = self.engine.as_deref().context("renderer unavailable")?;
        if !requested(p) {
            if self.sync.skin_texture.is_some() {
                engine.set_skin_texture_bank(None)?;
                self.sync.skin_texture = None;
            }
            return Ok(());
        }
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("skin texture requires photo analysis")?;
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .context("skin texture requires original pixels")?;
        let count = analysis.context.faces.len();
        ensure!(count <= PERSON_SLOTS, "too many skin texture faces");
        for edit in p.skin_texture_overrides.iter().flatten() {
            ensure!(
                edit.face_id < count as u64,
                "stale skin texture face {}",
                edit.face_id
            );
        }
        if count == 0 {
            // A valid empty analysis may not have created a GPU portrait resource.
            engine.set_skin_texture_bank(None)?;
            self.sync.skin_texture = None;
            return Ok(());
        }
        let global = p.skin_texture_values();
        let legacy_selection =
            p.skin_texture_overrides.iter().all(Option::is_none) && p.active_face >= 0.;
        let cells = (0..count)
            .map(|i| {
                if legacy_selection && i != p.active_face as usize {
                    return [false; 6];
                }
                let v = p
                    .skin_texture_overrides
                    .iter()
                    .flatten()
                    .find(|e| e.face_id == i as u64)
                    .map_or(global, |e| e.resolve(global));
                let d = v.degrees().0;
                [
                    d[0] > 0.,
                    d[1] > 0.,
                    d[2] > 0.,
                    d[3] > 0.,
                    d[4] > 0.01,
                    d[5] > 0.01,
                ]
            })
            .collect();
        let key = Key {
            source: Arc::downgrade(decoded),
            analysis: Arc::downgrade(analysis),
            cells,
        };
        if self.sync.skin_texture.as_ref().is_some_and(|old| {
            old.key.source.ptr_eq(&key.source)
                && old.key.analysis.ptr_eq(&key.analysis)
                && old.key.cells == key.cells
        }) {
            return Ok(());
        }
        let bank = build_skin_texture_bank(analysis, decoded, &key.cells, || self.cancel.check())?;
        self.cancel.check()?;
        engine.set_skin_texture_bank(Some(&bank))?;
        self.sync.skin_texture = Some(Published { key, bank });
        Ok(())
    }
}

fn plane(data: Vec<u8>) -> SkinPlane {
    SkinPlane {
        size: [N as u32; 2],
        data: data.into(),
    }
}

fn build_skin_texture_bank(
    a: &PhotoAnalysis,
    src: &DecodedImage,
    cells: &[[bool; 6]],
    check: impl Fn() -> Result<()>,
) -> Result<SkinTextureBank> {
    let full_extent = [src.width, src.height];
    ensure!(
        full_extent == [a.source_width, a.source_height] && !full_extent.contains(&0),
        "stale skin texture source"
    );
    let mut out = SkinTextureBank {
        revision: 0,
        full_extent,
        faces: Vec::new(),
        global_grid: None,
    };
    let semantics = a.bank();
    ensure!(
        a.local_tone_bank.is_none() || semantics.is_some(),
        "invalid skin texture semantics"
    );
    let slots = a.slot_faces();
    let mut mini = None;
    let [sw, sh] = full_extent.map(|v| v as f32);
    for (i, (f, &[c, ga, gb, matte, plus, minus])) in a.context.faces.iter().zip(cells).enumerate()
    {
        check()?;
        let [x, y, right, bottom] = f.bbox;
        ensure!(
            f.bbox.iter().all(|v| v.is_finite())
                && x >= 0.
                && y >= 0.
                && right <= sw
                && bottom <= sh
                && right > x
                && bottom > y,
            "invalid skin texture ROI for face {i}"
        );
        let (w, h) = (right - x, bottom - y);
        let rect = [x / sw, y / sh, right / sw - x / sw, bottom / sh - y / sh];
        let pose = face_pose(f)?;
        let mesh_variant = if pose[1] < -0.6 {
            2
        } else if pose[1] > 0.6 {
            3
        } else {
            0
        };
        let mut face = SkinTextureFace {
            face_id: i as u64,
            rect,
            ratio: w.max(h) / sw.max(sh),
            pose,
            mesh_variant,
            grid: None,
            parsing: None,
            protection: SkinPlane {
                size: [1, 1],
                data: Arc::from([0u8]),
            },
            mask: None,
            highlights: Default::default(),
        };
        if !cells[i].contains(&true) {
            out.faces.push(face);
            continue;
        }
        let owner = slots.iter().position(|&v| v == i as i32);
        ensure!(
            slots.iter().filter(|&&v| v == i as i32).count() <= 1,
            "duplicate semantic owner for face {i}"
        );
        let Some((bank, slot)) = semantics.zip(owner).filter(|(b, s)| *s < b.slots()) else {
            // Without any owner segmentation the hard background/hair gate cannot be proven.
            eprintln!("[pm-sdk] skin texture face {i}: missing protection semantics");
            out.faces.push(face);
            continue;
        };
        let Some(mut regions) = Regions::new(f)? else {
            eprintln!("[pm-sdk] skin texture face {i}: missing contours");
            out.faces.push(face);
            continue;
        };
        let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
        ensure!(
            pw > 0
                && ph > 0
                && a.hat_mask
                    .as_ref()
                    .is_none_or(|m| pw.checked_mul(ph) == Some(m.len())),
            "invalid skin texture proxy"
        );
        let mut allowed = vec![0; AREA];
        let mut has_uncovered_support = false;
        let mut parse = vec![0; AREA];
        let mut grid = c.then(|| vec![0; AREA]);
        let mut material = plus.then(|| vec![0; AREA]);
        let fine = a.fine_masks[slot].as_deref();
        let mut glasses = None;
        let support = (c || plus).then(|| feather(&regions.outline, 18));
        let organ = (c || plus).then(|| feather(&regions.holes, ORGAN_FEATHER));
        let address = |u: usize, start: f32, len: f32, dim: usize| {
            (((start + (u as f32 + 0.5) / N as f32 * len) * dim as f32) as usize).min(dim - 1)
        };
        let xs: Vec<_> = (0..N).map(|u| address(u, rect[0], rect[2], pw)).collect();
        for v in 0..N {
            let y = address(v, rect[1], rect[3], ph);
            let row = y * pw;
            for (u, &col) in xs.iter().enumerate() {
                let k = v * N + u;
                if regions.outline[k] == 0 || regions.holes[k] != 0 {
                    continue;
                }
                let p = row + col;
                let s = bank.slot(p, slot);
                if fine.is_some_and(|m| {
                    m.sample(col as u32, y as u32, FineSemantic::EyeGlasses) >= 128
                }) {
                    let mask =
                        glasses.get_or_insert_with(|| image::GrayImage::new(N as u32, N as u32));
                    mask[(u as u32, v as u32)] = image::Luma([255]);
                    regions.eyes[k] = 255;
                    continue;
                }
                if s[S::Eyes as usize] >= 128 {
                    regions.eyes[k] = 255;
                    continue;
                }
                let skin = s[S::FaceSkin as usize];
                let head = s[S::AllFace as usize];
                if skin.max(head) < 128
                    || bank.background(p) >= 128
                    || a.hat_mask.as_ref().is_some_and(|m| m[p] >= 128)
                {
                    continue;
                }
                if [
                    S::Hair,
                    S::Clothes,
                    S::Brows,
                    S::Lips,
                    S::Teeth,
                    S::Mouth,
                    S::OralCavity,
                    S::EyeWhite,
                    S::Iris,
                ]
                .iter()
                .any(|&ch| s[ch as usize] >= 128)
                {
                    continue;
                }
                let mut on_other_clothes = false;
                if (0..bank.slots()).any(|other| {
                    if other == slot {
                        return false;
                    }
                    let t = bank.slot(p, other);
                    on_other_clothes |= t[S::Clothes as usize] >= 128;
                    t[S::AllFace as usize].max(t[S::FaceSkin as usize]) >= 128
                }) {
                    continue;
                }
                has_uncovered_support |= !on_other_clothes;
                allowed[k] = 255;
                parse[k] = skin;
                let (Some(support), Some(organ)) = (&support, &organ) else {
                    continue;
                };
                let edge = support[k].min(255 - organ[k]);
                if let Some(g) = &mut grid {
                    g[k] = edge.min(skin);
                }
                if let Some(m) = &mut material {
                    m[k] = regions.pore_mask(u, v, mesh_variant, edge);
                }
            }
        }
        // Another owner's costume can trigger a face detection. Reject only a
        // fully covered candidate: partial garment overlap occurs on real faces.
        if !has_uncovered_support && allowed.contains(&255) {
            out.faces.push(face);
            continue;
        }
        // The aperture and spectacle mask can end on the dark lash or rim.
        // Protect the full organ feather footprint without shrinking the
        // independent histogram support used to select skin highlights.
        for (permit, edge) in allowed
            .iter_mut()
            .zip(feather(&regions.eyes, ORGAN_FEATHER))
        {
            if edge != 0 {
                *permit = 0;
            }
        }
        if let Some(glasses) = glasses {
            let rim = pm_ai::inpaint::dilate_disk_mask(&glasses, GLASSES_MARGIN);
            // Keep fully classified cheek skin outside the narrow rim. Only
            // uncertain pixels need the larger allowance for hand occlusion.
            for ((permit, &coverage), &skin) in allowed.iter_mut().zip(rim.as_raw()).zip(&parse) {
                if coverage != 0 && skin < SKIN_CORE {
                    *permit = 0;
                }
            }
        }
        face.grid = grid.map(plane);
        face.protection = plane(allowed);
        face.mask = material.map(plane);
        let gloss_ok = w > 5. && h > 5.;
        let needs = [ga && gloss_ok, gb && gloss_ok, matte && gloss_ok, minus];
        if (ga || gb || matte) && !gloss_ok {
            eprintln!("[pm-sdk] skin texture face {i}: gloss ROI too small");
        }
        if needs.contains(&true) && parse.iter().any(|&v| v > 0) {
            if mini.is_none() {
                // The decoder has already applied orientation. This is the same display RGB8
                // producer as analysis, never a graded or retouched preview.
                let image = analysis_proxy(src)?;
                ensure!(
                    image.dimensions() == (a.proxy_width, a.proxy_height),
                    "stale skin texture proxy"
                );
                mini = Some(image);
            }
            if let Some(tone) = resize_tone(mini.as_ref().unwrap(), f.bbox, sw) {
                face.highlights = highlight_masks(&tone, &regions, needs, &check)?;
            } else {
                eprintln!(
                    "[pm-sdk] skin texture face {i}: empty or invalid mini crop for {needs:?}"
                );
            }
        }
        if ga || gb || matte || minus || plus {
            face.parsing = Some(plane(parse));
        }
        out.faces.push(face);
    }
    // Revision identifies the actual immutable publication, including geometry and mini input.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    out.revision = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    out.validate().map_err(anyhow::Error::msg)?;
    Ok(out)
}

fn face_pose(f: &Face) -> Result<[f32; 3]> {
    if let Some(deg) = f.pose_euler {
        ensure!(
            deg.iter().all(|a| a.is_finite()),
            "nonfinite skin texture pose"
        );
        return Ok(deg.map(f32::to_radians));
    }
    let [left, right, nose, _, _] = f.kps;
    ensure!(
        f.kps.iter().flatten().all(|a| a.is_finite()),
        "nonfinite skin texture keypoint"
    );
    let dx = right[0] - left[0];
    let dy = right[1] - left[1];
    let span = dx.hypot(dy);
    if span < 1. {
        // No camera pose can be recovered from coincident eye centres.
        eprintln!("[pm-sdk] skin texture: degenerate pose anchors");
        return Ok([0.; 3]);
    }
    let roll = dy.atan2(dx);
    let x = nose[0] - (left[0] + right[0]) * 0.5;
    let y = nose[1] - (left[1] + right[1]) * 0.5;
    let yaw = ((x * dx + y * dy) / (span * span) * 2.)
        .clamp(-1., 1.)
        .asin();
    let pitch = ((y * dx - x * dy) / (span * span) - 0.5).atan();
    Ok([pitch, yaw, roll])
}

type Point = [i32; 2];
struct Regions {
    stats: Vec<u8>,
    outline: Vec<u8>,
    holes: Vec<u8>,
    eyes: Vec<u8>,
    nostrils: [Point; 2],
}
impl Regions {
    fn new(face: &Face) -> Result<Option<Self>> {
        let [x, y, x1, y1] = face.bbox;
        let map = |p: &[f32; 2]| {
            [
                ((p[0] - x) * (N as f32 / (x1 - x))) as i32,
                ((p[1] - y) * (N as f32 / (y1 - y))) as i32,
            ]
        };
        let (jaw, outer, organs, nostrils) = if let Some(lm) = &face.landmarks_194 {
            ensure!(
                lm.len() == lm194::TOTAL && lm.iter().flatten().all(|v| v.is_finite()),
                "invalid cranial geometry"
            );
            let jaw: Vec<_> = lm[lm194::JAW].iter().map(map).collect();
            let mut outer = jaw.clone();
            outer.extend(lm[lm194::FOREHEAD_ARCH].iter().map(map));
            let organs = [
                lm194::LEFT_BROW,
                lm194::RIGHT_BROW,
                lm194::LEFT_EYE,
                lm194::RIGHT_EYE,
                lm194::MOUTH_OUTER,
            ]
            .map(|r| lm[r].iter().map(map).collect::<Vec<_>>());
            (
                jaw,
                outer,
                organs,
                [
                    map(&lm[lm194::NOSE_LEFT_NOSTRIL_CENTER]),
                    map(&lm[lm194::NOSE_RIGHT_NOSTRIL_CENTER]),
                ],
            )
        } else if face.landmarks.len() == lm106::COUNT {
            let lm = &face.landmarks;
            ensure!(
                lm.iter().flatten().all(|v| v.is_finite()),
                "invalid face geometry"
            );
            let jaw = lm106::JAW_33.map(|i| map(&lm[i])).to_vec();
            let mut outer = jaw.clone();
            let organs = [
                lm106::LEFT_BROW,
                lm106::RIGHT_BROW,
                lm106::LEFT_EYE,
                lm106::RIGHT_EYE,
                lm106::MOUTH,
            ]
            .map(|r| hull(lm[r].iter().map(map).collect()));
            // The ordinary model stops at the temples. Close the upper contour with a
            // temple-relative arch; it is clipped again by the owner's segmentation.
            for i in 1..24 {
                let t = i as f32 / 24.;
                let b = (std::f32::consts::PI * t).sin();
                outer.push(std::array::from_fn(|axis| {
                    (jaw[32][axis] as f32 * (1. - t)
                        + jaw[0][axis] as f32 * t
                        + (0.5 * (jaw[32][axis] as f32 + jaw[0][axis] as f32)
                            - jaw[16][axis] as f32)
                            * 0.72
                            * b) as i32
                }));
            }
            (
                jaw,
                outer,
                organs,
                [
                    map(&lm[lm106::NOSE_LEFT_NOSTRIL]),
                    map(&lm[lm106::NOSE_RIGHT_NOSTRIL]),
                ],
            )
        } else {
            return Ok(None);
        };
        ensure!(
            outer
                .iter()
                .chain(organs.iter().flatten())
                .flatten()
                .all(|v| v.unsigned_abs() < 32000),
            "outlying skin texture landmarks"
        );
        let mut stats = vec![0; AREA];
        let mut outline = vec![0; AREA];
        let mut eyes = vec![0; AREA];
        fill(&mut stats, &jaw);
        fill(&mut outline, &outer);
        let [left_brow, right_brow, left_eye, right_eye, mouth] = organs;
        fill(&mut eyes, &left_eye);
        fill(&mut eyes, &right_eye);
        let mut holes = eyes.clone();
        for shape in [left_brow, right_brow, mouth] {
            fill(&mut holes, &shape);
        }
        Ok(Some(Self {
            stats,
            outline,
            holes,
            eyes,
            nostrils,
        }))
    }

    fn pore_mask(&self, u: usize, v: usize, variant: u32, edge: u8) -> u8 {
        let side = match variant {
            2 => -1.,
            3 => 1.,
            _ => 0.,
        };
        let x = (u as f32 + 0.5) / N as f32 - 0.5;
        let y = (v as f32 + 0.5) / N as f32;
        let mut weight = (1. - 0.65 * side * x).min(1.) * (1. - 0.22 * (2. * y - 1.).powi(2));
        for [nx, ny] in self.nostrils {
            let d = ((u as f32 - nx as f32) / 30.).hypot((v as f32 - ny as f32) / 18.);
            weight *= (d - 0.7).clamp(0., 1.);
        }
        (weight * edge as f32).round() as u8
    }
}

fn hull(mut pts: Vec<Point>) -> Vec<Point> {
    pts.sort_unstable();
    let mut polygon: Vec<Point> = Vec::new();
    for _ in 0..2 {
        let start = polygon.len();
        for &p in &pts {
            while polygon.len() >= start + 2 {
                let a = polygon[polygon.len() - 2];
                let b = polygon[polygon.len() - 1];
                let dx = |q: Point| q[0] as f64 - a[0] as f64;
                let dy = |q: Point| q[1] as f64 - a[1] as f64;
                if dx(b) * dy(p) > dy(b) * dx(p) {
                    break;
                }
                polygon.pop();
            }
            polygon.push(p);
        }
        polygon.pop();
        pts.reverse();
    }
    polygon
}

// Even/odd scanlines, half-open in Y. Include the 8-connected boundary separately.
fn fill(dst: &mut [u8], poly: &[Point]) {
    let mut rows = vec![Vec::new(); N];
    for (&[mut x, mut y], &[x1, y1]) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        for row in y.min(y1).max(0)..y.max(y1).min(N as i32) {
            rows[row as usize]
                .push(x as f64 + (x1 - x) as f64 * (row - y) as f64 / (y1 - y) as f64);
        }
        let dx = (x1 - x).abs();
        let dy = -(y1 - y).abs();
        let mut err = dx + dy;
        loop {
            if (x as usize) < N && (y as usize) < N {
                dst[y as usize * N + x as usize] = 255;
            }
            if x == x1 && y == y1 {
                break;
            }
            let e = err * 2;
            if e >= dy {
                err += dy;
                x += (x1 - x).signum();
            }
            if e <= dx {
                err += dx;
                y += (y1 - y).signum();
            }
        }
    }
    for (y, row) in rows.iter_mut().enumerate() {
        row.sort_unstable_by(f64::total_cmp);
        for pair in row.chunks_exact(2) {
            let l = pair[0].ceil() as usize;
            let r = ((pair[1].floor() + 1.) as usize).min(N);
            if l < r {
                dst[y * N + l..y * N + r].fill(255);
            }
        }
    }
}

fn tone_u8(i: u8) -> u8 {
    let i = i as f32;
    let z = i / 255.;
    if i < 128. {
        ((255. - 2. * i) * (z * z) + i * i / 128.) as u8
    } else {
        ((2. * i - 255.) * z.sqrt() + (255. - i) * i / 128.) as u8
    }
}

fn resize_tone(
    img: &image::RgbImage,
    [x, y, right, bottom]: [f32; 4],
    source_width: f32,
) -> Option<Vec<u8>> {
    let scale = img.width() as f32 / source_width;
    let [x, y, r, b] = [x, y, right, bottom].map(|v| (v * scale) as u32);
    if r <= x || b <= y || r > img.width() || b > img.height() {
        return None;
    }
    let w = (r - x) as usize;
    let h = (b - y) as usize;
    let mut gray = Vec::with_capacity(w * h);
    for row in y..b {
        for col in x..r {
            let [r, g, b] = img.get_pixel(col, row).0.map(u32::from);
            gray.push((9798 * r + 19235 * g + 3735 * b + 16384) >> 15);
        }
    }
    let axis = |size: usize| {
        (0..N)
            .map(|i| {
                let f = ((i as f64 + 0.5) * size as f64 / N as f64 - 0.5) as f32;
                let a = f.floor() as i32;
                let t = ((f - a as f32) * 2048.).round_ties_even() as u32;
                (a.max(0) as usize, ((a + 1) as usize).min(size - 1), t)
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(w);
    let lut: [u8; 256] = std::array::from_fn(|i| tone_u8(i as u8));
    let mut tone = Vec::with_capacity(AREA);
    for (y0, y1, ty) in axis(h) {
        for &(x0, x1, tx) in &xs {
            let sample = |j: usize| (gray[j * w + x0] * (2048 - tx) + gray[j * w + x1] * tx) >> 4;
            let value = (((sample(y0) * (2048 - ty)) >> 16) + ((sample(y1) * ty) >> 16) + 2) >> 2;
            tone.push(lut[value as usize]);
        }
    }
    Some(tone)
}

fn highlight_masks(
    tone: &[u8],
    regions: &Regions,
    needs: [bool; 4],
    check: &impl Fn() -> Result<()>,
) -> Result<[Option<SkinPlane>; 4]> {
    let mut hist = [0u32; 256];
    for (k, &z) in tone.iter().enumerate() {
        if regions.stats[k] != 0 && regions.holes[k] == 0 {
            hist[z as usize] += 1;
        }
    }
    let mut masks: [Option<SkinPlane>; 4] = Default::default();
    for i in 0..4 {
        if !needs[i] {
            continue;
        }
        check()?;
        let q = (AREA as f32 * WEIGHTS[i]) as u32;
        let mut total = 0;
        let cutoff = (0..256)
            .rev()
            .find(|&z| {
                total += hist[z];
                total >= q
            })
            .unwrap_or(255) as u8;
        let binary = tone
            .iter()
            .zip(&regions.outline)
            .map(|(&v, &mask)| if v >= cutoff { mask } else { 0 })
            .collect::<Vec<_>>();
        masks[i] = Some(plane(feather(&binary, RADII[i])));
    }
    Ok(masks)
}

fn feather(data: &[u8], radius: usize) -> Vec<u8> {
    let horizontal = triangle_axis(data, radius, 1);
    triangle_axis(&horizontal, radius, N)
}

// Running adjacent box sums give the exact triangle difference. Clamp each tap at
// the edge, and truncate to a byte between axes, not after both divisions.
fn triangle_axis(data: &[u8], radius: usize, stride: usize) -> Vec<u8> {
    let r = radius.min(((N >> 1) - 1) >> 1);
    let div = ((r + 1) * (r + 1)) as u32;
    let mut out = vec![0; AREA];
    for line in 0..N {
        let base = line * (if stride == 1 { N } else { 1 });
        let sample = |i: usize| data[base + i.min(N - 1) * stride] as u32;
        let mut left = sample(0) * (r + 1) as u32;
        let mut total = left * (r + 2) as u32 / 2;
        let mut right = 0;
        for j in 1..=r + 1 {
            right += sample(j);
            total += sample(j) * (r + 1 - j) as u32;
        }
        for i in 0..N {
            out[base + i * stride] = (total / div) as u8;
            total = total + right - left;
            left = left + sample(i + 1) - sample(i.saturating_sub(r));
            right = right + sample(i + r + 2) - sample(i + 1);
        }
    }
    out
}
