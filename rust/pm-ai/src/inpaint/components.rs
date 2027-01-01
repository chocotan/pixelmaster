//! Prepare the protected erase mask and label its connected regions in scan order.
use crate::geometry::edt_sq_2d;
use image::GrayImage;

/// Resolution-normalized dilation radius with SAM 2 coarse-grid floor.
pub fn normalize_dilate_px(dilate_px: u32, img_w: u32, img_h: u32, from_sam2: bool) -> u32 {
    if dilate_px == 0 {
        return 0;
    }
    let min_dim = img_w.min(img_h).max(1) as f32;
    let scaled = ((dilate_px as f32) * (min_dim / 1024.0)).round() as u32;
    let floor = if from_sam2 {
        (img_w.max(img_h) + 255) / 256 + 4
    } else {
        1
    };
    scaled.max(floor)
}

/// True circular Euclidean disk dilation on a binary mask (zero box-corner artifacts).
pub fn dilate_disk_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    if radius == 0 {
        return mask.clone();
    }
    let (w, h) = mask.dimensions();
    let dist_sq = edt_sq_2d(mask);
    let r2 = (radius as f32) * (radius as f32) + 1e-3;
    let mut out = GrayImage::new(w, h);
    let wu = w as usize;
    for y in 0..h as usize {
        for x in 0..wu {
            if dist_sq[y * wu + x] <= r2 {
                out.put_pixel(x as u32, y as u32, image::Luma([255]));
            }
        }
    }
    out
}

/// Backward-compatible alias backed by true Euclidean disk dilation.
pub fn dilate_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    dilate_disk_mask(mask, radius)
}

pub(super) fn inpaint_mask(
    full_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    dilate_px: u32,
    from_sam2: bool,
) -> (GrayImage, Option<(f64, f64)>) {
    let (fw, fh) = full_mask.dimensions();
    let eff_dilate = normalize_dilate_px(dilate_px, fw, fh, from_sam2);
    let mut work_mask = if eff_dilate > 0 {
        dilate_disk_mask(full_mask, eff_dilate)
    } else {
        full_mask.clone()
    };

    // Keep exact non-dilated hero prior (no blind +2px outward dilation locking touching clutter).
    // Compute hero centroid once for background-biased 1:1 ROI framing.
    let mut hero_cx = 0.0_f64;
    let mut hero_cy = 0.0_f64;
    let mut hero_cnt = 0.0_f64;
    if let Some(pm) = protect_mask {
        for y in 0..fh {
            for x in 0..fw {
                if pm.get_pixel(x, y)[0] > 127 {
                    work_mask.put_pixel(x, y, image::Luma([0]));
                    hero_cx += f64::from(x);
                    hero_cy += f64::from(y);
                    hero_cnt += 1.0;
                }
            }
        }
    }
    let hero_centroid = (hero_cnt > 0.0).then(|| (hero_cx / hero_cnt, hero_cy / hero_cnt));

    (work_mask, hero_centroid)
}

pub(super) struct ComponentLabelGrid {
    stride: u32,
    gw: u32,
    gh: u32,
    labels: Vec<u32>,
}

impl ComponentLabelGrid {
    pub(super) fn label_at(&self, x: u32, y: u32) -> u32 {
        let gx = (x / self.stride).min(self.gw.saturating_sub(1));
        let gy = (y / self.stride).min(self.gh.saturating_sub(1));
        self.labels[(gy * self.gw + gx) as usize]
    }
}

/// Extract connected-component bounding boxes `[x0, y0, x1, y1]` (on a downscaled grid for speed),
/// merge nearby boxes within 24 px, and return the merged component label grid so overlapping
/// component bounding boxes stay cleanly isolated.
pub(super) fn extract_mask_components_with_labels(
    mask: &GrayImage,
) -> (Vec<[u32; 4]>, ComponentLabelGrid) {
    const MIN_COMPONENT_PIXELS: u32 = 8;
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return (
            Vec::new(),
            ComponentLabelGrid {
                stride: 1,
                gw: 0,
                gh: 0,
                labels: Vec::new(),
            },
        );
    }
    let stride = (w.max(h) / 256).clamp(1, 8);
    let gw = (w + stride - 1) / stride;
    let gh = (h + stride - 1) / stride;
    let mut grid = vec![0u8; (gw * gh) as usize];
    for y in 0..h {
        let gy = y / stride;
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 127 {
                grid[(gy * gw + x / stride) as usize] = 1;
            }
        }
    }
    let mut labels = vec![0u32; (gw * gh) as usize];
    let mut raw_boxes: Vec<([u32; 4], u32)> = Vec::new();
    let mut next_label = 1u32;
    let mut queue = std::collections::VecDeque::new();
    let mut cells = Vec::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let si = (sy * gw + sx) as usize;
            if grid[si] == 0 || labels[si] != 0 {
                continue;
            }
            let lbl = next_label;
            next_label += 1;
            labels[si] = lbl;
            queue.push_back((sx, sy));
            cells.clear();
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            while let Some((cx, cy)) = queue.pop_front() {
                cells.push((cy * gw + cx) as usize);
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as u32) < gw && (ny as u32) < gh {
                        let ni = (ny as u32 * gw + nx as u32) as usize;
                        if grid[ni] != 0 && labels[ni] == 0 {
                            labels[ni] = lbl;
                            queue.push_back((nx as u32, ny as u32));
                        }
                    }
                }
            }
            if (cells.len() as u32) * stride * stride >= MIN_COMPONENT_PIXELS {
                raw_boxes.push((
                    [
                        x0 * stride,
                        y0 * stride,
                        ((x1 + 1) * stride).min(w),
                        ((y1 + 1) * stride).min(h),
                    ],
                    lbl,
                ));
            } else {
                for &idx in &cells {
                    labels[idx] = 0;
                }
            }
        }
    }
    // Track label remapping when merging nearby boxes within 24px gap
    let mut remap: Vec<u32> = (0..next_label).collect();
    let mut boxes: Vec<([u32; 4], Vec<u32>)> =
        raw_boxes.into_iter().map(|(b, l)| (b, vec![l])).collect();
    const MERGE_GAP_PX: u32 = 24;
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = boxes[i].0;
                let b = boxes[j].0;
                let overlap_x = a[0] <= b[2].saturating_add(MERGE_GAP_PX)
                    && b[0] <= a[2].saturating_add(MERGE_GAP_PX);
                let overlap_y = a[1] <= b[3].saturating_add(MERGE_GAP_PX)
                    && b[1] <= a[3].saturating_add(MERGE_GAP_PX);
                if overlap_x && overlap_y {
                    boxes[i].0 = [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ];
                    let moved = boxes.remove(j).1;
                    boxes[i].1.extend(moved);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    let mut final_boxes = Vec::with_capacity(boxes.len());
    for (idx, (b, members)) in boxes.into_iter().enumerate() {
        let final_id = (idx + 1) as u32;
        for m in members {
            remap[m as usize] = final_id;
        }
        final_boxes.push(b);
    }
    for l in &mut labels {
        *l = remap[*l as usize];
    }
    (
        final_boxes,
        ComponentLabelGrid {
            stride,
            gw,
            gh,
            labels,
        },
    )
}
