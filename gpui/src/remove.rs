//! Source-relative Remove document and canvas gestures. Pixel evaluation belongs to
//! the existing Halide worker; see tests/remove_halide.h for the graph extension.
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

pub const MAX_OPERATIONS: usize = 128;
pub const MAX_POINTS: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}
impl Point {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    pub fn valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && (0.0..=1.0).contains(&self.x)
            && (0.0..=1.0).contains(&self.y)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Remove,
    Heal,
    Clone,
    RedEye,
    PetEye,
    Lama,
}
impl Mode {
    pub const ALL: [Self; 6] = [
        Self::Remove,
        Self::Heal,
        Self::Clone,
        Self::RedEye,
        Self::PetEye,
        Self::Lama,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Remove => "移除",
            Self::Heal => "修复",
            Self::Clone => "克隆",
            Self::RedEye => "红眼",
            Self::PetEye => "宠物眼",
            Self::Lama => "AI 移除（LaMa）",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Spot {
    pub mode: Mode,
    pub points: Vec<Point>,
    /// Radius / original source long edge; never radius / viewport width.
    pub radius: f32,
    pub feather: f32,
    pub opacity: f32,
    /// Signed displacement in source width/height units, NOT an absolute source point.
    pub source_offset: Option<Point>,
    pub pupil_size: f32,
    pub darken: f32,
    pub radius_y: f32,
    pub catchlight: Option<Point>,
}
impl Default for Spot {
    fn default() -> Self {
        Self {
            mode: Mode::Remove,
            points: vec![],
            radius: 0.02,
            feather: 50.0,
            opacity: 100.0,
            source_offset: None,
            pupil_size: 50.0,
            darken: 50.0,
            radius_y: 0.015,
            catchlight: None,
        }
    }
}
impl Spot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.points.is_empty() && self.points.len() <= MAX_POINTS,
            "笔画点数超出范围"
        );
        ensure!(self.points.iter().all(|p| p.valid()), "笔画坐标无效");
        ensure!(
            self.radius.is_finite() && (0.0001..=0.5).contains(&self.radius),
            "笔刷半径无效"
        );
        ensure!(
            self.radius_y.is_finite() && (0.0001..=0.5).contains(&self.radius_y),
            "瞳孔半径无效"
        );
        if let Some(p) = self.catchlight {
            ensure!(
                p.x.is_finite() && p.y.is_finite() && p.x.abs() <= 1.0 && p.y.abs() <= 1.0,
                "眼部高光坐标无效"
            );
        }
        ensure!(
            [self.feather, self.opacity, self.pupil_size, self.darken]
                .iter()
                .all(|v| v.is_finite() && (0.0..=100.0).contains(v)),
            "笔刷参数无效"
        );
        if let Some(d) = self.source_offset {
            ensure!(
                d.x.is_finite() && d.y.is_finite() && d.x.abs() <= 1.0 && d.y.abs() <= 1.0,
                "源偏移无效"
            );
        }
        Ok(())
    }
    pub fn source(&self) -> Option<Point> {
        let p = self.points.first()?;
        let d = self.source_offset?;
        Some(Point::new(p.x + d.x, p.y + d.y))
    }
    pub fn set_source(&mut self, source: Point) -> Result<()> {
        ensure!(source.valid(), "源点不在照片内");
        let target = self
            .points
            .first()
            .ok_or_else(|| anyhow::anyhow!("没有目标点"))?;
        self.source_offset = Some(Point::new(source.x - target.x, source.y - target.y));
        Ok(())
    }
    /// Native pixel centers use (x + .5, y + .5); offsets use W/H independently.
    pub fn sample_coordinate(&self, x: f32, y: f32, size: [u32; 2]) -> Result<Point> {
        self.validate()?;
        ensure!(
            size[0] > 0 && size[1] > 0 && x.is_finite() && y.is_finite(),
            "采样范围无效"
        );
        let d = self
            .source_offset
            .ok_or_else(|| anyhow::anyhow!("尚未解析自动源点"))?;
        Ok(Point::new(
            x + d.x * size[0] as f32,
            y + d.y * size[1] as f32,
        ))
    }
    pub fn target_roi(&self, size: [u32; 2], padding: f32) -> Result<[u32; 4]> {
        self.validate()?;
        ensure!(
            size[0] > 0 && size[1] > 0 && padding.is_finite() && (1.0..=8.0).contains(&padding),
            "ROI 无效"
        );
        let radius = if matches!(self.mode, Mode::RedEye | Mode::PetEye) {
            self.radius.max(self.radius_y)
        } else {
            self.radius
        };
        let r = (radius * size[0].max(size[1]) as f32).max(1.0) * padding;
        let mut b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for p in &self.points {
            let (x, y) = (p.x * size[0] as f32, p.y * size[1] as f32);
            b = [
                b[0].min(x - r),
                b[1].min(y - r),
                b[2].max(x + r),
                b[3].max(y + r),
            ];
        }
        let x = b[0].floor().max(0.0) as u32;
        let y = b[1].floor().max(0.0) as u32;
        let right = (b[2].ceil() as u32).min(size[0]);
        let bottom = (b[3].ceil() as u32).min(size[1]);
        Ok([x, y, right.saturating_sub(x), bottom.saturating_sub(y)])
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoveDocument {
    pub version: u32,
    /// Ordered history. Deleting any operation requires replay from the original source.
    pub spots: Vec<Spot>,
}
impl RemoveDocument {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.version <= 1, "不支持的 Remove 文件版本");
        ensure!(self.spots.len() <= MAX_OPERATIONS, "移除操作过多");
        for s in &self.spots {
            s.validate()?;
        }
        Ok(())
    }
    pub fn from_json(json: &str) -> Result<Self> {
        ensure!(json.len() <= 4 * 1024 * 1024, "Remove 文件过大");
        let doc: Self = serde_json::from_str(json)?;
        doc.validate()?;
        Ok(doc)
    }
}

/// Read the Remove slice from the persisted editor tool state. Older projects
/// stored the document directly; newer snapshots keep it under `remove` next
/// to crop and other tool state.
pub fn from_tool_state(value: &serde_json::Value) -> RemoveDocument {
    let candidate = value.get("remove").unwrap_or(value);
    serde_json::from_value(candidate.clone()).unwrap_or_default()
}

pub fn into_tool_state(previous: Option<&serde_json::Value>, document: &RemoveDocument) -> serde_json::Value {
    let value=serde_json::to_value(document).expect("validated Remove document serializes");
    if let Some(serde_json::Value::Object(map))=previous {
        if map.contains_key("remove") || (!map.is_empty() && !map.contains_key("spots") && !map.contains_key("version")) {
            let mut map=map.clone();
            map.insert("remove".into(),value);
            return serde_json::Value::Object(map);
        }
    }
    value
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}
impl ImageViewport {
    pub fn normalized(self, x: f32, y: f32) -> Option<Point> {
        if ![self.x, self.y, self.width, self.height, x, y]
            .iter()
            .all(|v| v.is_finite())
            || self.width <= 0.0
            || self.height <= 0.0
        {
            return None;
        }
        let p = Point::new((x - self.x) / self.width, (y - self.y) / self.height);
        p.valid().then_some(p)
    }
}

#[derive(Clone, Debug, Default)]
pub struct RemoveTool {
    pub document: RemoveDocument,
    pub brush: Spot,
    pub selected: Option<usize>,
    pub show_mask: bool,
    pub visualize_spots: bool,
    pub visualize_threshold: u8,
    pub lama_available: bool,
    pub source_size: [u32;2],
    pub error: Option<String>,
    pending: Option<Spot>,
    source_anchor: Option<Point>,
    target_drag: Option<(usize, Point)>,
}
impl RemoveTool {
    pub fn begin(&mut self, p: Point, alt: bool) -> Result<()> {
        ensure!(p.valid(), "目标点不在照片内");
        if alt {
            self.source_anchor = Some(p);
            if let Some(spot) = self.selected.and_then(|i| self.document.spots.get_mut(i)) {
                spot.set_source(p)?;
            }
            return Ok(());
        }
        ensure!(self.document.spots.len() < MAX_OPERATIONS, "移除操作过多");
        if self.brush.mode == Mode::Lama && !self.lama_available {
            bail!("LaMa 模型不可用，请使用修复或克隆");
        }
        let mut spot = self.brush.clone();
        spot.points = vec![p];
        spot.source_offset = None;
        if let Some(source) = self.source_anchor {
            spot.set_source(source)?;
        }
        self.pending = Some(spot);
        Ok(())
    }
    pub fn extend(&mut self, p: Point, size: [u32; 2]) {
        if !p.valid() {
            return;
        }
        if let Some((index, previous)) = self.target_drag {
            if let Some(spot) = self.document.spots.get_mut(index) {
                let delta = Point::new(p.x - previous.x, p.y - previous.y);
                if spot
                    .points
                    .iter()
                    .all(|q| Point::new(q.x + delta.x, q.y + delta.y).valid())
                {
                    for q in &mut spot.points {
                        q.x += delta.x;
                        q.y += delta.y;
                    }
                    self.target_drag = Some((index, p));
                }
            }
            return;
        }
        if let Some(spot) = &mut self.pending {
            if matches!(spot.mode, Mode::RedEye | Mode::PetEye) {
                return;
            }
            if let Some(last) = spot.points.last() {
                let d = ((p.x - last.x) * size[0] as f32).hypot((p.y - last.y) * size[1] as f32);
                let spacing = (spot.radius * size[0].max(size[1]) as f32 * 0.15).max(0.5);
                if d < spacing {
                    return;
                }
                let last = *last;
                let count = (d / spacing).ceil() as usize;
                if count > MAX_POINTS.saturating_sub(spot.points.len()) {
                    self.error = Some("笔画过长，请结束后分段绘制".into());
                    return;
                }
                for i in 1..=count {
                    let t = i as f32 / count as f32;
                    spot.points.push(Point::new(
                        last.x + (p.x - last.x) * t,
                        last.y + (p.y - last.y) * t,
                    ));
                }
                return;
            }
            if spot.points.len() < MAX_POINTS {
                spot.points.push(p);
            }
        }
    }
    pub fn finish(&mut self) -> Result<bool> {
        if self.target_drag.take().is_some() {
            return Ok(true);
        }
        let Some(spot) = self.pending.take() else {
            return Ok(false);
        };
        spot.validate()?;
        self.document.spots.push(spot);
        self.document.version = 1;
        self.selected = self.document.spots.len().checked_sub(1);
        Ok(true)
    }
    pub fn begin_target_drag(&mut self, p: Point, size: [u32; 2]) -> bool {
        let selected = self.document.spots.iter().enumerate().rev().find(|(_, s)| {
            s.points.first().is_some_and(|q| {
                ((p.x - q.x) * size[0] as f32).hypot((p.y - q.y) * size[1] as f32) <= 6.0
            })
        });
        let Some((index, _)) = selected else {
            return false;
        };
        self.selected = Some(index);
        self.target_drag = Some((index, p));
        true
    }
    pub fn cancel(&mut self) {
        self.pending = None;
        self.target_drag = None;
    }
    pub fn pending(&self) -> Option<&Spot> {
        self.pending.as_ref()
    }
    pub fn delete_selected(&mut self) -> bool {
        let Some(index) = self
            .selected
            .take()
            .filter(|i| *i < self.document.spots.len())
        else {
            return false;
        };
        self.document.spots.remove(index);
        true
    }
    pub fn clear(&mut self) {
        self.document.spots.clear();
        self.selected = None;
        self.pending = None;
        self.target_drag = None;
    }
}

/// Implement on the existing worker bridge. Each evaluation reads the original source
/// plus earlier operations, produces Halide-owned patches, then publishes ONCE.
/// Do not evaluate individual patches from a color-adjusted preview.
pub trait RemoveRenderer {
    fn source_identity(&self) -> Result<(u64, u64, [u32; 2])>;
    fn evaluate_ordered(
        &mut self,
        identity: (u64, u64),
        document: &RemoveDocument,
    ) -> Result<Vec<RepairPatch>>;
    fn publish(&mut self, identity: (u64, u64), patches: &[RepairPatch]) -> Result<()>;
}
#[derive(Clone, Debug)]
pub struct RepairPatch {
    pub source_rect: [u32; 4],
    pub rgba: Vec<u8>,
}
pub fn apply_document(renderer: &mut impl RemoveRenderer, document: &RemoveDocument) -> Result<()> {
    document.validate()?;
    let (id, revision, size) = renderer.source_identity()?;
    let patches = renderer.evaluate_ordered((id, revision), document)?;
    for patch in &patches {
        let [x, y, w, h] = patch.source_rect;
        ensure!(
            w > 0
                && h > 0
                && u64::from(x) + u64::from(w) <= u64::from(size[0])
                && u64::from(y) + u64::from(h) <= u64::from(size[1]),
            "修复 patch 超出原图"
        );
        ensure!(
            u64::from(w) * u64::from(h) * 4 == patch.rgba.len() as u64,
            "修复 patch 长度不符"
        );
    }
    ensure!(
        renderer.source_identity()? == (id, revision, size),
        "照片已更换，丢弃旧修复结果"
    );
    renderer.publish((id, revision), &patches)
}

/// Halide computes the 48 scores; host sorts scalar metadata and returns point
/// geometry. Refresh excludes candidates within one radius of the previous source.
pub fn ranked_source_offsets(
    scores: &[f32],
    spot: &Spot,
    size: [u32; 2],
    avoid: Option<Point>,
) -> Result<Vec<Point>> {
    spot.validate()?;
    ensure!(
        scores.len() == 48 && size[0] > 0 && size[1] > 0,
        "自动源点评分格式无效"
    );
    let r = (spot.radius * size[0].max(size[1]) as f32).max(1.0);
    let mut ranked = Vec::new();
    for (i, score) in scores.iter().copied().enumerate() {
        if !score.is_finite() || score >= 1e29 {
            continue;
        }
        let angle = (i % 16) as f32 * std::f32::consts::TAU / 16.0;
        let distance = [2.4, 3.2, 4.2][i / 16] * r;
        let d = Point::new(
            angle.cos() * distance / size[0] as f32,
            angle.sin() * distance / size[1] as f32,
        );
        if let Some(a) = avoid {
            if ((d.x - a.x) * size[0] as f32).hypot((d.y - a.y) * size[1] as f32) <= r {
                continue;
            }
        }
        ranked.push((score, d));
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(ranked.into_iter().map(|(_, d)| d).collect())
}

#[derive(Clone, Copy, Debug)]
pub struct DustCandidate {
    pub x: u32,
    pub y: u32,
    pub strength: f32,
}
/// Candidate RGB/blur/texture/threshold work runs in Halide. This host step
/// groups already detected point geometry; it never reads or modifies RGB pixels.
pub fn dust_spots(width: u32, height: u32, candidates: &[DustCandidate]) -> Result<Vec<Spot>> {
    use std::collections::{BTreeMap, BTreeSet};
    ensure!(
        width >= 32 && height >= 32 && u64::from(width) * u64::from(height) <= 1_048_576,
        "灰尘检测代理超出范围"
    );
    ensure!(candidates.len() <= 1_048_576, "灰尘候选点过多");
    let mut remaining = BTreeMap::new();
    for p in candidates {
        ensure!(
            p.x < width
                && p.y < height
                && p.strength.is_finite()
                && (0.0..=1.0).contains(&p.strength),
            "灰尘候选点无效"
        );
        remaining.insert((p.x, p.y), p.strength);
    }
    let long = width.max(height) as f32;
    let mut found = Vec::new();
    while let Some((&start, _)) = remaining.first_key_value() {
        let mut queue = BTreeSet::from([start]);
        let (mut n, mut sx, mut sy, mut peak) = (0usize, 0.0f32, 0.0f32, 0.0f32);
        let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0u32, 0u32);
        while let Some((x, y)) = queue.pop_first() {
            let Some(strength) = remaining.remove(&(x, y)) else {
                continue;
            };
            n += 1;
            sx += x as f32;
            sy += y as f32;
            peak = peak.max(strength);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            let neighbors = [
                x.checked_sub(1).map(|nx| (nx, y)),
                x.checked_add(1).filter(|nx| *nx < width).map(|nx| (nx, y)),
                y.checked_sub(1).map(|ny| (x, ny)),
                y.checked_add(1).filter(|ny| *ny < height).map(|ny| (x, ny)),
            ];
            for p in neighbors.into_iter().flatten() {
                if remaining.contains_key(&p) {
                    queue.insert(p);
                }
            }
        }
        let bw = (x1 - x0 + 1) as f32;
        let bh = (y1 - y0 + 1) as f32;
        let r = bw.max(bh) * 0.5;
        if r >= long * 0.0015
            && r <= long * 0.02
            && bw.max(bh) / bw.min(bh) <= 1.8
            && n as f32 >= 0.45 * bw * bh
        {
            found.push((
                peak,
                Spot {
                    mode: Mode::Heal,
                    points: vec![Point::new(
                        (sx / n as f32 + 0.5) / width as f32,
                        (sy / n as f32 + 0.5) / height as f32,
                    )],
                    radius: r / long * 1.6,
                    ..Default::default()
                },
            ));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    ensure!(found.len()<=60,"发现超过 60 个灰尘斑点，请降低检测灵敏度后重试");
    Ok(found.into_iter().map(|(_, s)| s).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document() -> RemoveDocument {
        RemoveDocument {
            version: 1,
            spots: vec![Spot {
                mode: Mode::Heal,
                points: vec![Point::new(0.25, 0.5)],
                source_offset: Some(Point::new(0.1, -0.05)),
                ..Spot::default()
            }],
        }
    }

    #[test]
    fn restores_legacy_direct_tool_state() {
        let value = serde_json::to_value(document()).expect("document serializes");
        assert_eq!(from_tool_state(&value), document());
    }

    #[test]
    fn restores_remove_slice_from_wrapped_tool_state() {
        let value = serde_json::json!({
            "crop": { "angle": 2.0 },
            "remove": serde_json::to_value(document()).expect("document serializes"),
        });
        assert_eq!(from_tool_state(&value), document());
    }

    #[test]
    fn updating_remove_preserves_other_persisted_tool_fields() {
        let previous=serde_json::json!({"crop":{"guide":"golden"},"unknownTool":{"value":3}});
        let updated=into_tool_state(Some(&previous),&document());
        assert_eq!(updated["crop"],previous["crop"]);
        assert_eq!(updated["unknownTool"],previous["unknownTool"]);
        assert_eq!(from_tool_state(&updated),document());
    }

    #[test]
    fn malformed_tool_state_clears_remove_without_panicking() {
        assert_eq!(
            from_tool_state(&serde_json::json!({"remove": []})),
            RemoveDocument::default()
        );
    }
}
