//! Shared helpers for local black-box SDK acceptance. Each test owns a fresh directory.
use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_sdk::{Backend, ExportOptions, PreviewOptions, Recipe, SdkConfig, Session};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::{fs, io::Write};

pub fn run(group: &str, check: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let output = PathBuf::from(std::env::var_os("PM_QA_OUTPUT").context("run via scripts/qa.py")?)
        .join(group);
    fs::create_dir_all(&output)?;
    fs::File::create_new(output.join("checks.jsonl"))?;
    check(&output)?;
    let records = fs::read_to_string(output.join("checks.jsonl"))?;
    let mut failures = Vec::new();
    let mut ids = std::collections::BTreeSet::new();
    for line in records.lines() {
        let row: Value = serde_json::from_str(line)?;
        let id = row["id"].as_str().context("missing check id")?.to_owned();
        ensure!(ids.insert(id.clone()), "duplicate check {id}");
        if row["ok"] != true {
            failures.push(id);
        }
    }
    ensure!(!ids.is_empty(), "no checks for {group}");
    ensure!(failures.is_empty(), "{group}: {failures:?} failed");
    Ok(())
}

pub fn record(out: &Path, id: &str, label: &str, ok: bool, metrics: Value) -> Result<()> {
    let mut log = fs::OpenOptions::new()
        .append(true)
        .open(out.join("checks.jsonl"))?;
    let row = json!({"id":id,"label":label,"ok":ok,"metrics":metrics});
    writeln!(log, "{row}")?;
    eprintln!("{id} {label}: {ok}");
    Ok(())
}

pub fn session(input: &Path) -> Result<Session> {
    let mut config = SdkConfig::from_environment()?;
    config.backend = Backend::Cpu;
    let mut session = Session::new(config)?;
    session.open(input)?;
    Ok(session)
}

pub fn preview(session: &mut Session, recipe: &Recipe, edge: u32) -> Result<image::RgbaImage> {
    let frame = session.render_preview(
        recipe,
        PreviewOptions {
            max_width: edge,
            max_height: edge,
            neutral_compare: false,
        },
    )?;
    image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba).context("invalid preview")
}

pub fn export_png(session: &mut Session, recipe: &Recipe, path: &Path) -> Result<RgbaImage> {
    session.export(
        recipe,
        ExportOptions {
            path: path.to_path_buf(),
            format: "png".into(),
            include_metadata: false,
            ..Default::default()
        },
    )?;
    Ok(image::open(path)?.into_rgba8())
}

pub fn data_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .join("ml/data")
}

/// The runner resolves overrides before starting each group in the SDK directory.
pub fn suites() -> PathBuf {
    std::env::var_os("PM_QA_EVAL_SUITES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root().join("eval_suites"))
}

pub fn suite_png(feature: &str, id: &str) -> PathBuf {
    suites().join(format!("{feature}_50/images/{id}.png"))
}

/// Only for groups whose real-photo IDs all start with DSC. Selection does
/// not depend on file existence, so a missing fixture cannot change the test.
pub fn dsc_or_suite_png(feature: &str, id: &str) -> Result<PathBuf> {
    if id.starts_with("DSC") {
        photo(&format!("{id}.jpg"))
    } else {
        Ok(suite_png(feature, id))
    }
}

pub fn photo(filename: &str) -> Result<PathBuf> {
    let path =
        PathBuf::from(std::env::var_os("PM_QA_IMAGES_DIR").context("missing PM_QA_IMAGES_DIR")?)
            .join(filename);
    ensure!(path.is_file(), "missing fixture {filename}");
    Ok(path)
}

/// Pixel annotations are half-open [left, top, right, bottom] bounds.
pub fn contains([l, t, r, b]: [u32; 4], x: u32, y: u32) -> bool {
    (l..r).contains(&x) && (t..b).contains(&y)
}

/// Count pixels in a half-open rectangle where any RGB channel changes by at least 3.
pub fn changed_rgb_ge3(base: &RgbaImage, edit: &RgbaImage, [l, t, r, b]: [u32; 4]) -> usize {
    (t..b)
        .flat_map(|y| (l..r).map(move |x| (x, y)))
        .filter(|&p| (0..3).any(|c| base[p][c].abs_diff(edit[p][c]) >= 3))
        .count()
}

/// Display-only RGB columns: base, edits, then each absolute difference ×8.
/// All measurements stay on the original frames.
pub fn comparison_x8([l, t, r, b]: [u32; 4], base: &RgbaImage, edits: &[&RgbaImage]) -> RgbImage {
    let w = r - l;
    let n = edits.len();
    RgbImage::from_fn(w * (1 + 2 * n as u32), b - t, |x, y| {
        let at = (l + x % w, t + y);
        let col = (x / w) as usize;
        Rgb([0, 1, 2].map(|c| match col {
            0 => base[at][c],
            i if i <= n => edits[i - 1][at][c],
            i => base[at][c]
                .abs_diff(edits[i - n - 1][at][c])
                .saturating_mul(8),
        }))
    })
}

pub fn save_pair_x8(
    out: &Path,
    name: &str,
    base: &RgbaImage,
    edit: &RgbaImage,
    rect: [u32; 4],
) -> Result<()> {
    comparison_x8(rect, base, &[edit]).save(out.join(format!("{name}_x8.png")))?;
    Ok(())
}

pub fn chart(out: &Path) -> Result<PathBuf> {
    let path = out.join("chart.png");
    image::RgbImage::from_fn(768, 512, |x, y| {
        let grid = 42 * ((x / 39 + y / 43) % 2);
        image::Rgb([
            (24 + x / 5 + grid) as u8,
            (29 + y / 3 + grid) as u8,
            (185 + grid - x / 6) as u8,
        ])
    })
    .save(&path)?;
    Ok(path)
}

// The 32 MP hand-contact fixture exceeds the whole-preview budget. Compare
// the 1:1 viewport directly against an unscaled crop of the full PNG.
pub fn native_jaw_region(out: &Path, session: &mut Session, recipe: &Recipe) -> Result<()> {
    let [x, y, w, h] = [1774, 2486, 1036, 706];
    let region = session.render_region(recipe, x, y, w, h, false)?;
    let neutral = session.render_region(&Recipe::default(), x, y, w, h, false)?;
    let path = out.join("DSC07526.export.png");
    let exported = export_png(session, recipe, &path)?;
    ensure!(exported.dimensions() == (4649, 6974));
    let crop = image::imageops::crop_imm(&exported, x, y, w, h).to_image();
    let changed = neutral
        .rgba
        .iter()
        .zip(&region.rgba)
        .filter(|(p, q)| p.abs_diff(**q) >= 3)
        .count();
    let mismatch = region
        .rgba
        .iter()
        .zip(crop.as_raw())
        .filter(|(p, q)| p != q)
        .count();
    let file = "DSC07526.chin.png";
    crop.save(out.join(file))?;
    record(
        out,
        "DSC07526.native",
        "原尺寸下巴与指尖区域对齐整幅 PNG，逐通道一致",
        region.rgba.len() == crop.as_raw().len()
            && region.rgba.len() == neutral.rgba.len()
            && mismatch == 0
            && changed > 0,
        json!({"size":exported.dimensions(),"xywh":[x,y,w,h],"changed_channels_ge3":changed,"mismatch":mismatch,"board":file}),
    )
}
