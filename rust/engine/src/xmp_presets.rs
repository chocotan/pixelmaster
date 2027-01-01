//! Adobe Lightroom / Camera Raw (`.xmp`, `crs:*`) preset importer.
//! Translates `crs:*` attributes & RDF sequences into modular `EditPreset` adjustments,
//! reporting skipped or approximate settings cleanly without failing valid imports.

use crate::presets::{identity_curves, PresetGroups};
use crate::project::CurveBank;
use crate::{presets::EditPreset, AdjustParams};
use anyhow::{bail, Context, Result};
use quick_xml::events::Event;
use quick_xml::Reader;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct XmpImportResult {
    pub preset: EditPreset,
    pub warnings: Vec<String>,
}

pub fn is_xmp_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("xmp"))
}

pub fn load_xmp_preset(path: &Path) -> Result<XmpImportResult> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("读取 XMP 预设失败: {}", path.display()))?;
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Imported XMP");
    parse_xmp_preset_bytes(&bytes, fallback_name)
}

pub fn parse_xmp_preset_bytes(bytes: &[u8], fallback_name: &str) -> Result<XmpImportResult> {
    let text = std::str::from_utf8(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes))
        .context("XMP 文件不是有效的 UTF-8 文本")?;

    let mut attrs: HashMap<String, String> = HashMap::new();
    let mut seqs: HashMap<String, Vec<String>> = HashMap::new();
    let mut title: Option<String> = None;

    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut stack: Vec<String> = Vec::new();
    let mut active_seq_key: Option<String> = None;
    let mut in_li = false;
    let mut in_title = false;
    let mut buf_text = String::new();

    let decoder = reader.decoder();
    fn absorb_attrs(
        e: &quick_xml::events::BytesStart<'_>,
        depth: usize,
        decoder: quick_xml::Decoder,
        attrs: &mut HashMap<String, String>,
        title: &mut Option<String>,
    ) {
        // Skip nested crs:Look / crs:Preset blocks that belong to sidecar sub-objects rather than top-level develop settings.
        if depth > 4 {
            return;
        }
        for attr in e.attributes().flatten() {
            let key = String::from_utf8_lossy(attr.key.as_ref()).into_owned();
            if let Ok(raw_val) = decoder.decode(attr.value.as_ref()) {
                if let Ok(val) = quick_xml::escape::unescape(&raw_val) {
                    if let Some(short) = key.strip_prefix("crs:") {
                        attrs.entry(short.to_string()).or_insert_with(|| val.into_owned());
                    } else if key == "xmp:Title" || key == "crs:Name" {
                        let t = val.trim();
                        if !t.is_empty() && title.is_none() {
                            *title = Some(t.to_string());
                        }
                    }
                }
            }
        }
    }

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let qname = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                absorb_attrs(&e, stack.len(), decoder, &mut attrs, &mut title);
                if qname == "crs:Name" || qname == "dc:title" {
                    in_title = true;
                } else if let Some(short) = qname.strip_prefix("crs:") {
                    if short.starts_with("ToneCurve") {
                        active_seq_key = Some(short.to_string());
                    }
                } else if qname == "rdf:li" && (active_seq_key.is_some() || in_title) {
                    in_li = true;
                    buf_text.clear();
                }
                stack.push(qname);
            }
            Ok(Event::Empty(e)) => {
                absorb_attrs(&e, stack.len(), decoder, &mut attrs, &mut title);
            }
            Ok(Event::Text(e)) => {
                if in_li || (stack.last().is_some_and(|s| s.starts_with("crs:"))) {
                    if let Ok(t) = e.decode() {
                        buf_text.push_str(t.as_ref());
                    }
                }
            }
            Ok(Event::End(e)) => {
                let qname = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                if qname == "rdf:li" && in_li {
                    let item = buf_text.trim().to_string();
                    if !item.is_empty() {
                        if in_title && title.is_none() {
                            title = Some(item);
                        } else if let Some(ref seq_k) = active_seq_key {
                            seqs.entry(seq_k.clone()).or_default().push(item);
                        }
                    }
                    in_li = false;
                    buf_text.clear();
                } else if qname == "crs:Name" || qname == "dc:title" {
                    in_title = false;
                } else if let Some(short) = qname.strip_prefix("crs:") {
                    if active_seq_key.as_deref() == Some(short) {
                        active_seq_key = None;
                    } else if !buf_text.trim().is_empty() {
                        attrs
                            .entry(short.to_string())
                            .or_insert_with(|| buf_text.trim().to_string());
                        buf_text.clear();
                    }
                }
                stack.pop();
            }
            Ok(Event::Eof) => break,
            Err(e) => bail!("XMP XML 解析错误: {e}"),
            _ => {}
        }
    }

    if attrs.is_empty() && seqs.is_empty() {
        bail!("未在 XMP 文件中找到有效的 Adobe Camera Raw (crs:*) 调色参数");
    }

    let mut params = AdjustParams::default();
    let mut curves: CurveBank = identity_curves();
    let mut groups = PresetGroups::NONE;
    let mut warnings: BTreeSet<String> = BTreeSet::new();

    let parse_f = |k: &str| -> Option<f32> {
        attrs.get(k).and_then(|s| s.trim().parse::<f32>().ok())
    };
    let mut mapped_any = false;

    if let Some(v) = parse_f("Exposure2012").or_else(|| parse_f("Exposure")) {
        params.exposure = v.clamp(-5.0, 5.0);
        groups.insert(PresetGroups::TONE);
        mapped_any = true;
    }
    for (k1, k2, dst) in [
        ("Contrast2012", "Contrast", &mut params.contrast),
        ("Highlights2012", "Highlights", &mut params.highlights),
        ("Shadows2012", "Shadows", &mut params.shadows),
        ("Whites2012", "Whites", &mut params.whites),
        ("Blacks2012", "Blacks", &mut params.blacks),
        ("Clarity2012", "Clarity", &mut params.clarity),
        ("Texture", "Texture", &mut params.texture),
        ("Dehaze", "Dehaze", &mut params.dehaze),
    ] {
        if let Some(v) = parse_f(k1).or_else(|| parse_f(k2)) {
            *dst = v.clamp(-100.0, 100.0);
            groups.insert(PresetGroups::TONE);
            mapped_any = true;
        }
    }
    if let Some(v) = parse_f("Vibrance") {
        params.vibrance = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    }
    if let Some(v) = parse_f("Saturation") {
        params.saturation = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    }
    if let Some(v) = parse_f("Temperature") {
        if v >= 2000.0 {
            params.kelvin = v.clamp(2000.0, 12000.0);
            warnings.insert("绝对色温 (Temperature) 已写入预设，不同照片可能需要微调".into());
        } else {
            params.temperature = v.clamp(-100.0, 100.0);
        }
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    } else if let Some(v) = parse_f("IncrementalTemperature") {
        params.temperature = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    }
    if let Some(v) = parse_f("Tint").or_else(|| parse_f("IncrementalTint")) {
        params.tint = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    }

    // 8-band HSL
    const BANDS: [&str; 8] = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"];
    for (idx, band) in BANDS.iter().enumerate() {
        for (prefix, ch) in [("HueAdjustment", 0), ("SaturationAdjustment", 1), ("LuminanceAdjustment", 2)] {
            let key = format!("{prefix}{band}");
            if let Some(v) = parse_f(&key) {
                params.hsl[idx][ch] = v.clamp(-100.0, 100.0);
                groups.insert(PresetGroups::COLOR);
                mapped_any = true;
            }
        }
    }

    // Grayscale & BW mixer
    if attrs.get("ConvertToGrayscale").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
        params.bw_enabled = 1.0;
        groups.insert(PresetGroups::COLOR);
        mapped_any = true;
    }
    for (idx, band) in BANDS.iter().enumerate() {
        if let Some(v) = parse_f(&format!("GrayMixer{band}")) {
            params.bw_mix[idx] = v.clamp(-100.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
    }

    // Color Grading & legacy Split Toning
    for (idx, slot) in [
        "ColorGradeShadow",
        "ColorGradeMidtone",
        "ColorGradeHighlight",
        "ColorGradeGlobal",
    ]
    .iter()
    .enumerate()
    {
        if let Some(h) = parse_f(&format!("{slot}Hue")) {
            params.color_grading[idx][0] = h.rem_euclid(360.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
        if let Some(s) = parse_f(&format!("{slot}Sat")) {
            params.color_grading[idx][1] = s.clamp(0.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
        if let Some(l) = parse_f(&format!("{slot}Lum")) {
            params.color_grading[idx][2] = l.clamp(-100.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
    }
    if let Some(v) = parse_f("ColorGradeBlending") {
        params.grading_blending = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::COLOR);
    }
    if let Some(v) = parse_f("ColorGradeBalance").or_else(|| parse_f("SplitToningBalance")) {
        params.grading_balance = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::COLOR);
    }
    if !attrs.contains_key("ColorGradeShadowHue") {
        if let Some(h) = parse_f("SplitToningShadowHue") {
            params.color_grading[0][0] = h.rem_euclid(360.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
        if let Some(s) = parse_f("SplitToningShadowSaturation") {
            params.color_grading[0][1] = s.clamp(0.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
        if let Some(h) = parse_f("SplitToningHighlightHue") {
            params.color_grading[2][0] = h.rem_euclid(360.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
        if let Some(s) = parse_f("SplitToningHighlightSaturation") {
            params.color_grading[2][1] = s.clamp(0.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
    }

    // Camera Calibration
    for (k, dst) in [
        ("RedHue", &mut params.calib_rh),
        ("RedSaturation", &mut params.calib_rs),
        ("GreenHue", &mut params.calib_gh),
        ("GreenSaturation", &mut params.calib_gs),
        ("BlueHue", &mut params.calib_bh),
        ("BlueSaturation", &mut params.calib_bs),
    ] {
        if let Some(v) = parse_f(k) {
            *dst = v.clamp(-100.0, 100.0);
            groups.insert(PresetGroups::COLOR);
            mapped_any = true;
        }
    }
    if parse_f("ShadowTint").is_some_and(|v| v.abs() > 0.5) {
        warnings.insert("已忽略相机校准 ShadowTint（当前工作台校准仅含三原色）".into());
    }

    // Parametric Tone Curve
    for (idx, k) in [
        "ParametricShadows",
        "ParametricDarks",
        "ParametricLights",
        "ParametricHighlights",
    ]
    .iter()
    .enumerate()
    {
        if let Some(v) = parse_f(k) {
            params.parametric_regions[idx] = v.clamp(-100.0, 100.0);
            groups.insert(PresetGroups::CURVES);
            mapped_any = true;
        }
    }
    for (idx, k) in [
        "ParametricShadowSplit",
        "ParametricMidtoneSplit",
        "ParametricHighlightSplit",
    ]
    .iter()
    .enumerate()
    {
        if let Some(v) = parse_f(k) {
            // XMP and AdjustParams both use percentages. Preset validation checks
            // the ordered 10..90 range before the renderer normalizes it once.
            params.parametric_splits[idx] = v;
            groups.insert(PresetGroups::CURVES);
        }
    }

    // Point Tone Curves (0..255 -> 0..1)
    for (channel, keys) in [
        (0usize, ["ToneCurvePV2012", "ToneCurve"]),
        (1usize, ["ToneCurvePV2012Red", "ToneCurveRed"]),
        (2usize, ["ToneCurvePV2012Green", "ToneCurveGreen"]),
        (3usize, ["ToneCurvePV2012Blue", "ToneCurveBlue"]),
    ] {
        let items = seqs.get(keys[0]).or_else(|| seqs.get(keys[1]));
        if let Some(list) = items {
            let mut pts: Vec<(f32, f32)> = list
                .iter()
                .filter_map(|line| {
                    let (a, b) = line.split_once(',')?;
                    let x = (a.trim().parse::<f32>().ok()? / 255.0).clamp(0.0, 1.0);
                    let y = (b.trim().parse::<f32>().ok()? / 255.0).clamp(0.0, 1.0);
                    Some((x, y))
                })
                .collect();
            if pts.len() >= 2 {
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-4);
                if pts.len() >= 2 {
                    curves[channel] = pts;
                    groups.insert(PresetGroups::CURVES);
                    mapped_any = true;
                }
            }
        }
    }

    // Detail & Grain & Vignette
    if let Some(v) = parse_f("Sharpness") {
        params.sharpen = v.clamp(0.0, 150.0);
        groups.insert(PresetGroups::DETAIL);
        mapped_any = true;
    }
    if let Some(v) = parse_f("SharpenRadius") {
        params.sharpen_radius = v.clamp(0.5, 3.0);
        groups.insert(PresetGroups::DETAIL);
    }
    if let Some(v) = parse_f("SharpenDetail") {
        params.sharpen_detail = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
    }
    if let Some(v) = parse_f("SharpenEdgeMasking") {
        params.sharpen_masking = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
    }
    if let Some(v) = parse_f("LuminanceSmoothing") {
        params.noise_reduction = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
        mapped_any = true;
    }
    if let Some(v) = parse_f("ColorNoiseReduction") {
        params.color_noise = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
        mapped_any = true;
    }
    if let Some(v) = parse_f("GrainAmount") {
        params.grain_amount = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
        mapped_any = true;
    }
    if let Some(v) = parse_f("GrainSize") {
        params.grain_size = (v / 25.0).clamp(0.2, 4.0);
        groups.insert(PresetGroups::DETAIL);
    }
    if let Some(v) = parse_f("GrainRoughness") {
        params.grain_roughness = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::DETAIL);
    }
    if let Some(v) = parse_f("PostCropVignetteAmount").or_else(|| parse_f("VignetteAmount")) {
        params.vignette = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::EFFECTS);
        mapped_any = true;
    }
    if let Some(v) = parse_f("PostCropVignetteMidpoint") {
        params.vignette_mid = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::EFFECTS);
    }
    if let Some(v) = parse_f("PostCropVignetteFeather") {
        params.vignette_feather = v.clamp(0.0, 100.0);
        groups.insert(PresetGroups::EFFECTS);
    }
    if let Some(v) = parse_f("PostCropVignetteRoundness") {
        params.vignette_roundness = v.clamp(-100.0, 100.0);
        groups.insert(PresetGroups::EFFECTS);
    }

    if attrs.contains_key("CameraProfile") || attrs.contains_key("Look") {
        warnings.insert("XMP 内嵌 CameraProfile/Look 未自动匹配（已保留调色与曲线参数）".into());
    }
    if !mapped_any && groups.is_empty() {
        groups = PresetGroups::DEFAULT_COLOR;
    }

    let name = title.unwrap_or_else(|| fallback_name.to_string());
    let preset = EditPreset::capture_legacy_style(
        name,
        Some("Lightroom XMP".into()),
        params,
        curves,
        groups,
    )?;

    Ok(XmpImportResult {
        preset,
        warnings: warnings.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lightroom_xmp_attributes_curves_hsl_and_calibration() {
        let sample = r#"<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Title="Editorial Portrait"
    crs:Exposure2012="+0.65"
    crs:Highlights2012="-28"
    crs:Shadows2012="+24"
    crs:Vibrance="+12"
    crs:SaturationAdjustmentOrange="-10"
    crs:LuminanceAdjustmentOrange="+14"
    crs:RedHue="+6"
    crs:GrainAmount="18"
    crs:GrainSize="35"
    crs:PostCropVignetteAmount="-16">
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 4</rdf:li>
     <rdf:li>128, 134</rdf:li>
     <rdf:li>255, 250</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

        let res = parse_xmp_preset_bytes(sample.as_bytes(), "fallback").unwrap();
        assert_eq!(res.preset.name, "Editorial Portrait");
        let (applied, curves) = res.preset.apply(AdjustParams::default()).unwrap();
        assert!((applied.exposure - 0.65).abs() < 1e-4);
        assert!((applied.highlights - (-28.0)).abs() < 1e-4);
        assert!((applied.shadows - 24.0).abs() < 1e-4);
        assert!((applied.hsl[1][1] - (-10.0)).abs() < 1e-4);
        assert!((applied.hsl[1][2] - 14.0).abs() < 1e-4);
        assert!((applied.calib_rh - 6.0).abs() < 1e-4);
        assert!((applied.grain_amount - 18.0).abs() < 1e-4);
        assert!((applied.vignette - (-16.0)).abs() < 1e-4);
        assert_eq!(curves[0].len(), 3);
        assert!((curves[0][1].0 - (128.0 / 255.0)).abs() < 1e-4);
    }
}
