//! Versioned global Edit presets. Photo geometry, repair documents and local/AI
//! controls belong to the destination photo and are deliberately not captured.
use anyhow::{Context, Result};
use crate::{AdjustParams, HalideParameterSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{fs, io::Write, path::{Path,PathBuf}, sync::atomic::{AtomicU64,Ordering}};
use crate::project::CurveBank;

const MAX_PRESET_BYTES: u64=256*1024;
static NEXT_SAVE: AtomicU64=AtomicU64::new(1);

fn edit_key(key: &str) -> bool {
    matches!(key,
        "exposure"|"contrast"|"saturation"|"vibrance"|"highlights"|"shadows"|"whites"|"blacks"|
        "kelvin"|"temperature"|"tint"|"levelsInBlack"|"levelsInWhite"|"levelsGamma"|"levelsOutBlack"|"levelsOutWhite"|
        "brightness"|"texture"|"clarity"|"dehaze"|"calibRh"|"calibRs"|"calibGh"|"calibGs"|"calibBh"|"calibBs"|
        "sharpen"|"noiseReduction"|"sharpenRadius"|"sharpenDetail"|"colorNoise"|"grainAmount"|"grainSize"|
        "vignette"|"vignetteMid"|"distortion"|"chromaticAberration"|"applyCurve"|"hsl"|"bwEnabled"|"bwMix"|
        "lensProfileMode"|"lensDistortionAmount"|"lensTcaAmount"|"lensVignetteAmount"|"lensAutoCrop"|
        "colorGrading"|"gradingBlending"|"gradingBalance"|"profileId"|"profileAmount"|"pointCount"|"pointColors"|
        "vignetteStyle"|"vignetteFeather"|"vignetteRoundness"|"vignetteHighlights"|"grainRoughness"|
        "fade"|"softGlow"|"portraitBlur"|"colorDispersion"|"radialBlur")
        || key.starts_with("parametric") || key.starts_with("hdr") || key.starts_with("sdr")
        || key.starts_with("noiseReduction") || key.starts_with("colorNoise") || key.starts_with("sharpen")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditPreset {
    pub version: u32,
    pub name: String,
    pub adjustments: Map<String,Value>,
    pub curves: CurveBank,
}

impl EditPreset {
    pub fn capture(name: String, params: AdjustParams, curves: CurveBank) -> Result<Self> {
        let Value::Object(values)=serde_json::to_value(params)? else { anyhow::bail!("invalid adjustment object"); };
        let preset=Self { version:1,name,adjustments:values.into_iter().filter(|(key,_)| edit_key(key)).collect(),curves };
        preset.validate()?;
        Ok(preset)
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.version==1,"不支持的预设版本 {}",self.version);
        anyhow::ensure!(!self.name.trim().is_empty() && self.name.chars().count()<=80 && !self.name.chars().any(char::is_control),"预设名称无效");
        let Value::Object(mut defaults)=serde_json::to_value(AdjustParams::default())? else { unreachable!() };
        for (key,value) in &self.adjustments {
            anyhow::ensure!(edit_key(key) && defaults.contains_key(key),"预设包含不支持的编辑项：{key}");
            validate_values(value)?;
            if let Some(number)=value.as_f64() {
                let (low,high)=match key.as_str() {
                    "exposure" => (-5.0,5.0),
                    "kelvin" => (0.0,12500.0),
                    "levelsInBlack"|"levelsInWhite"|"levelsOutBlack"|"levelsOutWhite"|"bwEnabled"|"applyCurve" => (0.0,1.0),
                    "levelsGamma" => (0.2,5.0),
                    "sharpenRadius" => (0.5,3.0),
                    "grainSize" => (0.0,4.0),
                    "profileAmount"|"lensDistortionAmount"|"lensTcaAmount"|"lensVignetteAmount" => (0.0,200.0),
                    "lensProfileMode" => (0.0,4.0),
                    "lensAutoCrop" => (0.0,1.0),
                    "sharpen" => (0.0,150.0),
                    "profileId" => (0.0,(crate::profiles::PROFILES.len()-1) as f64),
                    "pointCount" => (0.0,8.0),
                    "vignetteStyle" => (0.0,2.0),
                    "hdrMaxEv"=>(0.0,5.0),
                    "noiseReduction"|"noiseReductionDetail"|"noiseReductionContrast"|"colorNoise"|"colorNoiseDetail"|
                    "colorNoiseSmoothness"|"sharpenDetail"|"sharpenMasking"|"grainAmount"|"vignetteMid"|
                    "vignetteFeather"|"vignetteHighlights"|"grainRoughness"|"gradingBlending"|
                    "fade"|"softGlow"|"portraitBlur"|"colorDispersion"|"radialBlur"=>(0.0,100.0),
                    _ => (-100.0,100.0),
                };
                anyhow::ensure!(number>=low && number<=high,"预设 {key} 超出范围");
                if matches!(key.as_str(),"pointCount"|"profileId"|"vignetteStyle"|"lensProfileMode"|"lensAutoCrop") {
                    anyhow::ensure!(number.fract()==0.0,"预设 {key} 必须为整数");
                }
            }
            defaults.insert(key.clone(),value.clone());
        }
        let params:AdjustParams=serde_json::from_value(Value::Object(defaults))?;
        anyhow::ensure!(params.hsl.iter().flatten().chain(params.bw_mix.iter()).all(|v| (-100.0..=100.0).contains(v)),"预设颜色混合数值超出范围");
        anyhow::ensure!(params.color_grading.iter().all(|[h,s,l]| (0.0..=360.0).contains(h)
            && (0.0..=100.0).contains(s) && (-100.0..=100.0).contains(l)),"预设分级色轮超出范围");
        HalideParameterSnapshot::new(1,params,std::iter::empty())?;
        for curve in &self.curves {
            anyhow::ensure!((2..=4096).contains(&curve.len()),"曲线点数必须为 2 至 4096");
            let mut previous=-1.0;
            for &(x,y) in curve {
                anyhow::ensure!(x.is_finite() && y.is_finite() && (0.0..=1.0).contains(&x)
                    && (0.0..=1.0).contains(&y) && x>previous,"预设曲线必须有限、递增且在 0 至 1 内");
                previous=x;
            }
        }
        Ok(())
    }

    pub fn apply(&self, current: AdjustParams) -> Result<(AdjustParams,CurveBank)> {
        self.validate()?;
        let Value::Object(mut values)=serde_json::to_value(current)? else { unreachable!() };
        values.extend(self.adjustments.clone());
        let params=serde_json::from_value(Value::Object(values))?;
        Ok((params,self.curves.clone()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file=fs::File::open(path).with_context(|| format!("打开预设 {}",path.display()))?;
        anyhow::ensure!(file.metadata()?.len()<=MAX_PRESET_BYTES,"预设文件过大");
        let preset:Self=serde_json::from_reader(file).context("读取预设 JSON")?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn save(&self,path: &Path) -> Result<()> {
        self.validate()?;
        let bytes=serde_json::to_vec_pretty(self)?;
        anyhow::ensure!(bytes.len() as u64<=MAX_PRESET_BYTES,"预设文件过大");
        let parent=path.parent().context("预设路径无目录")?;
        fs::create_dir_all(parent)?;
        let temporary=parent.join(format!(".preset-{}-{}.tmp",std::process::id(),NEXT_SAVE.fetch_add(1,Ordering::Relaxed)));
        let result=(|| -> Result<()> {
            let mut file=fs::OpenOptions::new().write(true).create_new(true).open(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            fs::rename(&temporary,path)?;
            fs::File::open(parent)?.sync_all()?;
            Ok(())
        })();
        if result.is_err() { let _=fs::remove_file(&temporary); }
        result
    }
}

fn validate_values(value: &Value) -> Result<()> {
    match value {
        Value::Number(number) => anyhow::ensure!(number.as_f64().is_some_and(|v| v.is_finite() && v.abs()<=12500.0),"预设数值无效"),
        Value::Array(items) => { for item in items { validate_values(item)?; } }
        Value::Object(items) => { for item in items.values() { validate_values(item)?; } }
        Value::Bool(_) => {}
        _ => anyhow::bail!("预设只能包含编辑数值"),
    }
    Ok(())
}

pub fn directory() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .unwrap_or_default();
    PathBuf::from(home).join("PixelMaster Native/presets")
}

pub fn list() -> Result<Vec<(PathBuf,EditPreset)>> {
    let dir=directory();
    if !dir.exists() { return Ok(Vec::new()); }
    let mut files=fs::read_dir(dir)?.map(|item| item.map(|item| item.path())).collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|ext| ext=="pmpreset"));
    files.sort();
    anyhow::ensure!(files.len()<=128,"预设库超过 128 项，请整理后重试");
    Ok(files
        .into_iter()
        .filter_map(|path| EditPreset::load(&path).ok().map(|preset| (path, preset)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity() -> CurveBank { std::array::from_fn(|_| vec![(0.0,0.0),(1.0,1.0)]) }
    #[test]
    fn preset_roundtrip_preserves_destination_crop_local_and_ai_controls() {
        let source=AdjustParams { exposure:0.8,contrast:30.0,skin_smooth:70.0,lt_exposure:2.0,..Default::default() };
        let preset=EditPreset::capture("夜景".into(),source,identity()).unwrap();
        assert!(!preset.adjustments.contains_key("skinSmooth") && !preset.adjustments.contains_key("ltExposure"));
        let destination=AdjustParams { skin_smooth:20.0,lt_exposure:-1.0,
            crop:crate::crop::CropSettings { flip_h:true,..Default::default() },..Default::default() };
        let path=std::env::temp_dir().join(format!("pixelmaster-preset-{}.pmpreset",std::process::id()));
        preset.save(&path).unwrap();
        let (applied,curves)=EditPreset::load(&path).unwrap().apply(destination).unwrap();
        assert_eq!(applied.exposure,0.8);
        assert_eq!(applied.skin_smooth,20.0);
        assert_eq!(applied.lt_exposure,-1.0);
        assert_eq!(applied.crop,destination.crop);
        assert_eq!(curves,identity());
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn hostile_and_unknown_preset_data_is_rejected() {
        let mut preset=EditPreset::capture("test".into(),Default::default(),identity()).unwrap();
        preset.version=2;
        assert!(preset.validate().is_err());
        preset.version=1;
        preset.adjustments.insert("ltExposure".into(),Value::from(1.0));
        assert!(preset.validate().is_err());
        preset.adjustments.remove("ltExposure");
        preset.adjustments.insert("exposure".into(),Value::from(500.0));
        assert!(preset.validate().is_err());
        preset.adjustments.insert("exposure".into(),Value::from(0.0));
        preset.curves[0]=vec![(0.5,0.0),(0.5,1.0)];
        assert!(preset.validate().is_err());
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    #[ignore = "requires explicit GPU production pixel execution"]
    fn installed_preset_changes_production_pixels_and_matches_export() {
        use crate::RenderBackend;
        let engine=crate::WgpuBackend::new().unwrap();
        let pixels=[0x3400u16,0x3600,0x3800,0x3c00].into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>().repeat(64*48);
        engine.load_source(&crate::DecodedImage { width:64,height:48,pixels_f16:pixels,
            encoding:crate::SourceEncoding::LinearSrgb,as_shot_wb:None,format:"test".into(),exif:Default::default(),optical:None }).unwrap();
        let before=engine.render_preview_rgba(64,48,&Default::default()).unwrap().rgba;
        let mut curves=identity();
        curves[0]=vec![(0.0,0.0),(0.5,0.65),(1.0,1.0)];
        let preset=EditPreset::capture("亮调".into(),AdjustParams { exposure:0.8,contrast:10.0,..Default::default() },curves).unwrap();
        let path=std::env::temp_dir().join(format!("pixelmaster-preset-pixels-{}.pmpreset",std::process::id()));
        preset.save(&path).unwrap();
        let (params,curves)=EditPreset::load(&path).unwrap().apply(Default::default()).unwrap();
        for (channel,points) in curves.iter().enumerate() { engine.set_curve_points(channel as u8,points).unwrap(); }
        let after=engine.render_preview_rgba(64,48,&params).unwrap().rgba;
        assert_ne!(before,after,"preset must affect actual wgpu production pixels");
        assert_eq!(after,engine.export_rgba(&params).unwrap().rgba,"applied preset preview/export must match");
        for channel in 0..4 { engine.set_curve_points(channel,&identity()[channel as usize]).unwrap(); }
        assert_eq!(before,engine.export_rgba(&Default::default()).unwrap().rgba,"restoring the pre-preset edit restores source rendering");
        fs::remove_file(path).unwrap();
    }
}
