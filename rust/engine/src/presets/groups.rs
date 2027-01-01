//! Membership of global adjustments and portrait groups in modular presets.
use super::{adjustment_members, beauty_group_for_key, clothes, identity_curves, AdjustParams, CurveBank};

pub(super) const AI_DENOISE: &str = "aiDenoiseAmount";

/// A raster photo cannot supply or receive a sensor-space denoise value.
pub(super) fn applies_to_photo(key: &str, is_raw: bool) -> bool {
    is_raw || key != AI_DENOISE
}

/// Bitmask selecting which parameter groups to capture into a modular preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresetGroups(u32);

impl PresetGroups {
    pub const NONE: Self = Self(0);
    // Color / Global Edit groups
    pub const TONE: Self = Self(1 << 0);
    pub const COLOR: Self = Self(1 << 1);
    pub const CURVES: Self = Self(1 << 2);
    pub const DETAIL: Self = Self(1 << 3);
    pub const EFFECTS: Self = Self(1 << 4);
    /// Optical lens correction (`lensAutoCrop`, `lensProfileMode`, `distortion`, etc.).
    /// Deliberately excluded from `DEFAULT_COLOR` so color presets never shift framing/coordinates.
    pub const LENS: Self = Self(1 << 5);
    // Portrait Beauty groups
    pub const BLEMISH: Self = Self(1 << 6);
    pub const SKIN: Self = Self(1 << 7);
    pub const RESHAPE: Self = Self(1 << 8);
    pub const EYES_TEETH: Self = Self(1 << 9);
    pub const MAKEUP_HAIR: Self = Self(1 << 10);
    pub const BODY_CLOTHES: Self = Self(1 << 11);

    pub const DEFAULT_COLOR: Self = Self(
        Self::TONE.0 | Self::COLOR.0 | Self::CURVES.0 | Self::DETAIL.0 | Self::EFFECTS.0,
    );
    pub const ALL_COLOR: Self = Self(Self::DEFAULT_COLOR.0 | Self::LENS.0);
    pub const ALL_BEAUTY: Self = Self(
        Self::BLEMISH.0
            | Self::SKIN.0
            | Self::RESHAPE.0
            | Self::EYES_TEETH.0
            | Self::MAKEUP_HAIR.0
            | Self::BODY_CLOTHES.0,
    );
    pub const ALL_SAFE: Self = Self(Self::DEFAULT_COLOR.0 | Self::ALL_BEAUTY.0);

    pub const COLOR_ITEMS: &'static [(Self, &'static str, &'static str)] = &[
        (Self::TONE, "影调", "曝光、对比度、高光/阴影、清晰、去雾与影调映射"),
        (Self::COLOR, "色彩与白平衡", "色温色调、白平衡算法、饱和度、HSL、色彩分级、点颜色、校准与配置"),
        (Self::CURVES, "曲线", "RGB 主曲线与参数曲线"),
        (Self::DETAIL, "细节与颗粒", "锐化、降噪、RAW 原生降噪、纹理与胶片颗粒"),
        (Self::EFFECTS, "暗角与光效", "暗角、胶片褪色、高光柔光、色散、径向模糊与景深虚化"),
        (Self::LENS, "镜头光学矫正", "含祛紫绿边、自动裁切和畸变矫正，默认不勾选"),
    ];

    pub const BEAUTY_ITEMS: &'static [(Self, &'static str, &'static str)] = &[
        (Self::BLEMISH, "祛除瑕疵", "祛斑祛痘、祛痣、祛油光、黑眼圈、眼袋、面部祛纹、身体祛瑕"),
        (Self::SKIN, "磨皮与肤色", "中性灰、质感/高低频磨皮、皮肤质感、肤色统一、肤色选择、美白红润"),
        (Self::RESHAPE, "面部重塑", "脸型预设、瘦脸、五官微调、3D 塑颜、对称液化"),
        (Self::EYES_TEETH, "表情、眼神与美牙", "微笑嘴角、牙齿美化、眼睛对称、亮眼、红血丝、眼神光"),
        (Self::MAKEUP_HAIR, "妆容与美发", "立体妆容、主题/口红/腮红/美瞳、发缝/碎发、柔顺、发色"),
        (Self::BODY_CLOTHES, "全身美型与去褶", "AI 塑形、长腿瘦腰、手足美化、衣物去褶皱"),
    ];

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0 && other.0 != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    #[inline]
    pub fn set(&mut self, other: Self, enabled: bool) {
        if enabled {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }

    #[inline]
    pub const fn has_color(self) -> bool {
        (self.0 & Self::ALL_COLOR.0) != 0
    }

    #[inline]
    pub const fn has_beauty(self) -> bool {
        (self.0 & Self::ALL_BEAUTY.0) != 0
    }

    /// Detects which modular groups have been modified relative to a neutral photo baseline.
    pub fn modified_on(params: &AdjustParams, curves: &CurveBank, is_raw: bool) -> Self {
        let base = crate::project::edit_baseline(is_raw);
        let Ok(cur_map) = adjustment_members(params) else {
            return Self::NONE;
        };
        let Ok(base_map) = adjustment_members(&base) else {
            return Self::NONE;
        };
        let mut out = Self::NONE;
        if params.clothes_differ(&base) {
            out.insert(Self::BODY_CLOTHES);
        }
        for (key, value) in &cur_map {
            if clothes::is_key(key) || !applies_to_photo(key, is_raw) {
                continue;
            }
            let changed = match base_map.get(key) {
                Some(default_val) => default_val != value,
                None => !value.is_null(),
            };
            if !changed {
                continue;
            }
            if let Some(g) = Self::for_adjustment(key) {
                out.insert(g);
            } else if let Some(g) = beauty_group_for_key(key) {
                out.insert(g);
            }
        }
        if *curves != identity_curves() {
            out.insert(Self::CURVES);
        }
        out
    }

    pub fn summary_labels(self) -> Vec<&'static str> {
        let mut labels = Vec::new();
        for &(g, name, _) in Self::COLOR_ITEMS.iter().chain(Self::BEAUTY_ITEMS.iter()) {
            if self.contains(g) {
                labels.push(name);
            }
        }
        labels
    }

    /// Group of an eligible, non-portrait adjustment in a modular preset.
    /// The batch editor may split or exclude groups for cross-photo safety.
    pub fn for_adjustment(key: &str) -> Option<Self> {
        Some(match key {
            "toneMappingMode" => Self::TONE,
            "wbModelVersion" | "calibrationVersion" => Self::COLOR,
            AI_DENOISE | "grainVersion" => Self::DETAIL,
            "lensBlurAmount" | "lensBlurFocus" | "lensBlurRange" | "lensBlurCatseye" => {
                Self::EFFECTS
            }
            "defringeAmount" => Self::LENS,
            _ => return Self::for_legacy_style(key),
        })
    }

    /// Built-ins and XMP are assembled from a neutral recipe. Keep their original
    /// coverage so unrelated defaults never reset an existing edit.
    pub(super) fn for_legacy_style(key: &str) -> Option<Self> {
        Some(match key {
            "exposure" | "contrast" | "brightness" | "highlights" | "shadows" | "whites"
            | "blacks" | "clarity" | "dehaze" | "levelsInBlack" | "levelsInWhite"
            | "levelsGamma" | "levelsOutBlack" | "levelsOutWhite" | "hdrEnabled"
            | "hdrMaxEv" | "sdrBrightness" | "sdrContrast" | "sdrHighlights" | "sdrShadows"
            | "sdrWhites" | "sdrClarity" => Self::TONE,
            "kelvin" | "temperature" | "tint" | "vibrance" | "saturation" | "hsl"
            | "bwEnabled" | "bwMix" | "colorGrading" | "gradingBlending" | "gradingBalance"
            | "profileId" | "profileAmount" | "globalLutId" | "globalLutStrength"
            | "globalLutColorSpace" | "colorMatchStats" | "colorMatchStrength" | "colorMatchTone"
            | "colorMatchColor" | "colorMatchSkinProtect" | "creativeLookId"
            | "creativeLookStrength" | "creativeLookIlluminant" | "pointCount" | "pointColors"
            | "calibRh" | "calibRs" | "calibGh" | "calibGs" | "calibBh" | "calibBs" => Self::COLOR,
            "applyCurve" | "parametricRegions" | "parametricSplits" => Self::CURVES,
            "texture" | "grainAmount" | "grainSize" | "grainRoughness" | "sharpen"
            | "sharpenRadius" | "sharpenDetail" | "sharpenMasking" | "noiseReduction"
            | "noiseReductionDetail" | "noiseReductionContrast" | "colorNoise"
            | "colorNoiseDetail" | "colorNoiseSmoothness" => Self::DETAIL,
            "vignette" | "vignetteMid" | "vignetteStyle" | "vignetteFeather"
            | "vignetteRoundness" | "vignetteHighlights" | "fade" | "softGlow"
            | "colorDispersion" | "radialBlur" => Self::EFFECTS,
            "lensProfileMode" | "lensDistortionAmount" | "lensTcaAmount" | "lensVignetteAmount"
            | "lensAutoCrop" | "distortion" | "chromaticAberration" => Self::LENS,
            _ => return None,
        })
    }
}

/// Legacy v1 also stores the now hidden portrait blur control.
pub(super) fn edit_key(key: &str) -> bool {
    key == "portraitBlur" || PresetGroups::for_adjustment(key).is_some()
}
