//! PixelMaster render engine — Halide product path.
//!
//! Deterministic preview/export pixels are owned by the sealed Halide worker
//! through `ProductHalideEngine` / `HalideEngine`. LibRaw decoding, JPEG
//! transport encoding, and non-pixel AI/tensor helpers remain in this crate.
//! The retired wgpu/WGSL adjustment DAG has been deleted in U7.

use anyhow::Result;

pub mod backend_selection;
pub mod decode;
pub mod halide_client;
pub mod halide_engine;
pub mod halide_params;
pub mod product_halide;
pub mod raw;
pub mod visual_regression;

pub use backend_selection::{HalideBackend, PinnedWorkerExecutable, ResolvedHalideWorker};
pub use halide_client::{
    HalideAiArtifact, HalideAiArtifactPayload, HalideAiRetryRequired, HalideClient,
    PreparedAiInput, ShutdownOutcome,
};
pub use halide_engine::HalideEngine;
pub use halide_params::{
    HalideParameterSnapshot, HalideSidecarDescriptor, HALIDE_PARAMETER_SCHEMA_REVISION,
};
pub use pm_render_contract::{RendererState, SourceRgbStatistics, SourceRgbStatisticsRegion};
pub use product_halide::{ProductExportTilePlan, ProductHalideEngine, PRODUCT_EXPORT_TILE_EDGE};

pub use decode::{
    decode_file, decode_file_with_route, linear_to_srgb, read_source_orientation,
    source_decoder_route, srgb_to_linear, thumbnail, DecodedImage, ExifInfo, SourceEncoding,
    SOURCE_DECODER_REVISION,
};
pub use raw::AsShotWb;

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AdjustParams {
    pub exposure: f32,         // EV stops, -5..5
    pub contrast: f32,         // -100..100
    pub saturation: f32,       // -100..100
    pub vibrance: f32,         // -100..100 (protects saturated pixels)
    pub highlights: f32,       // -100..100
    pub shadows: f32,          // -100..100
    pub whites: f32,           // -100..100
    pub blacks: f32,           // -100..100
    pub kelvin: f32,           // 2000..12000, 0 = use relative temperature instead
    pub temperature: f32,      // -100..100 (raster WB)
    pub tint: f32,             // -100..100 green/magenta
    pub levels_in_black: f32,  // 0..1
    pub levels_in_white: f32,  // 0..1
    pub levels_gamma: f32,     // 0.2..5
    pub levels_out_black: f32, // 0..1
    pub levels_out_white: f32, // 0..1
    pub brightness: f32,       // -100..100 亮度（gamma 枢轴，端点不动）
    pub texture: f32,          // -100..100 纹理（细尺度细节）
    pub clarity: f32,          // -100..100 清晰度（中尺度局部对比）
    pub dehaze: f32,           // -100..100 祛雾（去灰纱+饱和联动）
    // ---- 色彩编辑器（多选区，Capture One Color Editor 语义）----
    /// 4 个选区槽 × [active, hue, sat, light, hueWidth, hueSmooth, lightWidth, lightSmooth,
    ///               shiftH, shiftS, shiftL, uniform]
    pub ce_selections: [[f32; 12]; 4],
    pub ce_show_mask: f32, // 0/1 显示所选色彩范围（所有选区并集）
    // ---- 颜色分级（LR Color Grading 三轮）----
    pub cg_sh_h: f32,  // 阴影轮色相 0..360
    pub cg_sh_s: f32,  // 阴影轮饱和 0..100
    pub cg_sh_l: f32,  // 阴影明度 -100..100
    pub cg_mid_h: f32, // 中间调轮色相
    pub cg_mid_s: f32,
    pub cg_mid_l: f32,
    pub cg_hi_h: f32, // 高光轮色相
    pub cg_hi_s: f32,
    pub cg_hi_l: f32,
    pub cg_blend: f32,   // 混合 0..100（区域重叠度）
    pub cg_balance: f32, // 平衡 -100..100（中间调轴心偏移）
    // ---- 校准（LR Calibration：三原色色度调整）----
    pub calib_rh: f32, // 红原色色相 -100..100（绕白点旋转 ±30°）
    pub calib_rs: f32, // 红原色饱和 -100..100
    pub calib_gh: f32,
    pub calib_gs: f32,
    pub calib_bh: f32,
    pub calib_bs: f32,
    // ---- 局部影调（实例 x 语义蒙版内的影调链）----
    pub lt_mask: f32,     // 0=off 1=all people 2=background 3..6=person slot 0..3
    pub lt_semantic: f32, // 0=whole person 1=face skin 2=all skin 3=clothes 4=hair
    pub lt_exposure: f32, // -5..5
    pub lt_contrast: f32, // -100..100
    pub lt_brightness: f32,
    pub lt_highlights: f32,
    pub lt_shadows: f32,
    pub lt_whites: f32,
    pub lt_blacks: f32,
    pub lt_texture: f32,
    pub lt_clarity: f32,
    pub lt_dehaze: f32,
    pub lt_vibrance: f32,
    pub lt_saturation: f32,
    pub sharpen: f32,              // 0..150 (LR 量程)
    pub noise_reduction: f32,      // 0..100 噪点消除（亮度）
    pub sharpen_radius: f32,       // 0.5..3 锐化半径
    pub sharpen_detail: f32,       // 0..100 细节（低=只锐化强边缘）
    pub color_noise: f32,          // 0..100 减少杂色（色度降噪）
    pub grain_amount: f32,         // 0..100
    pub grain_size: f32,           // 0.2..4
    pub vignette: f32,             // -100..100
    pub vignette_mid: f32,         // 0..100
    pub distortion: f32,           // -100..100
    pub chromatic_aberration: f32, // -100..100
    pub keystone_v: f32,           // -100..100
    pub keystone_h: f32,           // -100..100
    pub rotate: f32,               // degrees
    pub zoom: f32,                 // >= 0.05
    pub pan_x: f32,                // UV offset, source fraction (-0.5..0.5 useful)
    pub pan_y: f32,
    pub apply_curve: f32,  // 1=apply tone curves, 0=skip (reference underlay)
    pub skin_smooth: f32,  // 0..100 磨皮（频分，脸区蒙版）
    pub active_face: f32,  // -1 = all faces, else face index
    pub blemish: f32,      // 0..100 祛斑祛痘（负向高频抑制）
    pub keep_texture: f32, // 0..100 质感保留（暗部保护）
    pub deoil: f32,        // 0..100 祛油光（正向高频+高光收敛）
    pub skin_texture: f32, // -100..100 纹理度（高频增益）
    pub skin_glow: f32,    // 0..100 光泽度
    pub skin_whiten: f32,  // 0..100 美白
    pub skin_ruddy: f32,   // 0..100 红润
    pub face_bright: f32,  // 0..100 面部提亮（高光保护）
    pub face_skin_uniform: f32, // 0..100 面部肤色统一
    pub body_skin_uniform: f32, // 0..100 身体肤色统一
    pub dark_circle: f32,  // 0..100 祛黑眼圈
    pub teeth_white: f32,  // 0..100 牙齿美白
    pub eye_bright: f32,   // 0..100 亮眼
    pub eye_red: f32,      // 0..100 祛红血丝
    pub face_slim: f32,    // -100..100 瘦脸
    pub face_small: f32,   // -100..100 小脸
    pub v_face: f32,       // -100..100 V脸
    pub chin_len: f32,     // -100..100 下巴长短
    pub chin_sharp: f32,   // -100..100 尖下巴
    pub eye_size: f32,     // -100..100 大眼
    pub eye_dist: f32,     // -100..100 眼距
    pub nose_size: f32,    // -100..100 鼻子大小
    pub mouth_size: f32,   // -100..100 嘴巴大小
    pub mouth_width: f32,  // -100..100 嘴宽
    /// 8 hue sectors (red, orange, yellow, green, aqua, blue, purple, magenta)
    /// x: hue shift -100..100, y: saturation -100..100, z: luminance -100..100
    pub hsl: [[f32; 3]; 8],
    /// per-channel levels (R,G,B): [in_black, in_white, gamma, out_black, out_white]
    pub levels_rgb: [[f32; 5]; 3],
}

impl Default for AdjustParams {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            kelvin: 0.0,
            temperature: 0.0,
            tint: 0.0,
            levels_in_black: 0.0,
            levels_in_white: 1.0,
            levels_gamma: 1.0,
            levels_out_black: 0.0,
            levels_out_white: 1.0,
            brightness: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            ce_selections: [[0.0; 12]; 4],
            ce_show_mask: 0.0,
            cg_sh_h: 220.0,
            cg_sh_s: 0.0,
            cg_sh_l: 0.0,
            cg_mid_h: 0.0,
            cg_mid_s: 0.0,
            cg_mid_l: 0.0,
            cg_hi_h: 40.0,
            cg_hi_s: 0.0,
            cg_hi_l: 0.0,
            cg_blend: 50.0,
            cg_balance: 0.0,
            calib_rh: 0.0,
            calib_rs: 0.0,
            calib_gh: 0.0,
            calib_gs: 0.0,
            calib_bh: 0.0,
            calib_bs: 0.0,
            lt_mask: 0.0,
            lt_semantic: 0.0,
            lt_exposure: 0.0,
            lt_contrast: 0.0,
            lt_brightness: 0.0,
            lt_highlights: 0.0,
            lt_shadows: 0.0,
            lt_whites: 0.0,
            lt_blacks: 0.0,
            lt_texture: 0.0,
            lt_clarity: 0.0,
            lt_dehaze: 0.0,
            lt_vibrance: 0.0,
            lt_saturation: 0.0,
            sharpen: 0.0,
            noise_reduction: 0.0,
            sharpen_radius: 1.0,
            sharpen_detail: 25.0,
            color_noise: 0.0,
            grain_amount: 0.0,
            grain_size: 1.0,
            vignette: 0.0,
            vignette_mid: 50.0,
            distortion: 0.0,
            chromatic_aberration: 0.0,
            keystone_v: 0.0,
            keystone_h: 0.0,
            rotate: 0.0,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            apply_curve: 1.0,
            skin_smooth: 0.0,
            active_face: -1.0,
            blemish: 0.0,
            keep_texture: 50.0,
            deoil: 0.0,
            skin_texture: 0.0,
            skin_glow: 0.0,
            skin_whiten: 0.0,
            skin_ruddy: 0.0,
            face_bright: 0.0,
            face_skin_uniform: 0.0,
            body_skin_uniform: 0.0,
            dark_circle: 0.0,
            teeth_white: 0.0,
            eye_bright: 0.0,
            eye_red: 0.0,
            face_slim: 0.0,
            face_small: 0.0,
            v_face: 0.0,
            chin_len: 0.0,
            chin_sharp: 0.0,
            eye_size: 0.0,
            eye_dist: 0.0,
            nose_size: 0.0,
            mouth_size: 0.0,
            mouth_width: 0.0,
            hsl: [[0.0; 3]; 8],
            levels_rgb: [[0.0, 1.0, 1.0, 0.0, 1.0]; 3],
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub enum CurvePreset {
    #[default]
    Linear,
    SCurve,
    Fade,
}

impl CurvePreset {
    pub fn from_str(s: &str) -> Self {
        match s {
            "s" | "scurve" => Self::SCurve,
            "fade" => Self::Fade,
            _ => Self::Linear,
        }
    }
}

pub struct Frame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// wall time of render + final RGBA8 readback, milliseconds
    pub gpu_ms: f64,
    /// mipmap level used for this render (0 = full resolution)
    pub mip: u32,
}

/// Pure-Rust JPEG encode (default). Adequate for M0; the SIMD turbo path
/// stays available behind the `turbo` cargo feature if ever needed.
pub fn encode_jpeg(frame: &Frame, quality: u8) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let mut buf = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut buf, quality);
    encoder.encode(
        &frame.rgba,
        frame.width as u16,
        frame.height as u16,
        jpeg_encoder::ColorType::Rgba,
    )?;
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Optional SIMD encoder (feature `turbo`).
#[cfg(feature = "turbo")]
pub fn encode_jpeg_turbo(frame: &Frame, quality: i32) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let image = turbojpeg::Image {
        pixels: frame.rgba.as_slice(),
        width: frame.width as usize,
        pitch: frame.width as usize * 4,
        height: frame.height as usize,
        format: turbojpeg::PixelFormat::RGBA,
    };
    let buf = turbojpeg::compress(image, quality, turbojpeg::Subsamp::Sub2x2)?;
    Ok((buf.to_vec(), t0.elapsed().as_secs_f64() * 1000.0))
}

/// LR Calibration：三原色色度调整 → 线性 sRGB 3×3 变换矩阵。
/// 原色 xy 绕 D65 白点旋转（色相）/ 沿径向缩放（饱和），重解列缩放保持白点不动。
/// 返回 (行主序矩阵, 启用标志)。
pub(crate) fn calibration_matrix(p: &AdjustParams) -> ([[f32; 3]; 3], f32) {
    const PRIM: [[f32; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]; // sRGB R/G/B xy
    const W: [f32; 2] = [0.31271, 0.32902]; // D65
    const XYZ2SRGB: [[f32; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969266, 1.8760108, 0.041556],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let hs = [p.calib_rh, p.calib_gh, p.calib_bh];
    let ss = [p.calib_rs, p.calib_gs, p.calib_bs];
    if hs.iter().chain(ss.iter()).all(|v| v.abs() < 1e-4) {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    }
    // 修改后的原色 xy → XYZ（Y=1），作为矩阵列
    let mut cols = [[0.0f32; 3]; 3]; // [primary][xyz]
    for i in 0..3 {
        let dx = PRIM[i][0] - W[0];
        let dy = PRIM[i][1] - W[1];
        let ang = hs[i] / 100.0 * 30.0f32.to_radians();
        let (sin, cos) = ang.sin_cos();
        let scale = (1.0 + ss[i] / 100.0 * 0.7).max(0.05);
        let x = W[0] + (dx * cos - dy * sin) * scale;
        let y = (W[1] + (dx * sin + dy * cos) * scale).max(0.001);
        cols[i] = [x / y, 1.0, (1.0 - x - y) / y];
    }
    // P（列为原色 XYZ）
    let pmat = [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ];
    // 白点 XYZ
    let wxyz = [W[0] / W[1], 1.0, (1.0 - W[0] - W[1]) / W[1]];
    // 3x3 逆（伴随矩阵）
    let inv = |m: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let id = 1.0 / det;
        [
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
            ],
        ]
    };
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let mut r = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        r
    };
    let pinv = inv(pmat);
    let s = [
        pinv[0][0] * wxyz[0] + pinv[0][1] * wxyz[1] + pinv[0][2] * wxyz[2],
        pinv[1][0] * wxyz[0] + pinv[1][1] * wxyz[1] + pinv[1][2] * wxyz[2],
        pinv[2][0] * wxyz[0] + pinv[2][1] * wxyz[1] + pinv[2][2] * wxyz[2],
    ];
    let scaled = [
        [pmat[0][0] * s[0], pmat[0][1] * s[1], pmat[0][2] * s[2]],
        [pmat[1][0] * s[0], pmat[1][1] * s[1], pmat[1][2] * s[2]],
        [pmat[2][0] * s[0], pmat[2][1] * s[1], pmat[2][2] * s[2]],
    ];
    // `scaled` already maps RGB coefficients through the adjusted primaries into XYZ.
    // Mapping it back to sRGB is sufficient; multiplying SRGB2XYZ again would apply the
    // source color-space transform twice and move the neutral axis.
    (mul(XYZ2SRGB, scaled), 1.0)
}
