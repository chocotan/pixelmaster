//! PixelMaster render engine — M0.
//!
//! Single-GPU-stack pipeline: wgpu renders the adjustment DAG offscreen
//! (mipmap pyramid -> basic adjust -> HSL -> tone curve LUT), the finished
//! frame is read back and encoded for transport to the WebView.
//! The WebView never touches pixels; pixel data never crosses JSON IPC.

use anyhow::{Context, Result};

pub mod decode;
pub mod halide_client;
pub mod halide_engine;
pub mod halide_params;
pub mod raw;
pub mod shader;

pub use halide_client::{
    HalideAiArtifact, HalideAiArtifactPayload, HalideAiRetryRequired, HalideClient,
    PreparedAiInput, ShutdownOutcome,
};
pub use halide_engine::HalideEngine;
pub use halide_params::{
    HalideParameterSnapshot, HalideSidecarDescriptor, HALIDE_PARAMETER_SCHEMA_REVISION,
};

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
    // ---- 局部影调（主体/背景蒙版内的影调链）----
    pub lt_mask: f32,     // 0=off 1=主体 2=背景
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
    /// wall time of GPU submit + readback wait, milliseconds
    pub gpu_ms: f64,
    /// mipmap level used for this render (0 = full resolution)
    pub mip: u32,
}

#[derive(Debug, Clone)]
pub struct InpaintPatch {
    /// Source-image pixel rect: x, y, width, height.
    pub rect: [u32; 4],
    pub rgba: Vec<u8>,
}

const MAX_INPAINT_PATCHES: usize = 16;
const MAX_INPAINT_ATLAS: u32 = 2048;

struct DehazeMap {
    _raw_texture: wgpu::Texture,
    raw_view: wgpu::TextureView,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

struct Source {
    texture: wgpu::Texture,
    views: Vec<wgpu::TextureView>,
    width: u32,
    height: u32,
    linear: bool,
    ambient: [f32; 3],
    as_shot_wb: Option<AsShotWb>,
    dehaze_map: DehazeMap,
}

struct InpaintGpu {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    metadata: wgpu::Buffer,
}

struct WarpField {
    raw_texture: wgpu::Texture,
    raw_view: wgpu::TextureView,
    final_texture: wgpu::Texture,
    final_view: wgpu::TextureView,
    width: u32,
    height: u32,
}

#[derive(PartialEq)]
struct WarpCacheKey {
    source_generation: u64,
    source_width: u32,
    source_height: u32,
    anchors: Vec<u8>,
    faces: Vec<u8>,
}

#[derive(Default)]
struct WarpCache {
    key: Option<WarpCacheKey>,
    generation: u64,
}

pub struct Engine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adjust_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    warp_mls_pipeline: wgpu::ComputePipeline,
    warp_validate_pipeline: wgpu::ComputePipeline,
    warp_apply_pipeline: wgpu::ComputePipeline,
    dehaze_coarse_pipeline: wgpu::ComputePipeline,
    dehaze_refine_pipeline: wgpu::ComputePipeline,
    adjust_bgl: wgpu::BindGroupLayout,
    downsample_bgl: wgpu::BindGroupLayout,
    warp_mls_bgl: wgpu::BindGroupLayout,
    warp_validate_bgl: wgpu::BindGroupLayout,
    warp_apply_bgl: wgpu::BindGroupLayout,
    dehaze_coarse_bgl: wgpu::BindGroupLayout,
    dehaze_refine_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    lut_texture: wgpu::Texture,
    face_buffer: wgpu::Buffer,
    /// semantic mask (R=skin G=teeth B=eyes A=lips), 1x1 zero when absent
    mask_tex: std::sync::RwLock<(wgpu::Texture, wgpu::TextureView)>,
    /// SCHP exposed body skin: RGBA contains up to four person instances.
    body_mask_tex: std::sync::RwLock<(wgpu::Texture, wgpu::TextureView)>,
    /// 0=absent, 1=legacy union in R, 2=per-person RGBA instances.
    body_mask_mode: std::sync::atomic::AtomicU8,
    /// Face index associated with each RGBA body channel.
    body_slot_faces: std::sync::Mutex<[i32; 4]>,
    /// Source-coordinate LaMa patches packed into a bounded display-sRGB atlas.
    inpaint_gpu: std::sync::RwLock<InpaintGpu>,
    anchor_buffer: wgpu::Buffer,
    anchor_active: std::sync::atomic::AtomicBool,
    face_bytes: std::sync::Mutex<Vec<u8>>,
    warp_field: std::sync::RwLock<WarpField>,
    warp_confidence_buffer: wgpu::Buffer,
    warp_cache: std::sync::Mutex<WarpCache>,
    source_generation: std::sync::atomic::AtomicU64,
    dehaze_generation: std::sync::atomic::AtomicU64,
    src: std::sync::RwLock<Option<Source>>,
    /// curve control points: 0=master(RGB) 1=R 2=G 3=B
    curve_points: std::sync::Mutex<[Vec<(f32, f32)>; 4]>,
}

const MAX_LEVELS: u32 = 6; // 1/1 through 1/32
const PARAMS_UNIFORM_BYTES: usize = 848;
const MASK_FLAG_OFFSET: usize = 16 * 11; // b7.x
const WARP_FLAG_OFFSET: usize = 16 * 13 + 12; // b9.w
const BODY_MASK_FLAG_OFFSET: usize = 16 * 14 + 12; // b10.w
const SOURCE_LINEAR_FLAG_OFFSET: usize = 16 * 45 + 12; // b19.w
const MIP_DETAIL_SCALE_OFFSET: usize = 16 * 44 + 12; // b18.w
const AMBIENT_OFFSET: usize = 16 * 52 + 4; // b26.yzw
const MAX_FACES: usize = 8;
const FACE_PUBLIC_FLOATS: usize = 32;
const FACE_GPU_FLOATS: usize = 36;
const FACE_BODY_SLOT_FIELD: usize = 32;

impl Engine {
    pub async fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("no suitable GPU adapter")?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await?;

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // curve LUT: 256x1 rgba16float
        let lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("curve-lut"),
            size: wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // --- adjust pipeline ---
        let adjust_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("adjust"),
            source: wgpu::ShaderSource::Wgsl(shader::ADJUST.into()),
        });
        let adjust_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("adjust-bgl"),
            entries: &[
                texture_entry(0),
                sampler_entry(1),
                uniform_entry(2),
                texture_entry(3),
                texture_entry(4),
                texture_entry(5),
                texture_entry(7),
                texture_entry(8),
                texture_entry(9),
                texture_entry(10),
                texture_entry(12),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let adjust_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("adjust-pl"),
            bind_group_layouts: &[&adjust_bgl],
            push_constant_ranges: &[],
        });
        let adjust_pipeline = make_pipeline(
            &device,
            &adjust_pl,
            &adjust_shader,
            "adjust-pipe",
            wgpu::TextureFormat::Rgba8Unorm,
        );

        // --- cached similarity-MLS warp field + Jacobian validation ---
        let warp_mls_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp-mls"),
            source: wgpu::ShaderSource::Wgsl(shader::WARP_MLS.into()),
        });
        let warp_validate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp-validate"),
            source: wgpu::ShaderSource::Wgsl(shader::WARP_VALIDATE.into()),
        });
        let warp_apply_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp-apply"),
            source: wgpu::ShaderSource::Wgsl(shader::WARP_APPLY.into()),
        });
        let storage_read_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_write_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let storage_rw_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture_read_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let warp_mls_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("warp-mls-bgl"),
            entries: &[
                storage_read_entry(0),
                storage_read_entry(1),
                storage_write_entry(2),
            ],
        });
        let warp_mls_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp-mls-pl"),
            bind_group_layouts: &[&warp_mls_bgl],
            push_constant_ranges: &[],
        });
        let warp_mls_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("warp-mls-pipeline"),
            layout: Some(&warp_mls_pl),
            module: &warp_mls_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let warp_validate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("warp-validate-bgl"),
            entries: &[texture_read_entry(0), storage_rw_entry(1)],
        });
        let warp_validate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp-validate-pl"),
            bind_group_layouts: &[&warp_validate_bgl],
            push_constant_ranges: &[],
        });
        let warp_validate_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("warp-validate-pipeline"),
                layout: Some(&warp_validate_pl),
                module: &warp_validate_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let warp_apply_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("warp-apply-bgl"),
            entries: &[
                texture_read_entry(0),
                storage_rw_entry(1),
                storage_write_entry(2),
            ],
        });
        let warp_apply_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp-apply-pl"),
            bind_group_layouts: &[&warp_apply_bgl],
            push_constant_ranges: &[],
        });
        let warp_apply_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("warp-apply-pipeline"),
                layout: Some(&warp_apply_pl),
                module: &warp_apply_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // --- source-relative dehaze analysis ---
        let dehaze_coarse_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dehaze-coarse"),
            source: wgpu::ShaderSource::Wgsl(shader::DEHAZE_COARSE.into()),
        });
        let dehaze_refine_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dehaze-refine"),
            source: wgpu::ShaderSource::Wgsl(shader::DEHAZE_REFINE.into()),
        });
        let compute_uniform_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let dehaze_coarse_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dehaze-coarse-bgl"),
            entries: &[
                texture_read_entry(0),
                compute_uniform_entry(1),
                storage_write_entry(2),
            ],
        });
        let dehaze_coarse_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dehaze-coarse-pl"),
            bind_group_layouts: &[&dehaze_coarse_bgl],
            push_constant_ranges: &[],
        });
        let dehaze_coarse_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dehaze-coarse-pipeline"),
                layout: Some(&dehaze_coarse_pl),
                module: &dehaze_coarse_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let dehaze_refine_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dehaze-refine-bgl"),
            entries: &[texture_read_entry(0), storage_write_entry(1)],
        });
        let dehaze_refine_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dehaze-refine-pl"),
            bind_group_layouts: &[&dehaze_refine_bgl],
            push_constant_ranges: &[],
        });
        let dehaze_refine_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dehaze-refine-pipeline"),
                layout: Some(&dehaze_refine_pl),
                module: &dehaze_refine_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        // --- downsample pipeline ---
        let ds_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("downsample"),
            source: wgpu::ShaderSource::Wgsl(shader::DOWNSAMPLE.into()),
        });
        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ds-bgl"),
            entries: &[texture_entry(0), sampler_entry(1)],
        });
        let ds_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ds-pl"),
            bind_group_layouts: &[&downsample_bgl],
            push_constant_ranges: &[],
        });
        let downsample_pipeline = make_pipeline(
            &device,
            &ds_pl,
            &ds_shader,
            "ds-pipe",
            wgpu::TextureFormat::Rgba16Float,
        );

        let mask_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mask"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &mask_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let mask_view = mask_texture.create_view(&Default::default());
        let body_mask_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("body-mask"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &body_mask_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let body_mask_view = body_mask_texture.create_view(&Default::default());
        let inpaint_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inpaint-atlas-empty"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let inpaint_view = inpaint_texture.create_view(&Default::default());
        let inpaint_patch_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inpaint-patches"),
            size: (MAX_INPAINT_PATCHES * 8 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &inpaint_patch_buffer,
            0,
            &vec![0u8; MAX_INPAINT_PATCHES * 8 * 4],
        );
        let face_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("faces"),
            size: (MAX_FACES * FACE_GPU_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let anchor_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("anchors"),
            size: 8 * 64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let warp_confidence_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-confidence"),
            size: 8 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let warp_field = create_warp_field(&device, 1, 1);
        let engine = Self {
            device,
            queue,
            adjust_pipeline,
            downsample_pipeline,
            warp_mls_pipeline,
            warp_validate_pipeline,
            warp_apply_pipeline,
            dehaze_coarse_pipeline,
            dehaze_refine_pipeline,
            adjust_bgl,
            downsample_bgl,
            warp_mls_bgl,
            warp_validate_bgl,
            warp_apply_bgl,
            dehaze_coarse_bgl,
            dehaze_refine_bgl,
            sampler,
            lut_texture,
            face_buffer,
            mask_tex: std::sync::RwLock::new((mask_texture, mask_view)),
            body_mask_tex: std::sync::RwLock::new((body_mask_texture, body_mask_view)),
            body_mask_mode: std::sync::atomic::AtomicU8::new(0),
            body_slot_faces: std::sync::Mutex::new([-1; 4]),
            inpaint_gpu: std::sync::RwLock::new(InpaintGpu {
                _texture: inpaint_texture,
                view: inpaint_view,
                metadata: inpaint_patch_buffer,
            }),
            anchor_buffer,
            anchor_active: std::sync::atomic::AtomicBool::new(false),
            face_bytes: std::sync::Mutex::new(vec![0u8; MAX_FACES * FACE_PUBLIC_FLOATS * 4]),
            warp_field: std::sync::RwLock::new(warp_field),
            warp_confidence_buffer,
            warp_cache: std::sync::Mutex::new(WarpCache::default()),
            source_generation: std::sync::atomic::AtomicU64::new(0),
            dehaze_generation: std::sync::atomic::AtomicU64::new(0),
            src: std::sync::RwLock::new(None),
            curve_points: std::sync::Mutex::new([
                vec![(0.0, 0.0), (1.0, 1.0)],
                vec![(0.0, 0.0), (1.0, 1.0)],
                vec![(0.0, 0.0), (1.0, 1.0)],
                vec![(0.0, 0.0), (1.0, 1.0)],
            ]),
        };
        engine.set_curve(CurvePreset::Linear);
        Ok(engine)
    }

    /// Spike helper: synthetic 16-bit source (skin-tone gradient).
    pub async fn new_synthetic(w: u32, h: u32) -> Result<Self> {
        let engine = Self::new().await?;
        let mut pixels = Vec::with_capacity((w * h * 8) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let dx = u - 0.5;
                let dy = v - 0.42;
                let skin = ((dx * dx * 3.0 + dy * dy * 5.0) < 0.06) as u32 as f32;
                let rgb = [
                    (0.35 + 0.5 * u + skin * 0.35).min(1.0),
                    (0.25 + 0.4 * v + skin * 0.22).min(1.0),
                    (0.30 + 0.3 * (1.0 - v) + skin * 0.12).min(1.0),
                    1.0f32,
                ];
                for c in rgb {
                    pixels.extend_from_slice(&half::f16::from_f32(c).to_le_bytes());
                }
            }
        }
        engine.load_source_pixels(w, h, &pixels);
        Ok(engine)
    }

    /// Load a decoded image as the new source, building the mipmap pyramid.
    pub fn load_source(&self, img: &DecodedImage) {
        self.load_source_encoded(
            img.width,
            img.height,
            &img.pixels_f16,
            img.is_linear(),
            img.as_shot_wb,
        );
    }

    /// Load display-encoded sRGB pixels. Existing synthetic/raster callers retain this contract.
    pub fn load_source_pixels(&self, width: u32, height: u32, pixels_f16: &[u8]) {
        self.load_source_encoded(width, height, pixels_f16, false, None);
    }

    /// Load linear-light sRGB pixels, primarily for decoded RAW sources and tests.
    pub fn load_source_pixels_linear(&self, width: u32, height: u32, pixels_f16: &[u8]) {
        self.load_source_encoded(width, height, pixels_f16, true, None);
    }

    fn load_source_encoded(
        &self,
        width: u32,
        height: u32,
        pixels_f16: &[u8],
        linear: bool,
        as_shot_wb: Option<AsShotWb>,
    ) {
        let levels = mip_levels(width, height);
        let ambient = estimate_ambient(pixels_f16, width, height, linear);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("src"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels_f16,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let views: Vec<_> = (0..levels)
            .map(|i| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: i,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        // build pyramid: level i <- level i-1
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for i in 1..levels {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ds-bg"),
                layout: &self.downsample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&views[(i - 1) as usize]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ds-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &views[i as usize],
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        let dehaze_map = self.build_dehaze_map(&views, width, height, ambient, linear);

        *self.src.write().unwrap() = Some(Source {
            texture,
            views,
            width,
            height,
            linear,
            ambient,
            as_shot_wb,
            dehaze_map,
        });
        self.source_generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.anchor_active
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.warp_cache.lock().unwrap().key = None;
        let _ = self.set_inpaint_patches(&[]);
    }

    fn build_dehaze_map(
        &self,
        views: &[wgpu::TextureView],
        source_width: u32,
        source_height: u32,
        ambient: [f32; 3],
        source_linear: bool,
    ) -> DehazeMap {
        let mip = dehaze_source_mip(source_width, source_height, views.len() as u32);
        let width = (source_width >> mip).max(1);
        let height = (source_height >> mip).max(1);
        let map = create_dehaze_map(&self.device, width, height);
        let meta = [
            srgb_to_linear(ambient[0]),
            srgb_to_linear(ambient[1]),
            srgb_to_linear(ambient[2]),
            if source_linear { 1.0 } else { 0.0 },
        ];
        let mut meta_bytes = Vec::with_capacity(16);
        for value in meta {
            meta_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let meta_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dehaze-meta"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&meta_buffer, 0, &meta_bytes);
        let coarse_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dehaze-coarse-bg"),
            layout: &self.dehaze_coarse_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[mip as usize]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&map.raw_view),
                },
            ],
        });
        let refine_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dehaze-refine-bg"),
            layout: &self.dehaze_refine_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&map.raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&map.view),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dehaze-analysis-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dehaze-coarse-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dehaze_coarse_pipeline);
            pass.set_bind_group(0, &coarse_bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dehaze-refine-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dehaze_refine_pipeline);
            pass.set_bind_group(0, &refine_bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        self.dehaze_generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        map
    }

    /// Read an unadjusted source ROI directly from the Rgba16Float level-0
    /// texture. Linear sources are encoded to display sRGB before RGB8 quantization
    /// so the LaMa model keeps its existing input contract.
    pub fn read_source_roi_rgb8(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<image::RgbImage> {
        let source = self.src.read().unwrap();
        let source = source.as_ref().context("no source loaded")?;
        anyhow::ensure!(width > 0 && height > 0, "empty source ROI");
        anyhow::ensure!(
            x <= source.width
                && y <= source.height
                && width <= source.width - x
                && height <= source.height - y,
            "source ROI out of bounds"
        );
        let unpadded = width * 8;
        let bytes_per_row = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("source-roi-readback"),
            size: (bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &source.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait)?;
        let mapped = slice.get_mapped_range();
        let mut output = image::RgbImage::new(width, height);
        for row in 0..height as usize {
            let start = row * bytes_per_row as usize;
            for column in 0..width as usize {
                let offset = start + column * 8;
                let mut rgb = [0u8; 3];
                for channel in 0..3 {
                    let mut value = half::f16::from_le_bytes([
                        mapped[offset + channel * 2],
                        mapped[offset + channel * 2 + 1],
                    ])
                    .to_f32()
                    .clamp(0.0, 1.0);
                    if source.linear {
                        value = linear_to_srgb(value);
                    }
                    rgb[channel] = (value * 255.0).round() as u8;
                }
                output.put_pixel(column as u32, row as u32, image::Rgb(rgb));
            }
        }
        drop(mapped);
        readback.unmap();
        Ok(output)
    }

    /// Pack up to 16 source-coordinate patches into a bounded display-sRGB shelf atlas.
    /// Input order is render order, so later overlapping patches win.
    pub fn set_inpaint_patches(&self, patches: &[InpaintPatch]) -> Result<()> {
        anyhow::ensure!(
            patches.len() <= MAX_INPAINT_PATCHES,
            "too many inpaint patches"
        );
        let mut metadata = vec![0u8; MAX_INPAINT_PATCHES * 8 * 4];
        if patches.is_empty() {
            let metadata_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inpaint-patches-empty"),
                size: metadata.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&metadata_buffer, 0, &metadata);
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("inpaint-atlas-empty"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            *self.inpaint_gpu.write().unwrap() = InpaintGpu {
                _texture: texture,
                view,
                metadata: metadata_buffer,
            };
            return Ok(());
        }

        let (source_width, source_height) = self.source_size().context("no source loaded")?;
        let mut placements = Vec::with_capacity(patches.len());
        let (mut cursor_x, mut cursor_y, mut row_height) = (0u32, 0u32, 0u32);
        let (mut used_width, mut used_height) = (1u32, 1u32);
        for patch in patches {
            let [x, y, width, height] = patch.rect;
            anyhow::ensure!(width > 0 && height > 0, "empty inpaint patch");
            anyhow::ensure!(
                width <= 1024 && height <= 1024,
                "inpaint patch exceeds ROI limit"
            );
            anyhow::ensure!(
                x <= source_width
                    && y <= source_height
                    && width <= source_width - x
                    && height <= source_height - y,
                "inpaint patch outside source"
            );
            anyhow::ensure!(
                patch.rgba.len() == (width * height * 4) as usize,
                "inpaint patch byte length mismatch"
            );
            let packed_width = width;
            let packed_height = height;
            anyhow::ensure!(
                packed_width <= MAX_INPAINT_ATLAS && packed_height <= MAX_INPAINT_ATLAS,
                "inpaint patch exceeds atlas"
            );
            if cursor_x + packed_width > MAX_INPAINT_ATLAS {
                cursor_x = 0;
                cursor_y += row_height;
                row_height = 0;
            }
            anyhow::ensure!(
                cursor_y + packed_height <= MAX_INPAINT_ATLAS,
                "inpaint atlas full"
            );
            let placement = [cursor_x, cursor_y];
            placements.push(placement);
            cursor_x += packed_width;
            row_height = row_height.max(packed_height);
            used_width = used_width.max(cursor_x);
            used_height = used_height.max(cursor_y + packed_height);
        }
        let atlas_width = used_width.next_power_of_two().min(MAX_INPAINT_ATLAS);
        let atlas_height = used_height.next_power_of_two().min(MAX_INPAINT_ATLAS);
        let mut atlas = vec![0u8; (atlas_width * atlas_height * 4) as usize];
        for (index, (patch, placement)) in patches.iter().zip(&placements).enumerate() {
            let [source_x, source_y, width, height] = patch.rect;
            for row in 0..height as usize {
                let source_start = row * width as usize * 4;
                let target_start = (((placement[1] as usize + row) * atlas_width as usize
                    + placement[0] as usize)
                    * 4) as usize;
                atlas[target_start..target_start + width as usize * 4]
                    .copy_from_slice(&patch.rgba[source_start..source_start + width as usize * 4]);
            }
            let values = [
                source_x as f32 / source_width as f32,
                source_y as f32 / source_height as f32,
                width as f32 / source_width as f32,
                height as f32 / source_height as f32,
                placement[0] as f32 / atlas_width as f32,
                placement[1] as f32 / atlas_height as f32,
                width as f32 / atlas_width as f32,
                height as f32 / atlas_height as f32,
            ];
            for (component, value) in values.into_iter().enumerate() {
                let offset = (index * 8 + component) * 4;
                metadata[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inpaint-atlas"),
            size: wgpu::Extent3d {
                width: atlas_width,
                height: atlas_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas_width * 4),
                rows_per_image: Some(atlas_height),
            },
            wgpu::Extent3d {
                width: atlas_width,
                height: atlas_height,
                depth_or_array_layers: 1,
            },
        );
        let metadata_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inpaint-patches"),
            size: metadata.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&metadata_buffer, 0, &metadata);
        let view = texture.create_view(&Default::default());
        *self.inpaint_gpu.write().unwrap() = InpaintGpu {
            _texture: texture,
            view,
            metadata: metadata_buffer,
        };
        Ok(())
    }

    /// Generate and cache a target-to-source similarity-MLS displacement field.
    /// Empty/zero anchors disable warping. Identical source/face/anchor inputs
    /// reuse the existing validated texture without a GPU dispatch.
    pub fn set_anchors(&self, faces: &[[[f32; 4]; 64]]) {
        let mut bytes = vec![0u8; 8 * 64 * 16];
        let mut active = false;
        for (i, face) in faces.iter().take(8).enumerate() {
            for (anchor_index, anchor) in face.iter().enumerate() {
                if (anchor[2] - anchor[0]).abs() + (anchor[3] - anchor[1]).abs() > 1e-6 {
                    active = true;
                }
                for (component, value) in anchor.iter().enumerate() {
                    let offset = ((i * 64 + anchor_index) * 4 + component) * 4;
                    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        if !active {
            self.anchor_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            self.warp_cache.lock().unwrap().key = None;
            return;
        }
        let Some((source_width, source_height)) = self.source_size() else {
            self.anchor_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
            return;
        };
        let key = WarpCacheKey {
            source_generation: self
                .source_generation
                .load(std::sync::atomic::Ordering::Relaxed),
            source_width,
            source_height,
            anchors: bytes.clone(),
            faces: self.face_bytes.lock().unwrap().clone(),
        };
        let mut cache = self.warp_cache.lock().unwrap();
        if cache.key.as_ref() == Some(&key) {
            self.anchor_active
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }

        self.queue.write_buffer(&self.anchor_buffer, 0, &bytes);
        let mut confidence_bytes = [0u8; 8 * 4];
        for chunk in confidence_bytes.chunks_exact_mut(4) {
            chunk.copy_from_slice(&1_000_000u32.to_le_bytes());
        }
        self.queue
            .write_buffer(&self.warp_confidence_buffer, 0, &confidence_bytes);
        let (field_width, field_height) = warp_field_dimensions(source_width, source_height);
        let mut field = self.warp_field.write().unwrap();
        if field.width != field_width || field.height != field_height {
            *field = create_warp_field(&self.device, field_width, field_height);
        }
        let mls_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-mls-bg"),
            layout: &self.warp_mls_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.face_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.anchor_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&field.raw_view),
                },
            ],
        });
        let validate_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-validate-bg"),
            layout: &self.warp_validate_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&field.raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.warp_confidence_buffer.as_entire_binding(),
                },
            ],
        });
        let apply_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-apply-bg"),
            layout: &self.warp_apply_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&field.raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.warp_confidence_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&field.final_view),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp-field-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-mls-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.warp_mls_pipeline);
            pass.set_bind_group(0, &mls_group, &[]);
            pass.dispatch_workgroups(field_width.div_ceil(8), field_height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-validate-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.warp_validate_pipeline);
            pass.set_bind_group(0, &validate_group, &[]);
            pass.dispatch_workgroups(field_width.div_ceil(8), field_height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-apply-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.warp_apply_pipeline);
            pass.set_bind_group(0, &apply_group, &[]);
            pass.dispatch_workgroups(field_width.div_ceil(8), field_height.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        cache.key = Some(key);
        cache.generation += 1;
        self.anchor_active
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Number of actual MLS/Jacobian dispatches (cache hits do not increment).
    pub fn warp_generation(&self) -> u64 {
        self.warp_cache.lock().unwrap().generation
    }

    /// Cached field dimensions in source-UV space (diagnostics/selftests).
    pub fn warp_field_size(&self) -> (u32, u32) {
        let field = self.warp_field.read().unwrap();
        (field.width, field.height)
    }

    /// Read the minimum validation confidence over the active face ROI.
    /// Intended for deterministic diagnostics/selftests, not the edit hot path.
    pub fn warp_min_confidence(&self) -> Result<f32> {
        if !self
            .anchor_active
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Ok(1.0);
        }
        let field = self.warp_field.read().unwrap();
        let bytes_per_pixel = 8u32;
        let unpadded = field.width * bytes_per_pixel;
        let bytes_per_row = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-diagnostics-readback"),
            size: (bytes_per_row * field.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp-diagnostics-encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &field.final_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(field.height),
                },
            },
            wgpu::Extent3d {
                width: field.width,
                height: field.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait)?;
        let mapped = slice.get_mapped_range();
        let mut minimum = 1.0f32;
        for y in 0..field.height as usize {
            let row = y * bytes_per_row as usize;
            for x in 0..field.width as usize {
                let offset = row + x * bytes_per_pixel as usize;
                let valid =
                    half::f16::from_le_bytes([mapped[offset + 6], mapped[offset + 7]]).to_f32();
                if valid > 0.5 {
                    let confidence =
                        half::f16::from_le_bytes([mapped[offset + 4], mapped[offset + 5]]).to_f32();
                    minimum = minimum.min(confidence);
                }
            }
        }
        drop(mapped);
        readback.unmap();
        Ok(minimum)
    }

    /// Upload semantic mask (R=skin/nose G=mouth B=eyes/brows A=lips255/hair128);
    /// sampled in source-uv space. Pass 1x1 zero to disable.
    pub fn set_mask(&self, width: u32, height: u32, rgba: &[u8]) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mask"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        *self.mask_tex.write().unwrap() = (tex, view);
    }

    /// Upload the legacy SCHP union in R. The texture is RGBA so the binding
    /// remains identical to per-person mode.
    pub fn set_body_mask(&self, width: u32, height: u32, mask: &[u8]) {
        if width == 0 || height == 0 || mask.len() != (width * height) as usize {
            return;
        }
        let mut rgba = vec![0u8; mask.len() * 4];
        for (index, value) in mask.iter().copied().enumerate() {
            rgba[index * 4] = value;
        }
        *self.body_slot_faces.lock().unwrap() = [-1; 4];
        self.body_mask_mode.store(
            if (width > 1 || height > 1) && mask.iter().any(|value| *value > 0) {
                1
            } else {
                0
            },
            std::sync::atomic::Ordering::Relaxed,
        );
        self.upload_body_rgba(width, height, &rgba);
        let stored = self.face_bytes.lock().unwrap().clone();
        self.upload_faces_with_body_slots(&stored);
    }

    /// Upload up to four person-scoped body masks. Each RGBA channel maps to
    /// the corresponding face index in `slot_face_indices`.
    pub fn set_body_instances(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        slot_face_indices: [i32; 4],
    ) {
        if width == 0 || height == 0 || rgba.len() != (width * height * 4) as usize {
            return;
        }
        let slots = slot_face_indices.map(|index| if (0..8).contains(&index) { index } else { -1 });
        *self.body_slot_faces.lock().unwrap() = slots;
        let enabled = (width > 1 || height > 1)
            && slots.iter().any(|index| *index >= 0)
            && rgba.iter().any(|value| *value > 0);
        self.body_mask_mode.store(
            if enabled { 2 } else { 0 },
            std::sync::atomic::Ordering::Relaxed,
        );
        self.upload_body_rgba(width, height, rgba);
        let stored = self.face_bytes.lock().unwrap().clone();
        self.upload_faces_with_body_slots(&stored);
    }

    fn upload_body_rgba(&self, width: u32, height: u32, rgba: &[u8]) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("body-mask"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        *self.body_mask_tex.write().unwrap() = (tex, view);
    }

    /// Upload face data: the public contract remains 32 f32 per face. A ninth
    /// internal vec4 stores body-slot metadata for the shader.
    pub fn set_faces(&self, faces: &[[f32; 32]]) {
        let mut buf = vec![0u8; MAX_FACES * FACE_PUBLIC_FLOATS * 4];
        for (i, f) in faces.iter().take(MAX_FACES).enumerate() {
            for (j, v) in f.iter().enumerate() {
                buf[(i * FACE_PUBLIC_FLOATS + j) * 4..(i * FACE_PUBLIC_FLOATS + j + 1) * 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
        self.upload_faces_with_body_slots(&buf);
        let mut stored = self.face_bytes.lock().unwrap();
        if *stored != buf {
            *stored = buf;
            self.warp_cache.lock().unwrap().key = None;
            self.anchor_active
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn upload_faces_with_body_slots(&self, source: &[u8]) {
        let slots = *self.body_slot_faces.lock().unwrap();
        let gpu = pack_faces_with_body_slots(source, slots);
        self.queue.write_buffer(&self.face_buffer, 0, &gpu);
    }

    pub fn source_size(&self) -> Option<(u32, u32)> {
        self.src
            .read()
            .unwrap()
            .as_ref()
            .map(|s| (s.width, s.height))
    }

    pub fn mip_count(&self) -> u32 {
        self.src
            .read()
            .unwrap()
            .as_ref()
            .map(|s| s.views.len() as u32)
            .unwrap_or(0)
    }

    pub fn dehaze_map_generation(&self) -> u64 {
        self.dehaze_generation
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn dehaze_map_size(&self) -> Option<(u32, u32)> {
        self.src
            .read()
            .unwrap()
            .as_ref()
            .map(|source| (source.dehaze_map.width, source.dehaze_map.height))
    }

    /// Upload a tone-curve preset as the 256-entry LUT.
    pub fn set_curve(&self, preset: CurvePreset) {
        let pts: &[(f32, f32)] = match preset {
            CurvePreset::Linear => &[(0.0, 0.0), (1.0, 1.0)],
            CurvePreset::SCurve => &[
                (0.0, 0.0),
                (0.25, 0.18),
                (0.5, 0.5),
                (0.75, 0.82),
                (1.0, 1.0),
            ],
            CurvePreset::Fade => &[(0.0, 0.06), (0.5, 0.52), (1.0, 0.94)],
        };
        self.set_curve_points(0, pts);
    }

    pub fn get_curve_points(&self, channel: u8) -> Vec<(f32, f32)> {
        self.curve_points.lock().unwrap()[(channel as usize).min(3)].clone()
    }

    /// Upload custom control points for one curve channel (0=master, 1=R, 2=G, 3=B)
    /// and rebuild the 256x1 RGBAf16 LUT: texel = (master, R, G, B).
    /// Points are (x, y) in 0..1, natural cubic spline (RawTherapee DiagonalCurve).
    pub fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) {
        let mut pts: Vec<(f32, f32)> = points.to_vec();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        if pts.len() < 2 {
            pts = vec![(0.0, 0.0), (1.0, 1.0)];
        }
        let all = {
            let mut guard = self.curve_points.lock().unwrap();
            guard[(channel as usize).min(3)] = pts;
            guard.clone()
        };
        let mut buf = Vec::with_capacity(256 * 8);
        for i in 0..256u32 {
            let x = i as f32 / 255.0;
            for ch in 0..4 {
                let y = natural_cubic_eval(&all[ch], x).clamp(0.0, 1.0);
                buf.extend_from_slice(&half::f16::from_f32(y).to_le_bytes());
            }
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &buf,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Render one adjusted frame at output resolution and read it back as RGBA8.
    pub fn render_rgba(&self, out_w: u32, out_h: u32, params: &AdjustParams) -> Result<Frame> {
        let guard = self.src.read().unwrap();
        let src = guard.as_ref().context("no source loaded")?;
        let t0 = std::time::Instant::now();

        // pick mip: largest downscale that still covers the output size
        let mut mip = 0u32;
        while (mip as usize) + 1 < src.views.len()
            && (src.width >> (mip + 1)).max(1) >= out_w
            && (src.height >> (mip + 1)).max(1) >= out_h
        {
            mip += 1;
        }

        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());

        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: PARAMS_UNIFORM_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let effective_params = effective_params_for_source(params, src.as_shot_wb);
        let mut packed = pack_params(&effective_params);
        let mask_on = self.mask_tex.read().unwrap().0.size().width > 1;
        let warp_on = self
            .anchor_active
            .load(std::sync::atomic::Ordering::Relaxed);
        let body_mask_mode = self
            .body_mask_mode
            .load(std::sync::atomic::Ordering::Relaxed);
        patch_runtime_flags(
            &mut packed,
            mask_on,
            warp_on,
            body_mask_mode,
            src.linear,
            src.ambient,
            mip,
        );
        self.queue.write_buffer(&uniform, 0, &packed);

        let lut_view = self.lut_texture.create_view(&Default::default());
        let warp_field = self.warp_field.read().unwrap();
        let inpaint_gpu = self.inpaint_gpu.read().unwrap();
        let blur_mip = ((mip as usize) + 1).min(src.views.len() - 1);
        let blur2_mip = ((mip as usize) + 2).min(src.views.len() - 1);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("adjust-bg"),
            layout: &self.adjust_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.views[mip as usize]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&src.views[blur_mip]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&src.views[blur2_mip]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.face_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.mask_tex.read().unwrap().1),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&src.dehaze_map.view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(
                        &self.body_mask_tex.read().unwrap().1,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&warp_field.final_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: inpaint_gpu.metadata.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&inpaint_gpu.view),
                },
            ],
        });

        let bpr = padded_bytes_per_row(out_w);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (bpr * out_h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("adjust-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.adjust_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait)?;
        let data = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((out_w * out_h * 4) as usize);
        for row in 0..out_h as usize {
            let start = row * bpr as usize;
            rgba.extend_from_slice(&data[start..start + (out_w * 4) as usize]);
        }
        drop(data);
        readback.unmap();

        Ok(Frame {
            rgba,
            width: out_w,
            height: out_h,
            gpu_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mip,
        })
    }
}

fn dehaze_source_mip(width: u32, height: u32, levels: u32) -> u32 {
    let mut mip = 0;
    while mip + 1 < levels && (width >> mip).max(height >> mip) > 256 {
        mip += 1;
    }
    mip
}

fn create_dehaze_map(device: &wgpu::Device, width: u32, height: u32) -> DehazeMap {
    let descriptor = |label| wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    };
    let raw_texture = device.create_texture(&descriptor("dehaze-map-raw"));
    let raw_view = raw_texture.create_view(&Default::default());
    let texture = device.create_texture(&descriptor("dehaze-map-refined"));
    let view = texture.create_view(&Default::default());
    DehazeMap {
        _raw_texture: raw_texture,
        raw_view,
        _texture: texture,
        view,
        width,
        height,
    }
}

fn create_warp_field(device: &wgpu::Device, width: u32, height: u32) -> WarpField {
    let descriptor = |label| wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    };
    let raw_texture = device.create_texture(&descriptor("warp-field-raw"));
    let raw_view = raw_texture.create_view(&Default::default());
    let final_texture = device.create_texture(&descriptor("warp-field-final"));
    let final_view = final_texture.create_view(&Default::default());
    WarpField {
        raw_texture,
        raw_view,
        final_texture,
        final_view,
        width,
        height,
    }
}

fn warp_field_dimensions(source_width: u32, source_height: u32) -> (u32, u32) {
    const MAX_DIM: u32 = 512;
    const MIN_DIM: u32 = 64;
    if source_width >= source_height {
        (
            MAX_DIM,
            ((MAX_DIM as u64 * source_height as u64 / source_width.max(1) as u64) as u32)
                .max(MIN_DIM),
        )
    } else {
        (
            ((MAX_DIM as u64 * source_width as u64 / source_height.max(1) as u64) as u32)
                .max(MIN_DIM),
            MAX_DIM,
        )
    }
}

fn mip_levels(w: u32, h: u32) -> u32 {
    let mut levels = 1;
    while levels < MAX_LEVELS && (w >> levels) >= 64 && (h >> levels) >= 64 {
        levels += 1;
    }
    levels
}

fn estimate_ambient(pixels_f16: &[u8], width: u32, height: u32, linear: bool) -> [f32; 3] {
    let pixel_count = width as usize * height as usize;
    if pixel_count == 0 || pixels_f16.len() < pixel_count * 8 {
        return [0.9; 3];
    }
    let stride = (((pixel_count as f64 / 65_536.0).sqrt().ceil()) as usize).max(1);
    let mut candidates = Vec::with_capacity((pixel_count / (stride * stride)).max(1));
    for y in (0..height as usize).step_by(stride) {
        for x in (0..width as usize).step_by(stride) {
            let offset = (y * width as usize + x) * 8;
            let mut rgb = [0.0f32; 3];
            for (channel, value) in rgb.iter_mut().enumerate() {
                *value = half::f16::from_le_bytes([
                    pixels_f16[offset + channel * 2],
                    pixels_f16[offset + channel * 2 + 1],
                ])
                .to_f32()
                .clamp(0.0, 1.0);
                if linear {
                    *value = linear_to_srgb(*value);
                }
            }
            if rgb.iter().all(|value| value.is_finite()) {
                candidates.push((rgb[0].min(rgb[1]).min(rgb[2]), rgb));
            }
        }
    }
    if candidates.is_empty() {
        return [0.9; 3];
    }
    candidates.sort_unstable_by(|left, right| right.0.total_cmp(&left.0));
    let top_count = (candidates.len() / 1000).max(8).min(candidates.len());
    let mut ambient = [0.0f32; 3];
    for (_, rgb) in candidates.iter().take(top_count) {
        for channel in 0..3 {
            ambient[channel] += rgb[channel];
        }
    }
    for value in &mut ambient {
        *value /= top_count as f32;
    }
    let ambient_luma = ambient[0] * 0.2126 + ambient[1] * 0.7152 + ambient[2] * 0.0722;
    if ambient_luma < 0.05 || ambient.iter().any(|value| !value.is_finite()) {
        [0.9; 3]
    } else {
        ambient
    }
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

fn effective_params_for_source(
    params: &AdjustParams,
    as_shot_wb: Option<AsShotWb>,
) -> AdjustParams {
    let mut effective = *params;
    if effective.kelvin == 0.0 {
        if let Some(as_shot) = as_shot_wb {
            effective.kelvin = as_shot.kelvin;
            effective.tint = (as_shot.tint + effective.tint).clamp(-100.0, 100.0);
        }
    }
    effective
}

fn pack_params(p: &AdjustParams) -> Vec<u8> {
    let mut out = Vec::with_capacity(PARAMS_UNIFORM_BYTES);
    let mut push = |v: &[f32]| {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    };
    push(&[p.exposure, p.contrast, p.saturation, p.vibrance]);
    push(&[p.highlights, p.shadows, p.whites, p.blacks]);
    push(&[p.kelvin, p.temperature, p.tint, p.levels_in_black]);
    push(&[
        p.levels_in_white,
        p.levels_gamma,
        p.levels_out_black,
        p.levels_out_white,
    ]);
    push(&[p.sharpen, p.noise_reduction, p.grain_amount, p.grain_size]);
    push(&[
        p.vignette,
        p.vignette_mid,
        p.distortion,
        p.chromatic_aberration,
    ]);
    push(&[p.keystone_v, p.keystone_h, p.rotate, p.zoom]);
    push(&[p.pan_x, p.pan_y, p.apply_curve, p.skin_smooth]);
    push(&[p.active_face, p.blemish, p.keep_texture, p.deoil]);
    push(&[p.skin_texture, p.skin_glow, p.skin_whiten, p.skin_ruddy]);
    push(&[p.dark_circle, p.teeth_white, p.eye_bright, p.eye_red]);
    push(&[0.0, p.face_slim, p.face_small, p.v_face]); // b7.x = mask flag (patched at render)
    push(&[p.chin_len, p.chin_sharp, p.eye_size, p.eye_dist]);
    push(&[p.nose_size, p.mouth_size, p.mouth_width, 0.0]); // b9.w = warp flag (patched)
    push(&[p.face_bright, p.face_skin_uniform, p.body_skin_uniform, 0.0]); // b10.w = body mode
    for sector in &p.hsl {
        push(&[sector[0], sector[1], sector[2], 0.0]);
    }
    // per-channel levels: 5 个 vec4，按字段分组（in_black/in_white/gamma/out_black/out_white）
    for field in 0..5 {
        push(&[
            p.levels_rgb[0][field],
            p.levels_rgb[1][field],
            p.levels_rgb[2][field],
            0.0,
        ]);
    }
    push(&[p.brightness, p.texture, p.clarity, p.dehaze]); // b11
    for sel in &p.ce_selections {
        push(&[sel[0], sel[1], sel[2], sel[3]]);
        push(&[sel[4], sel[5], sel[6], sel[7]]);
        push(&[sel[8], sel[9], sel[10], sel[11]]);
    }
    push(&[p.ce_show_mask, 0.0, 0.0, 0.0]);
    push(&[p.cg_sh_h, p.cg_sh_s, p.cg_sh_l, p.cg_mid_h]); // b16
    push(&[p.cg_mid_s, p.cg_mid_l, p.cg_hi_h, p.cg_hi_s]); // b17
    push(&[p.cg_hi_l, p.cg_blend, p.cg_balance, 0.0]); // b18.w = mip detail scale (patched)
    push(&[p.sharpen_radius, p.sharpen_detail, p.color_noise, 0.0]); // b19
                                                                     // b20..b22: 校准矩阵（行主序打包；w 分量：b20.w = 启用标志）
    let (cm, cm_on) = calibration_matrix(p);
    push(&[cm[0][0], cm[0][1], cm[0][2], cm_on]);
    push(&[cm[1][0], cm[1][1], cm[1][2], 0.0]);
    push(&[cm[2][0], cm[2][1], cm[2][2], 0.0]);
    push(&[p.lt_mask, p.lt_exposure, p.lt_contrast, p.lt_brightness]); // b23
    push(&[p.lt_highlights, p.lt_shadows, p.lt_whites, p.lt_blacks]); // b24
    push(&[p.lt_texture, p.lt_clarity, p.lt_dehaze, p.lt_vibrance]); // b25
    push(&[p.lt_saturation, 0.0, 0.0, 0.0]); // b26.yzw = ambient RGB (patched at render)
    out.resize(PARAMS_UNIFORM_BYTES, 0);
    out
}

fn patch_runtime_flags(
    packed: &mut [u8],
    mask_on: bool,
    warp_on: bool,
    body_mask_mode: u8,
    source_linear: bool,
    ambient: [f32; 3],
    mip: u32,
) {
    assert!(packed.len() >= PARAMS_UNIFORM_BYTES);
    packed[MASK_FLAG_OFFSET..MASK_FLAG_OFFSET + 4]
        .copy_from_slice(&(if mask_on { 1.0f32 } else { 0.0f32 }).to_le_bytes());
    packed[WARP_FLAG_OFFSET..WARP_FLAG_OFFSET + 4]
        .copy_from_slice(&(if warp_on { 1.0f32 } else { 0.0f32 }).to_le_bytes());
    packed[BODY_MASK_FLAG_OFFSET..BODY_MASK_FLAG_OFFSET + 4]
        .copy_from_slice(&(body_mask_mode as f32).to_le_bytes());
    packed[SOURCE_LINEAR_FLAG_OFFSET..SOURCE_LINEAR_FLAG_OFFSET + 4]
        .copy_from_slice(&(if source_linear { 1.0f32 } else { 0.0f32 }).to_le_bytes());
    let detail_scale = 1.0 / (1.0 + mip as f32 * 0.12);
    packed[MIP_DETAIL_SCALE_OFFSET..MIP_DETAIL_SCALE_OFFSET + 4]
        .copy_from_slice(&detail_scale.to_le_bytes());
    for (channel, value) in ambient.into_iter().enumerate() {
        let offset = AMBIENT_OFFSET + channel * 4;
        packed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
}

fn pack_faces_with_body_slots(source: &[u8], slots: [i32; 4]) -> Vec<u8> {
    assert_eq!(source.len(), MAX_FACES * FACE_PUBLIC_FLOATS * 4);
    let mut gpu = vec![0u8; MAX_FACES * FACE_GPU_FLOATS * 4];
    for face_index in 0..MAX_FACES {
        let source_start = face_index * FACE_PUBLIC_FLOATS * 4;
        let target_start = face_index * FACE_GPU_FLOATS * 4;
        gpu[target_start..target_start + FACE_PUBLIC_FLOATS * 4]
            .copy_from_slice(&source[source_start..source_start + FACE_PUBLIC_FLOATS * 4]);
    }
    for (slot, face_index) in slots.into_iter().enumerate() {
        if !(0..MAX_FACES as i32).contains(&face_index) {
            continue;
        }
        let offset = (face_index as usize * FACE_GPU_FLOATS + FACE_BODY_SLOT_FIELD) * 4;
        gpu[offset..offset + 4].copy_from_slice(&((slot + 1) as f32).to_le_bytes());
    }
    gpu
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn padded_bytes_per_row(width: u32) -> u32 {
    let bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    bpr.div_ceil(align) * align
}

/// Natural cubic spline through control points (second derivative = 0 at
/// ends), evaluated at x (0..1). Matches RawTherapee's DiagonalCurve
/// (spline_cubic_set) interpolation.
fn natural_cubic_eval(pts: &[(f32, f32)], x: f32) -> f32 {
    let n = pts.len();
    if n == 0 {
        return x;
    }
    if n == 1 {
        return pts[0].1;
    }
    if n == 2 {
        // linear segment between the two points
        let (x0, y0) = pts[0];
        let (x1, y1) = pts[1];
        let t = ((x - x0) / (x1 - x0).max(1e-6)).clamp(0.0, 1.0);
        return y0 + t * (y1 - y0);
    }
    // solve tridiagonal system for second derivatives (y2)
    let mut y2 = vec![0.0f32; n];
    let mut u = vec![0.0f32; n];
    for i in 1..n - 1 {
        let sig = (pts[i].0 - pts[i - 1].0) / (pts[i + 1].0 - pts[i - 1].0).max(1e-6);
        let p = sig * y2[i - 1] + 2.0;
        y2[i] = (sig - 1.0) / p;
        let dd = (pts[i + 1].1 - pts[i].1) / (pts[i + 1].0 - pts[i].0).max(1e-6)
            - (pts[i].1 - pts[i - 1].1) / (pts[i].0 - pts[i - 1].0).max(1e-6);
        u[i] = (6.0 * dd / (pts[i + 1].0 - pts[i - 1].0).max(1e-6) - sig * u[i - 1]) / p;
    }
    for k in (0..n - 1).rev() {
        y2[k] = y2[k] * y2[k + 1] + u[k];
    }
    // locate segment and evaluate
    if x <= pts[0].0 {
        return pts[0].1;
    }
    if x >= pts[n - 1].0 {
        return pts[n - 1].1;
    }
    let i = pts
        .windows(2)
        .position(|w| x >= w[0].0 && x <= w[1].0)
        .unwrap_or(0);
    let h = (pts[i + 1].0 - pts[i].0).max(1e-6);
    let a = (pts[i + 1].0 - x) / h;
    let b = (x - pts[i].0) / h;
    a * pts[i].1
        + b * pts[i + 1].1
        + ((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * (h * h) / 6.0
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

#[cfg(test)]
mod abi_characterization_tests {
    use super::*;

    fn read_f32(bytes: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn params_uniform_layout_and_runtime_flag_offsets_are_stable() {
        let params = AdjustParams {
            face_slim: 11.0,
            mouth_width: 22.0,
            face_bright: 33.0,
            ..Default::default()
        };
        let mut packed = pack_params(&params);

        assert_eq!(PARAMS_UNIFORM_BYTES, 848);
        assert_eq!(MASK_FLAG_OFFSET, 176);
        assert_eq!(WARP_FLAG_OFFSET, 220);
        assert_eq!(BODY_MASK_FLAG_OFFSET, 236);
        assert_eq!(SOURCE_LINEAR_FLAG_OFFSET, 732);
        assert_eq!(MIP_DETAIL_SCALE_OFFSET, 716);
        assert_eq!(AMBIENT_OFFSET, 836);
        assert_eq!(packed.len(), PARAMS_UNIFORM_BYTES);
        assert_eq!(read_f32(&packed, MASK_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, MASK_FLAG_OFFSET + 4), 11.0);
        assert_eq!(read_f32(&packed, WARP_FLAG_OFFSET - 4), 22.0);
        assert_eq!(read_f32(&packed, WARP_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, BODY_MASK_FLAG_OFFSET - 12), 33.0);
        assert_eq!(read_f32(&packed, BODY_MASK_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, SOURCE_LINEAR_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, MIP_DETAIL_SCALE_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET + 4), 0.0);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET + 8), 0.0);

        patch_runtime_flags(&mut packed, true, true, 2, true, [0.8, 0.82, 0.85], 0);
        assert_eq!(read_f32(&packed, MASK_FLAG_OFFSET), 1.0);
        assert_eq!(read_f32(&packed, WARP_FLAG_OFFSET), 1.0);
        assert_eq!(read_f32(&packed, BODY_MASK_FLAG_OFFSET), 2.0);
        assert_eq!(read_f32(&packed, SOURCE_LINEAR_FLAG_OFFSET), 1.0);
        assert_eq!(read_f32(&packed, MIP_DETAIL_SCALE_OFFSET), 1.0);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET), 0.8);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET + 4), 0.82);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET + 8), 0.85);

        patch_runtime_flags(&mut packed, false, false, 0, false, [0.9; 3], 2);
        assert_eq!(read_f32(&packed, MASK_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, WARP_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, BODY_MASK_FLAG_OFFSET), 0.0);
        assert_eq!(read_f32(&packed, SOURCE_LINEAR_FLAG_OFFSET), 0.0);
        assert!((read_f32(&packed, MIP_DETAIL_SCALE_OFFSET) - 1.0 / 1.24).abs() < 1e-6);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET), 0.9);
        assert_eq!(read_f32(&packed, AMBIENT_OFFSET + 8), 0.9);
    }

    #[test]
    fn mip_and_ambient_analysis_contracts_are_stable() {
        assert_eq!(mip_levels(6000, 4000), 6);
        assert_eq!(mip_levels(384, 512), 3);
        assert_eq!(mip_levels(63, 63), 1);
        assert_eq!(dehaze_source_mip(6000, 4000, 6), 5);
        assert_eq!(dehaze_source_mip(4096, 4096, 6), 4);
        assert_eq!(dehaze_source_mip(1024, 512, 5), 2);

        let mut pixels = Vec::with_capacity(16 * 16 * 8);
        for index in 0..16 * 16 {
            let rgb = if index < 8 {
                [0.8, 0.82, 0.85]
            } else {
                [0.1, 0.12, 0.14]
            };
            for value in [rgb[0], rgb[1], rgb[2], 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
        let ambient = estimate_ambient(&pixels, 16, 16, false);
        assert!((ambient[0] - 0.8).abs() < 0.01);
        assert!((ambient[1] - 0.82).abs() < 0.01);
        assert!((ambient[2] - 0.85).abs() < 0.01);

        let linear_pixels = (0..8)
            .flat_map(|_| {
                [0.25f32, 0.25, 0.25, 1.0]
                    .into_iter()
                    .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            })
            .collect::<Vec<_>>();
        let linear_ambient = estimate_ambient(&linear_pixels, 4, 2, true);
        let expected = linear_to_srgb(0.25);
        assert!(linear_ambient
            .iter()
            .all(|value| (*value - expected).abs() < 0.001));
    }

    #[test]
    fn calibration_matrix_preserves_the_neutral_axis() {
        let params = AdjustParams {
            calib_rh: 100.0,
            calib_rs: 60.0,
            calib_gh: -70.0,
            calib_gs: 35.0,
            calib_bh: 80.0,
            calib_bs: -30.0,
            ..Default::default()
        };
        let (matrix, enabled) = calibration_matrix(&params);
        assert_eq!(enabled, 1.0);
        for row in matrix {
            assert!((row.into_iter().sum::<f32>() - 1.0).abs() < 5e-4, "{row:?}");
        }
        assert!(matrix
            .into_iter()
            .enumerate()
            .any(|(row, values)| (values[row] - 1.0).abs() > 0.05));
    }

    #[test]
    fn as_shot_wb_is_materialized_only_for_the_kelvin_sentinel() {
        let sentinel = AdjustParams {
            kelvin: 0.0,
            tint: 5.0,
            ..Default::default()
        };
        let as_shot = AsShotWb {
            kelvin: 3400.0,
            tint: 18.0,
        };
        let effective = effective_params_for_source(&sentinel, Some(as_shot));
        assert_eq!(effective.kelvin, 3400.0);
        assert_eq!(effective.tint, 23.0);

        let explicit = AdjustParams {
            kelvin: 5000.0,
            tint: -7.0,
            ..Default::default()
        };
        let untouched = effective_params_for_source(&explicit, Some(as_shot));
        assert_eq!(untouched.kelvin, 5000.0);
        assert_eq!(untouched.tint, -7.0);
        assert_eq!(effective_params_for_source(&sentinel, None).kelvin, 0.0);
    }

    #[test]
    fn public_face_payload_expands_to_internal_stride_and_remaps_body_slots() {
        let mut source = Vec::with_capacity(MAX_FACES * FACE_PUBLIC_FLOATS * 4);
        for index in 0..MAX_FACES * FACE_PUBLIC_FLOATS {
            source.extend_from_slice(&(index as f32 + 0.25).to_le_bytes());
        }

        let gpu = pack_faces_with_body_slots(&source, [1, 0, -1, 7]);
        assert_eq!(source.len(), MAX_FACES * FACE_PUBLIC_FLOATS * 4);
        assert_eq!(gpu.len(), MAX_FACES * FACE_GPU_FLOATS * 4);

        for face in 0..MAX_FACES {
            for field in 0..FACE_PUBLIC_FLOATS {
                let source_offset = (face * FACE_PUBLIC_FLOATS + field) * 4;
                let gpu_offset = (face * FACE_GPU_FLOATS + field) * 4;
                assert_eq!(
                    read_f32(&gpu, gpu_offset),
                    read_f32(&source, source_offset),
                    "face {face} field {field}"
                );
            }
            for field in FACE_PUBLIC_FLOATS..FACE_GPU_FLOATS {
                let expected = match (face, field) {
                    (1, FACE_BODY_SLOT_FIELD) => 1.0,
                    (0, FACE_BODY_SLOT_FIELD) => 2.0,
                    (7, FACE_BODY_SLOT_FIELD) => 4.0,
                    _ => 0.0,
                };
                assert_eq!(
                    read_f32(&gpu, (face * FACE_GPU_FLOATS + field) * 4),
                    expected,
                    "face {face} internal field {field}"
                );
            }
        }
    }
}
