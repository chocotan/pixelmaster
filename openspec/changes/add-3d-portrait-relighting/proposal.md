# Proposal: Stage 0 3D 人像重打光引擎与交互工作室工作流

## Why

商业人像精修工作流需要以 `< 2 ms` 60fps 的实时交互帧率调节虚拟三维布光方向、距离、色温与聚光张角，同时在 50MP RAW 导出中 100% 保留毛孔级高频皮肤纹理并严格保持五官身份与妆容色彩不漂移。

当前 PixelMaster 已具备 `DepthEstimator`（`depth_anything_v2_small.onnx`）、`SCRFD + LM194`（含 3D `pose_euler`）、`FaceParser`（22 类）、`BodyParser`（Goliath-29）以及完整的 Scene-Linear `Rgba16Float/Rgba32Float` GPU 渲染管线（`S0..S7`），但尚缺少物理线性光域的 3D 重打光 Pass、四灯槽参数模型、影棚布光预设、画布 2.5D 手柄与跨图人脸相对灯位同步能力。基于 [3D Portrait Relighting 前沿调研与架构蓝图](file:///home/choco/Downloads2/pixelmaster-ui-studio/docs/research/2026-12-31-3d-portrait-relighting-survey-and-architecture.md)，本变更先行落地零新增权重的 **Stage 0 3D 人像重打光全栈能力**。

## What Changes

- **Engine 数据模型与色彩/预设函数（`rust/engine`）**：
  - 定义 `RelightSlot` 结构体及 `AdjustParams` 12 项 `#[serde(default)]` 字段（保持 `Copy` 与历史 `.pmn` 工程向后兼容）；
  - 实现 `AdjustParams::is_relight_active()`、`AdjustParams::reset_relight()`、`apply_relight_preset(params, preset_id)`（6 款影棚预设：伦勃朗光、蝴蝶光、双侧轮廓光、眼神补光、落日暖金、赛博双色）及 `relight_light_linear_rgb(kelvin, hue_deg, sat_pct)`；
  - 打包 `RelightParams` 匹配 WGSL `RelightUniforms`（以 `relight_anchor` 为人脸锚点），在 `WgpuBackend` 新增 `set_relight_sidecar` 事务入口。
- **GPU Scene-Linear `S4.5` 重打光管线（`rust/pm-gpu-engine`）**：
  - 新增 `NodeId::PortraitRelight`（纳入 `PROTECTED_S7` 与 `PROTECTED_CROP`）及 `SidecarStore` 上的 `RelightSidecar`（`depth_r32f: R32Float`, `lm194_normal: Rgba8Unorm`, `material_mask: Rgba8Unorm`，内置 1×1 中性兜底纹理）；
  - 新增 `s45_portrait_relight.wgsl` 与 `PortraitRelightPass`，同时支持 `Rgba16Float` 与 `Rgba32Float` 目标格式；实现手动 4-tap `R32Float` 双线性深度采样、单边 min-`|dz|` 防剪影光晕法线与 `LM194` 先验融合、双尺度 8 邻域高度场 AO、16 步二次分布 IGN 抖动软阴影（含斜率接收偏置）、Pre-Integrated Skin SSS、双叶皮肤高光、Kajiya-Kay 头发各向异性光泽、五官保护、背景独立压暗及 Scene-Linear Ratio Image + 对数双边 `S_orig` 去光；严格遵守 NVIDIA SPIR-V 安全规范（禁止动态索引本地常量数组）；
  - 接入 `CorePipeline::encode_s4_to_s6_stages`（`skin_frame` 之后、`tone_frame` 之前）并更新 `validate_direct_target` 使 `direct_gpu_grade` 支持 `<2 ms` 直通。
- **SDK 异步侧车生成与全链路接入（`rust/pm-sdk`）**：
  - 新增 `overlays/relight.rs`，与 `overlays/lens_blur.rs` 共享 `SHARED_DEPTH_ESTIMATOR` 与 `"pm-depth-async"` 缓存（零重复 ONNX 会话）；
  - 生成保边双边平滑+边缘锐化 `depth_r32f`、`LM194` 鼻梁脊+面颊穹顶旋转 `lm194_normal` 与 `material_mask`（`R=皮肤, G=头发, B=五官保护, A=人物整体`，支持异步预热期解析兜底）；
  - 当 `params.is_relight_active()` 时触发 `PhotoAnalysis` 并在 preview / direct display / viewport / region / export 渲染前统一发布 `set_relight_sidecar`。
- **桌面端交互工作室与语义同步（`rust/pm-desktop`）**：
  - 在 `InspectorTab::Beauty` 内新增「3D 人像打光」面板，包含 6 款预设、4 盏灯槽切换、Shoemake 3D 半球布光仪及参数滑块；
  - 在主画布叠加 2.5D 灯光拖拽手柄（含防重叠错位与 `H` 键隐藏）；
  - 在批量同步流程接入基于人脸 `bbox + pose_euler` 的跨图相对灯位语义重锚定。

## Capabilities

### New Capabilities
- `portrait-relighting`: Stage 0 物理 Scene-Linear `S4.5` 3D 人像重打光渲染、异步深度/法线/材质侧车发布、4 光源 6 预设数据契约、画布 2.5D 手柄与 Shoemake 3D 轨迹球交互以及跨图人脸相对灯位同步。

### Modified Capabilities

## Impact

- 涉及 Rust Crate：`rust/engine`、`rust/pm-gpu-engine`、`rust/pm-sdk`、`rust/pm-desktop`。
- 零新增 ONNX 权重，兼容 `Rgba16Float` 实时视口与 `Rgba32Float` 高精导出；`relight_enabled == false` 或 `relight_amount <= 1e-4` 时零拷贝/跳过且对历史 `.pmn` 工程像素结果零影响。
