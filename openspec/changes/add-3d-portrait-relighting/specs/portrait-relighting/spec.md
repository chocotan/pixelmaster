# 3D 人像重打光规格（Stage 0 Scene-Linear）

## Purpose

在 PixelMaster 场景线性光管线（`S4.5`）中引入物理可加的 3D 人像重打光能力，使修图师能够以 `< 2 ms` 的交互帧率实时布设多盏彩色虚拟灯光并应用影棚预设，同时 100% 保留 50MP RAW 毛孔级高频皮肤纹理与五官身份妆容。

## ADDED Requirements

### Requirement: 4 光源 6 预设数据契约与向后兼容默认序列化
引擎 SHALL 在 `AdjustParams` 上提供完整的 4 光源槽位（`RelightSlot`）与全局重打光控制字段，并向所有消费端导出统一的预设与光源色温色轮计算函数。

#### Scenario: 历史工程反序列化与默认零开销跳过
- **WHEN** 加载未包含重打光字段的历史 `.pmn` 工程或新建默认 `AdjustParams`
- **THEN** 所有 `relight_*` 字段通过 `#[serde(default)]` 安全填充默认值，`is_relight_active()` 返回 `false`，渲染结果与历史版本逐像素一致

#### Scenario: 影棚预设与黑体色温+彩片线性 RGB 计算
- **WHEN** 调用 `apply_relight_preset(params, preset_id)`（支持 `1..=6`：伦勃朗光、蝴蝶光、双侧轮廓光、眼神补光、落日暖金、赛博双色）或调用 `relight_light_linear_rgb(kelvin, hue_deg, sat_pct)`
- **THEN** 对应 4 盏灯槽与全局控制参数被准确写入且保持 `AdjustParams: Copy`，UI 色点与 GPU Uniform 使用完全一致的物理线性 RGB 颜色

### Requirement: Scene-Linear `S4.5` WGSL 重打光着色器与 GPU 直通管线
GPU 引擎 SHALL 在 `S4` 肤色统一之后、`S5` `aldrt_display_rec709` 色调映射之前执行 `PortraitRelightPass`，同时支持 `Rgba16Float` 视口直通与 `Rgba32Float` 高精度导出。

#### Scenario: 基于 R32Float 深度、LM194 法线与材质掩码的物理比率重光照
- **WHEN** `relight_enabled == true` 且 `relight_amount > 0` 进入 `CorePipeline::encode_s4_to_s6_stages`
- **THEN** `s45_portrait_relight.wgsl` 通过手动 4-tap `R32Float` 双线性插值、单边 min-`|dz|` 防剪影光晕法线与 `LM194` 先验融合、双尺度 AO、16 步二次分布 IGN 软阴影、Pre-Integrated Skin SSS、Kajiya-Kay 发丝高光与 Ratio Image + 对数双边 `S_orig` 去光完成纯线性空间调制，且 `validate_direct_target` 放行 `NodeId::PortraitRelight` 支持 `direct_gpu_grade`

#### Scenario: 异步深度尚未就绪时的无错误兜底与跨平台 SPIR-V 安全
- **WHEN** 首次开图异步深度模型仍在预热或运行在 NVIDIA GLVK/Vulkan 后端
- **THEN** `SidecarStore` 提供 1×1 中性兜底纹理保证管线永不因缺少侧车而失败，且 WGSL 不包含运行时变量索引的局部常量数组并通过 `naga` 与 `shaders` 测试契约校验

### Requirement: 零重复 ONNX 深度复用、材质侧车生成与全渲染路径同步
SDK SHALL 复用全局唯一 `SHARED_DEPTH_ESTIMATOR` 与 `"pm-depth-async"` 缓存构建三张侧车纹理，并在全部渲染与导出路径自动发布至后端。

#### Scenario: 重打光激活时触发人脸语义分析与侧车上传
- **WHEN** `params.is_relight_active()` 为真并执行 `preview`、`direct_display`、`viewport`、`region` 或 `export` 渲染
- **THEN** 系统自动触发 `PhotoAnalysis`（含 `SCRFD`、`LM194`、`FaceParser`、`BodyParser`），合成保边 `depth_r32f`、`lm194_normal` 与 `material_mask`（异步预热期使用人脸/躯干解析兜底）并通过 `set_relight_sidecar` 上传至 GPU

### Requirement: 工作室 3D 半球布光仪、画布 2.5D 手柄与跨图相对灯位同步
桌面端 SHALL 提供暗房/日光双主题适配的 3D 布光交互控件，并在批量同步时以人脸中心与姿态偏航角重锚定相对灯位。

#### Scenario: 画布 2.5D 手柄交互与跨图人脸相对同步
- **WHEN** 用户在 `InspectorTab::Beauty` 拖拽 Shoemake 3D 轨迹球或画布 2.5D 灯光手柄（按 `H` 键可瞬间隐藏），并将参数批量同步至构图位置或头部朝向不同的照片 B
- **THEN** 灯光句柄在 `<29 px` 重叠时自动错位避让，批量同步依据人脸 `bbox` 与 `pose_euler` 重锚定灯位（无人脸时平滑退化为画面中心锚定）
