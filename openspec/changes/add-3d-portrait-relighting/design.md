# Design: Stage 0 3D Portrait Relighting (`S4.5` Scene-Linear)

## 1. 架构不变量与管线定位

1. **纯场景线性光域插入点（`S4.5`）**：
   - 位置：`CorePipeline::encode_s4_to_s6_stages` 中 `self.portrait.skin_frame(...)` 之后、`self.tone_frame(...)` 之前（`rust/pm-gpu-engine/src/core/execute/finish.rs`）。
   - 原因：此时 `S3` 祛斑/磨皮与 `S4` 肤色统一已完成，且尚未进入 `S5` `aldrt_display_rec709` 非线性显示映射。多光源能量严格满足物理线性可加性，保留 RAW `>1.0` 高光宽容度，且 Penner Pre-Integrated SSS 不会在明暗交界线产生 Gamma 空间发脏。
2. **双格式兼容与 `direct_gpu_grade` 直通**：
   - `PortraitRelightPass` 同时绑定并编译 `rgba16float` 与 `rgba32float` 两条 compute pipeline（与 `s5_tone_local` 等一致），通过模板/替换或入口常量保证视口预览（`Rgba16Float`）与导出（`Rgba32Float`）行为一致。
   - `core/execute.rs` 的 `validate_direct_target` 放行 `PortraitRelight` 节点，确保 `direct_gpu_grade` 交互帧维持 `< 2 ms`。
3. **NVIDIA GLVK SPIR-V 安全规范**：
   - `s45_portrait_relight.wgsl` 严禁对局部常量数组执行运行时变量下标索引（如 `offsets[k]`、`radii[r]`、`dirs[i]`、`u.lights[li]` 在部分驱动下触发寄存器数组崩溃）；固定偏移/方向采用辅助函数 `switch` 或显式展开，光源循环展开为 4 次独立调用 `eval_single_light(...)`。
4. **R32Float 精度与零扩展依赖**：
   - 深度纹理采用 `TextureFormat::R32Float`（杜绝 `R16Float` 11-bit 尾数在求导时产生的等高线阶梯条纹），WGSL 内通过 `textureLoad` 实现手动 4-tap 双线性插值，不依赖 `float32-filterable` 特性。
   - `SidecarStore` 内置 `1×1` 中性兜底纹理（`depth=0.5`, `lm194_normal=(0.5,0.5,1.0,0.0)`, `material_mask=(0.0,0.0,0.0,0.0)`），异步深度未就绪前渲染绝不报错。

## 2. Uniform 与数据契约

- `RelightSlot`（`Copy, Clone, Debug, PartialEq, Serialize, Deserialize`, `#[serde(default)]`）：
  - `enabled: bool`, `kind: u8` (`1=Point, 2=Spot, 3=Softbox, 4=Rim`), `azimuth: f32` (`-180..180`), `elevation: f32` (`-75..85`), `distance: f32` (`0.3..3.0`), `intensity: f32` (`0..200`), `kelvin: f32` (`2000..10000`), `color_sat: f32` (`0..100`), `color_hue: f32` (`0..360`), `cone_angle: f32` (`15..120`), `softness: f32` (`0..100`), `shadow: f32` (`0..100`), `falloff: f32` (`0..100`), `target_offset: [f32; 2]`。
- `AdjustParams` 新增 12 个 `#[serde(default)]` 字段：
  - `relight_enabled: bool`, `relight_preset: u8`, `relight_amount: f32`, `relight_ambient: f32` (85.0), `relight_bg_dim: f32`, `relight_delight: f32` (25.0), `relight_sss: f32` (65.0), `relight_normal_strength: f32` (100.0), `relight_ao: f32` (35.0), `relight_active_slot: u8`, `relight_lights: [RelightSlot; 4]`, `relight_anchor: Option<[f32; 4]>` (`[face_cx_norm, face_cy_norm, face_h_norm, yaw_deg]`)。
- `RelightUniforms`（WGSL `std140` 16 字节对齐，总大小 320 字节）：
  - `global_ctrl: vec4<f32>`, `surface_ctrl: vec4<f32>`, `region: vec4<f32>`, `camera: vec4<f32>`, `lights: array<LightSlot, 4>`（每槽 4 × `vec4<f32>` = 64B，4 槽共 256B）。
- 锚点坐标系转换：
  - 使用 `anchor = params.relight_anchor.unwrap_or([0.5, 0.42, 0.35, 0.0])` 将每盏灯的球坐标 `(azimuth, elevation, distance)` 与 `target_offset` 映射至以人物面部中心在深度图平面处反投影为圆心的 3D 视空间坐标 `pos_type.xyz` 与聚光朝向 `dir_outer.xyz`。

## 3. SDK 侧车生成与资源共享

- **零重复 ONNX 会话**：将 `overlays/lens_blur.rs` 中的 `SHARED_DEPTH_ESTIMATOR` 与异步深度缓存调度抽离或公开复用至 `overlays/relight.rs`（共用 `"pm-depth-async"` 调度与 `session.doc.depth_map`）。
- **三张侧车图构建**：
  1. `depth_r32f` (`R32Float`)：基于 `DepthMap` 执行保边双边/引导平滑 + Toggle 轮廓边缘锐化；预热期使用人脸椭圆解析深度兜底。
  2. `lm194_normal` (`Rgba8Unorm`)：基于 `PhotoAnalysis` 的人脸 bbox / `landmarks_194` / `pose_euler` 构造鼻梁脊与面颊穹顶局部法线及面部混合权重 `w`。
  3. `material_mask` (`Rgba8Unorm`)：`R = FaceSkin | BodySkin`, `G = Hair`, `B = Eyes | Lips | Teeth | Brows | Glasses`, `A = Person`；在语义分析未完成前用人脸/躯干解析椭圆兜底。
- **渲染前自动发布**：`SessionState` 在 `preview`、`direct_display`、`viewport`、`region` 及 `export` 路径均确保 `params.is_relight_active()` 时触发 `PhotoAnalysis` 并在 GPU 提交前调用 `backend.set_relight_sidecar(...)`。
