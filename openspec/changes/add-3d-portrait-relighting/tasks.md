# Tasks: add-3d-portrait-relighting

## 1. OpenSpec 文档建立与校验
- [x] 1.1 创建 `openspec/changes/add-3d-portrait-relighting/`（`proposal.md`、`design.md`、`tasks.md`、`specs/portrait-relighting/spec.md`）并通过 `openspec validate add-3d-portrait-relighting --type change --strict`。

## 2. Engine 数据契约、色彩工具、预设与 WgpuBackend 接口 (`rust/engine`)
- [x] 2.1 在 `render_types/adjust.rs` 与 `render_types/defaults.rs` 定义 `RelightSlot` 及 `AdjustParams` 12 项 `#[serde(default)]` 字段，保证 `Copy` 与向后兼容。
- [x] 2.2 实现 `AdjustParams::is_relight_active()`、`AdjustParams::reset_relight()`、`apply_relight_preset(params, preset_id)`（6 款预设）与 `relight_light_linear_rgb(kelvin, hue_deg, sat_pct)`。
- [x] 2.3 在 `uniforms` / `wgpu_params.rs` 实现 `RelightParams` 打包（以 `relight_anchor` 为锚点），并在 `WgpuBackend` 新增 `set_relight_sidecar`。

## 3. GPU `S4.5` 重打光着色器与管线集成 (`rust/pm-gpu-engine`)
- [x] 3.1 新增 `NodeId::PortraitRelight`（纳入 `PROTECTED_S7` & `PROTECTED_CROP`）及 `SidecarStore` 上的 `RelightSidecar`（含 1×1 中性兜底纹理）。
- [x] 3.2 编写 `shaders/s45_portrait_relight.wgsl` 与 `passes/portrait_relight.rs`（支持 `Rgba16Float` + `Rgba32Float`、手动 `R32Float` 双线性、单边 min-`|dz|` 法线 + `LM194` 融合、双尺度 AO、16 步 IGN 软影、Pre-Integrated SSS、Kajiya-Kay 发丝高光、Ratio Image + 对数双边 `S_orig`，并规避 NVIDIA 动态数组索引问题）。
- [x] 3.3 接入 `CorePipeline::encode_s4_to_s6_stages`（`skin_frame` 后、`tone_frame` 前）与 `validate_direct_target`，完善 `tests/shaders.rs` 结构体偏移与 WGSL 校验。

## 4. SDK 异步深度/法线/材质侧车生成与全渲染路径绑定 (`rust/pm-sdk`)
- [x] 4.1 抽取共享 `SHARED_DEPTH_ESTIMATOR` + `"pm-depth-async"` 缓存逻辑，新增 `overlays/relight.rs` 构建保边 `depth_r32f`、`lm194_normal` 与 `material_mask`。
- [x] 4.2 更新 `PhotoAnalysis` 触发条件及 `preview`、`direct_display`、`viewport`、`region`、`export` 路径，在 `is_relight_active()` 时自动发布 `set_relight_sidecar` 并补充 `overlays::tests` 单测。

## 5. 桌面端 UI、画布 2.5D 手柄与跨图相对灯位同步 (`rust/pm-desktop`)
- [x] 5.1 在 `InspectorTab::Beauty` 新增「3D 人像打光」面板（6 款预设、4 盏灯槽、Shoemake 3D 半球轨迹球与参数滑块，适配 Dark/Light 主题与 `i18n`）。
- [x] 5.2 实现画布 2.5D 灯光拖拽手柄叠加层（含 `reachable` 防重叠错开与 `H` 键隐藏）。
- [x] 5.3 在批量同步 `apply_sync_to_photo` 接入基于人脸 `bbox + pose_euler` 的跨图相对灯位重锚定。

## 6. 编译、单元测试与全量校验
- [x] 6.1 运行 `pm-gpu-engine --test shaders`、`pm-ai --lib model_manifest`、`pm-sdk --lib raw_owned::tests`、`pm-sdk --lib overlays::tests` 与 `cargo check --locked --workspace` 并验证 `openspec validate --all --strict`。
