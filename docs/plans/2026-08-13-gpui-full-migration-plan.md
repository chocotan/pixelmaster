---
title: "Qt → gpui-kit 全量迁移实施计划"
type: refactor
date: 2026-08-13
artifact_contract: ce-unified-plan/v1
artifact_readiness: implementation-ready
execution: code
---

# Qt → gpui-kit 全量迁移实施计划

## Goal Capsule

| Field | Decision |
|---|---|
| Objective | 用 gpui-kit v0.6 一次性全量替换 Qt UI 层（10 个面板/控件，~8200 LOC C++），引擎零改动。 |
| Product boundary | `src-tauri/engine` 的纯 Rust API（`ProductHalideEngine` / `HalideEngine` / `AdjustParams` / `Frame`）是唯一像素入口；新 UI 直接以 crate 依赖调用，不再经过 cbindgen C ABI。 |
| Runtime shape | 单 gpui 桌面进程；引擎调用收束在独立渲染线程，latest-wins 合并队列（移植 CanvasPanel 现有模式）。 |
| Compatibility posture | .pmp 工程 JSON 格式（version 2）不变；Qt 产物保留到 P6 最后删除，随时可回退。 |
| Execution profile | P0 脚手架 → P1 外壳/画廊 → P2 视口+引擎桥 → P3 调整面板群 → P4 人像/局部影调 → P5 工程/导出 → P6 删 Qt。每阶段有验收命令。 |
| Stop conditions | 若 gpui 在目标平台无法以 RenderImage 达到交互预览帧率（1536px 边长下滑杆拖动 ≥ 20fps），停在 P2 并回报，不进入面板迁移。 |

## 关键事实（迁移前已核对）

- 引擎纯 Rust API：`ProductHalideEngine::spawn_resolved(ResolvedHalideWorker)`、`load_source(&DecodedImage)`、`render_rgba(w, h, &AdjustParams) -> Frame{rgba: Vec<u8>, width, height, gpu_ms, mip}`、`export_rgba`、`set_curve_points` / `set_local_curve_points` / `set_face_mask_rgba` / `set_local_mask_bank` / `set_inpaint_patches` / `set_geometry_anchors` / `set_custom_mask_bank` / `source_rgb_statistics` / `read_source_roi_rgb8` / `thumbnail` / `decode_file`（见 `src-tauri/engine/src/product_halide.rs`、`lib.rs`、`decode.rs`）。
- 线程契约：同一引擎实例的调用必须由调用方串行化（`pm_engine.h` 头部注释；Qt 在 CanvasPanel 的 per-engine `QThreadPool`(maxThreadCount=1) 里执行）。`HalideEngine` 内部本身是 `Mutex<HalideClient>`，跨线程共享安全，但产品层仍用单渲染线程做合并与排序。
- Qt 渲染节奏（`qt/panels/CanvasPanel.cpp`）：任何参数变化 → `scheduleRender()` 合并 → `requestRender(edge)`；交互中 edge=1536，停顿后 `reRenderInteractive`/全尺寸 `pendingRenderEdge_=4096` 终渲。此策略原样搬进 Rust。
- .pmp：`~/PixelMaster/*.pmp`，JSON `{version:2, current:int, photos:[{path, params…}]}`，含标量参数、HSL 8×3、曲线控制点、局部调整对象（`qt/ProjectStore.cpp`）。`AdjustParams` 已是 `serde::{Serialize,Deserialize}`（`serde(rename_all="camelCase", default)`），直接整棵序列化即可覆盖 ProjectStore 全部字段。
- gpui-kit v0.6 = gpui-base + gpui-component + gpui-shell 单 crate：有 Slider / Dock / ColorPicker / Charts；**没有**曲线编辑器、直方图、HSL 扇区网格——这三件自绘 canvas。图像显示走 `img()` / `RenderImage`（RGBA 上传）。
- Qt UI 清单与 LOC：MainWindow 2412（QStackedWidget 画廊↔编辑器）、GalleryPanel、FilmstripPanel、AdjustmentPanel 510、PortraitPanel 135、LocalTonePanel 1075（语义蒙版局部调整）、CanvasPanel 1020（渲染队列/直方图/蒙版叠加/前后对比）、CurveWidget（Hermite）、HistogramWidget、HslGrid（8 扇区）、ResetSlider（双击重置）、ToolGroup。
- 设计系统：`design/DESIGN.md`（#16181D/#1E2128/#262A33、accent #6E8BFF、AI accent #9B7BFF、4px 网格、11/12/13/14/20px 字阶、28px 滑杆行高、6px/4px/999px 圆角）。

## Crate 结构

新增一个 workspace 成员，其余不动：

```
src-tauri/
  engine/            # 不动
  pm-ai/             # 不动
  pm-domain/         # 不动
  pm-halide-worker/  # 不动
  pm-render-contract/# 不动
  pm-app/            # 新增：gpui 桌面应用（binary crate）
    Cargo.toml       # deps: engine (path), gpui-kit 0.6, serde, serde_json, anyhow, image(缩略图解码)
    src/
      main.rs        # gpui Application 启动、窗口、根视图
      theme.rs       # 主题常量（见下）
      state.rs       # Entity 状态模型
      bridge.rs      # 引擎桥：渲染线程 + latest-wins 队列
      project.rs     # .pmp serde 读写（替代 ProjectStore）
      panels/
        mod.rs
        gallery.rs       # 对应 GalleryPanel
        filmstrip.rs     # 对应 FilmstripPanel
        canvas.rs        # 对应 CanvasPanel 的视图部分（RenderImage 视口）
        adjustment.rs    # 对应 AdjustmentPanel
        portrait.rs      # 对应 PortraitPanel
        local_tone.rs    # 对应 LocalTonePanel
      widgets/
        curve.rs         # 自绘 Hermite 曲线（对应 CurveWidget）
        histogram.rs     # 自绘 RGB 直方图（对应 HistogramWidget）
        hsl_grid.rs      # 自绘 8 扇区网格（对应 HslGrid）
        reset_slider.rs  # 双击重置滑杆行（gpui-kit Slider 薄封装）
        tool_group.rs    # 对应 ToolGroup
```

决策：单 binary crate、模块分区，不再拆 lib——应用层没有第二个消费者，拆 crate 是空架子。
P6 时删除 `qt/` 与 `engine/src/capi.rs`（C ABI 随 Qt 一起退役）。

## 状态模型（gpui Entity）

三个 Entity，面板视图 `cx.observe` 订阅；不建第四个。

```rust
// state.rs
pub struct ProjectState {           // 对应 ProjectStore + GalleryPanel 数据
    pub store: Option<project::Project>,  // 已加载 .pmp
    pub summaries: Vec<project::ProjectSummary>,
    pub current: Option<usize>,           // 当前照片 index
}

pub struct EditorState {            // 对应 MainWindow 编辑态 + 各面板参数源
    pub params: AdjustParams,             // 单一事实来源（引擎 serde 类型直接复用）
    pub curves: [Vec<(f32, f32)>; 4],     // master/R/G/B 控制点
    pub local_curves: HashMap<u8, [Vec<(f32,f32)>; 4]>, // 按 record
    pub mode: AppMode,                    // Library | Develop | AiRetouch | Export
    pub compare: CompareState,            // 前后对比
    pub mask_overlay: Option<Arc<RenderImage>>,
    pub hsl_target_active: bool,
}

pub struct RenderState {            // 对应 CanvasPanel 输出侧
    pub frame: Option<Arc<RenderImage>>,  // 最新预览帧（RenderImage 由桥线程产物构建）
    pub source_size: (u32, u32),
    pub histogram: Option<SourceRgbStatistics>,
    pub engine_status: EngineStatus,      // Ready/Rendering/WorkerDown(msg)
}
```

事件流（单向，无回环）：
面板控件改值 → 更新 `EditorState.params` → `cx.notify` → `canvas.rs` 观察者调 `bridge.submit(params_snapshot, viewport_size)` → 桥线程渲染 → `cx.update(|cx| RenderState.frame = …)` → 视口重绘。

`AdjustParams` 直接作为编辑态类型：引擎定义已带 serde/default/范围注释，不新建镜像 struct（Qt 的 PmAdjustments↔面板字段逐个拷贝代码整体删除）。16KB 的 bank 字段按 `Arc<AdjustParams>` 快照传桥，避免每次 clone 16KB×队列。

## 引擎桥（bridge.rs）

把 CanvasPanel 的 C++ 队列模式原样写成 ~120 行 Rust：

```rust
pub struct RenderBridge {
    tx: mpsc::Sender<Cmd>,           // Cmd::Render{params: Arc<AdjustParams>, w, h, settle: bool}
                                     // Cmd::LoadSource(PathBuf) | Cmd::Sidecar(..) | Cmd::Export{..}
    latest: Arc<Mutex<Option<RenderReq>>>,  // latest-wins 合并槽
    wake: Arc<Condvar>,
}
// 渲染线程（std::thread，非 tokio——引擎是阻塞同步 API）：
//   loop { 取 latest 槽（清空）→ engine.render_rgba(w,h,&params) →
//          把 Frame.rgba 包装成 RenderImage 经 gpui 的 foreground executor 投递回 UI }
```

规则：
1. **交互/终渲两级**：拖动中 submit edge=1536；300ms 无新参数后 settle edge=4096（对齐 `pendingRenderEdge_`）。等价于 Qt 的 `reRenderInteractive()`。
2. **合并**：拖动期间多帧请求在 `latest` 槽相互覆盖，渲染线程永远只画最新参数——与 CanvasPanel `scheduleRender` 行为一致。
3. **串行化**：所有引擎调用（含 sidecar 上传、export）都走这一个线程的 `Cmd` 通道，满足 pm_engine.h 的串行契约；`HalideEngine` 内部锁兜底。
4. **首帧/换图**：`LoadSource` 走 `decode_file` → `engine.load_source`，完成后投递 `source_size` 与直方图统计（`source_rgb_statistics`）到 `RenderState`。
5. **失败恢复**：`render_rgba` 返回 Err → `engine.explicit_retry_renderer()` 一次 → 仍败则 `RenderState.engine_status = WorkerDown`（对应 Qt `retryRenderer`）。

## 主题常量（theme.rs）

一对一映射 DESIGN.md，全部 `const`：

```rust
pub const APP_BG: u32      = 0x16181D;
pub const PANEL_BG: u32    = 0x1E2128;
pub const RAISED_BG: u32   = 0x262A33;
pub const RAISED_BORDER:u32= 0x333845;
pub const HAIRLINE: u32    = 0x2B303B;
pub const ACCENT: u32      = 0x6E8BFF;
pub const AI_ACCENT: u32   = 0x9B7BFF;
pub const TEXT_1/2/3       = 0xE8EAF0 / 0x9BA1AE / 0x5A606D;
pub const SUCCESS/WARN/ERR = 0x4CAF7D / 0xE0A44B / 0xE05C5C;
pub const HISTO_R/G/B      = 0xE05C5C / 0x4CAF7D / 0x5C8DE0;
pub const GRID: f32 = 4.0;            // 间距一律 GRID 倍数
pub const ROW_H: f32 = 28.0;          // 滑杆行高
pub const PANEL_PAD: f32 = 12.0;
pub const R_PANEL/R_BTN/R_PILL = 6.0 / 4.0 / 999.0;
```

字阶：micro 11 / label 12 / body 13 / section 14 (600) / title 20；数值用 JetBrains Mono（bundle 进 assets，CJK 回落系统 PingFang SC / Microsoft YaHei / Noto Sans CJK）。图标用 Lucide SVG 内联，1.5px 描边，活动态染 ACCENT/AI_ACCENT。

## 面板映射表

| Qt（LOC） | gpui 目标 | 实现方式 |
|---|---|---|
| MainWindow 2412（QStackedWidget 双模式） | `main.rs` 根视图 + `AppMode` 切换 | 模式枚举切子树；左 36px 工具轨（Library/Develop/AI Retouch/Export），右 Dock 检查器 |
| GalleryPanel（.pmp 网格） | `panels/gallery.rs` | gpui-component list/grid + 工程卡片（封面用 `decode::thumbnail` JPEG） |
| FilmstripPanel | `panels/filmstrip.rs` | 底部横滚 72px 缩略图条，选中 ACCENT 1px 边，角标评分点/AI 徽标 |
| CanvasPanel 1020（渲染队列/直方图/蒙版/前后对比） | `panels/canvas.rs` + `bridge.rs` + `widgets/histogram.rs` | 队列逻辑进桥；视口 `img(RenderImage)`；对比=同帧裁剪两半 + 拖柄 divider；蒙版叠加=第二张 RenderImage 半透明 |
| AdjustmentPanel 510（全局影调/HSL/校准） | `panels/adjustment.rs` | `ResetSlider` 行列表；HSL 段用 `hsl_grid.rs`；校准 6 滑杆组 |
| PortraitPanel 135 | `panels/portrait.rs` | 同上模式，控件染 AI_ACCENT |
| LocalTonePanel 1075（语义蒙版局部调整） | `panels/local_tone.rs` | record 选择器（6 mask × 17 semantic 列表）+ 复用 adjustment 行组件 + 局部曲线/HSL 页签 |
| CurveWidget（Hermite） | `widgets/curve.rs` | **自绘 canvas**：控制点拖动、Hermite 采样折线、通道切换；改动即 `bridge` 发 `set_curve_points` |
| HistogramWidget | `widgets/histogram.rs` | **自绘 canvas**：RGB 三色叠加（HISTO_R/G/B），数据源 `source_rgb_statistics` |
| HslGrid（8 扇区） | `widgets/hsl_grid.rs` | **自绘 canvas**：8 扇区色轮，拖动改 `params.hsl[sector]` |
| ResetSlider（双击重置） | `widgets/reset_slider.rs` | gpui-kit Slider 薄封装：label 左/轨道中/单值右（可编辑），双击回 `AdjustParams::default()` 对应字段 |
| ToolGroup | `widgets/tool_group.rs` | 分组图标按钮，活动态 ACCENT |

裁剪：CanvasPanel 的 `setAdjustment(int field,…)` 等十余个按字段编号入口全部删除——面板直接写字段，编号映射表随之消失。

## .pmp 工程格式迁移

格式不变（version 2，向后兼容存量文件）。`project.rs` 用 serde 重写 ProjectStore（~150 行替 ~500 行 C++）：

```rust
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Project { pub version: u32, pub current: i32, pub photos: Vec<PhotoEntry> }
pub struct PhotoEntry {
    pub path: PathBuf,
    #[serde(flatten)] pub params: AdjustParams,   // camelCase 平铺，兼容旧文件
    pub curves: Option<[[(f32,f32);_];4]>,        // 旧字段名保持一致
    // 旧版散字段（setParam/setObjectParam/setHsl/setCurve）读取时做一次
    // legacy→AdjustParams 归一化后按新结构回写（仅 load 路径，~60 行）
}
```

- 旧文件字段缺失 → `AdjustParams::default()` 经 `#[serde(default)]` 自动补齐（引擎 serde 已带 bank 74→110 record 迁移逻辑，直接继承）。
- 写入策略沿用 Qt：`~/PixelMaster/*.pmp`，缩进 JSON，临时文件 + rename 原子写。
- 验收：用仓库内/用户目录存量 .pmp 双向往返（load→save→diff 语义等价）。

## 构建脚本

新增 `scripts/build-gpui.sh`（仿 `build-qt.sh` 骨架）：
1. `scripts/build-halide-backend-workers.sh`（**原样复用**，产出三后端 worker）。
2. `cargo build --release -p pm-app`。
3. 打包：二进制 + `halide-workers/` + `models/`（依 `config/model-manifest.json`）+ 内嵌字体资源 → `build/pixelmaster-gpui/`。
worker 发现沿用 `ProductHalideEngine::resolve_worker()` 既有规则（exe 旁 `halide-workers/`），不改引擎。

## 分阶段实施与验收

**P0 脚手架（0.5d）**
- 建 `pm-app` crate，gpui-kit 0.6 空窗口 + theme.rs 常量 + 字体加载。
- 验收：`cargo check -p pm-app && cargo run -p pm-app` 弹出 #16181D 窗口；`cargo test -p engine` 不回归。

**P1 外壳与画廊（1d）**
- 工具轨 + AppMode 切换 + GalleryPanel（project.rs list/create/remove）+ Filmstrip 静态版。
- 验收：运行后画廊列出 `~/PixelMaster/*.pmp` 真实工程；新建工程落盘；`jq .version ~/PixelMaster/x.pmp` == 2。

**P2 视口与引擎桥（1.5d）— 风险闸门**
- bridge.rs + canvas.rs RenderImage 视口 + openPhoto + 单滑杆（exposure）实时预览 + 直方图。
- 验收：`cargo run -p pm-app -- example-arw/<某RAW>`；拖曝光滑杆画面实时变化；日志打印 `gpu_ms`，1536 边长交互帧率 ≥20fps、4096 终渲正确落地。**不达标即停线回报（Stop condition）。**
- 对照：同一文件在 Qt 版（`scripts/build-qt.sh` 产物）视觉对比，参数语义一致。

**P3 调整面板群（2d）**
- adjustment.rs 全部全局影调/校准滑杆、curve.rs（4 通道）、hsl_grid.rs、reset_slider/tool_group。
- 验收：每控件拖动→画面变化；双击滑杆复位；曲线点增删拖→引擎 `set_curve_points` 生效；`scripts/verify-halide-release.sh` 全绿（引擎未动，应无回归）。

**P4 人像 + 局部影调（2d）**
- portrait.rs（AI_ACCENT）、local_tone.rs：record 选择、局部 HSL/曲线（`set_local_curve_points`）、蒙版叠加开关、sidecar 上传指令（face/local mask/patches/anchors）接 `pm-ai` 现有分析产物。
- 验收：加载含分析缓存的照片，切换 6×17 record 参数独立生效；蒙版叠加渲染正确；前后对比拖柄可用。

**P5 工程持久化 + 导出队列（1d）**
- .pmp 双向兼容读写、参数随照片切换恢复快照、Export 模式批量队列（每文件进度条，`export_rgba` 走桥线程）。
- 验收：存量 Qt 生成 .pmp 在 gpui 版打开参数一致；gpui 保存后 Qt 版（未删前）打开一致；批量导出 N 张 JPEG 与 Qt 导出逐字节/感知一致。

**P6 退役 Qt（0.5d）**
- 删 `qt/`、`engine/src/capi.rs` 与 cbindgen 生成步骤、`scripts/build-qt*.sh`、`scripts/verify-qt-release.sh`；README/docs 指针更新。
- 验收：`cargo build --release --workspace` 全绿；`scripts/verify-release.sh` 全绿；git 历史中 qt/ 可随时检出（天然回退）。

总计约 8.5 人日。

## 风险与回退

| 风险 | 缓解 | 回退 |
|---|---|---|
| gpui Linux 渲染/输入法/CJK 成熟度 | P0/P2 尽早验证；字体显式回落链 | 停在 P2 前 Qt 完全可用 |
| RenderImage 每帧 RGBA 上传带宽（4096² RGBA=64MB） | 交互帧锁 1536；复用 ImageBuffer；必要时降 settle 频率 | 同 Qt 的 edge 策略本身就是基线，Qt 走同一堆缓冲，不会更差 |
| 曲线/直方图/HslGrid 自绘工作量低估 | P3 独占 2d；Hermite 采样代码从 CurveWidget.cpp 逐行移植 | 无——这是必交付功能 |
| .pmp legacy 散字段兼容遗漏 | P5 双向往返测试 + 存量文件样本集 | Qt 未删前用户可手工回开 |
| 引擎 C ABI 删除破坏其他消费方 | 全仓 grep `pm_engine.h`/`capi` 确认仅 Qt 引用后再删 | git revert 单 commit |
| gpui-kit 0.6 API 变更/缺组件 | Cargo.lock 钉版本；缺件全部自绘（本计划已假设三件套自绘） | — |

全局回退原则：P6 之前 `qt/` 与构建脚本一行不动，`git checkout` 即恢复完整可发布 Qt 版。

## 关键取舍（ponytail）

- 引擎一行不改，C ABI 整体退役——gpui 应用与 engine 同 workspace，直接 path 依赖，`PmAdjustments`(16KB 手排 C 布局) 与 `PmFrame` 指针协议全删。
- 状态层只有 3 个 Entity；`AdjustParams` 直接当编辑态用，不建镜像类型（Qt 的字段编号映射代码是最大的一块可删复杂度）。
- 渲染队列不是新设计：CanvasPanel 的 latest-wins + 1536/4096 两级策略原样翻成 ~120 行 Rust（mpsc + Mutex/Condvar），不引 tokio。
- .pmp 格式不动；serde flatten + default 继承引擎已有的 bank 迁移逻辑，legacy 归一化只在 load 路径约 60 行。
- 未发明的东西：无独立 design-token crate、无状态管理框架、无 IPC 层——gpui 的 `cx.observe`/`notify` 已覆盖。

### Critical Files for Implementation
- src-tauri/engine/src/product_halide.rs - 新 UI 直接调用的引擎 API 面（render_rgba/sidecar/统计）
- qt/panels/CanvasPanel.cpp - 渲染队列/合并/两级渲染策略的移植蓝本
- qt/ProjectStore.cpp - .pmp 格式与 legacy 字段布局的唯一权威来源
- design/DESIGN.md - theme.rs 全部常量与密度规范的来源
- src-tauri/engine/src/lib.rs - AdjustParams/Frame 定义与 serde 迁移逻辑，状态模型直接复用
