# 第一篇：系统总架构、单源 WGSL ABI 与无头会话引擎

高像素无损 RAW 暗房与多模型 AI 人像精修软件在工程演进中普遍面临四类结构性挑战：**跨层循环依赖**（UI 状态、GPU 纹理句柄与推理上下文相互渗透导致无法独立演进）、**Host/Shader 二进制契约漂移**（CPU 侧参数打包与 GPU 着色器 `std140`/`std430` 内存对齐或枚举位标志失步引发静默渲染伪影）、**管线冷启动卡顿**（新增计算着色器漏绑磁盘管线缓存导致驱动首次编译掉帧），以及**前端耦合锁死批处理能力**（渲染与精修逻辑绑定窗口事件循环，无法在无头命令行实现像素级一致的自动化出图）。

PixelMaster Studio 全栈基于原生 Rust 构建（`egui 0.31` + `wgpu 24` + `LibRaw`/`rawler` + `ONNX Runtime`），从工作区拓扑、构建期代码生成到运行时会话并发模型建立了一套编译期与测试期双重闭环的工程架构。

> [!IMPORTANT]
> **核心架构壁垒速览**
> - **10-Crate 严格单向分层零循环**：自底向上划分为 L0 零内部依赖契约层、L1 原生 GPU 计算层、L2 编解码/色彩与 AI 推理层、L3 无头会话编排层、L4 原生桌面与 CLI 双表现层，配合独立构建工具链杜绝反向引用。
> - **Rust ↔ WGSL 编译期单源 ABI 零偏移漂移**：`pm-render-contract` 单源生成 `$OUT_DIR/shared_abi.wgsl` 注入全部着色器，结合 `#[repr(C, align(16))]` `bytemuck::Pod` 结构体与 `naga::proc::Layouter` 逐字段 `size_of`/`offset_of!` 自动校验及 `4096 B` Uniform 硬上限，根除跨驱动布局错位。
> - **无头 `pm-sdk::Session` 一核多端**：零窗口系统依赖的会话内核同时驱动 60fps `egui/wgpu` 共享设备直通渲染桌面端与 `pm-cli` 无头批处理命令行，保证交互预览、分块导出与离线批量交付像素级同源。
> - **`xtask` 自动化架构与质量门禁**：静态解析 `Cargo.toml` 阻断跨层依赖泄漏，源码级扫描拦截漏配 `PipelineCache` 的 GPU 管线回归，并执行双语词条全集校验实现零漏译。

---

## 1. 10-Crate 单向分层与编译期架构门禁（`xtask`）

### 1.1 工作区五层单向依赖拓扑

根工作区 `Cargo.toml` 由 10 个职责正交的 Crate 组成。依赖方向严格自上而下，L0 基础层零内部工作区依赖，图形上下文与 AI 运行时按层按需收敛，任何下层模块均不感知上层调度器或前端形态：

```mermaid
flowchart TD
    subgraph Gate["构建与质量门禁 (Build & CI Gate)"]
        xtask["xtask (arch-check / translations / baseline-run)"]
    end

    subgraph L4["L4 多端表现层 (Frontends)"]
        pm_desktop["pm-desktop (egui 0.31 + egui-wgpu 原生桌面工作台)"]
        pm_cli["pm-cli (info / render / batch 无头命令行)"]
    end

    subgraph L3["L3 无头会话与任务编排层 (Headless Orchestration)"]
        pm_sdk["pm-sdk (Session / SessionCacheHub / 分块导出 / 批量选片)"]
    end

    subgraph L2["L2 图像色彩引擎与本地 AI 推理层 (Domain Engines)"]
        pm_engine["pm-engine (LibRaw / rawler / DCP / Lensfun / XMP / WgpuBackend)"]
        pm_ai["pm-ai (ONNX Runtime / 人脸人体场景解析 / 精修与形变网格)"]
    end

    subgraph L1["L1 原生 GPU 计算执行层 (GPU Compute)"]
        pm_gpu["pm-gpu-engine (wgpu 24 / RenderGraph / S0-S7 WGSL / ManagedPipelineCache)"]
    end

    subgraph L0["L0 零内部依赖基础契约层 (Foundations)"]
        pm_domain["pm-domain (纯领域身份 / 区域坐标 / 源文件指纹)"]
        pm_contract["pm-render-contract (CONTRACT_VERSION=8 / 单源 GPU ABI / 显存预算契约)"]
        pm_cache["pm-cache (跨进程内容寻址存储 / 48 GiB 9 分区配额 / SingleFlight)"]
    end

    pm_desktop --> pm_sdk
    pm_desktop --> pm_engine
    pm_desktop --> pm_gpu
    pm_desktop --> pm_contract
    pm_desktop --> pm_cache

    pm_cli --> pm_sdk
    pm_cli --> pm_engine

    pm_sdk --> pm_ai
    pm_sdk --> pm_engine
    pm_sdk --> pm_contract
    pm_sdk --> pm_cache

    pm_ai --> pm_engine
    pm_ai -.->|"wgpu-backend (optional)"| pm_gpu
    pm_ai --> pm_domain
    pm_ai --> pm_contract
    pm_ai --> pm_cache

    pm_engine -.->|"wgpu-backend (default)"| pm_gpu
    pm_engine --> pm_contract
    pm_engine --> pm_cache

    pm_gpu -->|"runtime + build.rs"| pm_contract
    pm_gpu --> pm_cache

    xtask -.->|"静态审计 Cargo.toml / WGSL / i18n"| L4
    xtask -.->|"静态审计管线缓存与依赖边界"| L1
```

### 1.2 10-Crate 职责边界矩阵

| 分层 | Crate 名称 | 工作区路径 | 内部工作区依赖 | 核心职责与架构红线 |
|---|---|---|---|---|
| **L0** | `pm-domain` | `rust/pm-domain` | 无 | 全局开启 `#![forbid(unsafe_code)]`；定义跨 AI 与编排层共享的实体身份、归一化区域坐标与源文件指纹值对象。 |
| **L0** | `pm-cache` | `rust/pm-cache` | 无 | 跨进程内容寻址磁盘缓存（SQLite 索引 + `zstd` 原子落盘）、48 GiB 9 分区非借用配额、租约心跳、`SingleFlight` 并发去重、`ByteBudgetLru` 与 `VerifiedSourceToken` 源校验。 |
| **L0** | `pm-render-contract` | `rust/pm-render-contract` | 无 | 全局单一真相源（`CONTRACT_VERSION = 8`）：安全包络（`100 MP` / `16384 px` 源上限、`192 px` 最大 Halo）、`gpu_abi` 单源生成器、语义槽位、自定义蒙版文档、光学反映射数学、显存预算协议与 `RevisionSnapshot`。 |
| **L1** | `pm-gpu-engine` | `rust/pm-gpu-engine` | `pm-render-contract`、`pm-cache` | `wgpu 24`（Vulkan / Metal / DX12）原生计算内核：DAG `RenderGraph`、`TexturePool`、`StagingRing`、`ManagedPipelineCache`、S0–S7 核心管线、人像/妆容/重打光/`LocalProGradingPass`/`TransferL3Pass` 及有界显存分块导出框架；严禁感知相机格式或项目结构。 |
| **L2** | `pm-engine` | `rust/engine` | `pm-cache`、`pm-render-contract`、`pm-gpu-engine`（可选） | `LibRaw`（`bindgen`）与纯 Rust `rawler` 双路 RAW 解码、光栅编解码（JPEG/PNG/TIFF/WebP/JXL/EXR）、`.dcp` DNG 1.6 色彩配置、Lensfun 光学矫正、`.xmp` 预设、曲线/Oklab 点颜色数学、`Project`/`PhotoEntry` 工程模型及实现 `RenderBackend` 的 `WgpuBackend`。 |
| **L2** | `pm-ai` | `rust/pm-ai` | `pm-domain`、`pm-cache`、`pm-render-contract`、`pm-engine`、`pm-gpu-engine`（可选） | 基于 `ort` 动态加载 ONNX Runtime（CUDA / CoreML / DirectML / CPU 回退），封装 SCRFD 人脸检测、142+52 关键点、人脸/人体/场景分割、深度与精修推理、Delaunay/解析形变网格、连拍选片评分与 `ModelCatalogSnapshot` 权重锁定。 |
| **L3** | `pm-sdk` | `rust/pm-sdk` | `pm-engine`、`pm-cache`、`pm-ai`、`pm-render-contract` | **零 GUI 依赖**的无头单图处理会话与编排中枢：管理 `Session` 生命周期、`SessionCacheHub`、显存分级准入、拦截器与事件总线、L1/L2/L3 精修合成、手工工具状态、流式分块/交付导出与离线批量 AI 选片。 |
| **L4** | `pm-desktop` | `rust/pm-desktop` | `pm-sdk`、`pm-engine`、`pm-gpu-engine`、`pm-render-contract`、`pm-cache` | 原生桌面工作台（`egui 0.31` + `egui-wgpu` + AccessKit 无障碍树）：`.pmn` 多图工程崩溃安全持久化、同设备 Direct-GPU 零回读显示、`PhotoSession`/`Activity` 互斥事务状态机、预览/导出双线程隔离与 5,000+ 图有界胶片带。 |
| **L4** | `pm-cli` | `rust/pm-cli` | `pm-sdk`、`pm-engine` | 零窗口系统依赖的无头命令行前端，提供 `info`、`render` 与 `batch` 子命令，直接复用 `pm-sdk::Session` 执行 RAW/光栅渲染、预设套用与成品交付。 |
| **Gate** | `xtask` | `rust/xtask` | 无（解析工作区源码与清单） | 工作区静态架构守护与国际化校验工具，提供 `arch-check`、`translations` 与 `baseline-run` 自动化门禁。 |

### 1.3 `xtask` 静态架构门禁与管线缓存防回归

在快速迭代中，仅靠代码审查难以阻止底层库误引上层符号或新写 GPU Pass 遗漏编译缓存。`rust/xtask/src/main.rs` 将三项核心工程纪律固化为自动化检查命令：

1. **单向依赖红线扫描（`xtask arch-check` 第一阶段）**：直接解析 L0–L2 各 Crate `Cargo.toml` 的 `[dependencies]` 与 `[build-dependencies]` 表，按黑名单静态阻断跨层污染——例如在 `pm-render-contract` 与 `pm-cache` 中严禁出现 `egui`、`wgpu`、`ort`、`pm-engine`、`pm-sdk`；在 `pm-gpu-engine` 与 `pm-engine` 中严禁出现 `egui`、`ort`、`pm-sdk`、`pm-ai`；在 `pm-ai` 中严禁反向依赖 `egui` 或 `pm-sdk`。
2. **`PipelineCache` 零遗漏门禁（`xtask arch-check` 第二阶段）**：遍历 `rust/pm-gpu-engine/src` 下所有生产源码（自动剥离 `#[cfg(test)]` 测试块），定位全部 `create_compute_pipeline(` 与 `create_render_pipeline(` 调用点并在后续 12 行窗口内检测描述符字段；一旦发现 `cache: None` 立即报错失败。该规则强制所有计算与渲染管线接入 `rust/pm-gpu-engine/src/pipeline_cache.rs` 中的 `ManagedPipelineCache`——后者采用 88 字节 `PMWGPUP1` 版本化二进制信封（封装后端适配器信息、`SHADER_ABI_REV`、`LAYOUT_ABI_REV` 与负载双 SHA-256 校验和，单槽上限 `128 MiB`，区分 `Ui` 与 `Worker` 双槽位），校验不匹配或文件损坏时自动隔离坏块并回退空缓存，绝不污染 GPU 设备上下文。
3. **双语国际化零漏译门禁（`xtask translations`）**：扫描 `rust/pm-desktop/src` 全部生产源码中的 `tr("...")` 与 `tr_str("...")` 中文词条字面量，与英文词典 `rust/pm-desktop/src/i18n/en.rs` 的键集合做差集比对；任何新增界面文案若缺失对应译文，构建门禁即刻拦截并打印缺失键清单。

---

## 2. 编译期单源 Rust → WGSL GPU ABI 契约（`pm-render-contract`）

大型跨平台 GPU 图像引擎最隐蔽的缺陷往往发生在 Rust 宿主代码与 WGSL 着色器的边界：同一位标志在两侧手写两遍导致语义反转、`vec3<f32>` 在 `std140`/`std430` 下的 16 字节对齐填充使后续字段整体错位 4 字节，或复杂调色 Pass 的 Uniform 块膨胀突破部分平台驱动上限。PixelMaster 通过**构建期单源代码生成**与**`naga` 编译器布局反射断言**构建了零漂移的双向闭环。

### 2.1 构建期单源生成 `$OUT_DIR/shared_abi.wgsl`

`rust/pm-render-contract/src/gpu_abi.rs` 是跨 CPU 分析、宿主参数打包与 WGSL 着色器解码的唯一权威定义源，集中声明了九大类二进制契约：

- **语义槽位与人脸掩码通道**：`PERSON_SLOTS`（多人独立槽位）、`SEMANTICS_PER_SLOT`、`BANK_STRIDE` 以及 `LocalToneSemantic`（全身、服装、面部皮肤、颈部皮肤、发丝、虹膜、眼白等 17 类局部语义索引）和 `FaceMaskChannel` 四通道定义。
- **类型安全位标志与混合枚举**：通过 `#[repr(transparent)]` 封装 `u32` 位掩码（`RetouchCompositeFlags`、`RetouchKeepTextureFlags`、`TransferL3Flags`、`WarpProtectMask`）以及 `#[repr(u32)]` 判别式 `RetouchBlendModeCode`（覆盖多头祛斑、中性灰保饱和、卧蚕保护、服装上下装分治等 11 种合成模式）和 64 位妆容人物掩码 `MakeupSlotMask`（低位字优先编码为 `vec2<u32>`）。
- **物理与几何算法常数**：Mode B 面部解析形变锚点表步长与椭圆保护半径（`warp_mode_b`）、L1→L2→L3 线性光差异传递阈值（`retouch_constants`）、镜头畸变与透视反映射增益（`lens_constants`）以及 `REC601_LUMA` / `REC709_LUMA` 亮度权重。

`pm-gpu-engine` 在 `[build-dependencies]` 中引入 `pm-render-contract`。构建脚本 `rust/pm-gpu-engine/build.rs` 监听 `semantics.rs`、`gpu_abi.rs` 与 `geometry.rs` 的变更，调用 `emit_wgsl_abi_header()` 生成 `const PM_*: ...` 声明，经 `compact_wgsl_header()` 按每行 12 条常量紧凑排版（控制 S6 分块组装着色器总行数预算）后幂等写入 `$OUT_DIR/shared_abi.wgsl`（内容未变时不触碰文件 `mtime`，避免触发全量重编译），最终由各着色器模块通过 `include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl"))` 在编译期拼接注入。

| 契约域（`pm-render-contract`） | Rust 权威定义 | 生成的 WGSL 符号 / 约束 | 消除的典型跨端缺陷 |
|---|---|---|---|
| 全局尺寸与分块包络 | `MAX_SOURCE_PIXELS` / `MAX_RENDER_HALO` | `100 MP`（单边 `16384`）、Halo `<= 192 px` | 防止超大画布字节计算溢出及串行滤波越界采样 |
| 局部语义与槽位寻址 | `LocalToneSemantic` / `MakeupSlotMask` | `PM_PERSON_SLOTS`、`PM_SEM_*`、`PM_MAKEUP_SLOT_MASK_*` | `UNIFORM_NONE = 1 << PERSON_SLOTS` 哨兵消除第 4 人物槽位掩码冲突 |
| 精修合成与 L3 传递 | `RetouchCompositeFlags` / `TransferL3Flags` | `PM_RETOUCH_FLAG_*`、`PM_RETOUCH_MODE_*`、`PM_TRANSFER_L3_*` | 根除 11 种混合模式枚举与线性光/f16 量化位标志在宿主与着色器间错位 |
| 解剖保护与光学反映射 | `WarpProtectMask` / `warp_mode_b` / `lens_constants` | `PM_WARP_*`、`PM_LENS_*`、`PM_REC709_LUMA` | 保证 CPU 侧形变网格规划、窗口反推与 GPU 采样数学逐位一致 |

### 2.2 16 字节对齐 `Pod` 缓冲与 `naga::proc::Layouter` 逐字段校验

针对结构化 Uniform 与 Storage Buffer，`rust/pm-gpu-engine/src/uniforms/` 下的宿主结构体（如 `ColorParams`、`ToneParams`、`ProGradingUniform`、`ProGradingRecordGpu`、`S0RawDemosaicUniform`、`RelightParams`、`LocalControlRecord`）严格采用 `#[repr(C)]` 或 `#[repr(C, align(16))]` 并实现 `bytemuck::Pod + Zeroable`，所有向量字段统一对齐为 `[f32; 4]` / `[u32; 4]` 四元组，从源头杜绝 12 字节 `[f32; 3]` 在 Vulkan、Metal 与 DX12 驱动间的隐式填充歧义。

在此基础上，集成测试 `rust/pm-gpu-engine/tests/shaders.rs` 直接调用 `wgpu` 底层的 `naga` 着色器编译器前端与布局器，对所有独立 `.wgsl` 文件及运行时动态拼装变体（SDR `Rgba16Float` / HDR `Rgba32Float`、S3/S6 分块与全图变体）执行两项硬性断言：

```rust
// 1. 构建期单源生成 (rust/pm-gpu-engine/build.rs)
let header = compact_wgsl_header(&pm_render_contract::gpu_abi::emit_wgsl_abi_header());
fs::write(out_dir.join("shared_abi.wgsl"), header)?;

// 2. 测试期 Naga AST 布局反射与 4096B Uniform 硬上限校验 (rust/pm-gpu-engine/tests/shaders.rs)
let module = naga::front::wgsl::parse_str(wgsl_src)?;
naga::valid::Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
let mut layouter = naga::proc::Layouter::default();
layouter.update(module.to_ctx())?;

// 强制所有 var<uniform> 全局绑定不超过 4096 字节跨平台可移植红线
assert!(layouter[var.ty].size <= 4096);

// 逐结构体比对 WGSL 编译后 span/offset 与 Rust 编译期 size_of/offset_of!
assert_eq!(wgsl_span, std::mem::size_of::<ColorParams>());
assert_eq!(wgsl_offset("guide_options"), std::mem::offset_of!(ColorParams, guide_options));
```

任何在 Rust 或 WGSL 单侧增删字段、调换顺序或引入对齐空洞的修改，无需启动真机 GPU 即可在毫秒级 `cargo test -p pm-gpu-engine --test shaders` 中被精准捕获。

---

## 3. 无头会话引擎（`pm-sdk::Session`）与多端并发隔离

### 3.1 `pm-sdk::Session` 内核与世代取消令牌

`pm-sdk::Session`（定义于 `rust/pm-sdk/src/session/`）是完全剥离窗口工具包的单图处理状态机。每个 `Session` 独占当前照片的解码文档 `LoadedDocument`、`RenderBackend` 渲染句柄、手工工具层状态 `ManualToolsState` 与分层缓存中枢 `SessionCacheHub`，并通过三套横切机制治理资源与并发：

- **显存分级策略与跨进程准入**：`VramBudgetStrategy` 按物理显卡能力划分为 `LowVram6GB`、`StandardVram12GB` 与 `HighVram24GB` 三档，协同跨进程 `GlobalGpuBudgetCoordinator` 按 `Interactive`、`Settled`、`Export` 优先级调度 GPU 纹理池配额与 ONNX 模型驻留。
- **拦截器管线与领域事件总线**：`InterceptorChain` 串联 `CancelGuardInterceptor`（前置快速取消短路）与 `SlowFrameMetricsInterceptor`（慢帧阶段耗时采集），配合 `EventBus` 解耦性能追踪与核心渲染逻辑。
- **世代隔离协作取消（`rust/pm-sdk/src/operation.rs`）**：`CancellationToken` 内部维护单调递增的 `AtomicU64` 世代号与活动操作租约 `OperationLease`。请求在排队等待会话锁之前即通过 `capture()` 冻结 `OperationStamp`；一旦调用 `cancel()`，不仅原子递增世代号使队列中尚未获锁的陈旧请求失效，还会穿透触发底层 `pm-ai` 的 `InferenceCancellation` 中断在途推理，且后续 `reset()` 绝不会复活旧世代任务。

### 3.2 桌面端 `PhotoSession` / `Activity` 互斥事务与三线程并发解耦

原生桌面端 `rust/pm-desktop` 将高频 UI 交互、单图异步预览推理与后台百张批量导出严格隔离在三个独立执行域中：

1. **UI 主线程与 `Activity` 互斥状态机（`rust/pm-desktop/src/app/session.rs`）**：
   - `PhotoSession` 以单调递增的 `source`（切图纪元）与 `edit`（当前片编辑修订号）追踪视图状态，并通过 `Activity` 枚举保证同一时刻仅有一个工具独占画布手势事务：
     - `Activity::Adjust`：常规全局（`Adjustment::Global`）与局部蒙版（`Adjustment::Local`）调色。当源图窗口与自定义蒙版已在显存驻留时，主线程直接在共享 `wgpu::Device` 上经 `Session::try_render_display_with_fidelity()` 零 CPU 回读直写窗口纹理（结合 `TransferL3Pass` 实时传递 L1→L2 精修增量）；若遇视口未驻留（`DisplayRoiNotResident`）则透明回退后台工作线程。
     - `Activity::Manual { tool, before }`：接管液化、修复与仿制图章画笔手势，支持快速连续液化笔触排队（`queue_liquify_dabs`），按笔写入 `PhotoHistory`，取消时精确回滚至进入前捕获的 `before` 工具快照而不触碰调色参数。
     - `Activity::Compose(Box<Composition>)`：独立构图草稿事务，裁剪、旋转与透视变形拥有草稿内独立撤销/重做栈，确认时折叠为单条照片历史，放弃时零污染丢弃草稿与在途自动几何校正通道。
     - `Activity::AiRemove { before }`：异步智能去杂物与祛路人事务，消除结果仅定向合并入 `manualRepair` 层以完整保留手工液化网格，支持选区掩码撤销重放与在途任务随时中止。
   - 切换照片（`Desktop::select`）或跨历史跳转前必须先通过 `finish_exclusive_activity` 结算互斥事务，严防跨图状态串扰。
2. **常驻预览工作线程（`rust/pm-desktop/src/render.rs` 中的 `Worker`）**：持有前台预览 `Session`（共享窗口 `wgpu::Device`）。快速拖动滑杆时，`Target::advances()` 自动合并已过时的交互帧并保证延迟返回的交互近似帧绝不覆盖定稿帧或对比视图；无竞态门控 `RenderGate`（维护 `next_seq`、`running_seq`、`cancelled_up_to`）与每图独立的 `Foreground::interest` 令牌确保中止陈旧渲染或快速切图（`< 140 ms` 自动识别 `rapid_switch`）时，取消信号不会误伤后续 `Tool`、`Overlay` 或取色 `Sample` 命令。
3. **独立批量导出工作线程（`rust/pm-desktop/src/export/queue.rs` 中的 `pm-export`）**：运行在 `8 MiB` 独立栈的命名线程 `pm-export` 上，懒加载**完全独立的 `PipelineCacheSlotKind::Worker` 导出 `Session`**。提交百张批导时仅克隆剥离了撤销栈的轻量只读 `PhotoEntry` 快照，按批次一次性锁定 `ModelCatalogSnapshot` 模型清单与源文件 `FileStamp`，通过 `BackgroundCacheHandle` 跨会话安全共享底层 `pm-cache` 分析与解码缓存；单张异常由 `catch_unwind` 隔离跳过而不中断整批队列，用户取消则经 `ExportCancel` 直连导出会话 `CancellationToken` 原子清退临时文件。

```mermaid
flowchart LR
    subgraph Desktop["pm-desktop 原生桌面进程"]
        UI["UI 主线程 (PhotoSession / Activity 互斥状态机)"]
        Preview["预览工作线程 (Worker + RenderGate 世代门控)"]
        ExportW["导出工作线程 (pm-export 8MiB + ExportCancel)"]
    end

    subgraph CLI["pm-cli 无头批处理进程"]
        CliMain["pm-cli (info / render / batch)"]
    end

    S_Prev["前台 Session (共享窗口 wgpu::Device / Slot::Ui)"]
    S_Exp["导出 Session (独立设备上下文 / Slot::Worker)"]
    S_Cli["无头 Session (零窗口依赖 / 批处理流式交付)"]
    Cache["pm-cache 跨进程内容寻址缓存 (BackgroundCacheHandle / SingleFlight)"]

    UI -->|"已驻留 ROI: Direct-GPU 零回读直写"| S_Prev
    UI -->|"未驻留 ROI / 手工笔触 / AI 分析"| Preview
    Preview --> S_Prev
    UI -->|"只读 PhotoEntry 快照 + 取消信号"| ExportW
    ExportW --> S_Exp
    CliMain --> S_Cli

    S_Prev --> Cache
    S_Exp --> Cache
    S_Cli --> Cache
```

### 3.3 无头命令行 `pm-cli` 零 GUI 复用同一渲染与 AI 管线

得益于 `pm-sdk` 的纯无头设计，`rust/pm-cli/src/main.rs` 在不链接 `egui`、`winit` 或任何系统显示服务器库的前提下，仅用三百余行封装即提供了完整的命令行生产力入口（支持 `arw`、`cr3`、`nef`、`dng`、`raf`、`iiq` 等 24 种 RAW 与光栅格式）：

- **`pm-cli info <input>`**：调用 `Session::open` 执行场景线性元数据解析，输出包含尺寸、色彩编码、拍摄白平衡与镜头EXIF的格式化 JSON。
- **`pm-cli render` 与 `pm-cli batch`**：通过 `pm-engine::presets::xmp` 原生解析 Adobe `.xmp` 预设或 `.pmpreset` JSON（按源文件是否为 RAW 自适应调用 `EditPreset::apply_with_strength` 构建 `Recipe`），随后直接调用与桌面端完全同源的 `Session::export_with_delivery`（`rust/pm-sdk/src/session/export/handler.rs`）：
  - **广色域与多格式编码**：支持 `srgb`、`p3`（Display P3）与 `adobe`（Adobe RGB 1998）目标色域转换及嵌入式 ICC v2 配置文件写入，覆盖 JPEG、PNG、TIFF 与纯 Rust 无损 JPEG XL（`zune-jpegxl`，不透明画布自动紧凑化为 3 通道 RGB）。
  - **目标体积上限二分质量收敛**：当指定 `--max-kb` 时，`rust/engine/src/encode.rs` 中的 `encode_jpeg_with_options` 先测试目标上限质量 `max_q`，若超限则在 `[15, max_q - 1]` 区间内执行最多 6 轮优化霍夫曼表二分搜索，在严格满足字节预算的前提下收敛至最高可用画质。
  - **画框水印合成与原子发布**：在长边Lanczos3缩放后按比例绘制 `--border` 留白边框与 `--watermark` 水印，注入脱敏或完整源图 EXIF，最后经 `persist_with_policy` 校验源图未篡改且任务未取消后将临时文件原子重命名为目标成品，并向标准输出打印单行 JSON 耗时与体积遥测。

```bash
# 1. 无头解析 RAW 场景线性元数据、拍摄白平衡与镜头 EXIF
pm-cli info DSC00128.ARW

# 2. 单图套用 Adobe XMP 预设，转换至 Display P3 广色域并输出无损 JPEG XL（附带留白画框与水印）
pm-cli render DSC00128.ARW -o out/portrait.jxl --preset film_warm.xmp \
  --format jxl --color-space p3 --max-edge 4096 --border 3.5 --watermark "PixelMaster Studio"

# 3. 目录级 RAW 批量出图，启用霍夫曼优化二分质量搜索严格收敛单图体积 <= 1800 KB
pm-cli batch ./shoot_raws -o ./delivery_jpg --preset studio_clean.xmp --format jpg --max-kb 1800
```

---

## 4. 架构设计权衡与跨篇技术导航

### 4.1 核心架构权衡对比表

| 设计维度 | PixelMaster 架构决策 | 常规图像软件常见方案 | 核心工程收益 | 固有代价与工程治理手段 |
|---|---|---|---|---|
| **模块拓扑与守护** | 10-Crate 五层单向依赖 + `xtask arch-check` 静态门禁 | 单体大仓库或 UI/Engine/AI 双向按需互相引用 | 零循环编译、增量构建快，`pm-sdk` 天然具备零 GUI 可移植性 | 跨层共享类型需下沉至 L0；由 `pm-domain` 与 `pm-render-contract` 统一承接契约定义 |
| **Host ↔ Shader ABI** | `build.rs` 单源生成 `shared_abi.wgsl` + `naga` `offset_of!` 测试期反射校验 | 手工双写 Rust/C++ 与着色器头文件，或运行时动态反射绑定 | 编译/测试期 100% 拦截位标志漂移、`vec3` 对齐错位与 `>4096 B` Uniform 越界，运行时零反射开销 | 新增 Uniform 字段须遵循 16 字节四元组显式布局；由 `shaders` 测试集提供即时反馈 |
| **GPU 管线生命周期** | `ManagedPipelineCache`（`PMWGPUP1` 双 SHA-256 校验）+ `xtask` 扫描禁绝 `cache: None` | 依赖显卡驱动隐式内存缓存，部分辅助 Pass 裸创建管线 | 二次启动管线构建耗时降至毫秒级，坏缓存自动隔离不崩设备，杜绝新 Pass 漏配回归 | 需维护 `SHADER_ABI_REV` 版本号；ABI 升级后自动平滑失效重建独立槽位文件 |
| **多端会话与并发模型** | 无头单图 `pm-sdk::Session` + 桌面预览/导出双独立 `Session` 隔离 | 渲染状态与窗口 UI 树紧耦合，预览与导出争抢同一全局可变引擎锁 | 桌面 60fps 调色与后台百张 RAW 批导互不阻塞，`pm-cli` 零 GUI 像素级复用全部管线 | 双会话需避免重复解码与重复推理；通过 `BackgroundCacheHandle` 共享 `pm-cache`（`SingleFlight` 去重）化解 |
| **桌面实时预览通路** | 共享 `wgpu::Device` Direct-GPU 直写纹理 + 未驻留时异步 `Worker` 双轨回退 | 全量 GPU→CPU 回读像素再重传 UI 纹理，或强制同步阻塞主线程等纹理加载 | 常规调色与 L3 精修传递全程零 CPU 像素拷贝，极端大图/复杂手工路径亦绝不卡死界面 | 需精确追踪 ROI 驻留与编辑纪元；由 `DisplayRoiNotResident` 类型化回退与 `RenderGate` 世代门控兜底 |

### 4.2 白皮书跨篇延伸导航

本篇确立了工作区分层、单源 GPU ABI 与无头会话并发骨架，各子系统的算法与实现细节请继续阅读同系列专题篇章：

- [公开技术文档总览](../README.md)
- [双引擎场景线性 RAW 与色彩光学](raw-and-color-science.md)：深入 `pm-engine` 的 `LibRaw`/`rawler` 场景线性解码、DNG 1.6 `.dcp` 三光源插值与 Lensfun 光学反映射。
- [零回读 Direct-GPU 渲染与分块导出](gpu-rendering-and-export.md)：剖析 `pm-gpu-engine` S0–S7 核心计算图、`TransferL3Pass` 增量传递与 100MP 受限显存 Halo 分块流式导出。
- [显存分级治理与多级缓存](caching-vram-and-culling.md)：详解 `pm-cache` 48 GiB 九分区内容寻址存储、跨进程 VRAM 预算协调器、`.pmn` 工程容器与 5,000+ 图 AI 选片缓存。
- [几何塑形、解析形变与实时液化](geometric-sculpting-and-liquify.md)：拆解面部/人体解析形变网格、解剖保护掩码与 GPU 实时液化位移场合成。
- [智能消除、主体保护与纹理修复](smart-removal-and-healing.md)：阐述交互选区分割、路人自动评分检测、主体保护策略与高频纹理修复管线。
- [57 阶段 AI 人像精修 DAG 与高低频肤质保护引擎](portrait-retouch-engine.md)：解析 `pm-ai` 与 `pm-sdk` 的多模型人脸/人体语义解析、稀疏 ROI 精修编排与程序化美妆合成。
- [模型训练算法、损失设计与双层验收](model-training.md)：涵盖轻量化模型架构、在线教师蒸馏损失与双层实拍验收体系。
