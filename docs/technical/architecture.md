# 第一篇：系统总架构、单源 WGSL ABI 与无头会话引擎

高像素无损 RAW 暗房与多模型 AI 人像精修软件在长期工程演进中普遍面临四类结构性挑战：**跨层循环依赖**（UI 状态、GPU 纹理句柄与推理上下文相互渗透导致模块无法独立演进）、**Host/Shader 二进制契约漂移**（CPU 侧参数打包与 GPU 着色器 `std140`/`std430` 内存对齐或枚举位标志失步引发静默渲染伪影）、**管线冷启动卡顿**（新增计算着色器漏绑磁盘管线缓存导致驱动首次编译掉帧），以及**表现层耦合锁死批处理能力**（渲染与精修逻辑绑定窗口事件循环，无法在无头命令行实现像素级一致的自动化交付）。

PixelMaster Studio 全栈基于原生 Rust 构建（`egui 0.31` + `wgpu 24` + `LibRaw`/`rawler` + `ONNX Runtime`），从 10-Crate 单向分层拓扑、构建期单源 WGSL ABI 代码生成，到无头世代并发会话内核，建立了一套编译期、测试期与运行时三重闭环的工程架构。

> [!IMPORTANT]
> **核心架构壁垒速览**
> - **10-Crate 五层严格单向零循环**：自底向上划分为 L0 零内部依赖契约层、L1 原生 GPU 计算层、L2 色彩编解码与本地 AI 推理层、L3 无头会话编排层、L4 桌面与 CLI 双表现层，从根源阻断反向依赖。
> - **Rust ↔ WGSL 单源 ABI 与 `naga` 逐字节反射校验**：`pm-render-contract` 统一定义跨端常数与位标志，构建期生成 `$OUT_DIR/shared_abi.wgsl`；全部 GPU 缓冲结构体遵循 16 字节对齐 `bytemuck::Pod` 布局，由 `naga::proc::Layouter` 自动断言 `size_of`/`offset_of!` 一致性与 `var<uniform> <= 4096 B` 跨平台硬上限。
> - **无头 `pm-sdk::Session` 一核双端与世代取消隔离**：零窗口依赖的会话内核同时驱动 60fps `egui-wgpu` 同设备零回读桌面工作台与 `pm-cli` 无头批处理工具；`OperationStamp` 世代门控直连 `ort::session::RunOptions::terminate()`，确保切图或取消时零陈旧写回、零僵尸推理。
> - **`xtask` 静态架构与质量门禁**：静态解析 `Cargo.toml` 拦截跨层引用，源码级扫描阻断漏绑 `PipelineCache`（`cache: None`）的管线回归，并执行中英双语词典全集差集校验。

---

## 1. 10-Crate 单向分层与编译期架构门禁（`xtask`）

### 1.1 工作区五层单向依赖拓扑

根工作区 `Cargo.toml` 由 10 个职责正交的 Crate 组成。依赖方向严格自顶向下收敛：L0 基础层零工作区内部依赖，图形设备上下文收敛于 L1，文件编解码与神经网络推理隔离于 L2，任何底层模块均不感知上层会话调度器或前端窗口形态。

<p align="center"><img src="assets/ch01-layered-crates.svg" width="100%" alt="PixelMaster Studio 10-Crate 五层单向拓扑与 xtask 静态架构防火墙"><br><sub><i>图 1.1：10-Crate 五层单向依赖拓扑、一核双端表现层与 xtask 四重静态质量防火墙</i></sub></p>

### 1.2 10-Crate 职责边界矩阵

| 分层 | Crate 名称 | 工作区路径 | 内部工作区依赖 | 核心职责与架构边界红线 |
|---|---|---|---|---|
| **L0** | `pm-domain` | `rust/pm-domain` | 无 | 全局开启 `#![forbid(unsafe_code)]`；定义跨 AI 与编排层共享的实体身份、归一化区域坐标与源文件指纹值对象。 |
| **L0** | `pm-cache` | `rust/pm-cache` | 无 | 跨进程内容寻址磁盘缓存（SQLite 索引 + `zstd` 原子落盘）、`48 GiB` 九分区不互借配额、租约心跳、`SingleFlight` 并发去重、`ByteBudgetLru` 与 `VerifiedSourceToken` 源一致性校验。 |
| **L0** | `pm-render-contract` | `rust/pm-render-contract` | 无 | 全局单一真相源（`CONTRACT_VERSION = 8`）：画布包络（`100 MP` / 单边 `16384 px`、`192 px` 最大 Halo）、`gpu_abi` 单源生成器、50 槽语义寻址、光学反映射数学、`GpuPriority` 显存预算协议与 `RevisionSnapshot`。 |
| **L1** | `pm-gpu-engine` | `rust/pm-gpu-engine` | `pm-render-contract`（含 `build-dependencies`）、`pm-cache` | `wgpu 24`（Vulkan / Metal / DX12）原生计算内核：DAG `RenderGraph`、`TexturePool`、`StagingRing`、`ManagedPipelineCache`、S0–S7 核心管线、人像/妆容/重打光/`LocalProGradingPass`/`TransferL3Pass` 及有界显存分块导出框架；严禁感知相机格式或工程结构。 |
| **L2** | `pm-engine` | `rust/engine` | `pm-cache`、`pm-render-contract`、`pm-gpu-engine`（默认 `wgpu-backend`） | `LibRaw`（`bindgen`）与纯 Rust `rawler` 双路 RAW 解码、光栅编解码（JPEG/PNG/TIFF/WebP/JXL/EXR）、DNG 1.6 `.dcp` 色彩配置、Lensfun 光学矫正、`.xmp` 预设、曲线/Oklab 点颜色数学、`Project`/`PhotoEntry` 模型及 `WgpuBackend`。 |
| **L2** | `pm-ai` | `rust/pm-ai` | `pm-domain`、`pm-cache`、`pm-render-contract`、`pm-engine`、`pm-gpu-engine`（可选 `wgpu-backend`） | 基于 `ort` 动态加载 ONNX Runtime（CUDA / CoreML / DirectML / CPU），封装人脸检测、142+52 关键点、全身/面部/场景语义解析、57 阶段精修推理、形变网格、`InferenceCancellation` 推理中断与 `ModelCatalogSnapshot` 模型快照锁定。 |
| **L3** | `pm-sdk` | `rust/pm-sdk` | `pm-engine`、`pm-cache`、`pm-ai`、`pm-render-contract` | **零 GUI 依赖**的无头单图会话与编排中枢：管理 `Session` 生命周期、`SessionCacheHub`、`VramBudgetStrategy` 分级准入、拦截器与事件总线、L1/L2/L3 精修合成、手工工具状态、流式分块交付导出与离线批量选片。 |
| **L4** | `pm-desktop` | `rust/pm-desktop` | `pm-sdk`、`pm-engine`、`pm-gpu-engine`、`pm-render-contract`、`pm-cache` | 原生桌面工作台（`egui 0.31` + `egui-wgpu` + AccessKit 无障碍树）：`.pmn` 多图工程崩溃自愈持久化、同设备 Direct-GPU 零回读显示、`PhotoSession`/`Activity` 互斥手势事务、四线程前台工作组与独立批导线程隔离及 5,000+ 图有界胶片带。 |
| **L4** | `pm-cli` | `rust/pm-cli` | `pm-sdk`、`pm-engine` | 零窗口系统依赖的无头命令行前端（`332` 行轻量封装），提供 `info`、`render` 与 `batch` 子命令，100% 复用 `pm-sdk::Session` 执行 RAW/光栅渲染、预设套用与原子成品发布。 |
| **Gate** | `xtask` | `rust/xtask` | 无（直接解析工作区清单与源码） | 工作区静态架构守护与国际化校验工具，提供 `arch-check`、`translations` 与 `baseline-run` 自动化门禁。 |

### 1.3 `xtask` 静态架构防火墙与 `PMWGPUP1` 管线缓存治理

为防止多人协作中底层 Crate 误引上层符号或新增 GPU Pass 漏接编译缓存，`rust/xtask/src/main.rs` 将四道工程纪律固化为静态门禁：

1. **单向依赖红线扫描（`xtask arch-check` 阶段一）**：直接解析 L0–L2 各 Crate `Cargo.toml` 的 `[dependencies]` 与 `[build-dependencies]` 表并按层级黑名单拦截违规引入：
   - L0 契约层：`pm-render-contract` 与 `pm-cache` 严禁出现 `egui`、`wgpu`、`ort`、`pm-engine`、`pm-sdk`；`pm-domain` 严禁出现 `egui`、`wgpu`、`ort`、`pm-sdk`。
   - L1/L2 引擎层：`pm-gpu-engine` 与 `pm-engine`（`rust/engine/Cargo.toml`）严禁出现 `egui`、`ort`、`pm-sdk`、`pm-ai`；`pm-ai` 严禁反向依赖 `egui` 或 `pm-sdk`。
2. **`PipelineCache` 零遗漏扫描（`xtask arch-check` 阶段二）**：遍历 `rust/pm-gpu-engine/src` 全部生产源码（自动剥离 `#[cfg(test)]` 块并跳过测试/追踪辅助文件），定位每一处 `create_compute_pipeline(` 与 `create_render_pipeline(` 调用点，在其后 `12` 行描述符窗口内扫描 `cache: None`；一旦检出立即中断构建。该门禁强制所有计算与渲染管线接入 `rust/pm-gpu-engine/src/pipeline_cache.rs` 中的 `ManagedPipelineCache` 与同设备可重入 `ValidationScopeGuard`：

| 字节区间 | 字段名称 | 类型与约束 | 校验与容错语义 |
|---|---|---|---|
| `0..8` | `MAGIC` | `[u8; 8]` = `*b"PMWGPUP1"` | 识别版本化管线缓存头，拒绝裸驱动二进制块 |
| `8..12` | `FORMAT_VERSION` | `u32` (LE, `= 1`) | 信封格式版本演进门禁 |
| `12..16` | `slot` | `u32` (`Ui = 1`, `Worker = 2`) | 严格隔离前台交互会话与后台批导会话槽位，防止交叉覆写 |
| `16..48` | `key_sha256` | `[u8; 32]` | 覆盖 `backend/name/vendor/device/driver/wgpu=24`、`SHADER_ABI_REV = "pm-wgsl-abi-v6"` 与 `LAYOUT_ABI_REV = "pm-layout-v1"` |
| `48..56` | `data_len` | `u64` (`<= 128 MiB`) | 超出 `MAX_PIPELINE_CACHE_SLOT_BYTES` 时跳过落盘而不污染 GPU 设备 |
| `56..88` | `data_sha256` | `[u8; 32]` | 对 `88..` 驱动管线负载做完整 SHA-256 校验，拦截磁盘位翻转或半写损坏 |

   - **坏块自愈隔离与节流异步落盘**：加载时若任一字段不匹配，自动将坏文件重命名为 `.corrupt.<pid>.<seq>` 隔离并以 `fallback: true` 回退空缓存（保证 `RendererState::Ready` 永不因坏缓存退化为不可用）；运行期按 `5 s` 节流间隔由后台线程 `pm-pipeline-cache-save` 经临时文件 `sync_all()` + 原子 `rename` 刷新。同时，`ValidationScopeGuard` 利用线程局部引用计数按 `(thread, device_id)` 实现可重入互斥，使共享同一 `wgpu::Device` 的嵌套 `push_error_scope` / `pop_error_scope` 跨线程串行化且同线程零死锁。
3. **双语国际化零漏译门禁（`xtask translations`）**：提取 `rust/pm-desktop/src` 生产代码中全部包含中文字符的 `tr("...")` 与 `tr_str("...")` 字面量，与英文词典 `rust/pm-desktop/src/i18n/en.rs` 键集求差集；任何新增 UI 文案缺失英文映射均在提交前报错阻断。
4. **一键无头基线回归（`xtask baseline-run`）**：串联执行 `arch-check`、`translations`、`cargo test --locked -p pm-gpu-engine --test shaders` 与桌面端无头 `ui_review_tests`，在无显示器 CI 环境中完成全栈静态与契约验活。

---

## 2. 编译期单源 Rust → WGSL GPU ABI 契约（`pm-render-contract`）

跨平台 GPU 渲染引擎最隐蔽的线上缺陷常源于宿主代码与着色器边界的“双写失步”：位掩码在 Rust 与 WGSL 各自手写导致标志位错位、Rust `[f32; 3]`（`12 B`）与 WGSL `vec3<f32>`（`16 B` 对齐）混排使后续字段整体偏移 `4 B`，或复杂 Pass 的 Uniform 块突破跨平台 `4096 B` 兼容上限。PixelMaster 通过**构建期单源代码生成**与**`naga` 编译器 AST 布局反射断言**实现了编译与测试期 100% 静态闭环。

<p align="center"><img src="assets/ch01-single-source-abi.svg" width="100%" alt="单源 Rust 到 WGSL 编译期 ABI 生成与 Naga 16-Byte 内存布局反射校验"><br><sub><i>图 1.2：构建期单源生成 shared_abi.wgsl、16 字节四元组显式对齐与 naga::proc::Layouter 逐字段反射校验闭环</i></sub></p>

### 2.1 单源头生成 `$OUT_DIR/shared_abi.wgsl` 与九大契约域

`rust/pm-render-contract/src/gpu_abi.rs` 联合 `semantics.rs` 与 `geometry.rs` 构成了宿主参数打包、AI 掩码寻址与 WGSL 着色器解码的唯一权威定义源，覆盖九大二进制契约域：

1. **多人语义槽位与交织掩码寻址**：支持 `PERSON_SLOTS = 50` 个逻辑人物槽位（含独立人脸与未关联人体），密集页宽 `DENSE_SLOTS = 4`，每槽 `SEMANTICS_PER_SLOT = 17` 个通道（`LocalToneSemantic`：`WholePerson=0`、`Clothes=1`、`AllSkin=2`、`FaceSkin=3` 直至 `EyeWhite=15`、`Iris=16`），交织步长 `BANK_STRIDE = 68`（`4 × 17`）。
2. **人像四通道面具（`FaceMaskChannel`）**：精确绑定 RGBA8 侧车通道 `[FaceSkinAndNeck=0, Protection=1, BodySkin=2, UnderEyePouch=3]`。
3. **64 位妆容人物槽掩码（`MakeupSlotMask`）**：以 `UNIFORM_ALL = 0` 表示全选，以第一个越界位 `UNIFORM_NONE = 1u64 << PERSON_SLOTS`（即 `1u64 << 50`，按低位字优先编码为 `vec2<u32>(0u, 262144u)`）作为全禁哨兵，彻底消除早期 4 槽架构下 0 基索引 `slot 4`（第 5 人物槽）与禁用哨兵的位冲突。
4. **精修合成位标志与 11 种混合模式**：`#[repr(transparent)]` `RetouchCompositeFlags`（`HAS_MASK = 1<<0` 至 `ROI_DISPATCH = 1<<9` 共 10 个位标志，打包进 `CompositeParams.tex_dims.z`）与 `#[repr(u32)]` `RetouchBlendModeCode`（`Standard = 0`、`BlemishMultiHead = 1`、`BodyNeutralGraySat = 3`、`WocanKeep = 4`、`ClothesTopBottom = 8` 至 `MaskSupportOnly = 10`，打包进 `tex_dims.w`）。
5. **高频肤质保留契约（`RetouchKeepTextureFlags`）**：封装 `HAS_MASK`、`SOFTEN`、`LINEAR_WORKING`、`QUANTIZE_F16` 四位掩码（打包进 `KeepTextureParams.extent.z`）与 `KEEP_TEX_BOX_RADIUS = 2` 等滤波常数。
6. **L1→L2→L3 增量色彩传递（`TransferL3Flags`）**：封装 `CLEAN_NEIGHBORHOOD`、`QUANTIZE_F16`、`L3_IS_U8`（打包进 `TransferParams.l1_extent.z`）及 `TRANSFER_L3_EPS = 0.004`、`TRANSFER_L3_MAX_RATIO = 16.0` 比例钳制阈值。
7. **Mode B 解析面部形变与解剖保护（`warp_mode_b` / `WarpProtectMask`）**：统一每张脸 `ROWS_PER_FACE = 64`、`HEADER_ROWS = 4`、`MAX_OPS = 28` 锚点表步长及 `EYES`、`NOSE`、`MOUTH`、`SEM_TEETH`、`SEM_GLASSES` 等 10 位解剖保护掩码。
8. **镜头畸变与透视反映射常数（`lens_constants`）**：锁定 CPU 窗口反推与 GPU 采样的 `PERSPECTIVE_GAIN`、`DISTORTION_GAIN`、`PERSP_DENOM_MIN` 数学系数。
9. **跨端亮度权重（`color_constants`）**：统一 CPU 直方图统计与 WGSL 着色器的 `REC601_LUMA` 与 `REC709_LUMA` 向量常量。

构建脚本 `rust/pm-gpu-engine/build.rs` 监听上述三个契约源文件，调用 `emit_wgsl_abi_header()` 生成确定性顺序的 `const PM_*: ...;` 声明，经 `compact_wgsl_header()` 按每行 `12` 条常量紧凑折叠（确保注入头部后 S6 分块着色器仍严格控制在 `350` 行预算内），并在内容发生变化时才幂等覆写 `$OUT_DIR/shared_abi.wgsl`（避免无谓刷新 `mtime` 触发全量重编译）。在 `rust/pm-gpu-engine/src/passes/beauty_makeup/pipeline.rs` 中，`SHARED_ABI_WGSL` 通过 `include_str!(concat!(env!("OUT_DIR"), "/shared_abi.wgsl"))` 在编译期直接拼装进 S6 美妆管线（`s6_common.wgsl`、`s6_eyes.wgsl`、`s6_cosmetics.wgsl` 的全图与分块生产变体），其余独立 Pass 着色器则与 `gpu_abi.rs` 共享逐位一致的判别式定义并统一接受测试期编译反射检验。

| 契约类型（`pm-render-contract`） | 宿主打包目标槽位 | 生成的 WGSL 常量前缀 / 编码规则 | 防御的跨端二进制风险 |
|---|---|---|---|
| `LocalToneSemantic` (`0..=16`) | `BANK_STRIDE = 68` (`4 × 17`) | `PM_PERSON_SLOTS = 50u`、`PM_SEM_*` | 锁定持久化分析缓存与 68 通道局部调色掩码库物理偏移 |
| `MakeupSlotMask` (`u64`) | S6 `Params.flags.zw` (`vec2<u32>`) | `PM_MAKEUP_SLOT_MASK_NONE = vec2<u32>(0u, 262144u)` | 以 `1u64 << 50` 越界位作全禁哨兵，释放 `slot 4..49` 多人独立美妆寻址 |
| `RetouchCompositeFlags` / `BlendModeCode` | `CompositeParams.tex_dims.z` / `.w` | `PM_RETOUCH_FLAG_*` (`1u..512u`)、`PM_RETOUCH_MODE_*` (`0u..10u`) | 杜绝多头祛斑、卧蚕保留、上下装分治等 11 种合成模式与 f16 量化标志错位 |
| `RetouchKeepTextureFlags` / `TransferL3Flags` | `KeepTextureParams.extent.z` / `TransferParams.l1_extent.z` | `PM_KT_FLAG_*`、`PM_TRANSFER_L3_*` | 锁定高频肤质回填半径（`2u`）与 L1→L2→L3 线性光传递比率上限（`16.0`） |
| `WarpProtectMask` + `warp_mode_b` | Mode B `64` 行/脸解析形变锚点纹理 | `PM_WARP_ROWS_PER_FACE = 64u`、`PM_WARP_PROTECT_*` | 保证 CPU 形变求解器与 `aux_warp_analytic.wgsl` 椭圆保护半径及五官掩码逐位一致 |

### 2.2 `#[repr(C, align(16))]` 内存布局走查与 `naga::proc::Layouter` 断言

所有跨宿主与 GPU 传输的 Uniform 及 Storage 结构体（分别位于 `rust/pm-gpu-engine/src/uniforms/` 与对应 Pass 模块 `rust/pm-gpu-engine/src/passes/`）均声明为 `#[repr(C)]` 或 `#[repr(C, align(16))]` 并实现 `bytemuck::Pod + Zeroable`。除紧凑 `u32`/`f32` 数组型 Storage 记录（如 `64 B` 的 `LocalControlRecord`）外，Uniform 与复合结构体字段全部按 `[f32; 4]` / `[u32; 4]` 四元组显式对齐为 `16 B` 整数倍，彻底根除 `12 B` 三维向量引发的隐式填充歧义。

以下端到端代码切片展示了从 `build.rs` 单源注入、16 字节对齐 `Pod` 定义到 `rust/pm-gpu-engine/tests/shaders.rs` 编译期反射锁死的完整链路：

```rust
// 1. 构建期紧凑幂等生成 $OUT_DIR/shared_abi.wgsl (rust/pm-gpu-engine/build.rs)
let header = compact_wgsl_header(&pm_render_contract::gpu_abi::emit_wgsl_abi_header());
if fs::read_to_string(&dest).ok().as_deref() != Some(header.as_str()) {
    fs::write(&dest, header).expect("failed to write shared_abi.wgsl");
}

// 2. 宿主 16-Byte 四元组显式对齐结构体 (rust/pm-gpu-engine/src/uniforms/color.rs, 总长 800 B)
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct ColorParams {
    pub controls: [f32; 4],          // +0 B   (vec4f)
    pub finish: [f32; 4],            // +16 B  (vec4f)
    pub vignette: [f32; 4],          // +32 B  (vec4f)
    pub vignette_extra: [f32; 4],    // +48 B  (vec4f)
    pub grading: [[f32; 4]; 4],      // +64 B  (array<vec4f, 4>, 64 B)
    pub grade_control: [f32; 4],     // +128 B (vec4f)
    pub bw_mix: [[f32; 4]; 2],       // +144 B (array<vec4f, 2>, 32 B)
    pub calibration_sat: [f32; 4],   // +176 B (vec4f)
    pub hsl: [[f32; 4]; 8],          // +192 B (array<vec4f, 8>, 128 B)
    pub points: [PointColor; 8],     // +320 B (8 * 48 B = 384 B)
    pub config: [u32; 4],            // +704 B (vec4u)
    pub canvas: [f32; 4],            // +720 B .. guide_options: [f32; 4] @ +784 B
    pub parametric: [f32; 4],
    pub parametric_splits: [f32; 4],
    pub guide_transform: [f32; 4],
    pub guide_options: [f32; 4],
}

// 3. 测试期 Naga AST 校验与 Layouter 逐字段反射断言 (rust/pm-gpu-engine/tests/shaders.rs)
let module = naga::front::wgsl::parse_str(source)?;
naga::valid::Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
let mut layouter = naga::proc::Layouter::default();
layouter.update(module.to_ctx())?;

// (a) 强制全部 var<uniform> 全局变量 <= 4096 B 跨平台硬上限
for (_, var) in module.global_variables.iter() {
    if var.space == naga::AddressSpace::Uniform {
        assert!(layouter[var.ty].size <= 4096);
    }
}
// (b) 锁死 WGSL 编译后结构体 span/offset 与 Rust 编译期 size_of/offset_of!
let (c_span, c_off) = inspect_struct(&color_wgsl, "Params");
assert_eq!(c_span, std::mem::size_of::<ColorParams>());
assert_eq!(offset_of(&c_off, "hsl"), std::mem::offset_of!(ColorParams, hsl));
assert_eq!(offset_of(&c_off, "guide_options"), std::mem::offset_of!(ColorParams, guide_options));
```

集成测试 `rust/pm-gpu-engine/tests/shaders.rs` 在无物理 GPU 环境下直接驱动 `naga` 前端解析器、`Validator::validate` 与 `naga::proc::Layouter`，遍历全部独立 `.wgsl` 文件及运行时动态拼装的生产变体（`Rgba16Float` SDR / `Rgba32Float` HDR、`HostFma` / `CanonicalSse41` 算术路径、S3/S6 流式与分块变体），执行**`var<uniform> <= 4096 B` 容量红线断言**（辅以 `257 × vec4f = 4112 B` 的 `#[should_panic]` 负向回归测试）与**逐结构体 `span`/`offset_of!` 精确相等断言**：

| 宿主 Rust 结构体（所属模块） | WGSL 对应结构体与绑定空间 | 总字节数 | 关键字段字节偏移走查（`naga::Layouter` `offset` == `std::mem::offset_of!`） |
|---|---|---|---|
| `ColorParams`（`uniforms/color.rs`，`#[repr(C, align(16))]`） | `struct Params`（`s7_color_finish.wgsl`，`var<storage, read>`） | **`800 B`**（`50 × 16 B`） | `controls @ +0 B` → `grading[4] @ +64 B` → `hsl[8] @ +192 B` → `points: [PointColor; 8] @ +320 B`（`8 × 48 B`）→ `config @ +704 B` → `guide_options @ +784 B` |
| `ToneParams`（`uniforms/tone.rs`，`#[repr(C)]`） | `struct ToneParams`（`s5_tone_local.wgsl`，`var<uniform>`） | **`224 B`**（`14 × 16 B`） | `basic @ +0 B` → `white_balance @ +32 B` → `wb_matrix[3] @ +48 B` → `calibration[3] @ +96 B` → `statistics @ +144 B` → `resources @ +208 B` |
| `RelightParams` + `RelightLightGpu`（`uniforms/relight.rs`） | `struct RelightUniforms` / `LightSlot`（`s45_portrait_relight.wgsl`，`var<uniform>`） | **`320 B`** / 单灯 **`64 B`** | `global_ctrl @ +0 B` → `surface_ctrl @ +16 B` → `region @ +32 B` → `camera @ +48 B` → `lights[4] @ +64 B`（灯内 `cone_shadow @ +48 B`） |
| `S0RawDemosaicUniform`（`passes/s0_raw_demosaic.rs`） | `struct DemosaicParams`（`s0_raw_demosaic.wgsl`，`var<uniform>`） | **`192 B`**（`12 × 16 B`） | `dims @ +0 B` → `crop_rect @ +32 B` → `wb @ +96 B` → `camera[3] @ +112 B` → `hcg @ +160 B` → `gain_grid @ +176 B` |
| `ProGradingUniform` / `ProGradingRecordGpu`（`passes/local_pro_grading.rs`） | `ProGradingUniform`（`var<uniform>`）/ `ProGradingRecord`（`var<storage, read>`） | **`64 B`** / **`288 B`** | Uniform：`ai @ +0 B`、`custom @ +16 B`、`config @ +32 B`；Record：`header @ +0 B`、`detail1 @ +32 B`、`lut_meta @ +48 B`、`points[4] @ +96 B` |
| `LensBlurUniform`（`passes/lens_blur.rs`） | `struct LensBlurParams`（`lens_blur.wgsl`，`var<uniform>`） | **`48 B`**（`3 × 16 B`） | `controls @ +0 B` → `region @ +16 B` → `scale @ +32 B` |
| `LocalControlRecord`（`uniforms/local.rs`） | 局部控制记录表（`aux_local_controls.wgsl`，`var<storage, read>`） | **`64 B`** | `mask: u32 @ +0 B` → `semantic: u32 @ +4 B` → `values: [f32; 14] @ +8 B`（14 项局部曝光/色调/色温滑杆紧凑编码） |

---

## 3. 无头会话引擎（`pm-sdk::Session`）与多端并发状态隔离

### 3.1 `pm-sdk::Session` 横切治理与穿透式世代取消协议

`pm-sdk::Session`（`rust/pm-sdk/src/session/`）是完全剥离窗口系统的单图处理状态机，聚合当前图像解码上下文 `LoadedDocument`、`RenderBackend` 句柄、手工图层状态 `ManualToolsState` 与缓存中枢 `SessionCacheHub`，并通过三套正交基础设施治理资源与生命周期：

- **显存分级策略与四级跨进程准入**：`VramBudgetStrategy`（`rust/pm-sdk/src/runtime/vram_policy.rs`）按显卡档位提供 `LowVram6GB`、`StandardVram12GB` 与 `HighVram24GB` 三套内存配额策略，协同跨进程 `GlobalGpuBudgetCoordinator` 按 `GpuPriority` 四级优先级——`Foreground`（`P0` 交互帧与定稿预览）、`ExportActive`（`P2` 活动批导）、`BackgroundPrep`（`P3–P6` 后台预分析与预解码）、`Speculative`（`P7` 空闲算子预热）——仲裁 `wgpu` 纹理池与 ONNX 模型槽位驻留。
- **拦截器职责链与领域事件总线**：`InterceptorChain`（`rust/pm-sdk/src/runtime/interceptor.rs`）在每次 `Preview` / `Region` / `Export` 渲染前后串联 `CancelGuardInterceptor`（前置取消快速短路）与无锁原子计数的 `SlowFrameMetricsInterceptor`（区分交互帧与定稿帧慢帧阈值统计），配合 `EventBus` 解耦遥测与渲染主路径。
- **世代隔离穿透式取消（`rust/pm-sdk/src/operation.rs` + `rust/pm-ai/src/inference_cancellation.rs`）**：
  - `CancellationToken` 由三元组 `(Arc<AtomicBool>, Arc<AtomicU64>, Arc<Mutex<Option<ActiveOperation>>>)` 构成，分别维护会话快速取消位、单调递增世代号与当前活动操作槽。
  - **提交即冻结**：请求在排队等待 `Session` 互斥锁**之前**即调用 `capture()` 冻结携带当前世代号与会话所有权指针的 `OperationStamp`（跨会话混用印章将被 `Arc::ptr_eq` 直接拒绝）。
  - **无锁穿透终止 ORT 与防死锁双令牌提交**：任务获锁执行 `enter()` 时签发 RAII 租约 `OperationLease`，同步在线程局部存储挂载 `InferenceScope`；底层 `pm-ai` 每次发起神经网络推理均构造 `InferenceRun` 将 `Arc<ort::session::RunOptions>` 注册至当前活动槽。外部线程随时调用 `cancel()` 时，无需等待 `Session` 锁即可原子递增世代号（废止队列中所有待执行旧请求），并直调 `RunOptions::terminate()` 令底层 C++/CUDA 算子在途安全退出；即便随后立即调用 `reset()` 准备下一帧，旧任务的独立 `ActiveOperation::flag` 与过期世代号亦永不复活。提交产物时，`commit_with_interest` 按内部互斥锁指针地址（`Arc::as_ptr`）全局全序加锁核验双印章，彻底杜绝跨令牌嵌套死锁：

```rust
// 1. 排队等待 Session 锁前即冻结世代印章 (rust/pm-sdk/src/operation.rs)
let submitted_stamp: OperationStamp = token.capture();

// 2. 外部线程无锁穿透取消：递增世代号 + 直接终止在途 ONNX Runtime C++/CUDA 算子
pub fn cancel(&self) {
    let active = self.2.lock().unwrap_or_else(|p| p.into_inner());
    self.0.store(true, Ordering::Release);
    let _ = self.1.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
    if let Some(active) = active.as_ref() {
        active.flag.store(true, Ordering::Release);
        active.inference.cancel(); // -> ort::session::RunOptions::terminate()
    }
}

// 3. 导出落盘临界区：同一取消锁下校验源图未篡改 + 世代未过期后原子重命名 (export/handler.rs)
let out_path = export_file::write_with_policy(&options.path, &bytes, |temporary| {
    session.verify_export_inputs(session.export_uses_analysis(recipe))?;
    session.cancel.with_current_operation_commit(&operation, || {
        export_file::persist_with_policy(&options.path, temporary, source_path.as_deref(), options.overwrite)
    })
})?;
```

### 3.2 桌面端 `Activity` 互斥手势状态机与三大并发执行域

原生桌面端 `rust/pm-desktop` 将高频交互状态、前台多模型异步协作与后台重负载批量导出严格解耦在**三大并发执行域**中：

```mermaid
stateDiagram-v2
    [*] --> Adjust : 打开或切换照片 (source + 1)

    state "Activity::Adjust (全局 Global / 局部 Local)" as Adjust
    state "Activity::Manual { tool, before } (液化 / 修复 / 仿制图章)" as Manual
    state "Activity::Compose(Box of Composition) (裁剪 / 旋转 / 透视草稿)" as Compose
    state "Activity::AiRemove { before } (SAM 2 选区 + Big-LaMa 消除)" as AiRemove

    Adjust --> Manual : 进入手工画笔 (捕获 tool_state before 快照)
    Manual --> Adjust : 应用或切图 finish_exclusive_activity(true) 保留分笔 PhotoHistory
    Manual --> Adjust : 取消 Esc 回滚至 before 快照 (零调色参数污染)

    Adjust --> Compose : 进入构图工具 (独立草稿撤销栈)
    Compose --> Adjust : 确认应用 (折叠为单条 PhotoHistory 记录)
    Compose --> Adjust : 放弃修改 (丢弃草稿并忽略在途 Geometry 结果)

    Adjust --> AiRemove : 进入智能消除 / 景深祛路人
    AiRemove --> AiRemove : 选区吸附 / 执行消除 (仅定向合并入 manualRepair)
    AiRemove --> Adjust : 确认完成 (完整保留 manualLiquify 液化网格)
    AiRemove --> Adjust : 取消回滚 manualRepair 至 before 快照
```

1. **执行域一：UI 主线程与 Direct-GPU 零回读快路径（`rust/pm-desktop/src/app/session.rs`）**
   - `PhotoSession` 通过单调递增的 `source`（切图纪元）与 `edit`（编辑修订号）追踪文档演进，并以 `Activity` 枚举保证同一时刻仅有一个工具独占画布手势；任何切图、历史跳转或面板切换均须经 `finish_exclusive_activity` 结算（未提交的 `Compose` 草稿或未执行的 `AiRemove` 选区会自动弹出内联去留确认栏，绝不静默丢失或跨图串扰）。
   - 调色或局部蒙版交互先检查[同设备直显](../../rust/pm-desktop/src/render/direct.rs)条件。渲染器忙或所需资源尚未驻留时，窗口交给预览线程处理。[SDK 提交结果](../../rust/pm-sdk/src/runtime/display.rs)区分已提交、拒绝、取消和错误。一次 GPU 提交可能只写入中间纹理，屏幕呈现要看相应帧的日志。
2. **执行域二：前台四线程 `Worker` 协作组（`rust/pm-desktop/src/render.rs`）**
   为防止重型分割或生成式修复阻塞滑杆交互，`Worker` 内部按职责拆分为四个固定栈命名线程：
   - **`pm-preview`（8 MiB 栈）**　[预览线程](../../rust/pm-desktop/src/render/preview.rs)独占前台渲染器时，[取消控制](../../rust/pm-desktop/src/render/foreground.rs)按照片来源和渲染序号登记当前会话。无论会话来自预热还是临时创建，每帧都要登记。取消信号在锁外发出，预览线程等已发信号返回后才复位会话令牌，避免旧取消误伤下一个命令。`Target::advances()` 限制迟到的交互帧覆盖范围。
   - **`pm-local-masks`（`8 MiB` 栈，`render/analysis.rs`）**：异步执行多人检测与语义蒙版推理，绑定每图独立的 `Foreground::interest` 取消令牌；日志经独立 `pm-mask-log` 异步通道落盘，杜绝磁盘抖动阻塞推理。
   - **`pm-ai-remove`（`8 MiB` 栈，`render/ai_remove.rs`）**：采用**三阶段无锁协议**——阶段 1 短锁提取参考帧与保护掩码，阶段 2 **完全释放 `Renderer` 锁**独立运行 `SAM 2`、`Depth Anything V2`、`D-FINE-S` 与 `Big-LaMa`，阶段 3 短锁将补丁定向写入 `manualRepair` 快照，全程不卡死主界面预览。
   - **`pm-fast-preview`（`4 MiB` 栈）**：基于 `Condvar` 唤醒极速解码 `1600 px` 内嵌缩略图；配合 `< 140 ms` 连续切图自动识别 `rapid_switch`，实现海量 RAW 胶片带零延迟翻片反馈。
3. **执行域三：独立批量导出线程（`pm-export`，`8 MiB` 栈，`rust/pm-desktop/src/export/queue.rs`）**
   懒加载完全隔离的 `PipelineCacheSlotKind::Worker` 导出 `Session`，仅接收剥离了 `PhotoHistory` 撤销栈的只读 `PhotoEntry` 快照，按批次一次性锁定 `ModelCatalogSnapshot` 与原图 `FileStamp`，通过 `BackgroundCacheHandle`（底层 `SingleFlight` 去重）安全复用已解码 RAW 与 AI 分析缓存。

```mermaid
flowchart LR
    subgraph Desktop["pm-desktop 原生桌面进程"]
        UI["UI 主线程 (PhotoSession / Activity 状态机)"]
        subgraph FG["前台 Worker 四线程协作组"]
            PrevT["pm-preview (8MiB · RenderGate)"]
            MaskT["pm-local-masks (8MiB · interest 令牌)"]
            RemT["pm-ai-remove (8MiB · 三阶段无锁推理)"]
            FastT["pm-fast-preview (4MiB · 1600px 速览)"]
        end
        ExpT["pm-export 批导线程 (8MiB · ExportCancel)"]
    end

    subgraph CLI["pm-cli 无头批处理进程"]
        CliMain["pm-cli (info / render / batch)"]
    end

    S_Prev["前台 Session (共享窗口 wgpu::Device / Slot::Ui)"]
    S_Exp["导出 Session (独立设备上下文 / Slot::Worker)"]
    S_Cli["无头 Session (零窗口依赖 / 单会话流式复用)"]
    Cache["pm-cache 48GiB 内容寻址存储 (BackgroundCacheHandle / SingleFlight)"]

    UI -->|"已驻留 ROI: Direct-GPU 零回读直写"| S_Prev
    UI -->|"DisplayRoiNotResident / 手工笔触 / 取色"| PrevT
    UI -->|"异步语义分析 / 智能消除 / 翻片速览"| MaskT & RemT & FastT
    PrevT & MaskT & RemT --> S_Prev
    UI -->|"无撤销栈只读快照 + 批次模型锁定"| ExpT
    ExpT --> S_Exp
    CliMain --> S_Cli

    S_Prev & S_Exp & S_Cli --> Cache
```

### 3.3 并发竞态与故障隔离端到端走查

| 并发或异常场景 | 状态跃迁与底层拦截链路 | 零脏写 / 零泄漏工程不变量 |
|---|---|---|
| **手工笔触或异步分析中途快速切图** | 切图先处理未完成操作。`PhotoSession::change_source` 增加来源版本，`Foreground::select_source` 在同一临界区更新来源、记录旧请求截止序号并取出旧图分析令牌。随后在锁外取消旧分析和渲染。 | 新请求不会使用旧图的分析令牌。已取消的帧返回 `RenderCancelled`，不发布画面。 |
| **导出中途用户取消或源文件被外部篡改** | ① 用户触发取消时，`ExportCancel::cancel()` 置位原子标志并穿透调用导出 `Session` 的 `CancellationToken::cancel()`，中断在途分块渲染或推理；② 即便编码已完成并写入 `.pm-export-*` 临时文件，`write_with_policy` 在最终发布闭包内依次执行 `verify_export_inputs`（比对源文件 `VerifiedSourceToken` / `FileStamp`）与 `with_current_operation_commit(&operation, ...)`（在同一取消互斥锁下二次核验 `OperationStamp` 未过期）后，才允许 `persist_with_policy` 原子重命名。 | 取消发生在重命名临界区前任意微秒均返回 `SdkCancellation` 并由 `NamedTempFile` 自动清退临时文件；磁盘上要么不存在目标文件，要么是完整且源校验通过的成品，**零半成品残片**。 |
| **桌面百张批导遭遇单张损坏 RAW 或内部异常** | `pm-export` 线程对单张任务包覆 `std::panic::catch_unwind`，捕获异常后封装为 `FailedItem` 上报 `Event::Done` 并继续推进后续照片；仅当检测到 `SdkCancellation` 或 `ExportCancel::is_cancelled()` 时才整体跳出循环并在退出前调用 `session.close()`。 | 单张坏片绝不拖垮整批导出任务，也不会毒化共享 `pm-cache` 或泄露 GPU 会话句柄。 |

### 3.4 无头命令行 `pm-cli` 能力矩阵与原子交付

得益于 `pm-sdk` 的纯无头边界，`rust/pm-cli/src/main.rs` 在完全不链接 `egui`、`winit` 或系统显示服务器（X11/Wayland）的前提下，原生支持 `jpg`、`png`、`tiff`、`webp` 及 `arw`、`cr2`、`cr3`、`nef`、`dng`、`raf`、`rw2`、`iiq` 等 **24 种**光栅与相机 RAW 扩展名，并与桌面端共享同一套 `Session::export_with_delivery` 交付引擎：

| 子命令 / 关键参数 | 默认值与取值契约 | 核心处理行为、原子发布策略与退出语义 |
|---|---|---|
| `pm-cli info <input>` | 必填源路径 | 调用 `Session::open` 解析场景线性尺寸、位深、色彩编码、相机白平衡与镜头 EXIF，向 `stdout` 输出格式化 JSON；文件损坏或不支持时返回非零退出码。 |
| `pm-cli render <in> -o <out>` | `--format jpg`、`--quality 95`（`1..=100`） | 自动识别 `.xmp`（Adobe XMP）或 `.pmpreset`（JSON），按 `info.is_raw` 自适应调用 `EditPreset::apply_with_strength(..., 100.0)` 构建 `Recipe`；成功后输出单行 JSON 遥测 `{"input","output","width","height","bytes","ms"}`。 |
| `pm-cli batch <in_dir> -o <out_dir>` | 单 `Session` 字典序流式批处理 | 扫描目录下匹配 24 类扩展名的常规文件并按路径字典序排序，**全程复用同一个 `Session`**（摊销 GPU 设备与模型加载开销）；遵循 CLI 脚本严格快速失败（Fail-Fast）语义，任一文件失败即中止并返回非零退出码（区别于桌面端 `catch_unwind` 跳过坏片模式）。 |
| `--color-space <srgb\|p3\|adobe>` | `srgb`（sRGB IEC61966-2.1） | 执行目标色域矩阵转换并嵌入标准 ICC v2 配置文件（JPEG `APP2`、PNG `iCCP`、TIFF Tag `34675`）；`--format jxl` 调用纯 Rust `zune-jpegxl` 输出无损 JPEG XL（全不透明画布自动剥离 Alpha 紧凑化为 3 通道 RGB）。 |
| `--max-kb <kb>` | 未启用（按 `--quality` 直出） | 针对 JPEG 启用体积上限收敛：`encode_jpeg_with_options` 先试编 `max_q`，超限时在 `[15, max_q - 1]` 区间内开启优化霍夫曼表执行**最多 6 轮二分搜索**，严格满足字节预算并最大化画质。 |
| `--max-edge` / `--border` / `--watermark` | 原尺寸 / `0.0%` / 无水印 | 超出目标长边时按预览包络直渲或经 `Lanczos3` 高精度重采样，随后合成白色留白画框与右下角 `0.72` 不透明度文字水印，并为 JPEG/PNG/TIFF 注入源图 EXIF 元数据。 |
| `--no-overwrite`（对比默认覆写） | 默认 `overwrite = true` | 统一由 `persist_with_policy` 守护：**任何模式下均严禁覆盖源照片本身（含软硬链接别名）**；开启 `--no-overwrite` 时走 `publish_noclobber` 原子链接，若目标已存在则自动顺延分配 `photo_1.jpg`、`photo_2.jpg` 无冲突后缀路径。 |

```bash
# 1. 无头解析 RAW 场景线性尺寸、拍摄白平衡与镜头 EXIF 元数据
pm-cli info DSC00128.ARW

# 2. 单图套用 Adobe XMP 预设，转换至 Display P3 广色域并输出无损 3 通道 JPEG XL（含画框、水印与免覆盖后缀保护）
pm-cli render DSC00128.ARW -o out/portrait.jxl --preset film_warm.xmp \
  --format jxl --color-space p3 --max-edge 4096 --border 3.5 --watermark "PixelMaster Studio" --no-overwrite

# 3. 目录级 RAW 单会话流式批处理，启用 6 轮优化霍夫曼二分质量搜索严格收敛单图体积 <= 1800 KB
pm-cli batch ./shoot_raws -o ./delivery_jpg --preset studio_clean.xmp --format jpg --max-kb 1800
```

---

### 3.5 参数同步、预设和撤销

[引擎参数族](../../rust/engine/src/project/transfer.rs)定义同类调整的比较与转移。存在相互依赖的字段由专用类型处理，例如[衣服去褶](../../rust/engine/src/render_types/adjust/clothes.rs)按上、下装的粗褶与细褶有效量插值，写入时保持新旧表示互斥。追色强度、颜色统计和参考文件属于同一同步组。预设和跨图同步的可选范围分别定义。

桌面在[同步计划](../../rust/pm-desktop/src/app/dialogs/transfer.rs)里按每个目标的格式、人物和已有配方投影。当前预设卡片复用该图应用前的基准，其他预设的批量命令只改各目标当前状态中的所选成员。[批量事务](../../rust/pm-desktop/src/app/batch_edits.rs)在照片副本上验证结果并记录历史，全部成功后才写回工程。若某个目标已被再次编辑，批量撤销会跳过它。照片序号和历史游标都可能被复用，撤销时还要核对具体的历史步骤。

### 3.6 精修画面的复用范围

[渲染身份](../../rust/pm-sdk/src/retouch/render/identity.rs)使用来源、模型和材料摘要、护妆设置、角色与各自需要的区域信息。蒙版额外核对选中人物和裁切。缓存的预览仅在[交互复用条件](../../rust/pm-sdk/src/retouch/render/interactive.rs)满足时用于相对形变。若网格无法安全重现原始取样位置，渲染器先把实际形变提交给设备，再走精确路径。

## 4. 架构设计权衡与跨篇技术导航

### 4.1 核心架构权衡对比表

| 设计维度 | PixelMaster 架构决策 | 常规图像软件常见方案 | 核心工程收益 | 固有代价与工程治理手段 |
|---|---|---|---|---|
| **模块拓扑与边界守护** | 10-Crate 五层单向依赖 + `xtask arch-check` 静态门禁 | 单体大仓库或 UI / Engine / AI 双向按需互相引用 | 零循环编译、增量构建快，`pm-sdk` 天然具备零 GUI 可移植性 | 跨层共享契约须下沉至 L0；由 `pm-domain` 与 `pm-render-contract` 统一承接 |
| **Host ↔ Shader ABI** | `build.rs` 单源生成 `shared_abi.wgsl` + `naga` `offset_of!` 测试期反射断言 | 手工双写宿主与着色器常量/结构体，或依赖运行时动态反射绑定 | 编译/测试期 100% 拦截位标志漂移、`vec3` 对齐错位与 `> 4096 B` Uniform 越界，运行时零反射开销 | 新增 Uniform 字段须遵循 16 字节四元组显式布局；由 `shaders` 测试集毫秒级反馈 |
| **GPU 管线生命周期** | `ManagedPipelineCache`（`PMWGPUP1` 88B 双 SHA-256 信封）+ `xtask` 禁绝 `cache: None` | 依赖显卡驱动隐式内存缓存，新增辅助 Pass 易漏配持久化缓存 | 二次启动管线构建降至毫秒级，坏缓存自动隔离不崩设备，杜绝新 Pass 冷启动掉帧回归 | 需维护 `SHADER_ABI_REV` 版本号；ABI 升级后自动平滑失效并异步重建独立槽位文件 |
| **多端会话与并发隔离** | 无头 `pm-sdk::Session` + 桌面端四线程前台组与独立 `pm-export` 双会话隔离 | 渲染状态与窗口 UI 树紧耦合，预览、消除与批导争抢同一全局引擎锁 | 60fps 交互调色、无锁 `SAM 2 + LaMa` 消除与后台百张 RAW 批导互不阻塞，`pm-cli` 零 GUI 像素级同源出图 | 多会话需避免重复解码与重复推理；通过 `BackgroundCacheHandle` 共享 `pm-cache`（`SingleFlight` 去重）化解 |
| **桌面实时预览通路** | 共享 `wgpu::Device` Direct-GPU 零回读直写 + `DisplayRoiNotResident` 异步回退 | 全量 GPU→CPU 回读像素再上传 UI 纹理，或同步阻塞主线程等待视口准备 | 叠加 20+ AI 模型后拖动调色与 L3 精修传递全程零 CPU 像素拷贝，极端大图切换亦绝不卡死主界面 | 需精确追踪视口驻留与切图纪元；由 `RenderGate`、`Foreground::interest` 与 `OperationStamp` 协同兜底 |

### 4.2 白皮书跨篇延伸导航

本篇确立了工作区分层拓扑、单源 GPU ABI 与无头会话并发骨架，各领域子系统的算法与实现细节请继续阅读同系列专题篇章：

- [公开技术文档总览](../README.md)
- **第二篇**：[双引擎场景线性 RAW、X-Trans/Bayer AI 降噪与色彩光学](raw-and-color-science.md) — 深入 `pm-engine` 的 `rawler`/`LibRaw` 双路解码、DNG 1.6 `.dcp` 插值、Lensfun 光学反映射与空间语义 AI 追色。
- **第三篇**：[零回读 Direct-GPU 渲染、L3 增量传递、2.5D 特效与亿像素导出](gpu-rendering-and-export.md) — 剖析 `pm-gpu-engine` S0–S7 计算图、`TransferL3Pass` 增量传递、景深/3D 重打光与 `100 MP` Halo 流式分块导出。
- **第四篇**：[多人检测配准、测地归属切分与全场景语义蒙版体系](multi-person-and-masking.md) — 详解多模态人物配准、50 槽语义掩码库、512px 测地距离防串色切分与发丝/场景解析。
- **第五篇**：[57 阶段本地 AI 人像精修 DAG、双网协同与高低频肤质引擎](portrait-retouch-engine.md) — 解析需求反推 57 阶段 `DomainMask` DAG、双中性灰高低频护肤、五组双网协同与程序化美妆合成。
- **第六篇**：[神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化](geometric-sculpting-and-liquify.md) — 拆解四层复合形变场、正雅可比行列式（`det J > 0`）防折叠松弛与 60fps `wgpu` 实时液化。
- **第七篇**：[SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复](smart-removal-and-healing.md) — 阐述毫秒级 `SAM 2` 点框吸附、`Big-LaMa` 结构重建、空间景深自动祛路人与多网格泊松融合。
- [工程容器与自动备份](caching-vram-and-culling.md)说明 `.pmn` v2/v3 的写入选择、自动备份与恢复保护。
- [原生引擎 C 接口](native-engine-abi.md)说明 V1 与 V2 布局、参数写入和失败后重试。
- **第九篇**：[模型训练算法、抗弱正例塌缩损失体系与双层闭环验收](model-training.md) — 涵盖五类任务网络分流、弱信号连续监督损失、纯 FP32 零算子污染导出与双层实拍闭环门禁。
