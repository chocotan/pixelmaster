# PixelMaster Studio 原生 Rust 架构设计

PixelMaster Studio 是一套全本地运行的无损 RAW 暗房与 AI 人像精修工作台，完全以原生 Rust 构建（`egui` + `wgpu` + `LibRaw` + `ONNX Runtime`）。核心设计围绕三项原则展开：**严格单向分层的 8 Crate 工作区**、**由单一合同驱动的 `wgpu`/WGSL 场景线性渲染管线**，以及**无头 `pm-sdk` 会话编排与跨进程缓存治理**。

---

## 1. 工作区 Crate 分层与单向依赖边界

工作区（见 [Cargo.toml](../../Cargo.toml)）由 8 个职责单一的 Rust crate 组成，依赖方向严格自上而下，底层基础库零内部工作区依赖，杜绝循环引用与跨层泄漏：

```mermaid
flowchart TD
    subgraph L4["L4 桌面表现层"]
        pm_desktop["pm-desktop (egui + egui-wgpu 原生工作台)"]
    end

    subgraph L3["L3 无头会话与编排层"]
        pm_sdk["pm-sdk (Headless Session / 缓存中枢 / 分块导出 / AI 选片)"]
    end

    subgraph L2["L2 图像引擎与本地 AI 推理层"]
        pm_ai["pm-ai (ONNX Runtime / 人脸人体解析 / 精修与选片)"]
        pm_engine["pm-engine (LibRaw / DCP / Lensfun / WgpuBackend / 项目模型)"]
    end

    subgraph L1["L1 原生 GPU 计算执行层"]
        pm_gpu["pm-gpu-engine (wgpu 24 / S0-S7 WGSL 计算图 / 分块导出)"]
    end

    subgraph L0["L0 零内部依赖基础层"]
        pm_domain["pm-domain (纯领域身份与区域坐标)"]
        pm_contract["pm-render-contract (单源 GPU ABI / 协议 / 预算合同)"]
        pm_cache["pm-cache (跨进程内容寻址存储 / 48 GiB 配额 / SingleFlight)"]
    end

    pm_desktop --> pm_sdk
    pm_desktop --> pm_engine
    pm_desktop --> pm_gpu
    pm_desktop --> pm_contract
    pm_desktop --> pm_cache

    pm_sdk --> pm_ai
    pm_sdk --> pm_engine
    pm_sdk --> pm_contract
    pm_sdk --> pm_cache

    pm_ai --> pm_engine
    pm_ai -.->|wgpu-backend| pm_gpu
    pm_ai --> pm_domain
    pm_ai --> pm_contract
    pm_ai --> pm_cache

    pm_engine -.->|wgpu-backend| pm_gpu
    pm_engine --> pm_contract
    pm_engine --> pm_cache

    pm_gpu --> pm_contract
    pm_gpu --> pm_cache
```

| Crate | 工作区路径 | 直接工作区依赖 | 核心职责与边界 |
|---|---|---|---|
| `pm-domain` | `rust/pm-domain` | 无 | `#![forbid(unsafe_code)]`；定义跨 AI 与编排层共享的身份标识、区域坐标与源文件指纹类型。 |
| `pm-cache` | `rust/pm-cache` | 无 | 跨进程内容寻址磁盘缓存（SQLite 索引 + `zstd` 原子落盘）、48 GiB 9 分区非借用配额、租约心跳、`SingleFlight` 请求去重、`ByteBudgetLru` 与 `VerifiedSourceToken` 源身份验证。 |
| `pm-render-contract` | `rust/pm-render-contract` | 无 | 全局单一真相源（`CONTRACT_VERSION = 8`）：渲染尺寸/安全包络、Rust/WGSL GPU ABI 常量与生成器（`gpu_abi`）、语义槽位、自定义蒙版文档、光学矫正数学、显存预算接口与 `RevisionSnapshot` 修订号协议。 |
| `pm-gpu-engine` | `rust/pm-gpu-engine` | `pm-render-contract`（运行时 + 构建期）、`pm-cache` | 基于 `wgpu 24`（Vulkan / Metal / DX12）的原生计算引擎：DAG 节点缓存图、`TexturePool` / `StagingRing`、S0–S7 核心渲染管线、人像/妆容/局部专业调色/L3 传递/RawNIND 降噪着色器，以及受限显存分块导出框架。 |
| `pm-engine` | `rust/engine` | `pm-cache`、`pm-render-contract`、`pm-gpu-engine`（默认特性 `wgpu-backend`） | 系统 `LibRaw`（`bindgen`）与光栅编解码（`image`/`turbojpeg`/`exr`）、`.dcp` 相机配置、Lensfun 光学矫正、曲线/HSL/点颜色数学、底层多图 `Project`/`PhotoEntry` 模型，以及实现 `RenderBackend` 策略外观的 `WgpuBackend`。 |
| `pm-ai` | `rust/pm-ai` | `pm-domain`、`pm-cache`、`pm-render-contract`、`pm-engine`、`pm-gpu-engine`（可选） | 基于 `ort` 动态加载 ONNX Runtime（CUDA / CoreML / DirectML / CPU 回退），封装 SCRFD 人脸检测、142+52 关键点、人脸/人体/场景解析、深度与精修推理、Delaunay 变形网格、选片分析及权重清单校验。 |
| `pm-sdk` | `rust/pm-sdk` | `pm-engine`（`turbo`）、`pm-cache`、`pm-ai`、`pm-render-contract` | 无头（Headless）单图处理会话与任务编排层，零 GUI 依赖；负责 `Session` 生命周期、分层缓存中枢、VRAM 分级准入、拦截器与事件总线、L1/L2/L3 人像精修、分块全分辨导出与离线批量选片。 |
| `pm-desktop` | `rust/pm-desktop` | `pm-sdk`、`pm-engine`、`pm-gpu-engine`、`pm-render-contract`、`pm-cache` | 原生桌面工作台（`egui 0.31` + `egui-wgpu`）：多页签工作区、`.pmn` 多图工程容器持久化、共享设备直通 GPU 显示、预览/导出线程隔离与大规模胶片带交互。 |

> **边界约束**：`pm-gpu-engine` 不理解相机文件格式或业务项目结构；`pm-engine` 的 `WgpuBackend` 不额外持有第二份全图源像素副本；`pm-sdk` 不依赖窗口系统，确保桌面端与无头批处理可复用同一套处理语义。

---

## 2. 场景线性解码与单源 GPU 渲染管线

### 2.1 场景线性 RAW 与光栅解码（`LibRaw` & `.dcp`）

`pm-engine` 在 `decode.rs` 按文件扩展名稳定分流为 `libraw`（ARW、CR2、CR3、NEF、DNG、RAF、ORF、RW2 等）与 `raster`（JPEG、PNG、TIFF、WebP）两条路线，并统一输出紧致小端 `RGBA f16` 像素缓冲：

- **场景线性 RAW 路径**：通过编译期 `bindgen` 绑定的系统 `LibRaw` 解码，每次调用独立创建上下文以支持无锁多线程并发；在单次解拜耳与固定基准白平衡后输出线性 sRGB（`SourceEncoding::LinearSrgb`），同步提取 EXIF 曝光补偿（`exposure_bias`）、机内拍摄白平衡（`AsShotWb`）及 Lensfun 所需的机身/镜头元数据。光栅图像保留显示编码 sRGB（`SourceEncoding::DisplaySrgb`）。
- **`.dcp` 相机配置文件**：`pm-engine::dcp` 解析标准 DNG 相机配置文件，支持双校准光源及 DNG 1.6 第三光源（`Illuminant1/2/3`、`ColorMatrix`、`ForwardMatrix`、`HueSatMap`、`LookTable`、`ToneCurve` 与 `BaselineExposureOffset`）插值，并在 GPU 侧以查找表方式应用；镜头畸变与暗角通过 `OpticalCorrectionLut` 烘焙进入几何阶段；AI RAW 降噪（RawNIND）通过 `pm-gpu-engine::aux::raw_denoise` 在线性 Bayer 阶段直接执行。

### 2.2 单源 `wgpu` / WGSL 渲染合同与核心计算图

为消除宿主侧参数打包与 WGSL 着色器解包之间的偏移或常量漂移，`pm-render-contract::gpu_abi` 充当唯一定义源：

1. **编译期代码生成**：`pm-gpu-engine/build.rs` 将 `pm-render-contract` 列为 `build-dependencies`，在构建期调用 `emit_wgsl_abi_header()` 生成 `$OUT_DIR/shared_abi.wgsl`；所有核心与精修着色器共享该头部，保证位标志（如 `RetouchCompositeFlags`、`TransferL3Flags`）、局部通道步长（4 人槽位 × 语义通道）与光学常量逐位一致。
2. **事务边界与 S0–S7 计算图**：`WgpuBackend`（见 [WgpuBackend 适配器说明](../../rust/engine/src/backend/wgpu_backend/README.md)）以状态互斥锁包裹元数据校验、源图上传、256 采样点曲线 LUT 构建与参数打包，任何失败均保留已接受状态。`pm-gpu-engine::CorePipeline` 运行在 `Rgba16Float` 线性工作纹理（HDR 原生导出自动切换至 `Rgba32Float` 保留场景高光余量），由 `RenderGraph` 按节点参数/Sidecar 哈希与 ROI 命中 `TexturePool` 中间缓存：
   - **S0 → S1**：源图金字塔与源窗口采样、裁剪/旋转/透视、Lensfun 光学反向映射与液化位移场；
   - **S2**：线性降噪与去雾；
   - **S3 / S4 / S6**：按需惰性构建的人像肤质高频分离、润泽/光感、肤色统一、美妆与眼神光着色器；
   - **S5**：全局影调曲线与局部调整（4 人物语义槽位 + 自定义栅格/矢量蒙版）；
   - **进阶局部专业调色（`LocalProGradingPass`）**：位于 S5/S6 与 S7 之间，单通道计算局部点颜色（每蒙版最多 4 组 Oklab LCh 色样）、局部 `.cube` 3D LUT 四面体插值与局部降噪/去摩尔纹/防光晕锐化，无活跃记录时零开销；
   - **S7**：全局色彩终调、SDR sRGB 编码（直通 `Rgba8Unorm`）或 HDR 线性浮点尾段输出。

### 2.3 直通 GPU（Direct-GPU）实时显示与 L3 零回读调色

桌面端默认与渲染引擎共享同一 `wgpu` 设备，交互拖动时优先走零 CPU RGBA 回读的直通 GPU 路径：

- **同设备直通渲染**：`pm-desktop::display::Display::grade()` 在预览会话空闲且源图/自定义蒙版栅格均已驻留时，通过 `Session::try_render_display_with_fidelity()` 直接将计算结果写入注册在 `egui_wgpu` 的 `Rgba8Unorm`（以 `Rgba8UnormSrgb` 视图采样）显示纹理，并同步调度 GPU 直方图（`histogram.wgsl`）及实时液化预览（`warp.wgsl`）。若目标窗口未驻留显存（`DisplayRoiNotResident`）或启用了复杂手工/HDR 路径，则透明回退至异步预览工作线程。
- **L1 / L2 / L3 分层与 `TransferL3Pass`**：当 AI 人像精修与全局/局部调色同时开启时，管线拆分为 **L1 基准图**、**L2 AI 精修合成** 与 **L3 实时调色** 三层。拖动曝光、白平衡、曲线或局部调色滑杆时，`TransferL3Pass`（`render_adjusted_with_l3_transfer_to_texture`）直接在 GPU 上将 L1→L2 的精修差异传递至实时 L3 画面，避免重跑 ONNX 推理即可保持高帧率响应；精修参数变化时再由后台更新 L2 并异步落盘多尺度 `effect_pyramid`（256 / 512 / 1024 / 2048 px）。

### 2.4 受限显存分块全分辨率导出

面向高像素（合同上限 `100 MP`、`16384` 单边）全分辨率出图，`pm-gpu-engine::export`（见 [分块导出合同](../../rust/pm-gpu-engine/src/export/README.md)）与 `pm-sdk::bounded_export` 提供流式有界显存管线：

- **自适应瓦片与精确 Halo**：`TilePlan` 默认以 `2048 px` 核心瓦片切分画布，并依据实时物理显存可用量自适应降档（`adaptive_core_edge` / `step_down_core_edge`）；串行滤波半径通过 `Halo::serial()` 叠加并校验上限（`192 px`），裁片写出前由 `RenderedTile::crop` 剥离边界外扩区。
- **保守源窗口零拷贝回溯**：`SourceWindowPlanner`（含仿射变换 `AffineSource` 与非线性光学/变形边界计算）按瓦片反推最小源像素窗口，经 `SliceSource` / `SourceReader` 仅拷贝窗口行，不克隆全幅源图；坐标与覆盖场全程保持 `Rgba32Float`，禁止经 `f16` 往返。
- **事务冻结与原子提交**：`ExportJob` 冻结源图、分析、参数、AI 与 Sidecar 的 `RevisionSnapshot`，结合 `FilePin`（校验路径、大小、`mtime` 及 Unix `dev/ino/ctime`）防范导出中途源文件变动；`TileRenderer::resources()` 预先声明显存与主机预算；`TileSink` 将核心瓦片流式送入 JPEG / PNG / TIFF / HDR EXR 编码器并先写入临时文件，全量成功后原子重命名，取消或低显存中断（`LowVramExhaustion`）绝不残留残缺成片。

---

## 3. 无头 `pm-sdk` 会话编排与资源治理

### 3.1 会话生命周期与横切设计模式

`pm-sdk::Session` 独占单张照片的 `LoadedDocument`、渲染后端句柄、手工工具状态（液化/修复/AI 消除）与协作取消令牌（`CancellationToken`），并通过清晰的横切模式管理复杂资源：

- **显存分级策略与跨进程预算（Strategy + Coordinator）**：`VramBudgetStrategy` 按显卡能力分为 `LowVram6GB`、`StandardVram12GB` 与 `HighVram24GB` 三档，统一约束 GPU 纹理池与主机 RAM LRU 配额；`GlobalGpuBudgetCoordinator` 结合跨进程文件锁与 NVML 物理显存探针，由 `work_admission` 按 `Interactive` / `Settled` / `Export` 优先级调度显存准入与模型淘汰（`ModelManager`）。
- **拦截器链与事件总线（Interceptor + Observer）**：`InterceptorChain` 串联 `CancelGuardInterceptor`（前置取消守卫）与 `SlowFrameMetricsInterceptor`（慢帧指标采集），无侵入包裹渲染入口；`EventBus` 发布 `DomainEvent` 以解耦诊断与外围观测。

### 3.2 预览工作线程与导出工作线程隔离

桌面端在线程与会话两个维度严格隔离交互预览与批量导出：

- **预览工作器（`pm-desktop::render::Worker`）**：持有单张当前照片的常驻 `Session`（共享窗口 `wgpu` 设备以支持直通显示）。快速拖动滑杆时，`Target::advances()` 自动合并已过时的交互请求，避免落后帧覆盖定稿或切图结果。
- **独立导出线程（`pm-desktop::export::queue::Run`）**：运行在独立命名线程 `pm-export`（8 MiB 栈），懒初始化**完全独立的导出 `Session`**。提交批量导出时仅克隆只读 `PhotoEntry` 快照（剥离撤销栈），并通过 `BackgroundCacheHandle` 与预览侧安全共享底层只读/跨进程 `pm-cache`，既防止百张批导阻塞画布交互或污染当前会话状态，又支持随时经 `ExportCancel` 联动 `CancellationToken` 中止。

### 3.3 多级分析与精修缓存体系

`SessionCacheHub` 统一协调内存 LRU、RAW 解码去重（`RawDecodeCoordinator` + `SingleFlight`）、模型/DCP 摘要与 `pm-cache::CacheStore` 磁盘分区。磁盘缓存总上限严格限定为 **48 GiB**，划分为 9 个互不借用的独立分区，按生命周期分层复用：

| 缓存层 / 分区 | 磁盘上限 | 缓存内容与命中策略 |
|---|---|---|
| `RawFixedDecode` | 16 GiB | `LibRaw` 固定基准白平衡解码结果，结合 `VerifiedSourceToken`（`stat` + 流式 SHA-256）校验源图一致性。 |
| `BaseCache` | 6 GiB | `pm-ai` 多模型基础人像/场景分析结果（人脸、194 关键点、语义分割、深度），附带 `AnalysisRevisions` 版本隔离。 |
| `RequestCache` | 16 GiB | 仅持久化 `ExactSettledPreview` 的稀疏 ROI 精修增量（异步压缩落盘）；`InteractiveApprox` 仅驻留内存草稿缓存，`NativeExport` 全程流式直出不落盘。 |
| `EffectPyramidAndSnapshots` | 2 GiB | 多尺度精修效果金字塔（256–2048 px）与视图快照，加速缩放与切换。 |
| `OriginalPyramidAndThumbs` | 2 GiB | 原图缩略图与基础金字塔，供胶片带、图库与预览共享。 |
| `OrtOptimizedGraph` / `WgpuPipelineCache` | 2 GiB / 0.5 GiB | ONNX Runtime 优化图与 `wgpu` 管线编译缓存，显著缩短冷启动耗时。 |
| `IndexAndControl` / `StagingReserve` | 0.5 GiB / 3 GiB | SQLite 元数据索引与写入暂存预留区，配合租约心跳与卷剩余空间下限保护防磁盘写满。 |

---

## 4. 多图工程持久化与大规模选片缓存

### 4.1 `.pmn` 多图工程格式与崩溃安全持久化

多图工程采用自定义 `.pmn` 容器（由 `pm-desktop::library::document` 封装 `pm-engine::project::Project` 模型）：

- **容器结构**：文件依次由 8 字节魔数 `PMNATIVE`、版本号（当前 `v2`）、未压缩轻量 JSON 索引头（含 `count` 照片数与 `cover` 封面路径，供项目库免解压快速列表）以及 `zstd` 压缩正文组成（设置压缩流 `1 GiB` 与解压体 `4 GiB` 防护上限）。
- **完整状态与去重**：正文记录全部 `PhotoEntry` 的当前 `EditorSnapshot`（`AdjustParams`、全局/局部曲线、局部专业调色、自定义蒙版、手工工具 `tool_state`、`.dcp`/LUT/镜头覆盖）、`PhotoHistory` 撤销栈及工程级 `meta`（评星、筛选旗标、AI 选片摘要）；超过 `4096` 字节的大体积重复字段通过 `$pmBlob` 内容寻址表自动去重。
- **原子写入与恢复**：保存时写入 `NamedTempFile` 并执行文件 `sync_all`、父目录 `sync_all` 与原子替换，配合磁盘 `FileStamp` 冲突检测和防抖 `.autosave` 伴生文件，确保异常退出后无损恢复且不覆盖外部较新修改。

### 4.2 5,000+ 级胶片带与离线 AI 选片缓存

针对商业拍摄单场 5,000+ 张 RAW 的快速浏览与筛片场景，桌面端与 SDK 协同做了严格有界化设计：

- **有界并发缩略图与纹理 LRU**：`pm-desktop::filmstrip::tiles` 维护全局 4 线程 `ThumbPool`（`pm-thumb-0..3`），采用上限 `64` 的 LIFO 优先队列（快速滚动时自动丢弃队头陈旧请求，优先解码当前视口照片），底层经 `BackgroundCacheHandle::read_thumbnail_cached()` 复用 `OriginalPyramidAndThumbs` 磁盘缓存；GPU 侧缩略图纹理按访问时钟维持上限 `1024`、回收目标 `896` 的有界 LRU，避免万张图库撑爆显存。
- **离线批量 AI 智能选片（`pm-sdk::culling`）**：后台多线程以 `1280 px` 快速代理图并发运行清晰度、人脸闭眼/表情评分与连拍聚类排名（`cluster_and_rank_bursts`）；结果按 `pm-culling-v1` schema 独立缓存到磁盘，并将精简摘要同步写入 `project.meta[path]["culling"]`，使图库网格、底部胶片带与批量同步/导出共用同一份筛选与排序视图。

---

## 5. 延伸阅读

- [公开文档索引](../README.md)
- [原生工作台：照片会话与工具接入](ui-sessions.md)
- [原生多模型推理管线设计](inference-pipeline.md)
- [原生桌面一期验收方法与 RAW 时序基准](phase-one.md)
- [pm-gpu-engine 引擎与着色器测试说明](../../rust/pm-gpu-engine/README.md)
