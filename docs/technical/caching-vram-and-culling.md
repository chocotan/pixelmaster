# 第 8 章：自适应显存分级治理、48 GiB 九分区缓存、5K 极速选片与 `.pmn` 工程容器

在高像素商业人像暗房场景中，单场拍摄动辄产生 5,000+ 张 50MP–100MP RAW 原片，而精修工作流又需要在同一块消费级显卡上并发承载 `wgpu` 4K/5K 场景线性实时渲染管线与 60+ 个本地 ONNX 神经网络模型。若缺乏确定性的显存准入、严格的磁盘配额隔离以及崩溃安全的工程持久化机制，客户端极易在多模型切换、高分辨率分块导出或万级缩略图高速滚动时遭遇显存溢出（OOM）、高频缓存抖动甚至工程损坏。

本章深入剖析 PixelMaster Studio 跨越 `pm-render-contract`、`pm-cache`、`pm-ai`、`pm-engine`、`pm-sdk` 与 `pm-desktop` 六大核心 Crate 构建的全栈资源治理、精准缓存失效、极速选片与容器存储底座。

> [!IMPORTANT]
> **核心工程壁垒与量化指标速览**
> - **6 GB 甜点卡零 OOM 的动态显存预算协调器**：基于 NVML / 统一内存物理探针与 `GlobalGpuBudgetCoordinator` 单一物理设备账本，联动 `GpuBudgetTierConfig` 物理水位与 `VramBudgetStrategy` 会话驻留策略及五档导出退避机制，在同一 GPU 上实现 60+ 本地 AI 模型与 4K/5K `wgpu` 实时渲染的确定性避让。
> - **48 GiB 九分区严格非借用持久化缓存**：编译期硬校验 9 大独立磁盘分区配额（严格总计 `48.0 GiB`）与 `24 GiB` 全局临时缓冲池上限；采用 `PMCBLOB1` 4 MiB `zstd` 分块双层 SHA-256 校验、SQLite WAL 租约与 OS `flock` 跨进程文件锁，彻底杜绝海量缩略图浏览挤出高价值 AI 推理与 RAW 解码缓存。
> - **正交解耦的结构化摘要与单阶段精准热失效**：通过零分配类型化哈希 `structured_hash` 与分层输入域分离，确保调节曝光/HSL/LUT 永不失效 `BaseCache` 与 `RequestCache`，而热升级单个 ONNX 模型仅精准重算该算子及其有序下游阶段。
> - **5,000+ 张 RAW `O(1)` 胶片带与零显存 AI 智能选片**：4 线程 LIFO（后进先出）`ThumbPool`（有界队列容量 `64`）优先解码当前视口画面，配合 `1024 -> 896` 双水位 GPU 纹理 LRU 与 `±4 / ±15` 滑动窗口 `SingleFlight` 预解码；离线选片引擎（`pm-culling-v1`）以 `0 MB` 显存占用并发完成法向投影闭眼检测、三层防虚化锐度评估与双门控连拍聚类择优。
> - **秒开索引头、跨历史去重与断电自愈的 `.pmn` v2 工程容器**：`PMNATIVE` v2 采用“未压缩轻量 JSON 索引头（`< 2 ms` 免解压扫描）+ 有界 `zstd` 压缩主体 + `$pmBlob`（`>= 4096 B`）内容寻址去重表”，在 50+ 步液化/蒙版撤销历史间实现零冗余存储，并通过双 `fsync` 原子替换与双阈值 `.autosave` 伴生备份保障断电自愈。

<p align="center"><img src="assets/ch08-cache-9partitions.svg" width="100%" alt="48 GiB 九分区严格非借用持久化缓存、自适应显存协调器与零显存选片架构总览"><br><sub><i>图 8.1：左：48.0 GiB 九分区严格非借用（Non-Borrowing）磁盘缓存配额分布与缩略图隔离防火墙；右：6 / 12 / 24 GB 自适应显存协调器、4 线程 LIFO ThumbPool（容量 64）与 0 MB 显存纯 CPU 智能选片流水线。</i></sub></p>

---

## 1. 动态显存预算治理与 ONNX Runtime / `wgpu` 协同避让

当 `wgpu` 渲染管线与 ONNX Runtime（ORT）共享同一块物理显卡时，最大的工程隐患在于两套运行时各自维护黑盒显存池，互不感知对方的瞬态分配峰值。PixelMaster Studio 在 `rust/pm-render-contract/src/gpu_budget.rs` 中定义了零反向依赖的物理设备预算契约，并由 `rust/pm-sdk/src/runtime/gpu_budget.rs` 中的 `GlobalGpuBudgetCoordinator` 实施跨子系统统一准入控制。

```mermaid
flowchart TD
    subgraph ProbeLayer["1. 物理显存探针与设备身份对齐"]
        Probe["硬件显存探针 (NVML libnvidia-ml / Apple Silicon 统一内存)"]
        Key["PhysicalDeviceKey (物理 UUID / LUID 规范化绑定)"]
        Probe --> Key
    end

    subgraph PolicyLayer["2. 物理账本与会话驻留双维策略"]
        Tier["GpuBudgetTierConfig (PM_GPU_TIER) × VramBudgetStrategy (PM_VRAM_TIER)"]
        Low["8gb + LowVram6GB (并发 4 / 常驻精修 8 / 切图留 4 / L2 缓存 2 张)"]
        Std["12gb..20gb + StandardVram12GB (并发 5..6 / 常驻精修 22 / 切图留 12 / L2 缓存 4 张)"]
        High["24gb + HighVram24GB (并发 6 / 常驻精修 32 / 切图留 20 / L2 缓存 6 张)"]
        Key --> Tier
        Tier --> Low
        Tier --> Std
        Tier --> High
    end

    subgraph AdmissionLayer["3. 全局账本准入、16 轮回收与透明降级"]
        Coord["GlobalGpuBudgetCoordinator (wgpu + ORT 统一物理账本)"]
        Grant["Granted: 分配 RAII 租约并路由 CUDA / CoreML / DirectML"]
        Reclaim["锁外最多 16 轮有进展 LRU 回收 (空闲 ORT 会话 + 非必要预览纹理)"]
        CpuFallback["DegradeToCpu: 透明降级至多线程 CPU ORT (4..8 线程)"]
        IdleTrim["run_shrunk BFC 收缩 + 30 秒静置 / 窗口遮挡 trim_idle_resources"]
        Low --> Coord
        Std --> Coord
        High --> Coord
        Coord -->|"账本余量与物理 min_free 充足"| Grant
        Coord -->|"触发压力水位并冻结投机预热"| Reclaim
        Reclaim -->|"回收后满足峰值包络"| Grant
        Reclaim -->|"仍超限且 allow_cpu_fallback"| CpuFallback
        Grant --> IdleTrim
        IdleTrim --> Coord
    end
```

### 1.1 物理硬件探针、双维分级契约与 16 轮有界回收

1. **零猜测物理显存探针（`NvmlPhysicalVramProbe`）**：
   - 在 Linux 与 Windows 平台上，`rust/pm-sdk/src/runtime/gpu_budget/nvml.rs` 运行时动态加载 `libnvidia-ml.so.1` 或系统目录下的 `nvml.dll`（绝不搜索当前工作目录或 `PATH`，防范 DLL 劫持），严格按 `PhysicalDeviceKey` 规范化后的 32 位十六进制物理 GPU UUID（绝不盲信可能被 `CUDA_VISIBLE_DEVICES` 重排的逻辑序号）实时采样 `total_bytes`、`free_bytes` 与 `used_bytes`。
   - 在 macOS Apple Silicon 架构上，通过 `sysctlbyname("hw.memsize")` 与 `host_statistics64(HOST_VM_INFO64)` 按统一内存的 70%（对齐 Metal 推荐工作集上限，例如 16 GB 机器折算 `11.2 GiB` 落入 `12gb` 档）动态采样可用内存。
   - 当非 NVIDIA 独显或受限环境无法查询真实物理空闲显存时，协调器自动切入 `conservative_unknown` 保守模式：物理安全底线拉升至 `2048 MiB`（`2 GiB`），`startup_top_k` 置 `0` 彻底禁止启动期投机预热，并强制所有未校准工作区的 GPU 任务串行独占执行。
2. **物理账本水位与会话驻留策略正交分级**：
   - `rust/pm-render-contract/src/gpu_budget.rs` 中的 `GpuBudgetTierConfig`（支持 `PM_GPU_TIER` 覆盖）按探测到的物理总显存向下取整，严格限制全进程 GPU 账本上限（`app_cap_bytes`）、ORT 权重总常驻上限（`session_resident_cap_bytes`）与同时活跃的全局 GPU 会话槽位数（`global_session_cap`）。
   - `rust/pm-sdk/src/runtime/vram_policy.rs` 中的 `VramBudgetStrategy`（由 `PM_VRAM_TIER` 与 `PM_RETOUCH_MAX_SESSIONS` 独立解析，未显式指定时默认 `StandardVram12GB`）治理精修模型池的最大 GPU 常驻会话数、胶片带切图保留会话数以及主机内存 L2 精修缓存照片张数；同时，主机侧 CPU ORT 精修会话上限独立锁定为 `max_resident_cpu_retouch_sessions = 4`，绝不随 GPU 显存档位放大而撑爆主机 RAM：

| 物理显存档位 (`GpuBudgetTierConfig`) | 物理总显存判定阈值 | 应用账本上限 (`app_cap`) | ORT 常驻上限 (`session_resident_cap`) | 物理安全底线 (`min_free`) | 全局并发槽 (`global_session_cap`) | 典型配套策略 (`VramBudgetStrategy`：常驻 / 切图保留 / 主机 L2) |
|---|---|---|---|---|---|---|
| `8gb` | `0 < total < 11 GiB` | `<5G`: `3.0 GiB`<br>`5–8G`: `3.5 GiB`<br>`8–11G`: `4.0 GiB` | `<5G`: `1.5 GiB`<br>`5–8G`: `1.75 GiB`<br>`8–11G`: `2.0 GiB` | `512 MiB` | `4` | `LowVram6GB`：`8` / `4` / `2`（CPU 会话独立上限 `4`） |
| `12gb` | `11 GiB <= total < 15 GiB` | `4.5 GiB` (`4608 MiB`) | `2.25 GiB` (`2304 MiB`) | `768 MiB` | `5` | `StandardVram12GB`：`22` / `12` / `4` |
| `16gb` | `15 GiB <= total < 19 GiB` | `5.0 GiB` | `2.5 GiB` (`2560 MiB`) | `768 MiB` | `5` | `StandardVram12GB`：`22` / `12` / `4` |
| `20gb` | `19 GiB <= total < 23 GiB` | `5.5 GiB` (`5632 MiB`) | `3.0 GiB` | `768 MiB` | `6` | `StandardVram12GB` 或 `HighVram24GB` |
| `24gb` | `total >= 23 GiB` | `6.0 GiB` | `3.0 GiB` | `1024 MiB` | `6` | `HighVram24GB`：`32` / `20` / `6` |
| `conservative_unknown` | 探针不可用 (`None`) | `3.5 GiB` (`3584 MiB`) | `1.75 GiB` (`1792 MiB`) | `2048 MiB` | `3` | `startup_top_k = 0` + 禁投机预热 + 独占执行 |

3. **四态槽位计账、峰值包络预留与 16 轮有界回收（`LedgerState`）**：
   - `rust/pm-sdk/src/runtime/gpu_budget/ledger.rs` 按 `(gpu_uuid, owner_id)` 独立归集 `wgpu` 活跃工作集、`wgpu` 空闲纹理池、管线构建缓冲、CUDA 上下文、暂存传输块与 ORT 模型槽位。模型槽位在 `Loading / Ready / Running / Evicting` 四态全程计入预算，配合 `device_generation` 代际校验，彻底消除多线程并发加载的账本盲区。
   - 已完成形状峰值校准的推理请求按 `peak_reservation_bytes = verified_peak * 1.25 + 256 MiB` 预留瞬态工作区；`BackgroundPrep` 与 `Speculative` 后台任务还须额外扣除 `256 MiB` 前台交互保护余量（`headroom`）。
   - 若准入受阻，协调器立即置位 `speculative_paused = true` 冻结后台预热，并在锁外调用已注册的幂等进度回收钩子（最多执行 `MAX_RECLAIM_ROUNDS = 16` 轮，每轮须释放真实字节方可继续）。若回收完毕仍无法满足物理安全底线，可选 GPU 模型（如约 `2.4 GiB` 峰值的全身解析网络）直接返回 `DegradeToCpu`，绝不触发 CUDA BFC Arena 崩溃抢占 `wgpu` 帧缓冲。

### 1.2 `load-dynamic` 动态加载与平台 `Auto` 降级链

在 `rust/pm-ai/src/session.rs` 与 `rust/pm-sdk/src/runtime/execution_chain.rs` 中，推理层通过 `ort` 的 `load-dynamic` 特性在首次建会话前单次锁定动态库（Linux 下扫描 `/proc/self/maps` 强校验实际映射的 `libonnxruntime.so` inode 唯一性），并按 `ordered_execution_targets` 生成确定性降级链：

- **同物理卡优先与防伪加速校验**：优先绑定与 `wgpu` 渲染器物理 UUID 一致的主 GPU（macOS 走 `CoreML`；Windows 依次尝试物理 UUID 匹配的 `CUDA` 与通用 `DirectML`；Linux 绑定主卡 `CUDA`，仅在显式开启 `PM_ALLOW_MULTI_GPU=1` 时按序纳管各自拥有独立协调器的副卡）。会话构建开启 `session.record_ep_graph_assignment_info`，若目标加速器实际接管算子数为 0 则判定伪加速并向后降级。
- **零误伤 CPU 开关与线程屏障优化**：`pm_ai_cpu_enabled()` 严格过滤空串、`"0"`、`"false"`、`"off"` 与 `"no"`，避免桌面环境变量误关闭 GPU 加速。切入 CPU 执行时，算子内线程数按 `clamp(logical_cpus / 2, 4, 8)` 配置，并由 `ScopedDenormalAsZero` 开启 x86_64 MXCSR `FTZ + DAZ`（`0x8040`），同时规避非规格化浮点陷阱与 16+ 核同步屏障回退。

### 1.3 五档导出显存退避、CUDA BFC Arena 实时收缩、空闲修剪与 `.ort` 图缓存

- **`LowVramStandaloneCpuGuard` 与五档导出显存退避（`ExportVramPlan`）**：高像素导出期间，`GpuExportScopeGuard` 结合实时物理空闲显存动态计算瓦片阶梯与安全底线，同时由 `rust/pm-ai/src/session.rs` 中的 `LowVramStandaloneCpuGuard` 将独立多阶段精修算子自动分流至 CPU ORT，把宝贵显存留给 `wgpu` 瓦片合成：

| 实时物理空闲显存 (`physical_free_bytes`) | 主动驱逐预览缓存 | 生效安全底线 (`effective_floor`) | 通用核心瓦片 (`tile_edge`) | SDR/HDR 成品瓦片 (`sdr_tile_edge`) | 流式传输瓦片 (`stream_tile_edge`) | 单瓦片显存上限 |
|---|---|---|---|---|---|---|
| `>= nominal_floor + 512 MiB` | 否 | 档位标称底线（`512–1024 MiB`） | `2048 px` | `512 px` | `512 px` | `384 MiB` |
| `1024 MiB .. nominal + 512 MiB` | 是 | `min(nominal, 384 MiB)` | `1024 px` | `512 px` | `384 px` | `256 MiB` |
| 探针不可用 (`None`) | 是 | 档位标称底线 `nominal` | `1024 px` | `512 px` | `384 px` | `256 MiB` |
| `640 MiB .. 1024 MiB` | 是 | `256 MiB` | `512 px` | `256 px` | `256 px` | `192 MiB` |
| `384 MiB .. 640 MiB` | 是 | `256 MiB`（动态放宽触发线） | `512 px` | `128 px` | `128 px` | `128 MiB` |
| `< 384 MiB`（`< 256 MiB` 报 `LowVramExhaustion`） | 是 | `256 MiB` 硬保护底线 | `256 px` | `64 px` | `128 px` | `96 MiB` |

- **CUDA BFC Arena 按需伸缩与真实遥测**：`ensure_shared_cuda_env_allocator` 为每块 CUDA 设备注册 `32 MiB` 初始块、`SameAsRequested` 步进扩展且受 `session_resident_cap_bytes` 封顶的环境级共享分配器；每次推理均经 `SessionRunExt::run_shrunk` 注入 `memory.enable_memory_arena_shrinkage` 即刻归还瞬态显存，并通过 `OrtApi::AllocatorGetStats` 审计真实 `InUse` 与 `MaxInUse` 字节。
- **30 秒静置与窗口遮挡回收**：在 `rust/pm-desktop/src/window.rs` 与 `rust/pm-sdk/src/session/lifecycle.rs` 中，当窗口最小化/被完全遮挡（`WindowEvent::Occluded(true)`）或连续无交互满 `30 秒`（`IDLE_TRIM_AFTER`）时，自动触发 `Session::trim_idle_resources_mut` / `trim_idle_resources` 卸载空闲分析、精修与消除会话，并调用 `RenderBackend::trim_vram` 释放 `wgpu` 空闲纹理池。
- **2 GiB `.ort` 编译图原子落盘缓存**：`rust/pm-ai/src/retouch_endpoint.rs` 将首次 Level-3 图优化产物先写入同目录 `<stem>.<pid>.<seq>.pending.ort`，复核张量签名与模型/动态库强 `FileStamp` 无误后原子 `rename` 发布，并在锁外按 `OrtOptimizedGraph`（`2 GiB`）配额做跨键 LRU 裁剪，二次启动通过 `session.use_memory_mapped_ort_model` 秒级映射加载。

---

## 2. 48 GiB 九分区不互借持久化缓存架构（`pm-cache` & `SessionCacheHub`）

为彻底根治传统单一共享缓存池下“海量低成本缩略图冲刷高算力成本 AI 掩码与 RAW 解码结果”的顽疾，`rust/pm-cache/src/quota.rs` 在编译期通过 `CONST_MIN_CHECK` 常量断言将持久化磁盘总上限严格锁定为 `GLOBAL_CACHE_CAP_BYTES = 48 GiB`，划分为 **9 个严格互不借用（Non-Borrowing）的独立分区**：

| 缓存分区 (`CachePartition`) | 磁盘子目录 | 固定配额 | 承载资产、二进制契约与保留策略 |
|---|---|---|---|
| `RawFixedDecode` | `raw-decode` | `16 GiB` | `LibRaw` 固定参数线性 `RGBA-f16` 解码缓存（8 字节魔数 `PMRAW01\0`）与 `2 B/px` 紧凑 CFA 马赛克缓存（`PMRAW02\0`）；恒定 `0x3C00`（`1.0f16`）Alpha 自动剥离为 6 字节 `RGB-f16`，立省 25% 磁盘与带宽。 |
| `RequestCache` | `retouch-results` | `16 GiB` | 仅异步持久化定稿预览（`ExactSettledPreview`）的全强度稀疏 ROI 精修增量（`FeatureDelta512` / `EndpointRgb`）；交互拖拽草稿仅留 RAM，全图导出流式直出不落盘。 |
| `BaseCache` | `ai/analysis` | `6 GiB` | `pm-ai` 全图基础与全身语义分析包（8 字节魔数 `PMAIC12\0`，单包上限 `512 MiB`：人脸、194 关键点、语义分割库、流场），由 `analysis_revisions` 表实施并发版本栅栏。 |
| `StagingReserve` | `staging` | `3 GiB` | 大块分片编码与原子 `rename` 发布前的暂存预留空间，防止多线程并发写盘瞬时冲破 48 GiB 总预算。 |
| `OrtOptimizedGraph` | `ai/optimized-retouch` | `2 GiB` | ONNX Runtime Level-3 编译优化 `.ort` 图文件（`ort-cache-v4`），强绑定模型、外部 `.data` 权重、执行提供器与 `libonnxruntime` 动态库 `FileStamp`。 |
| `OriginalPyramidAndThumbs` | `original-pyramid` | `2 GiB` | `384 px` 胶片带缩略图（支持 `SourceFileStat` 快路径免全图哈希直取）与 `256 / 512 / 1024 / 2048 px` 原图无放大多尺度金字塔。 |
| `EffectPyramidAndSnapshots` | `effect-pyramid` | `2 GiB` | 定稿预览下游的 `256 / 512 / 1024 / 2048 px` `RGBA8 sRGB` 显示金字塔（`DisplayEffectPyramidV2`），严禁回流至 AI 推理或 L3 调色输入。 |
| `WgpuPipelineCache` | `gpu` | `0.5 GiB` | 图形 API 原生着色器管线缓存（魔数 `PMWGPUP1`，88 字节校验头，UI / Worker 双槽位，单槽上限 `128 MiB`），损坏文件自动隔离重建。 |
| `IndexAndControl` | `index` | `0.5 GiB` | SQLite WAL 元数据索引库（`index.sqlite3`）、原子发布锁（`publication.lock`）、候选文件指纹表与跨进程物理 GPU 协调锁。 |

### 2.1 非借用配额隔离、主机内存联动与 `PMCBLOB1` 分块并发安全

1. **主机内存与临时缓冲联动（`RamLruBudgets` & `SpoolBudget`）**：
   - `SessionCacheHub` 按宿主机物理内存自适应计算四项 RAM 配额：精修内存暂存池 `retouch_stash_bytes = min(1 GiB, RAM / 32)`、解码图像缓存 `decode_lru_bytes = min(512 MiB, RAM / 64)`、语义预处理缓存 `semantic_lru_bytes = min(512 MiB, RAM / 64)`，以及异步待压缩队列硬上限 `pending_compress_bytes = 128 MiB`。
   - 跨会话临时源快照共享进程级 `SpoolBudget`（`GLOBAL_SPOOL_CAP_BYTES = 24 GiB`）；任何持久化写入前，`OsVolumeSpaceProbe` 均强制校验写入后目标卷剩余可用空间不低于 `max(8 GiB, min(64 GiB, 5% 卷容量))`。
2. **为什么狂滚 5,000 张缩略图绝不挤出精修与 RAW 资产**：
   - `rust/pm-cache/src/store.rs` 中的 `ensure_partition_headroom_locked` 严格以 `WHERE e.partition = ?1` 限定淘汰域，跳过 `hard_pin_count > 0` 与未过期租约条目，并按 `PinLevel` 优先级（`Normal(0) < SoftProject(1) < SoftBatch(2) < HardPinned`）及 `60 秒` 防抖更新的 `last_access_ns` 升序驱逐。
   - 因此，即便摄影师连续滚动浏览 5,000 张新导入原片的缩略图，所有写入与淘汰均被 100% 封闭在 `2 GiB` 的 `OriginalPyramidAndThumbs` 分区内自循环，正在精修工程累积在 `RawFixedDecode`（`16 GiB`）、`RequestCache`（`16 GiB`）与 `BaseCache`（`6 GiB`）中的高成本资产零驱逐、零抖动。
3. **`PMCBLOB1` 4 MiB 分块双层 SHA-256 容器与 OS `flock` 护航**：
   - `rust/pm-cache/src/blob.rs` 将任意大对象切分为独立的 `4 MiB` `zstd` Level-1 压缩块流式落盘（Zstd 压缩上下文硬限 `<= 8 MiB`，流式分块编码总常驻缓冲恒定约 `16 MiB`，与百兆载荷体积无关；读取 `>= 4` 块且 `>= 16 MiB` 大对象时自动启用 `2..=4` 线程并行解压与分块校验）。
   - 跨进程读取在登记 `30 秒` SQLite 租约的同时持有真实 OS 共享文件锁（`FileExt::lock_shared`）。GC 删除前先将记录置为 `deleting` 阻断新读者，再尝试获取非阻塞排他 `flock`；只要仍有慢速导出进程持共享锁读取（哪怕租约 TTL 已超时），排他锁即刻失败并将记录恢复为 `active`，从操作系统内核层根绝并发读删撕裂：

```text
+-------------------------------------------------------------------+------------------------+----------------------+
| 68B Fixed Header: Magic "PMCBLOB1" (8B) | ver=1 (4B) | zstd=1 (4B)| 68..100 (32 Bytes)     | 100 .. 100+M         |
| chunk_size=4MiB (4B) | chunk_count (4B) | manifest_len M<=1M (4B) | Manifest SHA-256       | Manifest UTF-8/Meta  |
| logical_len (8B)     | logical_sha256 (32B, 流式写完回填偏移 36)  |                        |                      |
+-------------------------------------------------------------------+------------------------+----------------------+
| Chunk Table (chunk_count * 40B): [raw_len: u32 | compressed_len: u32 | raw_sha256: 32B]                           |
+-------------------------------------------------------------------------------------------------------------------+
| Chunk 0 .. N-1 Payloads: 独立 4 MiB zstd Level-1 压缩块 -> 同卷 .tmp.<pid>.<seq> + sync_all + rename + fsync_dir   |
+-------------------------------------------------------------------------------------------------------------------+
```

### 2.2 分层缓存失效与结构化摘要组成矩阵（`structured_hash`）

在 `rust/pm-sdk/src/structured_hash.rs`、`rust/pm-sdk/src/cache_hub.rs` 与 `rust/pm-sdk/src/retouch/request_cache/identity.rs` 中，缓存身份彻底摒弃了易受字段顺序与浮点文本格式化污染的 JSON 字符串拼接，改用自定义 Serde `Serializer` 直接对内存强类型结构做零分配域分离哈希（显式写入类型标签、定长字节边界与 IEEE-754 `to_bits()`，`Recipe` 哈希前自动将局部曲线归并为有序 `BTreeMap`，持久化浮点切片经 `hash_canonical_f32_slice` 拒绝 `NaN/Inf` 并将 `-0.0` 归一化为 `+0.0`）。

下表精确刻画了各个持久化缓存层级的摘要输入边界（`✓` 表示纳入缓存键摘要，`—` 表示完全解耦、修改该项绝不触发该层失效）：

| 缓存分区 / 层级 | `source_fingerprint`<br>（源图身份） | `model_sha256` / `FileStamp`<br>（模型与模板指纹） | `roi_geometry`<br>（关键点与 ROI 框） | `crop_state` & L1 形变<br>（裁剪 / 镜头 / 液化） | `stage_params`<br>（精修与调色滑块） | 运行时 / 硬件契约 |
|---|---|---|---|---|---|---|
| **`RawFixedDecode`**<br>(`PMRAW01\0`) | `✓` `VerifiedSourceToken` 全文件 SHA-256 | `—` | `—` | `—`（固定解码参数，不含用户白平衡/裁剪） | `—` | 解码器路由（`libraw`）与 `f16` 布局版本号 |
| **`OriginalPyramidAndThumbs`** | `✓` 缩略图快路径用 `SourceFileStat`；金字塔用源图 SHA-256 | `—` | `—` | `—` | `—` | 目标长边（`384` 或 `256..2048`）与缩放版本 |
| **`BaseCache`**<br>(`PMAIC12\0`) | `✓` 源图全文件 SHA-256 | `✓` 对应 `AnalysisScope`（`Base`/`Full`）全体分析模型 `FileStamp` 摘要 | `—`（本层正是关键点与掩码的生产者） | `—`（始终在未裁剪原图坐标系分析） | `—`（与一切精修、曝光、调色滑块无关） | `MODELSET_SALT` + `MODEL_REVISION` |
| **`RequestCache`**<br>(`PersistentRetouchKey`) | `✓` 源图 SHA-256 + 解码色彩基座 + DCP SHA-256 | `✓` **仅当前算子** ONNX / `.data` / `.template.bin` 及非零上游依赖模型指纹 | `✓` `analysis_component_digest` + `Roi` 几何清单摘要 | `✓` **按 `WarpZoneMask` 分区过滤**：局部五官算子自动清零全局 `crop`/旋转与无关五官形变 | `✓` **仅有序上游 L2 实际强度**（本算子缓存 100% 全强度增量；**不含 L3 曝光/HSL/曲线/LUT**） | 执行提供器、物理 GPU UUID、瓦片 `CORE/HALO` 与生产者版本 |
| **`EffectPyramidAndSnapshots`** | `✓` 源图全文件 SHA-256 | `✓` 全部激活精修模型指纹 + DCP SHA-256 | `✓` `analysis_component_digest` | `✓` 完整包含于 `final_recipe_digest` | `✓` 完整 `Recipe` 摘要 + 自定义蒙版摘要 + `target_epoch` | `EFFECT_PRODUCER` 编译期哈希与金字塔层级 |
| **`OrtOptimizedGraph`** / **`WgpuPipelineCache`** | `—`（跨所有照片全局复用） | `✓` `.ort` 绑单模型与 `.data` `FileStamp`；`wgpu` 绑 `SHADER_ABI_REV` | `—` | `—` | `—` | `.ort` 绑 `libonnxruntime` `FileStamp` 与 EP；`wgpu` 绑显卡驱动与 `AdapterInfo` |

这一分层域分离设计在真实商业修图工作流中带来三项决定性的性能收益：

1. **为什么拉动曝光、色温、HSL、曲线或 3D LUT 永不失效 `BaseCache` 与 `RequestCache`**：所有 L3 场景线性影调与色彩参数均在 `l1_params` 投影阶段被彻底剥离，既不进入 `AnalysisCacheKey`，也不进入 `PersistentRetouchKey`。不仅如此，`RequestCache` 持久化的是算子 `100%` 全强度稀疏增量（或端点图像），即便用户反复拖动**当前 L2 精修算子自身**的强度滑块（`0..=100`），运行时也仅在 GPU/内存中按 `S + (E - S) * (degree / 100)` 线性混叠，零 ONNX 重推理、零磁盘缓存未命中。
2. **为什么二次构图裁剪或局部五官微调不会引发全链雪崩重算**：`BaseCache` 绑定未裁剪源图 SHA-256，任意旋转裁剪均 100% 复用原图语义掩码；而在 `RequestCache` 中，`rust/pm-sdk/src/retouch/params.rs` 的 `l1_params_for_zones` 按算子所属解剖域（`WarpZoneMask`）精准屏蔽无关形变——例如未跨越 `GLOBAL_FRAME` 的局部五官精修算子会自动将 `crop`、`rotate`、`keystone` 与镜头畸变清零后再计算 `l1_identity`，调节眼部液化也绝不会使唇纹或颈纹缓存失效。
3. **为什么热升级单个 ONNX 模型仅触发最小化局部失效**：`SessionCacheHub::model_digests` 在 Unix 热路径上通过单次 `stat` 系统调用（`fast_strong_stamp`：校验 `dev / ino / len / mtime_ns / ctime_ns`）实现零文件体 I/O 的模型身份查验。当研发或OTA热更新替换某一个精修模型（如 `neck_wrinkles`）时，`RawFixedDecode`、`BaseCache` 以及祛痘、眼袋、中性灰等兄弟算子的 `RequestCache` 键保持完全不变，唯有该更新模型自身的 `.ort` 图缓存、其 `RequestCache` 阶段（以及显式声明依赖其像素输出的有序下游阶段）自动派生新键并精准重算。

---

## 3. 5,000+ 张级胶片带极速看图与离线 AI 智能选片（`pm-culling-v1`）

### 3.1 4 线程 LIFO `ThumbPool`、双水位纹理 LRU 与 `O(1)` 增量索引视图

1. **4 线程 LIFO 后进先出 `ThumbPool`（`rust/pm-desktop/src/filmstrip/tiles.rs`）**：
   - 全局缩略图池固定启动 `MAX_CONCURRENT_DECODES = 4` 个工作线程（`pm-thumb-0..3`），共享容量硬上限为 `MAX_THUMB_QUEUE = 64` 的有界双端队列（`VecDeque`）。
   - 当用户在 5,000 张胶片带上高速拖拽滚动条时，新滑入视口的缩略图请求从队尾压入（`push_back`）；一旦队列达到 `64` 上限，立即从队头弹出并丢弃（`pop_front`）早已滑出屏幕的陈旧请求。4 个解码线程唤醒后始终从**队尾逆序取任务（`pop_back`，LIFO）**，配合 `SourceFileStat` 缩略图缓存快路径（免读取 60–80 MB RAW 正文做 SHA-256），确保滚动停靠瞬间第一优先级解码当前屏幕焦点画面。
2. **`1024 -> 896` 双水位 GPU 纹理 LRU 与 `±4 / ±15` 滑动窗口 `SingleFlight` 预解码**：
   - 桌面端以单调递增的 `frame_clock` 追踪每张 `384 px`（`THUMB_EDGE`）GPU 纹理的最近访问帧；当驻留纹理数突破 `MAX_THUMB_CACHE = 1024` 时，按帧龄一次性批量裁剪至 `TARGET_THUMB_CACHE = 896`，提供 `128` 张滞回缓冲带以消除逐帧单张释放抖动。
   - 视口停稳后，胶片带自动预取当前选中照片相邻 `[+1, -1, +2, -2]` 缩略图；同时 `rust/pm-desktop/src/app/files.rs` 驱动 `RawDecodeCoordinator`（`rust/engine/src/raw_decode_cache.rs`），在全局严格限流（`1` 个后台 RAW 解码槽、`1` 个后台全文件 SHA-256 槽、`<= 2` 个压缩落盘线程）下，按 `±4` 近邻高优（`NearestNeighbor`）、`±15` 窗口次优（`WindowNeighbor`）后台预热相邻 RAW。若用户直接点击正在后台预解码的照片，`SingleFlight` 即刻将其原地提权为前台任务复用同一解码流，零重复 I/O。
3. **`O(1)` 几何视口裁剪与五元组签名增量筛选（`rust/pm-desktop/src/filmstrip.rs`、`rust/pm-desktop/src/filmstrip/index.rs`）**：
   - 水平胶片条按固定几何步长 `TILE_STEP = 102 px`（`94 px` 图块宽 + `8 px` 间距）做 `floor / ceil` `O(1)` 切片，每帧仅渲染视口可见的十余张图块。
   - `View` 以五元组 `(Filter, Sort, culling.revision, search_query, stack_raw_jpeg)` 为缓存签名维护 `visible` 索引表、`positions` `O(1)` 反向定位数组以及同目录同名 `RAW+JPEG` 自动叠放映射，结合 `O(1)` 编辑态探针 `is_photo_edited`，在万张工程上实现星级（`1–5★`）、入选/待定/淘汰旗标、已修状态、AI 选片标签、连拍折叠与文件名的零卡顿复合过滤。

### 3.2 离线 AI 智能选片引擎（`pm-culling-v1`）量化评分与双门控连拍聚类

`rust/pm-sdk/src/culling.rs` 与 `rust/pm-ai/src/culling.rs` 将高密度连拍筛片设计为一套 **100% 运行于主机 CPU（`0 MB` GPU 显存占用）** 的高吞吐离线流水线，后台筛片与前台 GPU 实时精修互不抢占一丝显存带宽：

1. **机内嵌预览直提与多核 CPU 会话池**：批处理调度器先扫描 `<cache_dir>/culling_v1/*.json`（按配置哈希 + 路径 + 文件大小 + `mtime_ns` 寻址，毫秒级命中已筛照片），对未命中照片自动启动 `clamp(logical_cpus / 3, 2, 4)` 个独立工作线程。每个线程持有纯 CPU ORT 会话（`scrfd_2.5g_bnkps.onnx` + `pm_landmark_142.onnx`）；RAW 原片直接经 `LibRaw` 提取机内嵌 JPEG 预览并缩放至长边 `1280 px`，跳过昂贵的全画幅解拜耳。
2. **核心人物显著度筛选与法向投影滚转不变 EAR 闭眼检测**：
   - **主人物筛选（`select_prominent_faces`）**：过滤置信度 `< 0.45` 或包围盒边长 `< 24 px` 的远景杂讯人脸，按面积降序保留不小于最大主脸面积 `20%`（`prominent_face_area_ratio = 0.20`）的核心人物（单图最多评估 `6` 人），并以 `1.48×` 扩边双线性采样送入 `192×192` `pm_landmark_142` 回归 142 关键点、逐点可见度 `vis142` 与三维姿态欧拉角（`pitch / yaw / roll`）。
   - **滚转归一化 8 点眼睑开合比（Roll-Normalized EAR）**：取单眼 8 点轮廓 `p[0..8]`（`p[0]` 外眼角、`p[1..3]` 上眼睑、`p[4]` 内眼角、`p[5..7]` 下眼睑），构造眼角轴向量 `c = p[4] - p[0]`（眼宽 `W = ||c||_2`）及其单位法向量 `u = (-c_y / W, c_x / W)`，将三组上下眼睑点对投影至法向轴求加权开合比，彻底剥离歪头滚转（Roll）几何畸变：
     $$\text{EAR} = \frac{0.25\,|(p_1 - p_7)\cdot u| + 0.50\,|(p_2 - p_6)\cdot u| + 0.25\,|(p_3 - p_5)\cdot u|}{W}$$
   - **大侧脸透视门控与防眨眼误伤（`evaluate_eye_closure`）**：仅当 `|yaw| <= 42.0°` 且眼部均值可见度 `vis >= 0.45` 时启用判别；在大三分之四侧脸（`|yaw| > 24.0°`）下，因透视缩短的远端眼额外要求 `vis >= 0.72` 方纳入评估。单眼有效时以 `EAR < 0.155` 判定闭眼；双眼均有效时，满足 `min(EAR_L, EAR_R) < 0.155` 或 `(mean_EAR < 0.185 && max_EAR < 0.215)` 判定为 `ClosedEye`（`max_EAR < 0.215` 保护单眼睁大做鬼脸/wink 的俏皮表情不被均值规则误杀）。
3. **三层防虚化对焦锐度（Eye-ROI → 相机 AF 框 → 中心主体九宫格）**：
   - **三级 ROI 优先级**：① 存在可见人眼时优先采样眼部扩边 ROI（水平扩 `30%`、垂直扩 `42%`；若特写大脸 `eye_width > 56 px` 则同步计算原尺寸与 `2×` 下采样金字塔取极大值以兼容长睫毛多像素跨度；浅景深侧脸按 `0.75 * max(L, R) + 0.25 * min(L, R)` 主导近焦清晰眼，多人合照按 `0.75 * 主脸 + 0.25 * 副脸均值` 聚合）；② 无人脸但相机 EXIF 含有自动对焦区域（`extract_focus_area`）时，精确采样相机 AF 对焦框（尺寸钳制于 `[36 px, 50% 画面]`），保护偏心构图的静物或宠物；③ 二者皆无时回退至画面中央 `64%` 区域的 `3×3` 九宫格，取最清晰前两块按 `0.65 * top1 + 0.35 * top2` 加权，彻底杜绝大光圈奶油虚化背景拉低人像锐度分。
   - **尺度与对比度双归一化锐度算子（`focus_score_from_patch`）**：在局部补丁上提取 `3×3` Tenengrad 梯度幅值 85 分位数 `ten_p85` 与四邻域拉普拉斯二阶响应 90 分位数 `lap_p90`。利用高频边缘陡峭度比值 `hf_ratio = lap_p90 / (ten_p85 + 2.0)`（焦内锐利人眼约 `0.75..1.35`，失焦模糊跌至 `<= 0.25`，跨全身小脸与微距特写保持尺度不变）与对数能量项 `energy = 0.65 * ln(lap_p90 + 1)/ln(32) + 0.35 * ln(ten_p85 + 1)/ln(36)` 乘性融合映射至 `[0, 100]`，低于 `45.0` 判定为失焦（`Blurry`）。
4. **面部曝光、微笑表情与单图综合质量分（`overall_score`）**：
   - **宽容肤色曝光分（`compute_region_exposure`）**：在人脸框内统计归一化亮度均值 `mean`、高光死白占比 `hi_frac`（`Y >= 246`）与暗部死黑占比 `lo_frac`（`Y <= 12`）。保留 `[0.22, 0.84]` 宽广无损区间以兼容冷白皮、深肤色及高调/低调光影，仅对越界欠曝/过曝以及 `hi_frac > 8%`、`lo_frac > 18%` 的硬截断施加惩罚（得分域 `[15, 100]`）。
   - **表情几何（`compute_mouth_cues_lm142`）**：以双内唇中心间距除以嘴宽度量张嘴比 `mouth_open_ratio`（`>= 0.22` 标记 `mouth_open`）；综合瞳距（IOD）归一化嘴宽伸展度（权重 `0.45`）、沿面部垂直轴的嘴角上扬度（权重 `0.40`）与微张笑意（权重 `0.15`）合成 `smile_score ∈ [0, 1]`，进而与睁眼裕度合成 `eye_openness_score`。
   - **综合评分与四档分级**：`overall_score = clamp(0.62 * focus_score + 0.20 * exposure_score + 0.18 * eye_openness_score - 35 * eyes_closed - 30 * is_blurry, 0, 100)`。任一闭眼或失焦直接归入 `Reject`；否则 `>= 70.0` 标为 `Pick`、`[54.0, 70.0)` 标为 `Normal`、`< 54.0` 标为 `Review`。
5. **抗曝光漂移感知指纹与锚点+末帧双门控连拍聚类（`cluster_and_rank_bursts`）**：
   - **复合感知指纹（`VisualFingerprint`）**：提取 `9×8` 灰度水平差分 `dHash64`、`8×8` 均值结构 `aHash64`，以及 `48×48` 网格采样的 `2×2` 象限空间 HSV 直方图（`4 × (12H + 6S + 6V) = 96` 维 L2 归一化向量；其中明度通道按全图均亮归一化 `rel_val = V / (2 * mean_V)` 以抵抗 `±1.5 EV` 包围曝光与频闪灯回电波动，色相投票按饱和度 `0.25 + 0.75 * S` 加权抑制灰白背景色相跳变）。
   - **三窗口自适应相似度与双门控防漂移**：照片按 EXIF 毫秒时间戳（解析 `DateTimeOriginal` + `SubSecTimeOriginal`）排序后，新帧归入已有连拍簇必须**同时通过簇首锚点帧（`anchor = members[0]`）与簇尾末帧（`last`）的双重相似度门控**，彻底阻断长连拍镜头缓慢摇移造成的传递性误聚；簇内按 **`!eyes_closed >> !is_blurry >> overall_score >> focus_score`** 严格字典序择优，仅将第 1 名健康帧升格为 `Pick`（`is_group_best = true`），其余同组次优帧自动附加 `DuplicateSuboptimal` 原因并降级为 `Normal`：

| 选片与聚类判定维度 | 核心默认参数契约 (`CullingConfig`) | 防误判物理设计与自适应门控规则 |
|---|---|---|
| **闭眼检测 (`ClosedEye`)** | 单眼 `< 0.155`；双眼均值 `< 0.185`（且 `max < 0.215`） | 眼角轴法向量投影消除歪头滚转；要求 `|yaw| <= 42°`、`vis >= 0.45`（`|yaw| > 24°` 远端眼要求 `vis >= 0.72`）。 |
| **对焦锐度 (`Blurry`)** | `focus_score < 45.0`（范围 `0..=100`） | `Eye-ROI -> EXIF AF 框 -> 中心 64% 九宫格 Top-2` 三级回退；`lap_p90 / (ten_p85 + 2.0)` 抗景深虚化与景别缩放。 |
| **连拍主窗口 (`Δt <= 8.0 s`)** | `HSV 余弦 >= 0.86` 且 `min(dHash, aHash) <= 18` | 针对包围曝光或闪光灯漏闪，当结构高度一致（`dHash <= 8 && aHash <= 8`）时允许色彩余弦放宽至 `>= 0.65`。 |
| **扩展窗口 (`8.0 s < Δt <= 32.0 s`)** | `HSV 余弦 >= 0.92` 且 `min_hamming <= 12` | 模特保持同一机位微调姿势的慢速点拍（或满足极紧结构匹配 `dHash <= 6 && aHash <= 6 && cos >= 0.72`）。 |
| **无 EXIF 时间戳回退 (`None`)** | `HSV 余弦 >= 0.89`、`min <= 14` 且 `avg <= 18` | 导出图或剥离 EXIF 素材依靠纯紧致视觉指纹聚类（或 `dHash <= 5 && aHash <= 5 && cos >= 0.72`）。 |

---

## 4. 崩溃安全的 `.pmn` v2 多图工程容器格式

`rust/pm-desktop/src/library/document.rs` 与 `rust/engine/src/project/mod.rs` 构建了集 `< 2 ms` 免解压检索、跨 50+ 步撤销栈大块去重、单图故障隔离与断电自愈于一体的 `.pmn`（`PMNATIVE` v2）单文件多图工程容器。

<p align="center"><img src="assets/ch08-pmn-v2-container.svg" width="100%" alt="PMNATIVE v2 (.pmn) 二进制工程容器字节解剖、$pmBlob 内容寻址去重与断电自愈状态机"><br><sub><i>图 8.2：PMNATIVE v2 (.pmn) 容器三层工程架构：（1）16 字节前缀 + 未压缩 JSON Header 与有界 zstd 主体布局；（2）$pmBlob（>= 4096 B）跨撤销栈 SHA-256 内容寻址去重；（3）双 fsync 原子替换与 .pmn.autosave 崩溃恢复状态机。</i></sub></p>

### 4.1 `PMNATIVE` v2 字节级布局、`$pmBlob` 跨历史去重与双级故障隔离

1. **有界二进制帧与 `< 2 ms` 免解压双快路径**：
   - 文件起始固定为 8 字节魔数 `"PMNATIVE"`（偏移 `0..8`）、4 字节小端版本号 `2`（偏移 `8..12`，读取兼容 `v1`）与 4 字节小端头部长度 `H`（偏移 `12..16`，硬限 `H <= 65,536` 即 `64 KiB`）。
   - 偏移 `16 .. 16+H` 存放**未压缩 UTF-8 JSON `Header { count, cover }`**（强制校验不变量 `(count == 0) == cover.is_none()`）；工程库首页渲染百个工程卡片时仅调用 `header()` 读取前数百字节，零 `zstd` 解压开销即可在 `< 2 ms` 内拿到照片总数与封面路径。当后台任务需要扫描工程引用的原片路径清单时，`source_paths()` 对单图工程直接返回 `Header.cover`，对多图工程仅流式反序列化 `photos[].path` 投影结构，彻底跳过历史栈、参数与大块数据的内存水合。
   - 偏移 `16+H .. EOF` 为开启帧校验和（`include_checksum(true)`）的 `zstd` Level-3 压缩流 `CompactBody`。写入侧由 `LimitedWriter` 在落盘时实施全文件 `MAX_COMPRESSED_BODY = 1 GiB` 硬熔断（超限绝不覆盖原文件），读取侧限定 `zstd` 滑动窗口 `window_log_max(27)`（`<= 128 MiB` 解压内存）并以 `take(MAX_BODY + 1)` 将解压后 JSON 严格限制在 `4 GiB` 以内，免疫畸形压缩炸弹。
2. **`$pmBlob`（`>= 4096 B`）内容寻址去重与全零局部数组折叠**：
   - 商业精修中，液化位移网格、手绘笔触蒙版与智能消除选区在 `toolState` 内序列化后常达数十 KB 至数 MB；若每调一次曝光或曲线都在 `PhotoHistory` 撤销栈中深拷贝一份，50 步历史便会导致工程体积暴涨数十倍。
   - `Document::encode` 在流式压缩前，一方面通过 `CompactSnapshot` 将全零的 `ltAdjustmentBank`、`ltHslBank` 与 `ltCurveActive` 局部数组折叠为空数组 `[]`；另一方面调用 `dedup_tool_state` 扫描每张照片的 `current` 快照与全部 `history.steps`，凡字节长度 `>= 4096`（`BLOB_DEDUP_MIN_BYTES`）的工具字符串载荷，均计算 64 位十六进制 SHA-256 存入顶层有序字典 `blobs: BTreeMap<String, String>`，并将原字段原地替换为约 `80 B` 的轻量指针 `{"$pmBlob": "<sha256_hex>"}`。跨 50+ 步撤销重做，未改动的重型网格与蒙版在整份 `.pmn` 容器中永远只存唯一一份物理副本。
3. **单图双级故障隔离与最长唯一后缀智能重关联（`relink_folder`）**：
   - 打开工程执行 `hydrate_tool_state` 水合与配方校验时，若某张照片的历史栈游标或个别历史步骤损坏但当前修图配方有效，引擎自动执行 **Tier-1 隔离**（重置该图 `PhotoHistory` 游标并完整保留当前全部修图效果）；若单图记录本身严重损毁，则执行 **Tier-2 隔离**（仅将该单张照片重置为初始态并收集告警），绝不因单图异常锁死整套数千张商业工程。
   - 当摄影师更换移动硬盘盘符或迁移原片目录后，`Document::relink_folder`（上限扫描 `50,000` 个候选文件）先按多级相对目录后缀精确匹配，再对嵌套移动目录按**最长唯一路径后缀**（出现同分歧义自动拒绝盲绑）批量重连原片，并原子迁移 `project.meta` 中关联的星级与入选/淘汰旗标。

### 4.2 双 `fsync` 原子替换协议与 `.autosave` 断电自愈状态机

在 `rust/pm-desktop/src/library/document.rs` 与 `rust/pm-desktop/src/app/files.rs` 中，工程保存链路围绕“外部修改不误覆、交互手势不打断、异常断电零丢稿”构建了闭环状态机：

```mermaid
flowchart LR
    Edit["修图参数 / 蒙版 / 笔触变更"] -->|"静置满 10s 或持续标脏满 45s"| AutoTmp["同目录 NamedTempFile 流式编码"]
    Edit -->|"致命异常退出 emergency_autosave"| AutoTmp
    AutoTmp -->|"file.sync_all + generation 栅栏核验"| Sidecar["原子 persist 为 {project}.pmn.autosave + dir.sync_all"]
    Edit -->|"Ctrl+S (拖拽中置 PENDING_SAVE_KEY 排队)"| Check["FileStamp 校验原 .pmn 未被外部篡改"]
    Check --> MainTmp["同目录 NamedTempFile ($pmBlob 去重 + zstd L3)"]
    MainTmp -->|"file.sync_all + 权限同步 + 原子 rename + dir.sync_all"| Commit["提交主 .pmn 并清理 .autosave"]
    Sidecar -->|"断电重启后 Document::open"| Recover["校验 mtime >= 主文件且解码完整 -> 无损恢复并置脏标"]
```

- **手势无感排队与双 `fsync` 原子提交**：若用户在画笔涂抹、液化推拉或蒙版拖拽途中按下 `Ctrl+S`，桌面端绝不打断当前手势或报错拒绝，而是置位 `PENDING_SAVE_KEY`，在鼠标松开收尾的下一帧自动触发保存。正式保存先核对磁盘原文件的 `FileStamp` 防止覆盖外部修改，随后在**同一父目录**内创建 `NamedTempFile` 流式写出，严格依序执行临时文件 `sync_all()`、权限位同步、POSIX 同卷原子 `persist`（`rename`）、父目录描述符 `sync_all()`，确认落盘后再移除 `.autosave` 伴生文件。
- **双阈值防抖 `.autosave` 与崩溃逃生刷盘**：当工程存在未保存修改（`modified > saved`）且编辑静置满 `10 秒`（`AUTOSAVE_IDLE`）或连续高频修图满 `45 秒`（`AUTOSAVE_MAX_WAIT`）时，后台 `pm-files` 线程凭单调递增的 `generation` 栅栏写出 `<project>.pmn.autosave`（绝不触碰主 `.pmn` 的 `FileStamp`）；若客户端遭遇窗口交换链 OOM 等致命错误，退出前亦即时调用 `emergency_autosave()` 同步抢救落盘。下次启动调用 `Document::open` 时，若探测到修改时间不早于主文件且完整可读的 `.autosave`，立即无损恢复全部修图进度并将会话置为未正式保存态（`modified = 1, saved = 0`），允许用户检视无误后按 `Ctrl+S` 正式覆写或放弃回退至原 `.pmn`；若伴生备份本身因断电仅写出一半，则自动忽略清理并安全回退至主工程文件。

---

## 5. 核心工程权衡总结

| 架构决策维度 | 采纳的工程方案 | 放弃的备选方案 | 核心收益与代价权衡 |
|---|---|---|---|
| **GPU 显存并发治理** | 物理 UUID 统一账本 `GlobalGpuBudgetCoordinator` + `1.25x + 256 MiB` 峰值预留 + 16 轮回收 / 透明退回 CPU / 五档导出缩瓦片 | 放任 `wgpu` 与 ORT 各自维护黑盒显存池，OOM 后抛错中断 | 以微秒级账本原子计数与 NVML 探针开销，换取 6 GB 显卡同跑 60+ AI 模型与 4K/5K 渲染零崩溃的确定性保障。 |
| **持久化磁盘缓存配额** | `48.0 GiB` 九分区**严格非借用**配额 + `PMCBLOB1` 4 MiB 分块双层 SHA-256 + SQLite 租约与 OS `flock` | 全局单一 LRU 大池共享淘汰，或无分块校验的裸二进制直写 | 单一空闲分区配额虽不外借，但从物理隔离上保证了 5,000 张缩略图狂滚绝不挤出高算力成本的 AI 掩码与 RAW 解码缓存。 |
| **缓存身份与精准失效** | Serde 强类型零分配 `structured_hash` + 分层输入域分离（`WarpZoneMask` 局部过滤 + Unix 单次 `stat` 权重指纹） | JSON 文本拼接哈希，或将全部 `AdjustParams` 混入单一全局缓存键 | 彻底消除浮点文本精度歧义；拉动 L3 曝光/调色对 AI 缓存零穿透，热更新单个 ONNX 模型仅重算其自身及有序下游算子。 |
| **5K 胶片带与批量选片** | 4 线程 **LIFO** 有界队列（容量 `64`）+ `1024 -> 896` 纹理 LRU + 纯 CPU `1280 px` 内嵌预览离线 AI 选片 | FIFO 先进先出全量排队解码 + 占用 GPU 跑选片模型 | 快速滚动时果断淘汰滑过帧以换取当前视口瞬时成像；纯 CPU 选片以 `0 MB` 显存占用保障前台 GPU 精修满帧零掉帧。 |
| **多图工程持久化容器** | `PMNATIVE` v2 未压缩 JSON 索引头 + 有界 `zstd` 主体 + `>= 4 KiB` `$pmBlob` 跨撤销栈内容寻址去重 + 双 `fsync` `.autosave` | 多表 SQLite 目录散落存储，或无索引头/无去重的整包压缩 JSON | 单文件便携易迁移，工程首页 `< 2 ms` 免解压秒读封面，且在保留 50+ 步液化/蒙版历史时维持极小体积与断电自愈能力。 |

---

## 6. 兄弟章节导航

- [系统总体架构：8 Crate 单向分层与数据流总览 (architecture.md)](architecture.md)
- [场景线性 GPU 渲染计算图、直通显示与受限显存分块导出 (gpu-rendering-and-export.md)](gpu-rendering-and-export.md)
- [L1/L2/L3 人像精修引擎、多模型编排与高频肤质保留 (portrait-retouch-engine.md)](portrait-retouch-engine.md)
