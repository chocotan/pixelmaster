# 第 8 章：自适应显存分级治理、48 GiB 九分区缓存、5K 极速选片与 `.pmn` 工程容器

在高像素商业人像暗房场景中，单场拍摄动辄产生 5,000+ 张 50MP–100MP RAW 原片，而精修工作流又需要在同一块消费级显卡上并发承载 `wgpu` 4K/5K 场景线性实时渲染管线与 60+ 个本地 ONNX 神经网络模型。若缺乏确定性的显存准入、严格的磁盘配额隔离以及崩溃安全的工程持久化机制，客户端极易在多模型切换、高分辨率分块导出或万级缩略图高速滚动时遭遇显存溢出（OOM）、高频缓存抖动甚至工程损坏。

本章深入剖析 PixelMaster Studio 跨越 `pm-render-contract`、`pm-cache`、`pm-ai`、`pm-engine`、`pm-sdk` 与 `pm-desktop` 六大核心 Crate 构建的全栈资源治理、极速选片与容器存储底座。

> [!IMPORTANT]
> **核心工程壁垒与量化指标速览**
> - **6 GB 甜点卡零 OOM 的动态显存预算协调器**：基于 NVML / 统一内存物理探针与 `GlobalGpuBudgetCoordinator` 单一物理设备账本，联动 `VramBudgetStrategy` 三档分级策略与多级导出退避机制，在同一 GPU 上实现 60+ 本地 AI 模型与 4K/5K `wgpu` 实时渲染的确定性避让。
> - **48 GiB 九分区严格非借用持久化缓存**：编译期硬校验 9 大独立磁盘分区配额（总计 `48 GiB`）与 `24 GiB` 全局临时缓冲池上限；采用 `PMCBLOB1` 4 MiB `zstd` 分块双层 SHA-256 校验、SQLite WAL 租约与 OS `flock` 跨进程文件锁，彻底杜绝海量缩略图浏览挤出高价值 AI 推理与 RAW 解码缓存。
> - **5,000+ 张 RAW `O(1)` 胶片带与零显存 AI 智能选片**：4 线程 LIFO（后进先出）`ThumbPool` 优先解码当前视口停靠位置，配合 `1024 -> 896` 双水位 GPU 纹理 LRU 与 `±4 / ±15` 滑动窗口 `SingleFlight` 预解码；离线选片引擎（`pm-culling-v1`）以 `0 MB` 显存占用并发完成滚转归一化闭眼检测、眼部 ROI 锐度评估与连拍聚类择优。
> - **秒开索引头、跨历史去重与断电自愈的 `.pmn` v2 工程容器**：`PMNATIVE` v2 采用“未压缩轻量 JSON 索引头 + `zstd` 压缩主体 + `$pmBlob` 内容寻址去重表”，在数十步液化/蒙版撤销历史间实现零冗余存储，并通过同目录原子替换与双阈值 `.autosave` 伴生备份保障断电自愈。

---

## 1. 动态显存预算治理与 ONNX Runtime / `wgpu` 协同避让

当 `wgpu` 渲染管线与 ONNX Runtime（ORT）共享同一块物理显卡时，最大的隐患在于两套运行时各自维护黑盒显存池，互不感知对方的瞬态峰值。PixelMaster Studio 在 `rust/pm-render-contract/src/gpu_budget.rs` 中定义了无反向依赖的物理设备预算契约，并由 `rust/pm-sdk/src/runtime/gpu_budget.rs` 中的 `GlobalGpuBudgetCoordinator` 实施全局统一准入控制。

```mermaid
flowchart TD
    subgraph ProbeLayer["1. 物理显存探针与设备身份对齐"]
        Probe["硬件显存探针 (NVML libnvidia-ml / Apple Silicon 统一内存)"]
        Key["PhysicalDeviceKey (物理 UUID / LUID 规范化绑定)"]
        Probe --> Key
    end

    subgraph PolicyLayer["2. 双维显存分级策略"]
        Tier["VramBudgetStrategy + GpuBudgetTierConfig"]
        Low["LowVram6GB (常驻 8 会话 / 切图留 4 / L2 缓存 2 张)"]
        Std["StandardVram12GB (常驻 22 会话 / 切图留 12 / L2 缓存 4 张)"]
        High["HighVram24GB (常驻 32 会话 / 切图留 20 / L2 缓存 6 张)"]
        Key --> Tier
        Tier --> Low
        Tier --> Std
        Tier --> High
    end

    subgraph AdmissionLayer["3. 全局账本准入、降级路由与空闲回收"]
        Coord["GlobalGpuBudgetCoordinator (wgpu + ORT 统一物理账本)"]
        Grant["Granted: 分配租约并路由 CUDA / CoreML / DirectML"]
        Reclaim["按设备代际与 LRU 驱逐空闲 ORT 会话及非必要预览缓存"]
        CpuFallback["DegradeToCpu: 透明降级至多线程 CPU ORT 执行"]
        IdleTrim["推理后 BFC Arena 收缩 + 30 秒静置 / 窗口遮挡 trim_idle"]
        Low --> Coord
        Std --> Coord
        High --> Coord
        Coord -->|"容量与物理安全底线充足"| Grant
        Coord -->|"触发压力水位"| Reclaim
        Reclaim -->|"回收后满足预算"| Grant
        Reclaim -->|"仍超限且允许回退"| CpuFallback
        Grant --> IdleTrim
        IdleTrim --> Coord
    end
```

### 1.1 物理硬件探针、三档显存策略与统一账本准入

1. **零猜测物理显存探针（`NvmlPhysicalVramProbe`）**：
   - 在 Linux 与 Windows 平台上，`rust/pm-sdk/src/runtime/gpu_budget/nvml.rs` 通过运行时动态加载 `libnvidia-ml.so.1` 或系统目录下的 `nvml.dll`，严格按 `PhysicalDeviceKey` 规范化后的物理 GPU UUID（绝不盲信可能被环境变量重排的逻辑设备序号）实时采样 `total_bytes`、`free_bytes` 与 `used_bytes`。
   - 在 macOS Apple Silicon 架构上，通过 `sysctl` 与 `host_statistics64` 按统一内存的 70% 推荐工作集上限动态折算 GPU 可用内存。
   - 当非 NVIDIA 独显无法提供精确空闲物理显存时，协调器自动切入 `conservative_unknown` 保守模式（物理安全底线拉升至 `2 GiB`，禁止后台投机预热并要求未校准任务独占执行）。
2. **会话策略与物理账本双维分级**：`rust/pm-sdk/src/runtime/vram_policy.rs` 与 `rust/pm-render-contract/src/gpu_budget.rs` 协同约束会话驻留度与物理显存天花板（主机侧 CPU ORT 会话上限独立固定为 `4`，不受 GPU 档位放大影响）：

| 物理显存档位 (`GpuBudgetTierConfig`) | 关联会话策略 (`VramBudgetStrategy`) | 应用账本上限 (`app_cap`) | ORT 常驻上限 (`session_resident_cap`) | 物理安全底线 (`min_free`) | 常驻精修会话 / 切图保留 / 主机 L2 张数 |
|---|---|---|---|---|---|
| `8gb`（5–8 GiB 显卡） | `LowVram6GB` | `3.0–4.0 GiB` | `1.5–2.0 GiB` | `512 MiB` | `8` / `4` / `2` |
| `12gb`（11–14 GiB 显卡） | `StandardVram12GB` | `4.5 GiB` | `2.25 GiB` | `768 MiB` | `22` / `12` / `4` |
| `16gb` / `20gb` 显卡 | `StandardVram12GB` | `5.0–5.5 GiB` | `2.5–3.0 GiB` | `768 MiB` | `22` / `12` / `4` |
| `24gb`（≥23 GiB 显卡） | `HighVram24GB` | `6.0 GiB` | `3.0 GiB` | `1024 MiB` | `32` / `20` / `6` |
| `conservative_unknown` | 按 `PM_VRAM_TIER` | `3.5 GiB` | `1.75 GiB` | `2048 MiB` | 保守独占 + 禁投机预热 |

3. **峰值包络预留与 16 轮有界回收（`LedgerState`）**：
   - `rust/pm-sdk/src/runtime/gpu_budget/ledger.rs` 按 `(gpu_uuid, owner_id)` 独立归集 `wgpu` 活跃工作集、`wgpu` 空闲纹理池、管线构建缓冲、ORT 常驻权重（`Loading / Ready / Running / Evicting` 四态全程计账，杜绝并发加载盲区）、活跃工作区与传输缓冲。
   - 已校准输入形状的推理工作区按 `verified_peak * 1.25 + 256 MiB` 公式预留瞬态峰值；后台预备（`BackgroundPrep`）与投机预热（`Speculative`）还须额外留出 `256 MiB` 前台余量。
   - 一旦准入受阻，协调器立即冻结投机任务，在锁外执行最多 16 轮有进展保障的 LRU 回收钩子（`rust/pm-sdk/src/runtime/model_manager/reclaim.rs`）；若仍超出物理空闲水位，对支持回退的模型直接判定 `DegradeToCpu`，使大体积分割模型优雅退回 CPU，绝不触发 CUDA OOM 挤占 `wgpu` 渲染帧缓冲。

### 1.2 `load-dynamic` 动态加载与平台 `Auto` 选路

在 `rust/pm-ai/src/session.rs` 与 `rust/pm-sdk/src/runtime/execution_chain.rs` 中，推理层通过 `ort` 的 `load-dynamic` 特性在首次建会话前单次解析并固定运行时动态库（Linux 下额外核对 `/proc/self/maps` 映射 inode 唯一性），并生成严格有序的降级链（`ordered_execution_targets`）：

- **同物理卡优先与防伪加速校验**：自动匹配 `wgpu` 渲染器所在的物理 GPU UUID（macOS 启用 `CoreML`；Windows 依次尝试物理 UUID 匹配的 `CUDA` 与通用 `DirectML`；Linux 绑定主卡 `CUDA`，并在显式设置 `PM_ALLOW_MULTI_GPU=1` 时按序纳管拥有独立协调器的副卡）。建图完成后强制读取 `record_ep_graph_assignment_info`，若目标加速器实际接管节点数为 0 则判定失败并继续向后降级。
- **渲染/推理彻底解耦（`PM_AI_CPU=1`）**：当所有 GPU 目标不可用或显式开启 `PM_AI_CPU=1`（严格识别 `"0"` / `"false"` / `"off"`，规避误退回 CPU）时，透明切入多线程 CPU 执行提供器，其算子内线程数取 `clamp(logical_cpus / 2, 4, 8)`，在多核处理器上消除 16+ 线程同步屏障损耗。

### 1.3 `LowVramStandaloneCpuGuard`、CUDA BFC Arena 伸缩、30 秒空闲修剪与 `.ort` 图缓存

- **`LowVramStandaloneCpuGuard` 与五档导出显存退避（`ExportVramPlan`）**：全分辨率导出期间，`GpuExportScopeGuard` 依据实时物理空闲显存动态调整核心瓦片尺寸、主动驱逐开关与安全底线，同时由 `rust/pm-ai/src/session.rs` 中的 `LowVramStandaloneCpuGuard`（配合 `rust/pm-ai/src/session/standalone.rs`）将独立多阶段精修算子自动分流至确定性 CPU ORT，把剩余显存专供 `wgpu` 瓦片合成：

| 实时物理空闲显存区间 (`physical_free_bytes`) | 主动驱逐预览缓存 | 生效安全底线 (`effective_floor`) | 通用核心瓦片 (`tile_edge`) | SDR/HDR 成品瓦片 (`sdr_tile_edge`) | 单瓦片显存上限 |
|---|---|---|---|---|---|
| `>= nominal_floor + 512 MiB` | 否 | 档位标称底线（`512–1024 MiB`） | `2048 px` | `512 px` | `384 MiB` |
| `1024 MiB .. nominal + 512 MiB` | 是 | `min(nominal, 384 MiB)` | `1024 px` | `512 px` | `256 MiB` |
| `640 MiB .. 1024 MiB` | 是 | `256 MiB` | `512 px` | `256 px` | `192 MiB` |
| `384 MiB .. 640 MiB` | 是 | `256 MiB`（动态放宽触发线） | `512 px` | `128 px` | `128 MiB` |
| `< 384 MiB`（`< 256 MiB` 报 `LowVramExhaustion`） | 是 | `256 MiB` 硬保护底线 | `256 px` | `64 px` | `96 MiB` |

- **CUDA BFC Arena 按需伸缩**：`ensure_shared_cuda_env_allocator` 为每块 CUDA 设备注册 `32 MiB` 起步、`SameAsRequested` 按需扩展且受 `session_resident_cap_bytes` 硬限的环境级共享分配器；每次推理均经 `SessionRunExt::run_shrunk` 附加 `memory.enable_memory_arena_shrinkage`，推理完毕即刻收缩归还瞬态块，并支持通过 `OrtApi::AllocatorGetStats` 精确审计 `InUse` 与 `MaxInUse` 字节。
- **30 秒静置与窗口遮挡修剪（`trim_idle`）**：在 `rust/pm-desktop/src/window.rs` 与 `rust/pm-sdk/src/session/lifecycle.rs` 中，窗口被遮挡/最小化（`WindowEvent::Occluded(true)`）或无交互满 30 秒（`IDLE_TRIM_AFTER`）时，自动调用 `trim_idle` 卸载空闲分析、精修与消除会话，并触发 `WgpuBackend::trim_vram` 回收空闲纹理池。
- **2 GiB `.ort` 编译优化图原子落盘 LRU 缓存**：在 `rust/pm-ai/src/retouch_endpoint.rs` 中，首次 Level 3 图优化产物先写入同目录 `<stem>.<pid>.<seq>.pending.ort` 私有临时文件，待输入输出张量契约与原模型 `FileStamp` 复核通过后原子 `rename` 发布，随后在锁外按 `OrtOptimizedGraph`（`2 GiB`）配额执行跨键 LRU 修剪，彻底消除二次启动图编译等待。

---

## 2. 48 GiB 九分区不互借持久化缓存架构（`pm-cache` & `SessionCacheHub`）

为根治单一共享缓存池下“大量低成本缩略图冲刷高成本推理结果”的顽疾，`rust/pm-cache/src/quota.rs` 在编译期通过常量断言将持久化磁盘总上限锁定为 `GLOBAL_CACHE_CAP_BYTES = 48 GiB`，切分为 **9 个严格互不借用（Non-Borrowing）的独立分区**，并辅以进程级 `24 GiB` 临时缓冲上限（`GLOBAL_SPOOL_CAP_BYTES`）、卷剩余空间底线（`max(8 GiB, min(64 GiB, 5% 卷容量))`）及自适应主机内存配额 `RamLruBudgets`。

| 缓存分区 (`CachePartition`) | 磁盘子目录 | 固定配额 | 承载资产、二进制契约与保留策略 |
|---|---|---|---|
| `RawFixedDecode` | `raw-decode` | `16 GiB` | `LibRaw` 固定白平衡线性 `RGBA-f16` 解码缓存（`PMRAW01`）；恒定 `1.0f16` Alpha 自动剥离为 6 字节 `RGB-f16`，立省 25% 磁盘与带宽。 |
| `RequestCache` | `retouch-results` | `16 GiB` | 仅异步持久化定稿预览（`ExactSettledPreview`）的稀疏 ROI 精修增量；拖拽草稿仅驻留 RAM，全分辨率导出流式直出不写缓存。 |
| `BaseCache` | `ai/analysis` | `6 GiB` | `pm-ai` 全图基础分析包（`PMAIC12\0`：人脸、194 关键点、语义分割、深度），配合 `analysis_revisions` 表实现并发版本栅栏。 |
| `StagingReserve` | `staging` | `3 GiB` | 大块分片编码与原子发布前的暂存预留空间，防止多工作线程并发落盘冲破总预算。 |
| `OrtOptimizedGraph` | `ai/optimized-retouch` | `2 GiB` | ONNX Runtime Level 3 编译优化 `.ort` 图文件，绑定动态库文件指纹与执行提供器参数。 |
| `OriginalPyramidAndThumbs` | `original-pyramid` | `2 GiB` | `384 px` 缩略图与 `256 / 512 / 1024 / 2048 px` 原图多尺度金字塔，供图库、胶片带与预览共用。 |
| `EffectPyramidAndSnapshots` | `effect-pyramid` | `2 GiB` | L2 AI 精修合成后的多尺度效果金字塔（`256–2048 px`）与快照，支撑平滑缩放与 L3 零推理调色。 |
| `WgpuPipelineCache` | `gpu` | `0.5 GiB` | 原生图形 API 着色器管线编译缓存（单槽位上限 `128 MiB`），加速引擎冷启动。 |
| `IndexAndControl` | `index` | `0.5 GiB` | SQLite WAL 索引库（`index.sqlite3`）、发布锁（`publication.lock`）及跨进程物理 GPU 协调锁。 |

### 2.1 非借用配额隔离哲学、主机内存联动与 `PMCBLOB1` 跨进程并发安全

除 `48 GiB` 九分区持久化上限外，`SessionCacheHub` 还同步执行主机 RAM 与临时缓冲配额联动：
- **主机内存自适应配额（`RamLruBudgets`）**：精修内存暂存池上限 `min(1 GiB, RAM / 32)`、解码图像 LRU 上限 `min(512 MiB, RAM / 64)`、语义预处理 LRU 上限 `min(512 MiB, RAM / 64)`、异步待压缩缓冲硬上限 `128 MiB`。
- **全局临时缓冲与卷水位保护**：跨会话临时快照共享 `SpoolBudget`（`24 GiB` 硬上限），且任何持久化写入前均由 `OsVolumeSpaceProbe` 校验写入后目标磁盘剩余空间不低于 `max(8 GiB, min(64 GiB, 5% 卷容量))`。
- **为什么狂滚 5,000 张缩略图绝不挤出当前精修资产**：`rust/pm-cache/src/store.rs` 中的 `ensure_partition_headroom_locked` 严格按 `WHERE partition = ?1` 局部淘汰，并按 `PinLevel`（`Normal < SoftProject < SoftBatch < HardPinned`）与 60 秒防抖更新的 `last_access_ns` 排序。即便用户一口气浏览 5,000 张新照片的缩略图，所有写入与驱逐均被彻底封闭在 `2 GiB` 的 `OriginalPyramidAndThumbs` 分区内自循环，当前及近期精修照片在 `BaseCache`、`RequestCache` 与 `RawFixedDecode` 中累积的高价值 AI 分析与 RAW 解码成果毫发无损。
- **`PMCBLOB1` 分块双校验容器与 OS `flock` 护航**：`rust/pm-cache/src/blob.rs` 采用定界分块流式格式（流式压缩器内存恒定 `<= 8 MiB`），跨进程读取在获取 30 秒 SQLite 租约的同时持有 OS 共享文件锁（`lock_shared`）；GC 驱逐前必须先置 `deleting` 状态并获取非阻塞排他 `flock`，若仍有慢速导出进程持锁读取则立即恢复 `active` 状态拒绝误删：

```text
+-----------------------+----------------------+----------------------+-----------------------------+
| 68B Fixed Header      | 32B Manifest SHA-256 | Manifest (<= 1 MiB)  | Chunk Table (N * 40 Bytes)  |
| Magic "PMCBLOB1" v1   | + Logical SHA-256    | UTF-8 / Binary Meta  | raw_len + comp_len + sha256 |
+-----------------------+----------------------+----------------------+-----------------------------+
| Chunk 0..N-1 Payloads: Independent 4 MiB zstd Level-1 Blocks -> Atomic .tmp.<pid>.<seq> + rename  |
+---------------------------------------------------------------------------------------------------+
```

### 2.2 内容寻址结构化哈希（`structured_hash`）与权重热升级精准失效

在 `rust/pm-sdk/src/cache_hub.rs` 与 `rust/pm-sdk/src/structured_hash.rs` 中，缓存身份彻底摒弃了易受字段顺序与浮点文本精度影响的 JSON 字符串拼接，改用自定义 Serde `Serializer` 直接对内存类型结构做零分配哈希：

- **无歧义类型边界与浮点规范化**：`structured_hash` 与 4 路域分离 256 位摘要 `fast_digest_32` 对每个字段显式写入类型标签、定长字节计数及 IEEE-754 `to_bits()` 原始位（`Recipe` 哈希前先将局部曲线表归并为有序 `BTreeMap`）；跨进程持久化浮点摘要 `hash_canonical_f32_slice` 进一步拦截非有限值（`NaN/Inf`）并将 `-0.0` 统一映射为 `+0.0`。
- **源图 + 权重 + 契约三维寻址**：每个精修与分析键均融合了 `VerifiedSourceToken` 验证的源图内容 SHA-256、所有激活模型及 `.template.bin` 外部模板的强元数据指纹/SHA-256（Unix 热路径通过单次 `stat` 快照 `fast_strong_stamp` 实现零文件体 I/O 查验）以及 ROI/参数契约。任何单个模型权重热升级后，仅涉及该模型的下游阶段自动派生新键并精准重算，彻底杜绝陈旧缓存污染。

---

## 3. 5,000+ 张级胶片带极速看图与离线 AI 智能选片（`pm-culling-v1`）

### 3.1 4 线程 LIFO `ThumbPool`、双层纹理 LRU 与 `O(1)` 增量索引视图

1. **4 线程 LIFO 后进先出 `ThumbPool`（`rust/pm-desktop/src/filmstrip/tiles.rs`）**：
   - 全局缩略图池固定启动 4 个工作线程（`pm-thumb-0..3`），维护容量上限为 `64` 的双端队列。
   - 快速拖动 5,000 张胶片带时，新滑入视口的请求从队尾入队（`push_back`），一旦超出 `64` 上限立即从队头丢弃（`pop_front`）早已滑过屏幕的过期请求；工作线程唤醒后永远从**队尾逆序取任务（`pop_back`，LIFO）**，确保视口停靠瞬间优先解码当前屏幕中心画面。
2. **双水位 GPU 纹理 LRU 与 `±4 / ±15` 邻片后台预热**：
   - 桌面端 GPU 缩略图缓存以 `frame_clock` 追踪最近访问帧，驻留纹理超过 `1024` 张时批量按账龄排序裁剪至 `896` 张，避免万张图库耗尽显存并消除逐帧单张淘汰抖动。
   - 视口静止时自动预取活跃照片前后 `[+1, -1, +2, -2]` 缩略图；同时 `rust/pm-desktop/src/app/files.rs` 调度 `RawDecodeCoordinator`（`rust/engine/src/raw_decode_cache.rs`），在全局严格限流（`1` 个后台 RAW 解码槽、`1` 个后台 SHA-256 槽、`<= 2` 个压缩线程）下按 `±4` 近邻高优、`±15` 窗口次优预解码相邻 RAW。用户若点击正在后台预解码的照片，`SingleFlight` 即刻原地提权（`is_foreground_promoted`），零重复解码。
3. **`O(1)` 视口裁剪与增量筛选索引（`rust/pm-desktop/src/filmstrip.rs`、`rust/pm-desktop/src/filmstrip/index.rs`）**：
   - 水平胶片条与网格画廊仅按几何步长 `TILE_STEP` 实例化可见切片内的少量图块。
   - `View` 以 `(Filter, Sort, culling.revision, search_query)` 为缓存签名维护 `visible` 列表与 `positions` 反向定位表，结合 `O(1)` 编辑态探针 `is_photo_edited`，实现星级（1–5★）、颜色标记/入选淘汰旗标、已修编辑状态、AI 选片标签与文件名的毫秒级复合过滤。

### 3.2 离线 AI 智能选片引擎（`pm-culling-v1`）

`rust/pm-sdk/src/culling.rs` 与 `rust/pm-ai/src/culling.rs` 将商业连拍筛片构建为一套零显存侵占的高吞吐离线流水线：

- **纯 CPU 会话与机内嵌预览直提**：批处理调度器自动按 `clamp(logical_cpus / 3, 2, 4)` 启动独立 CPU ORT 会话（`0 MB` GPU 显存），RAW 文件直接调用 `LibRaw` 提取机内嵌 JPEG 预览并缩放至长边 `1280 px`，免除全图解拜耳开销。
- **四阶段质量感知与连拍聚类择优**：
  1. **人脸构图显著度与三维姿态回归**：`scrfd_2.5g_bnkps` 评估画面人脸面积占比与构图显著度（筛选面积不小于主脸 20%、框边 `>= 24 px` 的核心人物，最多 6 人），`pm_landmark_142` 输出 142 关键点、可见度与三维姿态欧拉角。
  2. **滚转归一化 EAR 闭眼检测与曝光异常评估**：在 8 点眼睑轮廓上沿内外眼角连线的法向量方向度量上下眼睑开合比（Roll-normalized EAR），剥离歪头角度影响，结合偏航角与远端眼可见度门控精准识别眨眼闭眼，并同步评估面部区域欠曝/过曝异常得分、微笑度与张嘴比例。
  3. **抗虚化误判的眼部 ROI 锐度**：优先在可见人眼 ROI 内计算尺度与对比度归一化的 Tenengrad + Laplacian 高频能量比，无人脸时方回退至中心主体分块，防止大光圈浅景深虚化背景拉低清晰人像的锐度评分。
  4. **时空连拍聚类（`cluster_and_rank_bursts`）**：融合 EXIF 毫秒级拍摄时间戳与感知指纹（64 位 `dHash` + 64 位 `aHash` + 96 维 2×2 象限空间 HSV 直方图余弦），通过锚点+末帧双门控聚类防传递漂移，同组内按“睁眼 >> 眼部锐度 >> 综合质量”严格择优标记 `Pick`（`is_group_best`），并以 `pm-culling-v1` 原子写盘持久化。

| 选片评估与聚类维度 | 核心判据参数 (`CullingConfig` 默认契约) | 物理意义与防误判工程设计 |
|---|---|---|
| **闭眼检测 (`ClosedEye`)** | 单眼 `EAR < 0.155` 或双眼均值 `< 0.185` | 法向量投影消除头部滚转；要求 `visibility >= 0.45`、`|yaw| <= 42°`（大侧脸远端眼要求 `>= 0.72`）。 |
| **对焦模糊 (`Blurry`)** | 眼部 / 中心主体 `focus_score < 45.0` | Tenengrad + Laplacian 对比度归一化，优先采样人眼 ROI，杜绝大光圈背景虚化被误判为失焦。 |
| **单图精选 (`Pick`)** | 未闭眼、未失焦且 `overall_score >= 70.0` | 综合对焦锐度、面部曝光合理度、睁眼裕度与微笑表情得分（`0..=100`）。 |
| **连拍聚类 (`group_id`)** | 时间差 `<= 8.0 s`、HSV 余弦 `>= 0.86`、汉明距离 `<= 18` | 兼容包围曝光与频闪灯亮度波动（当 `dHash <= 8` 且 `aHash <= 8` 时允许色度余弦放宽至 `0.65`）。 |

---

## 4. 崩溃安全的 `.pmn` v2 多图工程容器格式

`rust/pm-desktop/src/library/document.rs` 与 `rust/engine/src/project/mod.rs` 设计了集毫秒级检索、跨撤销栈去重与断电自愈于一体的 `.pmn`（`PMNATIVE` v2）单文件多图工程容器。

### 4.1 `PMNATIVE` v2 二进制结构与 `$pmBlob` 内容寻址大块去重

```text
+-------------------+-------------------+-----------------------+-----------------------------------+
| 0..8 (8 Bytes)    | 8..12 (u32 LE)    | 12..16 (u32 LE <=64K) | 16 .. 16+H (Uncompressed UTF-8)   |
| Magic: "PMNATIVE" | Version: 2        | Header Byte Len (H)   | JSON Header: { count, cover }     |
+-------------------+-------------------+-----------------------+-----------------------------------+
| 16+H .. EOF: zstd Level-3 Frame (include_checksum=true, Compressed <= 1 GiB, Decoded <= 4 GiB)    |
| CompactBody JSON: { current, meta, photos: [{ path, current, history }], blobs: { sha256: data } }|
+---------------------------------------------------------------------------------------------------+
```

- **免解压毫秒级索引头与轻量路径扫描**：工程首页列表扫描时仅调用 `header()` 读取前数百字节的未压缩 JSON `Header`，零解压开销即可毫秒级获取工程照片总数与封面路径；需要提取照片路径清单时，`source_paths()` 也仅流式投影 `photos[].path`，跳过庞大历史快照、蒙版与 `$pmBlob` 块的水合开销。
- **`$pmBlob` 跨历史内容寻址去重**：液化网格、手绘蒙版与修复笔触序列化后常达数十 KB 乃至数 MB。`dedup_tool_state` 在保存时扫描每张照片的当前快照与 `PhotoHistory` 全部撤销步骤，凡长度 `>= 4096` 字节的工具载荷均计算 SHA-256 十六进制键存入顶层有序字典 `blobs`，原位替换为 `{"$pmBlob": "<sha256>"}`。即便用户连续调整 50 步影调参数，未变动的重型网格与笔触在整份工程中也仅存储唯一一份物理副本。
- **双级故障隔离与智能目录重关联**：打开工程执行 `hydrate_tool_state` 与参数校验时，若单张照片历史栈异常则仅重置该图撤销游标而完整保留当前修图效果（Tier 1）；若单图记录严重损坏则仅隔离重置该张照片（Tier 2），绝不牵连整套数千张工程锁死。外接硬盘迁移盘符后，`relink_folder` 按最长唯一路径后缀自动重关联原片并同步迁移 `meta` 中的星级与选片记录。

### 4.2 双 `fsync` 原子写入协议与 `.autosave` 崩溃自愈机制

在 `rust/pm-desktop/src/library/document.rs` 与 `rust/pm-desktop/src/app/files.rs` 中，持久化层严格兑现“断电不丢稿、外部修改不误覆”：

```mermaid
flowchart LR
    Edit["修图参数 / 蒙版 / 笔触变更"] -->|"静置 10s 或持续标脏 45s"| AutoTmp["NamedTempFile 流式编码 (.autosave)"]
    AutoTmp -->|"generation 栅栏校验 + sync_all"| Sidecar["原子替换 {project}.pmn.autosave"]
    Edit -->|"Ctrl+S (手势进行中自动排队)"| Check["FileStamp 校验原工程未在外部被改"]
    Check --> MainTmp["同目录 NamedTempFile ($pmBlob 去重 + zstd)"]
    MainTmp -->|"文件 sync_all + 原子 rename + 目录 sync_all"| Commit["更新主 .pmn 并清理 .autosave"]
    Sidecar -->|"异常断电后重启 Document::open"| Recover["比对时间戳与头部完整性 -> 无损自愈恢复"]
```

- **原子替换保存**：正式保存前先以 `FileStamp` 校验磁盘原工程未被外部篡改，随后在目标同目录创建 `NamedTempFile` 流式编码，依次完成文件 `sync_all()`、权限同步、原子 `persist`（`rename`）与父目录 `sync_all()`，成功后自动移除伴生备份；若保存触发时用户正处于画笔或蒙版拖拽手势中，请求经 `PENDING_SAVE_KEY` 排队并在手势收尾瞬间自动落盘。
- **双阈值防抖 `.autosave` 与致命异常逃生**：编辑静置满 `10 秒`（`AUTOSAVE_IDLE`）或持续编辑满 `45 秒`（`AUTOSAVE_MAX_WAIT`）时，后台线程凭单调递增 `generation` 栅栏原子写出 `<project>.pmn.autosave`（不污染主文件 `FileStamp`）；若遇窗口交换链崩溃等致命错误，退出前即时触发 `emergency_autosave()` 紧急刷盘。重启重开时自动探测较新的合法 `.autosave` 无损恢复进度，并保持“未正式保存”脏标记供用户核验后按 `Ctrl+S` 确认提交或放弃回退。

---

## 5. 核心工程权衡总结

| 架构决策维度 | 采纳的工程方案 | 放弃的备选方案 | 核心收益与代价权衡 |
|---|---|---|---|
| **GPU 显存并发治理** | 物理 UUID 统一账本 `GlobalGpuBudgetCoordinator` + `1.25x + 256 MiB` 预留 + 按需退回 CPU / 导出动态缩瓦片 | 放任 `wgpu` 与 ORT 各自独立争抢显存，发生 OOM 后报错中断 | 以极小的账本追踪与 NVML 探测开销，换取 6 GB 显卡同跑 60+ AI 模型与 4K/5K 渲染零崩溃的确定性保障。 |
| **持久化磁盘缓存配额** | `48 GiB` 九分区**严格非借用**配额 + `PMCBLOB1` 4 MiB 分块双 SHA-256 + OS `flock` | 全局单一 LRU 大池共享淘汰，或无校验裸二进制直写 | 单一分区空闲配额虽不外借，但从根源上保证了万张缩略图狂滚绝不挤出高算力成本的 AI 掩码与 RAW 解码缓存。 |
| **缓存身份与热失效** | Serde 类型化零分配 `structured_hash` + 源图 SHA-256 + 权重 `FileStamp` 联合寻址 | JSON 序列化字符串哈希或仅按文件路径 + 修改时间做弱键 | 消除了浮点文本格式化歧义与路径移动失效问题，模型权重热升级时实现单阶段精准失效、零陈旧污染。 |
| **5K 胶片带与批量选片** | 4 线程 **LIFO** 有界队列（容量 64）+ 纯 CPU `1280 px` 内嵌预览离线 AI 选片 | FIFO 先进先出队列排队解码全图 + 占用 GPU 跑选片模型 | 快速滚动时果断丢弃中间滑过帧以换取当前视口瞬时成像；CPU 选片虽略增单图几毫秒耗时，但保持前台 GPU 精修零掉帧。 |
| **多图工程持久化容器** | `PMNATIVE` v2 未压缩 JSON 索引头 + `zstd` 主体 + `>= 4 KiB` `$pmBlob` 跨历史内容寻址去重 | SQLite 多表散落工程目录，或整包无头部纯压缩 JSON | 单文件便携易备份，首页免解压毫秒级读封面，且在保留数十步重度蒙版/液化撤销栈时维持极小工程体积。 |

---

## 6. 兄弟章节导航

- [系统总体架构：8 Crate 单向分层与数据流总览 (architecture.md)](architecture.md)
- [场景线性 GPU 渲染计算图、直通显示与受限显存分块导出 (gpu-rendering-and-export.md)](gpu-rendering-and-export.md)
- [L1/L2/L3 人像精修引擎、多模型编排与高频肤质保留 (portrait-retouch-engine.md)](portrait-retouch-engine.md)
