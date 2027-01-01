# 资源预算、缓存、选片与工程恢复

[SDK 缓存中心](../../rust/pm-sdk/src/cache_hub.rs)协调来源、分析材料和显示结果的复用。设备资源、宿主内存、临时文件和持久化缓存分别计费。桌面工程及自动备份是用户编辑记录，不能作为可再生缓存清理。

## GPU 资源和调度

[设备合同](../../rust/pm-render-contract/src/gpu_budget.rs)通过 `PhysicalDeviceKey` 标识物理设备。可用时使用原生设备标识或 GPU UUID，也可使用 PCI、索引和适配器信息。[设备探测](../../rust/pm-sdk/src/runtime/gpu_budget/nvml.rs)在账本锁外获取可用容量，不可靠的样本按未知处理。原生 Metal 或 LUID 标识不能直接当作 CUDA UUID。

### 分配、调度与驻留

| 责任 | 源码入口 | 规则 |
|---|---|---|
| 设备内存分配 | [协调器](../../rust/pm-sdk/src/runtime/gpu_budget.rs)、[账本](../../rust/pm-sdk/src/runtime/gpu_budget/ledger.rs) | 统计 WGPU 活动与空闲资源、ORT 常驻会话、工作区、传输、管线构建及其他所有者的占用。模型处于加载、就绪、运行或回收中时都要计费。 |
| 同时在途的工作 | [工作调度](../../rust/pm-sdk/src/runtime/work_admission.rs) | 区分交互、定稿、导出、后台准备和推测预热。调度许可控制同时在途的任务，实际分配仍需申请预算。 |
| 精修会话与照片保留 | [VramBudgetStrategy](../../rust/pm-sdk/src/runtime/vram_policy.rs) | 低、标准、高三种策略决定精修会话上限、切图保留数和照片 L2 暂存数量。CPU 会话另有限额。 |
| 纹理与缓冲 | [TexturePool](../../rust/pm-gpu-engine/src/texture_pool.rs) | 交互池在空闲缓存超过 384 MiB 时回收。显式 `TexturePool::new(limit)` 限制总计费量。分块任务还有独立的工作集检查。 |

设备准入先看新增需求是否超过应用额度，能取得物理样本时还要求剩余容量覆盖安全余量、未兑现的预留和本次物理增长。已验证的工作区峰值按 `peak + ceil(peak / 4) + 256 MiB` 计算预留，常驻量和传输另算。账本记录的预留和驱动测得的物理峰值需要分别报告。

设备总容量对应的默认分档如下，显式预算和会话数配置可以改变实际额度。表中的数值是[准入配置](../../rust/pm-render-contract/src/gpu_budget.rs)，不能推断某张显卡上的成片速度或成功率。

| 设备总容量 | 应用额度 | 常规物理空闲下限 | 全局会话上限 |
|---|---:|---:|---:|
| 未知或为零 | 3584 MiB | 2048 MiB | 3 |
| 大于零且不足 11 GiB | 不足 5 GiB 时 3072 MiB，5 至不足 8 GiB 时 3584 MiB，其余 4096 MiB | 512 MiB | 4 |
| 11 至不足 15 GiB | 4608 MiB | 768 MiB | 5 |
| 15 至不足 19 GiB | 5120 MiB | 768 MiB | 5 |
| 19 至不足 23 GiB | 5632 MiB | 768 MiB | 6 |
| 23 GiB 及以上 | 6144 MiB | 1024 MiB | 6 |

可重试的预留失败会触发回收。账本复制回收函数后释放锁，有进展才继续，最多 16 轮。活动导出中无法转到 CPU 的工作在满足物理余量条件时可再尝试较低的空闲下限。可退到 CPU 的模型保留常规下限。[文件导出](../../rust/pm-sdk/src/bounded_export.rs)还可按资源压力减少分块边长。达到最小块仍失败时应查看 `LowVramExhaustion` 中的设备、空闲量、待兑现字节、尝试的块尺寸和底层错误。

### 推理提供器

[SDK 配置](../../rust/pm-sdk/src/config.rs)的 CPU 和 Auto 控制推理设备。显式 CPU 或 `PM_AI_CPU=1` 只安排 CPU。[候选顺序](../../rust/pm-sdk/src/runtime/execution_chain.rs)在 macOS 上包含 CoreML，在其他平台按实际可见性与设备匹配条件安排 CUDA，Windows 还可尝试 DirectML，最后包含 CPU。实际使用的提供器要从具体任务的运行记录确认。渲染后端保持 WGPU。

[ORT 优化图](../../rust/pm-ai/src/retouch_endpoint/optimized/storage.rs)按预设、模型及外部权重、推理提供器、CUDA 设备、渲染设备、ORT 版本及动态库文件身份构造键。替换模型、外部数据或运行库后应重新核对相应材料。磁盘上的优化图可以跨照片复用，内存中的加载会话仍占设备或宿主资源。

## 持久化缓存和主机内存

[配额定义](../../rust/pm-cache/src/quota.rs)将持久化缓存划分为九个互不借用的分区，额度合计 48 GiB。下表列出分区标识与逻辑子目录。独立组件还可按调用方配置选择自己的缓存根目录。

| 分区 | 子目录 | 配额 | 主要内容 |
|---|---|---:|---|
| `RawFixedDecode` | `raw-decode` | 16 GiB | 固定解码结果和 CFA 马赛克 |
| `RequestCache` | `retouch-results` | 16 GiB | 可持久化的定稿预览精修差分 |
| `BaseCache` | `ai/analysis` | 6 GiB | 人物、关键点、语义和形变分析 |
| `StagingReserve` | `staging` | 3 GiB | 写入前的暂存预留 |
| `OrtOptimizedGraph` | `ai/optimized-retouch` | 2 GiB | ORT 优化图 |
| `OriginalPyramidAndThumbs` | `original-pyramid` | 2 GiB | 原图多尺度预览和缩略图 |
| `EffectPyramidAndSnapshots` | `effect-pyramid` | 2 GiB | 已渲染的显示预览 |
| `WgpuPipelineCache` | `gpu` | 512 MiB | 按设备、驱动和着色器布局区分的编译结果 |
| `IndexAndControl` | `index` | 512 MiB | SQLite 索引及发布控制 |

主机侧 `RamLruBudgets` 将精修暂存额度定为 `min(1 GiB, RAM / 32)`，解码和语义缓存各为 `min(512 MiB, RAM / 64)`，待压缩数据上限为 128 MiB。进程级 `SpoolBudget` 默认上限 24 GiB。目标卷的缓存预留还要满足写入后的空闲空间下限，按卷容量的 5% 计算并限制在 8 至 64 GiB。

[缓存容器](../../rust/pm-cache/src/blob.rs)使用 `PMCBLOB1` 标识，默认按 4 MiB 分块，以 zstd 等级 1 独立压缩。清单上限 1 MiB，读取时核验清单、分块和完整负载的摘要。[缓存存储](../../rust/pm-cache/src/store.rs)在发布锁之外编码，发布前重查配额，在锁内完成文件发布并更新 SQLite 索引。

读者持有数据库租约和打开文件的共享锁。淘汰只在目标分区内选择可清理记录，跳过硬固定和有效租约，优先淘汰无批次或工程保留的冷条目。删除前还要取得排他文件锁，防止慢读者在数据库租约过期后丢失文件。没有合适候选时返回配额受阻。

### 哪些结果可以复用

| 缓存对象 | 查找与失效条件 |
|---|---|
| [固定 RAW 解码](../../rust/engine/src/raw_decode_cache.rs) | 绑定源图身份、固定解码参数和数据布局。原图金字塔分级按目标边长生成。前台打开与后台预解码通过 [SingleFlight](../../rust/pm-cache/src/single_flight.rs) 合并同键的在途任务。 |
| [基础分析](../../rust/pm-ai/src/analysis_cache.rs) | 核验源内容、[所需模型集与范围](../../rust/pm-ai/src/analysis_cache/identity.rs)和分析修订，再按消费方要求检查关键点、脸部蒙版、局部语义、面部流场及身体材料。一次成功的无人分析可以包含空蒙版，要求有效覆盖的工具还需单独判断。 |
| [精修请求](../../rust/pm-sdk/src/retouch/request_cache.rs) | 只有 `ExactSettledPreview` 且路由允许的稀疏区域差分可以读写持久化请求缓存。交互近似与完整导出不使用该分区保存中间结果。缓存损坏或写入失败可以按未命中处理，取消仍须向上传递。 |
| [效果金字塔](../../rust/pm-sdk/src/retouch/effect_pyramid.rs) | 绑定源摘要、最终配方、分析、目标代次、渲染依赖和实现指纹。存在附加状态、非零自定义蒙版摘要或活动 AI 降噪时跳过。256、512、1024、2048 像素的 RGBA8 结果只供显示，不能送回分析、精修或 L3 调色。 |
| [GPU 纹理](../../rust/pm-gpu-engine/src/render/retouch/atlas_cache.rs) | 基准画面和合成图按尺寸及标识或原始字节复用。GPU 是否仍持有输入与 SDK 是否拥有精确阶段结果分别检查，见[精修复用说明](gpu-rendering-and-export.md)。 |

[精修请求键](../../rust/pm-sdk/src/retouch/request_cache/identity.rs)同时包含解码基座、分析组件、阶段需要的形变、有效蒙版、模型及外部权重、执行合同、上游身份和区域清单。DCP、镜头修正、选中人物、角色、护妆、胡须保护和修复记录也会影响对应子键。仅用照片路径、人物序号或当前滑块值无法验证复用。

例如只改变曝光时，检查当前 L1 投影和阶段依赖是否相同，再决定能否复用 L2。换人、裁切或调整形变时，还需核对区域与蒙版。换模型时检查[生产所需的文件集合](../../rust/pm-sdk/src/cache_hub/model_digest.rs)及有序上游摘要。处理规则变化后依赖对应实现指纹的旧条目应失效，文件容器能否读取由[处理版本说明](processing-versions.md)单独解释。

## 胶片带与选片

[缩略图工作池](../../rust/pm-desktop/src/filmstrip/tiles.rs)使用 4 个解码线程，队列最多保留 64 个请求。优先取最近加入的任务，队满时移除最早请求，并在执行前检查代次。内存中的缩略图条目超过 1024 时按最近使用时间回收到 896。[视图索引](../../rust/pm-desktop/src/filmstrip/index.rs)按筛选、排序、选片修订、搜索词和 RAW/JPEG 叠放设置复用可见列表。索引失效时要重新遍历照片。

[后台准备](../../rust/pm-sdk/src/cache_hub/preparation.rs)在活动照片前后各 15 张内安排 RAW 预解码，优先处理前后各 4 张。前台请求可以提升同一任务的优先级。取消单个订阅时还要考虑其他等待者、后台固定和导出使用者。

[SDK 批量选片](../../rust/pm-sdk/src/culling.rs)先查单图结果缓存，缓存键包含配置、预览边长、路径、文件长度和修改时间。未命中项交给 CPU 会话处理。默认预览长边 1280 像素，RAW 读取内嵌预览，光栅图按方向信息校正。单图结果按原输入顺序返回，成功项一起参与连拍分组，失败和取消单独记录。

[选片算法](../../rust/pm-ai/src/culling.rs)根据主要人脸、眼部可见度和偏航角判断是否可以评估闭眼。眼睑距离沿眼角连线的法线方向测量，减小头部倾斜的影响。清晰度优先使用眼部区域，其次使用相机对焦框，最后评估中央主体。连拍分组综合拍摄时间、颜色直方图和结构指纹。[桌面选片视图](../../rust/pm-desktop/src/filmstrip/culling.rs)据此筛选、排序和折叠组别。

## `.pmn` 工程保存和恢复

[桌面工程](../../rust/pm-desktop/src/library/document.rs)使用逻辑版本 **3**。新建、正式保存和自动备份统一写入 **PMNATIVE 容器 4**，命名快照的增删不会切换写入格式。主文件扩展名为 `.pmn`。读取器接受容器号 1 至 4，读取后按当前编辑语义处理。容器号与算法选择相互独立。

| 文件 | 读写用途 |
|---|---|
| `项目名.pmn` | 正式工程。成功保存后以容器 4 替换。 |
| `项目名.pmn.autosave.v4` | 当前唯一新写入的自动备份。 |
| `项目名.pmn.autosave.v3`、`项目名.pmn.autosave` | 旧备份仅用于发现与恢复。新备份发布成功后可清理，正式保存、工程重命名或删除也会处理这些路径。 |

### 布局和落盘

[工程写入器](../../rust/pm-desktop/src/library/document/encoding.rs)先写 8 字节 `PMNATIVE`、4 字节小端容器号和 4 字节小端索引头长度。未压缩 JSON 索引头最多 64 KiB，含照片数和封面，存在命名快照时另记总数。工程库扫描可以只读摘要，查询多图工程的来源时只提取照片路径。

正文用 zstd 等级 3 压缩并带帧校验和。整个文件的写入上限为 1 GiB，展开正文的读写上限为 4 GiB。每张照片保存当前编辑、历史步骤、历史游标和可选命名快照。工具状态中长度至少 4096 字节的字符串按 SHA-256 去重，通过 `$pmBlob` 在各记录间共享。读取器会校验共享块摘要。

[桌面文件任务](../../rust/pm-desktop/src/app/files.rs)将笔触或拖动中的保存请求排队。正式保存正在进行时，保留最近一次明确请求的文档副本。写入器使用同目录临时文件，完成后同步文件内容。正式保存复核主文件标识和写权限，替换成功后更新文件标识和代次，再清理三种备份路径。此时若清理失败，会单独报告工程已保存而备份清理失败。

存在未保存编辑时，静置 10 秒或持续修改 45 秒会触发备份调度。正在进行的工具操作、拖动、悬停预览、离开工程或其他保存任务均可推迟执行。[备份发布](../../rust/pm-desktop/src/library/document/autosave.rs)先检查主文件身份和任务代次。过期任务不发布。新备份落盘后才移除旧格式备份。

### 重开和保护

1. `Document::open` 只考虑修改时间不早于主文件的非空普通备份文件。按修改时间从新到旧尝试完整解码，时间相同按 `.autosave.v4`、`.autosave.v3`、`.autosave` 排序。都无法解码时再读主文件。
2. 选中备份后仍检查主文件签名和容器号。单份有效备份完整恢复时可以正式保存。已有候选解码失败、仍有其他合格备份、主文件前缀无法确认或记录未完整恢复时，会提示并进入写入保护。主文件和候选备份均不可读则打开失败。
3. [记录恢复](../../rust/pm-desktop/src/library/document/recovery.rs)分别处理当前编辑、历史步骤和命名快照。当前编辑无法读取时只尝试原游标指向的有效步骤，缺失时显示照片初始状态。无法解释的活动蒙版保留原始数据，由严格的预览和导出检查报告错误。[历史游标](../../rust/engine/src/history.rs)可以在保留当前编辑时单独修复。
4. 不完整恢复会阻止正式保存和自动备份，关闭时放弃编辑也保留已有备份。缺失原片可通过工程的 `relink_folder` 按目录后缀和唯一匹配重新关联，评分及旗标随路径迁移。

另见[系统架构和任务取消](architecture.md)、[GPU 渲染与导出](gpu-rendering-and-export.md)和[公开文档索引](../README.md)。
