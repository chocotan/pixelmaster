# 执行材料与专业资源 owner 合同

`pm-sdk::execution::CacheManager` 是请求材料的统一访问协调者。Host 数组、GPU graph 节点和磁盘 blob 使用各自的类型化 lease；它们不互相冒充，也不创建第二份 GPU LRU 或磁盘存储。

CacheManager 的新 Host 材料与 retouch 材料 tag 统一调用 `artifact::next_artifact_id()` 分配实例身份，不允许各自从 1 开始使用不同计数器。内容 key 与本次实例 ID 仍是不同身份。

## 生产接线与表示

| 表示 | 实际 owner | Manager 入口 | 生产调用 |
|---|---|---|---|
| Host | `CacheManager` 的不可变材料及 single-flight | `acquire<T>` | Source、Analysis、Mask、原始模型输出阶段 |
| GPU graph node | `pm-gpu-engine::graph::cache::NodeHashCache` 与原 `TexturePool` | `acquire_gpu` / 注册的 `NodeCacheCoordinator` | Session 建立 renderer 时注册同一 `materials.cache`；graph 的真实 `get` 委托该 coordinator |
| Disk | 既有 `pm_cache::CacheStore` | `acquire_disk` | retouch 的 sparse ROI delta、preview/comparison tiled endpoint、region tiled block 恢复 |

`acquire<T>` 返回 Host 材料，因此向该入口索取 GPU/Disk 仍是类型不匹配的 unsupported；使用专业表示的类型化入口才能得到真实 GPU 或 reader lease。没有自动上传、读回或以 Host 材料伪造 GPU 命中的行为。缺少节点或所需表示不匹配返回真实 miss。尚无注册转换的格式明确不支持。

GPU 表示包含 owner 的实际 device 实例标识、device generation、纹理格式和 fidelity。`NodeKey` 保留原 graph 的 node/upstream/parameters/sidecars、canvas、origin、extent 和 mip。device 重新绑定或显式失效后旧表示不可再次获取。`GraphNative` 只证明该 graph 节点的原生算术材料，不证明整帧 Exact、不提升 Feedback，也不改变已有 F16/F32 算术或支持域。

磁盘请求绑定 blob key、完整 manifest、发布 epoch、logical-size 上限和 Exact 质量。retouch key 继续包含真实 source/model/external weights、execution/provider、上游、ROI、mask 与 quality 身份。InteractiveApprox 与 NativeExport 不读写 requestCache。

## Lease、取消与关闭

- GPU lease 固定主纹理和全部辅助纹理。淘汰只回收没有外部或 fence pin 的分配；仍被使用的分配从原 pool 的现有计费移交给不可变 owner，最后一个 lease 释放时才结清，不提前 recycle、overwrite 或 destroy。
- graph 记录消费者 pin，在实际提交之后或 encoder 已放弃之后交给原 queue 的完成回调。外部消费者提交后调用 lease 的 `retain_until_completed()`，该方法使用 lease 自己的实际 queue，不能换用另一个设备的 queue。
- owner Drop 完成已注册 queue 回调后再释放 device/queue。取消请求不等于取消已提交的 GPU 工作，也不能提前释放该工作的分配。
- `CacheManager::close()` 停止接受新工作，通知在途生产，移除缓存保留引用；既有 Host/GPU/Disk lease 的有效拥有权和计费不因此消失。Session 关闭 renderer 与材料服务时执行该规则。
- Disk lease 持有原 `LeaseGuard` 的 SQLite reader 记录和 OS shared flock，直到 typed restore/验证完成或消费者显式结束磁盘表示。恢复成为独立 Host 值后可以释放 reader lease。失败、取消、close 和 unwind 都经 RAII 释放。

## 磁盘校验与写入边界

读取绑定同一 publication 的索引、inode、content SHA 和 epoch，并校验原 PMCBLOB1 header、manifest、chunk/full SHA 与尺寸。完整 blob 即使内部 SHA 自洽，也不能绕过索引中的实际 publication SHA。typed decode 或其 shape/ROI 校验失败不会记录 hit；取消不能被吞成普通 miss。

写入继续由既有 retouch persistence worker 和 CacheStore 完成，保持有界队列、进程共享的 **128 MiB pending compression RAM cap**、原分区配额、**5% volume free floor**、发布前再次空间/取消检查、manifest/blob 原子发布及跨进程 reader/GC 排斥。这里没有第二个 writer、不同配额或替代格式。

## 阶段合同与实际查找记录

注册阶段的 `contract` 声明材料依赖、消费类型与产出类型；`materials.inputs` / `materials.outputs` 记录本次实际绑定的材料 descriptor 和实例 identity。`materials.lookups` 仅在真实查找点产生：`request` 保留实际 `ArtifactRequest` 或专业 owner 的原生 key，`access` 记录该次访问结果，`output` 绑定实际取得的材料。失败的绑定不声称命中；identity、unsupported 或未启用缓存的分支不构造替代 lookup key。

同一 base-cache key 命中复用同一帧材料 identity；长度或尺寸不符合合同的条目重新计算。foundation 对已有分析材料的类型化视图保留原 identity，不能将这种借用记作另一轮缓存命中。请求版本用于交付排序，内容 key 用于复用，artifact ID 标识材料实例，三者不互相替代。

Retouch 的模型 scope 复用实际启用阶段的判定，并按共享 preset 去重；未启用模型文件的存在、内容变化或读取失败不改变该 scope。启用模型的真实文件／外部依赖变化进入实际 key。阶段命中、输入身份和输出绑定均可从统一 `StageDiagnostic` 检查，无需从状态文本猜测命中。

## 计账与观测

`media_snapshot()` 分开报告 Host resident bytes、原 GPU pool 的实际 resident bytes、原 store 各分区的实际 active bytes，以及 GPU/Disk 的真实访问结果。GPU 使用原 budget 的弱 ledger，按物理 pool ledger 身份去重；Disk 使用原 store 的弱引用，按 root 去重。观测本身不保留像素或资源 owner。

GPU bytes 已包含在既有 GPU budget coordinator 的 pool footprint 中，**不得再加一次 reservation**。不同介质的字节不能相加后冒充一个 RAM 或 VRAM 数字。Host 的 `Borrowed` 仍表示外部工作材料，既不等于 retained hit，也不重复计费。

CPU owner 测试验证协议与计账，不证明真机 GPU 数值、吞吐或设备故障恢复。GPU lease/fence 的真机检查必须显式选择设备；它不放宽原有数值、配额、覆盖及支持域门槛。
