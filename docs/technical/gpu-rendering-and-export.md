# GPU 计算图、精修复用与分块导出

[SDK 会话](../../rust/pm-sdk/src/session/lifecycle.rs)准备配方和输入材料，[WGPU 后端](../../rust/engine/src/backend/wgpu_adapter.rs)把具名字段打包给进程内的 [CorePipeline](../../rust/pm-gpu-engine/src/core/execute.rs)。预览、区域读取和导出共用处理语义，输出目的决定工作精度、采样窗口和提交方式。有关旧工程读取与当前处理规则，见[处理版本说明](processing-versions.md)。

## 计算图和坐标

下表按核心管线的执行顺序说明依赖。未启用的阶段可以直接沿用上游结果。SDK 还可在核心管线之外组合模型精修、叠加效果和手工工具。

| 顺序 | 主要入口 | 输入与输出 |
|---|---|---|
| S0 源图 | [源图金字塔](../../rust/pm-gpu-engine/src/passes/s0_source_pyramid.rs) | 根据请求选择源图层级，保留原始尺寸、编码和来源身份。 |
| S1 几何 | [几何阶段](../../rust/pm-gpu-engine/src/core/geometry.rs) | 处理裁剪、镜头校正和形变。输出场景图及 RGBA32F 采样场，RG 保存归一化原图像素中心。 |
| 已接受的修复 | [补丁合成](../../rust/pm-gpu-engine/src/auxiliary/repair/composition.rs) | 用 S1 坐标读取原图空间补丁。插值编码像素后再转到线性光，保留场景 alpha，另行记录覆盖。 |
| S2 降噪与去雾 | [降噪和去雾](../../rust/pm-gpu-engine/src/passes/s2_denoise_dehaze.rs) | 消费经过修复的场景图、细节引导和启用的局部控制。 |
| 可选精修 | [精修衔接](../../rust/pm-gpu-engine/src/core/execute/retouch_bridge.rs) | 当调用方提供相应操作时，在 S3 前处理精修差分与纹理保留。SDK 也可独立执行 L2 合成。 |
| S3 人像 | [组合计划](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/stages.rs) | 使用原始参考层、保护蒙版、修复占用和当前工作字节，输出人像处理后的线性图。 |
| S4 肤色 | [肤色节点](../../rust/pm-gpu-engine/src/passes/skin_tone/README.md) | 按选人蒙版、全图或逐人物统计执行通透度、肤色 LUT 和面部亮度。 |
| 重打光 | [重打光节点](../../rust/pm-gpu-engine/src/passes/portrait_relight.rs) | 在 S4 与 S5 之间使用深度、法线、材质及 S1 坐标处理线性光。 |
| S5 影调 | [影调与局部控制](../../rust/pm-gpu-engine/src/core/tone.rs) | 应用曝光、影调和局部调整。HDR 路径分开传递显示 RGB 和高光余量。 |
| S6 妆容 | [显示域和资源](../../rust/pm-gpu-engine/src/passes/beauty_makeup/README.md) | 按人物和语义处理牙齿、眼部、妆容与轮廓。HDR 显示输入保持 F32。 |
| 局部专业调色 | [局部专业调色](../../rust/pm-gpu-engine/src/passes/local_pro_grading.rs) | 核心管线有对应材料时在 S6 之后执行。 |
| S7 输出 | [色彩尾段](../../rust/pm-gpu-engine/src/passes/s7_color_finish.rs) | 根据输出合同完成色彩处理，写入目标纹理或回读 SDR 字节、HDR 浮点像素。 |

### S3 的参考层和工作图

[全图组合](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/pass.rs)与[有界人像流](../../rust/pm-gpu-engine/src/export/portrait_stream/README.md)读取同一份阶段计划。需要参考层时，先从本轮 S3 输入构建 Fine、Coarse、Regional 和 Wide。后续处理会更新工作图，保留原始参考层供校正、平滑和主色统计使用。

1. 进入字节域时，使用采样场和修复占用生成面部、身体、眼袋及未修复面部四个权重。瑕疵校正使用未修复面部权重，眼袋处理独立读取面部和眼袋权重。
2. 校正后处理平滑与中性灰。去油光和面部、身体统一肤色共用一次浮点计算，再写回字节，避免在二者之间增加舍入。
3. [后续调度](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/late.rs)先保湿，再做高低频分离。保湿金字塔从进入该步骤前的工作图构建。[高低频处理](../../rust/pm-gpu-engine/src/passes/portrait_beauty/hlf.md)读取保湿后的字节，按相应区域处理缩放、分解、直方图与均值恢复。
4. 叠加已解析的肤质材料。退出 S3 时恢复一次原始高光余量和直通 alpha。字节附件中的编辑标记只供阶段内部使用。

### 蒙版保护的位置

画布像素与原图像素之间存在裁剪、旋转、镜头和形变映射。原图空间的语义与蒙版按 `source_index = uv * full_extent - 0.5` 定位。分块读取先在全局坐标下确定采样点，再减去窗口原点。直接用分块内 UV 查原图蒙版，会让同一人物在不同窗口里得到不同的覆盖。

| 场景 | 应核查的数据与边界 |
|---|---|
| 瘦脸时发丝跟着移动 | 从[形变构建与发布](../../rust/pm-sdk/src/masks/warp.rs)追到[下颌保护](../../rust/pm-ai/src/warp/dense/semantic/jaw.rs)与[位移采样](../../rust/pm-ai/src/warp/uv_mesh/field/lift.rs)。分别检查目标点的可动范围、反向采样路径中点与终点的保护权重，再检查[形变松弛](../../rust/pm-ai/src/warp/dense/execute/constraints.rs)是否保留固定点。后续肤色蒙版无法修复已经改变的采样位置。 |
| 局部精修的差分越过目标区域 | [语义边缘保护](../../rust/pm-sdk/src/retouch/guards/edges.rs)在人物槽与 ROI 对齐后，分别扩展目标和排除蒙版，再对差分乘以 `目标覆盖 × (1 − 排除覆盖)`。[器官保护](../../rust/pm-sdk/src/retouch/guards/anatomy.rs)提供眼睑、睫毛等关键点约束。核对具体算子是否调用了所需保护。 |
| 磨皮侵入五官、衣服或相邻人物 | [面部高低频蒙版](../../rust/pm-sdk/src/masks/hlf.rs)与[身体蒙版](../../rust/pm-sdk/src/masks/body_hlf.rs)各自处理头发、器官、衣物及人物归属。按源图、选人、裁剪、区域和材料修订验证投影。 |
| 分块导出和预览边界不同 | [产品渲染器](../../rust/pm-gpu-engine/src/export/product_renderer/product_job.rs)只在 S3 人像蒙版读取器上应用额外脸部排除。S4 统计和 S6 选人继续使用原来的面部蒙版。排查时分别查看三者的输入。 |

护发验收要在同图、同裁剪、同选人和相同下游设置下，比较瘦脸关闭与开启时的发丝区域、下颌移动和邻人轮廓。仅凭控制参数非零、生成了蒙版或生成了位移场，无法判定最终图像通过。

## L1、L2 和 L3 的复用

[精修请求计划](../../rust/pm-sdk/src/retouch/render/plan.rs)按视图、阶段和输入材料选择计算范围。这里的 L1、L2、L3 描述同一画面的三种状态，和上面的 S1、S2、S3 处理阶段分别编号。

| 状态 | 内容 | 复用条件 |
|---|---|---|
| L1 | 供精修使用的基准画面 | [材料身份](../../rust/pm-sdk/src/retouch/render/identity.rs)、区域、角色、基准参数、DCP 与镜头输入匹配。蒙版还需核对当前人物和裁切。 |
| L2 | 基于 L1 的精修结果 | 活跃阶段的上游依赖和区域覆盖有效。已合成画面还要匹配强度、子参数、纹理保留和像素长度。 |
| L3 | 同一基准上的当前调色画面 | 调色变化时重新渲染，符合条件的 L1 和 L2 可以继续复用。 |

[直显入口](../../rust/pm-sdk/src/retouch/render/display.rs)要求窗口共享的渲染器、已解码源图、已完成分析、可用的 GPU 精修合成能力和可读写的 `Rgba8Unorm` 目标。它逐一核对活跃阶段为 `Exact`、上游一致且覆盖完整。L2 合成缓存未命中时，已具备的精确阶段可重新合成。交互目标允许小于基准尺寸，定稿目标必须与基准一致。HDR、活动手工工具、部分叠加效果和未准备好的材料会使该入口拒绝请求。

[GPU 输入缓存](../../rust/pm-gpu-engine/src/render/retouch/atlas_cache.rs)把 L1、L2 和上传的实时 L3 分开持有。带标识的输入按尺寸和缓冲区身份复用，未提供标识时核对尺寸和宿主字节。单个 RGBA8 输入最多尝试常驻 16 MiB，超限或预留失败时使用临时上传。调用方必须在替换像素后更新标识。[直接写纹理路径](../../rust/pm-gpu-engine/src/render/retouch/sequence.rs)在设备上生成实时 L3，复用已驻留的 L1、L2。若目标缩小，会另渲染目标尺寸的底图，再投影精修残差。

[返回像素的合成路径](../../rust/pm-sdk/src/retouch/render/compose.rs)也能通过 `transfer_l3_rgba8_for_display` 复用同一对 `base_id` 与 `composed_l2_id`。它接收宿主提供的实时 L3 字节，完成传递和可选缩放后回读 RGBA8。诊断零回读时应单独检查直写纹理是否成功，尤其是首次生成 L2 的请求。

[相对形变预览](../../rust/pm-sdk/src/retouch/render/interactive.rs)还检查模型代次、精修强度、非形变参数、镜头和蒙版身份。相对网格无法可靠重建时返回 `ExactRequired`，交由精确路径重新采样。

### 线性光传递

[TransferL3Pass](../../rust/pm-gpu-engine/src/passes/retouch_composite/transfer_l3.rs)检查 L1 和 L2 同尺寸，L3 及其偏移在基准范围内，输出与输入纹理分离。融合的 `encode_u8` 要求 F32 工作格式，输入和输出仍是 RGBA8。[着色器](../../rust/pm-gpu-engine/src/shaders/retouch_composite.wgsl)在非负线性光域逐通道计算。

```text
ratio = min((L3 + ε) / (L1 + ε), max_ratio)
output = (L2 + ε) × adjusted_ratio − ε
```

[共享常量](../../rust/pm-render-contract/src/gpu_abi.rs)定义 `ε = 0.004` 和 `max_ratio = 16`。L2 与 L1 相同时保留实时 L3，L3 与 L1 相同时使用 L2 的 RGB。输出沿用 L3 的 alpha。

启用邻域校正且两边至少 8 像素时，若精修的最大 sRGB 通道变化超过 0.025，才检查双环 16 个邻点。权重同时考虑邻点的精修改变量、邻点与中心的颜色距离、调色比率差。置信度不足时保留中心比率。调色接近黑白时，输出按通道跨度收敛到 Rec.709 亮度。线性输入另有高光余量处理。[CPU 实现](../../rust/pm-sdk/src/retouch/l3_transfer.rs)在快速交互模式可跳过邻域校正，核对结果时要记录所走路径和模式。

## 图缓存、设备和呈现

[NodeKey](../../rust/pm-gpu-engine/src/graph/node.rs)包含节点、上游指纹、参数、侧车修订及 ROI 的原点、尺寸、画布和 mip。[图缓存](../../rust/pm-gpu-engine/src/graph/cache.rs)还核对设备、代次、格式和结果类型。源金字塔最多保留 3 个条目，其他节点各最多 8 个。租约持有纹理及其现有计费，已提交的消费者通过 `retain_until_completed` 延长生命周期。

[批次提交](../../rust/pm-gpu-engine/src/core/execute/finish.rs)在成功后发布待写入条目。失败的批次不发布候选，低显存导出可直接释放中间纹理。[纹理池](../../rust/pm-gpu-engine/src/texture_pool.rs)对交互场景用 384 MiB 控制空闲缓存，显式有界池按调用方预算检查。两者还受设备纹理、绑定和缓冲区上限约束。

[管线缓存](../../rust/pm-gpu-engine/src/pipeline_cache.rs)保存设备相关的编译结果，前台与后台使用不同文件。88 字节头记录 `PMWGPUP1` 标识、格式版本、用途、设备与着色器布局摘要、负载长度和校验值。单份负载上限 128 MiB。检测到损坏时尝试隔离并从空缓存创建。它与上述按照片和参数复用的图像缓存独立。

[桌面直显](../../rust/pm-desktop/src/render/direct.rs)通过共享设备和队列提交。SDK [直显结果](../../rust/pm-sdk/src/runtime/display.rs)区分已提交、拒绝、取消和错误。材料不足、设备忙或 ROI 未驻留时可以交给预览线程。已提交可能只表示中间纹理写入，不能据此推断显示器已经呈现。

启用 `PM_DESKTOP_TRACE=1` 时，按以下顺序配对日志。

| 事件 | 含义和关联方式 |
|---|---|
| `[direct]` | [桌面预览](../../rust/pm-desktop/src/app/preview.rs)记录来源、编辑号和主机编码提交时间。 |
| `[display]` | [窗口](../../rust/pm-desktop/src/window.rs)用来源和编辑号关联窗口帧，记录帧序号、交换链获取、提交和呈现返回时间。 |
| `[gpu-done]` | 按窗口帧序号关联队列完成回调。该回调不能测量显示面板的实际发光时间。 |

性能报告应分别记录冷启动、预热后拖动和松手定稿，附设备、图片尺寸、有效帧数、未配对帧和耗时分布。图像验收另行检查实际像素和保护区域。

## 景深与重打光

[深度获取](../../rust/pm-sdk/src/overlays/lens_blur.rs)按源图摘要复用原始深度。允许异步的预览可先使用估计图，后台完成时核对照片代次。模型缺失或推理失败也可能使用估计图。取焦和缩小交付需要同步获取，评估时应记录深度来源。

- **景深虚化**先在源图上用人物蒙版加强前景。默认焦点可从首张脸框的深度中值估计，再将深度映射到输出画布。[虚化着色器](../../rust/pm-gpu-engine/src/shaders/lens_blur.wgsl)在弥散圆上作 24 点黄金角采样，按焦平面方向、邻点模糊半径和猫眼光圈调节权重。RGB 在线性光内累积，输出保留中心 alpha。SDK 提供 CPU 路径。
- **人像重打光**使用未经前景加强的深度，避免分割断层干扰法线。[SDK 材料准备](../../rust/pm-sdk/src/overlays/relight.rs)生成平滑深度、面部法线和材质蒙版。材质 RGBA 分别表示皮肤、头发、保护区和人物。[重打光着色器](../../rust/pm-gpu-engine/src/shaders/s45_portrait_relight.wgsl)通过 S1 坐标读取材料，结合深度法线、面部法线、环境遮蔽和最多四盏光计算。头发高光受局部反射亮度制约，保护区会限制压暗幅度。

## 输出合同和文件发布

[RecipeValidator::output](../../rust/engine/src/render_params/validation.rs)校验具名参数并构造 [OutputContract](../../rust/pm-gpu-engine/src/export/hdr.rs)。该合同检查像素类型、长度和浮点范围。曝光上限为 0–5 EV，六个 SDR 调整量分别为亮度、对比度、高光、阴影、白色和清晰度，取值为 −100 到 100。只有启用 HDR 并输出 SDR 时才保留这六项。

| SDK 请求 | 像素合同与路径 |
|---|---|
| 常规 JPEG、PNG、TIFF | [有界 SDR 路径](../../rust/pm-sdk/src/bounded_export.rs)逐块调用 SDK 区域渲染。产生直通 alpha 的 RGBA8，每像素 4 字节。[引擎](../../rust/engine/src/backend/export_file.rs)核对尺寸与覆盖，封存光栅。[手工回放](../../rust/pm-sdk/src/bounded_export/manual.rs)按顺序执行修复与液化，然后编码。 |
| OpenEXR | [HDR 入口](../../rust/pm-sdk/src/export_hdr.rs)要求启用 HDR，对活动 AI 精修合成、逐脸妆容覆盖、叠加效果或活动手工工具直接报错。使用线性 sRGB、D65、100 nit 参考白。RGBA32F 每像素 16 字节，RGB 有限且在 `[0, 2^EV]`，alpha 在 `[0, 1]`。 |
| 指定缩放、广色域、JPEG 体积限制、边框、水印或 JPEG XL | [交付处理](../../rust/pm-sdk/src/session/export/handler.rs)根据格式和目标尺寸选择直接按目标尺寸渲染或先写临时 PNG 再处理。后者可能在主机内存中持有整幅图。EXR 走独立 HDR 入口。 |

### 分块和全局依赖

[尺寸合同](../../rust/pm-render-contract/src/lib.rs)同时限制源图单边不超过 16,384 像素、总面积不超过 100,000,000 像素。SDK 的 SDR 和 HDR 文件任务按[设备计划](../../rust/pm-render-contract/src/gpu_budget.rs)从允许的 512、256、128、64 像素边长中逐级选择。只有可重试的资源问题才进入下一档。通用 `TilePlan` 的默认块尺寸不能用来推断 SDK 本次请求的实际边长。

[局部滤波外扩](../../rust/pm-gpu-engine/src/export/halo.rs)按串行支持半径求和，并行分支取较大范围，通用上限为 192 像素。源图窗口另由[几何采样边界](../../rust/pm-gpu-engine/src/passes/s1_geometry/source_bounds_gpu.rs)确定，非线性形变需要包含实际采样点。S3 保湿的全图金字塔、主色统计和高低频均值依赖需要各自的全局坐标、引导图或检查点。

[浮点产品渲染器](../../rust/pm-gpu-engine/src/export/product_renderer/README.md)借用已有设备、资源池和侧车，分步准备源图、S1/S2 工作图和 S3 检查点。[分块尾段](../../rust/pm-gpu-engine/src/export/product_renderer/render_tile.rs)保留原图采样场、alpha 及独立的高光余量。SDK 的常规 SDR 导出走上表中的区域渲染入口，排查时应先确认实际调用路径。

[MemoryAudit](../../rust/pm-gpu-engine/src/export/memory.rs)在通用导出任务中汇总常驻资源、源窗口、工作纹理和缓冲、上传及按 256 字节对齐的回读。其 GPU 上限最多为 384 MiB。主机和磁盘各自预留，驱动内部分配需要单独测量。尺寸上限、分块计划和预留成功都不能证明一次大图导出已完成。

### 取消和提交

SDK 固定当前操作代次、源文件、有关配置与活动模型材料，并核对后端修订快照。[光栅写入](../../rust/pm-gpu-engine/src/export/product_renderer/raster.rs)要求分块按计划顺序恰好覆盖目标。[编码事务](../../rust/pm-gpu-engine/src/export/product_renderer/transaction.rs)限制临时文件的写入和定位范围，完成同步后在发布保护下复核目标身份并改名。

[SDK 文件策略](../../rust/pm-sdk/src/export_file.rs)检查是否覆盖原片及其文件别名。禁止覆盖时，有界导出先生成同目录暂存文件，再以无覆盖方式选择可用名称。排查失败应区分源文件变化、取消、显存不足、磁盘配额不足和目标冲突。已经完成的文件发布不会因后到的取消信号自动撤销。

另见[系统架构与会话](architecture.md)、[缓存和资源预算](caching-vram-and-culling.md)、[多人蒙版](multi-person-and-masking.md)及[桌面端自动验收](automated-acceptance.md)。
