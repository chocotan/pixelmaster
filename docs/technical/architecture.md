# 系统架构与会话边界

桌面端和命令行都把编辑状态转换成 `pm_sdk::Recipe`，由 `Session` 准备分析结果、渲染参数和交付选项。[引擎](../../rust/engine/src/backend/mod.rs)负责图像处理接口，[WGPU 实现](../../rust/engine/src/backend/wgpu_adapter.rs)在当前进程内执行。图像尺寸、选中人物、输入材料和输出格式共同决定一次请求能否复用已有结果。

[处理版本说明](processing-versions.md)区分文件容器、参数兼容和实际处理行为。旧工程、预设、桌面、CLI 与 SDK 进入同一套处理规则。读取旧字段时在边界转换，渲染阶段不根据文件来源选择另一套算法。

## 工作区依赖

[根清单](../../Cargo.toml)列出 10 个 crate，默认构建 `pm-desktop`。下表列出清单中声明的直接工作区依赖，包含可选依赖。构建工具 `xtask` 单独运行。

| Crate | 直接工作区依赖 | 职责 |
|---|---|---|
| [pm-domain](../../rust/pm-domain/src/lib.rs) | 无 | 身份、区域和源文件指纹等值对象 |
| [pm-render-contract](../../rust/pm-render-contract/src/lib.rs) | 无 | 尺寸、语义通道、张量、修订号、设备预算和跨端常量 |
| [pm-cache](../../rust/pm-cache/src/lib.rs) | 无 | 持久化缓存、读者租约、并发去重、内存和磁盘配额 |
| [pm-gpu-engine](../../rust/pm-gpu-engine/src/lib.rs) | pm-cache、pm-render-contract，后者也用于构建 | 设备、资源池、计算图、WGSL、区域工具和分块渲染 |
| [pm-engine](../../rust/engine/src/lib.rs) | pm-cache、pm-render-contract、可选 pm-gpu-engine | RAW 与光栅编解码、工程参数、预设、色彩与几何、渲染后端 |
| [pm-ai](../../rust/pm-ai/src/lib.rs) | pm-domain、pm-cache、pm-engine、pm-render-contract、可选 pm-gpu-engine | ONNX Runtime 会话、分析、推理适配及其输入输出校验 |
| [pm-sdk](../../rust/pm-sdk/src/lib.rs) | pm-engine、pm-cache、pm-ai、pm-render-contract | 单图会话、请求调度、分析与精修复用、工具和交付 |
| [pm-desktop](../../rust/pm-desktop/Cargo.toml) | pm-sdk、pm-engine、pm-gpu-engine、pm-render-contract、pm-cache | 桌面工程、交互、预览、选片与批量导出 |
| [pm-cli](../../rust/pm-cli/src/main.rs) | pm-engine、pm-sdk | 无窗口的文件信息、单图渲染与目录批处理 |
| [xtask](../../rust/xtask/src/main.rs) | 无 | 依赖、管线缓存与文案检查，转发统一验收入口 |

`pm-ai` 可调用 `pm-engine`，反向依赖由[依赖规则](../../rust/xtask/src/layers.rs)禁止。桌面端可以访问 GPU 类型以共享窗口设备。SDK 直接通过引擎接口使用渲染能力。新增跨端常量时先判断它属于渲染合同、业务值对象还是某个阶段自身的实现，保持依赖方向清晰。

### 架构检查

在仓库根目录执行已有检查。

```sh
cargo run --locked -p xtask -- arch-check
cargo run --locked -p xtask -- translations
cargo run --locked -p xtask -- baseline-run
```

- `arch-check` 逐一读取工作区成员的普通、构建和开发依赖，包含各平台的目标表。它解析包别名和工作区继承声明，核对内部包及 `egui`、`wgpu`、`ort` 家族的直接依赖白名单。新增成员需在 `imports` 中声明边界。
- [管线扫描](../../rust/xtask/src/syntax.rs)解析 GPU 模块的 Rust 语法树，查找计算和渲染管线描述符中显式传入的 `cache: None`，跳过测试项。变量在运行时是否携带有效缓存，仍需核对设备状态。
- [翻译检查](../../rust/xtask/src/translations.rs)用 Rust 语法树识别翻译函数、指定控件与宏中的中文文本，对照[英文词典](../../rust/pm-desktop/src/i18n/en.rs)，并报告部分直接传给 egui 的中文字符串。运行时拼接的内容仍需核对显示效果。
- `baseline-run` 调用 [`scripts/qa.py fast`](../../scripts/qa.py)，沿用其退出状态。测试范围和设备条件见[桌面端自动验收](automated-acceptance.md)。

## 参数、渲染后端与 GPU 合同

[SDK 配置](../../rust/pm-sdk/src/config.rs)区分推理提供器和渲染后端。`Backend::Cpu` 是 SDK 默认推理配置，`Auto` 按可用目标选择推理设备。[渲染器选择](../../rust/pm-sdk/src/config/renderer.rs)只接受 `wgpu`。显式配置优先，缺省时读取 `PM_RENDER_BACKEND`，未设置时使用 WGPU。环境配置入口遇到退役的 `PM_RUNTIME_DIR` 会报错。

渲染子进程、IPC 参数封包和扁平数字槽已退役。现有的工作线程、`PipelineCacheSlot::Worker` 和张量映射分别用于并发调度、编译缓存和数据访问。[原生引擎 C 接口](native-engine-abi.md)保留调用方所需的二进制布局，结构布局只影响参数如何读取。

[后端能力接口](../../rust/engine/src/backend/capabilities.rs)将区域读取与形变发布拆开。`RegionReader` 统一处理原尺寸和缩放画布的区域读取，并核对返回尺寸与 RGBA8 长度。`WarpPublisher` 负责清空位移、提交稠密场和发布面部形变计划。需要设备回读时，还要校验位移长度并保留设备身份。两个接口都通过现有 `RenderBackend` 实现。

| 责任边界 | 实现与检查 |
|---|---|
| 从照片生成配方 | [桌面转换](../../rust/pm-desktop/src/render.rs)读取参数、曲线、DCP、镜头和局部调色等字段。[CLI](../../rust/pm-cli/src/main.rs)先打开照片，按 RAW 标志应用 XMP 或 JSON 预设。 |
| 准备输入 | [会话配方](../../rust/pm-sdk/src/session/recipe.rs)处理分析结果、外部材料、几何和重打光等依赖。输入身份或选中人物变化时重新核对相关侧车数据。 |
| 校验和打包 | [RecipeValidator](../../rust/engine/src/render_params/validation.rs)检查修订号、数值、曲线分段和局部记录数量。[WGPU 参数打包](../../rust/engine/src/backend/wgpu_params.rs)及[人像映射](../../rust/engine/src/backend/wgpu_pack_portrait.rs)将具名字段转换为各阶段的结构。 |
| 输出 | `RecipeValidator::output` 把输出格式、HDR 开关、曝光上限和六个 SDR 调整量交给 [OutputContract::from_controls](../../rust/pm-gpu-engine/src/export/hdr.rs)。同一作业的每个分块都使用这一合同。 |

[字段清单](../../rust/engine/src/render_types/fields.rs)按原生渲染、编辑元数据、SDK 处理和几何映射划分职责。新增字段时，穷尽解构要求同时指定归属。SDK 会在相应阶段完成后按这份清单恢复精修、叠图、景深或 RAW 降噪的默认值。保留原始配方用于历史和保存，避免同一效果在后端叠加两次。

[SDK 的几何分组](../../rust/pm-sdk/src/retouch/params/geometry.rs)同时决定区域缓存键和变更范围。比较两个已经规范化的输入时，一次检查各组数值。微笑同时影响嘴部和下颌，小脸会连带影响更多面部区域。人物选择或角色策略变化会使相关结果失效。

### 模型和配套文件

[模型目录](../../rust/pm-ai/src/model_paths/catalog.rs)按适配器、文件名、清单 ID 和版本选择资源。指定版本时会核对内容摘要，文件身份未变时复用校验。ONNX 外部张量和适配器使用的对齐模板都影响会话、分析结果和节点缓存。只有外部张量作为初始化器交给推理引擎。[面部流畅](../../ml/models/face_fluency_flow/README.md)给出一个共享模板、切换权重的实例。

### Rust 和 WGSL 共享的定义

[语义通道](../../rust/pm-render-contract/src/semantics.rs)支持 50 个逻辑人物槽。密集页每像素包含 4 个人物槽，每槽 17 个 U8 通道。稀疏表示使用人物区域记录，通道标识不能当作密集步长。人像 RGBA 蒙版依次保存面颈皮肤、五官保护、身体皮肤和眼袋区域，独立于每人的语义通道。

[GPU ABI](../../rust/pm-render-contract/src/gpu_abi.rs)集中定义妆容选人、精修混合、纹理保留、L3 色彩传递和形变保护的标志。例如妆容全选编码为 0，全部禁用编码为 `1u64 << PERSON_SLOTS`，其余有效位按人物索引解释。两种哨兵都要与实际人物编号分开处理。

[构建脚本](../../rust/pm-gpu-engine/build.rs)生成 `$OUT_DIR/shared_abi.wgsl`，并把精修着色器里的类型化 `override` 替换为相应常量，生成 `$OUT_DIR/retouch_composite.wgsl`。[着色器组装](../../rust/pm-gpu-engine/src/passes/shader_source.rs)对替换位置做唯一性和嵌套检查。分块变体在全局坐标下计算，再映射到局部读写窗口。

[公共计算方法](../../rust/pm-gpu-engine/src/passes/compute.rs)适用于单个绑定组且没有动态偏移的派发。使用默认编译选项的管线可复用创建方法，有专用着色器常量的管线保留自己的描述符。只有内核声明了 `8 × 8` 工作组时才使用 `groups_8x8`。资源校验、缓存生命周期和队列提交仍由调用方负责。

[现有着色器检查](../../rust/pm-gpu-engine/tests/shaders.rs)用 Naga 解析和验证已登记的模块及组装变体，检查 uniform 不超过项目规定的 4096 字节，并对选定结构核对 Rust 与 WGSL 的大小和字段偏移。布局正确仍需配合真实设备、保护区域和输出像素检查。

## 会话与任务生命周期

[Session](../../rust/pm-sdk/src/session/lifecycle.rs)拥有当前照片、工具状态、分析和精修缓存。桌面用 `Session::for_display` 接入窗口的设备与队列。[前台工作组](../../rust/pm-desktop/src/render.rs)将预览、局部分析、智能消除和快速预览分发给各自的线程。[批量导出](../../rust/pm-desktop/src/export/queue.rs)使用独立会话，可通过 `BackgroundCacheHandle` 共享解码和分析结果。共享缓存时仍需各自核验源文件和模型身份。

[命令行](../../rust/pm-cli/src/main.rs)的 `info` 读取并打印照片信息。`render` 和 `batch` 都调用 `Session::export_with_delivery`。目录批处理只枚举当前层受支持的普通文件，按路径排序并复用同一会话，单图报错会结束命令。桌面队列按照片记录失败，另行处理整批取消。

### 取消和发布

1. [CancellationToken](../../rust/pm-sdk/src/operation.rs)在请求排队时捕获 `OperationStamp`。开始执行时根据令牌所有者、取消位和代次检查请求，防止旧请求在 `reset()` 后重新生效。
2. 取消操作无需持有会话锁。它在令牌自己的锁内更新代次，并通知活动任务。[推理取消](../../rust/pm-ai/src/inference_cancellation.rs)对已登记的 ORT `RunOptions` 请求终止。任务完成时仍要检查输出是否可以发布。
3. `with_current_operation_commit` 在同一取消锁中复查代次并发布，闭包不能重入该令牌。`commit_with_interest` 有两个不同令牌时按固定顺序加锁。文件导出还需核查来源、目标和输入材料，详见[分块导出与发布](gpu-rendering-and-export.md)。

### 独占工具与任务订阅

[PhotoSession](../../rust/pm-desktop/src/app/session.rs)用 `source` 标识一次照片选择，用 `edit` 标识编辑修订。`Activity` 表示当前画布由调整、手工工具、构图或智能消除占用。[命令表](../../rust/pm-desktop/src/shortcuts.rs)分别定义快捷键适用范围和 `ActivityPolicy`。[工具切换入口](../../rust/pm-desktop/src/app/activity.rs)按策略决定下一条命令能否执行。

| 策略 | 典型命令 | 对当前工具的处理 |
|---|---|---|
| `NonExclusive` | 帮助、保存、缩放、工具内部撤销 | 保留当前活动，由命令本身处理选区、历史或输入限制 |
| `RequiresSettled` | 粘贴、同步、导出、进入构图 | 尝试应用并退出旧工具。切图、导航和历史跳转也通过 `settle_activity` 走这一规则 |
| `CancelsActive` | 取消构图、取消工具 | 请求放弃当前草稿，仍需遵守笔触、待提交任务和智能消除的退出规则 |

[手工工具](../../rust/pm-desktop/src/app/manual.rs)在笔触提交中时排队处理退出。未改动的构图不会新增历史步骤。[智能消除](../../rust/pm-desktop/src/app/ai_remove.rs)存在选区或修改时，切换请求先显示去留确认。放弃只回滚相关修复状态，保留其他工具数据。

`ActivityTaskGuard` 持有一个订阅方的取消令牌。[照片分析](../../rust/pm-desktop/src/app/preview.rs)和[工程准备](../../rust/pm-desktop/src/app/preparation.rs)分别持有自己的 guard。替换或释放 guard 会取消该订阅，`complete()` 解除成功任务的取消动作。工作线程和队列由工作组管理。[前台调度](../../rust/pm-desktop/src/render/foreground.rs)另外按来源和请求序号拦截迟到结果，`Target::advances` 只允许仍在同一交互中的更新帧推进显示。

### 照片同步和撤销

[引擎参数族](../../rust/engine/src/project/transfer.rs)定义比较与转移语义。例如[衣服去褶](../../rust/engine/src/render_types/adjust/clothes.rs)按上装、下装的粗褶与细褶有效量插值，写入时保持不同表示互斥。追色强度、颜色统计和参考文件属于同一同步组。

[同步计划](../../rust/pm-desktop/src/app/dialogs/transfer.rs)按目标照片的格式、人物和已有配方投影。[批量事务](../../rust/pm-desktop/src/app/batch_edits.rs)先在私有副本上验证和记录历史，全部成功后才写回。批量撤销核对具体的历史步骤，跳过已被再次编辑的照片。工程落盘和恢复规则见[工程容器与缓存](caching-vram-and-culling.md)。

## 延伸阅读

- [GPU 计算图、直显和输出](gpu-rendering-and-export.md)
- [多人归属与语义蒙版](multi-person-and-masking.md)
- [精修阶段与保护区域](portrait-retouch-engine.md)
- [几何形变与液化](geometric-sculpting-and-liquify.md)
- [RAW 与色彩](raw-and-color-science.md)
- [智能消除与修复](smart-removal-and-healing.md)
- [公开文档索引](../README.md)
