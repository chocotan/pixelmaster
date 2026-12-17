# Rust / wgpu 模块边界

桌面端、Node.js、CLI 与 C ABI 通过共享 Rust SDK 使用图像能力。默认图像渲染走进程内 wgpu；模型推理是独立配置，默认 CPU。Linux 使用 Vulkan 设备，其他平台不在当前已验证支持范围内。

| 模块 | 职责 |
|---|---|
| `electron/` | 桌面交互、工程操作与预览展示；通过 N-API 调用 Rust。 |
| `sdk/node/` | Node.js 接口、参数提交与原生插件加载。 |
| `pm-napi` | JavaScript 与 Rust SDK 的参数、异步操作、进度和错误桥接。 |
| `pm-sdk` | 会话、配方、分析与精修调度、工具、取消及导出。 |
| `pm-sdk-cli` / `pm-sdk-capi` | CLI 与 C ABI 入口，共用 SDK 语义。 |
| `pm-engine`（`rust/engine/`） | 图像解码、RAW 与相机配置、工程数据及渲染后端适配。 |
| `pm-gpu-engine` | wgpu 设备与资源、渲染图、WGSL 计算、分区渲染与导出。 |
| `pm-ai` | ONNX 模型加载、人物分析、精修与 RAW 推理。 |
| `pm-domain` / `pm-render-contract` | 区域与来源标识、图像和张量描述、渲染接口共用数据类型。 |

## 桌面模块与编辑提交

- `electron/main.ts`、`electron/preload.ts` 分别是主进程与隔离窗口入口。`electron/shared/` 定义配方、照片、任务、导出与渲染消息；窗口接口和 preload 使用同一份 `PixelMasterElectronApi`。共享模块不能依赖 React、Electron 或原生插件实现。
- `electron/src/features/` 按编辑业务组织；`App.tsx` 负责装配。历史、同步和导出使用同一编辑快照，包含 DCP 路径、曲线、局部曲线和自定义蒙版。首次同步为每个目标保留变更前的历史，变更后记录供预烘焙复用。液化、修复的交互撤销仍归原生工具栈。
- `electron/src/viewport/` 负责视口目标、版本与原子提交，`components/canvas/` 负责手势、工具和上屏。界面精修能力提示只用于预览预算和调度，模型启用与精度由 SDK 判定。
- `electron/electron-src/` 的原生策略区分串行、独立及参与闲置计时的独立工作。准备任务只有当前运行实例可发布进度；导出队列、单张任务执行和后台桥生命周期分别管理。

## 会话与资源

Node SDK 的每个打开照片拥有独立原生会话，配方在提交时捕获。桌面编辑会话随选图切换来源，后台导出使用单独的会话。共享会话的可变状态由互斥锁保护；人物分析在不可变照片快照上运行，提交前复核来源和取消状态。普通桌面预览允许先显示源图，依赖分析的编辑必须取得对应材料。不同渲染入口通过 `SessionDiagnostics` 初始化本次请求计时与阶段记录。

`pm-engine` 负责生成缩略图，SDK 的 `SessionCacheHub` 决定是否使用磁盘缓存。解码 LRU 和跨照片精修暂存绑定源版本与内容摘要，不能仅以文件名、大小和修改时间证明像素内容相同。前台定稿、后台预烘焙和恢复通过 `EffectPyramidIdentity::resolve` 构造身份；目标代次决定缓存发布和失效，不代替照片、参数、几何和视口版本校验。未提供目标代次的视口请求不发布效果图。

创建 SDK 或查询新会话的能力信息不要求立即创建 GPU 设备。设备标识在实际引擎建立后才可观察；编译具备某条渲染路径不表示当前硬件已经探测成功。

执行材料通过统一 CacheManager 访问既有 Host、GPU graph 和磁盘专业 owner；表示、设备代次、真实 lease、恢复校验及不重复计账规则见[执行材料与专业资源 owner 合同](execution-resource-contract.md)。

## 高低频与中性灰

脸部与身体高低频共用 prepared RGB8 字节算术 DAG，使用不同的分解半径、低频半径与范围预设；不是旧本地 Halide 滤镜或原版照片 gold。脸、身两套主程度及各自高频／低频共六个参数独立保留，UI 的 `0..100` 显式除以 100；主程度为 0 时旁路，amount 曲线经过 `(0,0)`、`(0.3,0.5)`、`(1,1)`，不能按线性百分比解释。`retouchBodyHLSmooth` 始终走此原生路径，不调用 `body_hlsmooth.onnx`，安装模型也不会吞掉高／低频子项或重复处理。

项目使用全画布 prepared domain、现有语义掩码与保护区域，脸身从同一输入独立计算后合成。出口保留原 alpha 和 mask=0 像素，源 HDR 残差只恢复一次；F32 保持 F32，显式 F16 输出沿用项目舍入。此合同不证明原版照片的 ROI、ICC、传递函数或整图 bitexact；公共 HDR 导出限制仍见[数据、取消与导出合同](data-cancellation-export.md#文件导出)。

现有 UI 的“质感磨皮”（`retouchNeutralGray`）展开包含“中性灰平整”（`skinSmooth`）与“中性灰立体”（`neutralGrayStereoscopic`）。主模型与这两个原生子项独立，子项不隐式开启主模型。中性灰后端保留 identity 和细小有符号模型残差，已去掉固定亮度 bias；身体端点不重复乘软掩码，仅对 mask=0 硬保护。残差保真不保证可见平整／立体，身体的平整／立体子通道尚未绑定，不能宣称全身都生效。

## 手工液化与预览

手工液化保存状态为 `version: 2`，包含真实输出空间场的尺寸、`dx`／`dy`、冻结场及锁边状态；同尺寸直接恢复，跨尺寸才重采样。v1 明确返回不支持版本错误，不通过笔触重放伪造恢复。前端发送笔触和工具命令并展示后端完成的整帧，不在浏览器维护另一套液化场或合成局部位移效果。切图 barrier 先停止接收新笔触、排空命令并持久化工具状态与当前工程，再切换来源；失败返回错误并保留当前状态，旧来源的异步结果不能写入新照片。

预览的源图（source）、编辑结果（edited）与当前实际呈现的快照（current snapshot）分别管理。新处理目标不会直接覆盖当前图像／相机快照；帧须匹配照片、配方意图、几何和视口版本，并满足纹理上传、可见覆盖与目标密度后才提交显示。源图占位不等于 edited 完成；`processing` 跟随当前目标是否已呈现，当前目标失败时报告 `error` 并结束该目标等待，不把旧帧当成成功结果。缓存复用须匹配来源、参数、曲线、DCP、几何及对应的分析／掩码／工具／模型依赖，不能仅凭照片路径或旧缩略图认定命中；材料表示与资源生命周期复用[执行材料合同](execution-resource-contract.md)。

## 配置边界

`renderBackend` 选择图像渲染，`backend` 选择模型推理。显式 `renderBackend` 优先于 `PM_RENDER_BACKEND`，缺省使用 `wgpu`；默认推理为 `cpu`。显式推理 `auto` 不绕过提供程序校准与预算检查。不可用配置返回错误，不应由调用方推断为自动成功降级。

SDK 通过配置传入模型、运行库与可选缓存路径；配置文件中的相对路径按配置文件所在目录解析。`runtimeDir`、`workerPath` 已移除，JSON 边界拒绝这些字段（包括 `null`），无兼容别名。`SdkConfig::default()` 不读取环境、不探测 GPU；显式环境入口 `SdkConfig::from_environment() -> Result<SdkConfig>` 保留模型、ORT 与缓存路径设置，但只要存在 `PM_RUNTIME_DIR` 或 `PM_HALIDE_WORKER`（包括空值）就返回退休错误。N-API 构造函数传播该错误，桌面启动脚本也在启动前拒绝这些变量；应取消设置，而不是置空。一个进程内不能同时配置相互冲突的 ONNX Runtime 动态库。

具体字段与调用方式见 [Node SDK](../../sdk/node/README.md)、[TypeScript 类型定义](../../sdk/node/index.d.ts)、[C ABI](../../rust/pm-sdk-capi/README.md) 和 [CLI](../../rust/pm-sdk-cli/README.md)。像素格式与生命周期见[数据、取消与导出合同](data-cancellation-export.md)。

返回[文档索引](../README.md)。
