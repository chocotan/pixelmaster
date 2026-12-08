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

## 会话与资源

每个打开的照片拥有独立原生会话；同一会话的调用由其互斥锁串行化。设置配方后再提交渲染，Node 包装层在提交时保存参数快照。应及时关闭照片及 SDK，避免同时持有多张全分辨率图像与渲染资源。

创建 SDK 或查询新会话的能力信息不要求立即创建 GPU 设备。设备标识在实际引擎建立后才可观察；编译具备某条渲染路径不表示当前硬件已经探测成功。

## 配置边界

`renderBackend` 选择图像渲染，`backend` 选择模型推理。显式 `renderBackend` 优先于 `PM_RENDER_BACKEND`，缺省使用 `wgpu`；默认推理为 `cpu`。显式推理 `auto` 不绕过提供程序校准与预算检查。不可用配置返回错误，不应由调用方推断为自动成功降级。

SDK 通过配置传入模型、运行库与可选缓存路径；配置文件中的相对路径按配置文件所在目录解析。环境变量兼容由显式环境配置入口或桌面启动层处理。一个进程内不能同时配置相互冲突的 ONNX Runtime 动态库。

具体字段与调用方式见 [Node SDK](../../sdk/node/README.md)、[TypeScript 类型定义](../../sdk/node/index.d.ts)、[C ABI](../../rust/pm-sdk-capi/README.md) 和 [CLI](../../rust/pm-sdk-cli/README.md)。像素格式与生命周期见[数据、取消与导出合同](data-cancellation-export.md)。

返回[文档索引](../README.md)。
