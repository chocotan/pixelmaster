# PixelMaster 文档

## 使用文档

- [Linux 构建、启动与模型路径](user/linux-start.md)：依赖、启动命令和外部运行配置。
- [模型获取与第三方授权](user/models-and-licenses.md)：模型不随源码附带，代码、权重与数据分别遵循各自条款。
- [功能与界面演示](../README.md)：现有演示 GIF 与截图位于 `user/assets/`。

## 技术文档

- [Rust / wgpu 模块边界](technical/architecture.md)：桌面端、SDK、渲染与推理的职责。
- [数据、取消与导出合同](technical/data-cancellation-export.md)：配方、像素格式、会话生命周期与文件提交行为。
- [SDK 接入入口](../sdk/README.md)：CLI、Node.js 与 C ABI 的接口文档。

## 文档与发布边界

公开文档由本索引、`user/` 与 `technical/` 组成。第三方许可证正文保留在 `technical/licenses/`。

`internal/` 仅保留本地开发、迁移、验收和交接记录，不属于公开发布目录，也不作为当前使用说明或接口依据。模型权重、照片、数据集、运行 JSON、日志与报告不随公开文档分发。
