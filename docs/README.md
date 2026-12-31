# PixelMaster Studio 公开文档索引

本目录收录 PixelMaster Studio（Rust + egui + wgpu + ONNX Runtime）的可提交架构设计、推理与训练技术文档、验收基准与第三方许可声明。

## 快速导航

- [项目总览、下载安装与快速开始（中文）](../README.md) · [English](../README.en.md)
- [模型训练入口、公开数据指引与逐模型说明](../ml/README.md)
- [官方网站源码（GitHub Pages 静态站点）](../website/index.html)

## 技术文档

- [工作区架构、场景线性 GPU 渲染与多级缓存设计](technical/architecture.md)
- [多模型本地推理管线设计](technical/inference-pipeline.md)
- [模型训练算法、损失设计与双层验收方法](technical/model-training.md)
- [原生工作台：照片会话、预览与工具接入](technical/ui-sessions.md)
- [原生桌面端功能验收与 RAW 时序基准方法](technical/phase-one.md)

## 许可与合规声明

- [项目主协议 GNU GPL-3.0](../LICENSE)
- [算法补充许可 (MIT)](technical/licenses/algorithm-MIT.txt)
- [图标补充许可 (ISC)](technical/licenses/icons-ISC.txt)
- [Lensfun 相机与镜头校准数据库声明 (CC-BY-SA 3.0)](technical/licenses/lensfun-CC-BY-SA-3.0.txt)
