# PixelMaster Studio 工程文档

PixelMaster 在本机完成照片分析、编辑和导出。桌面端与命令行共用 Rust SDK。编辑配方保存用户输入，SDK 选择需要运行的处理阶段，wgpu 负责预览和导出。

[中文主页](../README.md) · [English](../README.en.md) · [网站源码](../website/index.html) · [自动验收](technical/automated-acceptance.md)

## 从问题找到代码

| 想了解的问题 | 阅读入口 |
|---|---|
| 老工程重开后效果会变吗？滑杆归零和恢复默认有什么区别？ | [参数、默认值与文件版本](technical/processing-versions.md) |
| 预览与导出有差异，怎样定位是哪一层造成的？ | [渲染与分块导出](technical/gpu-rendering-and-export.md) · [桌面自动验收](technical/automated-acceptance.md) |
| 合照里，如何选中一个人并保护相邻的人？ | [人物和蒙版](technical/multi-person-and-masking.md) · [几何形变](technical/geometric-sculpting-and-liquify.md) |
| 拖动滑杆时，哪些预测可以复用？ | [人像精修](technical/portrait-retouch-engine.md) · [缓存和显存](technical/caching-vram-and-culling.md) |
| 怎样确认面部流畅正在使用哪份权重和模板？ | [面部流畅模型](../ml/models/face_fluency_flow/README.md) · [模型路径](../config/model-paths.json) |

## 系统概览

![照片输入、分析、渲染与工程管理](technical/assets/ch00-system-panorama.svg)

| 章节 | 文档 | 主要内容 |
|---|---|---|
| 01 | [系统架构与会话边界](technical/architecture.md) | 工作区依赖、字段归属、命令与取消、材料发布、预设同步和撤销 |
| 02 | [RAW、光学与色彩](technical/raw-and-color-science.md) | 解码、去马赛克、降噪、白平衡、镜头校正与追色 |
| 03 | [GPU 渲染与分块导出](technical/gpu-rendering-and-export.md) | 窗口直显、回读、重打光、景深、大图分块和输出格式 |
| 04 | [人物与蒙版](technical/multi-person-and-masking.md) | 人脸和人体配准、多人归属、语义通道与局部调整 |
| 05 | [本地人像精修](technical/portrait-retouch-engine.md) | 57 个阶段的依赖、联动强度、保护范围、合成与预览复用 |
| 06 | [面部与全身塑形](technical/geometric-sculpting-and-liquify.md) | 前向关键点与反向采样、分侧调整、位移限制、身体比例与手工液化 |
| 07 | [智能消除与修补](technical/smart-removal-and-healing.md) | 点选与框选、路人定位、内容修补与边界融合 |
| 08 | [缓存、显存、选片与工程](technical/caching-vram-and-culling.md) | 资源预算、缓存身份、缩略图调度、`.pmn` 容器 4、备份和恢复 |
| 09 | [模型开发与验收](technical/model-training.md) | 数据划分、模型导出、独立评估与 SDK 实际效果。另见 [数据准备](../ml/README.md) 和 [各模型说明](../ml/models/) |

## 平台与接口

- [Windows 构建与 GPU 后端](technical/windows-build-and-gpu-backend.md)介绍工具链、链接、DX12 着色器诊断和 Vulkan 设备选择。
- [原生引擎 C 接口](technical/native-engine-abi.md)介绍内存布局、调用顺序、错误恢复与资源释放。接口布局版本独立于照片的处理规则。

## 许可

[GNU GPL-3.0](../LICENSE) · [算法的 MIT 许可](technical/licenses/algorithm-MIT.txt) · [图标的 ISC 许可](technical/licenses/icons-ISC.txt) · [Lensfun 数据库声明](technical/licenses/lensfun-CC-BY-SA-3.0.txt)
