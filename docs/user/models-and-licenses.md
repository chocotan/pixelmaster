# 模型获取与第三方授权

源码发布不附模型权重、训练数据、标注或运行输出。基础调色不要求 AI 模型；人物分析、精修及 RAW AI 降噪按各自功能加载模型。

模型包可从 [PixelMaster 模型仓库](https://huggingface.co/chocotan2026/pixelmaster) 单独获取。保持包内目录结构，并按 [Linux 启动说明](linux-start.md) 设置模型根目录与 ONNX Runtime 路径。模型文件的来源与登记信息见[模型清单](../../config/model-manifest.json)，自训练模型的方法和输入合同见 [ML 文档](../../ml/README.md)。这些说明不表示随源码提供对应训练材料。

## 许可边界

项目源码遵循根目录 [GPL 许可证](../../LICENSE)。代码、模型权重和训练数据的许可分别适用；代码采用 MIT、Apache 或 GPL，不会自动授予权重或数据的商用与再分发权。模型可下载也不表示可以随安装包再分发。

| 模型或数据 | 已有授权事实 |
|---|---|
| InsightFace SCRFD 与 106 点关键点 | 实现代码采用 MIT；其预训练权重按 InsightFace 的非商业研究条款使用。 |
| YOLOv8-Pose | 按 Ultralytics 的 AGPL-3.0 或另行取得的商业授权使用。 |
| RawNIND | 模型条款为 GPL-3.0；数据包含 CC BY 4.0 与 CC0，需按各图片条款保留归属。 |
| SegNeXt / CelebAMask-HQ | SegNeXt 实现代码采用 Apache-2.0；CelebA / CelebAMask-HQ 数据存在非商业研究限制，不能以实现代码许可替代数据许可。 |
| 其他自训练或可选模型 | 按具体模型卡、来源登记和训练数据条款核验，不从仓库整体许可证推断权重授权。 |

上游依据：[InsightFace 许可政策](https://github.com/deepinsight/insightface#license)、[Ultralytics](https://github.com/ultralytics/ultralytics)、[RawNIND](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind)、[SegNeXt](https://github.com/Visual-Attention-Network/SegNeXt)、[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)。商业使用或再分发前，需依据对应产物及其数据条款取得充分授权；本说明不扩展任何上游权利。

## 第三方代码许可

保留的第三方许可证正文：

- [算法及资源管理相关改编代码：MIT](../technical/licenses/algorithm-MIT.txt)。
- [图标：ISC 及原有版权声明](../technical/licenses/icons-ISC.txt)。

这些许可证只覆盖对应第三方代码或图标，不覆盖模型权重及训练数据。分发相关代码时应保留其原始版权与许可声明。

返回[文档索引](../README.md)。
