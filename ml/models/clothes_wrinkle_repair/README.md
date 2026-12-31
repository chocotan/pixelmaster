# `clothes_wrinkle_repair` — 服装去褶细节修复网

| 属性 | 说明 |
|---|---|
| 模型标识 | `clothes_wrinkle_repair` |
| 中文功能 | 服装去褶第二阶段（保留织物纹理、印花与纽扣的细节修复） |
| 所属类别 | 服装美化（双阶段管线，依赖 `clothes_wrinkle_guide` 输出） |
| 部署路径 | `models/retouch/clothes_wrinkle_repair.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `t26`：`[1, 3, H, W]` `float32` 原图 RGB；`t98`：`[1, 3, H8, W8]` `float32` 引导特征 |
| 输出张量 | `t109`：`[1, 3, H, W]` `float32` 服装修复 RGB 输出 |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` / `GroupNormalization` |

## 合同与验收要点

1. 接收衣物区域 RGB 与来自 [`clothes_wrinkle_guide`](../clothes_wrinkle_guide/README.md) 的三通道结构引导，输出平滑褶皱后的自然织物外观。
2. 验收时重点核查纯色平面零偏色（DC 漂移）、纽扣/印花/领口保真、非衣物皮肤与背景零误改，以及桌面端粗皱/细节双滑杆端到端一致性。
3. 文件字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准；公开数据来源参见 [ML 数据索引](../../README.md#公开数据集与获取位置)。

数据、权重与评估产物均保留在本地，不随源码仓库分发。
