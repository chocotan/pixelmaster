# `clothes_wrinkle_guide` — 服装去褶结构引导网

| 属性 | 说明 |
|---|---|
| 模型标识 | `clothes_wrinkle_guide` |
| 中文功能 | 服装去褶第一阶段（粗褶皱/折痕三路结构引导图） |
| 所属类别 | 服装美化（双阶段管线，与 `clothes_wrinkle_repair` 配合运行） |
| 部署路径 | `models/retouch/clothes_wrinkle_guide.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `t12`：`[1, 3, Hg, Wg]` `float32` NCHW，RGB 归一化输入（动态空间尺寸） |
| 输出张量 | `t52`、`t78`、`t92`：各 `[1, 1, Hg, Wg]` `float32`，三通道折痕/褶皱引导场 |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与协同流程

1. 本模型与 [`clothes_wrinkle_repair`](../clothes_wrinkle_repair/README.md) 共同替代早期的单阶段 `clothes_wrinkle_coarse` / `clothes_wrinkle_detail` 方案。
2. 运行时按人物衣物区域提取标准化输入，生成三路低频/中频结构引导图，下采样拼接后喂给 `clothes_wrinkle_repair` 的 `t98` 通道。
3. 文件字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准；公开训练数据获取参见 [ML 数据索引](../../README.md#公开数据集与获取位置)（ATR、CIHP、PPR10K）。

数据、权重与评估产物均保留在本地，不随源码仓库分发。
