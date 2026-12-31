# `matting_refine` — 人像边缘精细抠图

| 属性 | 说明 |
|---|---|
| 模型标识 | `matting_refine` |
| 中文功能 | 人像与发丝边缘软 Alpha 细化（`body_parser` 配套伴随模型） |
| 所属类别 | 语义解析与蒙版 |
| 部署路径 | `models/custom/matting_refine.onnx`（随 `body_parser.onnx` 一起打包分发） |
| 输入张量 | `x`：`[N, 4, 256, 256]` `float32` NCHW，RGB + 粗前景概率引导 |
| 输出张量 | `alpha`：`[N, 1, 256, 256]` `float32` 精细前景 Alpha 蒙版 `[0,1]` |
| 运行特性 | 纯 FP32，约 `11.76 MiB`，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与说明

- 运行时对 [`body_parser`](../body_parser/README.md) 生成的人物边界不确定区域进行局部精细抠图，显著提升碎发、薄纱与复杂背景交界处的语义蒙版平滑度。
- 字节数与 SHA-256 校验值固定于 [`scripts/fetch-release-models.py`](../../../scripts/fetch-release-models.py) 的 `COMPANION_PINS`。
