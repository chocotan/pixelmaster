# `scene_pet_seg` — 场景与宠物语义分割

| 属性 | 说明 |
|---|---|
| 模型标识 | `scene_pet_seg` |
| 中文功能 | 12 类环境场景与宠物语义蒙版分割（天空、植被、建筑、水面、地面、宠物等） |
| 所属类别 | 语义解析与蒙版（`body_parser` 配套伴随模型） |
| 部署路径 | `models/custom/scene_pet_seg.onnx` |
| 输入张量 | `rgb`：`[1, 3, 512, 512]` `float32` NCHW，标准化全图 RGB |
| 输出张量 | `logits`：`[1, 12, 256, 256]` `float32` 12 类语义 logits |
| 运行特性 | 纯 FP32，约 `15.26 MiB`，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与说明

- 扩展 PixelMaster 语义蒙版能力，在人物主体之外支持一键选中天空、宠物及常见环境元素进行局部调色、曝光微调与蒙版组合运算。
- 字节数与 SHA-256 校验值固定于 [`scripts/fetch-release-models.py`](../../../scripts/fetch-release-models.py) 的 `COMPANION_PINS`。
