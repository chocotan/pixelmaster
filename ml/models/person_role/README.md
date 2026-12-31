# `person_role` — 人物角色与年龄段识别

| 属性 | 说明 |
|---|---|
| 模型标识 | `person_role` |
| 中文功能 | 多人场景自动角色分类（女性 / 男性 / 儿童 / 老人）与归一化年龄回归 |
| 所属类别 | 语义解析与人物分析（`body_parser` 配套伴随模型） |
| 部署路径 | `models/custom/person_role.onnx` |
| 输入张量 | `face_rgb`：`[N, 3, 128, 128]` `float32` NCHW，对齐人脸 RGB |
| 输出张量 | `role_logits`：`[N, 4]` `float32` 角色 logits；`age_norm`：`[N, 1]` `float32` 归一化年龄 |
| 运行特性 | 纯 FP32，约 `3.17 MiB`，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与说明

- 为多人照片槽位自动标注角色标签，辅助按人物角色应用差异化美颜、美型与保护策略（例如儿童自动保护与成人参数隔离）。
- 字节数与 SHA-256 校验值固定于 [`scripts/fetch-release-models.py`](../../../scripts/fetch-release-models.py) 的 `COMPANION_PINS`。
