# `pm_landmark_142` & `pm_landmark_ext52` — 194 点人脸精细关键点与姿态

| 属性 | 说明 |
|---|---|
| 模型标识 | `pm_landmark_142`（142 基础点 + 欧拉角）/ `pm_landmark_ext52`（52 扩展精细点） |
| 中文功能 | 人脸 194 点解剖关键点定位、可见度估计与 3D 头部姿态（Pitch / Yaw / Roll） |
| 所属类别 | 人脸分析核心模型（`required: true`） |
| 部署路径 | `models/custom/pm_landmark_142.onnx`、`models/custom/pm_landmark_ext52.onnx` |
| `pm_landmark_142` 合同 | 输入 `input` `[1,3,192,192]` → 输出 `landmarks_142` `[1,142,2]`、`visibility_142` `[1,142]`、`pose_euler` `[1,3]` |
| `pm_landmark_ext52` 合同 | 输入 `input` `[1,3,128,128]` → 输出 `landmarks_ext52` `[1,52,2]` |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与说明

- 作为面部精修、五官美型、对齐模板（`*.template.bin` / `*.template.json`）与妆容叠加的统一几何基准。
- 先基于 SCRFD 检测框运行 `pm_landmark_142` 输出主 142 点、可见度与头部姿态角，再补全 `pm_landmark_ext52` 形成完整 194 点对齐坐标。
- 字节数与 SHA-256 校验值以 [`config/model-manifest.json`](../../../config/model-manifest.json) 为准。
