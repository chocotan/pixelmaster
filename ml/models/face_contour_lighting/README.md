# `face_contour_lighting` — 面部轮廓立体光影

| 属性 | 说明 |
|---|---|
| 模型标识 | `face_contour_lighting` |
| 中文功能 | 面部轮廓立体高光与阴影塑形 |
| 所属类别 | 皮肤质感与肤色 |
| 部署路径 | `models/retouch/face_contour_lighting.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `rgb_mask`：`[N, 4, H, W]` `float32` NCHW，RGB + 面部支持掩码范围 `[0,1]` |
| 输出张量 | `rgb`：`[N, 3, H, W]` `float32` NCHW，输出端 `mask == 0` 严格直通 |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与说明

- 与 [`face_feature_lighting`](../face_feature_lighting/README.md) 配合提供立体高光与修容光影效果，受全局人脸语义掩码与五官保护区约束。
- 通用成对监督训练入口参见 [`ml/train/train_retouch_v2.py`](../../train/train_retouch_v2.py)；字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准。
