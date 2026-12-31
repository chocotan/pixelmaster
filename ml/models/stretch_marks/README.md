# `stretch_marks` — 祛妊娠纹

| 属性 | 说明 |
|---|---|
| 模型标识 | `stretch_marks` |
| 中文功能 | 祛妊娠纹（淡化腹部、腰侧与大腿纹理痕迹，保留自然皮肤质感与光影） |
| 所属类别 | 身体精修 |
| 部署路径 | `models/retouch/stretch_marks.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `rgb_mask`：`[N, 4, H, W]` `float32` NCHW，RGB + 身体皮肤掩码范围 `[0,1]` |
| 输出张量 | `rgb`：`[N, 3, H, W]` `float32` NCHW，输出端 `mask == 0` 严格直通 |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与数据说明

- 围绕躯干与皮肤支持域裁切推理，仅在身体皮肤掩码内输出平滑残差，避免衣物边缘与背景泄漏。
- 通用成对监督训练入口为 [`ml/train/train_retouch_v2.py`](../../train/train_retouch_v2.py)，公开人像数据来源见 [ML README](../../README.md#公开数据集与获取位置)。
- 字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准。
