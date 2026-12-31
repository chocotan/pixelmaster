# `foot_veins` — 足部去青筋

| 属性 | 说明 |
|---|---|
| 模型标识 | `foot_veins` |
| 中文功能 | 足部去青筋（淡化脚背与踝部明显静脉血管与阴影，保留肤质纹理） |
| 所属类别 | 身体与手足精修 |
| 部署路径 | `models/retouch/foot_veins.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `rgb_mask`：`[N, 4, H, W]` `float32` NCHW，RGB + 掩码范围 `[0,1]` |
| 输出张量 | `rgb`：`[N, 3, H, W]` `float32` NCHW，输出端 `mask == 0` 严格直通 |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与数据说明

- 基于人体解析（`body_parser`）定位双足皮肤区域，裁剪足部 ROI 并生成前景皮肤掩码。
- 掩码外像素严格直通（`zero_mask_max = 0.0`），确保鞋履、地面、脚趾甲与背景零误改；纯色肤色平场零偏色。
- 通用成对监督训练入口为 [`ml/train/train_retouch_v2.py`](../../train/train_retouch_v2.py)，公开人像数据集指引见 [ML README](../../README.md#公开数据集与获取位置)。
- 字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准。
