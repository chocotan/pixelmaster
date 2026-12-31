# `body_parser` — 29 类人体语义解析与四任务软蒙版

| 属性 | 说明 |
|---|---|
| 模型标识 | `body_parser`（清单 ID：`body-parser`） |
| 部署路径 | `models/custom/body_parser.onnx` |
| 配套伴随模型 | `models/custom/{matting_refine.onnx, person_role.onnx, scene_pet_seg.onnx}` |
| 现役架构 | **DINOv2-Small + DPT 解码器**（纯 FP32，无 `Erf` / `BN` / `IN`） |
| 输入张量 | `rgb`：`float32` NCHW `[1, 3, H, W]`（等比 letterbox，ImageNet 均值/方差归一化） |
| 输出张量 | `semantic_logits`：`[1, 29, H/2, W/2]`（29 类人体语义）与 `task_logits`：`[1, 4, H/2, W/2]`（BodySkin / Clothes / Hair / Person 四任务独立 sigmoid） |
| 小目标增强 | Rust 端（`rust/pm-ai/src/body_parser.rs`）支持小占比人物自动二次局部放大重解析与整图融合 |

## 输入与输出约定

- **颜色与归一化**：RGB 顺序，`(RGB / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]`。
- **几何与补边**：等比线性 letterbox，奇数补边余量置右/下，补边色 RGB `[124, 116, 104]`。
- **语义类别**：29 类定义以 [`ml/config/body_parsing/goliath29_v1.json`](../../config/body_parsing/goliath29_v1.json) 和 [`ml/config/body_parsing/retouch_mask_v1.json`](../../config/body_parsing/retouch_mask_v1.json) 为准。
- **运行时融合**：输出 logits 先按有效图域精确逆回投，再与人脸/姿态检测结果完成多人归属切分（最多支持 4 个人物槽位），并结合 [`matting_refine`](../matting_refine/README.md) 细化主体与发丝边缘。
- **单文件校验**：ONNX 内嵌元信息与 SHA-256 校验值以 [`config/model-manifest.json`](../../../config/model-manifest.json) 为准。

## 公开数据来源与边界

训练数据不随源码仓库分发。涉及的公开人像与人体解析数据源（PPR10K、EasyPortrait、ATR、CIHP、LIP、CelebAMask-HQ、MIT-Adobe FiveK）官方获取方式见 [`ml/README.md`](../../README.md#公开数据集与获取位置)。下载与使用须遵循各数据集原始授权条款；左右翻转须同步交换左右肢体类别标签。
