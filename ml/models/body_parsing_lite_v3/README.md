# Body Parsing Lite v3：模型合同与使用要求

`body_parsing_lite_v3` 是 `<40 MB` 的轻量化人体语义与四任务修图蒙版模型（ConvNeXt-Pico + FPN/ASPP 双头，单文件 FP32 ONNX 约 37.00 MB），用于在保持接近 352 MB `body_parsing_v5_base` 精度的同时大幅降低 CPU 与 GPU 推理延迟。

## 安装与身份

模型键为 `body_parsing_lite_v3`，清单 ID 为 `body-parsing-lite-v3`，文件为 `custom/body_parsing_lite_v3.onnx`。下载及校验使用项目现有入口：

```bash
python3 scripts/download-models.py --models body_parsing_lite_v3
python3 scripts/download-models.py --verify --models body_parsing_lite_v3
```

实际文件的固定来源、修订、字节数及 SHA-256 以 `config/model-manifest.json` 为准。旧模型 `body_parsing_convnext29.onnx` 与 `body_parsing_v5_base.onnx` 已退休，不支持改名冒用或静默重定向。

## 输入与输出

| 项目 | 合同 |
|---|---|
| 输入 | `rgb`，float32 NCHW `[1,3,512,384]` |
| 颜色 | RGB，`(RGB/255 - mean) / std` |
| 归一化 | mean `[0.485,0.456,0.406]`，std `[0.229,0.224,0.225]` |
| 几何 | linear 等比 letterbox；尺寸半向上舍入，奇数补边余量放右/下 |
| 补边颜色 | RGB `[124,116,104]` |
| 语义输出 | `semantic_logits`，float32 `[1,29,256,192]` |
| 修图输出 | `task_logits`，float32 `[1,4,256,192]` |
| 任务顺序 | BodySkin / Clothes / Hair / Person，独立 sigmoid，非互斥 softmax |
| CUDA | 严格 FP32，禁用 TF32 |

语义与任务合同同 [goliath29-v1](../../config/body_parsing/goliath29_v1.json) 和 [retouch-mask-v1](../../config/body_parsing/retouch_mask_v1.json)。输出为原始 logits，运行时先按有效图域精确逆回投，再计算 ONNX 内嵌的正斜率 Platt 校准 `sigmoid(a*z+b)`，随后与已确认人物归属的 SegNeXt 脸颈解析融合，约束子任务不超过 `Person` 并以最终 `Person` 并集补集生成 `Background`。

## 自行准备数据的要求

训练数据不随仓库发布，各公开来源见 [ML 数据索引](../../README.md)。训练与蒸馏需遵循：
- 严格区分 `train` / `dev` / `calibration` / `locked_test`，同一人物、拍摄组、原片不得跨划分泄漏。
- 校准参数在独立的 `calibration` 划分原图坐标 ROI 像素上拟合，锁定集禁止用于训练或调参。
- 左右翻转数据增强必须同步翻转左右肢体类别标签。

## 实测精度与性能（LIP-128 基准）

测试环境：AMD Ryzen 9 9950X3D (6 线程) / NVIDIA RTX 5090 / NVIDIA RTX A4000，FP32（CUDA 禁用 TF32），预热 6 次，采样 128 张。

| 模型 | 体积 | LIP-128 四任务均值 IoU | RTX 5090 推理 p50 | RTX A4000 推理 p50 | CPU 6T 推理 p50 |
|---|---|---|---|---|---|
| Sapiens2-1B (教师) | ~5.8 GB | 76.47% | 361.32 ms | — | — |
| `body_parsing_v5_base` (旧) | 368.70 MB | 77.64% | 42.87 ms | 227.08 ms | 1260.85 ms |
| **`body_parsing_lite_v3`** | **37.00 MB** | **74.67%** | **5.73 ms (7.5x)** | **11.45 ms (19.8x)** | **46.89 ms (26.9x)** |
