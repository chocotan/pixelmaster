# Body Parsing v5：模型合同与使用要求

v5 基于 DINOv2-B/DPT，输出 29 类公共语义与四个独立修图任务。当前接入的是 D3 FP32 研究候选；它在皮肤、衣物等部分指标上改善，但头发与多人难例存在回退，不代表全面优于 v4.1，也未通过完整发布验收。

## 安装与身份

模型键为 `body_parsing_v5`，清单 ID 为 `body-parsing-v5-base`，文件为 `custom/body_parsing_v5_base.onnx`。下载及校验使用项目现有入口：

```bash
python3 scripts/download-models.py --models body_parsing_v5
python3 scripts/download-models.py --verify --models body_parsing_v5
```

实际文件的固定来源、修订、字节数及 SHA-256 以 `config/model-manifest.json` 为准。`body_parsing_convnext29` 旧身份已退休，不能将新文件改名成旧文件或静默重定向。Hub 上只保留新的活动人体资源；本地历史材料不因此删除。

## 输入与输出

| 项目 | 合同 |
|---|---|
| 输入 | `rgb`，float32 NCHW `[1,3,1024,768]` |
| 颜色 | RGB，`(RGB/255 - mean) / std` |
| 归一化 | mean `[0.485,0.456,0.406]`，std `[0.229,0.224,0.225]` |
| 几何 | linear 等比 letterbox；尺寸半向上舍入，奇数补边余量放右/下 |
| 补边颜色 | RGB `[124,116,104]` |
| 语义输出 | `semantic_logits`，float32 `[1,29,512,384]` |
| 修图输出 | `task_logits`，float32 `[1,4,512,384]` |
| 任务顺序 | BodySkin / Clothes / Hair / Person，独立 sigmoid，非互斥 softmax |
| CUDA | 严格 FP32，禁用 TF32；不提供未经精度门验证的混合 FP16 替代 |

语义以 [goliath29-v1](../../config/body_parsing/goliath29_v1.json) 和 [retouch-mask-v1](../../config/body_parsing/retouch_mask_v1.json) 为准。公共语义 BodySkin 不含颈；新任务 BodySkin 包含经确认的颈部，不能把整个 FaceNeck 类并入身体皮肤。

输出是 logits。运行时先按有效图域精确逆回投，再计算内嵌正斜率 Platt `sigmoid(a*z+b)`，进行已确认人物归属的脸颈融合，最终约束 BodySkin/Clothes/Hair 不超过 Person，并由最终 Person 并集构造 Background。AllSkin 也不超过对应 Person。只有最后写入既有 4 人 × 17 语义 bank 时量化；不用旧 argmax、色度硬裁切或额外阈值羽化替代四任务。

ONNX 内嵌 metadata 是运行时唯一合同来源，包含任务顺序、归一化、几何/两份语义合同哈希、模型来源、校准参数及绑定哈希。Hub 的小型 metadata JSON 只作审计镜像。无需把包含样本记录的大型本地 calibration JSON 放进源码或运行时目录。

## 自行准备数据的要求

训练数据不随仓库发布。数据、标签和权重的条款分别适用，项目代码许可证不授予原始数据的商用或再分发权。公开来源见 [ML 数据索引](../../README.md)。

符合任务合同的数据应具有配对 RGB、29 类或可确认的部分语义、逐任务 coverage/validity、来源与许可记录；无法确认的任务区域保持无效，不能伪装成背景。PPR10K/EasyPortrait 的二值前景不能冒充完整皮肤/衣物/头发标注；面部数据也不能自动补齐缺失的身体类别。RAW 与标注必须有可核验的原像素配准，不能用缩放掩盖裁切差异。左右翻转须同步类别映射。

同人物、拍摄组、原片及近重复不得跨 train/dev/calibration/locked_test。校准与选优分别使用独立划分，锁定集禁止用于拟合或调参。输入、目标、ignore、validity、RGB 补边及像素中心几何必须一致。

本次提交发布运行时代码、模型合同和使用说明；本地研究训练入口、验证池、外部监督准备工具、运行清单、QA 图与检查点继续按项目提交边界保留在本地，不构成独立可复现的公开 strict 训练流程。严格训练门禁需要真实人工几何/金标审核，不能由教师伪标签或合成检查代替。

## 实际研究范围与结论

当前候选来自 9471 准备样本（9013 train、185 dev、131 calibration、142 locked_test），不是完整 12k。D2/D3 先在较早 6271 清单上各完成 3 轮全网，再在相同 9471 清单上各完成 8 轮；发布 D3 的开发集 best（主训练 epoch 6），不是末轮 last。

142 张锁定图统一 whole-letterbox，指标在最长边 2048 的源代理栅格计算，不从显示缩略图或放大差图推算，也未声称完整相机原生分辨率验收。相对真实教师的 pooled mIoU29 从 68.54% 到 70.52%，辅助 pixel accuracy 从 96.92% 到 96.74%；同口径无颈 BodySkin/Clothes IoU 从 90.10/93.24% 到 90.90/93.76%，Hair/Person 从 90.58/96.01% 到 85.70/95.34%。逐图平均 mIoU 从 60.28% 到 59.85%。教师一致性不是人工正确率。

实际 FP32 图结构、finite 和 PyTorch/ORT 一致性按既有阈值验证，CUDA TF32 近似计算的失败证据保留，未放宽阈值；这不构成质量、延迟或跨平台通过。独立人工金标和 G2/G3/G4/G6/G8/G9 等发布验收仍未建立，模型清单保持 `development_only`，不继承旧模型的商用批准。
