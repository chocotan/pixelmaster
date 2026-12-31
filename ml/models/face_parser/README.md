# `face_parser` — 面部语义解析（26 通道现役合同 / 22 类公开配方）

| 属性 | 说明 |
|---|---|
| 现役部署模型 | `models/custom/face_parser.onnx`（EfficientNet-B2 26 通道纯 FP32，无 `Erf` / `BN` / `IN` / `GN`） |
| 现役张量合同 | 输入 `input` `[1,3,512,512]` RGB ImageNet 归一化 → 输出 `output` `[1,26,512,512]`（`0..22` softmax 语义类 + `22..26` 独立 sigmoid：睫毛、鼻孔、胡须、颈肩外延皮肤） |
| 公开训练实现 | `ml/train/train_face_parsing.py`（MSCAN 风格多尺度卷积注意力编码器 + FPN 解码器，22 类基础配方） |
| 本地准备集 | `ml/data/models/face_parsing/prepared/`，沿用现有入口默认目录 |
| 新运行示例 | `ml/runs/face_parser/manual-v1/` |
| 本地导出 | `ml/exports/custom/face_parser.onnx` |

现役模型字节数与 SHA-256 校验值以 [`config/model-manifest.json`](../../../config/model-manifest.json) 为准；下方公开训练脚本提供通用 22 类监督流程，不声明与现役权重结构完全相同。

## 1. 公共数据、官方获取方式与命名

| 数据 | 官方入口 | 原始本地目录与命名 |
|---|---|---|
| CelebAMask-HQ | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/`；`CelebA-HQ-img/{0..29999}.jpg`，`CelebAMask-HQ-mask-anno/{0..14}/{00000..29999}_<part>.png` |
| LaPa | https://github.com/JDAI-CV/lapa-dataset | `ml/data/shared/lapa/`；保留官方 train/val/test 结构，当前准备脚本不直接读取 |
| Microsoft FaceSynthetics | https://github.com/microsoft/FaceSynthetics | `ml/data/shared/facesynthetics/`；保留官方图像、分割与关键点命名，需自行适配 |

按官方项目申请访问并检查授权条款。只有 CelebAMask-HQ 的基础部件掩码可直接交给下述准备脚本；其他数据需要显式类别映射，不能只改文件名混用。

```bash
python3 ml/scripts/download_datasets.py --dataset celebamask-hq
```

该命令只打印获取说明，不联网下载，也不创建数据目录。

## 2. 预处理与基础标签合并

保留自然背景。CelebAMask-HQ 本身为对齐人脸方图，脚本将原图以面积插值缩放至 `512×512`，部件掩码用最近邻插值；训练增强的左右翻转会同步交换对称类别。

在项目根目录执行准备命令：

```bash
python3 ml/scripts/prepare_face_parsing_22.py \
  --celeba-dir ml/data/shared/celebamask-hq/CelebAMask-HQ \
  --out-dir ml/data/models/face_parsing/prepared \
  --size 512
```

这一步只读取官方图片与基础部件掩码，**不加载外部分割模型**。脚本随后固定使用眼部亮度分位数区分较暗的虹膜候选区域，并用口腔亮度/饱和度阈值标记牙齿候选区域。输出中的这些细分类别属于启发式标签，不能当作官方人工标注。训练前必须抽检、修正，或替换为用户自备的精确标签，尤其关注阴影、深色眼睛、眼镜、牙龈和反光。

## 3. 输入与标签 schema

```text
ml/data/models/face_parsing/prepared/
├── images/<id>.png   # 512×512，8-bit RGB
├── labels/<id>.png   # 同名同尺寸，8-bit 单通道类别 ID
└── manifest.json     # train_ids / val_ids；仅本地生成
```

类别索引：

| ID | 类别 | ID | 类别 |
|---|---|---|---|
| 0 | background | 11 | u_lip |
| 1 | skin | 12 | l_lip |
| 2 | nose | 13 | hair |
| 3 | eye_g | 14 | hat |
| 4 | left_eye_white | 15 | ear_r |
| 5 | right_eye_white | 16 | neck_l |
| 6 | l_brow | 17 | neck |
| 7 | r_brow | 18 | cloth |
| 8 | l_ear | 19 | left_iris |
| 9 | r_ear | 20 | right_iris |
| 10 | mouth | 21 | teeth |

CelebAMask-HQ 原始标注不直接提供完整 22 类扩展，脚本中的眼白/虹膜/牙齿细分须按上节复核。标签像素只允许 `0..21`；此训练器未实现 `255` ignore 标签。`manifest.json` 中 ID 不带扩展名，两个分区必须非空、互斥，关联人脸与同源变体不得跨分区。默认准备脚本使用固定随机种子按 ID 划分，不自动进行身份分组。

## 4. 训练、输出与校验

训练方法为交叉熵 + `0.5 × Dice`，AdamW、余弦学习率、同步亮度增强和带类别交换的水平翻转。脚本按验证集当前有并集的类别计算 mIoU，以最大值保存参数。

从项目根目录切入 `ml/` 后运行：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_face_parsing.py \
  --data-dir data/models/face_parsing/prepared \
  --run-dir runs/face_parser/manual-v1 \
  --export-onnx exports/custom/face_parser.onnx \
  --epochs 40 --batch 16 --lr 3e-4
```

接口实际接受 `--data-dir`、`--run-dir`、`--export-onnx`、`--epochs`、`--batch`、`--lr`、`--workers`。每次选新的运行目录；导出使用显式提供的路径，默认也在 `ml/exports/custom/`，不会覆盖根目录部署文件。若 CUDA 不可用，训练入口回退到 CPU。

输出为运行目录内的 `best.pt`、控制台验证 mIoU，以及指定位置的固定尺寸、opset 17 ONNX。该脚本不自动生成数值校验报告或对比图，发布前需另行检查 ONNX 结构、输入输出名、形状、有限数值及 PyTorch/ONNX 数值一致性。

人工验收保留两张长图：原图 / 新模型类别叠加 / 自备标签叠加，以及两者逐像素类别差异。检查每类 IoU、眼白/虹膜/牙齿边界、背景和左右方向，不能用启发式标签上的总体 mIoU 代替真实标注质量。数据、标签、清单、权重、图像与报告仅留本地。
