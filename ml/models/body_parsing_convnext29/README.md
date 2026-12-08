# `body_parsing_convnext29` — 29 类人体语义解析接口与数据约定

| 属性 | 说明 |
|---|---|
| 既有训练架构 | ConvNeXt-Small、全局注意力、多尺度 FPN 与 RGB 边缘特征 |
| 输入 | `input`，`[1,3,1024,768]` `float32`，RGB/255 后减均值 `[0.485,0.456,0.406]`，除标准差 `[0.229,0.224,0.225]` |
| 输出 | `output`，`[1,29,256,192]` `float32` 类别 logits |
| 公开范围 | 数据 schema、方法与验收说明；本轮没有可独立发布的训练入口 |

既有实现的可视化与准备流程仍依赖本地专用模块，未纳入公共源码。此处保留接口说明，不能据此宣称公共源码已经提供完整、可直接复现的 29 类训练流程。

## 1. 公共数据与官方获取方式

| 数据 | 官方入口 | 本地原始目录 |
|---|---|---|
| PPR10K | https://github.com/csjliang/PPR10K | `ml/data/shared/ppr10k/` |
| EasyPortrait | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/` |
| ATR | https://github.com/lemondan/HumanParsing-Dataset | `ml/data/shared/atr/` |
| CIHP | https://github.com/Engineering-Course/CIHP_PGN | `ml/data/shared/cihp/` |
| LIP | https://github.com/Engineering-Course/LIP_JPPNet | `ml/data/shared/lip/` |
| FFHQ | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/` |

通过官方入口申请访问并遵守当前条款，保留原始压缩包与命名。`download_datasets.py` 只提供指引，不负责取得权限或下载。`crhd3k/` 属于本地自备材料，缺少可核验的官方来源，不提供下载；现有 `ppr10k_all/`、原始照片及派生掩码不搬动、不当作独立公共集发布。

这些数据集的原始标注不是同一类别体系，**均不能直接当作本接口完整的 29 类目标**。需要用户提供并核验统一类别表、左右映射和补充标注；不能仅改标签文件名或直接拼接不同数据集。

## 2. 预处理与背景策略

既有 v2 数据读取逻辑将 RGB 调整到高 1024 × 宽 768，训练标签位于 1/4 尺度。缩放、裁剪、水平翻转与类别左右映射必须对齐；类标号图用最近邻插值。该历史方案包含固定长宽比缩放，不能把它描述为已验证的等比人体裁剪方案。

保留原始背景。用户自备连续前景 alpha 时，可做随机背景替换增强；身体与手臂围成的背景孔洞需要保留为背景。先检查坐标、颜色归一化、类别映射、孔洞和边界，再考虑任何新训练。本公开范围不包含自动生成这些标签、概率目标或 alpha 的流程。

## 3. 用户自备输入与标签 schema

下面描述既有 v2 读取接口，准备根目录通过显式 `--data` 选择；新准备集可放在 `ml/data/models/body_parsing_convnext29/<dataset_version>/`，旧准备集原地保留。

```text
<prepared_root>/
├── images/<id>.jpg   # RGB 原图；训练时统一调整尺寸
├── labels/<id>.png   # 单通道类别 ID 0..28，通常高 256 × 宽 192
├── alpha/<id>.png    # 可选：8-bit 连续前景，读取后缩放到输入尺寸
├── soft/<id>.npz     # 必需：idx / prob，形状 [3,256,192]
└── manifest.json     # train / val，可选 flip_map；仅本地保存
```

- `idx` 是三个候选类别 ID（`0..28`）；`prob` 按 `0..255` 量化，读取时除以 255。类别索引必须按自己的统一 schema 定义，不能把其他模型的原始输出直接视为匹配标签。
- `flip_map` 是长度 29 的左右类别置换；缺省时历史读取逻辑不执行水平翻转。需要验证该置换为合法的自反映射。
- `train` / `val` 为不含扩展名的 ID 列表，必须非空、互斥，同源照片、人物和派生裁剪不得跨分区。
- 本接口没有 `255` ignore 标签支持，不能把无效区域写成 255 直接训练。原始数据中的未标注区域需要先按明确策略准备。
- 29 类的含义及其合并分组必须跟随准备集与实际推理接口核对，不能根据“29”这个类别数量推断任意两套标签完全一致。

## 4. 训练方法、输出目录与校验

既有 v2 方法使用边界/外背景/封闭孔洞加权交叉熵、`0.5 ×` 多类 Dice、主/辅助前景 BCE/Dice，以及温度 2 的 Top-3 概率交叉熵项（权重 `0.35`）。训练还使用 EMA、颜色扰动、裁剪和可选背景替换；本轮保留本地算法不变。

已有本地入口真实接受 `--data`、`--run`、`--export`、`--epochs-s1`、`--epochs-s2`、`--bs-s1`、`--bs-s2`、`--grad-accum-s1`、`--grad-accum-s2` 与 `--smoke-test`；没有单一的 `--epochs` / `--batch` / `--lr` 接口。本公开树不提供该入口，因此不列不能执行的训练命令。

新运行应显式指向 `ml/runs/body_parsing_convnext29/<run_id>/`，部署候选显式写到 `ml/exports/custom/`，旧运行路径不搬动。需要检查固定张量名/形状、有限数值、ONNX 与原框架输出一致性，以及按类别计算的 IoU、人体前景 IoU、封闭背景孔洞准确率和边界表现。

人工验收保留两张长图：原图 / 新模型类别叠加 / 自备标签叠加，以及两者逐像素类别差异。完整 29 类标注尚未准备和验证时，只能说明接口与方法，不能声称端到端训练可复现。所有数据、概率目标、权重、清单、内部汇总与对比图只留本地。
