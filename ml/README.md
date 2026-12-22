# PixelMaster ML

本目录公开可独立使用的监督训练源码、公共数据获取指引、基础标注预处理和逐模型说明。训练目标与掩码由用户准备；公开源码不包含原始素材、模型权重、运行结果或自动生成外部模型标注的流程。各配方描述接口与方法，不保证复现既有部署权重。

## 目录与运行约定

目录规范以根目录 `AGENTS.md` 为准。新材料、脚本、训练与验证结果都保存在本项目 `ml/` 内；既有本地目录不搬动、不重命名。

```text
ml/
├── README.md / pyproject.toml    # 公共说明与依赖
├── train/                       # 审核后的通用训练与网络定义
├── scripts/                     # 官方数据获取指引、基础标签合并、成对清单校验
├── models/<model_id>/README.md   # 模型接口、数据要求与训练配方
├── data/shared/<dataset>/       # 本地原始数据，保留官方或既有布局
├── data/models/<model_id>/      # 本地准备集、标签、掩码与划分清单
├── runs/<task>/<run_id>/        # 新运行的参数、日志、验证与导出
├── exports/<task>/              # 本地部署候选
└── qa/                         # 本地诊断与检查记录
```

公共模型目录只放 README。`data/`、`runs/`、`exports/`、`logs/`、`build/`、`qa/` 以及研究材料、内部汇总与中间 JSON 均不属于公共源码提交；保留在本地。生成的 `manifest.json`、数值报告和对比图也只用于本地运行。

## 公共源码索引

| 路径 | 实际用途 |
|---|---|
| [train/train_retouch_v2.py](train/train_retouch_v2.py) | 用户自备成对 PNG 的 3/4 通道 `RetouchUNetV2` 训练、验证与 ONNX 导出 |
| [train/train_retouch_candidate.py](train/train_retouch_candidate.py) | 分组清单的候选训练、完整验证选模及按轮恢复，不执行部署 |
| [scripts/retouch_baseline.py](scripts/retouch_baseline.py) · [train/retouch_quality.py](train/retouch_quality.py) | 非部署候选的全量验证基线、按来源质量合同和开训条件检查 |
| [train/retouch_objective.py](train/retouch_objective.py) · [端点适配](train/retouch_endpoint_metrics.py) | 训练与离线复核共用的原像素指标、来源与标签统计 |
| [train/train_face_parsing.py](train/train_face_parsing.py) | 自备 22 类面部标签的 MSCAN/FPN 监督训练与 ONNX 导出 |
| [train/unet.py](train/unet.py) | 可复用的 RGB 轻量残差 U-Net 定义 |
| [train/masked_body_unet.py](train/masked_body_unet.py) | 可复用的 RGB+掩码残差 U-Net 定义与端点混合；无独立训练入口 |
| [scripts/download_datasets.py](scripts/download_datasets.py) | 打印官方获取方式、明确本地自备集、统计本地图像数量；不自动下载 |
| [scripts/prepare_face_parsing_22.py](scripts/prepare_face_parsing_22.py) | 合并官方 CelebAMask-HQ 基础掩码，并以固定启发式细分眼部/牙齿；不加载外部分割模型 |
| [scripts/build_pair_manifest.py](scripts/build_pair_manifest.py) | 检查用户自备图像、目标、掩码，写出本地训练/验证清单 |

环境依赖见 [pyproject.toml](pyproject.toml)，使用 Python 3.10+、PyTorch、NumPy、OpenCV、Pillow、ONNX 与 ONNX Runtime。预先按自己的 CPU/CUDA 环境配置依赖；精修训练入口固定使用 CUDA/BF16，面部解析入口在 CUDA 不可用时使用 CPU。此处没有自动安装、下载或训练启动流程。

## 1. 公共数据与官方获取方式

以下入口指向数据发布方；获取权限、授权范围与解压布局以各项目当前说明为准。公开数据的原始类别不能直接当作本项目扩展类别，图像也不天然带有每个精修任务的目标。

| 数据 | 官方入口 | 本地根目录与用途 |
|---|---|---|
| FFHQ | https://github.com/NVlabs/ffhq-dataset | `data/shared/ffhq/`，面部原图 |
| CelebAMask-HQ | https://github.com/switchablenorms/CelebAMask-HQ | `data/shared/celebamask-hq/`，19 类基础面部标注 |
| LaPa | https://github.com/JDAI-CV/lapa-dataset | `data/shared/lapa/`，需另做类别映射；现有准备脚本不直接读取 |
| PPR10K | https://github.com/csjliang/PPR10K | `data/shared/ppr10k/`，原始人像及官方精修数据；具体局部目标仍需自备 |
| EasyPortrait | https://github.com/hukenovs/easyportrait | `data/shared/easyportrait/`，人像及基础分割标注 |
| ATR | https://github.com/lemondan/HumanParsing-Dataset | `data/shared/atr/`，人体与服装基础标注 |
| CIHP | https://github.com/Engineering-Course/CIHP_PGN | `data/shared/cihp/`，多人基础标注 |
| MIT-Adobe FiveK | https://data.csail.mit.edu/graphics/fivek/ | `data/shared/fivek/`，RAW 与专家调整数据；先用一致色彩流程转换为训练图像 |
| Microsoft FaceSynthetics | https://github.com/microsoft/FaceSynthetics | `data/shared/facesynthetics/`，合成人脸及其官方基础标签 |
| LIP | https://github.com/Engineering-Course/LIP_JPPNet | `data/shared/lip/`，20 类人体标注，不能直接作为 29 类标签 |

`data/shared/crhd3k/` 仅视为本地自备集合，目前没有可核验的官方来源，不提供下载或再分发。`data/shared/pixelmaster-raw/`、`ppr10k_all/` 与既有派生掩码目录保留原地，不能因为本地存在就宣称它们是独立公共数据集。

在项目根目录运行只读指引：

```bash
python3 ml/scripts/download_datasets.py --list
python3 ml/scripts/download_datasets.py --dataset ffhq
```

`--verify` 会递归统计本地图像，不校验标注完整性、校验和、来源或授权。不会转调本地下载工具，也不会自动访问非官方镜像。

## 2. 成对数据与掩码约定

精修配方从已经人工检查的、空间对齐的图像开始，不负责检测、分割或生成目标。所有示例路径从项目根目录解析；原始文件命名保留，准备集按同一 `<id>.png` 对齐。

```text
ml/data/models/<model_id>/pairs/v1-custom/
├── input/<id>.png     # 8-bit RGB 方形 PNG
├── target/<id>.png    # 同名、同尺寸、同一色彩空间的自备目标
├── masks/<id>.png     # 四通道任务必需：8-bit 灰度，0=保护，255=可编辑
└── manifest.json      # 本地生成，不提交
```

也支持复数 `inputs/`、`targets/`。同一准备集内分辨率必须一致；默认保留自然背景，输入、目标与掩码使用同一个裁剪与缩放变换。四通道 `RetouchUNetV2` 会读取完整 RGB 上下文，只在**输出端**对掩码为 0 的像素硬直通，不会先把掩码外 RGB 置黑。目标在掩码零区必须逐像素等于输入；输出端不再重复乘软掩码。三通道没有掩码硬保护。

掩码名称只标记用户数据语义，`--mask-kind` 不会自动生成或验证解剖结构：

| 名称 | 应准备的区域 |
|---|---|
| `none` | 三通道 RGB，无额外掩码 |
| `skin_face_seg` | 面部皮肤与鼻部；保护眼睛、眉毛、口唇、头发等区域 |
| `face_seg` | 面部皮肤和任务需要的口唇区域 |
| `teeth_seg_dil11` | 牙齿/口腔支持区，用 11×11 核扩展，半径 5 像素（对应运行时 `TeethDilated(5)`） |
| `teeth_seg_dil21` | 宽域牙齿/齿缘支持区，用 21×21 核扩展，半径 10 像素（对应运行时 `TeethDilated(10)`） |
| `hair_seg` | 头发支持区 |
| `hair_dil9` | 头发支持区，用 9×9 椭圆核扩展，半径 4 像素 |
| `hair_dil11` | 头发支持区，用 11×11 椭圆核扩展，半径 5 像素（对应运行时 `HairDilated(5)`） |
| `hair_dil15` | 头发支持区，用 15×15 椭圆核扩展，半径 7 像素 |
| `hair_halo` | 头发边缘外扩的支持区，同时扣除面部保护区 |
| `body_only_seg` | 身体皮肤，排除面部、头发、服装、饰物与背景 |
| `skin_full_seg` | 任务需要的面部/颈部/身体皮肤，扣除五官、头发和衣物保护区 |
| `cloth_seg` | 服装支持区，保护皮肤与背景 |

各模型 README 提供 ROI、采样重点与原有超参数。训练前需确认掩码定义与自己的类别映射一致，检查正样本、无需修改样本和边缘案例；数据清单不替代这一步。

## 3. 自备目标与清单校验

以 `flw` 为例：

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/flw/pairs/v1-custom \
  --feature flw --mask-kind skin_face_seg --check-pixels
```

脚本会检查全部 PNG 的 RGB/灰度格式、尺寸、ID 完整匹配及掩码零区，随后按固定随机种子划分。输出含 `train`、`val`、`items[id].is_positive`，以及兼容的 `train_ids`、`val_ids`、`val_pos_ids`、`val_neg_ids`。至少需要两对有效样本且训练/验证非空；`--check-pixels` 按最大像素差阈值分类，而非人工判断症状。

默认随机划分不会识别人、原图或衍生裁剪。相关样本须按来源分组，手工同步清单中的划分字段，避免验证泄漏。精修训练器优先读取 `train` / `val`，缺省时兼容 `train_ids` / `val_ids`；无清单的历史布局仅有简单随机回退，不应用来做正式验收。多数据源之间也必须自行避免同源样本跨分区。

面部解析所用 `images/`、`labels/` 和 `train_ids` / `val_ids` schema 见对应 README。CelebAMask-HQ 原始标注只有基础 19 类；22 类中的眼白、虹膜与牙齿细分是准备脚本的亮度/饱和度启发式结果，必须人工复核或用自备精确标签替换。现有公共数据不直接提供完整 29 类扩展标签。

## 4. 训练、输出与校验

以下只展示命令；从项目根目录切入 `ml/` 后运行，不会自动启动训练：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature flw --run-name flw-v1 \
  --sources data/models/flw/pairs/v1-custom:1.0 \
  --in-ch 4 --stages 5 --native-size 512 --crop 512
```

`--sources dir:weight` 接受用户显式选择的数据目录与采样权重。示例写入 `ml/runs/retouch_v2/flw-v1/`；每次运行选择新的 `--run-name`，默认值只有模型名，重复使用会覆盖同名运行。训练保存最佳 EMA 权重，导出动态空间尺寸 ONNX，执行结构、有限数值、PyTorch/ONNX 最大误差 `≤ 1e-4` 与四通道全零掩码直通检查。`--publish` 仅复制到本地 `ml/exports/retouch/`，不会上传，也不构成质量验收。

内置验证指标包括方向余弦、残差幅度比、活跃区 MAE、无需修改样本误差与掩码零区误差。内置五列图只选最多 6 个明显变化的验证样本；必须另看完整验证集和无需修改样本。每次训练完成另保留两张长图：原图 / 新模型 / 自备目标，以及原图和两者的逐像素差值图。所有权重、清单、运行汇总、数值报告与图像仅留本地。

### 新精修候选的验证约定

上面的 `train_retouch_v2.py` 是历史入口，不用其截断验证结果定稿。新候选使用 `python3 train/train_retouch_candidate.py --help` 核对参数，先用 `--preflight` 校验，再用新的 `--run-id` 隔离运行。CPU 显式设置 `CUDA_VISIBLE_DEVICES=''` 并传 `--device cpu`；GPU 作业经预算和选卡确认后用一张卡的完整 `GPU-…` UUID 设置 `CUDA_VISIBLE_DEVICES`，进程内传 `--device cuda:0`。`retouch_objective.evaluate_val` 的快速抽样按来源、显式正负标签和难度分层；只用 `max_eval=None` 的完整验证定稿。禁止用测试或盲测调参。

- 对同一输入、目标与允许区，报告不处理基线、活跃区及非活跃区 MAE、方向余弦、幅度比、全图 MAE、非活跃改动 P99 和负例误改。按图等权，空集合为 `null`。负例必须有可编辑像素；`neg_fp_u8` 在这些负例上按每张**全图**取均值，`by_label.negative.inactive_fp_u8` 只在每张**有效区**取均值，两者不能混用。四通道模型额外报告零掩码处原始输出的最大变化，不能先合成再量保护区。
- 诊断复合分越小越好：`活跃 MAE + 6 × (1 − 方向余弦) + 3 × |幅度比 − 1|`；有可编辑负例时另加 `2 × 负例误改`。只有 `max_eval=None` 且 `expected` 绑定原清单分母、分源正负数、组归属与选择摘要，并且每个来源都有活跃正例和可编辑负例，才提供 `selection_score`。任何显式上限或未绑定清单的调用只作诊断。空集、缺标签、四通道缺掩码和非原生尺寸均报错；纯零掩码只作旁路检查，不计入负例误改。只能在输入、划分、后处理和公式完全相同的运行间比较。
- 选模公式不是验收门槛。正式训练前按任务冻结目标改善、保护区与误修容差、关键来源和样本量，另核实数据权利与独立性。没有签署阈值、独立来源、真实应用对照与授权的结果不能用于发布。

从 `ml/` 执行 `CUDA_VISIBLE_DEVICES='' python3 -B scripts/retouch_baseline.py --help`。针对显式标签、按组划分的 RGB 或 RGB+mask 同尺寸 PNG 配对，给出 `--feature`、`--sources`、`--in-ch`、`--native-size`、`--act-thr-u8`、`--mask-kind` 和唯一 `--run-id`。可用 `--candidate` 指定 `runs/retouch_candidate/` 下的相对 ONNX 路径。同批 CPU 对照会在 `evaluations/retouch_baseline/<run-id>/` 写出基线和未签署模板。旧双头、多头、需预合成的教师目标不能直接套入此入口。

快速核对在同一命令加 `--quick N --seed 2026`，要求 `0 < N < 验证集数量`。按来源、正负和难度分层，优先使用清单条目 `difficulty`（非空字符串或有限数值），缺失时用本来源、同标签的有效区域目标变化中位数分层。该模式只限推理数量，仍会读取数据以核实身份和分层，记录实际入选清单，不接受独立审核凭证，不生成 `unsigned.json`，也不提供选模分数。

1. 无合同 `--preflight` 仅检查数据，输出 `admitted:false`，不授予训练资格。`--independence-evidence` 指向独立数据复核记录，须匹配 `task`、`deployed`，包含 `reviewer`、`independent`、`unknown_groups` 和 `overlap_groups`。已知历史训练暴露不能签入基线；补齐证据后使用新的运行名生成基线，不改旧结果。
2. `all` 为总体保留名，不得作为单独来源。来源以清单目录及条目中的 `source_id` 或 `dataset_id` 分层；清单级 `dataset_id` 为默认值。旧手部清单按已核对的 CRHD、PPR、EP 原组前缀分开；PPR10K、CRHD3K、CRHD-3K、EasyPortrait 分别归一为 `ppr`、`crhd`、`crhd`、`ep`。已知前缀忽略大小写，保留后缀和原组名；跨集检查与组数预算采用同一规范键。同组跨目录也要核对实际来源，来源缺失或冲突时拒绝。`task.population_sha256` 保留目录级样本身份，`selection_sha256` 还绑定新的分层身份。`task.evaluation_sources` 记录逐来源训练和验证标签数量；`val_active`、`val_inactive` 分别是活跃和非活跃指标实际参与平均的图数，一张图可同时计入两者。某来源缺少正例或负例，其他来源的数量不能代替。按功能、总体及每个数据来源分别预先约定 `unsigned.json` 中的 `plan.thresholds`。`min_active_improvement` 是相对现用活跃 MAE 的改善比例，`min_*_groups` 为独立组最低数，`*_u8` 用 RGB255 量纲；方向按余弦降幅、幅度按相对 1 的绝对偏差增量。缺测或超限分别记录，不能把同一模型的不同用途合并签署。
3. 在独立审核版本中填写 `reviews` 的 data、rights、training、qa、product 五项。每项 `{path, sha256}` 指向以 `ml/` 为根的本地审核记录，记录 `reviewer`、`role`、`approved` 和 `plan_sha256`。摘要采用 `retouch_quality.digest(plan)`。这只核对材料和版本一致性，不验证审核人的身份或授予法律许可。
4. 新训练和恢复都传 `--quality-contract`。合同摘要、基线、数据和代码版本均参与运行指纹。旧版本断点须用原版本恢复，不能跨版本忽略指纹。每轮推进断点和最终落盘前均核对部署基线、审核记录、数据清单和有序配对内容摘要。若任一材料失效即停止，不把本轮结果当作已验收。每轮保存 `quality_review`；最佳分数不替代质量通过。未满足准入不创建训练目录。分发检查和独立盲评另行执行。

5. `--preflight` 只核数据和质量准入，不能与 `--resume` 合用。恢复粒度为完整轮次。`--stop-after` 只改变本次停点，不改变总轮数及学习率计划；`--resume` 只恢复同版 `ckpt/last.pt`，核对其中的最佳轮次、指纹、验证记录、EMA 更新数及调度进度，不读取独立 `best.pt` 续训。若在提交 `last.pt` 后、写当轮 JSON 前中断，可从该断点补出当轮记录；发现更晚的记录、此前记录缺失或当轮内容冲突则拒绝续写。`final.pt` 始终是完整末轮 EMA，记录该轮是否达标，禁止直接发布。`best.pt` 只保留总体及各来源均合格的最低分轮次，没有合格轮则不写 `best.pt`。`research_min` 另记研究最低分。已有 `evaluation.json` 的运行不再续写。未完成但留下 `final.pt`、`best.pt`、对照图或图像索引的运行须人工核对，不自动覆盖。每轮记录 EMA 张量摘要，恢复时核对当前 EMA 和最佳轮内容；仅 `last.pt` 可滚动替换，其余单文件用硬链接独占提交，目标文件系统须支持硬链接。正式新建和恢复在读数据前对 `run_id` 加非阻塞文件锁；锁文件保留不代表仍有作业，勿手动删除运行中的锁。

## 5. 离线量化一致性检查

[scripts/quantize_models.py](scripts/quantize_models.py) 从原始 FP32 ONNX 生成候选，在 CUDA 和 CPU 检查常量折叠，主要在 CUDA 上对比同一输入的原始输出。需要本机 ONNX Runtime CUDA 提供程序。用 `--stage-dir ml/runs/quantize/<run_id>` 和 `--qa-dir ml/qa/quantize/<run_id>` 指定新目录。不要把已量化文件当作 FP32 基线。`report.json` 的 `passed` 只覆盖量化一致性与折叠，`effect_evaluation` 固定为 `not_evaluated`。分割一致率比较两版逐像素类别，不能用作人工标注准确率。修图效果、边界保护、无目标误改及多人场景需另行验收。

- 使用未舍入的数值判定。各项 `requested_thresholds` 与 `effective_thresholds` 相同。`failed_metrics` 列出候选超限项，`baseline_review` 单列 FP32 超限项。两者都阻止通过，基线波动不放宽门槛，也不靠切换量化精度消除。面部分割和局部塑形分割各重复推理三张图，候选和 FP32 自身的最低一致率分别按任务要求达到 99.95% 和 99.8%。
- 精修每个模型取三份输入。仅 `textured`、`neutral_gray`、`face_skin_unify` 直接使用人脸 RGB。其余按脚本 `RETOUCH_PAIRS` 中的部位与版本，从 `ml/data/models/` 下的验证清单或 `val/input/` 读取原生尺寸裁片。眼部 RGB 模型只接收三通道。四通道按同一 ID 拼接 `masks/<id>.png`，保留原背景和软掩码，要求同时有可编辑与保护像素。全零掩码只作直通检查。排除已知合成输入，优先覆盖带有效掩码的标注负例。来源、尺寸和取样见 `metrics`，缺少代表性输入或掩码时记录 `missing_samples` 并阻止通过。
- 精修在全部原始输出通道上检查最低 PSNR ≥ 58 dB、平均 MAE ≤ 0.10 和最大误差 ≤ 2.5（RGB255 量纲），另记录同批 FP32 重复误差。完全相同时 PSNR 为无穷，JSON 用 `null` 配合 `exact_match: true` 表示。首张图的 CUDA/CPU 最大绝对差 ≤ `1e-3`，四通道全零掩码误差 ≤ `1e-4`。可编辑区 RGB MAE 和保护区 `max_bg_leak_u8` 衡量候选与 FP32 的差异。两张对照长图只供查看，数值计算使用未裁切、未缩略的输出。

## 模型说明索引

| 模型 | 功能 | 配方 |
|---|---|---|
| `face_parsing_segnext22` | 22 类面部解析 | [说明](models/face_parsing_segnext22/README.md) |
| `body_parsing_convnext29` | 29 类人体解析接口；独立公共训练入口未提供 | [说明](models/body_parsing_convnext29/README.md) |
| `body_parsing_v5` | DINOv2-B/DPT 29 类语义与四任务软蒙版（已退休）；历史合同参考 | [说明](models/body_parsing_v5/README.md) |
| `body_parsing_lite_v3` | ConvNeXt-Pico <40 MB 轻量化 29 类人体语义与四任务软蒙版；运行合同与下载要求 | [说明](models/body_parsing_lite_v3/README.md) |
| `face_smooth_flow` | AI 面部轮廓流畅（4ch 256×256 神经位移场 + C¹ tanh 标定） | [说明](models/face_smooth_flow/README.md) |
| `body_shaping_v1` | AI 全身塑形位移场（V6.1 `flow_v61_effnet_sasa_gnfilm` 静态 256×256 ABI） | [说明](models/body_shaping_v1/README.md) |
| `body_condition_v1` | AI 塑形条件路由（V5 `condition_effnet_b0_spatial96_v5` 96×96 空间分类） | [说明](models/body_condition_v1/README.md) |
| `body_shaping_local_v1` | 局部美体 11 类局部分割（512×384 固定接口） | [说明](models/body_shaping_local_v1/README.md) |
| `blemish` | 面部祛痘祛斑 | [说明](models/blemish/README.md) |
| `textured` | 质感磨皮 | [说明](models/textured/README.md) |
| `neutral_gray` | 中性灰磨皮 | [说明](models/neutral_gray/README.md) |
| `face_skin_unify` | 面部肤色统一 | [说明](models/face_skin_unify/README.md) |
| `eye_whiten` | 眼白净化 | [说明](models/eye_whiten/README.md) |
| `eye_hxs` | 眼部去红血丝 | [说明](models/eye_hxs/README.md) |
| `eyelid_gen` | AI 双眼皮 | [说明](models/eyelid_gen/README.md) |
| `sypt` | 祛双眼皮贴（含左/右） | [说明](models/sypt/README.md) |
| `quzhi` | 去痣 | [说明](models/quzhi/README.md) |
| `qyg` | 面部去油光 | [说明](models/qyg/README.md) |
| `flw` | 去法令纹 | [说明](models/flw/README.md) |
| `ttw` | 去抬头纹 | [说明](models/ttw/README.md) |
| `czw` | 去川字纹 | [说明](models/czw/README.md) |
| `yzw` | 去眼皱纹 | [说明](models/yzw/README.md) |
| `bbw` | 祛鼻背纹 | [说明](models/bbw/README.md) |
| `ljw` | 祛脸颊纹 | [说明](models/ljw/README.md) |
| `zzw` | 祛嘴周纹 | [说明](models/zzw/README.md) |
| `hyq` | 去黑眼圈 | [说明](models/hyq/README.md) |
| `qyd` + `wocan_seg` | 祛眼袋与卧蚕保留（独立双模型） | [主网](models/qyd/README.md) · [卧蚕分割](models/wocan_seg/README.md) |
| `qwc` | 去卧蚕 | [说明](models/qwc/README.md) |
| `yjfg` | 眼镜祛反光 | [说明](models/yjfg/README.md) |
| `cw` | 去唇纹 | [说明](models/cw/README.md) |
| `mow` | 去木偶纹 | [说明](models/mow/README.md) |
| `qhq` | 去嘴角黑气 | [说明](models/qhq/README.md) |
| `qhz` | 去胡渣 | [说明](models/qhz/README.md) |
| `wg` | 面部五官微修 | [说明](models/wg/README.md) |
| `lk` | 面部轮廓柔化 | [说明](models/lk/README.md) |
| `makeup_removal` | 妆容减淡 | [说明](models/makeup_removal/README.md) |
| `plump` | 面部丰盈 | [说明](models/plump/README.md) |
| `jw` | 去颈纹 | [说明](models/jw/README.md) |
| `sxb` | 去双下巴 | [说明](models/sxb/README.md) |
| `jawline_enhance` | 下颌线增强 | [说明](models/jawline_enhance/README.md) |
| `tooth_repair` | AI 牙齿修复 | [说明](models/tooth_repair/README.md) |
| `ycxc` | 牙齿祛瑕疵 | [说明](models/ycxc/README.md) |
| `ycby` | 牙齿边缘补齐 | [说明](models/ycby/README.md) |
| `hair_smooth` | 头发柔顺 | [说明](models/hair_smooth/README.md) |
| `hair_gloss` | 头发光泽 | [说明](models/hair_gloss/README.md) |
| `hair_gray` | 白发变黑 | [说明](models/hair_gray/README.md) |
| `hair_part` | 填补发缝 | [说明](models/hair_part/README.md) |
| `hair_strand` | 祛碎发-人物区域 | [说明](models/hair_strand/README.md) |
| `hair_col_pos` | 发色统一(+) | [说明](models/hair_col_pos/README.md) |
| `hair_col_neg` | 发色压暗 | [说明](models/hair_col_neg/README.md) |
| `qsf` | 去碎发 | [说明](models/qsf/README.md) |
| `body_hlsmooth` | 身体高低频磨皮 | [说明](models/body_hlsmooth/README.md) |
| `body_neutral_gray` | 身体中性灰 | [说明](models/body_neutral_gray/README.md) |
| `body_blemish` | 身体去瑕疵 | [说明](models/body_blemish/README.md) |
| `body_blemish_deep` | 身体深度去瑕疵 | [说明](models/body_blemish_deep/README.md) |
| `furu` | 去副乳 | [说明](models/furu/README.md) |
| `clavicle_enhance` | 锁骨增强 | [说明](models/clavicle_enhance/README.md) |
| `tattoo_remove` | AI 祛纹身 | [说明](models/tattoo_remove/README.md) |
| `hand_veins` | 手部去青筋 | [说明](models/hand_veins/README.md) |
| `hand_neutral` | 手部中性灰 | [说明](models/hand_neutral/README.md) |
| `clothes_coarse` | 服装去大褶皱 | [说明](models/clothes_coarse/README.md) |
| `clothes_detail` | 服装精细除皱 | [说明](models/clothes_detail/README.md) |
