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
| `teeth_seg_dil11` | 牙齿/口腔支持区，用 11×11 椭圆核扩展，半径 5 像素 |
| `hair_seg` | 头发支持区 |
| `hair_dil9` | 头发支持区，用 9×9 椭圆核扩展，半径 4 像素 |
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

## 模型说明索引

| 模型 | 功能 | 配方 |
|---|---|---|
| `face_parsing_segnext22` | 22 类面部解析 | [说明](models/face_parsing_segnext22/README.md) |
| `body_parsing_convnext29` | 29 类人体解析接口；独立公共训练入口未提供 | [说明](models/body_parsing_convnext29/README.md) |
| `body_parsing_v5` | DINOv2-B/DPT 29 类语义与四任务软蒙版；运行合同、下载和数据要求 | [说明](models/body_parsing_v5/README.md) |
| `blemish` | 面部祛痘祛斑 | [说明](models/blemish/README.md) |
| `textured` | 质感磨皮 | [说明](models/textured/README.md) |
| `neutral_gray` | 中性灰磨皮 | [说明](models/neutral_gray/README.md) |
| `face_skin_unify` | 面部肤色统一 | [说明](models/face_skin_unify/README.md) |
| `eye_hxs` | 眼部去红血丝 | [说明](models/eye_hxs/README.md) |
| `quzhi` | 去痣 | [说明](models/quzhi/README.md) |
| `qyg` | 面部去油光 | [说明](models/qyg/README.md) |
| `flw` | 去法令纹 | [说明](models/flw/README.md) |
| `ttw` | 去抬头纹 | [说明](models/ttw/README.md) |
| `czw` | 去川字纹 | [说明](models/czw/README.md) |
| `yzw` | 去眼皱纹 | [说明](models/yzw/README.md) |
| `hyq` | 去黑眼圈 | [说明](models/hyq/README.md) |
| `qyd` | 去眼袋 | [说明](models/qyd/README.md) |
| `qwc` | 去卧蚕 | [说明](models/qwc/README.md) |
| `cw` | 去唇纹 | [说明](models/cw/README.md) |
| `mow` | 去木偶纹 | [说明](models/mow/README.md) |
| `qhq` | 去嘴角黑气 | [说明](models/qhq/README.md) |
| `qhz` | 去胡渣 | [说明](models/qhz/README.md) |
| `wg` | 面部五官微修 | [说明](models/wg/README.md) |
| `lk` | 面部轮廓柔化 | [说明](models/lk/README.md) |
| `jw` | 去颈纹 | [说明](models/jw/README.md) |
| `sxb` | 去双下巴 | [说明](models/sxb/README.md) |
| `ycxc` | 牙齿祛瑕疵 | [说明](models/ycxc/README.md) |
| `ycby` | 牙齿边缘补齐 | [说明](models/ycby/README.md) |
| `hair_smooth` | 头发柔顺 | [说明](models/hair_smooth/README.md) |
| `hair_gloss` | 头发光泽 | [说明](models/hair_gloss/README.md) |
| `hair_gray` | 白发变黑 | [说明](models/hair_gray/README.md) |
| `hair_part` | 填补发缝 | [说明](models/hair_part/README.md) |
| `hair_strand` | 蓬松发丝 | [说明](models/hair_strand/README.md) |
| `hair_col_pos` | 发色提亮 | [说明](models/hair_col_pos/README.md) |
| `hair_col_neg` | 发色压暗 | [说明](models/hair_col_neg/README.md) |
| `qsf` | 去碎发 | [说明](models/qsf/README.md) |
| `body_hlsmooth` | 身体高低频磨皮 | [说明](models/body_hlsmooth/README.md) |
| `body_neutral_gray` | 身体中性灰 | [说明](models/body_neutral_gray/README.md) |
| `body_blemish` | 身体去瑕疵 | [说明](models/body_blemish/README.md) |
| `body_blemish_deep` | 身体深度去瑕疵 | [说明](models/body_blemish_deep/README.md) |
| `furu` | 去副乳 | [说明](models/furu/README.md) |
| `hand_veins` | 手部去青筋 | [说明](models/hand_veins/README.md) |
| `hand_neutral` | 手部中性灰 | [说明](models/hand_neutral/README.md) |
| `clothes_coarse` | 服装去大褶皱 | [说明](models/clothes_coarse/README.md) |
| `clothes_detail` | 服装精细除皱 | [说明](models/clothes_detail/README.md) |
