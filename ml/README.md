# PixelMaster ML

本目录包含 PixelMaster 的通用监督训练与网络源码、公共数据获取指引、基础标注预处理以及逐模型接口说明。仓库严格遵守公开提交边界：仅提交通用源码、小型配置与模型合同文档；不包含任何图像素材、外部教师权重、模型检查点、运行产物或内部评估记录。

## 目录架构

完整规则以仓库根目录 [`AGENTS.md`](../AGENTS.md) 为准。所有训练、数据准备与评估材料均保留在 `ml/` 内，禁止散落到仓库根目录或 `/tmp`。

```text
ml/
├── README.md / pyproject.toml      # 本说明与 Python 依赖
├── config/<task>/                  # 小型、版本化的任务配置与类别映射
├── core/                           # 公共训练底座（统一资产库查询、懒加载 Dataset、通用导出/损失）
├── tasks/<feature>/                # 新模型标准自包含目录（README.md / arch.py / teacher.py / dataset.py / train.py）
├── pipeline/                       # 公共数据建库、可视化浏览器（:8765）、抽样质检与配方工厂
├── train/                          # 现役过渡训练实现与 dataset_db.py（后续迁入 core/ 与 tasks/，禁增平铺脚本）
├── scripts/                        # 现役数据处理、建库、质检、浏览器与启动模板（后续迁入 pipeline/）
├── models/<model_id>/README.md     # 现役模型的接口合同、数据要求与训练说明（不含权重）
├── eval/<feature>/                 # 本地复用评估脚本（eval_<feature>.py）与历次记录（records/<run_id>/，不提交）
├── legacy/                         # 历史已废弃脚本与退休模型文档归档（本地保留，不提交）
├── data/                           # 本地数据根目录（不提交）
│   ├── catalog.sqlite              # 唯一统一资产总库（公开实拍 + 2K 合成专库统一登记）
│   ├── shared/<dataset_id>/        # 公开实拍原图原地存放（0 软链，原图仅存一次）
│   ├── shared/comfy_pool/          # 2K 合成专库（features/<feature>/<YYYYMM>/ + sheets/ 拼图板）
│   ├── eval_suites/                # 独立主验收集（代码级 SHA-256 隔离，永不进训练）
│   ├── comfy_queue/                # 异步生产调度队列（queue.sqlite；训练脚本永不读队列库）
│   └── cache/                      # 极轻量在线训练缓存（关键点与缩略图缓存）
├── runs/<task>/<run_id>/           # 本地训练日志、检查点、评估与导出（不提交）
├── exports/<task>/                 # 通过验收的本地部署候选（不提交）
└── logs/                           # 本地运行日志（不提交）
```

## 统一资产库与在线训练约定（Catalog v2）

1. **单一总库与在线蒸馏**：所有训练数据统一登记至 `ml/data/catalog.sqlite`（`assets`、`asset_features`、`synthetic_meta`、`blocked_shas`、`training_snapshots` 五张核心表）。新训练统一采用在线蒸馏与轻量缓存（`ml/data/cache/`），不再预生成百 GB 级离线图像大包。
2. **按功能查询、零泄漏隔离**：训练脚本统一通过 `ml/train/dataset_db.py`（`query_trainable(feature=..., ...)` / `--use-catalog-db`）按功能检索样本，不按景别查询，也永不直接读取生产队列 `ml/data/comfy_queue/queue.sqlite`。独立主验收集与测试集 SHA-256 永久写入 `blocked_shas` 硬隔离，合成图仅允许 `split='train'`。
3. **Python 3.14 `forkserver` 防爆内存铁律**：Linux 下 Python 3.14 默认使用 `forkserver` 启动 DataLoader worker。所有 PyTorch `Dataset` **严禁**持有已打开的 SQLite 连接或 `np.memmap` 句柄（须在 `__getitem__` 懒加载并在 `__getstate__` 剔除，保证 `len(pickle.dumps(ds)) < 20_000_000`）。所有 GPU 训练统一在 `systemd-run --user --scope -p MemoryMax=30G --` 内存限额内运行。
4. **标准训练启动与体检**：新训练统一通过 `ml/scripts/launch_fastlane_train.sh` 启动（自动注入 CUDA/cuDNN 库路径、绑定 GPU UUID、`MemoryMax=30G` 与 60 秒验活），并在每 4 轮（`epoch % 4 == 0`）不中断训练落盘 EMA 检查点执行全量验收集对照。

## 常用公开与本地工具入口

环境依赖见 [`pyproject.toml`](pyproject.toml)（Python 3.10+、PyTorch、NumPy、OpenCV、Pillow、ONNX、ONNX Runtime）。

| 入口 | 用途 |
|---|---|
| [`scripts/download_datasets.py`](scripts/download_datasets.py) | 打印公开数据集官方获取方式并统计本地目录图像数量（只读，不自动下载） |
| [`scripts/build_pair_manifest.py`](scripts/build_pair_manifest.py) | 校验用户自备成对 RGB/目标/掩码数据并写出本地划分清单 |
| [`scripts/prepare_face_parsing_22.py`](scripts/prepare_face_parsing_22.py) | 合并公开面部基础掩码并生成 22 类基础标签 |
| [`train/train_retouch_v2.py`](train/train_retouch_v2.py) · [`train/train_retouch_candidate.py`](train/train_retouch_candidate.py) | 用户自备成对 PNG 的通用 3/4 通道监督精修训练与 ONNX 导出 |
| [`train/train_face_parsing.py`](train/train_face_parsing.py) | 22 类面部语义解析监督训练与 ONNX 导出 |
| [`train/train_body_shaping.py`](train/train_body_shaping.py) · [`train/train_body_condition.py`](train/train_body_condition.py) · [`train/train_body_shaping_local.py`](train/train_body_shaping_local.py) | 全身塑形、条件路由与局部塑形公开监督训练与网络定义 |
| `ml/train/dataset_db.py`（本地） | 统一资产总库 `ml/data/catalog.sqlite` 查询与回写接口 |
| `ml/scripts/dataset_browser.py`（本地） | 本地可视化资产浏览、抽检与拉黑隔离服务（`http://127.0.0.1:8765`） |
| `ml/scripts/comfy_qc_sampler.py`（本地） | 2K 合成专库每波抽样质检与拼图板生成 |
| `ml/scripts/launch_fastlane_train.sh`（本地） | 现役在线训练统一启动器（内置 `MemoryMax=30G` 与 GPU 绑定） |

### 常用命令示例

```bash
# 查看公开数据集官方入口与本地统计（只读）
python3 ml/scripts/download_datasets.py --list
python3 ml/scripts/download_datasets.py --dataset ffhq

# 启动本地统一资产可视化浏览器（需先构建本地 ml/data/catalog.sqlite）
python3 ml/scripts/dataset_browser.py --port 8765

# 合成批次抽样质检（需本地配置好 comfy_pool 与 catalog.sqlite）
python3 ml/scripts/comfy_qc_sampler.py --help

# 在 30G 内存上限内启动在线训练（示例）
ml/scripts/launch_fastlane_train.sh \
  --task <feature> --run-id <run_id> --gpu 0 \
  --script ml/train/train_<feature>_online.py -- \
  --use-catalog-db --epochs 24

# 自备成对 PNG 通用精修训练（示例）
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/face_wrinkles/pairs/v1-custom \
  --feature face_wrinkles --mask-kind skin_face_seg --check-pixels
systemd-run --user --scope -p MemoryMax=30G -- \
  python3 ml/train/train_retouch_v2.py \
  --feature face_wrinkles --run-name face_wrinkles-v1 \
  --sources ml/data/models/face_wrinkles/pairs/v1-custom:1.0 \
  --in-ch 4 --stages 5 --native-size 512 --crop 512
```

## 公开数据集与获取位置

所有公开实拍数据统一存放于 `ml/data/shared/<dataset_id>/`。下载与使用前请自行核对各发布方授权条款；公开数据的原始类别不等于项目扩展类别，缺失类别与成对目标需按各模型 README 自行准备。

| 数据集 | `dataset_id` | 主要用途 | 官方入口 |
|---|---|---|---|
| FFHQ | `ffhq` | 面部、眼部、头发及精修样本 | https://github.com/NVlabs/ffhq-dataset |
| CelebAMask-HQ | `celebamask-hq` | 面部语义与器官边界 | https://github.com/switchablenorms/CelebAMask-HQ |
| LaPa | `lapa` | 面部解析、姿态与边缘 | https://github.com/JDAI-CV/lapa-dataset |
| PPR10K | `ppr10k` | 高清人像精修、全身及服装样本 | https://github.com/csjliang/PPR10K |
| EasyPortrait | `easyportrait` | 人像前景、头颈与上半身 | https://github.com/hukenovs/easyportrait |
| ATR | `atr` | 人体与服装解析 | https://github.com/lemondan/HumanParsing-Dataset |
| CIHP | `cihp` | 多人、人体与服装解析 | https://github.com/Engineering-Course/CIHP_PGN |
| LIP | `lip` | 人体部位与服装解析 | https://lip.sysuhcp.net/ |
| MIT-Adobe FiveK | `fivek` | RAW 与色彩成对样本 | https://data.csail.mit.edu/graphics/fivek/ |
| Face Synthetics | `facesynthetics` | 合成面部语义与关键点 | https://github.com/microsoft/FaceSynthetics |

## 成对数据与掩码约定

使用通用成对监督入口时，输入、目标与掩码按同名 `<id>.png` 对齐，保留自然 RGB 背景，严禁将掩码外像素预先置黑；四通道网络仅在输出端对掩码零区做严格直通，目标在掩码零区必须逐像素等于输入。按人物、拍摄组或原图分组划分训练/验证，避免同源样本泄漏。

常用掩码语义：`none`（3 通道 RGB）、`skin_face_seg`、`face_seg`、`teeth_seg_dil11`、`teeth_seg_dil21`、`hair_seg`、`hair_dil9`、`hair_dil11`、`hair_dil15`、`hair_halo`、`body_only_seg`、`skin_full_seg`、`cloth_seg`。

## 现役模型说明索引

模型目录与 `catalog.sqlite` / `comfy_pool/features/` 全链路统一使用规范英文命名；已退休的历史模型文档（如 `body_parsing_lite_v1..v3`、`body_parsing_convnext29`、`body_hlsmooth`、`lk`、`wg`、`qwc`、`sypt`、`body_blemish_deep` 及旧 8 个分部位皱纹文档）已移至本地 `ml/legacy/models/`。

### 语义解析与几何塑形

| 模型 | 功能 | 说明 |
|---|---|---|
| `face_parser` | 22 类面部语义解析 | [README](models/face_parser/README.md) |
| `body_parser` | 29 类人体语义与四任务软蒙版 | [README](models/body_parser/README.md) |
| `makeup_seg` | 面部妆容保护软概率分割 | [README](models/makeup_seg/README.md) |
| `face_fluency_flow` | AI 面部轮廓流畅位移场 | [README](models/face_fluency_flow/README.md) |
| `body_shaping` | AI 全身塑形位移场 | [README](models/body_shaping/README.md) |
| `body_condition` | AI 塑形条件路由分类 | [README](models/body_condition/README.md) |
| `body_shaping_local` | 局部美体 11 类局部分割 | [README](models/body_shaping_local/README.md) |

### 面部瑕疵、肤质与五官精修

| 模型 | 功能 | 说明 |
|---|---|---|
| `face_blemish` | 面部祛痘祛斑 | [README](models/face_blemish/README.md) |
| `face_mole` | 祛痣 | [README](models/face_mole/README.md) |
| `face_deoil` | 面部去油光 | [README](models/face_deoil/README.md) |
| `face_textured_smooth` | 质感磨皮 | [README](models/face_textured_smooth/README.md) |
| `face_neutral_gray` | 中性灰磨皮（平整 / 立体） | [README](models/face_neutral_gray/README.md) |
| `face_skin_unify` | 面部肤色统一 | [README](models/face_skin_unify/README.md) |
| `face_wrinkles` | 统一面部 8 区去皱（抬头/川字/眼周/鼻背/法令/脸颊/木偶/嘴周） | [README](models/face_wrinkles/README.md) |
| `lip_wrinkles` | 去唇纹 | [README](models/lip_wrinkles/README.md) |
| `eye_dark_circles` | 去黑眼圈 | [README](models/eye_dark_circles/README.md) |
| `eye_bag` · `eye_aegyosal_seg` | 祛眼袋与卧蚕保留（双模型） | [主网](models/eye_bag/README.md) · [卧蚕分割](models/eye_aegyosal_seg/README.md) |
| `eye_whiten` | 眼白净化 | [README](models/eye_whiten/README.md) |
| `eye_redness` | 眼部去红血丝 | [README](models/eye_redness/README.md) |
| `eyelid_enhance` | AI 双眼皮 | [README](models/eyelid_enhance/README.md) |
| `glasses_glare` | 眼镜祛反光 | [README](models/glasses_glare/README.md) |
| `beard_stubble` · `beard_shadow` | 去胡渣与嘴角青黑 | [README](models/beard_stubble/README.md) · [README](models/beard_shadow/README.md) |
| `makeup_removal` | 妆容减淡 | [README](models/makeup_removal/README.md) |
| `plump` | 面部丰盈 | [README](models/plump/README.md) |
| `neck_wrinkles` | 去颈纹 | [README](models/neck_wrinkles/README.md) |
| `double_chin` | 去双下巴 | [README](models/double_chin/README.md) |
| `jawline_enhance` | 下颌线增强 | [README](models/jawline_enhance/README.md) |
| `teeth_repair` | AI 补牙 / 牙齿修复 | [README](models/teeth_repair/README.md) |
| `teeth_blemish` | 牙齿祛瑕疵 | [README](models/teeth_blemish/README.md) |
| `teeth_edge` | 牙齿边缘补齐 | [README](models/teeth_edge/README.md) |

### 头发、身体、手部与服装精修

| 模型 | 功能 | 说明 |
|---|---|---|
| `hair_smooth` | 头发柔顺 | [README](models/hair_smooth/README.md) |
| `hair_gloss` | 头发光泽 | [README](models/hair_gloss/README.md) |
| `hair_gray` | 白发变黑 | [README](models/hair_gray/README.md) |
| `hair_part` | 填补发缝 | [README](models/hair_part/README.md) |
| `hair_strand` | 祛碎发-人物区域 | [README](models/hair_strand/README.md) |
| `hair_col_pos` | 发色统一（+） | [README](models/hair_col_pos/README.md) |
| `hair_col_neg` | 发色压暗 | [README](models/hair_col_neg/README.md) |
| `hair_flyaway` | 去碎发 | [README](models/hair_flyaway/README.md) |
| `body_neutral_gray` | 身体中性灰磨皮 | [README](models/body_neutral_gray/README.md) |
| `body_blemish` | 身体去瑕疵 | [README](models/body_blemish/README.md) |
| `armpit_fold` | 去副乳 | [README](models/armpit_fold/README.md) |
| `clavicle_enhance` | 锁骨增强 | [README](models/clavicle_enhance/README.md) |
| `tattoo_remove` | AI 祛纹身 | [README](models/tattoo_remove/README.md) |
| `hand_veins` | 手部去青筋 | [README](models/hand_veins/README.md) |
| `hand_neutral` | 手部中性灰 | [README](models/hand_neutral/README.md) |
| `clothes_wrinkle_coarse` | 服装去大褶皱 | [README](models/clothes_wrinkle_coarse/README.md) |
| `clothes_wrinkle_detail` | 服装精细除皱 | [README](models/clothes_wrinkle_detail/README.md) |
