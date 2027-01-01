# 项目开发与训练规范

## OpenSpec 变更管理

- 在仓库根目录运行 `openspec list`，优先续接同一范围的已有变更。项目使用 OpenSpec 2.4.1 和项目级 Codex 技能，见 [OpenSpec 指南](openspec/README.md)。
- 对跨模块、数据流程或模型合同的变更，在 `openspec/changes/<变更名>/` 记录提案、规格差异、设计和任务。明确范围、排除项及验收条件。用户只要求方案或暂停执行时，仅更新文档与任务状态。
- 实施时逐项更新 `tasks.md`，将任务台账、暂停原因、运行编号及证据链接同步写入 `docs/internal/`。完成后用 `openspec validate --all --strict` 校验文档，实际验收通过后再归档。

## 目录职责

所有模型训练、数据准备、推理评估与相关材料必须位于本项目的 `ml/` 内。不要在仓库根目录、`/tmp` 或其他项目散放训练脚本、模型或结果。新运行沿用对应任务已有脚本和文件命名；已有运行按原路径恢复，不搬动正在使用的数据和检查点。

```text
pixelmaster/
├── AGENTS.md                       # 项目规则与本目录规范
├── openspec/                       # 变更提案、任务和已生效规格
├── config/                         # 应用运行配置与模型接口清单
├── docs/
│   ├── README.md                   # 公开文档索引
│   ├── user/                       # 使用手册与界面示例，可提交
│   ├── technical/                  # 稳定架构、接口和资源合同，可提交
│   └── internal/                   # 本地开发/迁移/验收/交接记录，不提交
├── website/                        # 官方网站静态页面与截图资源，可提交
├── rust/                           # 引擎、模型运行时、SDK与原生桌面端（pm-desktop）实现
├── sdk/                            # SDK封装、接口合同及示例
├── scripts/                        # 应用开发、构建、打包入口
└── ml/
    ├── README.md                   # 数据、训练任务及实际命令索引
    ├── pyproject.toml              # 训练工具依赖
    ├── config/<task>/              # 小型、版本化的任务配置和类别映射
    ├── core/                       # 公共训练底座（统一资产库查询 SDK、懒加载 Dataset、通用导出/测速、共享损失）
    ├── tasks/<feature>/            # 新模型标准自包含目录（固定命名：README.md / arch.py / teacher.py / dataset.py / train.py，严禁文件名带 _vN/_clean/_online）
    ├── pipeline/                   # 公共数据建库、可视化浏览器（:8765）、.30 队列、抽样质检与提示词配方工厂
    ├── train/                      # 现役过渡训练实现与 dataset_db.py（后续逐步迁入 core/ 与 tasks/<feature>/，禁止再新增平铺脚本）
    ├── scripts/                    # 现役公共数据处理、建库/迁移/抽检、浏览器与配方脚本（后续逐步迁入 pipeline/）
    ├── legacy/                     # 历史已废弃离线脚本（旧 w04/w05_50k、v1-v4 过时脚本集中归档，不作为发布或新训练入口）
    ├── tools/                      # 本地历史工具，不作为发布入口
    ├── models/<model_id>/README.md  # 每个模型的方法、接口与数据要求
    ├── data/                       # 本地材料，不提交
    │   ├── catalog.sqlite          # 唯一极简统一资产总库（5 张核心表：公开实拍 + ComfyUI 2K 全统一）
    │   ├── model_registry.sqlite   # 唯一模型生命周期总库（6 张核心表：models / model_runs / model_artifacts / eval_records / model_issues / deployments，自动追踪训练/评分/缺陷闭环与上线门禁）
    │   ├── shared/<dataset_id>/    # L0 公开实拍原图实体目录（0 软链），原图仅存一次
    │   ├── shared/comfy_pool/      # ComfyUI 2K 合成专库实体存储（features/<16专库>/<YYYYMM>/ + sheets/ 拼图板）
    │   ├── eval_suites/            # 每模型独立专属 50 图主验收集（<feature>_50/，独立种子现生、严禁共用通用集或从 comfy_pool 抽图，SHA-256 永久写入 blocked_shas 永不进训练）
    │   ├── comfy_queue/            # 纯 .30 生产调度队列（queue.sqlite，70% high / 30% normal；训练脚本永不读队列库）
    │   ├── cache/                  # 极轻量在线训练缓存（SCRFD/LM194 关键点缓存、浏览器缩略图缓存，仅 MB~GB 级）
    │   ├── archive/crhd3k/         # 历史审计留存，严禁进入训练/验证/挖掘
    │   └── mvud/                   # 历史兼容留存（不再新增备份或写入新产物，以根目录 ml/data/catalog.sqlite 为唯一权威）
    ├── runs/<task>/<run_id>/       # 本地训练记录、检查点、评估与导出
    ├── exports/<task>/             # 通过检查的本地部署候选
    ├── eval/<feature>/             # 按模型功能组织的复用评估脚本与历次评估记录（不提交）
    │   ├── eval_<feature>.py       # 参数化评估脚本（支持新旧模型与教师/基准同图对比）
    │   └── records/<run_id>/       # 每次评估的指标、双长图与判定记录（禁止覆盖旧记录）
    ├── evaluations/<task>/         # 历史本地离线评估产物（保留不动）
    ├── qa/<task>/                  # 本地诊断、回归证据及临时研究入口
    ├── logs/                       # 本地运行日志
    └── build/                      # 本地工具编译缓存
```

`ml/models/` 是说明目录，不是权重仓库。代码所需的小型配置应进入 `ml/config/`，大量样本索引、训练清单和统计结果放在对应 `data/`、`runs/` 或 `qa/`。可复用的模型功能评估脚本与历次评估记录统一按功能放入 `ml/eval/<feature>/`（公共辅助函数放 `ml/eval/common.py`），不再把评估脚本散落在 `ml/qa/` 或 `ml/tools/`。不要把探索脚本继续堆进 `ml/tools/`；公共数据处理入口放 `ml/scripts/`，训练实现放 `ml/train/`，编译测试所需辅助源码放对应的 Rust crate。历史本地工具、材料与旧运行可保留，但不纳入发布清单。

## 数据集与获取位置

统一使用 `ml/data/shared/<dataset_id>/`。以下是本项目使用的数据来源；目录存在不代表数据完整、已授权或已验证。下载前核对发布方条款，访问申请由使用者完成。仓库只提供来源和准备方法，不附带图像、标注包或权重。

| 数据集 | dataset_id | 主要用途 | 官方入口 |
|---|---|---|---|
| FFHQ | `ffhq` | 面部、眼部、头发及精修样本 | https://github.com/NVlabs/ffhq-dataset |
| CelebAMask-HQ | `celebamask-hq` | 面部语义与器官边界 | https://github.com/switchablenorms/CelebAMask-HQ |
| LaPa | `lapa` | 面部解析、姿态与边缘 | https://github.com/JDAI-CV/lapa-dataset |
| PPR10K | `ppr10k` | 人像精修、全身及服装样本 | https://github.com/csjliang/PPR10K |
| EasyPortrait | `easyportrait` | 人像前景、头颈和上半身 | https://github.com/hukenovs/easyportrait |
| ATR | `atr` | 人体与服装解析 | https://github.com/lemondan/HumanParsing-Dataset |
| CIHP | `cihp` | 多人、人体与服装解析 | https://github.com/Engineering-Course/CIHP_PGN |
| LIP | `lip` | 人体部位与服装解析 | https://lip.sysuhcp.net/ |
| MIT-Adobe FiveK | `fivek` | 照片调整及成对目标 | https://data.csail.mit.edu/graphics/fivek/ |
| Face Synthetics | `facesynthetics` | 面部语义和关键点 | https://github.com/microsoft/FaceSynthetics |

自备 RAW、高清人像与其他本地整理集必须记录真实来源和使用权限；没有可核验公开来源时，不填写虚构下载链接，也不宣称可再分发。额外副本和派生掩码仍属于本地材料。公开数据的原始类别不等于项目扩展类别：22/29类等任务须在模型README中说明映射、缺失类别和额外标注要求。

下载与校验入口以 `ml/README.md`、`ml/scripts/download_datasets.py` 和相应模型README为准。只下载当前任务所需材料，不自动运行训练或替换应用中的模型。

涉及竞品或者其他软件调查时，请将调查报告放入 docs/research/yyyy-MM-dd-{topicName}.md

## 统一资产数据库与在线训练规范（Catalog v2 硬约束）

完整细则见 `docs/internal/2026-12-25-pixelmaster-unified-data-architecture.md` 与 `docs/internal/2026-12-25-comfy-2k-prompt-matrix-spec.md`（本地内部文档）。所有数据准备、生图、抽检与训练脚本和子代理**必须遵守以下硬约束**，违规禁止开训或大批量造数：

1. **唯一资产总库与规范路径，禁止再造百 GB 离线大包。**
   - 公开实拍原图原地保留于 `ml/data/shared/<dataset_id>/`（0 软链）；ComfyUI 2K 合成图按 16 专库统一落盘于 `ml/data/shared/comfy_pool/features/<primary_feature>/<YYYYMM>/`；**两类素材全部统一登记进唯一极简总库 `ml/data/catalog.sqlite`**（5 张核心表：`assets`、`asset_features`、`synthetic_meta`、`blocked_shas`、`training_snapshots`）。
   - 新训练统一采用**在线 GPU 教师蒸馏**（仅缓存 MB~GB 级关键点/索引到 `ml/data/cache/` 或极轻临时缓存），**禁止**再向 `ml/data/models/`、`ml/data/crops/`、`ml/data/retouch_data/`、`ml/data/task_packs/` 铺设百 GB 级离线预计算图像大包。业务代码与数据库内严禁出现 `../../../../` 相对路径或外部个人绝对路径。
2. **训练只按「功能 (`feature`)」查总库，严禁混读队列库或按景别查训练。**
   - 全部训练脚本统一通过 **`ml/train/dataset_db.py`**（`query_trainable(feature=..., ...)` / `--use-catalog-db`）从 `ml/data/catalog.sqlite` 拉取可训练样本（实拍与合成统一由 `asset_features` 管理，教师预扫分数自动回写 `teacher_score` 永久复用）；景别/焦段/角度仅用于生图多样性控制（`synthetic_meta`），不作为训练查询条件。
   - `ml/data/comfy_queue/queue.sqlite` 仅作 `.30` 异步生产调度（70% `high` / 30% `normal`），训练脚本永不直接读队列库；可视化浏览、打标与拉黑隔离统一使用 **`ml/scripts/dataset_browser.py`**（`http://127.0.0.1:8765`）。
3. **ComfyUI 2K 专库直出、配方表滚筒发单与抽样质检门禁。**
   - 新生图强制 **`min(width, height) >= 1024`**（主力原生 2K，如 `1344×2016`、`1440×1920`、`1536×1536`、`1664×1664`、`2016×1344`），严禁将无关瑕疵硬塞单图；所有配方必须声明合法年龄/性别/锁定角度白名单并通过 `validate_prompt_combo()` 10 条硬红线（儿童总占比 `<= 0.3%`、0 冲突），按 `2,000` 张/波滚筒发单。
   - 必须通过 **`ml/scripts/comfy_qc_sampler.py`** 执行 Gate 0 与每波抽样质检（SCRFD 人脸率、分辨率/糊图/零泄漏检查 + `sheets/` 拼图板目视复核），发现异常 `recipe_id` 立刻截停修正并在总库一键隔离，严禁盲生浪费算力。
4. **零泄漏防火墙与无压缩/零漂移约束。**
   - `ml/data/eval_suites/` 下**所有每模型专属 50 图 `eval_only` 验收集**（`<feature>_50/`，如 `face_blemish_50`、`eyelid_gen_50`、`hair_strand_50`、`plump_50`、`bokeh_passerby_50` 等）、`example-arw/test/jpg/`（191 实拍）与 `archive/crhd3k/` 的全部 SHA-256 永久写入 `blocked_shas` 硬隔离；专属 50 图验收集必须使用独立 `eval_only` 种子现生，**严禁从已参训的 `comfy_pool/` 拆图**，合成训练图数据库级硬约束只能 `split='train'`，严禁污染验证与验收集。
   - 如确需落盘临时 `.npy`/`mmap` 缓存，**禁止**使用 `ZIP_DEFLATED`、`np.savez_compressed`、`zstd` 或人为 `sleep` 限速；涉及历史 `lm194_v3` / `PM142` 缓存对齐须核验 `opencv`/`numpy` 版本零漂移，禁止盲目 `FP16` 量化导致弱尾损失。
5. **Python 3.14 `forkserver` 防爆内存铁律与磁盘水位保护。**
   - 本机 venv 为 Python 3.14（Linux 默认 `forkserver`），所有 PyTorch `Dataset` **严禁**持有已打开的 `np.memmap` 或 SQLite 连接（必须在 `__getitem__` 内懒加载并在 `__getstate__` 剔除句柄，断言 `len(pickle.dumps(ds)) < 20_000_000`），且**所有 GPU 训练必须包在 `systemd-run --user --scope -p MemoryMax=30G --` 内运行**，防止多 worker 撑爆宿主机内存。
   - 本机 `nvme1n1` 须保持 **`>= 500 GiB`** 可用空间（全本地直读、无需 NAS 冷热分层，空间紧张时清理已完训临时缓存/过期检查点即可）；未经核实 `/proc/*/fd` 零占用前严禁删改在训数据。

## 数据准备与训练

1. **严格 1:1 复刻参考管线架构与算法（仅替换自训权重），先反汇编核实合同、禁止盲猜或硬塞旧模具。** 立项或修复前，先区分问题归属（算法/着色器、运行时掩码/接线、还是模型权重本身）；所有功能必须先核实参考管线真实实现（输入输出名称/尺寸/通道数、多阶段/多头结构、参数量级、NCHW或NHWC、RGB顺序、色域、归一化、符号方向、背景处理、人脸/人体定位、ROI坐标、缩放/填充、alpha、掩码范围、后处理混合公式与滑块语义），**1:1 对齐同结构模型 I/O 与前后处理算法（仅用公开数据自训等价权重）**；**严禁**为了不动旧 Rust 接口强行把多输出/多阶段/非 4ch 功能硬塞进旧 `4ch→3ch` + 稀疏门控 (`--gated`) + `OHEM` + 复杂自定义 `Refiner` 补丁，未核实真实参考合同前禁止启动大批量制数或训练。数据增强涉及左右部位时，必须同步变换类别与坐标。
2. **小样本同图对照后再批量准备。** 必须先用多张代表性实拍图把“原图 / 生成训练目标 / 参考基准”逐像素定量与目视核对一致，确认背景策略、保护区域、符号方向与无效值处理无偏差；未通过小样本对照不得启动大批量制数，不能靠改损失权重掩盖预处理或目标错误。
3. **固定数据合同并对齐目标实拍域（防实拍弱正例塌缩硬规）。** 配对输入、目标和掩码使用同一标识；记录数据版本、划分、类别映射、来源和预处理参数。按人物、拍摄组或原图划分训练/验证，避免同源裁片跨集合。训练池须对齐业务实拍分布（覆盖亚洲棚拍、冷白皙、暖光、暗光与全身等多样高清素材，合理提升 `ppr10k` 等高清实拍占比）；**严禁**只按大峰值（`peak >= strong_min`）一刀切挖掘导致合成强正例垄断，须采用**四桶分层配额**（实拍强正例 + **实拍弱/小正例固定占 `20%~30%`** + 2K 合成专库正例 + 显式硬负例 `~20%`），并实时打印各桶实际命中占比。在线增强须对教师与学生输入同步施加轻度暗光/曝光漂移、色温微调与柔和退化以弥合 2K 合成与实拍外景域落差；严禁叠加会与真实正例混淆的合成负例增强或过度一刀切负例惩罚导致窄区域/白皙/暗光/小目标召回塌缩。
4. **按 1:1 物理本质选架构与损失，先保召回幅值再压误伤（架构分流硬规，细则见 `docs/internal/2026-12-21-fastlane-arch-and-qa-spec.md`）。** 任何功能开训或修复前**第一步必须先核对 `ml/train/*_1to1_arch.py` 与 `docs/research/*deep-dive*.md`**，按任务本质严格分流：
   - **语义分割 / 人体与区域识别**（如 `BodyParser`、`MakeupSeg`、`FaceParsing`）：采用**轻量化预训练骨干 + 大教师在线蒸馏（KD）**（FP32 `<= 25 MB`，CPU 6 线程 `< 30 ms`）；
   - **像素级微瑕疵 / 高频边缘修图**（如 `1.2 去痣`、`5.5 AI 补牙`、`1.1 祛斑祛痘`、皱纹/发丝/衣服去褶等）：**优先直接复用仓库原生 `ml/train/*_1to1_arch.py` 1:1 架构**（多为 `2.6M~3.3M`、`10~13 MB` FP32 Pre-Act ResUNet，自带全分辨率 `in_RGB` 跳跃头、原生无 BN/无 Erf），**严禁把微像素修图硬塞进 ImageNet 分类骨干（如 `MobileNetV3`）**；
   - **开训前必过「教师色序/数值/梯度/靶点」硬自检 + `gpt-6.3-astra` 独立算法预审**：
     - **独立脚本与算法预审（强制门禁，防返工）**：**任何新模型或重训正式上 GPU 前，必须先派发 `pie`（`jkl/gpt-6.3-astra`，`--thinking high`）对完整的训练脚本、架构、教师预处理、数据管线、损失函数、EMA/导出与评估对齐代码执行只读深度审查**，重点排查：教师色序（`RGB`/`BGR`）与归一化/裁剪/缩放合同偏差、数据泄漏（`blocked_shas`）、左右翻转标签/坐标未同步、掩码腐蚀/截断把正例裁零、**弱/小实拍正例被采样漏掉或被门控偏置/高阈值截断清零（`weak` 0.5~3 u8 连续监督与静默区 `≥3 u8` 越界铰链罚是否到位）**、损失项梯度失衡或压死幅值、架构下采样瓶颈（如 `Focus2x2`）、EMA 设备/保存 bug、以及训练与 Rust 推理前后处理不一致等严重问题；**由主控亲自复核审查结论并确认 P0/P1 隐患全部修清后，方允许启动 GPU 训练**。
     - **防弱正例门控塌缩架构与损失铁律**：新修图模型优先采用**无强负偏置硬门控的连续残差 PreAct U-Net + 仅在 `mask <= 0` 处做精确零掩码旁路（`torch.where`）**；损失函数除主正例（`≥3 u8`）外，须包含 **`weak` 弱信号段（`0.5~3 u8` 或 `<40 px` 小目标）连续 L1 与平滑幅值比锁**，静默区改用 `≥3 u8` 越界铰链罚 + 5 肤色平场 `DC ≤ 0.10 u8`（不以重权重全图 `inact` 压死合法弱正例）。
     - **数值与靶点自检**：上 GPU 前必须先通过反汇编与实图探针核实每个教师模型的真实通道顺序（`RGB` vs `BGR`）及输入范围（`[0,1]` vs `[-1,+1]`），严禁盲猜统一色序；微幅肤质修图与高精发丝细化默认纯 `FP32`（`allow_tf32=False`，禁盲开 `bf16`），瓦片拼接网络禁用 `GroupNorm`；开训前须通过 Oracle 自检损失 `≈ 0`、Step-0 各损失分项梯度平衡检查、30 秒靶点自检图（`(原图 / 教师目标 / support / veto)` 拼图目视确认核心目标未被 `erode`/`veto` 裁零），并完成 `Erf=0 / BN=0`、ORT `< 1e-4` 与 CPU 6 线程测速校验（FP32 `<= 25 MB`、`p95 < 40 ms`）。训练与选模兼顾有效幅值比（如 `r ∈ [0.85, 1.15]`）与低误伤，禁止靠压死幅值换取表面低误报。
5. **脚本先落盘再执行，统一使用新快车道启动模板。** 相关命令和脚本必须可追溯；路径相对项目或显式参数解析，不写个人绝对路径。禁止临时拼接无法保留的训练程序；所有新训练统一通过 `ml/scripts/launch_fastlane_train.sh` 启动（自动注入 `LD_LIBRARY_PATH`、显式绑定 GPU UUID、`MemoryMax=30G`、日志归口 `ml/logs/<task>/<run_id>.log`、60 秒自动 `nvidia-smi` 验活），**严禁复用残留 `ExecStartPre --smoke` / 旧 `w04` 路径 / 小 batch 的历史 `ml/qa/*/launch_*.sh` 脚本**；已验证过的 1:1 架构禁止开训前跑耗时 CPU `--smoke`，统一在完训导出后做 2 秒校验。
6. **尊重已有运行。** 新运行先参考对应README和脚本，用明确的 `task/run_id` 区分数据、架构及训练版本。不得覆盖已有检查点、改写旧指标或借用其他运行结果冒充当前结果。
7. **控制资源与 GPU/Vulkan `LD_LIBRARY_PATH` 环境。** 启动前检查GPU占用、显存、RAM与磁盘，显式选择设备，不终止用户其他作业。长任务保留日志、退出状态和恢复点。
   - **本机驱动/Vulkan 对齐（防 `CUDAExecutionProvider` / `wgpu` 静默退化到 CPU 或 SwiftShader）**：本机当前原生 NVIDIA 驱动已对齐（`620.85.02`），**严禁盲目注入旧版 `ml/build/wave1-615.71.09` 覆盖系统驱动库**；仅在宿主内核驱动与系统 `/usr/lib` 版本失配时才需注入匹配版本的用户态库路径。
   - **远程/虚拟环境 CUDA ORT 校验**：运行 ONNX Runtime GPU 前，须确保 `LD_LIBRARY_PATH` 包含对应 venv 内的 CUDA/cuDNN/torch 共享库路径，并以单行验证 `CUDAExecutionProvider` 实际注册且 `nvidia-smi` 显存上升，禁止静默退回 `CPUExecutionProvider`。
8. **记录实际配置。** 对应运行目录保存脚本版本、依赖、随机种子、数据版本、超参数、输入输出合同与实际设备。各训练器已有的检查点文件名保留，不为统一形式破坏恢复兼容性。
9. **导出前验证与每 4 轮实拍防跑偏体检。** 先检查数值有效、形状、掩码保护和代表性效果，再验证导出模型与训练模型的一致性。性能记录必须注明设备、精度、尺寸、预热与采样；未测不得声称达标。**所有新训练统一在 `epoch % 4 == 0`（Ep 4 / Ep 8 / Ep 12...）不中断训练落盘 `epXX_ema.pt`，1 分钟内离线导出 `epXX_ema.onnx` 并跑全量「专属 50 图验收集 + 191 图实拍参考集」与教师相似度验收（禁抽检替代）及对比图，实现早发现早止损或 Ep 8/12 全绿早停上线；对 `test191` 有效正例 `N >= 20` 的通用人像功能，若 Ep 4/8 出现「50 图 `r ≈ 0.85+` 但 191 `cos >= 0.70` 且 `r < 0.50`」（典型实拍弱正例门控塌缩信号），须立刻预警调参止损，不得等到完训才发现。**
10. **完成后生成两张长图。** 第一张按“原图 / 本次模型输出 / 对齐目标或基准输出”排列；第二张显示原图与两种输出的像素变化，并注明放大倍数。量化误差使用原始像素，不用缩略图、显示映射或差图替代指标。
11. **部署候选独立保存，严禁带病放行。** 全部实拍门槛与端到端检查通过后才复制到 `ml/exports/<task>/`；运行清单、应用配置与输入输出合同同步更新。严禁使用强制覆盖开关放行幅度不达标或存在已知回归的半成品，也不要静默忽略参数、缩小支持域或放宽原有精度门槛。

## 模型评估与回归记录

1. **按功能归档评估脚本。** 每个模型功能在 `ml/eval/<feature>/` 下维护可复用的参数化评估脚本（如 `eval_<feature>.py`），共享的推理、ROI/掩码对齐、指标与制图逻辑抽入 `ml/eval/common.py`。路径一律基于项目根目录或显式 CLI 参数/环境变量解析，禁止硬编码个人绝对路径或单次检查点路径。
2. **统一双层评估入口（`ml/eval/unified_eval.py`）、每模型独立专属 50 图与统一判定标准（缺一不可入库）。**
   - **独立专属 50 图主验收集**：每个现役模型功能必须在 `ml/data/eval_suites/<feature>_50/` 拥有**自己的专属 50 图 `eval_only` 验收集**（约 40 张覆盖多肤色/多光照/多角度的针对性正例 + 10 张高难硬负例，原生 2K 独立种子现生，过 50 图拼图板目视质检，SHA-256 永久写入 `blocked_shas` 零泄漏）。**禁止用通用公共 50 图替代专项功能的独立验收集**，有效正例 `< 15` 时必须标为 `PENDING_50`，严禁判为通过。
   - **Layer 1 — 裸模型对教师全量相似度（专属 50 图为主评 + `example-arw/test/jpg/` 191 图作参考，均全量禁抽检）**：
     - 必须**剥离上游分割/检测漏检**与模型自身误差（单独统计上游有效正例覆盖率，不再把上游漏掩码混算成模型坏掉）；
     - **主评与参考口径**：**以该模型专属 50 图（`<feature>_50`）作为核心主评门禁**，`example-arw/test/jpg/`（191 图）作为实拍域泛化参考（完整输出指标与最差样图，供人工复核与防全局误伤/偏色参考，不因 191 通用棚拍中某专项正例极少或极端浓妆离群而误杀）；
     - **统一判定标准（修图/光流类，以专属 50 图有效正例 `N >= 15` 为主判，不足标 `PENDING_50`）**：
       - **`PASS`**：专属 50 图满足 `cos_med >= 0.85`（`p10 >= 0.70`）、`幅值比 r_med ∈ [0.80, 1.20]`、`静默与硬负例 FP% <= 1.5%`、纯色皮肤直流偏置 `<= 0.10 u8`、`zero_mask == 0.0`、`Erf=0 / BN=0 / IN=0`、ORT 误差 `< 1e-4`（且 191 参考集无明显全局偏色/灾难性误伤）；
       - **`WARN`**：`cos_med ∈ [0.75, 0.85)` 或 `r_med ∈ [0.65, 0.80) ∪ (1.20, 1.35]` 或 `FP% ∈ (1.5%, 3.0%]` 或遗留慢算子，且肉眼无严重偏色/误伤；
       - **`FAIL`**：`cos_med < 0.75` 或 `r_med < 0.65` / `> 1.35` 或反向/死零，或纯负例/静默区出现明显视觉误伤（黑斑、偏色、擦除配饰/嘴唇/素颜等）；
     - 分割/抠图/分类模型按同类统一门禁（`mIoU` / `SAD` / `Sobel Grad` / `Accuracy`）判定；每次自动检出最差 Top-5 离群样本。
   - **Layer 2 — 真实 Rust `pm-sdk` 端到端闭环（统一调 `target/release/examples/render`）**：
     - 携带 App 真实掩码、Refiner 与 GPU 混合，在代表实拍 RAW + 专属 50 图锚点 + Layer 1 最差 Top-5 上实渲 `ORIG | SDK输出 | ×8 差图`，核实无 `SDK_ERROR`、真实肉眼生效、保护区（五官/手部/配饰/背景直线）零破坏；最终放行必须 **Layer 1 与 Layer 2 均通过**。
   - **FAIL 模型标准重训与替换上线闭环（主控可按特殊任务物理本质灵活微调并记录依据）**：
     1. **根因分析**：对 `FAIL`（或重点 `WARN`）模型，先派发 `pie`（`jkl/gpt-6.3-astra`，`--thinking high`）做只读根因深审，结论写入 `docs/internal/` 并登记 `model_registry.sqlite` `model_issues`；
     2. **改进方案与脚本编写**：主控依据 `gpt-6.3-astra` 诊断结论编写针对性改进方案与标准 `ml/tasks/<feature>/` 训练/数据/导出脚本；
     3. **开训前算法评审**：再交由 `pie`（`jkl/gpt-6.3-astra`，`--thinking high`）对完整训练脚本与算法做只读预审，主控复核确认 P0/P1 隐患全清并通过数值/靶点自检后，排队上 GPU 开训；
     4. **双集评分（50 图主评 + 191 图参考）+ 与现役模型同图对比**：完训后跑 `unified_eval.py`（专属 50 图为主评、191 图作参考 + Layer 2 SDK 实渲），评分通过后必须再与 PixelMaster 当前在用模型（`models/...`）做**同图定量 + 目视对比**，**确认有明显净领先且无关键回退**后，才经 `ml/scripts/promote_model.py` 替换接入；无明显优势则保留现役模型不盲换。
   - 所有模型评估统一经 **`ml/eval/unified_eval.py`** 驱动，自动回写 **`ml/data/model_registry.sqlite`** 并刷新 **`ml/eval/unified_scorecard.md`**，禁止再新增各定标准的零散一次性评估脚本。
   - **唯一模型生命周期数据库与上线门禁（`ml/data/model_registry.sqlite`）**：
     - 由 `ml/core/model_registry.py`（6 表：`models`、`model_runs`、`model_artifacts`、`eval_records`、`model_issues`、`deployments`）统一记录每个现役模型的历次训练时间/架构/教师色序/数据快照、导出产物算子体检、双层验收评分、缺陷根因与改进闭环（拦截或 FAIL 必须登记 `model_issues`，后续修复新训 `parent_run_id` 关联闭环），并集成至 `http://127.0.0.1:8765/models` 可视化看板；
     - **严禁手工 `cp` 未验收模型覆盖 `models/`**；所有模型替换上线或回退统一经 **`ml/scripts/promote_model.py`** 执行硬门禁校验（`hygiene_pass == 1`、`eval_records.verdict == 'PASS'`、无未关闭 P0 缺陷、自动备份旧权重与 SHA-256 核验并落账 `deployments`）。
3. **单功能单子代理专注推进，全过程结论落盘。** 针对多功能的逆向调研、缺陷分析与重构修复，必须按**每个功能独立派发专属子代理**（禁止在单个子代理内捆绑调查多项功能导致注意力分散）；所有调研报告、任务台账、量化指标与对比长图均须规范落盘到 `docs/research/`、`docs/internal/` 或 `ml/eval/`。
4. **新训必跑同口径回归与端到端 SDK 闭环。** 每次针对某功能完成新模型训练、导出、算法重构或问题修复后，优先复用 `ml/eval/<feature>/` 下评估脚本执行同图/同门槛对比，并走真实 SDK 渲染管线（含 ROI 裁切、Refiner 掩码、混合策略与预览/导出一致性）验证最终视觉效果，杜绝“裸模型离线指标绿、端到端被后处理误切或 0 效果”。若该功能尚无评估脚本，须先落盘到 `ml/eval/<feature>/` 再运行，不留一次性散落脚本。
5. **每次评估独立留痕。** 评估产物统一写入 `ml/eval/<feature>/records/<run_id>/`，至少包含原始像素计算的 `metrics.json`（记录模型 SHA-256、命令、设备及**专属 50 图集 + 191 图实拍集**双集教师相似度与逐图门槛结果）、人类可读的 `summary.md` 以及两套对比长图（锚点效果/差图 `compare.jpg` + `diff.jpg`，以及最差 Top-5 离群 `worst5_compare.jpg` + `worst5_diff.jpg`，均注明放大倍数）。禁止覆盖历史 `<run_id>` 记录。
6. **固化已知缺陷门槛。** 问题定位后必须把已确认的缺陷指标与痛点样图固化进对应功能的评估脚本中作为永久回归门槛（例如 `face_wrinkles` 的防贴片陡峭度、纯色皮肤直流偏置与脸颊压暗占比、`face_deoil` 的冷白窄高光召回、分档油光幅值、Lab 彩度回补与亮部漫反射误暗占比、`double_chin` 的下巴正面零提亮与真实阴影方向等），新模型须与现役基线逐项对照通过后再部署。
7. **保持本地不提交。** `ml/eval/` 下的评估脚本（尤其含外部参考教师对照的脚本）、对比图与 `records/` 仅用于本地评估与回归，不纳入公共源码提交。

## 桌面自动验收

- 统一入口见 [桌面端自动验收](docs/technical/automated-acceptance.md)。提交桌面、渲染或 SDK 行为变更前执行 `python3 scripts/qa.py fast`，按改动补跑已有的 `window`、`photos`、`runtime` 或 `sweep`。具备本机条件时可用 `daily` 串联执行。发布前用 `full --app <AppImage 路径>` 核对实际产物。
- 交付时列明执行组、失败或未验证项及本机证据。控件注册、数值响应、实际效果与模型验收分别报告。保留原有模型双层验收要求和下方新增测试限制。

## 提交边界

- 可提交：通用训练与网络源码、公共数据获取/预处理代码、模型README、必要的小型任务配置、应用源码和必要测试资源。
- 不提交：图像与标签、外部监督目标及其生成工具、模型权重、检查点、运行清单、评估图、QA快照、日志、缓存、编译产物、内部大JSON、临时总结及开发/迁移/验收/交接记录。使用文档与稳定技术说明分别归入 `docs/user/`、`docs/technical/`；内部资料统一放 `docs/internal/`，不得整目录提交。
- 方法说明放在对应模型README，说明如何自行准备符合合同的数据；不要把本地生成管线或私有材料换名后混入源码。
- 取消版本追踪不等于删除本地材料；整理目录时保留既有数据、检查点和失败证据。
- 提交前检查索引中的文件名、内容、体积与依赖闭包；不能只检查工作区diff，也不能用编码或字符串拼接隐藏不应发布的信息。
- 生产行为或接口变更时执行对应的已有检查；平台支持与性能结论必须有实际证据。退休配置明确报错，不静默重定向。

除用户明确要求，禁止新增或扩写自动化测试，尤其是对测试代码进行测试
