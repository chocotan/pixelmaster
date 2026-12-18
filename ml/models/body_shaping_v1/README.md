# body_shaping_v1

独立、从零初始化或采用离线预训练主干的两通道位移场模型，用预先准备的位移场做监督训练。除历史轻量 conditional U-Net 与 residual IN / SASA 候选外，现役部署版本采用 V6.1 `flow_v61_effnet_sasa_gnfilm` 架构；各版本共用同一外部 ONNX 接口与输入协议 `pm_body_shaping_inputs_v1`。

## 输入与输出

| 名称 | PyTorch / ONNX 类型 | 布局 |
| --- | --- | --- |
| `image` | float32 | `[B, 3, 256, 256]` |
| `skeleton` | float32 | `[B, 14, 256, 256]` |
| `condition` | int64 | `[B]`，每项为 `0`、`1` 或 `2` |
| `flow` | float32 | `[B, 2, 256, 256]` |

仅 batch 维可变，空间尺寸固定为 256。默认架构 `conditional_conv_gn_unet_v1` 的条件是三个独立类别，在网络内部做三类 one-hot，并与 image、skeleton 拼接；类别编号不被当作连续强度，也不额外传入 mask。网络使用标准3×3卷积、GroupNorm、24/48/96/192通道编码器、256通道带空洞卷积的瓶颈与四层跳接解码器；瓶颈扩大感受野以处理跨躯干的整体形变，线性两通道头直接输出flow。没有输入 RGB 残差或输出截断，也不硬编码任一条件对应零位移。

输入协议固定为 `pm_body_shaping_inputs_v1`，由 [body_shaping_inputs.py](../../train/body_shaping_inputs.py) 与对应Rust实现共同定义：源RGB uint8采用sRGB编码值，黑色补边裁成512方形；自有距离覆盖骨架包含13个骨段及核心并集，整数2×2平均到256后转float32 `[0,1]`。这是自有学生特征编码，不声明与外部图像库的抗锯齿逐像素相同。训练样本与应用执行必须使用同一协议，flow反投影保留缩放采样中心的 `−0.25` 校准。14通道语义、三个条件、ROI与flow单位仍须随自备数据清单明确，训练器不生成外部监督、不归一化flow。所有数组必须有限，image/skeleton必须在 `[0,1]`。

## 独立 residual IN / SASA 候选

[body_shaping_sasa.py](../../train/body_shaping_sasa.py) 提供独立的 `BodyShapingSASA`，`forward(image, skeleton, condition)` 与上表及 `pm_body_shaping_inputs_v1` 相同，输出 float32 原始 flow。所有卷积（含三个可训练 depthwise 下采样层）均由 PyTorch 自行随机初始化，不加载其他模型参数。训练器通过 `architecture = "conditional_in_sasa_v2"` 选择此模型；它尚未部署到 App。两种架构保留各自模型参数和恢复合同，不能跨架构续训。

候选采用 64/128/256/512 通道的四级残差编码器。每级先经过 1×1 扩展与 3×3 卷积块，再加上同类残差块的输出，Add 后不激活；卷积块使用 `InstanceNorm2d(eps=1e-5, affine=False, track_running_stats=False)` 与斜率 0.01 的 LeakyReLU。级间采用 3×3、stride 2、padding 1 的 depthwise 卷积。

32×32 瓶颈上的 SASA 使用带 bias 的 1×1 query/key/value 投影，通道分别为 64/64/512。对于每个 sample，先以 query/key 矩阵乘积得到空间关联矩阵，再减去该 sample 全部关联元素的均值并取 sigmoid；value 与其转置相乘后恢复空间布局，以 `x + gamma * mixed` 做残差。没有 softmax、平方根或位置数量归一化，也不跨 sample 求均值。自有标量 `gamma` 初始化为 0：首次反传的 query/key/value 梯度为零是门控预期行为，gamma 本身仍须收到有限且非零的梯度；非零 gamma 时三个投影均可获得梯度。

三类 one-hot 仅在注意力之后拼入瓶颈。解码器保留唯一的 128×128 编码器跳接，采用三次 bicubic 上采样（`align_corners=True`，Keys cubic 系数 −0.75），以裸 3×3 两通道卷积输出，不使用 tanh、gain 或 clamp。当前实际可训练参数数为 **15,766,313**，其中 depthwise 为 4,032，归一化参数为 0。

独立 CPU 合成检查不读取真实样本、已有 checkpoint 或其他模型，且不做优化器训练：

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python3 -m unittest discover -s ml/train -p test_body_shaping_sasa.py -v

CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  BODY_SHAPING_SASA_ONNX_SELF_CHECK=1 \
  python3 -m unittest discover -s ml/train -p test_body_shaping_sasa.py -v
```

第二条命令显式启用自有随机模型的 CPU ONNX opset 17 检查，以标准 ONNX shape inference 确认固定空间 ABI，再检查条件 0/1/2、batch 1/2 的六组合成输入，最大绝对误差门槛固定为 `1e-4`；为实际覆盖注意力计算，仅在这项合成比较中将自有 gamma 置为 0.01。临时模型自动清理，本地报告留在 `ml/qa/body_shaping_v1/sasa_candidate_v1/`。这些检查只证明结构、梯度与随机模型导出一致性，不构成训练收敛、效果或性能验收。

## V6 / V6.1 现役架构 `flow_v61_effnet_sasa_gnfilm`（已部署）

在 V6 ResGN-FiLM 路线（[train_body_shaping_v6.py](../../train/train_body_shaping_v6.py)）的基础上，现役 V6.1（[body_shaping_v61.py](../../train/body_shaping_v61.py) 与 [train_body_shaping_v61.py](../../train/train_body_shaping_v61.py)）采用 `flow_v61_effnet_sasa_gnfilm` 作为已部署架构，在严格保持上表外部 ONNX ABI 不变的前提下解决了 CPU 推理延迟与分条件幅值均衡问题：

- **静态空间 ABI**：输入仍为 `image [B, 3, 256, 256]`、`skeleton [B, 14, 256, 256]`、`condition [B]`（`int64`，0/1/2），输出严格静态形状 `flow [B, 2, 256, 256]`（仅 batch 维动态，由 `StaticSASA32` 固定 32×32 reshape 与标准 ONNX shape inference 保证）。
- **编码器与瓶颈**：离线缓存 EfficientNet-B0 RGB 主干（图内 `ImageNetNorm`）与 17 通道早期融合几何金字塔（`RGB + 14ch skeleton`，宽度 48/96/160）逐级融合，经 32×32 中心化 Sigmoid 全局注意力 `StaticSASA32`（320 通道，64 维 Q/K 投影与零初始化标量 `gamma`）建立跨躯干长程形变关联。
- **双线性 CPU 快速解码路径（Bilinear ResGN-FiLM）**：解码器 `BilinearResGNFiLMDecoder`（224→160→96→64→32→2）以平滑双线性上采样替代原 bicubic Resize，消除 CPU ONNX Runtime 推理瓶颈，配合 GroupNorm + SiLU + 零初始化三类 FiLM 条件调制保留各条件独立形变幅度。推理导出模块（`export_module()`）自动剥离训练期特征对齐投影头，无额外运行时开销。
- **体积与效率**：约 8.19M 参数，INT8 导出候选体积约 **8.64 MB**，4 线程 CPU 典型推理延迟约 44 ms/条件。
- **分条件均衡监督与跨域隔离**：训练按三个条件独立归一化计算活跃位移 EPE、方向余弦与幅值比惩罚（避免小幅值条件欠拟合），合并 ATR、CIHP、LIP、PPR10K 等已获权公共来源的自备监督数据，并按 `group_id` / `source_id` / 原图路径 / 感知哈希严格隔离训练与验证/测试划分。

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_body_shaping_v61.py \
  --architecture flow_v61_effnet_sasa_gnfilm \
  --run-dir ml/runs/body_shaping_v1/my_v61_run
```

## 自备监督数据

使用者负责取得原图、姿态信息和对齐位移监督的使用权限。准备材料放在 `ml/data/models/body_shaping_v1/`，不提交图像、监督包或权重。每个 NPZ 是一个完整样本，必须恰好包含：

- `image`：float32 `[3,256,256]`，CHW。
- `skeleton`：float32 `[14,256,256]`，与 image 使用同一几何变换。
- `condition`：int64 `[1]`，值为 0、1、2 之一；单样本文件不含 batch 维，loader 将其堆叠为 `[B]`。
- `flow`：float32 `[2,256,256]`，在相同空间和约定单位下的对齐监督。

同一 source 的不同条件可以是多个文件，但必须拥有不同的 `id` 并留在同一 split。`source_id` 标识真正独立的原图，不能用裁片、条件或重复副本冒充独立原图。`group_id` 应覆盖同一人物、拍摄组或其他需要隔离的关联样本。

manifest 的 `path` 相对 manifest 所在目录解析；也接受显式路径，但解析后的 manifest、NPZ、配置和所有运行输出都必须位于本项目的 `ml/` 内。示意合同如下，实际数据必须满足来源数量门槛：

```json
{
  "schema": "body_shaping_v1",
  "items": [
    {"id": "train_a_c0", "source_id": "source_a", "group_id": "person_a", "split": "train", "path": "samples/train_a_c0.npz"},
    {"id": "val_b_c1", "source_id": "source_b", "group_id": "person_b", "split": "val", "path": "samples/val_b_c1.npz"},
    {"id": "test_c_c2", "source_id": "source_c", "group_id": "person_c", "split": "test", "path": "samples/test_c_c2.npz"}
  ]
}
```

只接受 `train`、`val`、`test`；train 与 val 必须非空，test 可留待独立评估。训练器不随机拆分数据，test 不参与模型选择。它拒绝重复 id、重复文件路径，以及跨 split 复用 group_id 或 source_id。在初始化设备之前，逐一检查所有 split 的 NPZ 类型、尺寸、有限值与 condition，计算 manifest 和所有样本内容的 SHA-256；每次取样还检查文件未被改写。完整预检需要读取整个数据集。

正常训练要求 **train 至少有 10,000 个不同 source_id**。默认配置的门槛是硬约束，CLI 或配置不能静默降低。修改标签不能替代真实的来源独立性检查。

## 训练与恢复

从仓库根目录执行，明确选择空闲且获准使用的设备。下面仅为命令说明，运行前自行检查资源；CPU 检查不会自动选择 GPU。

```bash
python3 ml/train/train_body_shaping.py \
  --manifest ml/data/models/body_shaping_v1/prepared/manifest.json \
  --run-dir ml/runs/body_shaping_v1/my_run \
  --device cpu --batch 8 --workers 4 --epochs 60
```

配置入口默认仍是 `ml/config/body_shaping_v1/train.json`，省略 `architecture` 时保持 `conditional_conv_gn_unet_v1`。新正式 SASA 配置为 `ml/config/body_shaping_v1/train-sasa-v2.json`：60 epochs、seed 71、batch 4，其余数据门槛、损失、学习率与验证阈值沿用原配置。配置不选择 GPU 或训练精度，由实际运行的 CLI 显式指定，例如在确认空闲且获准的 GPU 上：

```bash
python3 ml/train/train_body_shaping.py \
  --config ml/config/body_shaping_v1/train-sasa-v2.json \
  --manifest ml/data/models/body_shaping_v1/prepared/manifest.json \
  --run-dir ml/runs/body_shaping_v1/my_sasa_run \
  --device cuda:0 --precision bf16
```

CLI 的 `--architecture` 也可显式选择上述两种架构；未知值直接报错。共享 builder 是 `build_body_shaping(architecture=DEFAULT_ARCHITECTURE)`，SASA 按需导入。`checkpoint_architecture(metadata)` 从 checkpoint/metadata 的 `contract.architecture`、`architecture` 或 `actual_architecture` 读取并校验一致性，仅在这些字段均缺失时识别为旧 U-Net，不猜测其他架构。

CLI 可覆盖相应超参数。默认损失为 `mean(abs(pred-flow)) + 0.2 * gradient_error`，梯度项比较预测和目标的一阶差分，避免把合法的目标形变当作平滑噪声。默认 `--precision fp32`，CPU 可用；显式 `--device cuda:<index> --precision bf16` 仅在所选 CUDA 设备的 `torch.cuda.is_bf16_supported()` 为真时接受。BF16 只对训练 forward 使用 CUDA autocast，loss 转回 FP32，验证、指标和 ONNX 导出保持 FP32；模型权重和 AdamW 状态保持 FP32，不使用 GradScaler，不改变 TF32 设置。没有随机数据增强；所有几何与条件对齐由数据准备完成。

学习率固定为 `base_lr * 0.1 ** (epoch // 30)`，epoch 从 0 计：0..29 使用 base_lr，30..59 使用 0.1 倍，60..89 使用 0.01 倍，之后继续同一规则。每个 epoch 开始（包括中途恢复）重设实际学习率；延长总 epochs 不重置 schedule。`precision` 和 `lr_schedule = {"step_size": 30, "gamma": 0.1}` 写入恢复合同、实际运行配置和 checkpoint，train_step 日志记录实际 `lr`。在已确认空闲并通过 `CUDA_VISIBLE_DEVICES` 隔离的获准 GPU 上，可将示例设备/batch 改为 `--device cuda:0 --precision bf16 --batch 16`。

`run-dir` 必须是 `ml/runs/body_shaping_v1/` 下的新运行目录，已经存在即拒绝。运行记录包含每次启动的实际参数、源码快照与摘要、配置、数据哈希、随机种子、依赖、设备信息，追加的 `train.log` / `metrics.jsonl`，退出状态 `status.json`，以及原子写入的 `checkpoint_last.pt` / `checkpoint_best.pt`。失败会记录异常；SIGINT/SIGTERM 尽可能保留最后完整优化步骤。SIGKILL、断电或磁盘错误仍可能丢失最近一次定期保存之后的步骤。并发启动同一目录会被 `.training.lock` 拒绝；只有确认旧进程已经退出，才能清理硬中断遗留的锁。

```bash
python3 ml/train/train_body_shaping.py \
  --manifest ml/data/models/body_shaping_v1/prepared/manifest.json \
  --run-dir ml/runs/body_shaping_v1/my_run \
  --device cpu --batch 8 --workers 4 --epochs 80 --resume
```

`--resume` 只恢复当前 run 内的 last checkpoint。恢复模型、优化器、随机状态、epoch、下一批次位置和最佳验证 EPE。每个 epoch 使用由 seed/epoch 确定的训练排列，不重新划分数据；中途恢复不会重跑已完成批次。数据哈希、模型/训练/输入协议源码、损失与关键训练参数（含 architecture、precision、固定 LR schedule）必须一致，否则要求新建 run。每次尝试与 checkpoint 保存实际 `actual_architecture`、所选架构源码 SHA-256 和 `config_sha256`；SASA 的源码集合额外包含 `body_shaping_sasa.py`。训练、恢复和本 run 的 best 导出都使用同一 builder 与 checkpoint 架构，不将旧 metadata 静默切换为 SASA。旧架构仍可单独加载，但源码摘要变化不会绕过已有的严格恢复检查。可增加总 epochs 或 debug 总 steps，并可调整 workers/显式设备。checkpoint 是本地可信的 PyTorch 文件，不应从不可信来源加载。

调试小数据必须显式指定步数上限，降低门槛还须显式指定 minimum-sources：

```bash
python3 ml/train/train_body_shaping.py \
  --manifest ml/data/models/body_shaping_v1/debug/manifest.json \
  --run-dir ml/runs/body_shaping_v1/debug_example \
  --device cpu --batch 1 --workers 0 --epochs 1 \
  --max-steps 2 --minimum-sources 1
```

任何 `--max-steps`（别名 `--maxsteps`）运行都标为 **debug**，不能报告为正式训练。上限指该 run 累计的优化器步骤数；恢复时须保留 debug 模式并提高上限才能继续。训练器不会把 debug checkpoint 转成正常训练结果。

验证日志中的 `EPE` 是两通道误差的逐像素欧氏长度均值；`active_EPE` 只计目标位移长度超过 `active_threshold` 的像素；`identity_EPE` 和 `identity_active_EPE` 使用零位移作为基准；`gradient_error` 是两个方向差分的平均绝对误差。空 active 区域记为 JSON null。指标在原始 256×256 数值上计算，单位随数据合同，不使用缩略图或显示映射。best checkpoint以val `selection_score = EPE + active_EPE` 选择；没有活跃像素时后项为0。它同时约束整体和实际形变区域，不能仅靠大面积近零背景取得最佳记录，也不宣称已经达到效果/速度门槛。

## ONNX 候选

训练时加 `--export`，或对相同 run 使用 `--resume --export-only`（其余关键参数保持一致）。导出器只加载本 run 的 best checkpoint，并按其 metadata 构造对应架构；在 CPU 上导出 opset 17，对未发布 graph 执行标准 ONNX shape inference 并保存，再检查 ONNX 结构、固定 `[B,2,256,256]` ABI、内部 OneHot、权重/输出有限性，并以 CPU ONNX Runtime 对比 PyTorch，覆盖条件 0/1/2 与 batch 1/2。所有检查的最大绝对误差必须 **≤ 1e-4**；超过即报错，不放宽门槛。

通过检查后写入 `run-dir/exports/body_shaping_v1_step_<step>.onnx` 和包含 `actual_architecture` 的对应 JSON 验证报告，拒绝覆盖同名候选。debug 候选也仅用于接口检查，不是质量合格的部署模型。导出数值一致性不等于效果验收：正式训练之后仍需独立评估并生成原图/本次输出/对齐目标的长图，以及注明放大倍数的像素变化长图。部署候选只在审核这些证据和真实设备测试后，另行复制到 `ml/exports/body_shaping_v1/`；此入口不修改应用模型清单或部署路径。

## CPU 单元检查

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  python3 -m unittest discover -s ml/train -p test_body_shaping.py -v
```

测试将 PyTorch CPU threads 固定为 2，使用 `ml/` 内自动清理的合成夹具，覆盖数据拒绝、泄漏、来源门槛、条件通路、损失/指标、两种架构选择/恢复合同拒绝、旧 U-Net 相同种子的精确初始化与输出、TinyFlow 的两架构保存/续到第 2 步/own-best 导出派发、epoch 29/30/59/60 的学习率、epoch 30 逐批次精确恢复和两架构 CPU ONNX parity；不启动正式训练或加载外部模型。它们不代替真实数据、正式收敛和目标硬件验收。真实学生 BF16 单步自检是单独显式启用的 synthetic/debug 测试，只允许隔离的获准 A4000 UUID，默认 CPU suite 跳过该项。
