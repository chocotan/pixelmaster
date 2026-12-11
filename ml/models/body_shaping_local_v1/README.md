# body_shaping_local_v1

独立、从零初始化的 11 类局部分割学生。网络不加载其他任务的权重；训练只读取使用者自行准备、拥有使用权限的对齐 RGB 图像与 11 类标注。当前入口不连接应用，不自动准备数据、下载材料或部署模型。

## 固定接口与网络

| 名称 | 类型 | 布局与范围 |
| --- | --- | --- |
| `image` | float32 | `[B,3,512,384]`，RGB、CHW、sRGB 编码值除以 255，范围 `[0,1]` |
| `logits` | float32 | `[B,11,512,384]`，未经 softmax/argmax 的原始 logits |

仅 batch 维可变，B ≥ 1；空间尺寸固定，高 512、宽 384。模型内部固定进行逐 RGB 通道标准化：mean = `[123.675,116.28,103.53]/255`，std = `[58.395,57.12,57.375]/255`。输入端不得重复标准化或交换 RGB 通道。ID 图由 logits 沿通道 argmax 得到，ID 范围 `0..10`，不把 logits 当成位移场或直接当成编码 mask。

网络为四次下采样的 U-Net：编码器宽度 24/48/96/192，瓶颈宽度 256，对称的四层跳接解码器和 11 通道线性输出头。每个块是两次标准 3×3 卷积、8 组 GroupNorm 和 LeakyReLU(0.1)，下采样用 2×2 max-pool，上采样为 nearest。无共享权重或预训练初始化。

类别编号不能直接套用其他标注体系。本任务的局部材料合同按成对区域消费：1/3 为上臂，2/4 为前臂，5/6 为手，7/9 为大腿，8/10 为小腿；当前不将每对的两个 ID 命名为人体左/右，侧别由同图姿态关联。**ID 0 是其余区域，包含躯干、头部和背景；`mask > 0` 不是整个人物前景。** 腰、颈及背景保护须使用独立的人物解析/几何材料，不能用这 11 类替代整体人体掩码，也不能用已有 29 类图冒充本模型输出。使用者须保留原类别定义、缺失类别和标注范围。任何左右翻转须同步变换有证据的类别与坐标；训练器本身不执行增强。

## 自备监督数据

图像、标签、manifest 与来源/权限/预处理记录放在 `ml/data/models/body_shaping_local_v1/`，不提交图像、标注包、检查点或评估结果。每个 NPZ 必须恰好包含：

- `image`：float32 `[3,512,384]`，RGB01，所有数值有限且位于 `[0,1]`。
- `mask`：int64 `[512,384]`，对齐的原始类别 ID `0..10`。不接受乘 10 的编码图、概率图、29 类图或其他尺寸。

输入协议固定为 `pm_body_shaping_local_inputs_v1`，由 [body_shaping_local_inputs.py](../../train/body_shaping_local_inputs.py) 与 Rust 对应实现共同定义：连续 bbox 向零截断并裁到图像边界，保留人体矩形，直接 half-pixel 双线性采样为 384×512；裁片内 clamp、double 权重、half-up uint8 后转 RGB01。不沿用 flow 的 1.25 倍正方形 ROI，也不从 256 图放大。推理的 ID 图 nearest 回到保持长宽比且最大边≤512的 mask；源坐标映射使用逐轴实际比例，避免整数尺寸取整后的横纵尺度不等。该自有协议经 Python/Rust 逐值校准，不声明与外部图像库采样位级相同。标签缩放须保持离散 ID，图像与 mask 必须对齐，来源、alpha 与色彩处理仍须记录。

manifest 的 `path` 相对 manifest 所在目录解析，也可使用显式路径。所有路径解析与符号链接解析后都必须留在本项目 `ml/` 中。

```json
{
  "schema": "body_shaping_local_v1",
  "items": [
    {"id": "crop_a", "source_id": "original_a", "group_id": "person_a", "split": "train", "path": "samples/crop_a.npz"},
    {"id": "crop_b", "source_id": "original_b", "group_id": "person_b", "split": "val", "path": "samples/crop_b.npz"},
    {"id": "crop_c", "source_id": "original_c", "group_id": "person_c", "split": "test", "path": "samples/crop_c.npz"}
  ]
}
```

`source_id` 必须代表真正独立的原图。同一原图的裁片、条件、复制和派生版本保留相同 source_id，不能计作新增原图。`group_id` 用于隔离同一人物、拍摄组或其他关联材料；同一 source/group 只能出现在一个 split。训练器拒绝重复 ID、重复解析后路径、跨 split 的 source/group、非法 split，以及所有 split 中的非法 NPZ。train/val 必须非空，test 可选；test 不用于选模。不自动随机划分数据。

正式训练的 train 至少需要 **10,000 个不同 source_id**，准备目标是 **30,000 个不同训练原图**。CLI 和配置不能在正式训练中降低硬门槛。计数只能校验声明的 ID，来源真实性和关联组划分仍需使用者验证。预检在初始化模型或训练设备前读取全部 split 的文件、计算 manifest 和数据内容 SHA-256；每次取样也校验文件未被改写。

## 训练、日志与恢复

从仓库根目录执行。运行前检查设备占用、RAM 和磁盘；设备必须显式指定 `cpu` 或 `cuda:<index>`。

```bash
python3 ml/train/train_body_shaping_local.py \
  --manifest ml/data/models/body_shaping_local_v1/prepared/manifest.json \
  --run-dir ml/runs/body_shaping_local_v1/my_run \
  --device cpu --batch 4 --workers 4 --epochs 60
```

默认配置位于 `ml/config/body_shaping_local_v1/train.json`，不含 architecture 时明确使用原 `local_standard_conv_gn_unet_v1`（`BodyShapingLocalUNet`）；原配置不变。新正式配置 `ml/config/body_shaping_local_v1/train-hybrid-v2.json` 选择 `local_mobile_axial_hybrid_v2`（`BodyShapingLocalHybrid`），固定 seed 71、60 epochs、batch 8、workers 8，保持原学习率、损失和来源门槛。通过 `--config` 选择，batch/workers 按获准设备资源用 CLI 覆盖；device/precision 由 CLI 指定，新配置不指定 precision。也可在未声明 architecture 的配置下使用 `--architecture`；与已声明的配置冲突或使用未知名称即拒绝。两种架构均从自有随机初始化开始。

CLI 可覆盖同名训练参数。使用 AdamW，默认 lr `3e-4`、weight_decay `1e-4`。损失为 `CE + 0.5 × foreground_Dice_loss`。CE 为全像素 11 类交叉熵；Dice 对 softmax 的 ID 1..10 逐类汇总 batch 和空间维，使用 `1e-6` 平滑后平均，ID 0 不参与 Dice 项。这里的 foreground 是损失中排除 ID 0 的定义，不补充其他类别语义。CUDA 训练沿用关闭 TF32 的设置。

默认 `--precision fp32`，CPU 可用。显式 `--device cuda:<index> --precision bf16` 仅在所选设备的 `torch.cuda.is_bf16_supported()` 为真时接受；BF16 CUDA autocast 只包住训练 forward，logits 随后转 FP32 计算 CE/Dice。验证、指标、ONNX、模型权重和优化器状态保持 FP32，不使用 GradScaler。在已确认空闲并通过 `CUDA_VISIBLE_DEVICES` 隔离的获准 GPU 上，可将示例设备/batch 改为 `--device cuda:0 --precision bf16 --batch 16`。

学习率固定为 `base_lr * 0.1 ** (epoch // 30)`，epoch 从 0 计：0..29 为 base_lr，30..59 为 0.1 倍，60..89 为 0.01 倍，之后继续同一规则。epoch 开始（包括中途恢复）重设实际 lr；增加总 epochs 不重置 schedule。precision 与 `lr_schedule = {"step_size": 30, "gamma": 0.1}` 写入恢复合同、实际运行配置和 checkpoint，train_step 记录实际 `lr`。

新运行只允许创建 `ml/runs/body_shaping_local_v1/<run_id>/`，目录已存在即拒绝；不会自动加载旧模型。每次尝试保留实际参数、对应架构的源码快照和 SHA（hybrid 增加其网络源码）、配置及其 SHA-256、`actual_architecture`、依赖版本、随机种子、数据哈希、固定接口、参数量和实际设备。checkpoint 同步保存 `actual_architecture`、`contract.architecture`、源码 SHA 和 `config_sha256`。运行目录保存追加的 `train.log` / `metrics.jsonl`、`status.json`、原子写入的 `checkpoint_last.pt` / `checkpoint_best.pt`。日志来自本次实际优化和验证，不预填质量结果。

验证在原始 512×384 像素上累计全数据混淆矩阵，输出：

- `per_class_IoU`：按 ID 0..10 索引的 11 个 IoU；交并集均为空的类别为 JSON null。
- `mIoU`：所有非 null 类别 IoU 的平均，包括 ID 0；仅预测出现的类别也计入，IoU 为 0。
- `class5_IoU` / `class6_IoU`：分别报告两个 ID 的 IoU。
- `hand_IoU`：把 ID 5 和 6 合并为一个集合后的二值 IoU；两者互相误分仍影响各自 IoU，但不影响这个集合指标。此指标不指定左右。
- `pixel_accuracy`：全体像素正确率，另附像素数、样本数、混淆矩阵与验证损失。

best checkpoint 只按 val mIoU 越高越好选择。train 步骤报告 CE、Dice 与总损失；test 不参与选模。

```bash
python3 ml/train/train_body_shaping_local.py \
  --manifest ml/data/models/body_shaping_local_v1/prepared/manifest.json \
  --run-dir ml/runs/body_shaping_local_v1/my_run \
  --device cpu --batch 4 --workers 4 --epochs 80 --resume
```

`--resume` 只读取当前 run 的 `checkpoint_last.pt`，恢复模型、优化器、Python/NumPy/Torch 与当前 CUDA 设备的 RNG、epoch、下一批次位置、累计步数及最佳验证值。每个 epoch 的样本顺序由 seed/epoch 固定，中途恢复不重跑已完成批次。统一使用 `build_model(architecture: str = ARCHITECTURE_V1)` 创建模型；`architecture_from_metadata(metadata)` 检查 checkpoint/attempt 中的实际架构、contract/args 声明和源码清单一致。旧记录完全缺失架构字段时识别为原 v1；未知、冲突、hybrid 源码却缺少对应架构声明，以及跨架构恢复均拒绝。源码 SHA 检查仍严格执行，旧源码的运行不能借此绕过源码不一致。数据哈希、模型/训练源码哈希、损失、batch、seed、来源门槛、precision、固定 LR schedule 及 debug 状态必须一致；新 checkpoint 的配置 SHA 也必须一致，不一致须新建 run。总 epochs/debug 累计步数可通过 CLI 提高，workers 和显式设备可调整；跨设备不保证位级一致。只加载自己可信的本地 PyTorch checkpoint。

失败与 SIGINT/SIGTERM 记录退出状态，尽可能保存最后完整优化步骤；部分执行的更新不覆盖有效 checkpoint。SIGKILL、断电和磁盘失败仍可能丢失最近一次持久化之后的步骤。`.training.lock` 拒绝同 run 并发写入；确认旧进程已退出后才可人工清理硬中断遗留锁。

小数据必须显式指定 debug 总步数；只有 debug 才允许降低来源门槛：

```bash
python3 ml/train/train_body_shaping_local.py \
  --manifest ml/data/models/body_shaping_local_v1/debug/manifest.json \
  --run-dir ml/runs/body_shaping_local_v1/debug_example \
  --device cpu --batch 1 --workers 0 --epochs 1 \
  --max-steps 2 --minimum-sources 1
```

`--max-steps`（别名 `--maxsteps`）表示该 run 的累计优化器步数上限。日志、状态、checkpoint 合同都标记 debug，不能转为正式运行或宣称正式收敛。

## ONNX 候选与验证

训练时加 `--export`，或对同 run、相同训练合同使用 `--resume --export-only`。训练、恢复和导出均按 metadata 选择同一模型类；入口只导出本 run 的 best checkpoint，不用 last 权重代替 best：opset 17，输入 `image`，输出 `logits`，动态 batch，固定空间和 float32 类型。当前 Rust `BodyShapingLocalV1` 执行器接收这 11 通道 float logits 并在 Rust 内执行首次最大值 ArgMax；ONNX 不改成 int64 类别接口，也不加入 ArgMax。检查图结构、标准 shape inference 后的固定 ABI 和权重有限性，在 CPU ONNX Runtime 对比 PyTorch，覆盖 batch 1/2 的随机 RGB01 输入及 batch 2 的渐变/棋盘输入。每项最大绝对误差必须 **≤ 1e-4**；超限立即拒绝，不放宽门槛，也不留下已命名的候选。

通过后只写入 `run-dir/exports/body_shaping_local_v1_step_<step>.onnx` 与 JSON 校验报告（含实际模型类对应的 `actual_architecture`、源码 SHA 和配置 SHA），拒绝覆盖同名文件。不会复制到部署目录或修改应用模型清单。debug 导出报告继续标记 debug，数值一致性不代表分割质量合格。

正式训练后的独立评估仍须记录代表性类别、ID 5/6、遮挡和边缘效果，并按项目规范输出两张长图：原图/本次输出/对齐目标，以及注明放大倍数的像素变化。原始像素上的指标不能用缩略图或显示映射代替。此训练入口不生成这些验收图，也不声称已达到质量、速度或平台支持门槛。

## local11 混合注意力架构

[body_shaping_local_hybrid.py](../../train/body_shaping_local_hybrid.py) 提供 `BodyShapingLocalHybrid`，现通过上面的 selector 接入同一训练器和新正式配置。它只定义通用网络与自有随机初始化，不读取外部权重或私有材料，不连接应用。监督仍须由使用者自行准备并拥有使用权限，类别 `0..10` 沿用本页原语义。

`forward(image)` 与当前 dataset、`pm_body_shaping_local_inputs_v1` 和 Rust 执行器使用相同外部 ABI：float32 RGB01 `[B,3,512,384]`，有限值、范围 `[0,1]`，B ≥ 1，空间尺寸固定。候选在图内、进入 stem 前执行恰好一次固定 ImageNet 标准化：`(image - mean) / std`，mean = `[0.485,0.456,0.406]`，std = `[0.229,0.224,0.225]`；两组公开标准值存为非训练 float32 buffer，不是外部模型权重。**调用方不得重复标准化。** 这与 uint8 RGB 的 `(RGB255 - [123.675,116.28,103.53]) / [58.395,57.12,57.375]` 在数学上等价；合成测试遍历三个通道的全部 256 个 u8 值，允许 float32 运算顺序导致的绝对误差 ≤1e-6。输出为 float32 `[B,11,512,384]` 原始 logits，不包含 softmax/ArgMax 分类头。当前输入协议、训练源、Rust 接口和数据合同无需变更。

结构为 16 通道、3×3 stride-2 HardSwish stem，随后 9 个 mobile bottleneck；每块始终保留 expand 1×1、depthwise、可选两卷积 SE、project 1×1，包括 expand 通道数等于输入的首块。

| 输入 → expand → 输出 | DW kernel / stride | SE 缩通道 | 激活 |
| --- | --- | --- | --- |
| 16 → 16 → 16 | 3 / 1 | 4 | ReLU |
| 16 → 64 → 32 | 3 / 2 | 无 | ReLU |
| 32 → 96 → 32 | 3 / 1 | 无 | ReLU |
| 32 → 128 → 64 | 5 / 2 | 32 | HardSwish |
| 64 → 240 → 64 | 5 / 1 | 60 | HardSwish |
| 64 → 384 → 128 | 5 / 2 | 96 | HardSwish |
| 128 → 384 → 128 | 5 / 1 | 96 | HardSwish |
| 128 → 768 → 192 | 5 / 2 | 192 | HardSwish |
| 192 → 768 → 192 | 5 / 1 | 192 | HardSwish |

SE 使用全局均值、reduce 1×1、ReLU、expand 1×1 和 `clip(x/5+0.5,0,1)`；5 个同通道 stride-1 mobile 块有残差。第 7 个 mobile 块后、进入最后两块前，在 128@32×24 上加入 3 个混合注意力块；最后在 192@16×12 上再加入 3 个。

每个混合块有 12 个卷积。attention 先用 DW3 stride-2 缩到 16×12 或 8×6，再计算 Q/K=C、V=2C；8 heads 的 dQ 为 16/24，dV 为 32/48。沿宽/高求均值后分别执行 row/column `softmax(QKᵀ/√dQ)V`，softmax 沿 key 轴；Q/K 各有独立的新初始化行、列位置表。row/column 输出先 ReLU6 后投影为 2C，与 V 相加后再 ReLU6、投影到 C、`clip((x+3)/6,0,1)`；该门控乘以 concat(Q,K,V) 的 DW3→ReLU6→PW 分支，双线性恢复后残差相加。MLP 是 PW→DW3→ReLU6→PW，宽度 128→256→128 / 192→768→192，残差在整个 MLP 外，无额外 DW 内部残差。

三尺度融合为 `E(low) * sigmoid(A(up(middle))) * up(sigmoid(B(high))) + up(E2(high))`，对齐到 256@64×48；注意 middle 在卷积和 sigmoid 前上采样，high 门控在 sigmoid 后上采样。输出头为无 bias 的 depthwise 1×1(256)→ReLU→1×1(256→11)，双线性恢复到 512×384，并保留一次同尺寸双线性输出。全部 11 次 Resize 都用 `bilinear, align_corners=False`，对应 half-pixel 采样。

本次候选训练设计选用 98 处 `Conv(bias=False)+BatchNorm2d`，BN 的 affine 与 running statistics 均用自有默认初始化，不宣称恢复原训练归一化状态。其余 22 个卷积中，14 个 SE 卷积、6 个 MLP depthwise 和分类头有 bias，输出 fuse 的 depthwise 1×1 无 bias。共 **120 Conv（92 普通、28 depthwise）、5,882,875 个可训练参数**，其中 **24 张位置表、37,632 参数**；没有为凑参数量添加层。只依赖 PyTorch，不要求 mmcv/timm。

合成测试只做 CPU 前反传和数值检查，不执行优化器步骤、真实训练、外部模型推理或真实数据评估：

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python3 -m unittest discover -s ml/train -p test_body_shaping_local_hybrid.py -v
```

覆盖每个卷积槽、精确参数量、关键尺度、5 个 mobile 残差、完整 batch=2 的有限前反传、全部位置表梯度、独立逐 head 的 row/column 数学参照、SE 门控斜率、激活位置、融合上采样顺序、已知单像素 half-pixel 对齐、原始 11 logits、逐样本/逐通道非法输入拒绝和 RGB01 端点。stem hook 检查实际输入恰为一次标准化结果，防止遗漏或重复处理，并校验全部 u8 值的等价浮点误差。默认跳过随机 ONNX 自检；显式设置 `PM_LOCAL_HYBRID_ONNX=1` 后，使用自有随机参数导出 opset 17，在 CPU ONNX Runtime 上校验固定 float ABI、动态 batch=1/2、图内唯一的输入减均值/除标准差链及固定 buffer、11 个 linear/half_pixel Resize、无 ArgMax，最大绝对误差必须 ≤1e-4。临时导出只保留在 `ml/build/` 内并自动清理。合成检查通过不代表分割质量或 mIoU 达标；接入训练器也不代表已正式训练或部署。

## 纯 CPU 检查

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  python3 -m unittest discover -s ml/train -p test_body_shaping_local.py -v
```

测试固定 Torch threads 为 2，只使用合成输入，临时文件全部放在 `ml/build/` 并自动清理。覆盖数据类型/形状/值域、分组泄漏、独立来源门槛、内容冻结、网络标准化与反传、CE/Dice、精确混淆矩阵指标、debug/precision/schedule 合同、epoch 29/30/59/60 学习率、epoch 30 中途恢复重设学习率、随机状态/优化器/逐批次恢复、失败恢复，以及两种学生的 CPU ONNX parity 和超限拒绝。另校验旧 v1 直接构建与 factory 在同 seed 下参数/输出逐值相同、新配置选择、缺失/未知/冲突架构与源码 metadata、双向跨架构 resume 拒绝、实际 trainer 的 Tiny factory 分派和 own-best/export-only 权重选择。优化器调度与分派测试用小型合成网络；不启动正式学生训练，不依赖外部模型、私有源码归档或私有数据准备工具。真实学生 BF16 单步自检需单独显式启用，只允许隔离的获准 A4000 UUID，并始终标记 synthetic/debug；默认 CPU suite 跳过该项。
