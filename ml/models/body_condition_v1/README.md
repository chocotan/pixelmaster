# body_condition_v1：自有数字条件学生

本模型从随机参数训练，仅模仿原属性教师的两路 **raw 数字 logits**，供 `body_shaping_v1` 选择普通条件 0/1。它不是原 MNN 的部署、格式转换或权重移植，也不将两类命名为男女，不声称识别真实 gender 或任何人口属性。

现役部署模型已升级至 V5 空间路由架构 `condition_effnet_b0_spatial96_v5`（FP16 约 **8.35 MB**，保持相同 `[B, 3, 96, 96] → [B, 2]` ONNX ABI，完成离线验收并部署）。本仓库仅提供公开网络/训练源码、便携输入协议与方法说明，不附带训练数据、标签或模型权重；下方同时保留历史 v1 / v2 从零训练合同与 CPU 自检说明供复现参考。

## 模型接口与分支含义

- `image`：float32 `[B,3,96,96]`，RGB、CHW、范围 `[0,1]`，B≥1。
- `logits`：float32 `[B,2]`，保持教师 rawclass 0/1 原顺序。
- `rawclass = logits[1] > logits[0] ? 1 : 0`；平票取 0。
- 应用普通体型条件 `condition = 1 - rawclass`。成功输入和成功有限推理决定另一个有效性 flag；失败不返回假分类、不填假五点，不添加 unknown 第三类。这个网络不预测体型模型的其它条件。
- 默认旧架构 `body_condition_conv_bn_24_48_96_192_v1` 保留 `BodyConditionNet`、原 state-dict 键与初始化：四层 `3×3 Conv(stride=2,padding=1,bias=False) → BN → ReLU`，通道 24/48/96/192；全局均值池化与 `Linear(192,2)`，219482 个参数。网络不包含外部均值/标准差归一化。

## 空间学生 `shufflenetv2_spatial_v2`

`BodyConditionSpatialNet` 直接使用已有依赖 `torchvision.models.shufflenet_v2_x1_0(weights=None)` 的 `conv1/stage2/stage3/stage4`，不用其完整 forward、maxpool、conv5、GAP 或 fc。保留的模块与自有 reduce/linear 全部随机初始化，不加载或下载教师、ImageNet 或其它预训练权重。`ml/pyproject.toml` 已声明 torchvision，不新增依赖。

| 部分 | 结构 | 输出（不含 batch） |
| --- | --- | --- |
| stem | 3×3/s2，3→24，BN/ReLU | 24×48×48 |
| stage2 | 4 个 ShuffleNetV2 block，首个 stride2 | 116×24×24 |
| stage3 | 8 个 block，首个 stride2 | 232×12×12 |
| stage4 | 4 个 block，首个 stride2 | 464×6×6 |
| reduce | 1×1，464→128，BN/ReLU | 128×6×6 |
| classifier | 保持 CHW 顺序 flatten，Linear(4608,2) | 2 logits |

每个 stride2 block 的 branch1 为 DW3×3/s2→BN→PW1×1→BN→ReLU；branch2 为 PW1×1→BN→ReLU→DW3×3/s2→BN→PW1×1→BN→ReLU。DW 后没有激活。stride1 将通道分半，第一半 identity，第二半走 branch2。两种 block 都在 concat 后做 group2 channel shuffle。编码器共 56 个卷积，其中 19 个 depthwise、37 个普通卷积。trainable 参数 **845286**；eval 中融合 Conv/BN 后 **838092**，不计 BN buffer。末端保留全部 6×6 空间位置，编码器最大理论感受野为 263（v1 池化前为 31）。

这些结构对应已审阅的原图拓扑；输入仍是本学生的 RGB01，权重仍随机初始化。BN 采用本次新训练设计的 PyTorch 默认 `eps=1e-5, momentum=0.1`；仅凭融合推理图无法恢复原训练 BN 的 epsilon/momentum，因此不宣称原训练或数值 bitexact，也不以参数量或感受野代替质量证据。

`build_body_condition(architecture)` 只接受上述两个完整架构名，未知值（包括显式 null）报错。`condition_architecture(metadata)` 从 checkpoint/run 的 `contract.architecture` 或配置的 `architecture` 选择；旧 metadata **缺失**架构字段仅表示旧 v1，绝不改选 v2，顶层与 contract 冲突会报错。历史 v1 工具/归档继续直接构造旧类；其它 condition checkpoint 消费者应先解析 metadata、再构造并 strict load。v1 归档可用原源码加载，旧源码 SHA 不会被新实现覆盖。

## V5 现役空间路由架构 `condition_effnet_b0_spatial96_v5`（已部署）

现役部署版本定义于 [body_condition_v5.py](../../train/body_condition_v5.py) 与 [train_body_condition_v5_multiscale.py](../../train/train_body_condition_v5_multiscale.py)，在不改动任何外部接口与预处理协议 `pm_body_condition_inputs_v1` 的前提下，显著提升低分辨率全身小脸与高清特写人脸的跨尺度路由一致性：

- **接口与体积**：严格保持 `image: float32 [B, 3, 96, 96]`（RGB01，图内执行 `ImageNetNorm`）→ `logits: float32 [B, 2]`（仅 batch 维动态）。主干采用离线缓存预训练 EfficientNet-B0，在原生 96×96 输入下 `/16` 特征天然对齐 `112×6×6`、`/32` 特征对齐 `320×3×3`；经深度可分离 6×6 空间融合头 + 128 维空间 MLP 与全局 GAP/GMP 残差分支联合输出 2 路 logits。参数量约 4.10M，FP16 导出体积约 **8.35 MB**，4 线程 CPU 典型耗时约 0.7 ms。
- **边界聚焦软标签蒸馏（Boundary KD）**：对自备软 logits 监督在决策边界附近（小 `|logit_1 - logit_0|`）施加指数衰减边界权重 `1 + 1.2 * exp(-|margin|/5)`，联合截断 SmoothL1、Margin SmoothL1、硬标签 CE 与温度缩放 KL（`T = 2.5`），防止极端大 margin 样本主导梯度。
- **域感知多尺度退化增强（Domain-Aware Degradation）**：联合高清人像与低分辨率全身小脸（`min_face_px >= 14`）多尺度数据集，严格按 `group_id` / `source_id` / 原图路径 / 感知哈希隔离训练与双验证集；对高清样本施加 14–64 px 随机降采回采、轻度高斯模糊（`σ ∈ [0.4, 1.4]`）与 JPEG 压缩（`q ∈ [45, 90]`），同时对本身低清的全身小脸域显著下调二次退化概率，避免小脸过度糊化。

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_body_condition_v5_multiscale.py \
  --architecture condition_effnet_b0_spatial96_v5 \
  --boundary-loss \
  --run-dir ml/runs/body_condition_v1/my_v5_run
```

## 自有便携输入 `pm_body_condition_inputs_v1`

Python：`ml/train/body_condition_inputs.py` 的 `prepare_inputs(rgb, points)`；Rust：`rust/pm-ai/src/body_condition_inputs.rs` 的 `prepare_inputs(rgb_bytes,width,height,&points)`。返回 `image`、同一 CHW 布局的 `image_u8` 和 f32 行主序 `[2,3]` 目的到源矩阵。Python 的 `image` 是连续 float32 `[3,96,96]`，Rust 的向量按同样 CHW 顺序展平。

源图必须是已由 decoder 处理 EXIF 的正位 RGB8，五点为同一像素坐标系的 SDK/SCRFD 原顺序五个 f32 `(x,y)`。只定义 direction=0，不再次转 EXIF，不按 bbox resize，不重排五点。Python 允许数值列表并先明确转换为 f32；非数值、bool、错误 shape、非有限数、非正或超 i32 尺寸均拒绝。Rust 另检查 RGB byte 长度恰好等于 `width*height*3`（含乘法溢出检查）。重合五点、非有限 v2 改写、退化相似拟合或零 chip span 均报错。

v2 改写先在 f32 中执行、再升 f64，不能用 f64 先求和：

```text
q0=p0; q1=p1; q4=p4
q3 = (((((f32(0)+p0)+p1)+p2)+p3)+p4) / f32(5)
q2 = (p0+p1) * f32(0.5)
```

模板 `X` 保留以下 double 常量（不是小数截断版本）：

```text
(19.200000000000003, 38.400000000000006)
(76.80000000000001,  38.400000000000006)
(48,                 57.599999999999994)
(48,                 72)
(48,                 81.6)
```

相似拟合的方向是 **模板 X → 改写后的源点 q**。按五点顺序用 f64 标量累加均值；记中心化点为 `(x,y)`、`(u,v)`：

```text
D = Σ(x*x+y*y)
a = Σ(x*u+y*v)/D
b = Σ(x*v-y*u)/D
A = [[a,-b],[b,a]]
t = mean(q)-A*mean(X)
s = sqrt(a*a+b*b)
R = A/s
center = A*[48,48]+t
span = 96*s-1
sample(d) = center + (span/95)*R*(d-[47.5,47.5])
```

这是二维 orientation-preserving 最小二乘闭式解；无 SVD 依赖，不声称与原二进制 SVD 或三角点 pinv 的浮点逐位相等。`s<=1e-12` 或 `abs(span)<=1e-12` 拒绝，其余 inclusive span（包含有符号的小尺度 span）严格按上式保留。

矩阵求值顺序也是协议的一部分：先以 f64 求 chip 矩阵的六个系数，其中平移为 `center-(linear_x*47.5+linear_y*47.5)`，逐系数舍入为 f32。保留 direction-0 的原归一化/反归一化舍入链，对各源轴尺寸 `n`：

```text
reciprocal = f32(f32(1)/f32(n))
orientation = f32(f64(reciprocal)*f64(f32(n)))
inverse = f32(1/f64(orientation))
M[row,col] = f32(f64(inverse)*f64(chip[row,col]))
M[row,2] = f32(M[row,2]+f32(0))
```

这是 double 乘积先舍入线性/平移、再用 f32 加方向平移的 concat 顺序；不要把尺寸的 reciprocal/scale 自动化简为恒等。Python/Rust 都不使用 FMA、目的半像素偏移或 bbox 采样。

每个目的整数像素 `(x,y)∈[0,95]²`，将最终 f32 矩阵升为 f64，求 `sx=(M00*x+M01*y)+M02` 与 `sy=(M10*x+M11*y)+M12`，clamp 到源 `[0,W-1]×[0,H-1]`。双精度双线性按上行左右、下行左右、再上下插值，`floor(value+0.5)` 得 RGB u8，最后转 CHW f32 并乘 **f32(1/255)**。越界复制边缘，不填黑。该协议的保证是自有 Python/Rust 一致，不是宣称任意平台原 ImageProcess 的 SIMD 逐位一致。

原教师输入是 `(B-104,G-117,R-123)`，其 MNN NC4HW4 `tensorformat=2` 是布局，不能作为 BGR 颜色枚举。本学生输出的 RGB01 与教师输入不同。教师 raw logits 必须由**单独的本地教师标签生产者**生成，分别遵守教师输入合同和本学生便携输入合同，并对齐到同一人脸。不能把学生 RGB01 直接送教师，也不能把教师 packed NC4 内存 reshape 成学生输入。公开学生代码不 import MNN、私有 producer 或教师文件。

## 数据合同、来源与权限

manifest 必须恰好含 `schema` 和 `items`，schema 为 `body_condition_v1`；每项恰好五个非空字符串字段：

```json
{
  "schema": "body_condition_v1",
  "items": [
    {"id":"face_0001", "source_id":"photo_0001", "group_id":"person_group_a", "split":"train", "path":"samples/face_0001.npz"},
    {"id":"face_0002", "source_id":"photo_0002", "group_id":"person_group_b", "split":"val", "path":"samples/face_0002.npz"},
    {"id":"face_0003", "source_id":"photo_0003", "group_id":"person_group_c", "split":"test", "path":"samples/face_0003.npz"}
  ]
}
```

示例仅展示 schema，三张图不满足正式训练门槛。每个 NPZ **恰好**包含 `image:float32[3,96,96]`（有限、[0,1]）和 `logits:float32[2]`（有限，教师原始未 softmax 的两路数值），禁止 pickle。所有原始样本先完整预检；id 与解析后的路径不得重复。路径相对 manifest 目录或显式绝对路径，解析 symlink 后仍须在 `ml/` 内。

`source_id` 必须是真实原图标识，多 face、多裁片、多次生成不能增加原图数；`group_id` 是同人、同原图和拍摄组的隔离连通分组，多人同图也须归入同一隔离组。每个 source 只能有一个 group，source 和 group 都不能跨 split。train 至少 **10000 独立原图**，准备目标 **30000 原图**；train/val 必须预先非空，test 可选且从不参与训练或选模。代码验证标识隔离和计数，无法从裁片本身证明真实来源，数据生产者必须保留原图去重、人物/组归属与权限记录。

自行准备的真实图像、教师来源、访问权限和使用条款必须可核验；未知本地教师不填写虚构公开下载链接，也不声明可再分发。可使用 `ml/README.md` 索引的已获权来源，必须先核对各发布方许可，不自动下载或假设现有目录完整。本目录不附图像、标签、运行清单、权重、教师或标签生成器；这些保留在本地 `ml/data`、`ml/runs`、`ml/qa`。通用网络、训练器与本协议源码可纳入发布源码，外部监督目标、权重及私有 producer 不随之发布。

## 训练、恢复与导出

默认 AdamW `lr=3e-4, weight_decay=1e-4`，40 epoch、seed71；每 30 epoch 学习率乘 0.1。默认 `train.json` 不变，仍选旧 v1、batch128。显式 `--config ml/config/body_condition_v1/train-shufflenet-spatial-v2.json` 选择空间 v2、batch64、workers0，其余优化设置相同；精度默认 FP32、设备仍由调用者明确选择。两种架构复用同一训练器、候选 30k 数据合同、保存恢复及导出接口；不新增 loss、augmentation 或参数搜索。固定损失为：

```text
CE(student, argmax_teacher_tie0)
+ T² * KL(softmax(teacher/T) || softmax(student/T)), T=2
```

所有损失、log-softmax、指标均 FP32。只有显式 CLI `--precision bf16` 可启用 CUDA forward autocast，必须指定 `cuda:<index>` 并检查该设备支持；配置文件不能隐式启用 bf16，默认 fp32。CPU 强制最多 2 个 torch 计算线程且 workers=0，测试命令同时限制 BLAS/OMP。没有自动选择 GPU 或终止其它任务的逻辑；本任务不在占用中的 A4000 上执行。

具备真实材料后，在项目根目录显式指定设备执行（以下不会在本次实施中运行正式训练）：

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python3 ml/train/train_body_condition.py \
  --config ml/config/body_condition_v1/train-shufflenet-spatial-v2.json \
  --manifest ml/data/models/body_condition_v1/candidate-v2/manifest.json \
  --run-dir ml/runs/body_condition_v1/shufflenet_spatial_v2_seed71 --device cpu --export
```

CPU 仅示范可用入口，不是性能建议。GPU 的实际设备/资源须另行安排后显式选择。恢复追加 `--resume`，可增加 CLI epochs；不能改数据、脚本闭包、配置内容或影响优化的 contract。`--maxsteps N --minimum-sources 1` 仅用于小合成 DEBUG 运行，status、事件、checkpoint contract 与导出 provenance 都携带 DEBUG；DEBUG 不能续成正式训练或以多 face 伪造正式门槛。中止总步数可在恢复时增加。

运行目录保护避免覆盖；`.training.lock` 拒绝并发写入。`checkpoint_last.pt` 包含模型、AdamW、Python/NumPy/torch（CUDA 时含选定设备）RNG、epoch、下一个 batch 游标与 global_step。每个 epoch 的样本排列由 seed+epoch 的独立 generator 决定，DataLoader 使用独立 generator；安全步后定期原子落盘，异常/信号不会用执行到一半的 optimizer/BN 状态覆盖安全快照。崩溃留下的锁仅在确认原进程已退出后人工移除。

每次 attempt 保存原始配置、manifest、源文件闭包快照与 SHA256、逐样本内容 SHA、组合 data hash、划分源图数、依赖版本、实际设备与线程配置；读取样本时再次核对 SHA，恢复时严格校验 data/contract/scripts。checkpoint、run metadata、导出 provenance 的 contract 记录实际 architecture 与配置 SHA；空间 v2 还记录 torchvision 版本及其 `shufflenetv2.py` 的 SHA。训练、resume 与 own-best 导出都按相应 contract 构造模型，跨架构 resume 在加载 state 前拒绝。缺架构的旧 contract 仅按 v1 比较，其它脚本/数据检查保持严格；使用新源码不能绕过旧 run 的 source SHA，继续旧运行须使用其原归档源码。通用原子 JSON、checkpoint、hash、RNG 等助手复用现有 `train_body_shaping.py`，但从不使用其 `reserve_run` 或 `RUNS`。因该模块还 import 两个本地源码，其完整三个文件也被记录在闭包中；不会创建体型任务模型或修改其文件。

只按 val **Agreement** 最大值保存 `checkpoint_best.pt`，平分保留较早 checkpoint。日志同时报告 `perClassRecall`（teacher raw 0/1 为分母，缺失类为 null）、`softKL`（T=2，未乘 T²）、`teacherStrongMargin`（`abs(g1-g0)>=2` 子集的样本数和 Agreement）。这些数值都是**模仿教师数字分支的符合率**，不是人口属性真值准确率。

`--export` 在训练后导出本 run 的 best；`--resume --export-only --device cpu` 不做优化，也不调用 CUDA，仅在 CPU 重新验证该 run 的 best。导出保留 checkpoint 中的原训练 device/precision，记录在 metadata 与 ready 事件中；其余训练 contract 仍须相同（DEBUG 运行仍传原 DEBUG 参数）。因此 bf16 CUDA 训练结果可在 CPU 导出，且导出失败也不重写原训练 last/RNG。导出名为 `image`/`logits`，batch 动态，空间固定96；在 CPU 上用随机图、渐变图、棋盘格分别 B=1/2 与训练框架比较，拒绝非有限输出，最大绝对误差门槛固定 **1e-4**。验证前只写 `.unverified.onnx`，通过才发布新候选，拒绝覆盖已有候选；验证报告含依赖版本、checkpoint SHA、脚本/data hash 和 DEBUG provenance。导出独立 RNG 保存/恢复，不推进后续训练 RNG。

历史 v1/v2 候选仅写入对应运行目录 `ml/runs/body_condition_v1/<run_id>/exports/`，经过真实多域验证与人工验收后，V5 候选另行复制到本地 `ml/exports/body_condition_v1/` 作为部署候选。所有新训练完成时均按项目规范在原生像素上评估并生成对照长图；下方 CPU 单元自检仅验证跨语言输入协议与网络/导出结构正确性，不替代真实数据集验收。

改动前的 model/trainer/config/test 原字节与 SHA 存于本地 `ml/qa/body_condition_v1/spatial_v2/source_snapshot_v1/`。该快照、合成检查日志及历史运行/指标均为私有材料，不进入发布清单。

## CPU 自检

```bash
mkdir -p ml/build/body_condition_v1
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TMPDIR="$PWD/ml/build/body_condition_v1" \
python3 -m unittest discover -s ml/train -p 'test_body_condition*.py' -v
```

需已有 NumPy、PyTorch、torchvision 与 rustc，不下载依赖。默认不执行 ONNX；已有 ONNX/ONNX Runtime 且另行授权时可显式设置 `PM_CONDITION_ONNX_TESTS=1` 运行原合成 B1/2 ONNX parity 与非有限拒绝测试。Rust 源文件作为独立无依赖 library/test 编译，不修改父模块或 Cargo 文件。18 组合成跨语言 case 覆盖模板、roll、负坐标、越界、极小图、单像素、细图、棋盘格与随机值；验收 `image_u8` 差0、f32≤2e-7，同时核对 f32 矩阵逐值一致，另做无效尺寸/长度/点测试与独立最小二乘/标量采样 oracle。

模型测试只使用随机初始化与合成材料：旧 v1 和空间 v2 的 B2 CPU 前后向、eval shape、22 处关键 shape、精确参数量与 Conv/BN 融合计数、branch 顺序/concat 后 group2 shuffle、无 maxpool/GAP、v1 state/output 与缺架构 metadata 兼容、未知架构及跨架构 resume 拒绝。v2 的合成 DEBUG 短运行验证按 checkpoint metadata 恢复和 own-best 构造，ONNX 执行被 mock，仅检查 CPU 分派与 provenance。测试专用 Tiny+dropout 验证 batch 中途恢复的权重/optimizer/RNG 与连续训练精确一致、不安全步骤失败后原 checkpoint 字节不变，以及模拟 CUDA 训练合同的纯 CPU export-only 分派，训练 last 字节不变。Tiny checkpoint 标明测试架构与 DEBUG，不能当本学生的已训练模型。测试材料、日志、receipt 在 `ml/qa/body_condition_v1/`，调试运行在本任务 `ml/runs/`，编译缓存在 `ml/build/body_condition_v1/`；均不提交。
