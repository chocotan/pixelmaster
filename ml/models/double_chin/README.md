# DoubleChin 祛双下巴

现役 v6 为 512² RGB 加皮肤掩码输入、单 RGB 输出。已核实的 INT8 文件为 8,843,331 字节，SHA-256 `f5622667447a278ba9a2340953db83c94d9a460cadf3b03958e811b95f459f22`。v6 的目标已合并祛褶与阴影，额外阴影归零时仍可能有暗化。保留它作历史对照。以下三图候选在自己的运行目录训练和导出，不替换应用资产。

## 成人正脸候选

`ml/train/sxb_1to1_arch.py` 定义三个独立的 Pre-Act ResUNet。每张图均按 FP32、NCHW、RGB `(pixel - 127.5) / 127.5` 接入，部署时 batch 为 1。掩码范围为 0 至 1。`P` 为未裁剪的像素尺度 RGB。

| `--stage` | 输入高×宽 | 输入 | 输出 | 可训练参数 |
|---|---|---|---|---:|
| `base` | 512×768 | `rgb` | `m0, m1, pred_rgb` | 2,600,913 |
| `hd` | 768×1152 | `rgb, m0_in, m1_in` | `m0, m1, pred_rgb` | 2,614,580 |
| `shadow` | 384×576 | `rgb_clean` | `shadow_rgb` | 2,600,104 |

按同源 194 点仿射到 1536²，在下半幅按耳宽裁取，再缩至 768×1152。成人要求年龄至少 3 岁、偏航距离比 `q` 在 `[0.33, 3]`。HD 要求原图 ROI 长边与原图短边之比至少 0.30 且人数少于 4。原始 `m0`、`m1` 和 `P` 分开保留并监督。基础 A 使用 `round(255*m0)>8` 的最大 8 连通域内原软值，B 使用 `m1`。两者各自只做一次 `(P-I)*mask`。HD 输入为叠加基础 A/B 的高清底图及两张放大掩码，HD 两头同样只算本级增量。阴影输入为未乘滑块、已依次回写有效阶段的净图。C 保留正负号，倍率 1.44 在模型外使用一次。祛褶与轮廓、净图阴影分开回放。

成人极侧必须走自身的后向流和修补路径，几何拒绝流时仍需修补。儿童需要经过审核的 142 点几何、年龄、独立流与修补输入。变更位移强度后需重新生成修补输入。三图入口不接受这些角色。`--model child` 只是旧清单中净图阴影的历史名称。W05 必须使用 `--stage shadow`。

## 数据和验证

按各自许可申请 [PPR10K](https://github.com/csjliang/PPR10K)、[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)、[FFHQ](https://github.com/NVlabs/ffhq-dataset) 等原图，放在 `ml/data/shared/<dataset_id>/`。公开图像本身不提供本任务所需的分层精修真值。自行准备逐层软掩码、未裁剪预测图、高清增量、净图及有符号阴影，先核实独立同图对照、有效域与保护边界。原图、人物、拍摄组不得跨划分。191 展示图及其同源材料排除在训练、挖掘、验证与选模之外。

每个新发行包位于 `ml/data/task_packs/double_chin/w05_<release>/`。按 catalog 外键关联来源，使用 `sxb_w05_dense_v1` 的无压缩 `.pack`。每个角色用模型 ID 标识输入输出端口，保存 CHW float32 原始头和同空间 `valid`、`chin_front`、`protected`、`support` 四张 bool 平面。`chin_front` 包含在保护区内，`support` 必须有效且不接触保护区。原始头仍做稠密拟合，合成变化在保护区与无效区严格为零。414 对照模式 `independent_teacher_masks_upper_v4` 保留稠密 RGB 和两张原始软掩码各自的监督。全有效域按软值算 L1。在教师活跃区另比较原生 sigmoid 前的 logits 与对应教师软值的 logit，在非活跃区只惩罚高于教师软值加 1/255 的超额部分，两区按面积各自归一。原始教师掩码不会因此截断。此前的软标签交叉熵对照在无响应图上出现整片掩码偏高，不能作为合格模型。训练分量时，预测与参考分别用同一张固定教师软掩码合成一次，避免 RGB 预测误差驱动学生关闭掩码。RGB 与掩码各自在教师活跃和非活跃像素上按面积归一。两区域都存在时，分量拟合保留原有的活跃像素 3 倍权重。验证按真实学生 `m0` 最大连通域和学生 `m1` 合成，教师掩码只在对照侧使用。

`components.jsonl` 与 `index.jsonl` 逐行同序，含 `ordinal, logical_key, split, component_id, route, bucket, eligible`。`components.json` 绑定两份 SHA-256、计数与训练就绪状态。核对来源许可、独立校准与阶段二数据、规范和目视检查后才可使用。三角色子包分别绑定父索引、审核人和 `base`、`hd` 或 `shadow` 角色。在只读目录库中按发行版本、原图行、原图 SHA 和主体连接 `ready_teacher_pairs` 与 `cache_entries`，再核对每个角色实际输入、输出及四张掩码的 SHA、位置与长度。逐条预检后只保留成员索引，训练时按批映射所需字节区间。每次读取重新核对分片的设备、inode、大小、修改和状态变化时间。若运行期间替换或改写分片，读取会失败。导出进程只接收验证输入的字节位置和 EMA，不复制整套验证张量。原始祛褶响应被保护完全消除时单列排查，不计作自然负例。不得通过修改审批位复用诊断包。新包区分 `raw_zero` 与 `protected_zero`。后者保留原始头及原划分，标为 `eligible=false`，不抽训，原验证组仍完整统计。旧 414 的 `none` 表示没有有效响应。基础与高清按本级有效 A 划为 `crease_weak`、`crease_strong`，无有效 A 但有 B 时为 `shadow_only`。其中 A 原始有响应但被保护后清零的情况按 `diagnostic_bucket` 另计，不能视为自然无褶或原始双零。净图阴影按 `C_scaled` 的有效像素分 `shadow_weak` 或 `shadow_strong`，训练目标仍为原始有符号 `C`。各子包按组分桶打散、无放回轮询，每轮覆盖全部可抽样训练组一次。`crease_strong` 只表示本级 A 在硬保护后至少 60 个像素的最大通道绝对变化达到 3。仅基础 A 先过最大连通域，不能据此判定原图褶皱严重程度。全池按桶、来源组、组内裁片依次等概率抽取。统计报告中的样本覆盖使用原始去重计数。val 保留原顺序。

R4 的 `manifest.spec.component_policy` 为 `role_diagnostics_v1`。414、398 各自用本级原始及有效 A/B 判定类别。原始 A 有响应、有效 A 全零且有效 B 有响应时，保留 `bucket=shadow_only`，另记 `diagnostic_bucket=a_vetoed_b_visible`。它与 `protected_zero` 均强制 `eligible=false`，不进入训练抽样；自然仅 B 和原始双零继续按各自类别抽样。352 按本级 `C_scaled` 判定。对照 `components.json` 的逐划分诊断桶计数和实际可抽训练行数，验证保留所有通过本级 QA 的原始 val 行，包括上述诊断行。训练器逐条读回成员并核目录库中的真实输入、输出、来源身份、诊断字段和 SHA，之后仅按需映射当前样本。

`identity_rgb_signed_projection_upper_v5` 沿用上述掩码监督。新训时把 P 头中已有的 6 个通道初始化为 RGB 正负 ReLU 对，输出两两相减，使初始 P 等于输入。其余两路输入卷积保留随机初始化。教师分量的有效活跃像素上按有符号 RGB 投影误差和方向误差监督，保持原幅值项权重。验证仍用原网络的学生掩码，恒等初始化和训练损失均不改变推理图。

`identity_rgb_signed_visible_masks_v7` 训练全部参数。在保护区保留原始 RGB 和软掩码稠密拟合，掩码的额外 logit 约束只在 `valid & ~protected` 内按教师活跃与非活跃区域各自归一。两种区域分别根据真实像素数计算。一种为空时保持另一种的均值。预测 P 的有符号投影仍在各分量自身靶内计算。训练整轮保存独立验证的在线模型 `val_online` 及 EMA `components`，并在首轮和每四轮按完整训练划分记录 `train_online`。诊断时要同时看召回、方向、幅度和靶外变化；模型刚开始学习或整片激活时，仅凭召回无法判断质量。

`hd_native_signed_visible_masks_v2` 适用于 398 的两种原生激活。首轮高清训练第 12 轮起，A 靶点全部落入 clamp 无梯度区。修正后对 `m0` 的原始预激活直接监督 `2m−1`，对 `m1` 保留 sigmoid 前的 logit 监督，另保留原软值的稠密 L1。只用本级教师掩码乘一次高清差值，分开监督 P 和两个增量，不给高清 `m0` 再做最大连通域。两张输入软掩码仍在网络内按原公式放大 5 倍并饱和。此修正保持原有推理和超参。验证上召回部分恢复，弱响应、方向和误改仍未达标。

414 后续单变量对照使用 `--background-mask-loss`。同一已核准 R4、原分组、seed 194、恒等 RGB 初始化、60 轮及相同精度和门槛。第 60 轮基线的 608 组独立验证显示，A/B 靶外分别为 1,069,503/128,607。只换教师掩码变为 137,048/4,002，只换教师 P 变为 357,614/64,907。115 张教师双支原峰均不超过 1 的图中，44 张仍有任一分量误触。弱 A 的 1,612 个靶点中，474 未过原生掩码阈值，10 过阈后未进入最大连通域，353 保留后改动仍小于 3。完整结果见 [R4 独立回放](../../eval/double_chin/records/sxb_414_r4_ep04_ep60_endpoint_608_r1/findings.md)。

新增损失仅在有效、未受保护，且该教师分量最大绝对 RGB 差不超过 1 的像素上，惩罚学生软掩码乘学生 RGB 差值后超出 1 的部分。只给两组掩码参数增加梯度，原 RGB/P 监督和优化过程照旧。R2 `signed_cross` 使用教师 P 约束学生掩码，这项对照使用固定梯度的学生 RGB 差值，直接检查两项各自误差叠加后产生的误改。对照要看 115 张低能量组的任一分量误改、按原生阈值和最大连通域统计的弱 A 漏点、强弱方向与幅度、靶外及保护峰。只有误改改善且强弱指标不退才支持进一步复核，所有正式质量门槛仍须通过。验证另记录学生 P 与教师掩码组合的结果，检查共享骨干间接变化是否削弱了 P。

`--fit-train-batch` 从已核准的训练划分分桶选取一批不同组的正例，记录真实 ordinal，重复同一批以检查有无梯度和拟合趋势。只在该训练批次核对在线与 EMA，不用验证集，不选模或导出。完整运行另用新运行标识从头训练。

`--mask-probe-from <同包有符号模型的 epXX_ema.pt>` 仅作定位。它冻结所给 EMA 主干和 P 头，只更新两张掩码的参数，保持全有效域的稠密软值监督，额外的前景与背景 logit 误差在未受保护区域各自归一。验证按源组固定划分，原生 logit 和掩码分布随轮次写入 `val_masks.jsonl`。此模式不生成 `best.pt`，不能用于选模。

## 启动、恢复与导出

从仓库根执行。先核实 GPU UUID、磁盘、内存与其他作业。以下命令中的 `GPU`、`PACK`、`RUN` 分别为可用设备 UUID、已验收发行目录和新运行标识。一般主机沿用统一启动器的环境。本机内核和系统驱动同为 620.85.02，统一模板仍强制加入 615.71.09，因此用 DoubleChin 的 `PYTHON_BIN` 包装脚本验证系统驱动，监控进程预载系统 NVML。

```bash
export CUDA_VISIBLE_DEVICES="$GPU"
ml/scripts/sxb_fastlane_python.sh ml/train/train_sxb_1to1.py --stage base --device cuda:0 --dry-run --export-onnx

PYTHON_BIN="$PWD/ml/scripts/sxb_fastlane_python.sh" LD_PRELOAD=/usr/lib/libnvidia-ml.so.1 \
  bash ml/scripts/launch_fastlane_train.sh --task double_chin --run-id "$RUN" --gpu "$GPU" \
  --script ml/train/train_sxb_1to1.py -- --run-id "$RUN" --device cuda:0 \
  --stage base --manifest "$PACK" --components "$PACK/components.jsonl" \
  --epochs 60 --batch-size 16 --lr 2e-4 --seed 194 --amp-dtype fp32
```

60 轮、batch 16、学习率 0.0002、随机种子 194、AdamW 和梯度裁剪 5 沿用已有 DoubleChin 1:1 训练器。EMA 使用 `ml/train/train_retouch_v2.py` 的 `ModelEMA`，默认上限 0.995，每个优化步更新。1:1 方案没有规定这些数值。v6 的 24 轮、每轮 300 步、学习率 0.00035 属于另一种模型。小规模子集只能检查可训练性和收敛。

R4 三包均获真实登记与阶段二准入后，可用以下命令从新权重串行运行 414、398、352。`BASE_RUN`、`HD_RUN`、`SHADOW_RUN` 为三个新的运行标识，对应的 `*_PACK` 为三个已准入的相对路径。控制器取得 DoubleChin 制包锁，逐份核准入文件与计数，确认三包的来源及视觉复核摘要一致，再通过统一 fastlane 模板启动每个角色。之前运行的基础或高清模型只在显式指定的独立展示回放中使用。训练读取登记教师输入。

```bash
bash ml/scripts/launch_sxb_cascade.sh "$GPU" "$BASE_RUN" \
  "$HD_RUN" "$HD_PACK" "$SHADOW_RUN" "$SHADOW_PACK" "$BASE_PACK"
```

原串行作业结束并释放锁后，可使用同一个已准入的 414 `BASE_PACK` 启动新的单角色背景掩码对照。指定新的 `MASK_RUN`。

```bash
bash ml/scripts/launch_sxb_cascade.sh "$GPU" "$MASK_RUN" "$BASE_PACK" --background-mask-loss
```

每次 GPU 导出在两个 ORT 优化模式下分别分析首张实际验证输入的算子执行记录。侧车的 `verification.cuda_profiles` 记录 CUDA 会话配置、各算子运行次数、GPU UUID、进程 PID，以及初始化前和首次运行后的进程显存。运行时发现 CPU 计算节点、CUDA provider 配置不符或本进程在目标卡上没有显存占用时，导出中止。随后仍逐张核完整独立验证集。

追加另一个已验收的基础训练包时，传 `--append-release <另一发行目录>`。对两包的完整索引核对 group_id、shoot_id、source_id、sha256、subject_key 与 row_no，任何交集均拒绝。只合并符合抽样条件的训练行，按原包分别验证。主包写 `components` 和 `val_masks.jsonl`，追加包写 `appended_val` 和 `appended_val_masks.jsonl`，两个验证结论都通过才考虑选模。

398 和 352 的训练和单级验证直接读取登记的上游教师输入。HD 逐条核 `x_t426, x_t130, x_t258` 连续字节和两张独立掩码，目标为本级 `y_t180, y_t202, y_t82`。352 的 `x_t162` 来自净图，有无 HD 都保留。即使 A/B 无响应，也不能推断 `y_t311` 为零。需要回放完整学生链时，HD 另给 `--base <base.onnx>`，阴影另给 `--base <base.onnx> --hd <hd.onnx>`。按 SHA-256 校验前序阶段及其检查点。缺上游使用教师输入的单级结果不能冒充完整级联或 SDK 结果。

日志在 `ml/logs/double_chin/<run_id>.log`，运行目录在 `ml/runs/sxb_1to1/<run_id>/`。用原配置加 `--resume <运行目录>/last.pt` 恢复原权重、EMA、更新次数、优化器和随机状态。每四轮保留完整 `epXX_ema.pt`，异步导出同名 ONNX 与 SHA 侧车。指定 `--resume <运行目录>/epXX_ema.pt --export-onnx` 可复核选定轮次。相同方式也可导出 `best.pt`。已存在同名图时，给 `--export-onnx --resume <快照>` 加 `--export-id <新标识>`，会在该运行的 `export_<新标识>/` 以原始 PT 字节单独保存新图与侧车，不覆盖旧图，不自动生成展示。旧的无 EMA 快照无法恢复出真实 EMA。旧监督断点仅可独立导出核对，不允许带旧优化状态进入修订后的训练。

每轮在独立 val 上记录原始及硬保护生效后的 A、B 或 C。以最大通道绝对参考变化至少 3 的像素为活跃区，逐裁片计算方向余弦和绝对幅度比。检查余弦至少 0.84、幅度比 0.85 至 1.15。按同一阈值另记 `target_pixels` 靶点像素数、`recall` 靶点内响应占比、`outside_pixels` 靶点外误改像素数、`low_energy_edits` 参考无活跃像素却预测峰值超过 1 的裁片数。保护导致完全不可见的原始响应单列为 `blocked_only`，保护区另记峰值。`val_masks.jsonl` 逐轮、逐桶对照教师与学生的原始 `m0`、`m1`。分别记录靶内、可编辑靶外和有效保护区的像素数、均值、越过 `round(255*m)>8` 的比例及达到 0.2 和 0.5 的比例。0.2 是高清输入放大 5 倍后的饱和起点。这些比例用于识别背景抬高，`m1` 推理不执行连通域筛选。只有所有分量均有有效验证样本，所有活跃裁片方向与幅比都通过，低能量裁片无大于 1 级的误改且生效后保护区变化为零，才按较低验证损失更新 `best.pt`。旧运行中按得分自动产生的 `best.pt` 不代表质量已通过。191 图只供查看效果，缺图、耗时或展示失败均不影响训练与选模。每四轮仍核验并保存，自动图板仅为末轮或显式导出的指定轮排队。414 和 398 导出由专用子进程 `ml/train/sxb_414_export.py` 完成，只有该进程使用 `CUBLAS_WORKSPACE_CONFIG=:0:0`。PyTorch 参考网络的转置卷积选择 ATen CUDA，普通卷积仍用 cuDNN。高清分支的 3 个深度卷积使用 cuDNN 的先卷积后加偏置顺序。仅静态 12×18 特征图的转置卷积使用二维矩阵乘法，以避免两种 GPU 对批矩阵乘法的归约差异。352 保持原生净图与有符号头，在完整验证集上逐样本比较。导出副本按固定顺序执行平均池化、CBAM 归约、矩阵乘法和双线性插值。按全部独立验证裁片逐张对照 CUDA ORT 默认图优化与关闭优化两条路径。所有输出须满足 `atol=rtol=1e-5` 和峰差 `<1e-4`。侧车另记原始 cuDNN 路径相对专用参考的 RGB 峰差。此数值检查不能证明默认 cuDNN 与专用后端逐位一致。CUDA EP 设置 `use_tf32=0` 与 `cudnn_conv_algo_search=HEURISTIC`。默认卷积搜索 `DEFAULT` 在部分检查点出现超限差异。只有实际部署设备、工作区、会话与完整 SDK 验证通过后才能使用。数值不一致时保留断点与 `export_failures.jsonl`，不写该图，不用于展示或发布。模型部署另需真实 SDK、预览和导出同图核对。权重、数据、运行记录及展示图均保留在本地。
