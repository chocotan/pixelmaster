# FFHQ祛斑祛痘：程度100蒸馏执行记录

## 当前数据路线

用户明确继续使用已经下载的FFHQ，不等待其它数据集。输入为FFHQ原始照片，目标为当前图灵检测网络＋masked LaMa工程流程的程度100结果。此路线没有人工逐张修后GT；不能将教师伪标签称为比赛人工标注。专业配对数据线索保留在 [来源核查](data/blemish_sources/research.md)，不阻塞本轮。

## 教师资格与边界

资格记录：[REVIEW.md](evaluations/blemish-degree100-ffhq64/REVIEW.md)、[qualification.json](evaluations/blemish-degree100-ffhq64/qualification.json)、[teacher_validation.json](evaluations/blemish-degree100-ffhq64/teacher_validation.json)。

- 固定seed1531从已下载的前20k FFHQ中抽64例，62例有足够皮肤区域。
- 在面部内注入最多3个半径3px暗斑，并以未加斑图为clean reference：59/62（95.16%）例的局部MAE至少下降20%，平均改善70.79%。这只证明注入暗点的有限测试，不代表所有真实红痘、大片斑或痣均已正确处理。
- 62例shape/finite检查通过，洞支持外原像素严格保持。自然图平均变化约0.056/255，最大一例改变3.54%像素；平均小不等于所有局部都无误伤。
- 已实际查看前12例 [自然输入／teacher100／差异](evaluations/blemish-degree100-ffhq64/natural.jpg) 和 [加斑修复对照](evaluations/blemish-degree100-ffhq64/synthetic.jpg)，未见此前减检测图造成的新增黑点，仍有漏检。
- 此资格允许FFHQ512研发蒸馏，不宣称完整图灵UI的ROI、色彩和阈值流程已逐像素复现。最终学生必须单独留出验收。

## 数据生成与实际优化

最初默认ORT线程配置产生约419线程的CPU过度竞争，GPU利用率很低。相同512RGB祛斑流程改每session CPU2线程后，在空闲3080的8图含初始化烟测为5.57img/s。原首批少量commits保留，不静默混用执行配置。

新一万源图数据目录：`data/pairs-v5-blemish100-ffhq10k-t2`。每图mask/input/target原子写入并hash校验后，才写commit。`manifest.json`为不可变教师合同；`generation_runtime.json`单独固定ORT线程和GPU/Provider。教师资格绑定源实现、三个模型及参数签名。

实际DSH后台任务：

| 作业 | job ID | 内容 |
|---|---|---|
| 祛斑100一万源图生成 | `bash-8553fab8c56e4d1c` | GPU0 RTX5090、workers2、每ORT session CPU2线程 |
| 训练→导出→自动评估 | `bash-9cce7d1b67e54e0b` | 等生成锁释放，要求完整10000commits且≥9000有效图，再启动 |

被停止的旧配置作业`bash-375f0cd9b63444bd`、`bash-85adcb5e38024544`仅因线程配置效率问题，尚未正式开始学生训练；不会把已取消任务当运行中。

## 已提交训练对抽查

对生成过程中的128条间隔commit作有界抽样，126条为有效自然FFHQ训练对、其余为skinless skip。126条input/target/mask文件SHA全部匹配commit；均有>1/255的教师变化，平均变化区域比例约0.97%，mask=0的背景平均误差最大值0。明细见 [committed_pairs_audit.json](evaluations/blemish-degree100-ffhq64/committed_pairs_audit.json)。这不是人工祛斑GT验收，但确认生成目标没有全体退化成原图恒等，也没有背景泄漏。

完整FFHQ 70,000张现已下载完成并通过官方大小和MD5检查，不受PPR10K配额失败影响。当前仍按独立的一万源图先完成本轮训练，后续扩量不得改变已冻结验证集。

本轮整合代码回归191项通过，覆盖稀疏L1归一、effect指标、degree100资格、原子commit、导出和学生缓存。代码通过不替代最终学生祛斑效果评估。

## 学生训练

- 架构仍为4.90M LightUNet，满强度成品端点；程度不是网络输入。
- GPU0 RTX5090，batch24、384crop、40epoch，固定500张互斥验证，seed0。
- 加权L1：皮肤base权重乘`1+15*changed_mask`；changed为target-input任一RGB通道严格大于1/255。按实际权重质量归一，避免稀疏改动被大面积恒等像素淹没。
- 局部RGB SSIM保留。验证同时报整体PSNR、effect_mae和identity_effect_mae；高PSNR不足以排除只学恒等。
- 输出`runs-v5-blemish100-ffhq10k-5090`与`exports/blemish-v5-strength100-ffhq10k-5090.onnx`；路径存在不代表训练已完成，以DSH退出和summary为准。

## 稀疏学习基线与effect-focused对照

5090普通采样384crop、effect-weight15的前37epoch，验证effect MAE约4.816/255，几乎等于恒等基线4.816/255；整体PSNR约51.34不能称学会祛斑。保留该run与自动导出评估作失败基线，不能推为产品。

已用相同train IDs审查128例：全图变化像素平均1.00%，变化点中心128crop内平均3.81%，支持稀疏监督需要针对改动区域采样。8个真实train patch的FP32可学习性探针300步将effect误差降低约18%，仅作训练可行性，不是泛化证据。

独立3080对照训练DSH `bash-e43404b3e089400b`：输出`runs-v6-blemish100-effectcrop128-3080`，同一FFHQ伪标签、9,382 train/500 val；训练80%概率优先抽target-input改动点的128crop，effect-weight64、SSIM权重0.02、FP32、batch48、40epoch。验证仍固定中心crop、按最低effect_mae选择best.pt。v6第26epoch effect MAE2.851/255、identity4.940/255（约改善42%）；完整512²评估、背景改动与视觉仍待完成。不同crop口径不直接拿v5/v6整体PSNR横比。

此更改只影响训练采样/损失，不改教师degree100/代码哈希、split ID互斥与输入源；保存独立sampling合同、checkpoint selection_metric/best_score。完成后自动导出`exports/blemish-v6-strength100-effectcrop128-3080.onnx`并完整留出评估。还不能仅凭crop effect改善宣称模型合格。

## 程度与评估

学生输出端点先clip0..1，再`source+(endpoint-source)*degree/100`，0程度不推理；target已经包含mask，不再叠mask或LinearLight。

[评估工具](train/evaluate_blemish.py) 会验证完整冻结val的commit/模型/teacher身份，按完整512²图像评估整体与变化区，挑变化最大的8例和额外有序例输出对照，还执行可选合成暗斑probe。真实FFHQ没有独立人工修后GT，因此这批是教师忠实度＋有限已知暗斑的诊断；后续再看真实瑕疵样本，不能仅凭pipeline测试声称产品合格。

[学生接口](turing_sdk/student.py) 已增加`preset='blemish'`并严格核验teacher attestation与证据哈希；只有实际导出模型完成后才能用于真实学生推理。
