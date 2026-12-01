# 训练与伪标签生成独立只读审查

审查时间：2026-11-30。范围为当前 `train/train_unet.py`、`tools/gen_pairs_gpu.py`、`turing_sdk/retouch.py`、`turing_sdk/runtime.py`，另读取现有 `tests/test_sdk.py` 核查测试能证明什么。没有修改实现、没有启动实际模型推理或训练、没有停止或控制任何作业；仅新增本报告。复现使用 CPU 内存中的假 runtime / 函数替身，不加载 ONNX session，不占用训练 GPU。

**结论：当前训练可证明代码能够优化某套伪标签，不能证明实现了可信的图灵复刻或祛斑质量。参数传递、分块、评估比较和数据版本存在实质缺陷；旧“12 tests 通过”不构成质量认证。现有模型和数据应保留原样作为待复核产物，在完成下述修复及重新验收前，不应据其 PSNR 增益宣称完成质量验收。** 本报告不要求或执行停止当前作业。

## 1. 严重发现

### R1 · P0：`process(params)` 仅使用传入参数选择步骤/强度，实际配置仍来自 `self.params`

证据：`turing_sdk/retouch.py:271–292` 在局部设 `p = params or self.params`，随后调用 `self.skin_mask` / `self.neutral_gray` 等。各 facade 方法 `245–268` 一律把 `self.params` 传给真正的函数，丢失局部 `p` 的 gain、tile、max_side、protect、feather、色度配置等。

影响：

- `process(img, Params(tile=256, max_side=None))` 不保证走分块/原尺寸；默认构造的实例实际是 `tile=None, max_side=1600`。
- `protect=False` 仅跳过外层预计算 mask；后续算子仍从默认 `self.params.protect=True` 生成 mask。
- `gain_neutral_gray=0`、自定义 chroma/feather 等不能按调用参数关闭/改变效果。
- 生成器 `gen_pairs_gpu.py:88,101,106` 默认构造 retoucher，却调用 `process(..., Params(max_side=None,...))`；强度有效，其他传入配置不能按记录保证生效。当前 512² 生成恰好不触发 1600 限制，并不能证明通用 API 正确。

CPU 假 runtime 复现：对常量 0.5 图像调用 `Params(neutral_gray=100, gain_neutral_gray=0, protect=False, tile=256, max_side=None)`，观察到实际调用为 `dynamic('zxh', max_side=1600)` 并创建 `protect=True` 的 mask；输出最大偏移 **0.14999986**，预期 gain=0 应恒等。

建议：让 `process` 直接调用纯算子并显式传入同一个有效参数对象 `p`；或 facade 接受 `params` 并向下传递。不要通过临时修改 `self.params` 修补（多线程下会产生另一类竞态）。为每个配置建立调用路径断言及负例，而非仅比较最终图片。

### R2 · P0：真实分块路径存在零权重边框和接缝，旧测试因 R1 假通过

证据：`runtime.py:184–207` 使用 `step=tile-overlap`，但又把**每块两侧各 overlap 宽度**权重全部清零（203–204）。对于 tile=512、overlap=64：相邻块内有效横向区间长度只有384，步长却是448，规则网格可留下64像素无覆盖缝隙；外画布边缘也没有特判。`wsum==0` 后除以 `1e-6` 得到零输出，不会恢复原值。

直接调用 `run_tiled`，给假模型恒定返回0.5，在768×768画布上得到输出范围 **[0,0.5]**，**30.56%** 像素为零，角点为0、内点为0.5。原模型权重无关，是确定性拼接错误。残差合成会将零预测当作 `r−0.5=-0.5`，可产生严重黑边/黑缝。

额外证据：`retouch.py:109–111,121–123,133–135` 仅根据 `params.tile` 选 runner，却从未传入 `tile=params.tile`，即便修好 R1，tile=256/768 等都会使用 `run_tiled` 默认512。

旧测试 `tests/test_sdk.py:81–86` 在默认实例上分别传 p_single/p_tiled，受 R1 影响，两次都走相同整图路径，零差异不能证明分块正确。

建议：明确 halo 与 blending overlap 的定义；输出有效区域必须全覆盖，画布边缘保留非零权重。增加 `wsum>0` 全覆盖断言、恒定图恒定输出测试、跨块位置的脉冲/棋盘测试、非方形/小于tile的单边测试，并记录实际 runner、tile size、块数。

### R3 · P0：blemish 目标尚不可信，旧减法和新 LaMa 不能混成同一数据版本

证据：旧纯函数 `retouch.py:129–145` 将非负1通道图乘gain后直接从 RGB 相减，只能使位置变暗；这与已观察的“在干净皮肤上制造黑点”一致，不能作为修复暗痘/黑痣的正确语义证明。该路径仍由 `blemish_subtract`（258–259）公开。

新 facade `254–256` 默认切换到 `blemish_inpaint`；其 `148–178` 又硬编码 RGB→`[-1,1]`（172）、hole=1（173）、edge padding到8倍数（171–174）、预测直接裁剪为[0,1]（175–176）。源码没有调用合同验证或标记此 preprocessing 已取得原SDK证据，却在 docstring 第150行称其为“correct pipeline”。观察输出有限、推理成功、输出大致像图像，都不能闭合归一化、mask方向或真实祛斑质量。

其他具体问题：

- 直接调用 facade `blemish_remove(img,80)` 时 mask 默认None；新 `blemish_inpaint` 不自行检查 `params.protect`，所以绕过皮肤保护；`process` 才可能先给mask。
- mask乘检测图发生在膨胀前（162–168）；膨胀和羽化后不再限制到保护区域，可扩散至五官边缘或皮肤外。
- strength从任意正数到80都使用相同阈值0.25；输出合成也无strength插值，`1`与`80`可能完全相同，和0之间不连续。
- 仅检测推理受max_side控制；LaMa对原尺寸整图执行，无tile/ROI显存上界。

建议：将两条路径明确标记为不同、未经产品验收的 teacher 配方。根据反编译合同或可信可运行实现固定preprocessing、后处理与mask语义；使用真实暗斑、干净皮肤、肤色/年龄/尺寸留出集及人工缺陷对进行验收，包含“不得新增黑点/白洞”和区域外不变。不得继续用旧缓存表示新pipeline产物，必须生成独立teacher版本。

### R4 · P1（高）：小数据集直接训练/验证重叠，大数据集的划分也未冻结

证据：`train_unet.py:158` 只有 `N > val_count+100` 才从train排除验证前缀，否则训练使用全部文件；159行验证总取前val_count。

按原分支表达式复现 `val_count=300`：N=50时train/val共享50；N=300共享300；N=350共享300；直到N=401才不重叠。**因此有确定的泄漏分支，但不能据此断言当前数千张训练运行已经走了该分支。**

另外，155与159是两次独立的目录扫描。在后台增量生成时文件集合可改变；后续续训也重新按当时排序切分，未把train/val ID写入checkpoint，无法证明相同验证集。与第三方训练集已有的subject/near-duplicate关系也未核查。

建议：一次读取、验证、冻结一份ID清单；无条件进行不交集拆分，数据不足时明确失败或缩小val；断言train∩val为空，记录source ID/内容hash并去重。续训只使用冻结验证集合；可以对训练集合明确追加新ID，但不得隐式改变验证集。FFHQ官方60k/10k划分可作为图像ID基线，不能冒称身份级隔离。

### R5 · P1（高）：PSNR“比恒等基线提升若干dB”当前不是同口径比较

证据：`train_unet.py:210–213` 仅取验证集**第一个batch**，把整个batch聚合MSE后取一次log；`validate`（195–208）却对**所有验证图片**分别取PSNR再算术平均。样本集合、聚合方式均不同。

即使两个集合相同，`10log10(1/mean(MSE_i))` 也不等于 `mean(10log10(1/MSE_i))`。因此日志243行与summary250行给出的模型PSNR及identity数不能直接相减作为合格门槛。当前不具备仅由日志推导“+5.6dB”等严格可比结论的条件。

建议：在同一个validation loop、同一裁剪/数据范围下，对每张图同时计算identity与prediction，使用同一聚合规则，保存逐图值和配对差。报告ROI/改动区域PSNR、Δ回归误差、区域外变化，而非仅全图PSNR；稀疏瑕疵全图分数尤其可能被背景主导。不要把teacher拟合分数解释为原图灵或人工修图质量。

### R6 · P1（高）：标成11×11 Gaussian SSIM，实际是全图统计；验证还丢失颜色信息

证据：`train_unet.py:95–103` docstring声称11×11高斯窗口，但实现直接在整个(H,W)上算均值/方差/协方差，没有卷积或滑窗。`111–117` 验证先平均RGB为灰度，再算同类全图统计，与训练的逐通道形式也不同。导入的torchmetrics SSIM（32–36）未被使用。

后果：局部黑点、接缝、色度伪影可能对全图统计影响很小；同亮度色偏可被验证指标隐藏。该值不能作为标准局部SSIM引用。文首“computed on the delta region”（第5行）也不成立：loss在整张p/y图上算，没有delta区域筛选。

建议：使用已验证的局部高斯SSIM实现，明确data_range、窗口与RGB/亮度模式；训练与评估口径一致，统计部分至少float32（当前loss处于autocast上下文）。用标准实现交叉检查，并单独报告局部缺陷和色差指标。

### R7 · P1（高）：生成器可能把下载中/部分写入的图片永久收录为训练对

证据：`gen_pairs_gpu.py:75–82` 通过rglob读取所有`*.png`，不排除同名`.aria2`、不检查下载器提交标记/官方hash。`runtime.py:89–95` 直接读当前路径内容解码，仅检查`None`，未检查真实维度/校验和；部分PNG可能解码失败，也可能解出警告或不完整内容，不能依赖None覆盖所有情形。

此外，生成器107–108和runtime106直接向最终input/target路径写文件。训练 `list_pairs`（85–88）只看两个路径存在，不验证写入已结束、mask存在、尺寸一致。于是存在“目标已创建但尚在写入”窗口；训练可能读入损坏数据或抛异常。

建议：下载到临时文件，校验官方size/hash、1024²和解码成功后原子rename；生成只消费已确认完整的源manifest。生成input/target/mask各写临时文件，全部验证后原子提交pair完成记录；训练仅读取已提交冻结manifest。**本审查确认竞态风险，未声称当前已有PNG必然损坏。**

### R8 · P1（高）：resume以target存在为完成条件，无法区分教师版本，可能混合错误与修正后的目标

证据：`gen_pairs_gpu.py:79–82` 仅检查所需preset的target存在就跳过，不检查input/mask、内容有效性、source hash、代码/模型hash、参数、teacher版本；122–126每轮覆写同一个manifest且只记录当轮stats，未记录逐图出处/版本。

旧blemish相减改成新LaMa、gain/chroma改标定、参数传递修复后，目录中旧target仍被跳过；当前manifest可描述新参数，但文件仍是旧配方。512与其他尺寸/预设强度重跑也会沿用旧target。读取中断导致的残缺target同样被当作完成。

建议：teacher_version = 模型hash + 有效参数序列化 + preprocessing/代码版本；以版本独立目录或显式manifest校验处理，逐pair记录源hash和输出hash。失败/skipped独立记录，resume检查全部工件及尺寸。改教师后重新验收和生成，保留旧版便于溯源。

### R9 · P1（高）：按任务序号取retoucher并不等于每线程独占，懒加载缓存存在竞态

证据：`gen_pairs_gpu.py:87–96` 创建N个实例后按 `idx % N` 分配给线程池任务。线程池调度与序号无固定对应：任务0慢而任务1..N先结束时，任务N可以在另一线程复用仍运行的实例0。`Runtime.session`（49–53）用check-then-create无锁，只有实例0的zxh被提前创建（89）；其他session可被并发重复创建，增加显存占用、覆盖缓存引用且造成不确定吞吐/显存峰值。

不能从此直接断言 `InferenceSession.run` 本身一概不支持线程安全：ORT多数普通Run场景可并发；这里能确定的问题是“独占线程”的设计声明错误以及Python缓存初始化无同步。后续若通过修改self.params修R1，会把参数交叉污染引入此竞态。

另有 `m` 预先计算一次（101），但实际106的process又生成自己的mask；前一个m用于skip与输出，后一个用于真正target，增加开销且没有统一传递的保证。

建议：thread-local retoucher或明确每worker的顺序队列；或单个预热共享session并验证其并发合同，对缓存加锁。给每个worker初始化模型和明确device，复用同一有效mask；对GPU用有界队列控制并发与显存预算。禁止多个生成进程同时无锁写同一输出目录。

### R10 · P1：GPU 1隔离依赖外部环境，脚本不能独立保证只用3080

证据：生成器28行在加载ORT前`setdefault('CUDA_VISIBLE_DEVICES','1')`，**默认情况下有效**，但已有环境变量为0或0,1时它不会覆盖。`runtime.py:29–38` 没有显式provider device_id或核验物理GPU UUID；默认CUDA ordinal0。训练脚本148–149无固定设备设置，未按命令示例设置env时也会选默认CUDA设备（通常5090）。CPU fallback被允许，未确认实际所有关键节点运行CUDA。`--amp`（144）默认True且没有关闭开关，CPU时也仍构造cuda autocast/GradScaler。

建议：统一启动层设置CUDA_DEVICE_ORDER/可见UUID，在导入torch/ORT之前固定目标；记录物理名称/UUID与逻辑ordinal，显式ORT device_id=0（已屏蔽到3080的进程内），检查预期provider可用并按需求对fallback报错。提供CPU和AMP可控参数。**此项是缺少自验证，不是证明所有现有作业已占用了GPU0；现有带CUDA_VISIBLE_DEVICES=1的启动命令可以正确隔离。**

## 2. 其他应修事项

- **P1 · 文件名冲突**：生成器80/97把任意来源路径扁平化为stem，跨数据集同名文件、同源不同子目录会覆盖或误跳过；也可能把重复图像放在不同split。使用dataset/source-relative ID及内容去重。
- **P2 · 固定训练列表不随生成增长**：训练155行启动时仅扫描一次；后续新增图片不会自动纳入本次40epoch。不能把“下载/生成正在增长”表述为当前模型已经用上全部数据。记录每个run的清单，在明确定义的下一阶段加载更多。
- **P2 · resume学习率与epoch语义**：174–181按当前数据量重新计算total_steps/warm，188却继承旧step，数据增量/epochs调整会使日程不连续；旧args未核对。若start_epoch>=epochs，训练循环空跑仍写summary/last。保存scheduler与数据版本，显式选择继续/新阶段，不能以旧best和新验证集混评。
- **P2 · 小图裁剪和空loader**：训练73–78对小于crop的图没有pad；验证用负起点切片，返回形状可能与期望不符；不同长宽batch会collate失败。训练集小于batch且drop_last=True时len(train_dl)=0，可能没有一次优化仍进入保存/评价。输入对尺寸一致性、最小尺寸、finite值均应有明确检查。
- **P2 · 通用张量合同不足**：`Runtime.run`58–61只馈一个模型输入并取第一个输出，不验证dtype/通道/finite值；run_dynamic未自动使用input_size，固定尺寸模型可能误调用；from_nchw116–117无条件clip会掩盖logits/flow/未确认残差范围。为每个模型声明合同，原始输出先验证后做语义后处理。
- **P2 · 中性灰/磨皮语义与“原厂一致”仍分开**：残差≈0.5、mask看似合理、孪生分割器数值一致，都不能推出所有模型都使用RGB[0,1]或该gain与chroma处理就是图灵UI。runtime文首3–4的全模型归一化声明外推过度；teacher必须标记为当前工程适配目标，直到有相应模型的输入/后处理证据。

## 3. 旧12项测试的具体盲区

- tiled_equals_single（81–86）：两次相同整图路径，未断言调用run_tiled，也未检查wsum覆盖；R2已用恒定假模型直接推翻“真实分块正确”。
- zero_strength（67–71）：所有参数仍为0，只验证空流水线，不能检测gain/tile/protect失效。
- monotonic（74–78）：仅检验单个模型强度与像素变化幅度，不能证明变化方向或修图质量。
- Sentis/native P01（39–48）：只校验一个分割孪生模型随机输入的一致性；不是所有teacher模型合同，更不是原软件端到端一致性。
- export_pairs（98–109）：构造同一张图的两个副本，只查文件存在和尺寸；108行末尾`or a.shape == b.shape`使前面的具体尺寸要求退化；不查teacher版本、缺陷是否去除、重复图数据泄漏。
- 以上测试本审查**未重新执行**。旧12/12收据只能按各自实际断言理解，不能作为本报告问题已修复或数据质量良好的证据。

## 4. 建议修复/重新验收顺序（未实施）

1. 冻结当前代码/数据/checkpoint清单和teacher版本，清楚标注尚未通过质量验收；不删除或改写现有产物。
2. 修R1参数路径与R2实际分块；用纯CPU函数替身测试真实配置和覆盖率，无需占GPU。
3. 在可信输入合同及留出照片上闭合blemish检测+修复，撤回“减法已经正确/LaMa pipeline已正确”的笼统结论。
4. 修R7/R8原子提交、完整性、teacher版本；审计现有pairs再决定哪些可重用，哪些应另版重生成。
5. 冻结无交集train/val/test、统一PSNR与局部SSIM、记录逐图identity/prediction；重新评估现有checkpoint，不沿用旧不可比基线差值。
6. 固定GPU UUID并有界化生成并发；以已核验的同一teacher版本开展正式训练，单列伪标签拟合指标与独立真实修图质量。

## 5. 本次只读复现输出与源码指纹

复现采用CPU假runtime：返回恒定0.51（参数路径）和恒定0.5（分块），未写实现/模型/训练数据。

```
PARAM requested gain=0/protect=False/tile=256/max_side=None
ACTUAL dynamic zxh max_side=1600; mask protect=True/max_side=1600
max|out−in| = 0.14999985694885254

TILE constant0.5 input768×768 / tile512 / overlap64
output min/max = 0.0 / 0.5
zero pixel fraction = 0.3055555555555556
corner=0.0, interior[128,128]=0.5

SPLIT val_count=300
N=50:  overlap50
N=300: overlap300
N=350: overlap300
N=401: overlap0
```

本次读取快照SHA-256（若其他并行工作修改实现，以这些hash对应的行号为准）：

| 文件 | SHA-256 |
|---|---|
| train/train_unet.py | `14b6c161d0667308c3d1f236598f385f2d76578d77fafcdb172e3fe596f83081` |
| tools/gen_pairs_gpu.py | `2ee93b91698c619374a24794fda93ff3804d8e5ce55207205d4a69f521b13215` |
| turing_sdk/retouch.py | `83486ceea171c492b96a6f95b2cbc33b7b961b1ef26a69fce956361f5d3ac8b7` |
| turing_sdk/runtime.py | `a8f328859519d3f9a2bcc6b5064fdf7b1b0d7d0143bdf13d31792ed9e7ee3a04` |
| tests/test_sdk.py | `7b1c808e562917a7d3d791575d9b9829234ef122ea61b467eee42623171102d6` |

所有结论限于上述代码读取、确定性CPU替身复现，以及任务已说明的视觉异常背景；本次没有复核全部真实数据字节、所有运行进程的GPU绑定、模型原厂端到端输出或完成后的训练质量。
