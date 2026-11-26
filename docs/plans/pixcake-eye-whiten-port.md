# 原眼白像素算子：nearest-even Halide组件

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

`halide/generator/graph/eye_whiten.h` 已移植原EyeWhiten消费端中已闭合的供参点运算；独立 `eye_whiten_gain_fma.h` 新增显式供参FMA profile，baseline源码与既有consumer保持不变。`tests/eye_whiten_eye_consumer_contract.cpp` 已直接组合现有helper，验证供参每眼数值消费链，没有新增public wrapper。没有接入生产图，也没有改动 `eyeBright`/`eyeRed`。本模块与8034系列原亮眼、iris RedEyeReduction是不同路径。

batch73–78历史独立合同注册51＝47继承＋input-LUT host1＋histogram三后端3，仅新增4项fresh CTest单次调用全部PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能；UI29与历史快照保持。[Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) / [父级报告](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) 记录五路准备和依赖P完成后6来源gate、17数值任务、36组/37变体负例整批PASS，无数值bugfix轮；供参图像整链三后端各24,000,000 byte零差异。局部CV8UC1、format1 byte blur条件闭合，bit0更正为外部R9=-1，histogram/final-support两份mask保持独立。原producer/ROI、backing/color、native allocator continuity、Windows运行时/GL采样与照片仍缺，完整mask/production/full-beauty false。本页眼白结果未重跑；以下是Task72历史47与reader FAIL→修复：[Whole batch69-71 acceptance](pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 与 [父级实际报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) 记录供参GrayU8 unsigned GE、positive-I32 radius及logical-F32 histogram cutoff。三路并行开发全部READY后首轮17项private jobs全PASS，6文件一起promote、CMake一次append；公共5项实际PASS后summary reader因CTest4.4彩色格式FAIL，旧raw run/reader保留，修复后ENTIRE original17＋public5 records只读重验与4项reader负例PASS，无numeric/CTest重跑、fit或tolerance修改。最新流程为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收。[batch65–67](pixcake-face-highlight-port.md#parallel-batch65-67) 保持历史；当时actual image/depth/format与blur连接未知现已由条件局部CV8UC1、format1 byte路径及供参整链取代；原producer/ROI、mask/geometry、native step/continuity、lifecycle/upload/sampling与Windows/photo仍缺，whole-mask/production false，无UI/AOT/adapter或feature完成状态升级。详见 [Task54/55 canonical](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)：actual controls→parents→uniforms→颜色算术的CPU/CUDA/OpenCL composition PASS仅供参sampled colors/masks，新增0注册，steps仅上传/检查；P+0x62 Boolean writer/reset静态闭合不证明payload有效或真实frame。本页眼白源码/既有consumer及结果未重跑，原ROI/额外资源producer与Windows/照片边界保持。

## 已确认来源

原material render为 `0x147f2e4e0`，实际调用三段颜色循环，而非只按函数名归类。原参数100004是祛红血丝，100005是眼白净化；原表没有min/max/default，不能自行补成原宿主事实。

| 接口 | 已移植原算术 |
| --- | --- |
| `masked_deltas` | byte mask与gate取min；两段加权颜色delta，中间先截断为byte再进入第二段 |
| `evaluate_degree_baseline_nearest_even(Color, Expr gainF32)` | 实际四处系数先MULSS再CVTSS2SD；±1走加正零/正零减x，其余独立F32乘后加正零；baseline代码不变 |
| `evaluate_degree_fma_nearest_even(Color, Expr gainF32)` | 独立header移植原优化分支，先窄系数再FMA +0；有限F32/RNE profile，详见下节 |
| `combine_nearest_even` | 原颜色先加D1，再加D2，每步F32舍入，最后nearest-even转整数并裁到byte |
| `composite_nearest_even` | 接受已经warp的byte颜色与供参残差/opacity，保持原乘加顺序和第四字节 |
| `prepare_field_nearest_even` | 只消费已经求值的第一delta，保持F32平方→1/256→负号边界，再执行平台exp及F32窄化 |
| `residual_nearest_even` | 原crop与已经warp并量化为byte的baseline之差，逐通道乘供参F32 field |
| `coverage` | 对已重采样的末通道执行严格 `C > float32(0x3f7fbe77)`，输出F32的1或正0 |
| `change_map` / `merge_changes` | byte绝对差与byte最大值，不擅自改变两眼先后更新顺序 |
| `final_gray_maps` | 独立供参灰度s/g生成二值支持与保留灰度值的变化图：`(s>1?255:0, g>1?g:0)`；不互相冒充 |

输入前三个存储通道是对称计算；没有推断RGB/BGR。所有byte颜色、mask/gate必须是U8，delta/residual/opacity必须是F32，构图时校验类型。原始crop、残差crop和复合crop是独立参数，不能因为尺寸相近就互换。

两段delta的核心为：

```text
a = min(M1, G); b = min(M2, G)
K = float32 bits 0x3b808081
V1 = f32(float(T1*a + O*(255-a)) * K)
D1 = f32(V1 - float(O))
I = byte(trunc(V1))
V2 = f32(float(T2*b + I*(255-b)) * K)
D2 = f32(V2 - float(I))
```

不能把K替换为精确实数1/255，也不能删去中间byte。例如O=100且第一mask为0时，原F32 D1仍有 `2^-17` 漂移；这只是内层值，不是完整效果零强度行为。

残差为 `R=f32(f32(float(original_crop)-float(warped_baseline))*H)`。coverage阈值是原double中准确保存的F32值 `0.9990000128746033`，不是实数0.999。目标平面由调用者提供；field可单独供参，也可由baseline求值后的第一delta按已确认原公式生成。gain为供参F32；没有推断UI范围、默认值或归一化。原颜色槽O/T1/T2及mask M1/M2/G保持独立，不按槽名猜模型平面或RGB/BGR含义。

## 数值前提与GPU收缩修复

**整个组件仅验证round-to-nearest-even F32前提。原宿主MXCSR、FTZ/DAZ和异常状态仍未知。** 转整数的操作数须有限且在原int32有效域；没有给未验证的溢出/非有限输入补新语义。

初次GPU代码即使使用StrictFloat仍收缩成FMA，delta最大差1.52587890625e-5。普通“double计算后cast回float”也被LLVM缩回F32并重新融合；保留的反例使输出byte从原5变成6。因此没有把ULP容差当作最终验收。

最终每个原F32步骤先以F64准确计算，再通过不可消除的显式F32窄化形成舍入边界：CUDA使用 `llvm.nvvm.d2f.rn`，OpenCL使用 `convert_float_rte`，CPU使用严格float cast。原整数和、K比特、中间截断与运算顺序不变。类型转换是为了实现原阶段舍入，没有增加用户配置。

GPU必须支持FP64；OpenCL目标还须启用CLDoubles。没有低精度fallback。现有生产图未调用此组件，所以v45后端能力与速度不变。局部resident-input测量表明此方法确有额外开销，不能拿小图计时推算完整效果性能。

新增field严格保持进入exp前的原F32阶段；exp采用F64平台函数再显式nearest-even窄化。在每后端7,091,712个lane中，pre-exp参数全部逐bit一致，field与主机double exp再窄化零差异，与主机expf有591处相差1 ULP。**此数学库比较不替代原Windows CRT验证，也没有放宽此前任何bit-exact门槛。** F64 exp内部合法FMA不等于原F32步骤被收缩；原七函数PTX的零FMA证据独立保留。

field仅验证输入、F32平方和pre-exp参数均有限的域。原degree范围未知；不把测试乘数说成原控制范围。数学库末位差异可能传播到后续byte或阈值，完整效果仍不得据此声称原宿主等价。

## 实际检查

三后端均完成原262,656个供参像素与新增1,048,576个像素；独立SSE参考显式设置并核对nearest-even。原始函数字节、调用链和SSE参考另留证，不执行原PE。

| 后端 | F32逐bit比较 | U8精确比较 | 类型负例 |
| --- | ---: | ---: | ---: |
| CPU | 38,076,928，零差异 | 58,592,768，零差异 | 38项拒绝 |
| CUDA | 38,076,928，零差异 | 58,592,768，零差异 | 38项拒绝 |
| OpenCL | 38,076,928，零差异 | 58,592,768，零差异 | 38项拒绝 |

F32总数为旧12,861,952加新增baseline gain 25,214,976；byte旧数不变，类型负例为旧30加8。baseline的±1不是copy：`-0 + +0`产生+0，-1走`+0-x`；其它gain保留独立F32乘和加正零。原优化CvScale先将alpha窄为F32再FMA，最小负subnormal×0.5可输出-0，而baseline输出+0；原运行时分支仍未知，不能声称两profile通用逐bit等价。新FMA供参选项见下节，未改变baseline或默认接线。

覆盖全部byte pair、mask/gate、截断反例、nearest-even halfway、裁剪、不同crop、signed residual/zero、coverage阈值两侧、第四字节和已保存的FMA反例。此表包含pre-exp阶段，**不把field的超越函数输出计作原F32逐bit相等**。末端另覆盖全部65,536个独立灰度对，证实 `(2,2)` 输出 `(255,2)`，而非两个二值mask；未选中灰度来自原新分配Mat的清零路径。没有delta ULP容差。

原两个灰度selector已确认走同一函数且swap=0。测试直接复用既有 `bright_eye::grayscale_u8(c2,c1,c0)`，再接双图接口，穷举全部16,777,216个供参U8三元组，新增50,331,648个精确byte比较；没有新增另一份灰度算法。既有原核208组/71,472 byte证据本来就同时覆盖3/4通道及swap=0/1，已重新核对。

该U8分支的固定公式为 `(3735*c0+19235*c1+9798*c2+16384)>>15`。**实际调用者M深度缺口现已闭合**：31个函数/140个指令见证证明成功非空normal-Mat路径读取image+0x64，等于0x401时channels=4，否则为3，再以`channels*8-8`构造type24/16；canvas、absdiff与maximum分配/复用保持完整类型，故M为CV8UC4/CV8UC3。后续`flags&0xff8`仍只能证明通道数，但已不是未闭合原因。absdiff实际输出槽为+0xb70/+0x8c8，+0xbd0/+0xc30后续已复用为矩形。外部像素backing、存储通道颜色含义与全管线布局仍未认证。

## 独立优化FMA gain profile

[新FMA报告](../../newnewbuild/evidence/next-original-beauty/eye-whiten-gain-fma/REPORT.md) 与 [验证记录](../../newnewbuild/evidence/next-original-beauty/eye-whiten-gain-fma/verification.json) 对应 `graph/eye_whiten_gain_fma.h::evaluate_degree_fma_nearest_even(Color, Expr gainF32)`。原worker `0x143fb8420` 的vector/scalar路径均先把系数窄到F32，beta为正0；实际四处gain先F32 MULSS后准确提升F64。±1仍执行AddEx的 `x + +0` / `+0 − x`，不是copy或翻sign bit。

此profile仅认证有限F32输入/gain及有限结果、RNE、FTZ/DAZ关闭、StrictFloat/Float64（OpenCL另需CLDoubles）。两个有限F32的乘积最多48个有效位、最小非零指数−298，最大乘积远低于F64 overflow，故非零乘积在F64中准确且为normal；准确F64乘积加正0后只做一次F32 RNE舍入，条件性等价于FMA32 +0，不能推广为任意double/FMA恒等式。exact负零乘积加正0得到+0；负非零乘积下溢则保留−0。父级独立 [Fraction/libm证明](../../newnewbuild/evidence/next-original-beauty/fma-wide-proof/RESULT.json) 核对17,481个finite pair及6个hardcoded exact witness。

新 `eye_whiten_gain_fma_contract.cpp` 在CPU/CUDA/OpenCL **各2,148,879次F32 bit检查、零差异**，硬件FMA交叉检查同数；每后端715,732个pair加length1–33尾部，20项类型拒绝、16个hardcoded witness。各有459,550项预期baseline差异（均为负零，不是失败）、10,932项exact-zero-product检查，无ULP容差。CPU保留F64乘/+0/窄化；CUDA编译为F64 `fma.rn`、OpenCL允许F64 contraction，在准确乘积域合法，不是删去原F32舍入阶段。原field的591项host expf≤1 ULP及未认证Windows CRT边界不变。

源/产物验收核对42个original span、339个direct call、34个indirect operand、66份frozen input、10份compiled artifact及3个local tamper拒绝；父级当时已独立运行FMA verifier PASS。Task40/41历史header/test/追加后CMake SHA分别为 `99ebfa742d303f0047c6ff35fef394046357d7f0bd3602a085cf8c76a3f34319` / `1dbcdaa7479b12638b4e9c00d5af9eb055eeb8ba7fb3d349c1be5c7fb567f307` / `ac985ebaf5c915dd8508bed7b6cbfa99f7cc5886083ce52285c2a2ef9588ffca`。旧13份source/CMake中12份逐字节不变，CMake仅追加3-backend block，完整旧文件为其prefix。baseline与既有consumer未改，原capability-11实际dispatch及宿主状态仍未知；无默认选择/生产接线，不是FullEyeWhiten或照片功能。

Task40/41历史注册为 **23项继承＋当时fresh FMA三后端3＝26项**，当时旧23未重跑；[父级汇总验收](../../newnewbuild/evidence/next-original-beauty/continuation-40-41/REPORT.md) PASS保留。Task45的30＝继承29＋新Sharpness runtime host1保留为历史快照；Task47历史 **33＝继承30＋当时export三后端3**，当时旧30未重跑，不是fresh33矩阵或33项功能；历史51及Task72历史47、Task67历史42、Task64历史41、Task54历史37、controls36/projection35快照见 [whole-batch canonical](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)，export见 [SkinAdjust export scalar component](pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component)。原resource静态身份/metadata条件注册进展不证明live worker delivery；[FixedSize fresh host资格与旧审计FAIL](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件) 及GPU完整链FAIL/rsqrt新holdout gate CLOSED保留。Task43历史29项注册与 [SkinTemp scalar component](pixcake-skin-temperature-tint-port.md#skintemp-scalar-component) 结果保留。本节FMA各后端2,148,879次bit检查与下游consumer零差异为既有结果、未重跑；baseline/consumer、61份AOT输入、82份published、170份历史眼白、4份v45包与ledger分类不变。

新增 [gain下游组合证明](../../newnewbuild/evidence/next-original-beauty/eye-whiten-gain-consumers/REPORT.md)：在有限F32、RNE/FTZ/DAZ关闭、beta=+0、相同±1旁路和合法转整数域内，两分支只可能相差中间+0/−0。D1平方消除零符号；combine的U8原值转为非负F32，第一加法不可能得到−0，故两次加法的位及最终byte相同。因此该条件下，gain dispatch未知本身不改变这些byte/field消费输出，**不等于D1/D2中间位相同**。私有三后端各核对1,572,864次独立gain位、保留368,640次零符号差异、1,179,648对pre-exp位、393,216对field位和393,216对byte，consumer零差异。没有新增注册合同或重跑旧合同；原WinCRT准确性、FP状态、输入producer、真实照片与其它消费路径仍不在此证明内。

## 原仿射与线性采样组件

`graph/eye_whiten_affine.h` / `tests/eye_whiten_affine_contract.cpp` 已实现供参forward 2×3矩阵的CPU几何准备：先转F64并求逆，非零det取逆、零det走原零矩阵路径；列/行分别按1024做nearest-even量化，再按原wrap加16、coarse>>10、short饱和及5bit phase生成I16xy/U16phase。5个函数/22个见证及CPU/CUDA/OpenCL每后端30,816个host-axis、4,963,275个packed值检查通过，覆盖24个forward矩阵和随机wrap，16项非法域拒绝。非有限或int32量化溢出属于拒绝的未支持域，不为原未定义行为补语义；要求host RNE、FTZ/DAZ关闭。GPU只生成整数坐标，CPU几何不是第二像素引擎；不猜quarter-image-center或UV映射。

`graph/eye_whiten_warp.h` / `tests/eye_whiten_warp_contract.cpp` 已直接移植原5bit INTER_LINEAR、零常量边界的U8/F32 C3/C4采样；输入为上述已量化坐标，不是另一个“供参已采样颜色”接口。U8原15bit表phase0修正已证明与分母1024式逐byte等价；F32保留四次乘法和左结合累加，每步显式RNE。CPU/CUDA/OpenCL各2,867,200次U8与11,468,800次F32精确检查、18项非法构图检查通过。此为原CV warp数值移植，不猜GL采样profile。两组件计数分别列示，不累加成整项效果通过率。

`tests/eye_whiten_affine_warp_contract.cpp` 已将供参forward矩阵→实际axis→I16xy/U16phase→原sampler→第四F32通道coverage连成一张Halide图。新 [composition报告](../../newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/REPORT.md) 与 [PASS收据](../../newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/verification.json) 已就绪：CPU/CUDA/OpenCL各160组矩阵/shape运行，5,760个axis、39,648个packed值、39,648个U8、52,864个F32及13,216个coverage输出全部精确。实际coverage接受2,040、拒绝11,176，其中793个非零分数边界、10,383个零边界，遇到1,021种phase。额外7个gate-only见证单列；矩形常1额外通道的非满coverage上界为31/32，1023/1024与1022/1024是阈值算子见证，不能冒充实际warp边界样本。该组合证明供参数值接线，不认证原照片坐标；父CMake矩阵的独立验收范围见下文。

### 固定512×384前处理复用同一原仿射

[前处理报告](../../newbuild/evidence/next-original-beauty/eye-whiten/image-preprocess/REPORT.md) 与 [验证记录](../../newbuild/evidence/next-original-beauty/eye-whiten/image-preprocess/verification.json) 确认实际 `0x14225d230→0x143a6dc30`：选定format 0x300/0x301分支包装CV8UC3源/目标及2×3 CV32F矩阵，以flags=1、border=0、scalar=0调用同一个 `0x141fb8730`。调用者固定输出512×384。这不是普通resize；已有affine与sampler在供参矩阵边界覆盖此数值算法，无需新增实现。前处理forward矩阵与后续每眼backprojection矩阵分别提供，未证明两者互逆；原ROI生产者、外部backing和颜色语义仍未闭合。

## 每眼数值消费链组合

[每眼组合报告](../../newbuild/evidence/next-original-beauty/eye-whiten/eye-consumer/REPORT.md) 验证全部14个fixture的全源阶段，源尺寸固定512×384、供参输出ROI为19×13。CPU/CUDA/OpenCL各44,067,856次F32逐bit及8,292,116次U8精确比较，零差异；这些是本组合独立计数，不与旧组件累加成完整功能指标。

```text
独立供参Bbyte3/T1/T2/M1/M2/G → masked deltas → 两个baseline F32 gains → ordered color
仅第一evaluated delta → field + constant-one第四通道 → actual warp → H/coverage
同一Bbyte3的baseline clone → actual warp → 与独立original compensation crop求residual
corrected color → actual warp → 与另一个original composite crop、residual、coverage求Color4
```

七个有界原函数与两个caller窗口正向绑定B：实际+0x1200 descriptor同时进入masked与combine，包装CV8UC3后clone到+0xe70供baseline。B与两份original crop不别名；补偿crop和复合crop分别初始化与绑定。C3 original测试适配器显式追加第四字节哨兵77，C4 original独立提供变化的第四字节；这不证明原C3分支有alpha，第四字节与Bbyte3也不混同。

独立SSE/整数oracle检查实际连图的所有中间值及输出；field使用 **target narrow-double-exp数学模型** 对照host double exp，整链逐bit匹配不等于原WinCRT expf已认证，旧host expf≤1 ULP结果仍独立保留。λ1改变H，λ2在λ1固定时改变颜色而不改变field。只有补偿original等于复合original前三字节的兼容供参零gain fixture证明每眼identity；独立original的零gain反例仍会变化，不称global NoEffect、FullEye或实际照片等价。实际常1矩形warp的coverage为1或≤31/32；1023/1024与1022/1024仍仅是另列gate-only见证。T1/T2、mask与gain仍是供参，没有恢复producer。

独立构建沿用 `halide/tests/readable`：

```sh
cmake -S src-tauri/pm-halide-worker/halide/tests/readable \
  -B build/readable-beauty-contracts -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/readable-beauty-contracts
CUDA_VISIBLE_DEVICES=1 HL_GPU_DEVICE=0 ctest \
  --test-dir build/readable-beauty-contracts -R 'eye_whiten_(cpu|cuda)_contract' --output-on-failure
HL_GPU_DEVICE=1 ctest --test-dir build/readable-beauty-contracts \
  -R eye_whiten_opencl_contract --output-on-failure
```

设备编号是本机示例，不支持FP64/目标设备的运行会失败，不静默算通过。

## 新闭合的消费端证据

原程度表达式的可写对象虽无初始文件数据，其选定写入者已找到，静态绑定至 `MatOp_AddEx`；实际assign槽保持dtype。新证据确认四处系数MULSS后CVTSS2SD，raw delta以type0x15分配并移动到实际求值头，故CV32FC3分配与baseline转换精度缺口已闭合。求值在combine与第一delta的field路线之前；原优化FMA分支选择和原宿主状态仍未认证。

原常量图像对象也已沿getter/构造/assign/fill确认：coverage额外矩阵为单通道F32、填1；选定画布kind0x30填0。这不是凭ASCII类型号推测。经文件内明确的新旧IAT记录与66个标准导入描述符核对，原field unary槽静态对应 `expf`；卧蚕下缘三处调用对应 `atan2f/cosf/sinf`。未执行、修补或解包原程序，原Windows CRT数值实现未运行验证。

因此平方、1/256、负号与expf的field准备顺序已有来源，并已作为独立公式移植。baseline程度求值、实际raw delta深度、实际M深度及供参仿射/采样均已有独立实现与证据，并已通过每眼数值组合；固定前处理同一affine算法身份也已闭合。原CRT末位、运行时优化分支、目标平面/mask语义与实际ROI仍未认证；下面的新证据已闭合本renderer的RGB写回，不再把末端虚调用称为未知的额外全局RGB合成。

## 实际平面槽与原始输出硬边界

[plane-extraction报告](../../newbuild/evidence/next-original-beauty/eye-whiten/plane-extraction/REPORT.md) 将左眼material `+0x428/+0x488/+0x4e8/+0x548`、右眼 `+0x5c0/+0x620/+0x680/+0x6e0` 分别绑定为 **T1/M1/T2/M2**；实际kernel参数顺序为 **M1/M2/T1/T2**，G独立。消费端要求连续U8 C3目标与U8 C1 mask/gate，实际域512×384；这不认证外部buffer或原始输出的尺寸。四处转换均请求U8、scale=1、offset=0，**不是255归一化**，未新增pack API或生成输入。

硬依赖在material `+0x328` 的raw storage及 `[+0x358,+0x360)` 尾部两个整数元数据；此处没有被认证的decoded-image/planes接口。不能从下游Mat包装反推backend布局或producer。`CurrentBitmapBlob` 在成功非空normal路径的Depth8已闭合，但外部存储/颜色与上述raw metadata仍阻塞；它不是已认证的 `RoutedLayer`。已有资源盘点只限定其实际检查范围，不以“模型全局不存在”解释此边界。backend/layout/producer检查保持停止。

## 实际逐眼图像写回与末端map

[crop-output-binding报告](../../newbuild/evidence/next-original-beauty/eye-whiten/crop-output-binding/REPORT.md) 保留41函数、13窗口、123见证，197,028次byte检查及另列131,072次条件零gain检查。入口image `+0x38` 在 `RBP+0xf70` 包装为非拥有Mat；显式step=0由构造器取width×channels，renderer内没有整帧clone。Q直接copyback到此Mat的ROI。眼2从眼1已写回的当前frame读取，重叠时必须顺序执行，不能各读初始frame。

补偿clone `+0x10b0` 与fresh composite clone `+0xd50` 是不同分配；选定normal路径内每眼两份original的前三存储字节相等，code1仅丢弃第四通道、swap=0。它们仍不等同于固定尺寸B。此绑定把既有供参数值profile的**条件每眼零gain identity**接到实际original crops；不证明global NoEffect、公共零参数可达、真实位置或原Windows执行。旧独立original反例对其供参单元仍成立，旧测试/报告不改。

实际最后虚调用 `0x149353750+0x78 → 0x147f35c10` 将gray change复制到material `+0x100`，并更新point vectors；binary support独立复制到material `+0x78`。RGB逐眼写回此前已完成。下游共享caller的图像所有权、预存mask storage与entry backing的外部别名仍未认证，不把该虚调用解释为material内另一个未知RGB merge。

既有资源只读盘点核对241个模型manifest与768份配置；lookup字面量0xb70fca85/0x88bd92aa未得到精确模型ID绑定，85条相同output-name只是名字匹配。该有界结果不证明全局不存在模型，不做新转换/推理，也不重启已停止的producer追踪。

## 尚未生产启用的原因

原目标平面T1/T2、mask M1/M2/G及gain的语义/实际来源、raw storage与尾部维度元数据、宿主浮点环境、source pose/实际ROI、native CPU替代分支、完整颜色空间状态、外部存储别名和下游caller所有权仍需真实输入与验证。material内逐眼RGB copyback与末端map目的地已经闭合。没有用项目近似颜色公式生成这些平面，也没有拿当前106点猜原ROI。此前被拒绝的194/姿态、SkinUnify/SkinDB、backend-layout、生产parsing和HairGloss恢复保持停止。

源字节与供参参考：`build/evidence/next-original-beauty/eye-whiten/pixel-operator/`；残差/coverage消费端：`remaining-consumers/`；显式FMA修复和阶段验收：`halide-component/fma-fix/`、`post-components/`与`field-component/`；末端双图来源：`final-mask/`；供参U8灰度分支复用与最终三后端：`gray-reuse/`；独立九项合同：`final-components/`；选定表达式/常量/IAT补充验证：`degree-expression/`。旧失败、旧容差尝试和旧报告均保留。

新增证据（旧报告冻结）：

- [实际M深度](../../newbuild/evidence/next-original-beauty/eye-whiten/caller-depth/REPORT.md)
- [gain数值dispatch](../../newbuild/evidence/next-original-beauty/eye-whiten/gain-evaluation/REPORT.md) 与 [baseline组件](../../newbuild/evidence/next-original-beauty/eye-whiten/gain-component/REPORT.md)
- [原线性采样](../../newbuild/evidence/next-original-beauty/eye-whiten/linear-remap/REPORT.md) 与 [仿射/采样/coverage组合](../../newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/REPORT.md)
- [供参仿射验证](../../build/evidence/next-original-beauty/eye-whiten/affine-sampling/verification.json)
- [每眼完整数值消费链](../../newbuild/evidence/next-original-beauty/eye-whiten/eye-consumer/REPORT.md) 与 [同一仿射前处理](../../newbuild/evidence/next-original-beauty/eye-whiten/image-preprocess/REPORT.md)
- [既有资源有界盘点](../../build/evidence/next-original-beauty/eye-whiten/existing-resource-inventory/REPORT.md)

历史父级独立CMake验收为 **旧19 + 另构建每眼三后端3 + 新卧蚕runtime host 1 = 23项**：前两段日志见 [matrix19.log](../../newbuild/evidence/next-original-beauty/final-consumers-matrix19/matrix19.log)、[CMake快照](../../newbuild/evidence/next-original-beauty/final-consumers-matrix19/CMakeLists.snapshot.txt) 与 [added3.log](../../newbuild/evidence/next-original-beauty/final-consumers-added3/added3.log)。第三段仅新target `pm_silkworm_runtime_contract` 构建/CTest通过，见 [ctest23.log](../../newbuild/evidence/next-original-beauty/runtime-component-ctest/ctest23.log)。既有22项源码合同未改，未重跑；不是一轮fresh 23矩阵，也不是23个生产功能。各组件仍受baseline RNE、供参源输入和CRT边界约束。父级最终接收见 [REPORT.md](../../newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.md) 与 [REPORT.json](../../newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.json)，仍明确生产与完整原效果未认证。

v45安装包仍按其实际84a33909源码构建与62d2afdc文档证明保留。本轮独立EyeWhiten组件源码保留为可审查工作区修改，没有提交；不把旧包构建身份改成新代码。生产AOT61项、ABI、29控件、旧包和用户窗口均不改。
