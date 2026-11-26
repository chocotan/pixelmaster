# 原皮肤清晰度 SharpnessSkin：数值核与原输入边界

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

原 `SharpnessSkin` 的工厂、shader与标量绑定现已闭合，替代此前“仅附近公式、实现入口未知”的结论。数值核位于 `halide/generator/graph/skin_sharpness.h`，没有接入生产图或新增控件。

## 原实现身份

原工厂精确比较 `SharpnessSkin` 后调用构造函数 `0x143e19930`，vtable为 `0x148e66e20`。它与 `SharpnessFace`、`SharpnessRaw` 是不同构造分支；不能用RAW亮度双频公式替代。

| 原输入 | 已验证映射 |
| --- | --- |
| ParamFlag | 8070，`EnhanceSkinSharpness` |
| Count 468 | float32 `468 * 0.01` → `4.679999828338623`，是增强系数 |
| Threshold 0 | float32 `Threshold / 255` →0 |
| Radius | `0.7300000190734863`，步长为Radius/缩放后尺寸 |
| 锐化Program | `0x88`，`SharpnessWithMask.frag/.vert` |
| 模糊Program | `0x22`，`SimpleGauss.frag/.vert` |
| Mask enum 0 | `MASK_R`，不是按名字猜皮肤蒙版 |
| NOWARPMASK | 原初始化默认关，其他运行状态未据此认证 |

FixedSize 2000保持面积：它不是长边2000。选定分支现有独立CPU几何组件，精确顺序与缓存边界见下节；尚未接入生产缩放。

## 选定FixedSize运行时几何组件

Task45新增 [skin_sharpness_runtime.h](../../src-tauri/pm-halide-worker/halide/generator/graph/skin_sharpness_runtime.h) 与 [host合同](../../src-tauri/pm-halide-worker/halide/tests/skin_sharpness_runtime_contract.cpp)，独立CMake仅追加一个host target/test。`changed_source_request_nearest_even(Size)` 只覆盖选定SkinTexture/8070的EnableFixedSize=true、FixedSize=2000：正I32源尺寸先求F64 aspect=W/H，再对4000000/aspect执行SQRTSD语义，**先向零截断height**，将该整数提升F64后乘aspect，另行加F64 .5并向零截断width；随后各自向上对齐偶数、分别cap到源尺寸，最后检查两维都>10。4000×3000→2310×1732，4688×7028→1634×2448；999×777的独立源cap保留奇数。极薄图计算出的0保留，不clamp到1。原cache相等分支同时跳过数学与>10 gate，因此 `eligible_changed_source` **仅表示fresh/changed-source路径资格，不是整个render的无状态判据**。

独立 `blur_step_nearest_even(Size,float radius)` 接受供参F32 Radius，按原CVTDQ2PS先将正尺寸窄为F32，再以DIVPS语义求两轴步长；`selected_radius` 为bits `0x3f3ae148`（`0.730000019f`）。负radius、signed zero与subnormal仅是有限算术profile，不推测UI范围。组件要求严格F32/F64、SSE2 host RNE且FTZ/DAZ关闭，编译使用 `-ffp-contract=off -fno-fast-math -frounding-math`；volatile width product保留原MULSD与ADDSD分开舍入，不能融合FMA。无任意FixedSize/非fixed ScaleOpt选项，无实际resize、mask、sampler或生产接线；这是CPU几何准备，没有新增像素引擎。原Windows FP状态仍未观察。

当前组件资格以 [fresh parent qualification](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-runtime-parent-qualification/REPORT.md) 与 [固定验证记录](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-runtime-parent-qualification/verification.json) 的 **PASS_FRESH_SOURCE_RUNTIME_QUALIFICATION_WITH_PRIOR_AUDIT_FAILURE_RETAINED** 为准。新目录run-04重新编译GCC strict/native、Clang strict、ASan+UBSan并单独构建/CTest新host，五次各20,337组geometry与10,080组step pair及FP状态恢复均PASS；独立SSE2 oracle、三种替代几何算法反例、F32维度窄化反例与真实非法域/FP profile拒绝均检查。原worker五个完整函数、7,997条指令、53个source site与9个data pin独立核对。新manifest `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92` 固定45 inputs、171 artifacts，3项local tamper拒绝及61份AOT输入、82份published、170份历史眼白、4份sealed-v45专项检查PASS。Task45历史为 **30 registered＝29 inherited＋新host1**，当时旧29未重跑；Task47历史 **33＝30 inherited＋3 fresh export**，当时旧30未重跑；Task50历史34保留。历史projection **35＝34 inherited＋host1**；Task54历史 **37＝36 inherited＋新BrightEye uniform host1**，当时仅新host fresh PASS、旧36未重跑；batch73–78历史 **51＝47 inherited＋input-LUT host1＋histogram三后端3**，仅新4项fresh CTest单次调用全PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能，见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)。全部五路准备＋依赖P完成后6来源gate、17数值任务、36组/37变体负例整批PASS，无数值bugfix轮；供参图像整链三后端各24,000,000 byte零差异，局部CV8UC1/format1条件闭合、bit0来自外部R9=-1，不认证原producer/ROI、allocator continuity、Windows/GL采样或照片。完整mask/production/full-beauty false；Task67历史42与Task64历史41保留。以下Task72的47与reader故障/修复保持历史：三路全部并行开发READY后首轮17项private jobs全PASS、6文件一起promote/CMake一次append；公共5项PASS后summary reader因CTest4.4彩色格式FAIL，旧raw run/reader保留，修复后ENTIRE original17＋public5 records只读重验与4项reader负例PASS，无numeric/CTest重跑、fit或tolerance修改。最新流程为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收；whole-mask/production false，无UI/AOT/adapter或feature状态升级。controls36与projection35旧验收保留，UI仍29，见 [Task54/55 canonical](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)；供参sampled-color三后端composition PASS与P+0x62 Boolean writer/reset静态闭合均不证明payload/ROI/采样或Windows，有限坐标composition不修复fullSharpness32/36、5,864 byte/max3 FAIL或8 subnormal unknown。本host header/test与fresh manifest不变，CMake此后追加export三后端、BrightEye几何/投影/controls/uniform host块及8068三后端/host remap/factor块，batch69–71另一次追加compare三后端/radius host/cutoff host块，batch73–78只追加input-LUT host/histogram三后端一次，共历史51；所有旧prefix pins不刷新，见 [source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json)；CMake完整旧prefix SHA仍为 `580fe082f59d4d35d0697521216f42c88d91d3196702ced4cfc09a5098c8f148`，AOT/ABI/29控件及398分类不变。

**旧验收失败保留：**[ACCEPTANCE-ADDENDUM](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-runtime-component/ACCEPTANCE-ADDENDUM.md) 取代 [原组件REPORT](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-runtime-component/REPORT.md) 中预期global PASS措辞；原strict manifest `a2d269e01eeaae087f216566abb007578263486c4731afb1f300c586938eb418`（78 artifacts）不改，旧global preservation仍FAIL。[reconciliation](../../newnewbuild/evidence/next-original-beauty/concurrent-evidence-reconciliation/REPORT.md) 记录同会话plane审计输出、registry REPORT/source pins三项并发变化及当时另15,051个旧文件不变；审计的CTest show-only又意外重写旧LastTest.log，当前旧artifact仅77/78匹配（log expected `7ef3c24b…`、current `c8aaecd0…`）。未恢复旧log或刷新旧pins，失败记录保留。上述fresh PASS只认证新build，不修复旧strict失败，也不宣称当前15,054文件全局不变；[continuation-44-45父级汇总](../../newnewbuild/evidence/next-original-beauty/continuation-44-45/REPORT.md) 已实际通过 `PASS_FRESH_HOST_COMPONENT_WITH_CONDITIONAL_INPUTS_AND_PRIOR_FAILURES_RETAINED`，旧global preservation字段仍为false。公开资产SHA不变，无用户数据丢失；此几何结果不修复下述GPU完整链FAIL或生产输入缺口。

## 已移植数值核

`simple_gauss` 接受已采样的9份RGBA，顺序严格为中心、−x、+x、−y、+y、(+x,+y)、(−x,−y)、(−x,+y)、(+x,−y)。RGB依次累加，中心权重1/4、四轴各1/8、四角各1/16；alpha取中心。只做一次，不把Count当作模糊次数。

`enhance` 接受分别采样的src、base、blur及mask.r：

```text
D = base.rgb - blur.rgb
D = max(D - threshold, 0) - max(-D - threshold, 0)
a = alpha * mask.r
if a > 0:
    rgb = mix(src.rgb, clamp(src.rgb + factor * D, 0, 1), a)
else:
    rgb = src.rgb
output.a = src.a
```

不补强度/mask/最终输出clamp。调用方必须提供采样值；这个模块不生成ROI、蒙版、网格或未知重采样。

## 实际检查

CPU、CUDA、OpenCL各执行22,528个RGBA比较，覆盖全部9个冲激权重、不同alpha、0/正负阈值及相邻float、失活精确归零、soft/超1/负mask和强度、零系数、源RGB超界，以及“先clamp再混合”和“末尾再clamp”的反例。每后端9,928个门控/alpha值逐bit核对。

| 后端 | 锐化标量最大误差 | 原GL锐化最大误差 | 相同采样值下原GL模糊误差 |
| --- | ---: | ---: | ---: |
| CPU | 0 | 1.19209e-7 | 0 |
| CUDA | 1.19209e-7 | 1.19209e-7 | 0 |
| OpenCL | 1.19209e-7 | 1.19209e-7 | 0 |

容差保持5e-5。原GL测试编译四份原vertex/fragment，显式指定RGBA32F纹理条件；CUDA/OpenCL/GL在RTX4080 SUPER执行。四份原shader篡改负例也通过：只修改私有副本后，Ninja重新配置并因SHA不符拒绝。

**采样限制保留：**直接把理想float32双线性采样当作GL实际采样的初次比较失败，单样本最大偏差0.00216061。随后独立捕获GL真实9份采样值再送入原Halide数值核，验证的是权重/顺序/alpha计算，不能据此宣称插值、缩放或全图效果等价。初次失败日志未删除、容差未放宽。

复现沿用 `halide/tests/readable` 独立CMake项目（与卧蚕共用）：

```sh
cmake -S src-tauri/pm-halide-worker/halide/tests/readable \
  -B build/readable-beauty-contracts -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/readable-beauty-contracts
CUDA_VISIBLE_DEVICES=1 HL_GPU_DEVICE=0 ctest \
  --test-dir build/readable-beauty-contracts -R 'skin_sharpness_(cpu|cuda)_contract' --output-on-failure
HL_GPU_DEVICE=1 HL_OCL_DEVICE_TYPE=gpu ctest \
  --test-dir build/readable-beauty-contracts -R skin_sharpness_opencl_contract --output-on-failure
```

GPU编号是本机示例，未检测到设备会失败，不会静默计通过。

## 整项生产接线还缺什么

原render消费上下文中已有的per-face输入map，或global fallback指针；本阶段不生成语义蒙版。运行时degree写入及这些既有输入的生产者仍未闭合。

本轮已沿实际消费端补齐一部分边界：虚槽+0x68保存的是mask纹理样输入，并非从该对象提取人脸顶点。默认顶点来自标准全画布VBO，源/ROI/mask UV在初始化状态覆盖完整规范化画布；可选矩阵和有效入站source状态仍未观察。不能继续把这个指针统称为“缺失原人脸网格”。

新建base/blur纹理请求GL_LINEAR、CLAMP_TO_EDGE、无mipmap以及**unsized GL_RGBA / GL_UNSIGNED_BYTE**。这是静态请求，不能直接认定原Windows实际精度/状态；Linux实测该请求得到8/8/8/8位。原实际source纹理状态、mask语义/生产者、有效变换、framebuffer转换/dither及完整采样精度仍缺，不以当前skin mask或106点替代。

旧独立系数探针解释了RGBA32F、32×8样本：轴向q与交叉项z分别量化，权重 `[1-qx-qy+z,qx-z,qy-z,z]`。旧42批次/3,208,804通道、9,216个float值及odd/U8失败均冻结保留，见 `build/evidence/next-original-beauty/sampler-precision/REPORT.md`；不能用新校准改写旧结论。

### 私有point-sampler校准，非原shader直接移植

新解析fixed21 UV、U8→UNorm16 half-up与FBO q12模型使早期odd/U8 fixture通过，但 [sampler-holdout](../../newbuild/evidence/next-original-beauty/sampler-holdout/REPORT.md) 的两卡全buffer一致，**fixed21仍在16383×2失败**。其两卡共2,249,920点结果与所有失败保留，不把fixed21称为尺寸无关profile。

随后在capture前同时登记per-axis与max-dimension竞争假说。[QUALIFIED.md](../../newbuild/evidence/next-original-beauty/sampler-extent-holdout/QUALIFIED.md) / [JSON](../../newbuild/evidence/next-original-beauty/sampler-extent-holdout/QUALIFIED.json) 给出的有限结果是：两轴均取 `max(21,ceil_log2(max(W,H))+8)` 的模型，在RTX4080 SUPER/5090、615.71.09驱动、15种尺寸、每卡1,691,730点通过7项门禁；per-axis在10种尺寸失败，失败全部保留。F32源→float只要求≤5e-5，实测最大2.384e-7，**并非float逐bit一致**；U8源及FBO byte门禁在有限fixture内精确。

[私有Halide U8报告](../../newbuild/evidence/next-original-beauty/sampler-halide-u8/REPORT.md) 用现有Halide21 CLI重现46个U8 batch、每后端1,013,894点/4,055,576 RGBA值；CPU/CUDA/OpenCL与两GPU冻结oracle精确，另穷举65,536个UNorm16及66,049个q8系数对、拒绝11个坏协议。**84个F32-source batch明确排除**。这是测量后的功能数值校准，不是literal hardware实现证明、原shader源码特性或通用driver合同；没有public API/CMake/生产adapter，也没有新增依赖。它与眼白原CV五位sampler无关，不能互换profile。

因此选定U8 point-profile已有私有校准；实际incoming/source与semantic mask、frame/FBO、真实varyings、原Windows context仍缺。`SimpleGauss`九点算术和旧容差保持原样，不宣称全图或真实照片等价。

### 完整受控shader链的实际反例与诊断

[完整Basic→Gauss→锐化实验](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-full-pipeline/REPORT.md) 的输入与预测先冻结；旧61×47对照及新analytic小图各116,460 RGBA byte完全一致，但新random小图 `(31,11,B)` 出现预测170、实际169，较大图从Basic开始失败，原失败与全部样本保留。不能把point-profile通过升级为整图通过。

[算术诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-math-diagnostic/REPORT.md) 核对137,616个取样F32值均一致；有限正常值中，两处FMA的功能模型匹配34,404个原图值与2,048个预冻结随机tuple，并重现169。另有8个最小subnormal边界仍失败，原program binary为opaque，nvdisasm与cuobjdump均拒绝；这不是实际GPU指令或通用F32行为的恢复。[UV诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-uv-diagnostic/REPORT.md) 的triangle-area/RNE reciprocal、RTZ系数/求值模型在旧14组图匹配2,914,832 RGBA byte与1,457,416 UV float，但后续新视口已否定其通用性。

[组合profile](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-combined-profile/REPORT.md) 将上述模型联合冻结后独立预测：六组旧样本的discovery replay共66帧、103,766,856 RGBA byte精确，原 `(31,11,B)` 也正确预测169；这些旧样本回放不能升级为生产资格。四组新留出图的Basic/Gauss共8帧及其raw/UV精确，Sharpness仅32/36帧精确。769×515→577×387的四帧共5,864 byte不同，最大差3，故**完整shader链数值仍为FAIL**。捕获后改用诊断程序实测UV能解释全部失败的raw位与byte，但这只是原因隔离，不是独立预测或修复；初始冻结失败也不改写。

[同视口ROI诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-roi-diagnostic/REPORT.md) 在四种视口（含769×515）发现Basic与Sharpness ROI UV逐bit相同，排除了该语料内的锐化特有插值解释。原vertex源码transform feedback捕获四顶点的全部varying；769的40个F32值全匹配，四组顶点数组均匹配分别舍入的MVP，fused-MVP在其余新尺寸的位差不能解释769失败。TF-linked/MRT与未改原program的64项颜色对照通过，验证诊断有效，但这些捕获不进入预测。18个预登记坐标候选没有一个通过全部视口；RTZ面积倒数/系数/求值虽匹配769和997×673，却在811×541失败。原生CUDA `rcp.approx` 在三个面积上等于RNE，也未解释差异。当前未解点是**通用硬件插值平面建立规则**，不是原模型或ROI生产者；完整链保持Integrity PASS、numeric FAIL。只读审计核对763份文件并重算360份独立预测，见 [VERIFIED.json](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-roi-diagnostic/VERIFIED.json)。

新增 [全局斜率区间](../../newnewbuild/evidence/next-original-beauty/plane-interval-analysis/diagnostic-global-slope-intervals.json) 只描述捕获：四个focus视口的U跨行恒定、V跨列恒定，各轴一个F32全局系数以RTZ求值可拟合全部值，RN求值区间为空。实测系数不进入预测器。[系数诊断](../../newnewbuild/evidence/next-original-beauty/plane-coefficient-diagnostic/REPORT.md) 在每个视口的U/V约束下都有公共inverse区间；769/997的 `RTZ25(1/A)` 已高于允许上界，因此只在**精确numerator乘法→RTZ32系数**这一假说族内，排除所有≥25有效位的正确RN/RZ reciprocal。25–32位、RN/RZ及两种乘法staging共32个候选无一匹配保留的全部22个capture；不排除其他有偏近似或setup staging，也不恢复实际硬件公式。

[图元诊断](../../newnewbuild/evidence/next-original-beauty/plane-primitive-diagnostic/REPORT.md) 的33个accepted draw、三尺寸1008个TF float均匹配独立source MVP，167个artifact pin核对通过。原对角线下strip/list、反绕序、循环顶点、primitive顺序、provoking vertex、重复与单三角形隔离均零UV bit变化；同quad改对角线后，769/811/997分别有198018/110124/335491像素的U变化，V不变。alternate primitive1保留原系数，primitive0虽在内部跨轴恒定，却没有可行的**零截距**RZ U系数。它指向setup/anchor staging边界，不证明新公式或按尺寸修正；这些UV数不能累加为完整颜色链门禁或新增功能。

新增 [axis/area诊断](../../newnewbuild/evidence/next-original-beauty/plane-axis-area-diagnostic/REPORT.md) 中，SSE RCPSS一次Newton的两种staging×axis/area四候选均未通过旧22组，不能据此恢复area公式。9次预登记私有draw核对6,815,138个UV分量，并检查216个TF值零mismatch；固定H515、W769改为701或997时，各有390/515个V坐标位变化，且raw clip几何理想，排除该profile中任何axis-only `V=f(H)` 规则。固定W769的三项U不变仅为有限关系，不是全局证明。numeric FAIL、fresh full-image预测gate CLOSED；实测UV/系数不入预测器，无逐尺寸修补或新public sampler，硬件系数形成仍UNKNOWN。

[Task46 rsqrt诊断](../../newnewbuild/evidence/next-original-beauty/plane-rsqrt-diagnostic/REPORT.md) 的24个固定RN/RZ sqrt/reciprocal/rsqrt→square profile全部未通过旧22，最佳18/22、focus系数最多6/8；numeric **FAIL**、新holdout gate **CLOSED**，无新capture/observed-UV predictor/按尺寸修补/容差放宽。exact rational与独立integer-isqrt rounding、forward RTZ及tamper rejection自检PASS；硬件coefficient formation仍UNKNOWN。完整链fresh32/36、5864 byte/max3失败与8个subnormal未知不变，旧axis-only反例保持fixed H515时390/515个V变化。verifier固定670 tracked source/status，最后PASS在获准新增代码前；docs修改后不重跑该历史verifier，不刷新冻结记录，不把完整性PASS称为新source port或GPU资格。

[Task56实际GPU倒数实验](../../newnewbuild/evidence/next-original-beauty/plane-gpu-reciprocal-diagnostic/REPORT.md) 已在RTX4080SUPER运行冻结的8个 `rcp.approx.ftz.f32` /一次fused Newton、RN/RTZ乘法profile，保留PTX与新核的 `MUFU.RCP` 指令证据。两种area staging在该输入集同值。严格source-exact域仅8项，另14项仅描述比较；8个profile均在合格域内失败，最佳7/8仍在769×515有776,105个UV分量不同。完整old22不合格、新holdout gate保持CLOSED；没有按尺寸修正、实测UV预测输入或新GL捕获。[独立父验收](../../newnewbuild/evidence/next-original-beauty/continuation-56/REPORT.md) 复算及36份封存/负例核对PASS，同时保留数值FAIL；不能据CUDA指令认定GL固定功能实现。

新诊断的完整性/自检PASS与数值未知分开记录；实际coefficient formation仍未知，完整链仍为上述fresh32/36、5864 byte/max3失败，discovery六组66帧/103766856 byte结果不变。没有source helper或生产修复，GPU plane source与原Windows资格仍未闭合。

这些都是私有原源码实验：六份原shader字节锁定，私有GL上下文仅用自建RGBA8源图与合成mask，无用户照片。公共 `skin_sharpness.h`、历史23项源码合同定义及46批私有RGBA8点采样的精确结果不变；这些GPU实验没有新增public sampler、控件或第二渲染器。原source/cached state、语义mask、实际sampler/frame与Windows状态仍待闭合；F32-source/subnormal及其他GPU的整链未认证，不外推照片位置或平台资格。

Task45历史独立CMake注册 **30＝继承29＋当时新Sharpness runtime host1**，当时旧29未重跑，不是fresh30矩阵；历史51与Task56新增0项见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)，原结果见 [选定运行时几何](#选定fixedsize运行时几何组件)；[SkinTemp scalar component](pixcake-skin-temperature-tint-port.md#skintemp-scalar-component) 的独立API与条件main-local窄化不改变本节fresh32/36、5,864 byte/max3 FAIL或8项subnormal未知。既有 [眼白FMA](pixcake-eye-whiten-port.md#独立优化fma-gain-profile) /consumer结果保留、未重跑；无清晰度容差补丁、实测UV预测输入或生产启用。

既有 `skinTexture` 对应8069、有signed范围，与8070不是同一项，保持原样。未恢复此前被拒绝的194、SkinUnify/SkinDB、backend-layout、生产parsing或HairGloss。

来源：`build/evidence/next-original-beauty/skin-sharpness-binding/REPORT.json` 与验证器核对31个有界原区间、5张表及4份原生shader；数值、原GL、采样失败、篡改负例和51项校验索引在 `build/evidence/next-original-beauty/skin-sharpness-component/`。原PE未执行。

原shader字节与来源在 `halide/assets/pixcake/source-manifest.json`；独立合同不会修改v44的61项生产AOT输入、资源预算、worker或旧安装包。本次完成原数值组件，整项皮肤清晰度仍未生产启用。
