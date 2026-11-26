# 原 FaceHighLightEnhance / 8068 移植边界

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

8068 的最新实际资格见 [Whole batch85-88 supplied control and canvas GL chain](#whole-batch85-88-supplied-control-and-canvas-gl-chain)：已转换F32 current经选定callback/remap与供参衰减、原公式画布投影接到实际Linux GL，**首轮17项全部PASS，无失败、阻塞或新修复轮**。fetch宿主能力仍PARTIAL，nonfetch明确供参。85–88历史注册仍 **51**，本批公共源码/CMake/新注册/CTest均0，旧51未重建、执行或列举；上一注册批次 [batch73–78](#whole-batch73-78-mask-image-chain) 的51＝47＋4及fresh4计数不变。batch79–84的12-case/caller cast故障与修复、Task72的47/reader修复及更早42/41/40全部保持各自历史。完整8068、whole-mask、生产接线、全部原美颜和真实照片位置/效果均未认证。

## 名称、对象与程序绑定

原 worker SHA256 为 `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`。实际工厂精确比较 `FaceHighLightEnhance`，调用构造器 `0x143e269f0` 并安装 effect vptr `0x148e6d910`；配置选择 ParamFlag8068。初始化创建实际 filter，存于 effect+0x240，其 vptr 为 `0x148e5a600`。

[Task58 第一阶段报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-binding/REPORT.md) 的八函数、PARTIAL 与 shader 尚未闭合是已封存的历史 checkpoint，原文不改。[第二阶段 selected-consumer 报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-binding/selected-consumer/REPORT.md) 单独闭合后续消费端，不倒改第一阶段，也不证明上游 producer。

实际 setter `0x14571fc40` 写 filter+0x2b0=0，`0x14571fc50` 写 filter+0x2b4=FaceMaskType0。所选初始化器据这两个字段计算并存储 program28（0x1c）；原注册项正向连接 `glsl/LUT/LUT_GrayCurveWithTwoMask.frag` 的 fragment/vertex 指针。不是依据邻接字符串或相似名字选择 shader，**不是 HightLightEnhanceMask，也不是 CPU21105**。

原 fragment 文本2607字节，加终止 NUL 共2608字节；**含 NUL** 的 SHA256 为 `5dcae8be0c9739f4f09804f6ecad67976496bb826e776d305f2c9e0b584dd21a`。原 vertex 文本433字节，加 NUL 共434字节；**含 NUL** 的 SHA256 为 `398adb196044ede1023fb30f7506ee54c87b4384c42f8ab44ed8b5dda6a291b4`。来源指针、native vptr 与调用边见第二阶段报告，不在公开文档复制原 payload 或整段汇编。

## 实际消费接口与点公式

实际 selected draw 的虚调用连接 scalar uploader 与 sampler binder。uniform `E` 从 filter+0x234 读取；sampler `f/e/h/U` 分别使用 unit0/1/2/3，表示 source、curve 与两个独立 mask 的消费槽。`f` 的读取还受 framebuffer-fetch 状态影响，实际运行时 fetch 分支未知。这里没有把资源槽当作 producer 或实际纹理内容。

令 `s` 为已采样 RGBA，`v` 为对 source 的 R/G/B 分别采样 curve 对应通道所得 RGB，`mask` 与 `extra` 为已采样且已解析通道的两个权重，`E` 为供参 degree。原非 fetch 字面点公式为：

```text
b = clamp(s.rgb + (v - s.rgb) * E, 0, 1)
w = mask * extra
out.rgb = mix(s.rgb, b, w)
out.a = s.a
```

**先 clamp 调整后的 RGB，再做最终 mask mix**；没有 E clamp、最终输出 clamp、额外的 w clamp、启用门限或 E 缩放，不能改写为先合并 E×w 再 clamp。源代码中的每个 mask 默认取 R；单通道 define 取对应通道，多通道 define 则将该 mask 的通道和独立 clamp 到0..1，再令两个权重相乘。原options helper对选定enum0实际返回 `MASK_R`、`EXTRA_MASK_R`，因此本轮已证明该配置的源码分支选择 `h.r`、`U.r`，见下节；这不依赖默认R分支，也不证明所有运行时重建或宿主追加选项的结果。

顶点使用既有矩阵与坐标；batch79–84已正向闭合选定初始化请求NOWARPMASK、cG上传排列及t/M/ap的2F32属性接口，见 [当前供参控制与画布GL组合](#whole-batch85-88-supplied-control-and-canvas-gl-chain)；实际UV/geometry/ROI producer仍未闭合。effect 的逐脸 prepared F32 经 inherited setter到filter+0x234、原LUT指针经索引0到filter+0x90的局部交接现已闭合，见下节；完整UI/current-state输入、metadata生产、资源有效性和原GL状态仍需分别证明；局部remap/callback/query见下节。

## Task61–62：局部amount/LUT交接与选定R通道

[Task61核验](../../newnewbuild/evidence/next-original-beauty/face-highlight-handoff/REPORT.md) 解析了原filter的两个真实无`.pdata`叶：virtual+0xf8→`0x140bfa080`，9字节MOVSS将传入XMM1直接写filter+0x234；virtual+0x60→`0x140bf9d50`，12字节将RDX写到filter+0x90+8×signed-index。选定render明确用索引0把effect+0x2d0指针送入该槽，binder再从同槽传给e/unit1。局部setter没有缩放、clamp、量化或纹理转换；完整amount/metadata生产、有效对象和上传成功不因此获证。两叶共21字节，复用5个完整原函数，41个固定锚点、9项负例及61/82/170/4保护通过；没有重跑40项测试。

[Task62核验](../../newnewbuild/evidence/next-original-beauty/face-highlight-channel-options/REPORT.md) 沿实际enum0跳表分支重建返回inline字符串：`MASK_R` 长6、含NUL7；`EXTRA_MASK_R` 长12、含NUL13。普通append链组合为 `MASK_R;EXTRA_MASK_R`，长19、含NUL20。选定program28的两个显式ifdef均返回采样值`.s`，因此本配置源码状态消费h.r和U.r相乘，单通道分支不另clamp。574字节新code、35字节data和6项篡改负例通过；host后续选项、lifetime、运行时GL、mask实际内容与UV仍未认证。两项只新增私有证据，当时公共pixel核和40注册不变。

## Selected supplied degree remap

[Task63来源报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-degree-binding/REPORT.md) 为 **PASS_STATIC_SELECTED_8068_DEGREE_REMAP_SUPPLIED_F32**。有效三数组按原顺序解析到C+0x1b8/+0x1d0，经非空、等长检查得到enable1/count3。global/per-face callback在既有range运算后inline remap并存储；选定virtual+0x90 query取已存face override（包括显式0），否则C+0x8c，**忽略传入default且不再次remap**。callback的pre-remap range与后续metadata的post-remap因子不是同一阶段。DefaultDegree50单独乘原F32(.01)得到.5；显式reset将.5 remap到0，但constructor fallback为1，未观察construction/parse/reset/dirty-event顺序，不能声称启动有效值恒为0。六个完整capture/2665B、14个复用range、54 anchors/8 branches/9 calls及6项负例通过；2013有限输入×两种曲线＝4026次逐bit synthetic F32 self-check不是原代码执行。

54行独立host [face_highlight_controls.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_controls.h) 唯一公共API为 `pixelmaster::graph::face_highlight_controls::remap_supplied_nearest_even(float u) -> std::array<float,3>`，按配置顺序返回positive、相同positive、negative。固定x=[0,.5,1]，positive y=[0,0,1]，negative y=[1,0,0]。输入只接受**已经到达remapper入口的有限F32**，不是raw Web百分数、参数store/query service或metadata-adjusted final E。**不得将query结果或final E再次送入API**：positive .75→.5，再remap会错误变成0；本API不自动与点核compose。

严格host profile为IEEE binary32/SSE2、FLT_EVAL_METHOD0、fenv与MXCSR nearest-even、FTZ/DAZ off；拒绝非finite或不支持profile，不更改调用者FP controls。每个SUB/SUB/DIV/SUB/MUL/ADD均有独立F32 barrier，无FMA；先下端再上端clamp，不外推，共享.5取第一个inclusive interval。70→1而非.7。两条相同positive只算一次再复制，认证返回bits，不认证两次独立调用的FP exception flags。仅固定有效数组，无任意curve、enable或index选项，也没有新renderer/Halide pixel engine。

[Task64报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-degree-component/REPORT.md) / [JSON](../../newnewbuild/evidence/next-original-beauty/face-highlight-degree-component/REPORT.json) 为 **PASS_SELECTED8068_SUPPLIED_F32_HOST_REMAPPER**。GCC strict、GCC native、Clang strict、Clang ASan+UBSan各 **10034有限cases / 30102 EXACT F32 lanes / 12 input/profile rejects**，共同input fingerprint `3060523431632488903`；独立新编译generic ascending-search scalar SSE oracle、10个固定witness（含±0、subnormal、.5邻点及越界）通过，无容差。仅新standalone无Halide链接target构建，新host CTest **1/1 PASS**且counts相同，3项header/log/registration tamper拒绝；无新GPU执行、旧40未跑或列举。

header SHA `8fdf618fcd7b66efdca22db56650aefce6cb403a008a86a0d6cab5acda606894`；test SHA `e8e66e9ce0ad9c7cdf02c5021d53b1c797119aeb471737c8a5a57c82a033af1e`；Task64历史41的readable CMake SHA `3015ce2723fec00f49460727c7ab3ce053ba168d7c2eff5fdff7c41d5f9d826b`。原8036B prefix SHA `fabc45fa6bd32f47401cbd51deb07025b8eb1e27e25c81a6d74bc64e908ae48e`＋415B append＝8451B；新增host1，pixel header/test不变。一次post-run CTest summary格式reader失败和原pre-run verifier保留；仅修正reader并单独seal，未刷新source/input manifest或重跑四profile。父级已在CMake40时独立运行三项static verifier；当前验收核对全部sealed old proofs、source inputs和26504原raw PE bytes，仅授权CMake旧8036B prefix40→41例外，不刷新旧pins，也不freeze living docs。

## Parallel batch65-67

**HISTORICAL — Task67注册42＝41＋factor host1的历史快照；历史51及整批验收见 [Whole batch73-78 mask image chain](#whole-batch73-78-mask-image-chain)。**

[父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-65-67/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-65-67/REPORT.json) 已实际通过 **PASS_PARALLEL_PREPARATION_SEQUENTIAL_VALIDATION_WITH_MASK_FRONTIER**。三项并行准备全部READY并封存后，父级按 **A→B→C** 顺序执行source/negative gates，再顺序执行C的四个numeric profiles；只promote C，最后fresh公共host构建及CTest **1/1 PASS**。child REPORT/READY里的READY/NOTRUN是准备阶段历史，未改写成PASS；实际验收日志分别在batch的 `validation/A/`、`validation/B/`、`validation/C/`，不进入child manifests。所有source与数值gate首次父级执行均PASS，child discovery/capture错误保留。后续工作流已由用户更新为：**全部开发完成→WHOLE BATCH acceptance（收集全部失败）→batch bugfix→whole-batch reacceptance→重复**；不再逐项A→B→C验收，也不按小组件暂停或同步文档。

### A：cold LUT requests — SOURCE_VALIDATED

18 spans、38 anchors、6 negatives通过；3个新方法共708B。同一实际对象以concrete vptr `0x148cb0b00` 冷创建256×1、null pixels，internal/external均请求 **unsized GL_LUMINANCE `0x1909`**，element type **GL_UNSIGNED_BYTE `0x1401`**；不是LUMINANCE8或float source。默认MIN/MAG linear、S/T clamp-to-edge、mipmap off。builder向同一对象提供256个U8的单行，仍是历史三条私有曲线20/14、11/0、−22/36；alignment4与256B行相容，不推断后续pixel-store/PBO状态。静态请求不证明实际GL状态、storage、upload/bind成功、后续mutation或原frame。

现有 `bright_eye::lookup_curve` 已表达符合该输入条件的**理想实值linear/clamp数学**（`u*256−.5`、相邻clamped索引、byte/255）；没有新公共sampler wrapper、数值重验、GL逐bit或精度资格。

### B：static mask frontier — PARTIAL

**PASS_STATIC_SOURCE_PARTIAL_WITH_EXPLICIT_UNKNOWNS**：6方法/24,298B、51 anchors、6 negatives通过。DetectWeight已连接descending 256-bin F32 histogram cutoff及源fallback255；BlurRadius cap/format dispatcher，以及cache allocation、success-gated publication、selected render consumption有正向证据。但image boundary、threshold pixel evaluator、depth/channels、blur leaves、stride/alpha/edges仍未知，**math_closed=false，candidate_files=[]**。这不是完成的mask组件，没有可适用的runtime/backend测试，不是silent PASS或skipped backend。

inline face/landmark/geometry操作数仍opaque，不恢复点数/index/layout，不构成原194证明；不猜mask或将raw NN plane改称图像。未来普通供参组件仍需独立认证其输入接口与像素叶。

### C：post-demographic factor host — promoted

**PASS_STATIC_CONDITIONAL_MAP_INTERFACE**：65 anchors、6 negatives通过。fresh constructor tree为空，缺失Backlight/left/right属性跳过插入；选定fresh generic map **仅 `{3:1}`**，不是Silk的`{0:1,3:.7}`、BrightEye side map或opacity .75。重读既有对象不保证clear-all。实际固定config SHA `b944c44e08172d7621de95f419091c321d9443c0a8b5f9093e2562db12ee60f5` 的三条记录**全部明确EnableGlobalMaleFactor=false**，与旧Task63同一原文件；此前first-record-missing是planning错误。该flag的native consumer/default、global-factor与lifecycle **仍UNKNOWN**；C+0x178已绑定IsGPUMode，不能当global-male字段。unit-demographic identity只证明条件算术，不证明完整输入生产。

23行公共 [face_highlight_factors.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_factors.h) 唯一API为 `pixelmaster::graph::face_highlight_factors::attenuate_after_demographics_nearest_even(float post_demographic_degree, float provided_blur)`，刻意从 **`0x143ad5670` demographic helper之后**开始。caller必须提供该阶段实际结果，不能自动接raw UI、remapper入口或query-before-demographics。`provided_blur`是key3读取的供参metadata F32（原face+0x1684），不是mask准备使用的I32 `BlurRadius` 68/32/31；本组件不生成metadata或推断其实际范围。共享controls.h严格IEEE binary32/SSE2、RNE、FTZ/DAZ off profile；输入及实际消费的product必须finite，不改FP controls。blur<1时依次计算 `scaled=F32(1*blur)`、`E=F32(degree*scaled)`；blur>=1旁路乘法，不求值或拒绝未消费的overflow。没有再次remap、normalize、UI clamp、额外BL/opacity/clamp；输出prepared E仍在caller positive/rectangle/draw gates之前。header的upstream-state `shortcut:` 注释保留，不自动compose。

GCC strict/native、Clang strict、Clang ASan+UBSan四个private profiles各 **15,589 exact-F32 accepted pairs、744 finite-product overflow rejects、14 invalid-input/profile rejects**，共同fingerprint字符串 **`6436341356351274085`**，无ULP容差；独立新编译SSE reference检查branch/product顺序。parent promote的header逐byte相同；公共test仅首include改为house `../generator/graph/face_highlight_factors.h`，reference/fixtures/body相同，private prepared test SHA不冒充public SHA。[fresh public qualification JSON](../../newnewbuild/evidence/next-original-beauty/batch-65-67/public-qualification/run-01/REPORT.json) 为 **PASS_FRESH_PUBLIC_HOST_ONLY**，新host CTest **1/1 PASS**且同15,589/744/14/fingerprint；旧41 target没有重建、运行或列举，无新GPU执行。

公共header SHA `5221b86514678396fa8f255f411a562b839c23ab682e7ab20be0264e0e4ddbc7`；public test SHA `70efa9e922c5593f33a7f988defcee328efa1dc5add45b9cee94acf3a80b334d`；Task67历史readable CMake SHA `0f01e2d799676e9daa3fbb04f27ebba2b2cde76737a4f4ca0ed394c25b578741`。历史41的完整8451B prefix SHA `3015ce2723fec00f49460727c7ab3ce053ba168d7c2eff5fdff7c41d5f9d826b` 保持，追加421B＝**8872B、42＝41＋factor host1**。Task60 pixel与Task64 remap的header/test/SHA及历史结果不变。

父级在42后核对全部sealed inputs，仅允许旧CMake41完整prefix例外；没有在42后重跑旧source verifiers或刷新旧pins。67项source baseline仅CMake suffix变化，加2个新公共路径；61/82/170/4、旧61–64父级seal、398分类、UI29、AOT33/ABI16296、.pmp v2、资产SHA、旧packages/commits/windows均保持。这里仍是供参算术组件：production_enabled=false、full_original_feature=false，metadata/source generator、mask/ROI/geometry、runtime sampler/storage与真实照片位置/效果仍未认证。

## Whole batch69-71 acceptance

**HISTORICAL — Task72注册47及reader故障/修复的冻结快照。以下未知项是当时边界；当前局部类型与byte blur进展见 [Whole batch73-78 mask image chain](#whole-batch73-78-mask-image-chain)，不改写历史验收。**

[父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.json) 为 **PASS_WHOLE_BATCH_AFTER_SUMMARY_READER_FIX_WITH_INPUT_FRONTIERS**；[promotion-gate.json](../../newnewbuild/evidence/next-original-beauty/batch-69-71/promotion-gate.json) 保留整批promotion依据。三路并行完成来源、候选、测试与compile-only准备，全部READY后才开始首次整批验收；child REPORT/READY的NOTRUN继续作为准备历史，不改写为验收PASS。当前明确工作流为 **全部development finished→WHOLE BATCH acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复**，不是单项A→B→C acceptance。

第一整批private round全部 **17 jobs＝3 source/negative gates＋14 numeric configurations** 首次PASS（source mutation拒绝合计20）。全部6份公共header/test随后一起promote，readable CMake仅追加一次；A/C的公共test只改house include路径，候选算法/reference/fixture body不变。公共fresh构建只构建3个新executable，单次CTest实际 **5/5 PASS**（[raw run目录](../../newnewbuild/evidence/next-original-beauty/batch-69-71/public-qualification/run-01/)、[CTest stdout](../../newnewbuild/evidence/next-original-beauty/batch-69-71/public-qualification/run-01/all-five-new-ctest/stdout.log)、[完整LastTest.log](../../newnewbuild/evidence/next-original-beauty/batch-69-71/public-qualification/run-01/cmake/Testing/Temporary/LastTest.log)）：`pm_face_highlight_compare_cpu_contract`、`pm_face_highlight_compare_cuda_contract`、`pm_face_highlight_compare_opencl_contract`、`pm_face_highlight_radius_contract`、`pm_face_highlight_cutoff_contract`。当前注册 **47＝42 inherited＋compare3 backends＋radius1 host＋cutoff1 host**；旧42没有重建、执行或列举，**无fresh47矩阵、47项功能或新增完整feature状态**。

### 整批reader故障、修复与只读重验

5项CTest全部实际PASS后，post-run summary reader因CTest4.4彩色 `100% tests passed out of 5` 与旧 `0 tests failed` 格式不同而断言FAIL；这是实际closure故障，不能声称整个流程无问题；三个public commands均exit0，旧reader断言后**没有写出run-01/REPORT.json**。完整raw run、compiler/test logs、生成文件、binary及旧reader先由 [failure-preservation.json](../../newnewbuild/evidence/next-original-beauty/batch-69-71/public-qualification/run-01-failure-preservation.json) 与 `run.before-summary-fix.py` 保留。reader改为检查command exit codes与完整5条LastTest.log记录；4个回归mutation分别拒绝failed/missing/unselected test及failed process。

修复后的 [整批重验收据](../../newnewbuild/evidence/next-original-beauty/batch-69-71/public-qualification/summary-review-round-02/REPORT.json) 只读重新接收**ENTIRE original17＋public5 records**及4项reader负例，全部原run文件不变。没有为reader-only修复重跑numeric/CTest，也没有改输入、算法、profile、fixture、fit或tolerance。本文仅同步已通过的parent结果，不运行旧verifier、writer或CTest，不修改private proof/REPORT/Current.py或旧pins。

### A：supplied GrayU8 unsigned comparison

公共 [face_highlight_compare.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_compare.h) 提供 `cutoff_byte(double) -> uint8_t` 与 `compare_byte(Halide::Expr gray, Halide::Expr cutoff) -> Expr UInt8`。前者验证finite、integral F64[0,255]后lossless转换，不clamp/round/normalize；后者要求两个defined scalar UInt8，原op2是**unsigned GE（gray>=cutoff，含ties）→byte255/0**，不是GT或浮点阈值。输出仅为供参逻辑单通道GrayU8；**actual8068 image Mat depth/channel/producer、stride/origin和完整图像路径未证**。

[来源准备报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/threshold-compare/REPORT.md) 的20 spans、1,431 newly decoded bytes、8 reused functions与8项source negatives已由整批parent实际通过。6个private profiles（GCC strict/native、Clang strict、GCC ASan+UBSan四host compiler profiles，加CUDA/OpenCL）**各65,536 pairs＋131,072 endpoint outputs，0 differences/0 nonbinary，14 type＋7 cutoff rejects**；独立unsigned min/equality oracle与ties witnesses无容差。公共 [compare contract](../../src-tauri/pm-halide-worker/halide/tests/face_highlight_compare_contract.cpp) 的3 backend记录亦PASS。A的Halide-linked ASan保留 `makecontext/swapcontext` instrumentation warning，无sanitizer finding；这不认证prebuilt Halide/JIT代码已instrumented。CUDA为physical1/visibility1/logical0，OpenCL保留完整枚举/device1，实际RTX4080SUPER/615.71.09；机器环境只追加到fresh生成testfile，未写公共CMake。

### B：positive-I32 exact effective radius；pixel branch仍PARTIAL

公共 [face_highlight_radius.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_radius.h) 唯一API `effective_radius(int32_t width,int32_t height,int32_t requested) -> int32_t` 从**已进入positive-I32 caller域**开始，拒绝任一<=0。保留原unsigned min、32-bit logical shift/subtract、sign-extend64、64-bit logical shift与final unsigned min；dimension1返回request（不认证其存储/滤波安全），dimension1000 cap249。I32配置BlurRadius68/32/31不是F32 demographic blur metadata，不与旧factor API混同。

[来源准备报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/radius-kernels/REPORT.md) 的4个complete methods/9,219B（3个新扩展/8,910B）与6项source mutations已实际PASS。GCC strict/native、Clang strict、GCC ASan+UBSan四profile**各533,430 exact cases、two independent oracles、14 fixed edges、12 rejects**，公共 [radius contract](../../src-tauri/pm-halide-worker/halide/tests/face_highlight_radius_contract.cpp) host记录同样PASS。已有byte/stride leaves与packed-three-byte HFLF低通关系不证明actual8068 selected descriptor format/branch；**pixel connection PARTIAL，不是新pixel kernel、完整mask或generic radius alias-wrapper**。

### C：supplied logical histogram cutoff host

公共 [face_highlight_cutoff.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_cutoff.h) 复用house controls profile，唯一API `double cutoff_supplied_nearest_even(const std::array<float,256>& bins,int32_t roi_size,float detect_weight)`。来源已证dimension1、bin256、range F32[0,256]、depth5与256×1 output的successful-path分配，以及consumer实际256 F32 loads；**这只闭合logical-array输入合同，不认证histogram/image/mask producer**。原low32 IMUL/ADD wrap、I32→F32、staged F32 area×weight、CVTT truncate、signed JGE与255→0 first-crossing顺序及integral F64 fallback255均保留。

所有256 bins及staged target须finite且I32-convertible；size positive I32、weight finite F32。native indefinite conversion被拒绝，不仿真；negative/fractional bins、signed zeros和wrap仅为numeric profile，非actual producer保证。严格ordinary masked-exception host RNE、FTZ/DAZ off，不改FP controls，不声称exception-flag或原Windows状态相同。所选RoiSize1000配weight bits `3d23d70a / 3c23d70a / 3ca3d70a`，staged targets **40000/10000/20000**，错误F64 multiply会各少1。返回integral F64[0,255]、零为+0，可安全送入A的checked `cutoff_byte`，**无automatic producer/image composition**。

[来源准备报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/histogram-cutoff/REPORT.md) 的8 spans/55 anchors/6 source negatives已实际PASS；四个GCC strict/native、Clang strict、GCC ASan+UBSan profiles**各3,029 cases、6,058 F64 bit comparisons＋6,058 target-I32 comparisons、768 config/bin witnesses、1,814 rejects**，input fingerprint以字符串 **`"6126032307006190863"`** 保存。公共 [cutoff contract](../../src-tauri/pm-halide-worker/halide/tests/face_highlight_cutoff_contract.cpp) host记录同样PASS；SSE及exact staged两个独立新oracle，不是original code execution。

### 当前公共身份、历史prefix与保留边界

| 公共文件 | SHA256 |
| --- | --- |
| `face_highlight_compare.h` | `46afdc44b4f0d9f7300a651dd1b6114ce37cc1aa28bbf6e81711e1486a658913` |
| `face_highlight_compare_contract.cpp` | `6855bc7b70987a5b559203f1f44528e34aabfc767bcc1a39cde95a9b907a892e` |
| `face_highlight_radius.h` | `2fe3692886ad72814c2ac95eae00d600b8c36d38e0755e1f1d5baebb85f0126f` |
| `face_highlight_radius_contract.cpp` | `488afa1032ffed9217a82db93a4f7745d42c73e1759e66a7e62169fe72cfd584` |
| `face_highlight_cutoff.h` | `798ae463142e6d7ff1129ea6835b6567ebdd919cfdd6faf19bcaa104e1824fc0` |
| `face_highlight_cutoff_contract.cpp` | `2e48ded3fda163d7777febe197774350f00be685dab3afc1c4d111e322cfb42a` |

Task72历史readable CMake **10,174B**、SHA `51fd529b6345325e78c07d9fee42f2356f69b586741e0cf022cd0f5045f5abaf`；完整Task67旧**8,872B** prefix/SHA `0f01e2d799676e9daa3fbb04f27ebba2b2cde76737a4f4ca0ed394c25b578741` 不变，仅追加**1,302B一次**。Task67 factor header/test/SHA与历史42、Task64 remap历史41、Task60 pixel历史40及更早CMake pins/receipts保持historic，不用当前47去重跑旧冻结检查。[source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json) 分列Task72 snapshot47、Task67 snapshot42与Task76历史51身份；历史57完整保存在 `task93_standalone_registration_snapshot`，历史63完整保存在 `task97_standalone_registration_snapshot`；历史69（task102精确快照）见99–101 canonical，历史81见 [batch107](pixcake-readable-beauty-ports.md#whole-batch107-skin-filter-algorithms)，CURRENT 102见 [batch110](pixcake-readable-beauty-ports.md#whole-batch110-mask-consumers-and-sticker-reuse)。

69-source baseline仅授权同一CMake suffix＋6新公共路径；61 production/82 published/170 historical-eye/4 sealed-v45保护、prior173-file batch65–67 seal及28 original HEAD SHA leaves保留。原worker仍同一SHA，证据为普通离线PE/Capstone与新独立references，非REA Evidence或observed original execution；本轮文档无新RE。UI29、ABI16296、AOT33、.pmp v2、398分类和旧包均不变，无新UI/AOT/adapter或complete-feature状态。**whole_mask_qualified=false、production_enabled=false、full_original_beauty_complete=false**：实际image/depth/format、mask/ROI/geometry、relevant blur branch、lifecycle/upload/sampling与Windows/photo仍未闭合，不能声称original-photo alignment已验证。BrightEye/EyeWhiten/SkinAdjust/SilkWorm输入边界保持；Sharpness32/36、5,864-byte/max3 FAIL、8 subnormal unknown及8个GPU reciprocal profiles失败保留，194/pose/NN layout/production ML parsing/SkinUnify/SkinDB/HairGloss停止边界不重开。

## Whole batch73-78 mask image chain

本节是Task76历史51及当时CMake/fresh4收据；历史63见 [Whole batch94-96 six function kernels](pixcake-readable-beauty-ports.md#whole-batch94-96-six-function-kernels)，历史69（task102快照）见 [Whole batch99-101 complete supplied color and highlight](pixcake-readable-beauty-ports.md#whole-batch99-101-complete-supplied-color-and-highlight)，历史81见 [batch107](pixcake-readable-beauty-ports.md#whole-batch107-skin-filter-algorithms)，CURRENT 102见 [batch110](pixcake-readable-beauty-ports.md#whole-batch110-mask-consumers-and-sticker-reuse)，旧指标与SHA不刷新。

[父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.json) 的实际状态为 **PASS_WHOLE_SUPPLIED_MASK_CHAIN_WITH_TYPED_INPUT_AND_RUNTIME_FRONTIERS**；[promotion gate](../../newnewbuild/evidence/next-original-beauty/batch-73-75/promotion-gate.json) 与 [public qualification](../../newnewbuild/evidence/next-original-beauty/batch-73-75/public-qualification/run-01/REPORT.json) 分别记录整批接收与公共构建/执行。五路来源/实现准备和依赖它们的P整链合同全部完成后，才执行一次WHOLE private round：**6 source gates＋17 numeric jobs全部PASS，36组负例/37个变体全部拒绝**。本批无需数值bugfix轮；4文件一起promote、CMake仅append一次，再统一构建2个新executable、单次CTest **4/4 PASS**。旧69–71 reader FAIL→修复是历史，不属于本批新故障。source/binaries/旧proofs在接收后不改，本次仅同步指定文档/manifest；不重跑旧verifier、编译器或测试。

batch73–78历史 **51＝47 inherited＋input-LUT host1＋histogram CPU/CUDA/OpenCL3**；旧47未重建、执行或列举，不是fresh51矩阵、51功能或UI变化。整链P新增0注册，无公共renderer/orchestrator。工作流保持 **全部开发完成→整批验收收集全部失败→批量修bug→整批验收→重复**。

### 条件局部类型、顺序与复用

原numeric formats3/7/8分别请求CV8UC4/1/3；模式7/11选selector1，和既有 `bright_eye::grayscale_u8(stored0,stored1,stored2)` 的9798/19235/3735、+16384、>>15一致，alpha不参与，无新gray wrapper。成功resize后Mat[-20]为CV8UC1、RoiSize²。**普通cv::LUT先原地修改Mat[-20]，再供histogram与unsigned GE使用**；不是identity或program28的GL曲线采样。直方图mask是Mat+2c8，最终相交support是另一份Mat+328，不能合并输入或按名称推断语义。

原post-operation `0x141f817c0` selector9执行Byte AND，把比较Mat+3e0与Mat+328相交并原地写回；复用Halide `&`。四个private CPU profiles（含ASan/UBSan）各65,536 raw pairs＋65,536 composed pairs＋65,536 alias outputs，零差异，14 rejects。带padding逻辑stride测试不证明native allocator step/continuity；无新AND API或注册。

adapter `0x140299890` 明确传format1，stride request0→width，借用最终Mat+3f0数据，holder清零；适配/释放不复制或free借用pixels。**历史更正：dispatcher bit0来自外部R9=-1，不是descriptor flags。** 所选byte blur已绑定 `0x14232e3c0→0x142332dd0`，division table为256个各含(r+1)²字节的q-filled blocks，两轴各floor并存U8；复用 `hlfreq::triangular_lowpass`。context4/H1000的两个view在保留半幅周围各含r+2 halo，在正常allocation/copy/callback/join前提下等于同一全图filter；P核对265,000 internal tap coordinates、3完整body、9 instruction anchors与9 literals。外部backing与native Mat step/continuity、实际import/thread状态仍未知；不把format1请求当作实际存储连续性证明。

### 两份新公共组件

[face_highlight_input_lut.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_input_lut.h) 仅提供 `pixelmaster::graph::face_highlight_input_lut::table_nearest_even`，constexpr 256 U8表。原常量配方按staged F32执行：n<129用square terms，其余127项用SQRTPS；没有RCP/RSQRT或CRT math，CVTT与signed16/unsigned8 pack/clamp保持原序。明确限定RNE、FTZ/DAZ off；直接Byte索引，**无GL normalized坐标/插值**，也不替代三条shader曲线。四个compiler profiles各256 F32 bit＋512 U8 comparisons精确；nonidentity249/noninversion255，fingerprint字符串 **`6101006314747668123`**。

[face_highlight_histogram.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight_histogram.h) 提供 `Histogram{counts,bins}` 与 `histogram(const Halide::Func &gray,const Halide::Func &mask,int32_t width,int32_t height)`；两个defined、2D、single-output UInt8 Func，尺寸正且area≤1,000,000。256 Int32 counters先清零，mask非零即按gray byte索引+1，再准确转256 F32 bins，不normalize。六个profiles（四CPU含sanitizer、CUDA/OpenCL）**各13 fixtures、4,262,413 pixels、3,196,580 selected、3,328 I32＋3,328 F32 bit checks，零差异，22 API＋1 bounds rejects**；fingerprint字符串 **`12501718174807409539`**。

初始 `histogram-image/` 的immutable PARTIAL未证明clear helper；新sibling `histogram-image-complete/` 正向复用既有EyeWhiten原IAT记录：`148b92a60→14979fff0`，file offset `d46ad28`，intended **VCRUNTIME140.dll!memset**。不是仅凭(dst,0,1024)猜测，没有重跑旧verifier、修补import或执行native代码；只认证正常intended standard memset语义，loaded Windows binding未观察。所有child NOTRUN仍为准备快照，parent round才是实际PASS。B/E ASan保留makecontext/swapcontext instrumentation warnings，无finding；prebuilt Halide/JIT不因此成为instrumented代码。

### 供参整链与公共身份

P仅接受供参zero-origin/tightly packed1000² postresize Gray、histogram mask、**另一份**final support，直接组合actual APIs：**Byte LUT→masked histogram→既有cutoff→checked F64-to-U8→GE→AND→exact cap后的既有byte三角blur**。三配置r68/32/31、targets40000/10000/20000，正序与反序重用均执行。CPU/CUDA/OpenCL **每后端24,000,000逐字节检查**（mapped/intersected/horizontal/final四plane）、3,072 histogram checks、6 F64 cutoffs、139,230 independent prefix/direct-reference checks、3 reverse profiles，零差异；合计72,000,000 byte comparisons。每后端3,994,510个非零输出排除恒等/仅reset测试，但**不能证明真实照片位置**。独立prefix/weighted-prefix reference先以小extent direct weighted sums交叉核对，Halide使用tap reductions。

| 新公共文件 | SHA256 |
| --- | --- |
| `face_highlight_input_lut.h` | `97f1b213d9036c108e697dcfad94542b8fc69f30a5cc5078560c5ebae2e8e316` |
| `face_highlight_input_lut_contract.cpp` | `c3640374d182fbf4dfc5795b9223acd2f7088e299ff938a9b4ebc04103442ce2` |
| `face_highlight_histogram.h` | `19be738d0990300916abb71b8b0c58c3343396be505d0ce1e8b0f535e66472e5` |
| `face_highlight_histogram_contract.cpp` | `2868c201e650a38ffff98ef484f4db5cd01daefa2a55e2b3f2f411c8e7316b2c` |

历史readable CMake **11,180B/SHA `25865cdb1faac1972f8a29db5b0a9642d6b745722db1b093a383f0ffbc101742`**，完整Task72历史10,174B prefix/SHA `51fd529b6345325e78c07d9fee42f2356f69b586741e0cf022cd0f5045f5abaf` 不变，仅1,006B一次append。manifest先保留 `task72_standalone_registration_snapshot` 的原47对象，再单列当时current51（现完整保存在 `task76_standalone_registration_snapshot`）、两新组件与private qualified composition，旧CMake pins/receipts不刷新。

75-source baseline只允许同一CMake suffix＋4新公共文件；61 production/82 published/170 historical-eye/4 sealed-v45、prior222-file seal与28 original HEAD SHA叶不变。UI29、ABI16296、AOT33、.pmp v2、旧包和398 ledger不变；Sharpness32/36、5,864 byte/max3 FAIL、8 subnormal unknown与GPU reciprocal FAIL保留。194/pose、NN/backend layout/production ML parsing、SkinUnify/SkinDB与HairGloss停止边界不重开。

**尚缺：**decoder/physical backing extent/stride/color语义、原crop/resize sampling与ROI/geometry/真实mask值、allocator step/continuity、Windows FP/global LUT初始化/import/thread、upload/GL sampler/lifecycle与真实照片。局部CV8UC1及format1 byte路径已条件闭合，不能继续列为当前未知；实际producer与runtime仍未认证。**whole_mask_qualified=false、production_enabled=false、full_original_beauty_complete=false**，不提升完整feature状态。

## Whole batch79-84 supplied GL composition

[父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-79-82/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-79-82/REPORT.json) 的实际状态为 **PASS_SELECTED_NOWARPMASK_SUPPLIED_GL_COMPOSITION_AFTER_BATCH_CALLER_FIX_WITH_RUNTIME_FRONTIERS**。这是源选定NOWARPMASK、明确供参nonfetch路径的Linux GL实际运行资格，不是原Windows进程、原照片落点或完整8068验收。注册仍51；本批公共源码0、CMake改动0、新注册0、CTest运行0，旧51未重建、执行或列举。上一注册批次51＝47＋4与72,000,000-byte供参mask资格保持历史，未重跑或替换。

### 整批开发、失败、一次修复与整批重验

全部5路来源与选定D代码准备完成后才开始验收，遵循 **全部做完→整批验收收集全部失败→批量修bug→整批再验收→重复**。[round01](../../newnewbuild/evidence/next-original-beauty/batch-79-82/round-01/REPORT.json) 的5来源gate全PASS，但私有caller把host `uint8_t` cutoff隐式构造成Int32 Halide Expr，被公共UInt8 compare guard正确拒绝；捕获在任何draw前FAIL，三个后端比较明确BLOCKED。[完整失败seal](../../newnewbuild/evidence/next-original-beauty/batch-79-82/round-01-failure-seal.json) 与 `gl-composition-selected/` 保留失败源码/binary/日志；更早 `gl-composition/` 是未执行的条件cG-off准备历史。

唯一批量修复放入新sibling `gl-composition-fix01/`：私有调用显式 `Halide::cast<uint8_t>(threshold)`，并增加调用点source witness；**公共安全guard、算法、shader、profile/cG、12 cases、5e-5 RGB门槛及exact-alpha规则均未改**。[round02](../../newnewbuild/evidence/next-original-beauty/batch-79-82/round-02/REPORT.json) 整批重跑5来源gate（30组/36变体负例全部拒绝）、GL捕获及三个后端比较，9 jobs全部PASS，[148-file run seal](../../newnewbuild/evidence/next-original-beauty/batch-79-82/round-02-run-seal.json) 保留全部记录。额外 [实际h mask独立回归](../../newnewbuild/evidence/next-original-beauty/batch-79-82/mask-regression/REPORT.json) 检查上传的三张实际Halide mask共 **3,000,000 byte零差异**，没有用CPU golden替代GL的实际h producer。父级 `verify.py --record` 已实际PASS；最终验收只读回放这些封存记录，不触发编译、CTest或GL/GPU重跑。

### 普通接口已闭合与仍然条件化的部分

- [A allocation](../../newnewbuild/evidence/next-original-beauty/batch-79-82/mat-allocation/REPORT.md)：空构造比较Mat，在正常standard allocator的type0/1000²成功路径可证row step1000、column step1、extent1,000,000、continuous bit0x4000；in-place同shape/type AND复用原存储及padding。默认getter读可变global `0x14c0fb7d0`，未观察live default/custom allocator，**真实native tightness仍为条件**，descriptor stride=width不证明实际Mat step。
- [B upload](../../newnewbuild/evidence/next-original-beauty/batch-79-82/mask-upload/REPORT.md)：concrete target走直接 `141edb520→141edab00` full image更新，非virtual update；1000²、unsized LUMINANCE0x1909/internal与external、UBYTE0x1401、linear/clamp、mipoff、alignment4前后请求，无wrapper copy/flip/指针retention。caller忽略update return并返回true，**cache success不等于upload success**；原PBO/unpack状态、成功上传与生命周期仍未知。
- [C bindings](../../newnewbuild/evidence/next-original-beauty/batch-79-82/filter-bindings/REPORT.md)：cache index0→F+108→h/unit2；独立isolate query index1→F+110→U/unit3，**U不是CPU histogram Mat+2c8或final support Mat+328**；f/unit0、curve e/unit1。选定初始化请求MASK_R、EXTRA_MASK_R、NOWARPMASK。cG上传count1/transposefalse，source序列排列 **[0,3,6,1,4,7,2,5,8]**；t/M/ap均2F32、stride8，shader vec3 t的z由GL补0。原host+ac/fetch与实际矩阵/ROI值未知，nonfetch必须明确供参。
- [E Qt5 dispatch](../../newnewbuild/evidence/next-original-beauty/batch-79-82/qt5-dispatch/REPORT.md) / [dispatch profile](../../newnewbuild/evidence/next-original-beauty/batch-79-82/qt5-dispatch/dispatch-profile.json)：只从用户ZIP提取 `pixcake_2/Qt5Gui.dll`，SHA **`692d598dbbf9725a0c3784448eecd0eba21a99d4d858ea46181b6aa0a8370f97`**，未加载/执行。worker named extraFunctions import→同DLL export→对象first ptr private+0x10→primary name的 `getProcAddress(const char*)`→slot stores正向闭合；factory fallback不覆盖选定slots。0/a8/108/140/158/260静态请求名依次为 **glBindTexture/glGenTextures/glPixelStorei/glTexImage2D/glTexParameteri/glGenerateMipmap**。旧B报告的“named slot unknown”是历史，当前关闭的是静态request-name边界，实际loaded Qt5/driver pointers仍未观察。

**术语更正仅适用于上述Qt5Gui记录：**309/384/459是transformed IAT **数组位置**，不是DLL export ordinals；实际named-export ordinals为3329/4140/20291。旧B封存report/profile原文不改，不全局替换其他QtCore记录。来源是普通离线PE/Capstone与新reference，不是REA Evidence或原exe/DLL执行。

### 实际GL供参profile与直接数值结果

12 cases＝三张已验原curve（20/14、11/0、−22/36）×E .25/.75×两份独立M/ap UV布局；32×24，共9,216 pixels。提供identity/nonidentity cG并按native排列上传、m identity/w1、t两F32 stride8；这些不是恢复的原ROI。h是公共Halide前序LUT/histogram/cutoff/GE/独立support AND/triangle实际生成的三张1000² mask，U是另一份供参37×29 U8 L8纹理（不主张native U格式），source为19×13 RGBA32F gradient、alpha .5。

owned context显式控制PBO0、row/skips0、sampler objects0、linear/clamp/mipoff；h/curve alignment4，U临时1后恢复4；single-sample RGBA32F FBO。**任何draw前**hardware guard核对NVIDIA Corporation / NVIDIA GeForce RTX 5090/PCIe/SSE2 /4.6.0 NVIDIA615.71.09。参考环境是Linux Qt6.11.2，不是原Windows Qt5进程。literal原vertex/fragment仅有声明preamble；另标instrumented MRT variant精确替换一处output assignment，不能称其为literal。24 draws、60 F32 captures，literal对MRT0的 **27,648 RGB检查最大差0**、27,648 alpha bits及9,216 E bits全精确。

| Halide后端 | 直接literal RGB比较 | 最大绝对误差 | 另行MRT0 RGB / literal-MRT0一致性 | exact alpha bits | exact E bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 27,648 | 5.960464477539063e-8 | 27,648 / 27,648 | 36,864 | 9,216 |
| CUDA | 27,648 | 5.960464477539063e-8 | 27,648 / 27,648 | 36,864 | 9,216 |
| OpenCL | 27,648 | 5.960464477539063e-8 | 27,648 / 27,648 | 36,864 | 9,216 |

公共 `face_highlight::apply_sampled` 消费实际捕获source/curve/af/w/E并**直接**对literal输出比较，沿用 **5e-5**；不靠transitive 2×bound、byte/ULP放宽、ideal UV、拟合sampler或新GL-plane-rule。所有输出为RGBA32F，不主张RGBA8 framebuffer/native sampler byte等价。GL用5090，Halide CUDA physical1/CV1/logical0、OpenCL full enumeration/device1用RTX4080SUPER/615.71.09；这里只认证跨设备point arithmetic。

79-source baseline **完全不变**，含readable CMake11,180B/SHA `25865cdb1faac1972f8a29db5b0a9642d6b745722db1b093a383f0ffbc101742`；所有header/test SHA及历史CMake prefix/append pins保留。61/82/170/4保护、prior360 seal、28 original HEAD SHA leaves与398 ledger不变；UI29、AOT33、ABI16296、.pmp v2、旧包/commits不变。Sharpness32/36、5,864byte/max3 FAIL、8 subnormal unknown和reciprocal FAIL保持，194/pose/template/NN backend layout/production parsing/SkinUnify/SkinDB/HairGloss停止边界不重开。

**尚缺：**actual original source/decoder/backing extent/stride/color、live allocator、ROI/crop/geometry/raster和mask producer/值、Windows FP/global LUT初始化/loaded Qt5/driver pointers/fetch/ambient state、原upload/cache/lifecycle及真实照片位置/效果。静态descriptor请求、供参数值PASS、改变/归零均不是照片落点证明；**whole_mask_qualified=false、production_enabled=false、full_original_beauty_complete=false**。

## Whole batch85-88 supplied control and canvas GL chain

本节保持最新WITHOUT-registration批次的历史51口径；历史63来自 [94–96函数核](pixcake-readable-beauty-ports.md#whole-batch94-96-six-function-kernels) 的6项新注册，之前57是batch90–92历史注册；历史69（task102快照）另见 [99–101完整供参算法](pixcake-readable-beauty-ports.md#whole-batch99-101-complete-supplied-color-and-highlight)，历史81见 [batch107](pixcake-readable-beauty-ports.md#whole-batch107-skin-filter-algorithms)，CURRENT 102见 [batch110](pixcake-readable-beauty-ports.md#whole-batch110-mask-consumers-and-sticker-reuse)，本节与旧8068计数不被覆盖。

[父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-85-88/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-85-88/REPORT.json) 的实际状态为 **PASS_WHOLE_SUPPLIED_CONTROL_CANVAS_GL_CHAIN_WITH_FETCH_HOST_FRONTIER**。四路全部开发闭合后才进入一次WHOLE acceptance：**17 jobs＝4 source/negative gates＋8 host compiler profiles＋GL capture＋3 backend comparisons＋实际上传mask独立回归，首轮全部PASS**；24组语义负例/30个变体全部拒绝。无FAIL、skip、BLOCKED或数值修复，不人为增加repair round。child READY/NOTRUN仍是不可变准备历史，实际结果见 [round01](../../newnewbuild/evidence/next-original-beauty/batch-85-88/round-01/REPORT.json)。流程继续为全部开发完成→整批验收收集全部失败→仅在需要时批量修bug→整批再验收→一次文档同步。

### A85：选定callback输入直接复用现有remap

选定8068的lo0/hi1以独立F32 SUB/MUL/ADD计算 `prepared=F32(F32(F32(hi-lo)*current)+lo)`，之后才remap。有限、**已经转换成F32的current**在RNE/FTZ-DAZ-off下，prepared除−0→+0外与current同bits；两种零的最终remap相同。因此直接复用现有 `face_highlight_controls::remap_supplied_nearest_even` 即可得到选定callback最终结果，**没有新增alias/API、百分数归一化或任意custom-range资格**。

逐脸hit执行相同prepare，miss直接加载所供parameter default再remap；query中显式0 override优先，返回的值已映射，不能再次remap（`.75→.5→0`）。constructor fallback1与reset(.5)→0分别成立，启动/事件顺序未知。C+0x178为IsGPUMode，不能解释成MaleFactor；完整Web/current-state、demographics及global metadata仍未认证。

来源重放25 reused raw spans、68 anchors、11 branches、4 vslots、7 calls、3 configs及6 mutations通过。GCC strict/native、Clang strict、Clang ASan+UBSan四profile**每个14,658 cases/43,974 exact F32 lanes、6 default lanes、10 query exercises、15 rejects**；共同hex字符串fingerprint `f824f68253541f73`。观察到−0中间值80000000→00000000但最终相等，FP controls恢复，stderr为空。无原Windows指令执行。

### B86：选定原画布投影复用现有helper

实际selected uploader为 **`0x14572bb90`**（concrete vptr148e5a600+0x110），不是旧planning hint14572b940。setter140bf91e0把供参positive-I32 W/H写入F+200/204/208/20c；先CVTDQ2PS窄化，再分别DIVSS。column-major16 lanes、count1/transposefalse为：

```text
[2/RNE_F32(W),+0,+0,+0, +0,2/RNE_F32(H),+0,+0,
 +0,+0,-1,+0, -1,-1,-0,+1]
```

lane14原bits为80000000。已有 `bright_eye_projection::orthographic_nearest_even` 精确复用，**无新wrapper/API**。16777217和INT32_MAX的I32→F32阶段不能改成F64除后仅窄化一次。四profile**每个15,363 matrices/245,808 exact lanes＋16独立literal lanes、6 invalid dimensions/9 invalid FP rejects及1 staging witness**，完整FP状态恢复；6 source mutations拒绝。实际原画布尺寸、geometry/ROI和Windows FP仍未知。

### C87：fetch宿主初始化仍PARTIAL

4 complete captured bodies/3,988B（含已披露复用的744B request）、50 witnesses及6 mutations通过。F.virtual+8→140299350在1402993b3写F+10=RDX。root constructor清零的是**filter F+10/F+25a**；选定初始化随后用H+ac覆盖F+25a，H=*(D+30)，不能由filter初值推定host capability=0。同一H经program cache进入creation，后者读X=*(H+10)，**X==D未证**。

无正向H constructor/vptr、H+ac writer、option-string initializer或extension query，`host_constructor_candidates=[]`仅表示有界停止，不能证明不存在writer。GLSL extension字串只是源码请求，不是实际能力查询。无虚构数值候选；D的nonfetch始终是**明确供参条件**，不是原Windows默认，runtime_fetch_observed=false。

### D88：控制、原矩阵与实际GL整链

固定24个positive caller-compatible profiles＝三条原curve×两current×供参blur .5/1×两UV/cG布局。positive曲线current .625/.875，negative曲线.125/.375。callback affine→现有remap **一次**→选定record→**显式供参unit-demographic q**→现有factor→E；E为.125/.375/.25/.75，全部>0，不用零强度draw冒充caller覆盖。独立generic ascending-interval SSE检查24 entry/q/E triples、72 exact bits；另4个host-only endpoint/default/reset query、12 output bits，均不draw。

供参I32画布W32/H24，复用原公式m；t位置 `[0,0,32,0,0,24,32,24]`、2F32/stride8、z0/w1，替代上批identity-m/clip-position fixture。24 cases含384 host matrix bits、48 dimension checks；两pass各上传并GL回读全部16 lanes，**768 bits精确，包含−0**。cG供参identity/affine按native排列 `[0,3,6,1,4,7,2,5,8]`，count1/transposefalse；坐标及尺寸仍是GIVEN，不证明原ROI或照片朝向。

实际public Halide生成三张1000² h：input-LUT→masked histogram→cutoff→GE→**另一份support** AND→triangle；保留上批private UInt8 cast，公共guard不变。source为供参19×13 RGBA32F gradient/alpha.5，U独立37×29 Byte数据，绝不替代为histogram/support。三条原curve bytes和literal shader bodies未变；单独命名的MRT instrumentation仅替换一个output assignment，不能称为literal。NOWARPMASK/MASK_R/EXTRA_MASK_R源选定，nonfetch仍条件供参。

owned Linux Qt6 context在**任何draw前**匹配NVIDIA Corporation / RTX5090 /4.6.0 NVIDIA615.71.09；PBO0、row/skips0、sampler0、linear/clamp/mipoff、h/e alignment4、U临时1后恢复4、single-sample RGBA32F FBO均显式控制，不能推定原Windows Qt5/driver状态。实际**24 cases/18,432 pixels/48 draws/120 F32 case files**；literal对MRT0的55,296 RGB检查最大差0，55,296 alpha bits和18,432 E bits精确。

| 后端 | 直接literal RGB | 最大绝对RGB误差 | 另行MRT0 / literal-MRT0 RGB | exact alpha bits | exact E bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 55,296 | 5.960464477539063e-8 | 55,296 / 55,296 | 73,728 | 18,432 |
| CUDA | 55,296 | 5.960464477539063e-8 | 55,296 / 55,296 | 73,728 | 18,432 |
| OpenCL | 55,296 | 5.960464477539063e-8 | 55,296 / 55,296 | 73,728 | 18,432 |

每后端另重复24 host-chain/72 degree-reference/384 matrix/48 dimension checks。公共 `face_highlight::apply_sampled` 消费actual GL-sampled inputs，**直接**对literal输出，沿用原 **5e-5** 与exact-alpha规则，无transitive2×bound、byte/ULP放宽、ideal UV、拟合sampler或新plane rule。GL oracle为5090；Halide CUDA physical1/CV1/logical0与OpenCL full enumeration/device1为4080SUPER/615.71.09，仅认证跨设备point arithmetic。RGBA32F结果不主张native RGBA8 byte等价。17 jobs内独立标准C++ reference对**全部三张实际上传h共3,000,000 bytes零差异**；不以golden替代actual h production。

### 当前身份、封存与剩余边界

parent `verify.py --record`已实际PASS：只读核对17 records、closed manifests、每例E/16-lane上传、draw时序与payload hashes；[round01 run seal](../../newnewbuild/evidence/next-original-beauty/batch-85-88/round-01-run-seal.json)固定268 runtime files，prior502-file seal不变。注册**51不变**，公共源码/CMake/注册/CTest均0，旧51未重建、运行或列举。`task76_standalone_registration_snapshot`现完整保存当时最后公开注册批次47＋4/fresh4/private6-source17-numeric；current63见 [新函数canonical](pixcake-readable-beauty-ports.md#whole-batch94-96-six-function-kernels)；57原对象保存在 `task93_standalone_registration_snapshot`，不用本批24 cases刷新旧指标；batch79–84的12 cases和cast故障历史仍独立保留。

79-source baseline精确不变，含readable CMake11,180B/SHA `25865cdb1faac1972f8a29db5b0a9642d6b745722db1b093a383f0ffbc101742`；所有header/test SHA、原28 HEAD SHA路径、Task47/42/41/40及其它历史pins/receipts保持。61/82/170/4、398分类、UI29/AOT33/ABI16296/.pmp v2、旧release/package/commits和用户窗口不变。Sharpness32/36、5,864byte/max3 FAIL、8 subnormal unknown及reciprocal FAIL保留；194/pose/template、NN/backend-layout/production parsing、SkinUnify/SkinDB/HairGloss停止边界不重开。

**仍缺：**actual Web/current/event与demographics/global metadata；source/decoder/backing extent/stride/color/live allocator；真实canvas/ROI/geometry/mask值与producer；host fetch writer/options、Windows FP/global tables/loaded Qt5/driver state；native upload成功、cache/lifecycle及真实照片位置/输出。源码接口、改变像素/reset或供参坐标通过均不是解剖位置证明。**whole_mask_qualified=false、production_enabled=false、full_original_beauty_complete=false**；C的PARTIAL不升级任何完整feature或原Windows资格。

## 配置与原曲线选择

三条配置共同为 RoiSize1000、ParamFlag8068、default50、FaceMaskType0，并启用 EnableIsolateFaceParsing。正向两条 ParamRange=[0,.5,1]、EffectRange=[0,0,1]；负向一条 ParamRange 相同、EffectRange=[1,0,0]。它们是原配置元数据，不是已经验证执行的 UI 归一化。

按配置顺序，Brightness/Contrast、DetectWeight、BlurRadius 分别为20/15、约.04、68；11/0、约.01、32；−22/36、约.02、31。DetectWeight 的精确 F32 配置值及各存储偏移见第一阶段报告；本页不将它们解释为已恢复的 mask producer 算法。

[Task59 原曲线报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-curves/REPORT.md) 独立验证三张私有256字节表。parser 先将整数转 F32 再乘原 F32(.01)，builder 分阶段 nearest-even F32 乘法、舍入与向零截断（原 Windows FP 状态未观测）；因此20/15实际进入 builder 的是 **20/14，不能取15表**。另外两组为11/0及−22/36；brightness/contrast jump indices 依次为180/64、167/50、118/86。

原复合顺序是 `contrast[brightness[i]]`。反向复合会使第一、第三张分别改变142、192项；contrast0 则是原始0..255 identity，第二张复合结果等于其 brightness 表。三张最终256字节 SHA256 依次为：

`067d5cf2fc878dfc39a3d663b0842b50598e16cf8451e2d14df204dd5e921741`

`a2fdabdc52fc69964e604d1254243ffc84413e2ab1d3e5c021dad1903dfcd4f0`

`4bf345d7ded91386d8bbd9bdf20f07fe42838c3032b7421d7003dbab409854db`

Task59 的65个 source pins、三行独立 staged-SSE 结果、768输出字节及四项负例均已通过。首次 probe 错把 identity 分支当普通 LEA/copy，后改为核对原16次 load/store；失败保留，未执行原程序。这里只认证明确 host profile 下的原数据选择，没有公开资产复制、live sampler、LUT 插值或纹理上传完成资格。

## Task60 供参组件：三后端实际PASS

本节为历史40＝37继承＋3新GPU/CPU注册快照，GPU结果保留、未重跑；CMake历史SHA为 `fabc45fa6bd32f47401cbd51deb07025b8eb1e27e25c81a6d74bc64e908ae48e`，历史51见 [Whole batch73-78 mask image chain](#whole-batch73-78-mask-image-chain)。

父级已通过实际 raw source slice 与公式 gate，并审阅35行公共 [face_highlight.h](../../src-tauri/pm-halide-worker/halide/generator/graph/face_highlight.h)。实际接口 `apply_sampled(const RGBA &source, const RGB &sampled_curve, Expr mask_weight, Expr extra_weight, Expr degree)` 仅消费已经 SAMPLED 且通道 RESOLVED 的输入，不假设 mask 通道或 producer。实现以 StrictFloat 表达式计算 `p=mask*extra`、`b=clamp(src+(curve-src)*degree,0,1)`、`src*(1-p)+b*p`，直接复制 source alpha。

接口对全部10个 Expr 检查 defined 与 scalar F32 类型，非法类型抛出 `std::invalid_argument`。有限输入/中间值与 StrictFloat target 是调用者前提，不是该函数执行的 finite 检测或 host degree 准备。该组件限定为非 fetch 字面点算术 profile，不包含 sampler、ROI、LUT upload 或 metadata/UI adapter。标准图像解释以有限 normalized source/curve samples 与0..1已解析 mask 权重为前提，degree 供参不额外 clamp；负值/越界 fixture 只检查代数扩展，不证明 UI 合法范围或 native frame。原纹理过滤、texel-center、量化、GPU precision、mix/FMA lowering、NaN/Inf 及原 GL 逐bit F32 等价均不由此获证。

独立 [point contract](../../src-tauri/pm-halide-worker/halide/tests/face_highlight_contract.cpp) 与 [Task60报告](../../newnewbuild/evidence/next-original-beauty/face-highlight-component/REPORT.md) / [JSON](../../newnewbuild/evidence/next-original-beauty/face-highlight-component/REPORT.json) 记录 fresh run02 **CPU/CUDA/OpenCL全部PASS**。每后端32,768 tuples、98,304 RGB比较沿用绝对 bound **5e−5**；最大误差 CPU `1.0498100877498473e−7`、CUDA/OpenCL `7.198832463473082e−8`。各32,768 alpha（含−0）bit-exact、40,451有界identity bit-exact，6个硬编码反例、50项type拒绝（10个arguments各拒绝U8/I32/F64/undefined/vector）通过；13,241个越界输出确认没有最终clamp。负mask/越界degree仅属有限算术扩展，不代表UI范围或native frame调用资格；越界source即使E=0也可被clamp，不声明无条件零degree identity。

run01 CPU/CUDA PASS、OpenCL abort：`CUDA_VISIBLE_DEVICES=1` 同时把OpenCL枚举缩成一张却请求index1；[两环境clinfo诊断](../../newnewbuild/evidence/next-original-beauty/face-highlight-component/run-01/device-visibility-diagnostic.log) 保留。run02仅把visibility环境限制在CUDA child，实际使用RTX4080SUPER CUDA physical1/OpenCL device1，公式、fixture、bound未改。closure首次regex误判CMake括号/引号names，修复reader后pure验收PASS，无数值重跑；旧 `run-02/verify.before.py` / input manifest保留，当前verify与closure脚本进入最终seal。不能将首轮自动化说成全绿；Sanitizer未跑。

最终公共 header SHA `cd2570b97ebdf2e1b5be377ad42eaddbf117fd6e2a259b874c616df95b5c7b72`；test SHA `86b8f2b7b5fa79dba6145a2136e4d275b37cfe34c4c4e0948cc641fc8aa59c63`；readable CMake的Task60历史SHA `fabc45fa6bd32f47401cbd51deb07025b8eb1e27e25c81a6d74bc64e908ae48e`。完整7,523B历史37 prefix SHA `bffaac9515f63e00ad2cb3a744ebfff5ef1f64950d11cc53e9d88fe52b391663` 加513B append＝8,036B；仅新增3注册，其他测试源码不改。Task54/55的37＝36＋uniform host1以及controls36/projection35等均为历史，不刷新旧receipt/hash或称旧child preservation为current PASS。

[父级报告](../../newnewbuild/evidence/next-original-beauty/continuation-57-60/REPORT.md) 与上述实际JSON收据独立核对四组纯验证、63份源码变化范围及61/82/170/4保护，组件pure验收及3项tamper拒绝PASS。这里只认证供参原算术组件，没有新renderer、生产接线或source producer资格；后续选定R通道来源见Task61–62，不倒改该历史验收。

## 保留边界

本轮依据普通离线PE/原源码字节与独立纯验证；Task61–63未执行原程序、GPU或旧writer/CTest，Task64只执行新host核。局部prepared amount/LUT交接、选定R通道及degree remap/callback/query已闭合；完整UI/current-state输入与event timing、metadata/source/原mask/ROI/UV/geometry producer、资源lifetime及真实sampler/frame仍有缺口。原Windows FP与原照片对应位置和效果须独立验证，像素改变或复位不构成该证明。完整8068与全部美颜均未完成。

61/82/170/4 保护集合、原 asset SHA、29 UI 控件、.pmp v2、AOT33 与398分类不扩张。旧 Sharpness 的32/36、5864字节 max3 FAIL 及8项 subnormal unknown 保留；194/pose、中性灰、SkinDB/SkinUnify、NN layout、production ML/parsing 与 HairGloss 的既有停止边界不恢复。亮眼初始 screen 的新限定另见 [Task57](pixcake-bright-eye-bindings.md#task57初始screen与纹理setter边界)，不把条件 helper fixture 当作宿主默认状态。
