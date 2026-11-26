# 原肤色冷暖与色调LUT移植

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

两项已接入参数、C ABI、Qt/GPUI和同一Halide生产图，完成三后端实际worker、真实照片、两卡与安装包验收。输入明确适配本项目signed控件和source skin mask；原宿主/原mask完整等价仍未证明，不能把本次算法核心与实际目标功能交付扩张为整个原产品输入链完成。

## 原算法与资产

当前可读 `SkinAdjustV2.frag` 用于美白/红润，本次接入其中明确的 `SKIN_TEMP`、`SKIN_TINT` 两分支；其展开标识符后的字节与新钉住的原 embedded fragment不同，仅已证明下述TEMP/TINT及64³ helper语义对应。原配置 `SkinAdjust/effect.json` 的 `TempColdPath`、`TempWarmPath`、`TintGreenPath`、`TintMagentaPath` 分别选择 `cold.png`、`warm.png`、`TintGreen.png`、`TintMagenta.png`。这四项是颜色查表数据，不是神经模型。

| 原配置 | 原像素资产 | RGB SHA-256 |
| --- | --- | --- |
| TempColdPath | skin-cold.rgb | f8113b9bd53057d1ef58f817f973a5f57e67d927a3fb978f0d8a90e6a23fb712 |
| TempWarmPath | skin-warm.rgb | 83049ce75c2b68ea70d644b8037dd7231ad2cfd535e0ff7525ec7337d92afb11 |
| TintGreenPath | skin-tint-green.rgb | 6b2c95ea7c2f381383020a3444105e46a6968aba812b85ecb304614f0b18937a |
| TintMagentaPath | skin-tint-magenta.rgb | da9d4ecb87b34e50fed98f0966bad8d6ca72e385aebfc7984e46a0c235e5f4d4 |

均为512×512 RGB uint8、786432字节，原PNG行序，无翻转/颜色管理转换。已核ZIP字段/载荷CRC、完整PNG所有chunk CRC及IEND到EOF、解码回环、Pillow实际load/raw往返；八顶点独立插值和193个中性灰点核对实际冷/暖/绿/品红方向。来源manifest只入公开颜色资产身份，不包含解码材料或密钥。

## 参数与适配范围

原参数记录80003 `SkinColorTemperature`、21015 `SkinColorHue` 范围均−100..100；表中的原始数值default为0.5，原Web界面初值0；default accessor直接窄化为F32，不据此命名为已认证的归一化u。本项目 `skinTemperature`、`skinTint` 仍为signed−100..100/default0，负冷/绿、正暖/品红，目标shader程度为 `abs(value)/100`，不改生产适配。

新增 [原生消费端报告](../../newbuild/evidence/next-original-beauty/skin-temp-tint-host-binding/REPORT.md) 已正向闭合精确 `SkinAdjust_PixCook` 工厂比较 `0x1442eb17e`→构造 `0x145b822d0`→vtable `0x149076ad8` 及实际caller。render查询80003/21015时传入F32 fallback0.5；这是独立于表默认值的调用事实，不代表所有缺失、non-F32 variant或异常状态都返回0.5。实际consumer `0x145b87bf0` 有序计算 `s=F32(F32(u+u)-1)`，负值选择cold/green、正值选择warm/magenta；`abs(s)` 经setter原样进入native aliases `dA`/`dw`。u=.5产生中性0，host严格 `abs(s)>F32(.001)`，匹配片段严格 `mask*amount>.001`。四条配置路径、缓存与请求分支已绑定，复用此前已核SHA的四张原资产。21个有界span、13条direct call及独立F32 oracle的verify均PASS；这是原生方向与目标适配一致的证据，无须反转控件。

Phase39 [program证据](../../newnewbuild/evidence/next-original-beauty/skin-adjust-program-binding/REPORT.md)：实际caller `0x146fb5fe2…0x146fb6012` 在同一次 `0x140bf3070` 调用中提供精确 `glsl/PixCook/SkinAdjustV2.vert/.frag` 文件名及各自实际embedded源指针；cache miss后的explicit-source条件分支向consumer传vertex stage `0x8b31`、fragment stage `0x8b30`，另一分支按文件名加载。program cache查找/插入使用同一kind/define/精确vertex与fragment文件名复合key及同一comparator，存的是program对象，不是source。源指针不入key，cache hit可来自此前插入，selector byte `0x14c114be0` 的运行时值未知；SourceRegistry名称→source关联及实际runtime program选择仍未证明，不能据显式输入声称完整原shader等价。原fragment为3469B/SHA `2c394cb1fad7484d8141531341c270872487fb2d54a643cc27e503cb0548621d`，vertex为382B/SHA `745748aa1ab6a77bfbd47965251fda54676352940c050f0a9061d7ec2a7ad3ca`；可读fragment的既有SHA `c1c8c8994a3c480925da07c8bc8e23e559ddccf901dd901651aef5c486f99ec4` 不同，仅TEMP/TINT顺序、严格门限/混合及64³ LUT helper语义对应。报告verify PASS：13 spans/1652 instructions/11 directed calls，4种fixture篡改均拒绝；原始embedded源仅留实验目录，不复制或改名覆盖公开GLSL契约，不扩展SKIN_GREY。

Phase39 [texture证据](../../newnewbuild/evidence/next-original-beauty/skin-adjust-texture-binding/REPORT.md)：四条cold-load请求的R8D=0是可选垂直翻转boolean，且翻转helper仅在四通道分支调用，三通道RGB无论该boolean为何都跳过；loader第六参数false是另一个后处理flag，不能混同。四张已核身份的普通PNG均512²、RGB8三通道、非interlaced，无CgBI/tRNS；正向解码路径保持RGB交错、原文件顶行在前，无BGR交换，既有raw与生产RGB逐字节一致，资产不改。源写入的internal/external均为unsized `GL_RGB 0x1907`、type `GL_UNSIGNED_BYTE 0x1401`，不能称sized GL_RGB8或RGBA8；constructor请求min/mag `GL_LINEAR`、S/T `CLAMP_TO_EDGE`，无mipmap。报告verify PASS：22 spans/15 directed calls/53 field assertions，最大span11262B，四PNG身份已核。此处只证CPU字段和external-dispatch参数；实际dispatch target、reader交付字节、cache hit、后续mutation、最终draw sampler及Windows GPU storage仍未认证，buffer行序不能证明屏幕/照片位置，不修改public sampler。

Phase39 [UI证据](../../newnewbuild/evidence/next-original-beauty/skin-adjust-ui-value-binding/REPORT.md)：80003/21015的numeric −100/−50/0/50/100经G2→portrait ue→tk/ek→Q1/J1.updateParams→ya/Nv/Sv→条件Iu proxy/Ja JSON序列化保持原值与type/context，FR cluster内同样保持；drag为30ms leading-only throttle，最终non-drag绕过。45 byte pins/12 preserved windows、160 event-matrix cases与另行测试合计164次mock transport请求通过。这证明Web路径在条件mock wire边界序列化有符号值，不证明生产分支实际调用、live service或native bridge执行；native query消费的仍是F32 u与2u−1，raw Web→u归一化关系未知，不能假定 `u=(v+100)/200`，JS F64也不等于F32算术。现有目标adapter不改；原skin mask、runtime material及完整Windows/frame状态仍未认证。

三份证据已获 [continuation-39父级接收](../../newnewbuild/evidence/next-original-beauty/continuation-39/REPORT.md) `PASS_BOUNDED_SOURCE_BINDINGS_WITH_RUNTIME_FRONTIERS_RETAINED`（[JSON](../../newnewbuild/evidence/next-original-beauty/continuation-39/REPORT.json)）；13份source/CMake、61份AOT输入、82份published文件、170份历史眼白文件及4份v45包身份保持，398条分类不变。既有FullSharp fresh32/36、5864 bytes/max3失败与硬件plane未知、32私有候选均未全过，以及历史23项源码合同既有PASS不变，Phase39未重跑；无新controls/AOT/ABI、398条分类或既有停止恢复边界变更。

## 原生receiver、variant查询与source初始化range

Task40三份新报告已经父级独立运行各自verifier PASS；[continuation-40-41汇总接收](../../newnewbuild/evidence/next-original-beauty/continuation-40-41/REPORT.md) 已实际PASS。main来源 `build/tmp/pixcake.exe` SHA为 `a84519da489bc52e4e914af7880ede43e3ce58992657723d02197161832464c7`；worker仍为 `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`。两者VA分别属于不同binary，不互换。

- [Native receiver](../../newnewbuild/evidence/next-original-beauty/skin-adjust-native-receiver/REPORT.md)：Qt method76 metadata→dispatcher→实际CakeService `0x140d8bca0` 正向绑定，WebBridge入口为 `0x1411b6a50`。19 code spans、15 data pins、13 directed calls、7,851 instructions及7项负例PASS；generic Qt间接invoke的精确目标、live注册与生产调用仍未闭合。
- [Native query](../../newnewbuild/evidence/next-original-beauty/skin-adjust-native-query/REPORT.md)：worker完整query读取已存F32，不做signed归一。regular lookup缺失保留caller fallback .5；found tag=0保留F32 payload，包括0/−0；nonzero tag返回+0，matched override优先且不回退。该tag是 **variant type tag**（0/F32、1/int、2/string），不是已证明的UI enable/disable flag，不能声称UI开关写它。regular map writer的F32 copy逐bit不变，override existing-node路径同helper写node+0x40；AbsEffectModel base vtable已证，最终render context dynamic vptr及新override subtree分支仍未知。26 spans、16个local selection/copy case及tamper拒绝PASS；该局部oracle不是raw UI映射oracle。
- [Native ranges](../../newnewbuild/evidence/next-original-beauty/skin-adjust-native-ranges/REPORT.md)：main initializer `0x141e4a700` **直接生成写入** ID80003/21015，type2、ordinary A=100/B=−100、两个alternate-presence均false；不是JSON parser或文件名推断。正向ordinary reader与type2判定接到local XMM0的有序F64 `SUBSD(x,B); SUBSD(A,B); DIVSD`。证据仅限 **converted F64、未被mutation的source初始化records**。Task42已将输入/输出API确认为 `QVariant::toDouble(bool*) const` / `QVariant(double)`，见下节；raw Web转换、runtime record状态与worker handoff仍未闭合，不能宣称完整 `u=(v+100)/200` 已认证。

range验证保留15个code span、5 data pin、15 edge、1,112条retained instruction；9个≤16KB window覆盖29,712条initializer provenance instruction。父级补查R14/RBP/XMM6所有alias写入与无indirect jump，跨call保值明确依赖Windows x64 nonvolatile ABI。局部48个SSE case、14个exact-Fraction staged-rounding case与9项负例PASS，仅执行保留的12字节ratio算术，不执行原PE/Qt/receiver。

Task40/41的历史注册快照为26＝继承23＋当时新FMA3；[父级接收](../../newnewbuild/evidence/next-original-beauty/continuation-40-41/REPORT.md) 与 [眼白FMA](pixcake-eye-whiten-port.md#独立优化fma-gain-profile) 结果保留，本轮未重跑旧26。当前注册数与新增检查见下节。原8070完整链fresh32/36、5,864 byte/max3 FAIL与8个subnormal未知不变。

## SkinTemp scalar component

Task43新增独立 [public header](../../src-tauri/pm-halide-worker/halide/generator/graph/skin_adjust_control.h)；[组件报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-control-component/REPORT.md) 与 [固定验收](../../newnewbuild/evidence/next-original-beauty/skin-adjust-control-component/verification.json) 为本节来源。两个API **彼此独立，不组合、不在两者间cast**：

| API | 输入与返回 | 原阶段契约 |
| --- | --- | --- |
| `normalize_converted_f64_nearest_even(Expr convertedF64)` | converted F64 x → **F64** ratio | IDs80003/21015共享未mutation的source初始化profile：type2、A=100/B=−100、无alternate；严格 `SUBSD(x,-100); SUBSD(100,-100); DIVSD`，无clamp |
| `evaluate_query_nearest_even(Expr queryF32)` | 独立查询F32 u → `{signed, magnitude}` | 有序F32 `u+u` 后加−1；magnitude按 `0x7fffffff` 清sign bit；负冷/绿、正暖/品红，u=.5为+0，不推测中性cached texture |

profile要求finite F64 x；独立finite F32 u及其doubled/signed中间值；RNE、FTZ/DAZ关闭、StrictFloat/FP64，OpenCL另需CLDoubles。没有新增UI/source domain；超出UI表范围的finite值只是局部算术fixture，非有限域未赋新语义。

| 本轮新增合同 | F64 bit checks | F32 bit checks | 差异 / ULP容差 |
| --- | ---: | ---: | ---: |
| CPU | 144276 | 288552 | 0 / 0 |
| CUDA physical device1 | 144276 | 288552 | 0 / 0 |
| OpenCL device1 | 144276 | 288552 | 0 / 0 |

独立143715个F64与131716个F32 fixture，短buffer循环补齐、不按两ID双计；tail1–33、10项类型拒绝、5个hardcoded query witness，排除1057个F32 doubled-overflow候选。涵盖指数极值/subnormal、±DBL_MAX、−100抵消与±100/门限邻居；rounding/MXCSR完整恢复。F64 divide首试通过，无integer/intrinsic fallback；CUDA保留 `div.rn.f64`，无approx/FMA/FTZ，OpenCL strict native double divide在当前615驱动通过。

source verifier核对main15/worker21 spans、15/13 calls及9窗29712条initializer指令；旧byte pins不变。两段旧worker窗口末尾落在指令内，仅解码完整指令并检查全窗字节；失败verifier日志保留。固定验收核对60 input、33 artifact与3项local tamper拒绝；header/test/CMake与accepted-manifest SHA集中在 [source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json)。

### Task42 Qt与普通state边界

[Qt转换报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-qt-conversions/REPORT.md) 已闭合main自身67项IAT映射：表file offset `0xd7ca8f6`，Qt项 `0xd7ca926`，old/new IAT RVA `0x9a522a8` / `0xd6e9588`，DLL为Qt5Core。输入slot `main:0x149a54fb8` 精确对应 `QVariant::toDouble(bool*) const`，实际 `main:0x1424f8466` 的RCX=input record+0x20、RDX=null；输出slot `main:0x149a527d8` 对应 `QVariant(double)`，实际 `main:0x1424f847f` 的RCX=destination、XMM1=ratio。18 pins、176 converter instructions、17项负例PASS；这是 **intended static imports**，未观察runtime应用或执行原Qt DLL。

[普通value handoff](../../newnewbuild/evidence/next-original-beauty/skin-adjust-value-handoff/REPORT.md) 的旧opaque transfer现由 [state publication报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-state-publication/REPORT.md) 进一步命名：`main:0x149a53b18` 为 `QJsonValue::fromVariant`，`main:0x149a52ae8` 为QJsonValue copy assignment；先将构造的double转JSON value，再存ordinary record+0x10。`main:0x140837f99` 经slot `main:0x149a524f8` copy-construct该QJsonValue。

fallback consumer `main:0x14082fa60` 的条件分支在 `main:0x14082fcaa` 调 `QJsonValue::toDouble(0)`，`main:0x14082fcb0` 实际 `cvtsd2ss`；main-local F32 payload的tag0在+0x20，经 `main:0x14082fcc8` 调selected object的vptr+0x18。**80003/21015可达性、current object tag0仍未证明**；当时未知的generic callback已有下节条件绑定，实际接收对象仍未知。这不是worker的tag+0x30，也不是worker连接或MXCSR/RNE证明。报告verify PASS：72 pins、8 functions、1个有界64B window、2047 instructions、13 selected import calls、67 IAT tuples及14项负例。

QString转换作用于key，不能称numeric QString roundtrip；finite-double JSON representation是API契约，不是原Qt精度、malformed输入或signed zero的实测保证。raw Web转换、live dispatch、后续range mutation与跨进程query对应仍未知，**没有端到端native F32 mapping oracle**。

[continuation-42-43父级汇总](../../newnewbuild/evidence/next-original-beauty/continuation-42-43/REPORT.md) 已实际通过 `PASS_INDEPENDENT_NATIVE_SCALAR_COMPONENT_WITH_HANDOFF_FRONTIER`，独立复核四组verifier、29项注册及冻结边界。额外的 [observer跟踪](../../newnewbuild/evidence/next-original-beauty/skin-adjust-observer-binding/REPORT.md) 在turn上限前未交付目标ID/具体callback证明或独立验证器，52份探索文件仅留存，明确不接受为新输入绑定；不以有限搜索推断observer或callback不存在。

Task43历史快照为 **29 registered＝26 inherited＋当时SkinAdjust三后端3**；完整4449B旧CMake prefix不变，当时旧26未重跑。Task45历史注册为 **30＝继承29＋新Sharpness runtime host1**，当时旧29未重跑；Task47历史 **33＝继承30＋新export三后端3**，当时旧30未重跑，不是fresh33矩阵或33项功能，见 [SkinAdjust export scalar component](#skinadjust-export-scalar-component)。Task50历史 **34＝继承33＋几何host1**，当时旧33未重跑；Task51历史 **35＝继承34＋projection host1**；Task54历史 **37＝继承36＋新BrightEye uniform host1**，当时仅新host fresh PASS、旧36未重跑；batch73–78历史 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新4项fresh CTest单次调用全部PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能，见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)。五路准备＋依赖P完成后，6来源gate、17数值任务及36组/37变体负例整批PASS，无数值bugfix轮；供参图像整链三后端各24,000,000 byte零差异，局部CV8UC1/format1条件闭合，bit0来自外部R9=-1，两mask独立。原producer/ROI、allocator continuity、Windows FP/import/thread、GL采样与照片仍未认证，完整mask/production/full-beauty false；Task67历史42与Task64历史41不改。以下Task72历史47与reader FAIL→修复保留：全部三路并行开发READY后首次整批17项private jobs全PASS，6文件一起promote、CMake一次append；公共5项PASS后summary reader因CTest4.4彩色格式FAIL，旧raw run/reader保留，修复后ENTIRE original17＋public5 records只读重验与4项reader负例PASS，无numeric/CTest重跑、fit或tolerance修改。最新流程为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收；whole-mask/production false，无UI/AOT/adapter或feature状态升级；controls36历史验收保留，见 [Task54/55 canonical](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)。新几何组件、fresh host资格PASS与旧审计FAIL边界见 [Sharpness运行时几何](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件)。眼白baseline/FMA header、tests与consumer及其既有结果未改。生产 `abs(value)/100` adapter、source skin mask、控件、ABI/AOT、旧 `.pmp` v2不变；61份AOT输入、82份published、170份历史眼白与4份sealed-v45身份、398分类不变，独立组件不升级既有feature状态。原194/pose、SkinUnify/SkinDB/SKIN_GREY、NN backend/production ML parsing与HairGloss停止边界保持。

### 普通native输入prefix

[ordinary native input报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-native-input-values/REPORT.md) 与 [独立验收](../../newnewbuild/evidence/next-original-beauty/skin-adjust-native-input-values/verification.json) 已由child及parent复核PASS：`main:0x140d8c9f6` 从ordinary parameter的literal `value` 经 **QJsonValueRef::toVariant() const**（Qt5Core index1521、old slot `0x149a55230`）取得QVariant；normal insert/copy assignment将ID放node+0x18、同一QVariant放node+0x20。group-map sharing或clone保留该typed value；controller `main:0x141a25bc5` 将 **同一node+0x20作为R9** 传给 `main:0x1424f8310`，随后调用既证的 `QVariant::toDouble(nullptr)`。294 pins、65 named imports、9 complete functions/3310 instructions、154 instruction fixtures及17 negatives均PASS；其中六个方法为新检查。

结论限于 **已接受的ordinary finite numeric QJson payload及standard Qt5 numeric API契约下的value continuity**，不是动态wire、QWebChannel registration或原Windows Qt numeric execution证明。有界incoming transfer未观察到scalar arithmetic或F64→F32 narrowing；下游ordered F64 ratio独立。没有新增value numeric-type guard；live branch/context、malformed/nonfinite/failed-conversion、signed-zero位保存及opaque callees的效果不能泛化。此结果缩小raw incoming缺口，仍不闭合UI→worker：source virtual+0xB8取得的opaque service pair、concrete service+0x20/receiver+0x38 setter及worker handoff仍UNKNOWN/STOP；不把六位export量化插入实时current-F32路线。

### 条件observer与intended resource输入

新 [observer-verified报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-observer-verified/REPORT.md) 独立PASS（67 pins、3,199 instructions、121 witnesses、25 edges、14 negatives）：generic factory返回对象的vptr为 `main:0x148e41968`，slot+0x18→`main:0x1488750a0`；供参tag0时初始化current F32 object+0x58/tag+0x78，All clone保留payload/tag及同一vptr。条件metadata的All路径生成context0–4的PT_F/PT_M/PT_C/PT_O_M/PT_O组与 `pf-{flag}-pt-{ctx}` key，−1/COMMON另走fallback。changed matching-tag0 callback的下一sink是current的**本地四字节赋值**，没有识别到worker publish。旧52份探索文件及两份REPORT仍不接受、原样保留；新条件profile不升级旧探索。

新 [registry-input报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-registry-input/REPORT.md) 独立PASS（150 pins、2,692 instructions、83 witnesses、67 IAT对应、17 negatives）：`main:0x14976952c` 的完整路径为 `:/3rdParty/libTSPresetManager/resources/defaultBeautifyParams.json`，**含NUL共67 bytes**，纠正旧64B截断seed。选定startup QString→QFile exists/open/readAll text utf-8→QVariant::toString→QString::toStdString→scalar loader→实际input-byte callback的静态API连接闭合，选定路径无opaque transform或crypto。它证明source意图，不是actual render data；Qt resource实际交付字节、转换/parser成功返回、registry guard允许重建及当时current value均未观察。其静态字节身份现已由下述resource-bytes报告闭合，仍不是原native运行输出。

[resource-bytes](../../newnewbuild/evidence/next-original-beauty/skin-adjust-resource-bytes/REPORT.md) 已闭合 **intended path→唯一RCC leaf1974→standard zlib→原MAIN embedded bytes**：1975 nodes全部校验；leaf flags1/country0/language1，decoded114495B/SHA `9756eaeb4566bf98d390c2cb0ed23760d8820705ae93e6e9e846385cad41dcb2` 与旧缓存逐byte相等，绑定RT_RCDATA type10/name3001/lang1033原文件 `[238889256,256623630)`。21 fixtures、18 tamper、117当前receipts及51旧sealed/148旧receipt检查PASS。旧“原embedded bytes未知”缺口已关闭；运行时resource注册/precedence/locale、QFile交付与QString转换、native parser成功返回仍未观察。

[metadata-accessors](../../newnewbuild/evidence/next-original-beauty/skin-adjust-metadata-accessors/REPORT.md) 为 **PASS_STATIC_CONDITIONAL_TARGET_RECORD_REGISTRATION**（63 pins/2257 instructions/68 assertions、12 normal cases/10 negatives）：成功native语义parse得到这两个有效ordinary object、fresh registry+0x60==0且allocation/insertion成功时，missing enable=true/filter=false、positive flags80003/21015通过，missing dataType→float；numeric default0.5直接经CVTPD2PS得到F32 `0x3f000000`，无normalization/clamp。person=All沿已证profile生成contexts0–4的五组及两ID对应keys。该typed静态条件结论不要求执行原程序，但live instance/key read/current mutation/worker delivery仍未证明；普通参数JSON不是production ML语义parser。

[observer-export](../../newnewbuild/evidence/next-original-beauty/skin-adjust-observer-export/REPORT.md)（55 pins/21 ranges/3876 instructions/48 fixtures/20 negatives）将actual key lookup→同一返回object的 `main:0x148875690` current getter闭合：读取current+0x58/tag+0x78，tag0返回原F32，无算术；current-mode SIL=0→`main:0x140619ef2`→`main:0x1417bb480` 保留F32/flag/context。[current-value-dispatch](../../newnewbuild/evidence/next-original-beauty/skin-adjust-current-value-dispatch/REPORT.md)（13 pins/8 bodies/1216 instructions/45 fixtures/20 negatives）正向绑定selector1构造的ImgBatchProcessorWrapper实际vptr/RTTI；[scalar-interface](../../newnewbuild/evidence/next-original-beauty/skin-adjust-scalar-interface/REPORT.md)（11 pins/4 bodies/328 instructions/59 fixtures/25 negatives）证明base `main:0x1417b5d40` 只把incoming object/control pair移入wrapper+0x10/+0x18，不构造service或写pointee vptr。pair来自factory `main:0x140c1ce1d` 的source virtual+0xB8，**opaque producer boundary STOP**；后续service virtual+0x20及返回receiver virtual+0x38的具体target、typed scalar写入与worker binding仍未知，不能从wrapper类名推定backend/model类型。

**整体UI→worker F32链仍未闭合**：目标ID实际可达性/current tag/live context与worker handoff仍UNKNOWN，不认证完整 `u=(v+100)/200` native F32 chain，也不组合Task43两个独立API。静态初始dtype0不等于live tag或MXCSR观察。

### Task48最终native dispatch边界

[dispatch-final报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-dispatch-final/REPORT.md)（[JSON](../../newnewbuild/evidence/next-original-beauty/skin-adjust-dispatch-final/REPORT.json)）由child与parent独立只读复核 **PASS_STATIC_OPAQUE_VPTR_BOUNDARY**。新增正向来源为main `0x1405f6dfe`：owner+0x58/+0x60在setup后重新读取并组成object/control pair。此前opaque setup `main:0x140c1d580`效果未知，不声称保持owner字段或pointee vptr。选定factory的 `main:0x140c1cdb3` **先解引用holder首qword取得source object**，随后读取source vptr+0xB8；holder、source、wrapper与后续interface/receiver不可合并。

已证链为 `owner+0x58 holder → [holder] source（vptr未知）→ main:0x140c1ce1d source virtual+0xB8 return pair → wrapper+0x10/+0x18 → interface virtual+0x20 → returned receiver virtual+0x38`。selector1构造器只安装wrapper自己的vptr，未静态选择source/interface/receiver vptr；wrapper RTTI不识别backend或worker。末端仍原样转发current F32/XMM1、flag/R8D、context/R9D，没有scalar arithmetic、typed payload writer或worker edge。

独立核对15 source pins、7完整函数、1,201 instructions、105 assertions、15 field edges、2 RTTI及39负例PASS，保留119 predecessor/138 source-CMake文件；不重跑或改写旧receipt。**停止边界是source vptr/owner接口，不是待补的未知算法公式**；live target-ID可达性/current tag/context、具体setter与worker delivery仍UNKNOWN。原resource静态字节、finite numeric QJson→QVariant prefix及metadata的float/default F32 .5条件注册仍已闭合，不回退为未知；Task43两个API及Task47六位export与unquantized current-F32路线继续独立。原Windows CRT/RNE状态与真实照片效果未认证，model/194/pose/layout等停止边界不变。

## SkinAdjust export scalar component

[Task47报告](../../newnewbuild/evidence/next-original-beauty/skin-adjust-export-component/REPORT.md)、[独立验收](../../newnewbuild/evidence/next-original-beauty/skin-adjust-export-component/verification.json) 与 [continuation-46-47父汇总](../../newnewbuild/evidence/next-original-beauty/continuation-46-47/REPORT.md) 已实际PASS；父汇总明确保留opaque service、worker交付和原Windows运行状态未认证；唯一新API为 `graph/skin_adjust_export.h::serialize_scalar_nearest_even(Expr F32) -> Expr F64`。有限F32准确widen到F64，乘1e6→intended C `round` half-away-from-zero→F64除1e6；函数名nearest-even指运行FP profile，tie规则不是Halide round的ties-even。正1/128产生7812.5→7813→F64 .007813，负值对称；显式恢复输入sign保留−0。要求RNE、FTZ/DAZ off、StrictFloat/FP64，OpenCL另需CLDoubles；原Windows CRT/运行FP状态未观察。

原main `0x148875890` tag0路径由vptr+0x30 current+0x58及vptr+0x38 default+0x30分别调用，构造literal **pf（integer flag）/fe（F64 scalar）**，与前节Qt value字段不同；11 pins/3 functions/304 instructions/16 semantic sites及67项IAT的round import已独立核对。乘积最多38有效位，F64乘积及 `p-trunc(p)` remainder精确；CUDA为此remainder发出的一条F64 FMA合法，不是新增F32阶段变化。CUDA `div.rn.f64` 与OpenCL native strict double division无approx。

CPU/CUDA/OpenCL **各157901次F64 bit checks，0差异/0 ULP容差**（157340 fixtures＋561 tails），独立SSE/std::round expected；各5种invalid types、14 hardcoded、326 positive/329 negative ties、30657 negative zeros、51991 products≥2^52。optional narrowing回F32的87683差异仅diagnostic，不是worker协议证据。19 inputs/43 accepted artifacts/480 preserved receipts及61 AOT/82 published/170历史眼白/4 v45专项检查、3 local tamper均PASS；三个数值profile均首次numeric attempt通过。首次post-PASS frozen-artifacts seal误hash仍在写入的stdout而被拒，失败记录及rejected seal原样保留；写入关闭后另建固定的accepted-artifacts seal（SHA `31677aa00f3ff2412d5e1be78e0f8f8f236b1c2726545d74c836ea95db20d284`）验收通过，未替换或刷新旧seal。

Task47历史 **33 registered＝30 inherited＋3 fresh export后端合同**；当时旧30未重跑，不是fresh33或33项功能。该阶段CMake保留完整旧30 prefix（SHA `0cd69f46213898eb632280aa431102712ec9fc2991c5d80fcf8961b270731645`），阶段后SHA `912abd95017457034bed532f460a8fc73079ba05cfb4c64d0263be0c133555af`；Task50历史34＝33＋几何host1、当时旧33未重跑；Task51历史35＝34＋projection host1、当时旧34未重跑；Task54历史37＝36＋uniform host1、当时仅新host fresh PASS、旧36未重跑；历史51＝47＋input-LUT host1＋histogram三后端3，仅新4项fresh CTest单次调用全PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能；Task72历史47、Task67历史42及Task64历史41保留，见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)；controls36旧验收与UI29保留，见 [Task54/55 canonical](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)。供参sampled-color三后端composition PASS及P+0x62 Boolean writer/reset静态闭合不证明payload/ROI/采样或Windows，不改变本页opaque source virtual+B8及+20/+38 writer/worker边界；header/test SHA见 [source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json)。无production接线、JSON writer或flag/default选择API；**unquantized current-F32 getter路线独立，不能绕经六位量化**。旧FixedSize strict77/78失败及fresh manifest `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92` 不变；未重跑旧writer/verifier/CTest listing。29 UI控件、生产adapter/AOT/ABI、资产SHA/398分类及全部停止恢复边界不变；此组件不证明原Windows、真实照片、实际worker交付或完整美颜。

## 生产适配

蒙版继续使用本项目已有源空间皮肤覆盖 `max(R*(1-G),B)`。原mask/model/194点及实例选择并未被这次移植证明等价。没有启用 `SKIN_GREY`、`SKIN_CHOOSE`、`SKIN_LIGHTNESS` 或此前被拒绝的模型恢复路径。

原shader顺序严格为美白→红润→温度→色调，全部在同一归一sRGB域。每步计算 `alpha=mask*amount`，仅在严格大于0.001时采样原64³ cube并混合；没有插入量化、额外clamp或第二渲染器。最后只做一次回线性并恢复HDR超1余量；源alpha不进入颜色LUT。

两个新参数都为0时必须保持旧效果路径；全0、无覆盖和完全保护区域要求原值逐位保留。新增中间Func只是局部调度边界，实际旧v43与新图的原生C ABI兼容测量单独进行，不通过篡改旧版本协议来绕过身份核验。

## 实际跨层接线

- AdjustParams：`skin_temperature` / `skin_tint`，默认0；typed与wire拒绝NaN、Inf或超出−100..100。
- 参数槽1745/1746，原1792浮点块不扩大；parameter修订17、render18、AOT33，CONTRACT_VERSION8不变。
- C ABI仅尾部追加两float，偏移16288/16292，总大小16296；原字段偏移保留。
- Qt与GPUI追加第27/28索引，两项归入肤色组；原27项顺序、牙齿子项默认70及项目未知字段保留。
- 旧项目缺省0，显式负值/0保留；控件复位、历史/撤销及序列化纳入现有合同。

## 设备常量与原预算

v43最大设备缓冲数22，直接添加四个原图会超原24上限。本次只将每个控制的两个原RGB平面拼为一个512×512×6只读常量：前3通道冷/绿，后3通道暖/品红；符号选择偏移0/3。原Lut3D仍只看一个RGB切片，像素公式不变。

构建门禁对四个旧RGB常量和两个新packed常量逐字节匹配原八份资产的平面字节，检查尺寸/步长和全部源SHA。不得通过把常量从计数中删除、重命名对象或扩大24缓冲/8MiB PTX/16MiB对象/3GiB生成内存限额来签发。实际新AOT测量决定是否符合原预算。

## 已执行检查

类型参数/协议：engine82项通过、2项原有忽略；render-contract49通过；GPUI check与signed slider/分析触发定向测试通过。C ABI12项通过，Qt29参数分发/负值/零值/组复位/旧项目/undo/redo/往返与静态编译通过；这不代替新worker实际运行。

独立Halide合同对四张LUT全部64³×3格点通过，两个packed常量的完整shape/stride/原字节一致。67083组RGBA×33参数组合，989694次bitwise no-op，门限、符号、顺序反例及alpha保持通过；独立八顶点GL坐标参考CPU最大3.2261e-6、CUDA最大3.5689e-6，严格小于1e-5。原whitening合同仍通过。

真实worker合同 `engine/tests/halide_skin_temperature_contract.rs` 包含原资产SHA和独立采样oracle、Gamma/Linear/HDR、正负/软mask/保护区/严格阈值、奇数tile和非零origin、源坐标预览覆盖，CPU/OpenCL/CUDA均实际6/6通过。每后端九套实际像素、各6项Qt工作流、各15项RAW支持区/alpha/精确归零及完整JPEG通过；客户端CPU分块修复后又用当前客户端重跑三后端九套/Qt6以及CPU完整RAW15，证据分别保留。

旧v43 worker与发布不变，新图使用独立v44目录。新v44自身也已完成实际610.396秒、25轮、零重启、FD43的600秒标准验收；首次初始化缓存重放超时及同条件短诊断通过均单独留证，未上调产品期限或冒充首次失败已定位。没有48小时任务。

## 最终实际交付

正式canonical16/16、CPU13/13、OpenCL15/15通过，完整生成12分07秒，在原3GiB/0swap硬限内。实际两张NVIDIA均通过五模块禁JIT正控/原PTX负控；真实坏native拒绝、caller state恢复和原PTX成功读回覆盖default及四个signed方向。v44归一化理想RGB32F色表测试与Halide最大误差2.02e-6；原RGB8硬件线性采样差异仍大于1e-5、未达同一严格浮点门限，不是完整byte等价证明。

额外四核检查定位到普通4096² CPU块约7.4秒，超过原5秒请求预算；共享chooser已按认证CPU backend将edge限制1024，导出与计划一致，不修改图、参数或deadline。四核实际Qt/RPC完整RAWneutral28.95秒、冷暖正负约28–29秒、色调/组合约26–27秒、Portraiture35.26秒，全尺寸/精确重复base及新效果差异通过。详情见 `cpu-export-tile-budget.md`。先前v44未修正包保留并明确标记中间产物。

最终Linux三后端包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`，tar SHA为 `10cee5b56f80d2a2a0e57b3662651bac5a818659a24823b76cff9d1758f25f91`，本地deb为 `fff9bb1bbb5e3f77e30b698f266f9870f8292aec5632aa630e670369d9e0edf8`。staging、实际tar/deb解包运行、loader/ORT/sealed worker、错误PNG扩展名拒绝和27个运行文件字节一致通过；本地deb明确未认证Debian安装，受当前主机ABI约束。

Debian13四核CPU最终包交付副本在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，与实际构建目录 `newbuild/debian-native/v44-trixie-cpu-tiles-final/release/` 六份交付文件逐字节相同。应用deb SHA为 `fa2b9b34368ce61cdd4f09af24f357fd4464e2937246e8f0b278329976f715ab`；tar为 `a8ae12917376853a4e2347bc0c8b7c9b50a6f384ea30746a34ba1eb9d8cbba87`。先安装同目录LibRaw0.22.2真实依赖包，再安装应用；clean apt和依赖检查、AOT33接受/32拒绝、已安装worker Penryn RPC及新16296字节ABI/29控件通过，不外推完整Qt/AI旧CPU资格。

统一报告在 `build/evidence/v44-skin-temperature-tint/report.json`。旧v43默认0兼容为134组、7,410,048,160字节零差异，完整RAW热时间中位数差0.6%–2.1%，均为有界共享机器观察。最终源码提交后另逐文件核对471份Linux与512份Debian生产输入，不更改包的原HEAD加diff构建身份。
