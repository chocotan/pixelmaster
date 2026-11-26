# 剩余美颜工作与完成条件

本清单区分原数值核、目标项目适配和完整原宿主输入。历史“40/358”是旧记录覆盖统计，不能当作当前独立功能数量。`84a33909`新增的卧蚕与皮肤清晰度只是原数值组件，尚未启用生产控件。

## 当前需要继续的工作

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

历史8068 [Whole batch85-88 supplied control and canvas GL chain](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) 已在全部四路开发闭合后首轮17项统一PASS，无失败、阻塞或新修复轮。选定callback current与原画布矩阵复用现有核，24供参GL配置及三后端直接比较通过；实际矩阵/alpha和300万上传mask字节精确。fetch宿主能力仍PARTIAL，filter初值0不能证明host capability=0；nonfetch、metadata和坐标均为供参条件。实际Web/current/events、demographics/global metadata、source/decoder/backing/stride/color、live allocator、真实canvas/ROI/mask、Windows FP/Qt5/driver、成功upload/cache/lifecycle及照片位置仍未认证。注册51及上一注册批次47＋4/fresh4保持；本批公共源码/CMake/注册/CTest均0、旧51未重建/运行/列举，whole-mask/production/full-beauty仍false。完整计数集中见canonical及manifest。

历史 [Whole batch79-84 supplied GL composition](pixcake-face-highlight-port.md#whole-batch79-84-supplied-gl-composition) 已按全部开发完成→整批验收收齐失败→一次批量修复→整批重验通过：首轮5来源PASS，私有caller U8阈值隐式Int32使捕获在draw前FAIL、三个比较BLOCKED；旧轮封存，新sibling显式cast后整批5来源/30组36变体＋捕获＋三后端PASS。实际源选定NOWARPMASK、nonfetch供参12 cases，每后端27,648直接literal RGB max5.960464477539063e-8（5e-5不变），36,864 alpha bits精确；三张实际h独立3,000,000 byte回归零差异。Qt5静态GL请求名已证，原loaded driver/fetch/ambient state、live allocator、upload/cache/lifecycle、source/ROI/mask producer及照片位置仍缺。历史注册51，本批公共源码/CMake/新注册/CTest均0、旧51未重建/运行/列举，不升级完整mask/生产/全部美颜状态。

以下为batch73–78注册扩展与更早历史，GL未知项属当时边界，最新供参资格见上：batch73–78历史独立合同注册 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新增4项fresh CTest单次调用全部PASS，旧47未重建、执行或列举，无fresh51矩阵或51功能；UI29及历史快照保持。[Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) / [父级报告](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) 记录全部五路准备＋依赖P完成后，6来源gate、17数值任务、36组/37变体负例整批PASS，无数值bugfix轮；4文件一起promote、CMake一次append。三后端各24,000,000 byte供参整链检查零差异；局部CV8UC1、format1 byte路径条件闭合，bit0来自外部R9=-1，histogram/final support两份mask保持独立。实际producer/ROI、native step/continuity、Windows运行时、GL采样与照片仍缺，完整mask/production/full-beauty仍false。以下Task72历史47与reader修复不刷新收据：[Whole batch69-71 acceptance](pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 与 [父级实际报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) 记录供参GrayU8 unsigned GE、positive-I32 radius与logical-F32 histogram cutoff。全部三路并行开发READY后首轮17项private jobs全PASS，6文件一起promote、CMake一次append；公共5项实际PASS后summary reader因CTest4.4彩色格式FAIL，保留raw run/旧reader并修复，ENTIRE original17＋public5 records只读重验与4项reader负例PASS，无numeric/CTest重跑或fit/tolerance修改。最新工作流为全部开发完成→WHOLE BATCH acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收。batch65–67为[历史](pixcake-face-highlight-port.md#parallel-batch65-67)，whole-mask/production仍false，无UI/AOT/adapter或feature完成状态升级。[Task54/55](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) 新增供参selected uniforms、P+0x62 Boolean writer/reset静态闭合与 [实际三后端composition PASS](../../newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.md)，仅供参sampled colors/masks、steps仅上传/检查，新增0注册。仍需payload身份/有效性、真实frame/producer输入及原ROI/采样/Windows资格。uniform child历史PASS在文档同步前，两份授权asset文档漂移由[Task54/55历史父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md)单列old/current SHA，未改旧收据。[SkinAdjust export scalar component](pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component) 各后端157901次F64逐bit零差异；half-away六位export不接入独立current-F32运行时路线。[原resource静态身份与目标metadata条件注册](pixcake-skin-temperature-tint-port.md#条件observer与intended-resource输入) 已闭合：成功native parse为有效ordinary objects、fresh guard及allocation/insertion成立时，两ID以float/default F32 .5进入All五contexts。尚缺runtime resource precedence/locale、QFile/QString实际输出、parser成功返回、live registry/key/current mutation；scalar service pair止于opaque source virtual+0xB8，virtual+0x20/+0x38具体targets与worker delivery未证，整体UI→worker F32链仍未闭合。[FixedSize host](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件) fresh PASS/旧preservation FAIL保留；[rsqrt诊断](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断) 24候选均未过旧22、GPU链仍FAIL且新holdout gate CLOSED。眼白既有结果未重跑；生产adapter/AOT/ABI/29控件/资产SHA/旧包/398分类与停止边界不变。

[Task56实际GPU倒数候选及父验收](../../newnewbuild/evidence/next-original-beauty/continuation-56/REPORT.md) 保留数值FAIL：8个profile在8项合格source域内均失败，最佳7/8；另14项仅描述比较。新holdout gate仍CLOSED，没有新增source helper、注册或生产修复；清晰度完成判据不变。

| 工作 | 已有结果 | 还缺的具体输入或交付 | 完成判据 |
| --- | --- | --- | --- |
| 已发布版本（历史验收保留） | v45包含bb743cab；Linux18/18Qt、同缓存旧/新完整RAW一致；Debian四核导出及同版本重装通过 | 后续未提交数值组件未生产启用，未重建或重新签发旧包 | 交付与SHA见 `v45-release.md`；原包/窗口不动 |
| 卧蚕生产接线 | 原shader、G/B通道、1.14/1.29、左右mask与三后端/原GL数值通过；新供参CPU mesh完整实现5控制MLS、精确下缘、13位置/双UV/78索引；选定90033的runtime alpha/crop request CPU组件与native setter/clear/reset来源已证 | 原face/template点表及眼矩形实际值、Windows CRT/host FP、实际degree/metadata、外部host/Qt绑定/scalar getter/事件时序、cache/SourceTexture/GL/frame状态 | 输入逐项验证后接线；真实照片位置、归零、人物隔离、预览/分块/导出通过 |
| 原8068 FaceHighLightEnhance | program28/三曲线及全部旧数值资格保持；batch85–88首轮17项整批PASS，选定callback输入和原画布矩阵复用现有helper，24供参GL及三后端直接比较通过，见 [canonical8068](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain)。batch79–84的12 cases/cast修复留作历史 | fetch宿主初始化仍PARTIAL；完整Web/current/events/demographics/global metadata、decoder/backing extent/color/stride/live allocator、实际canvas/ROI/geometry/mask值/producer、Windows FP/global tables/loaded Qt5/driver、successful upload/cache/lifecycle与照片仍缺。nonfetch/坐标/metadata明确供参，whole-mask/production false；85–88历史51注册、本批公共源码/CMake/注册/CTest均0，旧51未重建/运行/列举 | 原输入逐项闭合后接线并验证真实照片位置/效果；不改下列398分类或8069 skinTexture绑定 |
| 8070皮肤清晰度生产接线 | 原Program0x88/0x22、4.68系数、Radius/Threshold、9点模糊与红mask锐化核通过；选定FixedSize changed-source尺寸/供参blur-step host组件通过（见上节），未接入生产resize；独立标准全画布VBO和默认0..1 UV已确认，+0x68消费texture-like mask | 原incoming/source/cached state、语义mask内容与注册、真实sampler/frame/varyings/Windows context、运行时degree；私有组合链新留出仍FAIL，通用硬件插值平面规则未闭合；U8 point-profile有限校准不变 | 原输入与取样数值闭合后接线；不能把8069皮肤纹理控件替代为8070 |
| 原亮眼WithPupil | 原核/曲线/灰度/高光/模糊、55号extra注册、供参几何/CPU投影、控制/父alpha/selected uniforms已恢复，actual sampled-color三后端composition PASS；enable与P+0x62 Boolean writer/reset静态闭合，见 [当前合同](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) | EyeMaterial grid/ROI producer、extra payload身份/有效性/真实填充路径/方向/采样、真实左右metadata/逐人物与global输入、原Windows状态 | 保持原顺序、原资源和真实区域，最后才替换现有eyeBright |
| 眼白净化/祛红血丝 | 100005/100004实际派发、actual M U8/raw delta F32分配、baseline gain、field/双灰度map及供参原CV affine/linear sampler已实现，并通过14个fixture的每眼全阶段数值组合；固定前处理同一affine算法身份已证 | 原目标平面/mask/gain实际语义与来源、raw storage+0x328及尾部维度元数据、原运行时FMA分支/MXCSR/CRT、source pose/实际ROI、完整颜色及外部别名/下游caller所有权；material内逐眼RGB写回与末端map目的地已闭合 | 不以BrightEye或RedEyeReduction代替；完整原输入/算子及真实区域验证 |
| 正确原水润/高低频 | PortraitureCPU、HFLF数值组件和部分参数已恢复 | 原194点/姿态/保护图、原分割与ROI、正确degree与固定参数生产接线 | 相关恢复目前受审查停止；不能继续把旧Portraiture绑定算原中性灰完成 |
| 原中性灰 | 已明确SkinUnify/SkinDB才是原实现 | 真正原算法、输入和整链验证 | 恢复被审查拒绝，保持停止 |
| 其余皮肤/瑕疵/眉发/身体/妆容 | 参数、部分shader和素材、现有目标近似 | 各自原工厂、参数、素材、保护、mask/mesh/ROI与实际输出 | 按明确入口逐项推进，不以同名或非零像素作为完成；HairGloss恢复已单独停止 |
| 原产品动态对照 | 独立原GLSL及有限原数值golden | 对应原Windows宿主与确定输入/参数的framebuffer | 当前环境没有完整原产品动态逐像素认证 |
| 目标硬件边界 | 本机NVIDIA三后端、Debian13四核、QEMU部分SSE4.1/ORT已验证 | AMD实机、物理旧CPU、旧驱动与完整AI组合；单tile旧HDR仍保留PTX冷编译 | 只有实际硬件/驱动/模型组合跑过才认证，不用仿真或新GPU替代 |

v45的Linux/Debian独立包和同版本更新验证作为既有交付保留：实际源码构建基线84a33909，62d2afdc保留其文档证明。HEAD仍为62d2afdc，此后未提交的独立眼白数值进展不改写旧包身份。卧蚕/清晰度/眼白均未因此生产启用；无需为这些未接入的组件重签包或重跑稳定性。Debian已安装旧0.1.0时，按v45包 `UPGRADE-SAME-VERSION.txt` 使用 `--reinstall`；不能只凭版本字符串判断二进制是否更新。

眼白已在 `graph/eye_whiten.h` 实现供参delta/combine/composite、residual/coverage、byte change/max、field准备、双灰度map与 `evaluate_degree_baseline_nearest_even(Color, Expr gainF32)`。独立CPU/CUDA/OpenCL每后端旧12,861,952加新增25,214,976共38,076,928次F32逐bit比较，58,592,768次byte精确比较不变，类型负例旧30加8共38项；原点运算门槛未放宽。field的7,091,712次pre-exp精确；exp用F64后显式F32 RNE，与host double exp零差异、与host expf仍有591项≤1 ULP差异，原Windows CRT未运行。GPU每个F32阶段使用F64及显式RNE窄化，要求FP64，OpenCL还需CLDoubles。双灰度map穷举65,536个(s,g)组合并复用原15位灰度核穷举16,777,216个U8三元组，已有byte计数保留；实际M已从image+0x64、channels*8−8构造及canvas/absdiff/max类型传播证明为CV8UC3/4，后续channel-only测试自身仍不证明depth。历史旧19+另3+新host1合计23项；仅新 `pm_silkworm_runtime_contract` 本轮单独build/CTest通过，既有22源码合同未改且未重跑，不是一轮fresh23。证据为 `newbuild/evidence/next-original-beauty/runtime-component-ctest/ctest23.log`；父级最终接收见 [final-runtime-sampling/REPORT.md](../../newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.md)。详见 [原眼白组件](pixcake-eye-whiten-port.md)。

实际raw delta以type0x15分配，四处gain先MULSS再CVTSS2SD；baseline ±1分别加正零/正零减x，其余F32乘后独立加正零。原优化CvScale先窄alpha再FMA，负subnormal下溢可产生-0而baseline为+0，运行时分支未证，不称通用逐bit等价。`graph/eye_whiten_affine.h` 已实现显式forward 2×3的F64逆/1024分轴RNE量化/16偏置/short饱和与5bit phase，三后端各30,816个axis与4,963,275个packed值检查、16项拒绝通过；host RNE且FTZ/DAZ关闭，几何CPU准备、GPU只生成整数坐标。`graph/eye_whiten_warp.h` 已直接移植5bit INTER_LINEAR零边界U8/F32 C3/C4，每后端2,867,200 U8与11,468,800 F32精确、18项拒绝通过；原15bit U8 phase0修正等价与F32四乘左累加有来源。输入矩阵/量化坐标/源存储由调用者明确提供，没有原ROI或quarter-image-center/GL profile猜测；组件计数不合成整功能比例。新增实际矩阵→sampler→coverage组合三后端各39,648 U8、52,864 F32、13,216 coverage精确，7个gate-only见证另列，报告为 `newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/REPORT.md`。

新增test-only每眼链直接复用helper，无public wrapper：mask delta→两baseline gain→ordered color，仅第一delta→field+常1→actual warp/coverage，warped baseline→独立original crop residual，warped corrected→另一个original Color4 composite。14个fixture每后端44,067,856 F32/8,292,116 U8精确，使用target narrow-double-exp模型，不认证原WinCRT。实际B descriptor与clone baseline正向callbinding已证，两份original及byte3/第四字节仍独立；λ2不进入field，兼容供参零gain只证明每眼identity，不是global NoEffect或FullEye。固定512×384前处理在format0x300/0x301以CV8UC3和2×3 CV32F、flags1/border0/scalar0走同一原affine，不是普通resize；复用已有实现，只闭合供参矩阵边界的算法身份。前处理forward与后续backprojection矩阵分别供参，未证明互逆，NN平面/mask/gain和ROI生产者仍未闭合。详见 [每眼组合与前处理](pixcake-eye-whiten-port.md#每眼数值消费链组合)，新报告在 `newbuild/evidence/next-original-beauty/eye-whiten/{eye-consumer,image-preprocess}/REPORT.md`；两段CTest证据见同文末尾。

新报告在 `newbuild/evidence/next-original-beauty/eye-whiten/{caller-depth,gain-evaluation,gain-component,linear-remap}/REPORT.md`，affine结果在 `build/evidence/next-original-beauty/eye-whiten/affine-sampling/verification.json`。卧蚕供参完整几何与原ring-tail式见 `newbuild/evidence/next-original-beauty/silkworm/{ring-tail,mesh-component}/REPORT.md`，不再把下缘公式/实现列为缺失。

静态来源另核对原16个内层函数、38个有界剩余consumer函数及final-mask的23个函数/16个窗口；code6/10共用灰度路由。degree的MatOp_AddEx、baseline typed转换与实际F32输入现已闭合，kind48全0、kind49额外单通道F32填1也已确认；剩余是原运行时分支/FP状态与实际输入来源。文件内新旧IAT的66个映射记录与导入描述符核对，静态确认expf及卧蚕atan2f/cosf/sinf；没有执行、修补或解包原程序。既有资源只读盘点241模型/768配置，lookup 0xb70fca85/0x88bd92aa无精确模型ID绑定，85条output-name匹配不是模型绑定；不作全局不存在断言，不做新模型转换/推理或producer追踪。

新增 [实际平面与copyback](pixcake-eye-whiten-port.md#实际平面槽与原始输出硬边界) 证明T1/M1/T2/M2槽和独立G，转换scale1/offset0；未认证opaque output为decoded image，无新pack API。CurrentBitmapBlob成功非空normal路径Depth8已闭合，raw metadata阻塞不变，不能称RoutedLayer。renderer无整帧clone，nonowned image Mat直接逐眼copyback，眼2读眼1当前frame；两份original clone前三字节相等、code1仅丢第四通道。条件每眼零gain接到实际crop，不是global NoEffect；旧独立original反例保留。最后virtual复制gray change到material+0x100并更新点向量，support另到+0x78，不能继续称material内额外未知RGB merge。

卧蚕新增 [runtime与参数入口](pixcake-silkworm-port.md#选定90033运行时标量与crop-request) 仅证明选定90033供参alpha/crop、native callbacks/setters/clear/reset；没有metadata生成或param-map默认值。模板T的context+0x50/virtual+0x38/眼矩形+0x6c44/+0x6c54已绑定，29成员盘点未建立canonical/eyeRect资产，不证明全局缺失或194/originalFaceTemplate来源。

8070的新中间纹理请求linear/clamp、无mipmap、unsized GL_RGBA/U8；不能据此推定原incoming纹理或上下文实际格式/精度。旧采样探针与odd/U8失败冻结保留。新的 [私有有限校准](pixcake-skin-sharpness-port.md#私有point-sampler校准非原shader直接移植) 记录两轴max-dimension规则两卡通过、per-axis十尺寸失败及fixed21 16383×2失败。私有Halide U8三后端46批/冻结oracle精确，F32-source 84批排除；float-source float仅容差通过。无public API/production adapter，不是原shader直接移植或通用driver证明，真实incoming/source/mask/frame/varyings/Windows context仍缺。标准全画布VBO与语义mask输入分开，直接消费端不要求读取194点；mask生产者仍未知。证据见 `build/evidence/next-original-beauty/skin-sharpness-sampling/REPORT.md` 和 `sampler-precision/REPORT.md`。

8070的 [组合profile](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-combined-profile/REPORT.md) 旧discovery回放精确，新留出图仍有四个锐化帧失败；用捕获后实测UV解释差异不是独立预测或修复。[同视口诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-roi-diagnostic/REPORT.md) 排除了该语料内的锐化特有插值原因，18个预登记候选均未覆盖所有视口，当前阻塞为通用硬件插值平面建立规则。完整链Integrity PASS、numeric FAIL；没有修改公共数值核或启用生产，既有历史23项源码合同与46批私有RGBA8点采样精确结果保留，原source/cached state/mask/Windows输入资格仍缺。详情及初始冻结失败见 [清晰度记录](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断)。新全局斜率/系数诊断仅增加捕获约束：四focus视口RTZ全局F32系数可拟合、RN求值区间空，实测系数不进入预测；32个候选未覆盖22个capture，≥25位正确RN/RZ reciprocal排除只限精确numerator乘法→RTZ32系数族。33个accepted图元draw中原对角线变体零UV变化，换对角线只改U，alternate primitive0无零截距RZ U系数；setup/anchor staging与实际系数形成仍未闭合，不作按尺寸修复。完整性/自检PASS不改变discovery66帧/103766856 byte精确、fresh32/36帧与5864 byte/max3失败，未认证GPU plane source或Windows。

已发布冷暖/色调新增 [原生consumer正向证据](../../newbuild/evidence/next-original-beauty/skin-temp-tint-host-binding/REPORT.md)：精确SkinAdjust_PixCook工厂/caller查询80003/21015并传F32 fallback0.5，实际 `s=F32(F32(u+u)-1)`，负冷/绿正暖/品红，`abs(s)` 原样进入 `dA`/`dw`；u=.5中性0、host abs>.001与匹配片段mask×amount>.001，21 spans/13 direct calls及verify PASS。fallback不等于表默认或所有缺失/non-F32 variant状态。方向与现有目标适配一致，不改生产。Phase39 [program](../../newnewbuild/evidence/next-original-beauty/skin-adjust-program-binding/REPORT.md)、[texture](../../newnewbuild/evidence/next-original-beauty/skin-adjust-texture-binding/REPORT.md)、[UI](../../newnewbuild/evidence/next-original-beauty/skin-adjust-ui-value-binding/REPORT.md) 已证同次精确文件名/embedded源指针与条件consumer、cold-load unsized GL_RGB/U8及linear/clamp请求、Web signed值及人物/FR context原样到条件mock序列化边界；160 matrix cases/164 total mock请求不代表生产分支调用或native执行。剩余为SourceRegistry关联/实际program选择（cache存program非source）、reader实际字节/dispatch/cache与后续mutation、最终sampler/Windows storage/frame、原mask及raw→F32 u归一；不假定归一公式或照片位置。[continuation-39父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-39/REPORT.md) 与详细限制、原始/可读SHA区别、计数见 [冷暖/色调计划](pixcake-skin-temperature-tint-port.md#参数与适配范围)。该进展不改变下列398条分类、AOT/ABI/控件与既有FullSharp失败或停止恢复边界，23项历史源码合同在Phase39未重跑。

## 398条记录的可筛选清单

从原参数文件494条记录中筛出398条Portrait记录，70条Makeup是其中子集，96条非美颜另行排除。保留原序号、flag、key、person、parentFlag和groups，避免同flag不同人物或子项被合并。

文件位于忽略的证据目录：

- `build/evidence/remaining-beauty-work/remaining-portrait-records.csv`
- `build/evidence/remaining-beauty-work/remaining-portrait-records.json`

| 记录状态 | 数量 | 含义 |
| --- | ---: | --- |
| 原核心已按目标输入生产适配 | 7 | 美白、红润、牙齿主/两个子项、冷暖、色调；不声称完整原模型/宿主等价 |
| 仅原数值组件 | 9 | 8070与8条亮眼控制记录；不代表9个独立功能 |
| 原数值核存在、原输入仍阻塞 | 20 | 水润/高低频，含性别年龄变体 |
| 仅nearest-even供参数值组件 | 2 | 眼白净化、祛红血丝；含供参每眼数值组合/同一仿射前处理身份，field的host expf差异单列≤1 ULP，非原CRT/完整效果 |
| 套装中只有单组件闭合 | 1 | 90033仅MU00000002的SilkWorm分支，不能标整套主题妆容完成 |
| 对应恢复已停止 | 5 | 4条中性灰记录和1条HairGloss记录；不是审查事项总数 |
| 尚无完整原实现验收 | 354 | 可能已有项目近似，仍缺原输入/参数/算法验收 |

这些数字合计398，都是**参数记录数量**，不是完成百分比或独立功能数量。90033不会把所有妆容素材标完成；101独立卧蚕控制、8069纹理度不会继承新组件的状态。JSON/CSV也不把公开shader组件写成完整原宿主输入等价。

生成器将100004/100005两条标为 `numeric_components_nearest_even_only`，其余396条分类与记录保持；本轮仅更新这两条的说明/证明入口，自检也要求398条的完整原宿主等价字段全部为false。

原参数文件SHA为 `9756eaeb4566bf98d390c2cb0ed23760d8820705ae93e6e9e846385cad41dcb2`。生成器自检总数、妆容子集、人物变体以及101/90033、8069/8070的区别：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 build/evidence/remaining-beauty-work/build-ledger.py
```

## 保持已完成的验收

用户要求真实连续600秒；v44已实际610秒/25轮、零重启通过。此前48小时任务全部停止，不再作为待完成条件。

`bb743cab`完整debug worker协议也已通过，包括真实注入重启、sidecar replay、SIGSTOP原错误保留、缺失worker、事务替换和显式重试，恢复8.23ms低于原300ms。新发布继续使用同一AOT33和原期限，不为打包重生成相同Halide图。

原194点/姿态、中性灰SkinUnify/SkinDB、backend-layout、生产parsing及HairGloss恢复曾被自动审查拒绝，理由为可能网络安全风险。它们保持停止，不能通过改名、重新委派或改提示绕过。仅缺输入但未被拒绝的独立数值或消费端工作可继续推进；若实际进入这些停止依赖，就记录边界。
