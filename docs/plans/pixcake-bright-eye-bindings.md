# 原WithPupil亮眼输入与图像合同

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

本轮在v40人物区域修复之后继续原算法移植。原亮眼此前只有采样值级算术组件；现在新增实际配置字段→cell→shader字段→uniform的交叉引用、原3张256字节曲线及实际GLSL图像对照。已将验证后的原图像核与灰度/重建step移入正式 `generator/graph/bright_eye.h` 并纳入CMake/CTest。现有产品 `eyeBright` 仍是旧公式，本文不将恢复合同或独立通过冒充整项生产完成。

## 范围和来源

原`pix-worker.exe` SHA256 `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`。REA Ghidra默认330秒、延长900秒及禁用3项耗时分析器的600秒导入均超时，诊断完整保存；没有将工具失败当作不存在代码或证据。后续用普通shell对原文件做PE区段/异常目录映射、指定字符串的RIP相对引用和对应小函数的objdump，只读取亮眼调用链，不整程序导出、不运行整个PE。

原始字节观察单列为普通静态证据，不能称为REA Evidence。最初按整个`.pdata`搜索遇到无效记录，已改用PE exception data directory并过滤`.text`实际范围，原失败记录保留。

## 原配置字段绑定

配置读取 `0x143d2b6a0..0x143d2ce1e`，原cell类型由`EffectBrightEyeCurveWithPupilCell`错误字符串、虚表和实际render链交叉核对。

| 配置字段 | cell偏移 | 原转换 |
| --- | --- | --- |
| WhiteArea Brightness / Contrast | +3f0 / +3f4 | int→float，分别乘float32 .01 |
| PupilOther Brightness / Contrast | +3fc / +3f8 | int→float，分别乘float32 .01 |
| PupilOther SharpFactor | +400 | 直接float（.6600000262）；不能套用Normal旧字段的int转换 |
| PupilOther SharpRadius | +404 | 直接float（8） |
| PupilOther SharpThreshold | +408 | int→float，再除255 |
| PupilOther SharpCount | +40c | int→float，再乘float32 .01，即2.11 |
| PupilHighlight Brightness / Contrast | +414 / +410 | int→float，再乘float32 .01 |
| PupilHighlight MaskThreshold / BlurRadius | +418 / +41c | int，原值8 / 3 |
| PupilHighlight Factor / PupilSaturation | +420 / +424 | 直接float，1.7899999619 / .5099999905 |

`0x143d2fe40` 的InitLut将白眼/瞳孔/高光分别初始化为256×1 GL_LUMINANCE，调用已恢复的 `0x143e28260` 复合内置亮度/对比表；shader_create `0x143d2eaf0` 创建vtable `0x148e5bae0` 的renderer，复制radius→+2a8/+2ac、threshold→+2b0、count→+2b4。

## 原8个control与uniform

构造 `0x143d2ad30` 明确把cell+490..+4ac设为0..7。配置8条ParamFlag8034..8041和ControlIndex0..7与该顺序一致。render `0x143d31d90` 经真实degree向量构建器 `0x14575c390`，左眼读取0..3、右眼读取4..7；选定配置的供参控制与父alpha现已实现，见 [Task53](#task53供参控制与task52宿主enable)，完整宿主输入仍未映射到项目单滑杆。

原查询 `0x143dcfab0..0x143dcfbad`（真实虚表+90）使用逐人物flag→全局flag→调用者默认值的优先级，查找按“存在”判断，显式0不触发回退。原degree构建 `0x14575c390..0x14575c5f2` 先拷贝DefaultDegreeList，再查询、映射范围、应用年龄/性别系数并按ControlIndex写回。当前配置范围是0..1的identity，四类系数全1；这与原UI子项默认值是不同层。

隔离253字节原查询及610字节构建器，仅适配标准内存复制；预分配使分配路径不执行，误入该路径会trap。用真实布局的自有输入验证150组查询逐bit一致（含+0/-0与全局/逐人物覆盖），120组构建、960值一致，覆盖儿童/成人/老年、两种性别和四种目标向量原长度。这里只认证当前identity范围/全1系数，不声明任意分段配置或完整宿主已等价，日志 `control-oracle.log`。

原UI参数元数据 `pixcake-defaultBeautifyParams.json` 中，8035/8039眼白default=.8，8036/8040眼瞳=.8，8037/8041高光=.4，分别parentFlag=8034/8038。效果ControlContent的眼瞳default却是左1、右.7999999523，高光左右均.7999999523，DefaultDegreeList又全部0；不能任选其中一组当作用户默认，也不能用单个eyeBright滑杆猜完整父子接线。

单眼处理 `0x143d32730` 与scalar上传 `0x14573c7b0` 确认以下字段，不再按同名字猜测：

| 原短uniform | shader偏移 | 含义及来源 |
| --- | --- | --- |
| E | +2d4 | 总强度（经过原父项路径） |
| ad | +2d8 | 眼白子项值 |
| P | +2dc | 瞳孔其它子项值 |
| L | +2e0 | 瞳孔其它子项 × 原SharpFactor |
| V | +2e4 | 高光子项 × 原Factor1.79 |
| K | +2e8 | 原PupilSaturation .51 |
| i / I | +2a8 / +2ac | 原radius分别除renderer输出宽高 |
| a / o | +2b0 / +2b4 | 原threshold / sharp count |

同一方法实际设置sampler/texture参数0=白眼曲线cell+360、1=其它曲线+370、2=高光曲线+380、3=饱和度atlas+3e0；mask参数0=眼部素材目标+480、1=瞳孔素材目标+488、2=高光目标+428。具体GL纹理单元上传与原资源选择仍区分，不把参数序号直接当GL_TEXTURE编号。

原短GLSL已核对：`f/h/T/n/W/x/A/k` 对应source/eye/whitecurve/pupil/highlight/othercurve/highcurve/saturation，`E/ad/P/L/V/K`语义与上述字段完全对应。恢复的WithPupil短shader准确1957字节，SHA256 `fa8d3f39f866a633415e8aa1611fdff48df53f6355801cb26d7c3c65796b2d16`，逐字节原文保持在build。两个编译分支HIGHLIGHT_SCREEN均独立验证，不猜哪个运行时分支被配置选中。

## 三张原曲线

仅恢复当前配置使用的曲线，不复制全部301/151表库。选表保留float32和向零截断：Brightness40→索引40→原brightness槽210；42→槽213；100→槽300。Contrast0→槽50的16次SSE identity复制已逐指令确认；Contrast100→槽150。按原 `contrast[brightness[k]]` 复合，不能用gamma或样条代替。

| 用途 | brightness原表VA | contrast原表VA | 256字节最终SHA256 |
| --- | --- | --- | --- |
| 眼白40/0 | 149040a80 | 148c00530（原identity） | ede962c9417cd69030f9030838b71332831e96f51a81b2d6dd6c98a36c03ca6d |
| 瞳孔其它42/100 | 149040d80 | 149055c80 | e1be16225f0adeb80e8b01701ee6312afecb51fef0e7a302e41755fbad983cc4 |
| 瞳孔高光100/100 | 149046480 | 149055c80 | bde1b6e9886cd7551eedde55f2a58a2400bcafb55b463d53119ed11aeb999a8c |

路径、文件offset、跳表entry/case原始字节和抽样值见 `build/runtime/bright-eye-binding/curves-provenance.json`。

## 实际原GLSL图像对照

`image-port.h` 在既有算术核上加入真实256曲线的normalized GL linear/clamp采样、原512饱和度atlas采样和原8邻点锐化。`gl-contract.cpp` 实际编译执行原短GLSL，通过RGBA32F目标与Halide StrictFloat比较，使用三张原曲线和原ly.png像素；两种HIGHLIGHT_SCREEN分支、4个总强度×4个子项组合、mask严格.05边界、原锐化半径/阈值/count、分数alpha都覆盖。

结果143360个RGBA通道比较通过，最大误差2.71797e-5，alpha逐值不变。测试显式设GL_LINEAR/CLAMP_TO_EDGE，不据此声明Windows原上下文sampler状态已认证；这是Linux实际原GLSL图像oracle，不是整Windows程序framebuffer对照。首次Qt宏冲突与平面/交错输出布局失败日志保留，没有放宽数值阈值掩盖它们。

## 原高光重建内核

`GetPupilHighLightMask` `0x143d30dc0` 明确使用边界255、内部0种子、8连通调用 `0x14575e340`，比较灰度差与MaskThreshold后生成byte mask；后续blur走byte专用分派。原函数会将灰度ROI用插值1缩放到调用者指定的N×N，再添加1像素边框；其灰度、resize数值核和byte blur已在下文验证，原ROI来源/完整resize入口及普通resize的原进程MXCSR仍未认证。差值比较明确为 `gray - reconstruction >= MaskThreshold`，等于8时保留255，不是比较原图亮度。

为验证重建本身，只在隔离自有进程运行4569字节的原纯内核，用异常目录精确边界、无RIP数据引用检查、20个直接内存调用白名单限制：只有malloc/memcpy/memset/free适配；没有加载PE、DLL、原入口或其它线程/网络/账户功能，没有Wine。原字节与重定位清单均留在build，不进入git/发布包。

原内核与独立固定点参考192组4/8连通测试中，4连通有1组差异（保留日志）；生产使用的8连通96组均一致。Halide8连通实现再对96份实际原内核golden的25464个byte严格相等，日志 `reconstruction-contract.log`。合同版串行穷举调度仅用于恢复证明，不能用于200px生产ROI；双缓冲step+收敛标志的CPU/CUDA调度现已验证：两者对同96份原golden均逐字节一致，最多32次迭代；200×200边界种子样例100次迭代，CPU约6.795ms、CUDA约4.852ms（已完成JIT，不代表完整亮眼/解码/上传耗时）。像素运算只在Halide中，C++只交换buffer和读取1个收敛标志。CUDA小ROI需要GuardWithIf，host初始化种子需标记dirty；失败诊断与最终日志均保留。

## 原RGBA→灰度byte输入

高光原模式11通过 `0x141f28c70` 跳表进入 `0x1436296f0`，通道选择 `0x141f28c20` 对模式11返回swapBlue=true。byte构造 `0x143627221..0x143627242` 给出R/G/B系数9798/19235/3735（和32768），原循环 `0x14362d0d0..0x14362d70d` 加16384后右移15位；alpha不参与。不能改用常见的14位系数或float luma后四舍五入。

隔离1597字节原数值循环，保留8个SIMD/标签只读常量，仅适配2个无关性能追踪调用，不运行原PE入口。覆盖13种宽度1..1000、SIMD/尾部边界、3/4通道及R/B两种顺序，208组71472byte与独立15位表达式完全一致。Halide CPU/CUDA对同一批原输出分别逐字节一致，日志 `gray-oracle.log`、`gray-halide-{cpu,cuda}.log`。

## 原byte高光模糊

原上层 `0x14232e280` 会限制radius，byte分派至 `0x14232e3c0`，纯扫描 `0x142332dd0..0x1423336b6`。后者可隔离为2278字节，3种标准内存调用和9个4字节常量引用；仅在自有测试进程中适配这些标准依赖，原PE入口不执行。原算法为复制边缘、可分离三角权重，每一遍先除 `(radius+1)^2` 并存byte后再做下一遍；不是Gaussian或单次2D浮点卷积。

96个半径1/2/3与17×19到200×200样例、1018656个byte与独立标量完全一致。直接复用现有 `graph/hlfreq.h::triangular_lowpass`，CPU与CUDA分别对同一批实际原内核输出也逐字节一致，见 `blur-halide-{cpu,cuda}-args.log`。没有为亮眼再写第二个生产滤波器。

## 原普通byte resize量化

高光 `0x143d31265..0x143d31288` 的插值参数1进入 `0x141f445d0 → 0x141f3b4c0`，和已有HFLF恢复的是同一个入口。普通byte路径横向 `0x141f46f90..0x141f47550` 调用SIMD助手 `0x141f47a70..0x141f48386`，纵向 `0x141f47550..0x141f47a64`；纵向返回后的尾循环仍可达，隔离范围包含它。全部原字节与数值oracle保持build忽略。

- 原横向及SIMD：2028组，覆盖13×13尺寸、1/2/3/4通道和1/2/3行，388440个int32中间值与独立11位权重表达式完全相同。保留原栈保护比较，仅将其常量放在本测试进程并把失败处理设为trap；没有跳过检查。SIMD四通道跳表单独校验并重定位。
- 原纵向：无外部调用，保留5个SIMD常量；7728组906962byte精确一致，200px行遍历全部2049组权重，并覆盖短行、尾部和不同对齐。不能将两个中间截断合并为一次浮点round。
- 组合原横/纵核，坐标表依照已恢复的double→float32半像素位置、nearest-even 11位系数和边界规则构造：169份灰度图共547118byte（含200×200目标）。现有 `graph/hlfreq.h::resize_u8` 在CPU与CUDA分别逐字节一致，无需再写亮眼resize。日志 `resize-image-halide-{cpu,cuda}.log`。

此图像oracle执行的是原横/纵数值核，坐标表由恢复规则构造，**没有执行原resize完整入口或原程序**。原进程全局MXCSR及原ROI来源仍不因此获证；整两倍灰度缩小另按下一节独立验证，不混入普通两tap精确计数。

### 灰度整两倍缩小

原插值1的整2倍分派通过u8函数表 `0x148cba450 → 0x141f41200`、执行器 `0x141f58f70` 到行核 `0x141f59420`；channels==1明确进入灰度标量 `0x141f59630..0x141f59657` 与SSE2 `0x141f59c20..0x141f59c6b`，都是四byte求和、加2、右移2。既有注释中的 `0x141f59580/0x141f59850` 实际是RGB路径，不能仅凭这两个地址证明灰度等价。

隔离2112byte的白名单行核/SSE2与常量，原入口不执行。每个后端505份图、539437byte，原核、独立2×2平均、现有Halide CPU/CUDA分别逐byte一致；覆盖标量/SIMD/尾部、未对齐、行padding、全部0..510上下行和组合，原整数核四种MXCSR模式也均一致。仅限正尺寸单通道u8、严格整2倍，不能外推其它通道、accumulator或普通resize的MXCSR。完整入口仍未执行。见忽略目录 `resize2x-report.md`、`resize2x-{cpu,cuda}.log`。

## BaseOption到已知消费接口

基类读取 `0x145756570` 的配置与构造缺省已交叉核对。定义 `H=*(cell+0x270)`、`R=*(cell+0x340)`；二者是不同接口，R指向renderer outer+0x10。

| 字段 | 存储 | 当前配置 | 新对象缺省 |
| --- | --- | --- | --- |
| ModelVersion | H+1c DWORD | 显式1 | 1 |
| UseEyeGrid | H+18 BYTE | 显式true | false |
| RoiSize | cell+284 DWORD | 显式200 | 200 |
| ExtraMaskType | cell+28c DWORD | 显式1 | -1 |
| ForceUseShelter | cell+298 BYTE | 缺项 | false |

bool字段要求JSON bool；RoiSize接受bool/整数/double转int32；另两项接受整数/double转int32。缺项跳过赋值；H在每次基类读取中新建，另三项则保留cell此前值，不能把重读行为一概当作新建缺省。

ExtraMaskType派生cell+288，并复制到R+2b8/+2bc；单眼把宿主额外资源绑定到接口参数槽3。HIGHLIGHT_SCREEN检查的是R+2d0（outer+2e0），创建时false；不能将它与R+2b8（outer+2c8）的额外蒙版开关混淆。原render只有在 `!ExtraMaskEnabled || ForceUseShelter` 时再乘左右遮挡系数；新对象读当前配置会跳过该相乘。这是所读创建/渲染链的静态推导，不是Windows运行时观测，也不证明生命周期没有后续写入。

RoiSize请求N×N目标及检查高光缓存宽高，single-eye使用传入目标的实际宽高，不能据此推导眼部ROI几何。UseEyeGrid=true/version1到达已知双眼可用性检查接口；止于该输入边界，没有恢复原模型、网格或受限194点路径。详细转换地址、15处原字节断言与范围SHA见忽略目录 `build/runtime/bright-eye-binding/base-option-binding.md`，均为普通静态证据。

## 额外蒙版与vertex消费端

原选项文本函数 `0x140bf5850` 的跳表 `0x148bfb4a8` 第1项进入 `0x140bf5991`，原即时字节拼成 `EXTRA_MASK_G`。已恢复的额外蒙版WithPupil短fragment为2868byte，SHA256 `93fa05ad85925f6e58c755f6c329ad487c728b7449269ab09ae3fca1cf4340cf`；静态指针 `0x14b9650c0 → 0x1493ed712` 与原文精确匹配。其额外权重来自独立UV的绿色通道，严格 `>0` 才执行，最终权重按原顺序为 `E * extraGreen * eyeGreen`。

原extra vertex位于 `0x1493e37e4`，142byte，SHA256 `57b3d4bb54856e3ee8138343306b76e86cc6390bd74ae413657a9e8eb2b3fce2`；`u=ap`，没有extra专用矩阵。single-eye将ROI四角按float32倒数乘法归一化成ap，局部眼mask的M则单独覆盖0..1。位置矩阵m为列主序 `[2/W,0,0,0, 0,2/H,0,0, 0,0,-1,0, -1,-1,-0,1]`，W/H已追到传入目标的实际宽高。

消费端实数表达 `u=(X/W,Y/H)`，不额外翻转Y、加半像素或clamp；它要求ROI与目标宽高采用同一坐标基准。CPU倒数乘法与GPU矩阵计算不能宣称逐bit恒等。原字节/指针/常量及人工ROI的float32数学探针通过，详见忽略目录 `extra-vertex-binding.md` 与 `extra-vertex-probe.py`。

随后实际编译执行上述142byte原vertex，对7组人工ROI核对g/r/u：全图、局部、平移、越界、分数坐标共172032个float比较，最大5.96046e-8，33618个区域外像素全部保持严格零，日志 `extra-vertex-gl.log`。这是原投影消费算法的实际GL验证，不是原真实ROI或网格生产者验证。

### 55号注册绑定闭合

当前ExtraMaskEnabled使原shader请求程序编号55，随后已沿显式注册块核实 `0x140bb381a/3821` 取原fragment/vertex指针，`0x140bb38c8 → 0x140bf3fc0` 将其写到描述符+40/+48；`0x140bb38cd` 写编号55，`0x140bb393b → 0x140bf52e0` 把编号/描述符写到factory+88树的节点+20/+28，源码指针位于节点+68/+70。selector `0x140bf2910` 从同一树读取相同字段并传给编译消费接口。原路径精确为 `glsl/BrightEye/BrightEyeWithExtraMask.vert` 和 `glsl/BrightEye/BrightEyeCurveWithPupilAndExtraMask.frag`。

55→上述原文字串的注册路径现已静态闭合，不再只凭指针邻接推断；447条指令/续行字节、路径重建及SHA检查通过，见 `extra-shader-registration.md`、`extra-shader-registration-self-check.md`。这仍是普通PE静态证据，未执行整个factory、观察原Windows缓存或排除运行时改写。

### extra分支图像与采样边界

独立执行原2868byte片段，使用3张原曲线、原饱和度atlas、4组独立extra UV、两种HIGHLIGHT_SCREEN、各4种总强度和子项组合。使用同一批实际GL extra绿色采样值时，Halide CPU/CUDA各524288个RGBA比较通过，最大误差均2.69413e-5（原阈值5e-5）；alpha精确，额外非正值/总强度0/零眼mask合计260288个通道精确保持源值。见 `extra-captured-{cpu,cuda}-final.log`。此合同明确验证采样后的原算法，不宣称额外采样器等价。

初次CUDA逐阶段对照发现曲线从文件直接写data后未标记host dirty，GPU读到零LUT；已在共享读取函数修正，新增中间曲线与最终颜色回归断言，`extra-stage-cpu-cuda-upload.log`通过。该问题仅在忽略目录独立合同中，未改生产renderer。

**理想浮点双线性采样与当前原GL extra采样的严格浮点合同仍失败。** 完整统计每后端524288个RGBA值，最大0.00196779，超过5e-5的CPU/CUDA通道分别17039/17038；显式clamp并量化到8bit时最大差均1byte。后一个输出量化结果不能抹去前一个浮点失败。简单8位系数舍入推断未获证，未据此改算法或放宽原阈值。日志 `extra-output-{cpu,cuda}.log`、初始输入/精度失败均保留。测试GL环境包括本机NVIDIA615.71.09和软件Mesa26.2.4；上述最终计数来自本机上下文，不代表Windows原上下文或所有GPU。

## Task49输入边界与Task50供参host几何

[输入边界报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-input-frontier/REPORT.md)（[JSON](../../newnewbuild/evidence/next-original-beauty/bright-eye-input-frontier/REPORT.json)）与 [几何组件报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-geometry-component/REPORT.md)（[JSON](../../newnewbuild/evidence/next-original-beauty/bright-eye-geometry-component/REPORT.json)）均已由父级独立只读复核PASS。**几何报告末段“program55-to-shader registration unresolved”为过时文字；以上 [55号注册绑定闭合](#55号注册绑定闭合) 仍为CLOSED。** 不修改固定child报告/seal/receipt；此校正不升级原运行时GL、实际输入或整项语义资格。

Task49正向绑定opaque接口，未进入grid/ROI helper内部：

| 输入 | 已证静态边界 | 尚未知 |
| --- | --- | --- |
| 配置UseEyeGrid=true、ModelVersion=1 | `0x141f01c10(person,true/false,0)`检查；`0x141f02590`返回对象+8分别存H+0x108/+0x120；另有`0x141f03550/0x141f038d0`门控 | per-person service、grid点数/布局及实际值 |
| ROI | `0x14575dbd0/0x14575df70(H,person,int32[D+0],int32[D+4])`经16-byte临时值写cell+0x430/+0x450缓存；key为person+0x162c；render取四F32且w/h严格>5 | helper内部/实际ROI producer；D的两个整数未独立认证为current-image尺寸 |
| 当前图像 | T+0x28经copy接口准备T+0x30，其virtual+0x38结果存R+0x18→sampler `f`/unit0 | 原host writer、payload、动态texture类与copy方向 |
| extra资源 | byte[S+0x6027]==1，P=*(S+0x61f0)，byte[P+0x61/+0x62]==1；P+0x50 texture→mask参数3→R+0x120→**sampler `U`/unit7** | payload/PNG身份、生产方向、filter/wrap、原Windows状态 |

extra `U` 与pupil `n`/unit2、生成highlight `W`/unit3分开；mask参数3不是纹理unit3。条件HIGHLIGHT_SCREEN的 `H`/unit9 生命周期 image writer仍未知；选定普通初始流程的禁用结论另见 [Task57](#task57初始screen与纹理setter边界)。原vertex明确 `r=M,u=ap,g=(gl_Position.st+1.)*.5`：u消费ap无额外flip，但producer上下行方向未证明。Task49独立核对19个窗口/10,717原字节、16 data range、2 vtable、8 semantic edge及10项负例PASS；该报告的CMake SHA `f800d80ea47cd928241dbddde01422bda37b076114b0251d42252a8aff498bae` 指 **生产根halide/CMakeLists.txt**，不是下述readable CMake。它固定的旧本文整页hash是编辑前历史pin；本轮获准更新本文后不刷新旧pins，也不将历史文档hash等同于当前源码回放。

### Task57初始screen与纹理setter边界

[Task57原报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-screen-binding/REPORT.md) 已由父级独立 pure verifier复核PASS。实际 allocation A 的+0x2e0写0，即 renderer R=A+0x10的 **R+0x2d0=0**；同一字段等于1才追加HIGHLIGHT_SCREEN，并把R+0x128绑定为H/unit9。因此在普通可见初始流程、无opaque callback隐藏改写的限定下screen禁用；不是全生命周期不能启用，也不是实际GL观测。

实际texture setter写 `R+0x108+8*signed_index`；完整single-eye只调用index0/1/2/3，index4的真实H image writer仍为有界UNKNOWN。host extra U/unit7独立于H；初始化零值fill调用参数不等于已独立证明memset语义或R+0x128的null写入。既有screen=true供参fixture继续只验证条件分支，不代表selected host默认。原八函数/71固定断言/三项data pin及17负例PASS不扩大payload资格；完整亮眼输入仍缺。8068独立点shader与曲线进展见 [canonical记录](pixcake-face-highlight-port.md)。

### 供参ROI几何API与舍入顺序

新增 [bright_eye_geometry.h](../../src-tauri/pm-halide-worker/halide/generator/graph/bright_eye_geometry.h) 仅暴露 `ROI{x,y,width,height}`、`Point2`、`PreparedQuad{positions,local_uv,full_uv}` 和 `prepare_nearest_even(ROI,int32_t width,int32_t height)`；唯一consumer是 [host合同](../../src-tauri/pm-halide-worker/halide/tests/bright_eye_geometry_contract.cpp)。这是供参CPU几何准备，不是像素引擎；不生成原ROI、106点替代、模型/grid、warp/crop或GPU输入。

原 `0x143d32782..0x143d32843` 先ADDPS将x+w/y+h舍入为F32，再CVTDQ2PS将正I32尺寸转F32，使用原ones常量DIVPS求倒数，最后MULPS乘角点。四点顺序及独立UV为：

| index | positions（像素坐标） | local_uv（M） | full_uv（ap） |
| --- | --- | --- | --- |
| 0 | (x,y+h) | (0,1) | (x·invW,(y+h)·invH) |
| 1 | (x+w,y+h) | (1,1) | ((x+w)·invW,(y+h)·invH) |
| 2 | (x,y) | (0,0) | (x·invW,y·invH) |
| 3 | (x+w,y) | (1,0) | ((x+w)·invW,y·invH) |

每步各自F32舍入，不分配加法、不直接角点除尺寸，不flip/clamp。`t/M/ap` 绑定分别接受紧密排列的四个2D float pair，normalized=false、stride0；triangle strip mode5/first0/count4。API没有z坐标；vec3位置声明接收两分量时的GL默认z=0只属GL上下文。**full_uv不是shader source UV**：source坐标g经MVP/gl_Position生成，组件不执行MVP、光栅插值或GL。

支持域为finite x/y/w/h、w/h严格>5（原caller gate，不是UI范围）、正signed-I32尺寸、finite角点及UV；negative/off-frame坐标原样保留。非有限/角点overflow拒绝；原零尺寸fallback在所选profile之外。要求IEEE binary32、无excess evaluation、SSE2、fenv与MXCSR均RNE、FTZ/DAZ关闭；fast-math拒编，使用 `-ffp-contract=off -fno-fast-math -frounding-math`。原Windows运行FP状态仍未观察。

GCC strict、GCC native/NDEBUG、Clang/NDEBUG、Clang ASan+UBSan四profile各 **241,344个F32 lane逐bitPASS**；含56 boundary quads、2 arithmetic witnesses、1 strict gate boundary及9,997 finite seeded quads。10,000个seed候选另3个source-oracle overflow明确拒绝。独立packed-SSE oracle保留原shuffle/store；literal power-of-two几何、signed zero/subnormal、越界UV、2^24+1/I32MAX尺寸均覆盖。固定反例：x=.1f,w=6.1f,W=7的右UV源bits `3f62be2c`，分配加法为`3f62be2d`；x=3,W=7倒数乘为`3edb6db8`，直接除为`3edb6db7`。9个不兼容FP mode拒绝并恢复状态，NDEBUG下检查仍有效。

Task50历史fresh CMake仅build/CTest新 `pm_bright_eye_geometry_contract` **1项PASS**；当时直接解析生成注册文件得 **历史34 registered＝33 inherited＋新host1**，当时旧33未重跑，不是fresh34矩阵、34功能或新增UI控件。Task47的33＝30＋export3、Task45的30与Task43的29均保留为历史快照。readable CMake完整旧prefix SHA `912abd95017457034bed532f460a8fc73079ba05cfb4c64d0263be0c133555af` 保持，只追加395 bytes；Task50历史SHA `a330d541bddc1b296a6e803c4e3241ad8d4f952e6d38550031b59b5296d4b8f3`。header SHA `a487d1720e61f5d4860d90886501d6cb1b6a11baf238a981ada4671cceca562b`；test SHA `a446e5ccc92ae6c5ca29c55f0d217f88f752744d7b250e780d9f37d5f9e23737`。

源证据回放3个完整函数/3个短gate共3,061 bytes；固定manifest含46文件、368项preservation及4项tamper拒绝。几何算法/源码/测试数据PASS保留；旧FixedSize strict **77/78 FAIL** 与fresh manifest `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92` 均未改。新CMake追加不触发旧snapshot重验；本轮文档不运行CTest或旧writer verifier。正式 `bright_eye.h` SHA `f7fe46870e7620773fb3fcfad2ce62774b508f55b0f0e41e51771385d28695ac` 不变；无production graph/AOT/ABI、29控件、公开资产、398分类或旧包变化。真实grid/ROI/纹理、生产方向与原照片效果仍未认证。

[continuation-48-50父级接收](../../newnewbuild/evidence/next-original-beauty/continuation-48-50/REPORT.md) 已实际通过 `PASS_SUPPLIED_BRIGHTEYE_GEOMETRY_WITH_OPAQUE_SCALAR_AND_IMAGE_INPUT_FRONTIERS`：新host合同及原静态输入指令分别重放，61份AOT输入、82份发布文件、170份历史眼白证据与4份v45包保持。固定child几何报告中“历史55注册仍未闭合”一句为旧描述，父级不采用；55静态注册此前已闭合，运行时输入和照片资格仍未证明。原child报告及seal不改，不重发已被本轮授权文档/CMake增量取代的历史整页hash保全结果。

## Task51供参CPU投影与Task52额外资源writer

[投影报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-projection-component/REPORT.md) 与 [verification.json](../../newnewbuild/evidence/next-original-beauty/bright-eye-projection-component/verification.json) 记录CPU矩阵组件PASS，父级已独立运行该verifier PASS。[bright_eye_projection.h](../../src-tauri/pm-halide-worker/halide/generator/graph/bright_eye_projection.h) 的 `orthographic_nearest_even(int32_t W,int32_t H)` 返回原列主序F32矩阵 `[2/Wf,+0,+0,+0, +0,2/Hf,+0,+0, +0,+0,-1,+0, -1,-1,-0,+1]`。正I32尺寸先分别窄化成F32再做F32除法；index14为负零，不能直接用F64尺寸除法替代。

支持域仅正I32尺寸、IEEE binary32/SSE2、fenv与MXCSR均nearest-even、FTZ/DAZ关闭及strict无收缩编译；原Windows FP状态未知。四个GCC/Clang含native与ASan+UBSan profile各192,960个lane逐bit一致，独立packed-SSE oracle覆盖10,000随机对、2,050小尺寸对、边界与窄化见证；每profile另有9项FP拒绝、6项非法尺寸拒绝。固定验收回放3,787 instruction bytes、95文件及5项tamper controls PASS。

Task51历史 **35 registered＝34 inherited＋新projection host1**；仅新 `pm_bright_eye_projection_contract` 一项fresh CTest PASS，旧34未重跑。Task50的34、Task47的33与Task45的30均为历史快照，UI仍29控件。header SHA `aabc035ce90d14e80656b19adc7ff5d2d916d73b1ae9086803315cb48a0e901c`；test SHA `6f7edd2b14c8acff648ba759d8e14f96883b88928fef9dd8f392d6532ae72cce`；Task51历史readable CMake SHA `70d556ac62a96223a8aca746639277fb55954e8784398b3a8cef8ad73a18af93`；accepted manifest SHA `f9941bac25e2d96f46bde1e5f5ee88979946a002c79f42c45427943fe5e67187`。旧geometry header/test保持不变。该API仅实现CPU矩阵setup，不执行GPU g、光栅插值或原ROI producer；旧manifest按冻结prefix保留，不在后续追加注册的CMake上重发旧整体验证。

[Task52 writer报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-extra-writers/REPORT.md) 为 **PARTIAL**：`0x140c0d22d` 将0x70-byte P安装到S+0x61f0；`0x141f11f10(P,1)` 写vptr `0x148cb1b90`；`0x141f124ec` 把generic texture helper `0x140c09d60` 的返回值存P+0x50。allocation可置P+0x61=1，但共同出口清P+0x62=0，不能据此证明payload已填充。S+0x6027的enable writer现已静态闭合（见下节），Task52当时P+0x62 writer未知；现由 [Task55](#task54-selected-uniforms-and-task55-readiness) 静态Boolean写入/清零闭合，仍不证明payload已填充或有效。

Task52当时population边界停在opaque `0x141f12960(P,originalHostArg2,originalHostArg3,0)` 及resize `0x141f126f0`；Task55仅补充下节白名单状态指令/目标来源，不解释opaque输入/helper或source/model layout。8个有界窗口/6,095 bytes、37 instruction checks、5 calls与13 tamper PASS，`source_created=0`；未认证PNG、row方向、sampler或actual frame。55号静态注册继续CLOSED，早期报告的unknown文字已过时。

[composition报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-geometry-projection-composition-5090/REPORT.md)（[JSON](../../newnewbuild/evidence/next-original-beauty/bright-eye-geometry-projection-composition-5090/REPORT.json)）现为 **PASS_FINITE_COORDINATE_COMPOSITION_RTX5090_615**，accepted `attempt-20261106T083205097297Z`。实际helper＋原142-byte vertex的15组供参ROI（7 discovery＋8 fresh）、30份RGBA32F诊断capture共682,272 components，最大绝对误差2.384185791015625e−7≤原2e−6；119,198个outside pixel-pass全部精确零。15项actual-helper packing与30项tamper拒绝通过；父级独立pure `verify --attempt` PASS，无GPU/context重跑，92文件receipt seal写入关闭后固定。

原4080冻结attempt缺Qt6OpenGL编译module失败；qt6 variant编译成功但在所有capture前被5090 device guard拒绝，0张图，两次失败及旧plan保留。显式5090 variant的plan SHA `6bc0a47bc2677767ac2a518d15ec422b52ae242d5f5336bdcf2480b7944aec5c` 在首次capture前固定，45份预测与原preregistered plan `d468a1cbc476662932d70c330f6339adce209276829b9b31653d2d0fa041367b` 全部逐byte相同；新目录仅适配installed Qt6OpenGL module与device guard。资格仅实际RTX5090/615，不扩展到4080、Windows、source color、byte-chain或photo parity；不推导GPU插值平面规则，不修复Sharpness失败。composition新增 **0** 注册，历史35来自Task51 projection host1。[continuation-51-52父级汇总](../../newnewbuild/evidence/next-original-beauty/continuation-51-52/REPORT.md) 已实际通过 `PASS_HOST_PROJECTION_AND_FINITE_VERTEX_COMPOSITION_WITH_EXTRA_PAYLOAD_FRONTIER`；35项注册中只新增host1，原ROI、extra载荷与原Windows资格仍未闭合。

61/82/170/4保护集合、旧strict77/78 FAIL、fresh FixedSize `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92` 与398分类保持。fullSharpness仍32/36、5,864 byte/max3 FAIL、8 subnormal unknown；main scalar writer/worker及实际ROI/extra producer仍未知。194/pose/NN layout/production semantic parsing/SkinDB/HairGloss等既有停止边界不变。

## Task53供参控制与Task52宿主enable

[Task53完整报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-controls-component/REPORT.md) 与 [Task52 enable报告的最终结果](../../newnewbuild/evidence/next-original-beauty/bright-eye-extra-enable/REPORT.md#bounded-result--source-exploration-stopped) 均已由父级独立运行各自新verifier **PASS**。enable报告开头IN PROGRESS是历史checkpoint，已由最终PASS取代。此次有实际新 [88行公共头文件](../../src-tauri/pm-halide-worker/halide/generator/graph/bright_eye_controls.h)、[host测试](../../src-tauri/pm-halide-worker/halide/tests/bright_eye_controls_contract.cpp) 及一次readable CMake追加；并非renderer或原输入恢复。[父级continuation-53汇总](../../newnewbuild/evidence/next-original-beauty/continuation-53/REPORT.md) 已实际通过 `PASS_SELECTED_BRIGHTEYE_CONTROLS_WITH_STATIC_ENABLE_AND_PAYLOAD_FRONTIER`。111份固定accepted产物、原指令及数值结果重验通过；已授权的本文/README修改单列历史与当前SHA，不刷新旧input manifest或重发历史整页hash保全结论。

### 八个供参控制与左右父alpha

`build_selected_degrees_nearest_even(const OptionalDegrees &face,const OptionalDegrees &global)` 使用两个8项optional数组，flags8034..8041对应lanes0..7，按存在性取person→global→ControlContent default；显式±0存在，不回退。效果fallback bits严格为 `[3f800000,3f4ccccc,3f800000,3f4ccccc,3f800000,3f4ccccc,3f4ccccc,3f4ccccc]`，其中 `3f4ccccc` 是约 **.799999952**，不是float `.8`。初始DefaultDegreeList八个零均被覆盖，不作fallback；UI子项 `.8/.8/.4` 是独立层。

0..1内保留原SUBSS、DIVSS、MULSS、ADDSS各F32阶段；区间内−0成为+0，有限区间外值保留bits。四类demographic系数全1，有限multiply-by-1与zero-skip等价，无需年龄/性别生成；不添加clamp或用户归一化。

`selected_parent_alphas_nearest_even(const Degrees &,FactorMetadata{left_backlight,right_backlight,blur},ParentAlphas shelter,bool extra_mask_enabled,bool force_use_shelter)` 返回左右alpha，仅读degree indices0/4，六个child值独立。**来源校正：左侧map是keys1、3，右侧2、3，不是generic key0。** parser `0x145757133/2e5` 实写key1/2；generic key0位于另一张cell+0x1a0 map。key1/2/3分别读原scalar+0x167c/+0x1680/+0x1684；这些offset仅标识原数据读取，不是公开face布局或模型producer。

选定左右backlight factor各1、shared blur factor为float32(.7)；map顺序先各侧backlight后blur，仅metadata<1才先算factor×metadata，再以alpha乘已舍入factor。**blur==1完全绕过.7**，无opacity .75。仅 `!extra_mask_enabled || force_use_shelter` 消费遮挡scalar，否则不读取或校验shelter。所消费输入与各乘积必须有限，非有限/overflow拒绝属于本组件profile，不是原UI政策。要求IEEE binary32/SSE2、fenv与MXCSR RNE、FTZ/DAZ关闭、strict无收缩；原Windows FP状态未知。

GCC strict/native、Clang、Clang ASan+UBSan四最终profile各 **606,848 control lanes＋68,124 parent lanes逐bit零差异**，2,562 overflow拒绝、全部2,601项拒绝。覆盖全部256×256存在mask、10,000随机control、metadata门限/符号零/subnormal、四种shelter组合与FP状态恢复。原指令回放15,620 bytes/34 positive assertions；所选完整`.pdata`函数及对齐leaf/prefix窗口有界保留，非原程序执行。选定config SHA `25afa185c6c1f60283c9a5136fd23a45d0567542e66bbcc26d2c84383d457510`，4项固定tamper拒绝通过。最初算术已PASS但GCC/Clang随机fixture因函数实参求值顺序产生不同receipt cases；旧attempt保留，最终冻结前显式排列随机draw顺序，无算法拟合或容差修改。

Task53历史 **36 registered＝35 inherited＋新controls host1**；仅新 `pm_bright_eye_controls_contract` fresh CTest **1/1 PASS**，旧35未重跑，不是fresh36矩阵、36功能或新增UI。历史projection35、geometry34、export33等保持；composition仍新增0。header SHA `3a9fae8d279f1f100b14c34afc301a509b7892eb32881b18c12ea6c5d0b78397`；test SHA `a732a6e2edbb24757f96703af0c1e2a2ebeeae080e4f0d3fb39e89d14b1b2d23`；readable CMake SHA `1d148bc3f07693246f9e99bbe6d4fcff1786453c54e72fbdc39f5c4c15a0233f`，完整旧prefix SHA `70d556ac62a96223a8aca746639277fb55954e8784398b3a8cef8ad73a18af93`；accepted manifest SHA `20084862dd860eb449592053deedc8e5a011ddd5aca6e75543c5e8b00f687441`。

### 宿主enable字节静态闭合与载荷边界

worker **`0x140b9fe9a` 写S+0x6027**，来源是HOSTOPTION整数key20所存byte，不做bool归一化；missing key路径默认插入byte0。定义holder D、U=*(D+0x90)、U+0x10=D、S=*(D+8)，原constructor、具体vptr及attachment把同一对象链闭合，非offset巧合。generic setter `0x140b9f640(U,key)` 在 `0x140b9f6f8` 给entry+0x20写**literal1**，key不是Boolean参数。selected caller `0x143eff9e0` 在整数C+0x29c为6..19（含端点）或21时传key20；这些值的语义名、上游字段writer与用户switch来源未知。

setter→后续update flag→getter==1仅是需要的调用顺序，未观察实际调度/instance/state，不是完整enable路径或用户偏好。8个窗口/5,633 bytes、59固定指令、8 direct calls、15负例和6旧receipt均PASS，`source_created=0`，无新公开code/API。getter之外仍需P+0x61/+0x62==1：allocation P+0x61=1与P+0x62清0须分开；**Task52历史P+0x62 writer UNKNOWN已由下节Task55静态Boolean写入/清零闭合**，但opaque输入/helper语义与真实路径可行性仍未知，不证明filled payload。不推导PNG身份、semantic mask、row/filter/frame。

controls render使用的cell+0x288 ExtraMaskEnabled与此host S+0x6027是两个不同flag。当前config使前者true、ForceUseShelter缺项新建false可静态跳过遮挡相乘，但实际source producer、runtime state与整生命周期未证，不能用host writer证明它们。

61/82/170/4保护集合、旧strict77/78 FAIL、fresh FixedSize `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92`、398分类、29 UI控件与原source-manifest的28项HEAD SHA叶及公开源资产保持。既有5090 composition只认证finite坐标，不认证colour/byte chain；GPU Sharpness仍32/36、5,864 byte/max3 FAIL及8 subnormal未知。main scalar writer/worker delivery、原per-face/global输入、左右metadata/遮挡producer、实际ROI/grid、extra payload及Windows照片均未闭合，BrightEye与master goal仍未完成。194/pose/NN layout/production semantic parsing/SkinDB/SkinUnify/HairGloss停止边界不改；本轮不运行历史writer/CTest。

## Task54 selected uniforms and Task55 readiness

batch73–78历史 **51 registered＝47 inherited＋input-LUT host1＋histogram三后端3**，仅新增4项fresh CTest单次调用全部PASS，旧47未重建、执行或列举，无fresh51矩阵或51功能；[Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) 集中记录五路准备和依赖P全部完成后的6来源gate、17数值任务与36组/37变体负例整批PASS，无数值bugfix轮，4文件统一promote/CMake一次append。供参图像整链三后端各24,000,000 byte零差异；局部CV8UC1与format1 byte blur条件闭合，bit0更正为外部R9=-1，两份mask保持独立，原producer/ROI、native step/continuity、Windows/GL采样与照片仍未认证。完整mask/production/full-beauty false，BrightEye旧结果未重跑。以下是Task72历史47与reader修复，不刷新旧收据：[Whole batch69-71 acceptance](pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 集中记录整批17项private PASS、6文件一起promote/CMake一次append、公共5项PASS后的CTest4.4彩色summary reader故障与修复、ENTIRE original17＋public5 records只读重验和4项reader负例PASS；无numeric/CTest重跑或fit/tolerance变化。最新工作流为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收。Task67历史42＝41＋factor1及[batch65–67历史](pixcake-face-highlight-port.md#parallel-batch65-67)、Task64历史41、Task60历史40与以下Task54/55的37/CMake SHA保持历史；whole-mask/production仍false，无UI/AOT/adapter或feature状态升级，不重发旧child preservation为current PASS。

[Task54完整报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-uniforms-component/REPORT.md) 与实际 [41行公共头文件](../../src-tauri/pm-halide-worker/halide/generator/graph/bright_eye_uniforms.h) 已由父级独立只读审阅、pure verifier在文档同步前历史PASS。child `public-source-before.json` 的220项含assets/pixcake/README.md与source-manifest.json；当时授权同步仅改变这两份历史文档身份。不同步旧pin、不运行或修改child旧清单/verify/收据，不将同步后冻结检查称current PASS。[父级continuation-54-55](../../newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md) 已PASS：单列old/current文档SHA，并独立重新核对实际算法/测试/CMake/数值日志、原字节和61/82/170/4；未重发旧whole-snapshot验收。`prepare_selected_uniforms_nearest_even(Degrees,ParentAlphas,int32_t width,int32_t height)` 返回左右两个 `ScalarUniforms`：每眼8个具名F32 pupil字段＋`normalizedSharpStep[2]`，共10 scalar slots；每case双眼20 bit lanes。parents由调用者预先解析，raw degrees0/4不读取、不验证，不增加父子相乘或UI clamp。

| 字段 | 原uniform | 选定F32供参映射 |
| --- | --- | --- |
| alpha | E | 已解析parent直接复制 |
| white | ad | 左degree1 / 右degree5 |
| other | P | 左degree2 / 右degree6 |
| sharp_alpha | L | other × SharpFactor .660000026 |
| highlight | V | 左degree3 / 右degree7 × Factor1.78999996 |
| sat | K | PupilSaturation .50999999 |
| sharp_threshold | a | INT13→F32，再除F32(255) |
| sharp_factor | o | INT211→F32，再乘原F32(.01)，count bits `40070a3d` |
| normalizedSharpStep[0/1] | i / I | F32(8) / F32(output width/height) |

字段含义与既有 `PupilUniforms` 一致；`sharp_factor` 是sharp count，不是用于L的原config SharpFactor .66。上传归一化尺寸明确来自 **renderer R+200/+204**，另一路orthographic用 **R+208/+20c**；选定setter把两组都复制，不将不同读取源合并。只接受正signed-I32尺寸、finite被消费scalar及已舍入乘积；IEEE binary32/SSE2、fenv与MXCSR RNE、FTZ/DAZ off、strict无收缩。有限负值/超UI范围值不clamp，alpha≤0仍仅属local helper域，不宣称原render调用资格。原Windows FP未知；不生成draw eligibility、metadata、ROI/grid、texture或source callbacks。

四个GCC/Clang（含native/NDEBUG、ASan+UBSan）profile各10,208 accepted cases、204,160 bit lanes全部精确零差异；各139 overflow、178 total invalid拒绝。原source为14,592 instruction bytes/11 windows、25 data pins、137 positive assertions；151 accepted files与4 tamper PASS。新host CTest仅 **1/1 PASS**；Task54历史 **37 registered＝36 inherited＋新uniform host1**，旧36 **NOT RERUN**，无fresh37矩阵或37 features，UI仍29。历史controls36、projection35及其acceptance保留；composition新增0。

header SHA `02b4504723f8f3c9e9cae12a372ad9a9835ac38e7ee272efab5926044d0c91b5`；test SHA `50d0bde8bde014a39e48c468570801dd52b2fde18a76982615144b556e79e353`；accepted manifest `d823a7cf5b7d5e97288c5c9cae4a50fc90f41c0314f03b2bb252bf14e869c956`。readable CMake完整7,130-byte旧prefix SHA `1d148bc3f07693246f9e99bbe6d4fcff1786453c54e72fbdc39f5c4c15a0233f` 不变，只追加393 bytes，Task54历史SHA `bffaac9515f63e00ad2cb3a744ebfff5ef1f64950d11cc53e9d88fe52b391663`。旧36 snapshot不重发为历史37或历史51验收；历史CMake11,180B身份与10,174B历史prefix＋1,006B一次append见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)。

### Actual supplied composition

实际私有目录在 **newbuild**，见 [postrun报告](../../newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.md) / [JSON](../../newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.json)：**CPU/CUDA/OpenCL实际执行及父级pure verification均PASS**。调用actual public controls→parent helper→新uniform helper→既有Halide `highlight_weight/pupil_before_sat/pupil_finish`，输入仅供参sampled colors/masks。32 control profiles×1024 tuples×2 eyes×2 screen variants，每backend131,072 RGBA：98,304 positive-parent是selected original called-compatible，32,768 zero-parent仅helper/no-effect（原render跳过），negative-parent为0。

每backend393,216 RGB比较沿用原absolute **5e−5**；最大CPU `3.2793075677162165e−7`、CUDA `3.083901836120617e−7`、OpenCL `2.5346170873241647e−7`。各1,310,720 uniform bits与131,072 source第四alpha bits全部EXACT；另640 host golden uniform checks、reverse-profile/no-state-bleed及2 FP拒绝测试已执行。CUDA physical1、OpenCL device1实际RTX4080SUPER/615；graph F32 StrictFloat，无F64/U8或byte-chain资格。normalized sharp steps **仅exposed/uploaded/bit-checked**，供参neighbor算术不用它们采样，不转换成raw pixel半径。

131,072 independent double-reference goldens在backend前冻结，父级source PASS gate与header匹配后才执行compiled harness；三个backend首次执行均PASS。45份postrun sealed files与实际receipt独立于原 `e2102ae5e597faa3a35f62cb5b154815ada088bdd441bd19353ce34853c50439` freeze；初始NOTRUN报告及checkpoint保留为历史。最初reference-only selfcheck错误预期211×F32(.01)与literal2.11f不同，修正assert为同bits `40070a3d`；旧source/binary/error保留，**没有backend数值失败或放宽阈值**。不移动newbuild目录或改写旧pins。没有actual curve LUT/source assets、mask NN或image sampling、ROI/grid/extra producer、Windows/photos资格。

### Extra readiness static write closure

[Task55报告](../../newnewbuild/evidence/next-original-beauty/bright-eye-extra-readiness/REPORT.md) 当前为 **静态Boolean-state writer/reset PASS**，31 fixed byte checks与18 tamper拒绝，不是actual payload资格。worker `0x141f12f3b` 的 `88 46 62` 实际写 **P+0x62=EDI&1**；entry RCX=P→RSI→`rbp+0x288` spill→临时RSI复用→restore的目标来源已证。条件local路径 `0x141f12ac0` 写literal DIL=1，另一local status为0；11 direct edges、474 abstract states仅得到entryP+0x62/low-bit0或1。opaque predicates/helpers的真实路径可行性 **NOT PROVEN**，不称为successful payload。

entry P+0x61!=1或opaque R8 signed test≤0直接return0、**NO STORE**；已有非零P+0x62直接return1、**NO STORE**，不能把return1当fresh fill。reset `0x141f126e0` 恰5B `c6416200c3` 清P+0x62并ret，无.pdata，不伪造bounds。保留两body共1,611 bytes/348 update instructions、6旧receipt PASS，`source_created=0`。旧Task52/enable报告的writer UNKNOWN属不可改的历史，由此窄静态结论取代；**payload identity/validity、real frame、producer inputs与actual runtime P+0x62=1仍UNKNOWN**。

host S+0x6027/key20 enable、cell+0x288 config bool与P+0x62 readiness是三个不同state。此次仅解释普通状态转移；opaque输入operands已redact，不恢复model/NN layout/194/pose。61 production/82 published/170 history/4 v45、398分类及原asset28 HEAD SHA leaves不变；旧strict77/78 FAIL、fresh FixedSize `34b8ca556ff2d5183bd6315f27bf081c2f708128fc1842fa3362a3c38c71eb92` 保持。GPU Sharpness仍32/36、5,864 byte/max3 FAIL、8 subnormal unknown；Task42 opaque service virtual+B8及+20/+38 writer仍未知，不称worker-linked。BrightEye生产及master goal仍未完成；[Task54/55历史父级汇总](../../newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md) 已实际通过selected uniforms、供参composition和静态Boolean状态验收，保留opaque payload边界。本轮文档不运行CTest、旧writer verifier或新RE。

## 正式源码与可重复合同

`src-tauri/pm-halide-worker/halide/generator/graph/bright_eye.h` 现包含WithPupil两分支的原算术、明确的linear/clamp采样、三张曲线与饱和度atlas采样、alpha保持、原15位灰度、8连通重建step及有符号残差阈值。重建调用者负责双缓冲/收敛及调度，blur复用已有 `hlfreq::triangular_lowpass`。入口检查正尺寸、三张零起点256byte曲线和512×512×3 atlas。该模块不加载文件、不推断ROI/网格、没有第二运行时；原曲线/atlas/模型/配置/密钥继续留在build，调用者负责提供字节及正确host/device上传状态。

正式 `tests/bright_eye_contract.cpp` 不依赖私有资产：独立标量图像参考覆盖原门限、两种screen分支、分数锐化偏移、所有子项开关、零强度/非目标/alpha精确、负/零extra；最宽路径优先队列独立验证8连通重建，而非再写一份相同Jacobi循环。另覆盖131072个灰度/有符号残差byte值以及非法尺寸、曲线形状/起点、atlas形状拒绝。CMake注册CPU合同，CUDA配置额外注册真实CUDA合同；构建来源边界检查禁止在graph中引入调度或运行时。

从仓库根目录复现（Halide路径按本机SDK配置）：

```sh
cmake -S src-tauri/pm-halide-worker/halide -B build/bright-eye-source-contract -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPM_HALIDE_BACKEND=cuda \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/bright-eye-source-contract --target pm_bright_eye_contract
ctest --test-dir build/bright-eye-source-contract -R '^pm_bright_eye' --output-on-failure
```

正式源码也已替换原临时合同内的算法，重新对原GLSL及实际原内核golden运行：plain143360RGBA、extra每后端524288RGBA（共享实际GLextra采样）通过；8连通96组25464byte和灰度208组71472byte在CPU/CUDA各逐byte相等。这些原素材回归留在忽略目录 `tracked-*.log`。新独立构建目录的9项图模块合同通过，包含新增亮眼CPU/CUDA两项，未重建/签发产品AOT worker；不能把这9项写成完整worker/Qt验收。

## 仍未闭合

- 原眼部素材与瞳孔material经过原EyeMaterialInfo网格/ROI渲染，现有106语义mask不能直接宣称等价。原网格输入、extra资源生产者及真实方向仍缺；消费端投影另已核对，未恢复被拒绝的194点路径。
- 高光原ROI来源及普通resize的原进程MXCSR仍未核实；RGBA→灰度、普通resize/灰度整2倍缩小数值核、8连通重建和byte blur已验证，不能把尚未知的ROI输入用亮度阈值猜替。
- 原8个左右眼control的完整宿主父项、extra资源内容/方向及采样精度、原对象运行时改写，以及整个Windows产品动态对照仍未认证；55号shader静态注册绑定已闭合。

原字节/素材与原程序golden继续留在忽略build中，已验证原算法和合成合同则已正式入库；不把产品旧 `eyeBright` 公式改名为原版。本页是可复核进展记录，原亮眼生产替换保持未完成。
