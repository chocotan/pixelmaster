# 原WithPupil亮眼输入与图像合同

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

构造 `0x143d2ad30` 明确把cell+490..+4ac设为0..7。配置8条ParamFlag8034..8041和ControlIndex0..7与该顺序一致。render `0x143d31d90` 经真实degree向量构建器 `0x14575c390`，左眼读取0..3、右眼读取4..7；父项还经过原年龄/性别/遮挡系数路径，尚未把这些参数全等价映射到项目单滑杆。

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
