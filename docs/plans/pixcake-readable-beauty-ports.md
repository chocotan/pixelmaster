# 其它美颜的原算法移植

用户要求其他美颜也直接移植原算法。已确认原可读shader、原配置选中素材与输入契约的部分按同一标准进入Halide；不能把现有自研公式重命名为原版，也不能把独立shader组件等同于整功能。

## 当前交付与输入证据

| 效果 | 原算法证据 | 当前状态 |
|---|---|---|
| 肤色美白 | `SkinAdjustV2.frag::SKIN_WHITEN`、`SkinAdjust/effect.json::WhitenPath`与原512RGB atlas | v34生产接入，CPU/CUDA各3项独立LUT/HDR合同及9项现有合同、真实RAW/Qt/导出通过；独立版本已打开 |
| 皮肤红润 | 同shader的`SKIN_RUDDY`紧随美白、`RuddyPath= ruddy_new.png`，原512RGB atlas | v35生产接入，CPU/CUDA独立参考、顺序、HDR与实际RAW通过；旧线性红色增量公式删除 |
| 牙齿美白 | 原`WhitenTeethV3.frag`、原Bright/Whiten两张LUT、`UseGrayFuse=false`、`SoftLightAlpha=0` | 已替换产品旧去饱和/增白公式，添加默认70的祛黄/明度子项；显式使用项目牙齿语义蒙版和强度适配；v36 CPU/CUDA独立参考、真实RAW+27控件、6项Qt回归及独立包解包运行通过；原host dispatch/109/110绑定及ROI仍未认证 |
| 肤色冷暖/色调 | 原 `SKIN_TEMP` / `SKIN_TINT`、配置选中的cold/warm/TintGreen/TintMagenta四张512RGB LUT | v44实际参数、C ABI、Qt/GPUI两控件接入；原GLSL浮点分支与Halide、CPU/CUDA/OpenCL实际worker9套/新6项及真实RAW15支持区通过，默认0旧v43全字节兼容；signed方向与现有skin mask为明确目标适配，原host上传/正负选择未认证。完整包/600秒资格见新交付记录 |
| 眼白净化/祛红血丝 | 原EyeWhiten material最终派发到三段字节RGB循环；100005/100004路由及16个函数/13条边/3个vtable绑定已核对 | 新供参算术自检262,144组通过，确证两次mask混合间byte截断、后续有序float加法与舍入/裁剪及4通道alpha保留；不是原运行时golden。目标平面/mask/degree表达式/ROI/MXCSR和完整最终合成仍缺，未替换eyeBright/eyeRed。证据 `build/evidence/next-original-beauty/eye-whiten/pixel-operator/REPORT.md` |
| 卧蚕 SilkWorm | 精确原工厂/Program0x3e注册、ChannelType1→G/2→B、原1.14/1.29直接上传、原可读与压缩GLSL | 新 `graph/silkworm.h` 与独立三后端合同完成；每后端589,824RGBA、256通道组合与原GL对照通过。左右181×91mask已解码，真实13顶点/26三角形网格消费契约已找到；原模板/face输入、下缘尾段和宿主状态仍缺，不新增生产控件。见 `pixcake-silkworm-port.md` |
| 皮肤清晰度 8070 | 精确SharpnessSkin构造、Program0x88/0x22、Count468→4.68、Threshold/255及Radius步长；原红mask unsharp与9点SimpleGauss | 新 `graph/skin_sharpness.h` 三后端各22,528值、原GL数值对照通过；硬件采样与理想插值不相等单独保留，不能冒充全图输入等价。原mask/grid/UV/缩放状态仍缺，既有8069 skinTexture不改。见 `pixcake-skin-sharpness-port.md` |
| 亮眼 | 已核验7个明文shader、完整BrightEyeWithPupil配置与4张原素材；后续闭合原uniform/3张实际256曲线 | 原GLSL与Halide真实纹理143360RGBA对照通过；原15位灰度、高光8连通重建及byte三角模糊CPU/CUDA对照原纯内核golden逐字节一致；另已核对灰度2x缩小、55号extra shader注册及投影消费端；原核现已纳入正式 `graph/bright_eye.h` 与CPU/CUDA合同；原grid/ROI/extra来源与完整宿主仍缺，尚未替换`eyeBright`/`eyeRed` |

美白仍只声明原`SKIN_WHITEN`分支+原色表的移植；可选`SKIN_GREY`原运行时开关、完整原mask和整管线排序未认证。原程序Windows framebuffer逐字节差分未执行。

## 后续原核与实际输入边界

新增卧蚕与皮肤清晰度使用同一Halide，独立合同入口为 `halide/tests/readable/CMakeLists.txt`，完整源码/原shader SHA与复现命令见两份新计划。生产根CMake、AOT清单、协议/ABI与v44 worker均不改；没有第二像素引擎或未接线控件。原生与可读shader都实际渲染核对，但合成采样一致不能替代真实照片的区域定位。

此前“配置名不等于文件名”或“日志字符串没有LEA引用”的结果仅是有限搜索；本轮从精确名称比较和SSE字符串拷贝找到实际工厂，已闭合两项shader/标量绑定。眉形DeformPoints也已纠正为18个平铺标量，不能称作18组三元组或原人脸关键点编号。

错误链修复 `bb743cab` 的完整debug worker协议已补齐：49项协议合同、83项引擎库测试通过（另2项原忽略）；注入重启/PID变化、sidecar replay、SIGSTOP首因保留、缺失worker、显式重试和事务替换全部通过，恢复8.23ms低于原300ms。它不代表新增生产美颜功能。

## 眼白末端算子继续推进

此前只读到准备/ROI方法后，本轮补追实际尾跳转及material vtable，定位 `0x147f2e4e0` 的真实颜色消费方法，直接调用 `0x147f2bd20/0x147f2cd20/0x147f2e100`。第一段两次mask混合之间以向零截断保存byte，第二段按原float32顺序叠加delta再由CVTSS2SI裁剪，第三段在已warp输入上做供参残差/opacity混合并保留第四通道。不能把它们合并为一次浮点lerp。

独立供参C++/SSE自检262,144组通过，但测试明确指定nearest-even，不证明原宿主MXCSR。原目标平面/mask语义、程度表达式、采样、完整最终合成仍不闭合，原模型/分割生产者处保持停止。现有eyeRed是目标项目旧实现，不能因原flag叫祛红血丝就直接重绑。

## 新增肤色冷暖与色调

v44从原SkinAdjust配置精确取得四张颜色表，按原shader美白→红润→温度→色调顺序执行；每步严格mask×amount>0.001，最终仅一次回线性/HDR余量恢复。`skinTemperature`、`skinTint`范围−100..100，默认0；负值选择冷/绿，正值选择暖/品红，使用现有源空间皮肤mask。原host正负映射、纹理格式/上传和完整mask输入仍未认证，不能据此标记原产品整输入链等价。

原四LUT完整PNG/解码/字节回环通过，CPU/CUDA独立采样误差约3.6e-6，原GLSL用RGB32F保存byte/255值时与Halide误差不超过2.02e-6。RGB8硬件线性采样没有满足同一严格浮点阈值，失败保留而不隐去。两个新参数为0时，134组直接原生C ABI、新旧约7.41GB回读逐字节相等；真实RAW热导出中位数差约0.6%–2.1%，共享机器有界观察不作p95承诺。

新AOT33、参数17、render18，29控件和16296字节C ABI匹配；四原图编译时打包成两个512×512×6常量，实际六份常量逐字节核验，最大24设备缓冲及原内存/对象/native预算未增加。详见 `pixcake-skin-temperature-tint-port.md`。

## 红润与组合顺序

原红润atlas像素SHA为 `fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0`。沿用原Lut3D采样，在同一个规范化sRGB域内先执行美白，再执行红润；两个阶段各自按 `mask*amount > .001` 判断和混合，中间没有线性转换、量化或其它效果插入。

目标工程继续使用`skinRuddy`、slot161和已有0..100用户范围；这是本项目将用户强度映射到该原shader归一化alpha的接线，不伪称恢复了原版所有用户参数换算。蒙版使用v33已修复的源空间皮肤/五官保护，仍明确不是原模型等价证明。两项均为0时保留原线性中间值，要求与v34逐字节一致。只做美白且红润0时，显式sRGB阶段的浮点计算重排可能影响最后1个输出byte，按独立原shader/f16参考既定的1-byte容差检查，不宣称逐字节相同。HDR余量只在两项结束后恢复一次，原`faceBright`在后续阶段执行。

独立合同检查全部64³红润格点×3通道，最大误差8.742e-8；16691个颜色/掩码样本×23对强度，原GL坐标参考最大差1.967e-6；125882次精确no-op检查。顺序颠倒的反例差0.134117305，合同能够发现把两阶段顺序接反。该独立通过结果不替代后续实际CPU/CUDA worker和真实RAW验收。

v35 CPU早期worker已通过5项原色表/顺序/HDR/像素合同与9项现有人像合同。同一RAW2732×4096实际渲染红润100、美白50+红润50和双100通过区域检查：两项全0、源空间蒙版、背景和五官核心逐字节不变；红润0/美白100对照v34的44761088个通道值中4个相差1，最大1。完整诊断和首次严格相等断言失败记录保留，未改写旧图或隐瞒该量化差。

CPU实际前后图与机器记录：`build/runtime/pixcake-skin-color-after-v35-cpu/before-after.png`、`raw-validation.json`。

正式v35已签发：`build/backend-workers-v35/`、`build/authorities/halide-u1-v35/`，报告 `build/evidence/v35-native-skin-color/report.json`。33个生成器通过原有数值预算，8项canonical合同、CPU/CUDA各5项原肤色/顺序/HDR像素合同、9项现有人像合同和3项源图合同通过；全部23项tonecheck校验通过，来源集合精确39项。两个atlas在实际生成host stub中逐个匹配原资产的全部平面字节，外部ABI不变，设备缓冲上限仍24。OpenCL构建完成，当前runtime不可用，未标真机像素通过。

v34→v35的14组美白兼容帧中，CPU13组逐字节一致、1组256字节差1；CUDA14组逐字节一致。所有零效果帧严格一致，未发现超过1 byte的差异；新版内部预览/整图/分块/非零origin region全部逐字节一致。271份受保护v34产物和已有Qt进程未变。

CUDA同一RAW的2732×4096实测也通过：两项归零、原蒙版、背景与五官核心逐字节不变；该真实样本红润0时旧美白逐字节一致。原红润100、两项50及双100都有实际色表作用，记录和前后图位于 `build/runtime/pixcake-skin-color-after-v35-cuda/`。正式CUDA的Qt编辑/裁剪/预设/肤色保护/真实批导6/6 CTest通过。独立应用位于 `build/pixelmaster-qt-release-original-skin-color-v35/pixelmaster-qt/bin/pixelmaster-qt`，发布校验实际启动退出0、JPEG导出和PNG截图、原生库/ORT/worker来源与相对RPATH通过。源码提交 `8ff21375`，只包含已验证原算法/色表及来源记录，不含模型/密钥。实际桌面PID2079939使用v35 CUDA worker `5aef52beb7a00ff79dab8c0a1e345c6474eb1823eef988a93407c9c1186c2020`，已置于前台；独立试看工程设美白50/红润50，原窗口和用户工程保留。deb仍为本机Arch构造、未经Debian系统安装认证。

## 牙齿生产适配与亮眼的输入证据

牙齿原shader明确先 `mask.r*u_degree` 做Whiten LUT，再 `mask.g*u_degree` 做Bright LUT，alpha保持原值。独立CPU JIT 23040个RGB比较通过，最大误差9.254e-7。另一个明文 `ToothMaskCombine.frag` 明确将输入mask.g乘 `u_whiten/u_bright` 写到输出R/G；vertex用独立mask仿射矩阵。已读全部899个header核验明文shader、768份已恢复配置JSON和43份原包JavaScript，后者确认108/109/110范围0..100、子项默认70。但这些源码尚未证明combine输出实际连到consumer、原109/110如何进入两个uniform、108如何进入u_degree及原ROI。不能只按uniform名字将猜测写成原版完成。

目前产品接入的是原牙齿双LUT算法和原素材，输入明确采用本项目牙齿语义mask、`teethWhite`主项及新增的`teethDesaturation/teethBrightness`子项；主项归一化到degree，子项作为独立mask权重，缺省70。Qt/GPUI、项目/预设、协议、原生ABI与严格零效果/两子项独立合同同步。原宿主接线未证明的结论保留；详细范围与实际签发记录见 [原牙齿双LUT移植](pixcake-teeth-whiten-port.md)。

亮眼组件核对1024个CPU JIT输入与10个手算锐化样本，通过mask阈值、分数坐标偏移、alpha保持和不额外clamp等检查。后续原单眼调用及scalar uploader已闭合E/ad/P/L/V/K、实际SharpFactor/Threshold/Count及3张配置曲线；原GLSL与Halide图像对照143360个RGBA值最大2.71797e-5，透明度精确。原15位灰度208组71472byte、高光8连通重建96组25464byte、byte三角模糊96组1018656byte，Halide CPU/CUDA均与隔离运行的原数值内核输出逐字节一致；原4连通一组差异单列、不计为全部一致。后续单通道灰度2x缩小505图539437byte/后端精确；BaseOption五项、55号extra shader静态注册与原vertex人工ROI实际GL通过。extra算法用共享实际GL绿色采样值时CPU/CUDA各524288RGBA通过；理想extra采样的5e-5浮点合同仍失败，量化8bit最大差1byte，单独记录、不冒充严格通过。原配置仍包含完整左右眼/materialgrid/高光输入和宿主父项，不能用单滑杆猜测这些接线。后续原图像/灰度/8连通step/残差已移入正式 `generator/graph/bright_eye.h`，合成标量与最宽路径参考、原GL/原内核golden重新对正式源码验证通过，CMake已注册CPU/CUDA合同。模块不加载私有资产，生产 `eyeBright` 仍待输入接线。详细新证据与剩余边界见 [原亮眼输入与图像合同](pixcake-bright-eye-bindings.md)。

上述独立代码、来源摘要、合同与有界搜索记录位于忽略的：

- `build/runtime/pixcake-ruddy-readable-port/`
- `build/runtime/pixcake-teeth-readable-port/`与`binding-audit/`
- `build/runtime/pixcake-eye-readable-port/`

未通过重新委派绕过此前原194点、中性灰、backend layout和生产分割恢复的自动审查拒绝；后来HairGloss原工厂绑定恢复也被拒绝并保持停止。本轮两项从各自新的精确工厂入口推进，没有恢复这些停止分支；原模板/模型/元数据仅保留消费接口。全量原版美颜仍未完成，状态详见 `pixcake-full-beauty-port.md`。
