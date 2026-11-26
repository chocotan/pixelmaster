# PixCake 完整美颜移植清单

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

8068历史资格见 [Whole batch85-88 supplied control and canvas GL chain](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain)：四路开发全部闭合后首轮17项统一PASS，无失败、阻塞或新修复轮。选定callback输入和原画布投影复用现有helper，24供参实际GL及三后端直接比较通过；fetch宿主初始化仍PARTIAL。nonfetch/metadata/坐标明确供参，原Web/current/events、真实输入/ROI/geometry/mask、Windows状态和照片位置仍未认证。51注册不变，本批公共源码/CMake/注册/CTest均0，旧51未重建/运行/列举；历史注册批次47＋4/fresh4与全部旧SHA/收据保持，whole-mask/production/full-beauty仍false。详细计数集中见canonical和manifest。

## 目标与口径

目标是把 `pixcake_2.zip` 中美颜相关的真实算法逐项接入 PixelMaster 现有 GPUI、Halide 像素引擎和 AI runtime，而不是把现有自研近似重命名为 PixCake。背景替换、会员、挑图、衣物和宠物等非人像美颜功能单独记录，不用它们混淆美颜完成数。

分析对象仍是 SHA-256 `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84` 的 `pix-worker.exe`。参数证据为 `build/tmp/pixcake-defaultBeautifyParams.json`，版本说明为 `build/tmp/pixcake-version-guide-config.json`；这些大文件和分析导出继续留在未提交的 build 目录。

## 当前纠正：原生配置已恢复

新解出的768份效果配置及调用链证明：`PortraitureCPU` 对应 `FacePortraiture/BodyPortraiture`（90002/90010 水润磨皮），不是此前绑定的中性灰。此前4条“真实核心”记录只完成了内核恢复与像素合同，**撤销正确功能绑定的完成计数**。原中性灰走 `SkinUnifyPipeline` / `SkinDBPipeline`，后续恢复曾被自动审查拒绝，当前保持停止。当前配置的水润不选择旧 GPU Moisturizing 细胞，因此旧 `BeautyMap` 也不再作为已证明的当前水润必需输入。

证据：`build/runtime/pixcake-water-cpu/FINDINGS.md`、`build/runtime/pixcake-beautymap/RECOVERY.md`。水润CPU实参固定 `[0,0,0,20,3]`，滑杆是独立 `degree` 混合；还需要原194点、姿态和保护图才能正确生产接线。下表中的“现有实现”包含40条自研近似或错误原生绑定，均不计原版功能完成。

## 参数树审计

当前参数文件有 **494 条记录、442 个唯一 key、482 个 flag**。其中 398 条带 `Portrait`，70 条带 `Makeup`，且全部70条 `Makeup` 均属于 `Portrait` 集合；并集为398条，其余96条不属于这两个集合。370 条为根记录、124 条为子记录。重复 flag 包括 Female/Male/Child/Older 变体；重复 key 不一定表示同一效果，必须按完整记录及 `(flag,key,person)` 区分。本次重新统计的参数文件SHA256为 `9756eaeb4566bf98d390c2cb0ed23760d8820705ae93e6e9e846385cad41dcb2`；集合计数见忽略目录 `build/runtime/bright-eye-binding/current-param-counts.json`。

互斥审计分类如下。“正确原版绑定”要求原效果配置、完整输入和算法的生产接线一致；当前内核合同不满足这个条件。“现有未完成原版实现”有实际像素或液化路径，但仍有近似或错误功能绑定。

| 分类 | 记录 | 正确原版绑定 | 现有未完成原版实现 | 缺失 |
|---|---:|---:|---:|---:|
| 皮肤 | 69 | 0 | 16 | 53 |
| 脸部轮廓 | 63 | 0 | 9 | 54 |
| 眼睛 | 88 | 0 | 9 | 79 |
| 鼻子 | 11 | 0 | 1 | 10 |
| 嘴/牙 | 28 | 0 | 5 | 23 |
| 眉毛 | 20 | 0 | 0 | 20 |
| 头发 | 16 | 0 | 0 | 16 |
| 身体 | 33 | 0 | 0 | 33 |
| 妆容 | 70 | 0 | 0 | 70 |
| 其他/非美颜 | 96 | 0 | 0 | 96 |
| **合计** | **494** | **0** | **40** | **454** |

此前计入的四项是 `NeutralGrayFlatness`、`NeutralGrayStereoscopic` 及固定 0.8 子比例 `NeutralGrayFacial`/`NeutralGrayContour`；新证据已推翻这组 `PortraitureCPU` 绑定。`keep_texture` 只有旧工程字段，没有有效效果接线，不计为实现。排除96条其他/非美颜后，历史分类清单的398条美颜参数记录中40条有当时的现有实现、358条缺失；该覆盖数未随后续核心移植重新认证，记录含子项与人物变体，不等于当前独立功能数。这里按完整原输入/参数/执行管线认证计数；后来已完成生产移植的美白、红润、牙齿原LUT核心单独列出，不因其蒙版仍使用项目现有AI而抹掉算法核心进展，也不据此宣称整产品原输入等价。

## 肤色美白的独立推进

`SkinColorWhiten`（原flag90005；项目`skinWhiten`/slot160）的简化向白色混合已替换为原 `SkinAdjustV2.frag` 的 `SKIN_WHITEN` 分支和配置明确选中的 `SkinAdjust/whiten.png`。原512×512色表及64³采样已通过全节点与独立GL纹理数值参考；v34 CPU/CUDA原LUT像素、HDR、mask、预览/导出/分块与真实RAW检查已通过，详情见 `pixcake-skin-whiten-port.md`。这是实际原色表核心移植；不据此把原皮肤mask/完整效果排序或可选`SKIN_GREY`分支标为已认证，也不扩大上表的整功能完成计数。

## 其他可读原算法的实际推进

用户追加要求其他美颜也直接移植算法，详见 `pixcake-readable-beauty-ports.md`。原`SKIN_RUDDY`与`ruddy_new.png`已替换生产源码中的线性加红公式，在同一sRGB域严格执行美白→红润；v35 CPU/CUDA原色表/顺序/HDR/像素、真实RAW及最终签发已通过：各5项原肤色合同、9项现有人像、3项源图与canonical8/8，通过39项来源和双色表字节校验。v36牙齿美白也已用原 `WhitenTeethV3.frag` 与原Whiten/Bright atlas替换产品自研去饱和/增白公式，并以项目牙齿语义蒙版、主项和两个默认70子项显式适配；CPU/CUDA独立参考最大1 byte、真实RAW+27控件、6项Qt回归、9/9 Halide合同、43项来源和独立包解包运行均通过。原host109/110绑定与ROI仍未认证，见 `pixcake-teeth-whiten-port.md`。亮眼WithPupil的原配置/uniform/3曲线已闭合，真实GLSL与Halide143360RGBA对照、原灰度/8连通重建/byte模糊CPU/CUDA逐字节golden均通过；后续55号extra shader注册、原投影消费端与灰度2x缩小已核对；原网格/ROI、extra资源与采样精度、完整父项及运行时仍缺，尚未生产替换，详见 `pixcake-bright-eye-bindings.md`；不会把原算法核心适配宣称为原产品整功能输入等价。后续已把原亮眼图像算术、显式线性采样、15位灰度、8连通重建step及残差阈值纳入正式 `graph/bright_eye.h`，独立合成标量/最宽路径参考及原GL/原内核golden回归均通过；生产输入缺口继续保留。

## 原肤色冷暖与色调的生产推进

v44已进一步取得原SkinAdjust明确选择的cold/warm/TintGreen/TintMagenta四张512RGB色表，并将同一原 `SKIN_TEMP` / `SKIN_TINT` 两分支接入现有Halide。新增signed−100..100的 `skinTemperature` / `skinTint`，旧项目缺省0；Qt/GPUI共29控件、匹配C ABI与新AOT33。原shader顺序美白→红润→温度→色调保留，默认0旧v43直接C ABI完整约7.41GB回读逐byte一致，三后端实际worker九套合同和RAW十五项源mask/alpha/精确归零通过。

signed控件及现有源空间skin mask是明确PixelMaster适配；原consumer方向与cold-load上传请求已证，上游handoff、实际GPU状态及完整原mask仍未认证，详见 [canonical输入证据](pixcake-skin-temperature-tint-port.md#条件observer与intended-resource输入)。独立 [六位export scalar](pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component) 不闭合UI→worker F32链，不扩张整功能输入链完成数。原GLSL浮点色表分支实测通过，RGB8硬件采样未满足同一严格浮点门槛的失败保留。详情及最终包/600秒验收见 `pixcake-skin-temperature-tint-port.md`。

## 原卧蚕与皮肤清晰度的组件推进

原 `SilkWorm` 已沿精确工厂和Program0x3e注册闭合G/B通道、直接1.14/1.29上传、alpha与两次混合顺序，移入 `graph/silkworm.h`；三后端各589,824RGBA、256通道组合和原可读/原生GL对照通过。左右原mask和13顶点/26三角形消费契约已取得；下缘公式与完整供参mesh已实现，实际template/face点值、Windows CRT/FP及宿主状态仍缺，不新增生产卧蚕控制，见 [canonical卧蚕记录](pixcake-silkworm-port.md)。

原8070 `SharpnessSkin` 的实际Program0x88/0x22、Count→4.68、Threshold/255、Radius步长和固定面积缩放已辨明，原红mask unsharp与9点模糊核移入 `graph/skin_sharpness.h`。三后端各22,528RGBA、原GL锐化/同采样模糊通过；理想插值与硬件采样不一致的初次失败保留，mask/grid/UV/base采样生产输入仍未闭合，8069 `skinTexture` 不改。见 `pixcake-skin-sharpness-port.md`。

历史 [Whole batch79-84 supplied GL composition](pixcake-face-highlight-port.md#whole-batch79-84-supplied-gl-composition) 已完成源选定NOWARPMASK/cG、明确供参nonfetch的Linux GL实际组合资格。全部准备完成后首轮整批5来源PASS、私有caller U8→Int32导致draw前FAIL/三比较BLOCKED；完整保留失败轮，新sibling一次显式cast修复后，整批第二轮5来源/30组36变体＋捕获＋三后端PASS。每后端27,648直接literal RGB max5.960464477539063e-8（5e-5不变）、36,864 alpha bits精确，实际h mask独立3,000,000 byte回归零差异。Qt5静态GL请求名与条件standard allocator已闭合，live allocator、原source/ROI/mask producer、Windows loaded Qt5/driver/fetch/ambient state、upload/cache/lifecycle及照片位置仍缺；whole-mask/production/full-beauty false。历史注册51，本批公共源码/CMake/新注册/CTest均0，旧51未重建/执行/列举；全部做完→整批验收→批量修bug→整批重验流程与停止边界保持。

以下为batch73–78注册批次及更早历史；旧GL未知项指当时边界，最新供参资格见上。两项独立合同在 `halide/tests/readable` 的6/6为当时历史结果；Task47历史33＝继承30＋export三后端3、当时旧30未重跑；Task51历史35＝继承34＋新BrightEye projection host1、当时旧34未重跑；Task54历史37＝36＋uniform host1保留；历史 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新4项fresh CTest单次调用全PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能，见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)。五路准备和依赖P全部完成后，6来源gate＋17数值任务及36组/37变体负例整批PASS，无数值bugfix轮；4文件一起promote、CMake一次append，供参整链三后端各24,000,000 byte零差异。局部CV8UC1与format1 byte路径已条件闭合，bit0更正为外部R9=-1，两mask保持独立；原producer/ROI、backing/color、allocator step/continuity、Windows FP/import/thread、GL采样与照片仍缺，whole-mask/production/full-beauty false。以下是Task72历史47与reader修复：三路并行全部READY后首轮17项private jobs全PASS，6文件一起promote、CMake一次append；公共5项PASS后summary reader因CTest4.4彩色格式FAIL，保留raw run/旧reader，修复后ENTIRE original17＋public5 records只读重验与4项reader负例PASS，无numeric/CTest重跑、fit或tolerance修改。最新工作流为全部开发完成→WHOLE BATCH acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收；Task67历史42＝41＋factor1、[batch65–67历史](pixcake-face-highlight-port.md#parallel-batch65-67)、Task64历史41、Task60历史40保留；历史34/33/30与 [BrightEye组件验收](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) 保留。GPU完整链仍FAIL、24个rsqrt候选未通过旧22且新holdout gate CLOSED，见 [canonical清晰度记录](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断)；v44生产AOT、ABI/协议、资源预算及旧包不变。它们是实际原数值代码进展，不增加上表“完整原输入链”的计数。此前仅依据文件名或日志LEA引用的阴性结论不再作为不可恢复判断；后续按明确工厂和数据流推进。

## 逐组移植与验收

- [ ] 皮肤与瑕疵：质感磨皮、高低频、脸/身体水润、皮肤纹理、祛斑祛痘及子项、油光、肤色统一、美白/红润及皱纹等。
- [ ] 脸部轮廓：瘦脸/小脸、V 脸、左右独立参数、颧骨/下颌/额头、3D 塑颜、提拉和丰盈。v37只修复现有自研塑形的全图牵动、空脸槽稀释与Qt复位残留，CPU/CUDA真实RAW与导出验证通过；已读原Reshape明文shader需要外部网格，原瘦脸控件到网格的生成与绑定未证，仍不计原版完成，见 `face-slim-fix.md`。
- [ ] 眼部：黑眼圈/眼袋/眼纹、眼形/眼距/瞳孔、亮眼/虹膜/眼神光、对称及左右独立参数。
- [ ] 鼻、嘴和牙齿：鼻形、嘴形、牙齿美白/整齐、微笑及嘴唇调整。
- [ ] 眉毛和头发：眉形/眉色、发际线、发量、发色及头发瑕疵。
- [ ] 身体：身体皮肤、身体塑形、手部/足部相关美颜。
- [ ] 妆容：完整妆容、卸妆、素材路径和程度/保护参数。

每个效果或 coherent 算法族必须完成：

1. 原生类、执行入口、常量和参数换算的静态证据；能动态差分时增加原生 golden。
2. 使用现有参数/工程兼容策略接入，不为未实现功能添加空滑杆。
3. 单一 Halide 像素管线和既有 AI runtime；不增加 Rust RGB 渲染旁路或第二导出器。
4. 零强度、非目标区域不变、正负/左右/人物变体、奇数尺寸、预览/导出/分块一致性测试。
5. CPU/CUDA 实际 worker 像素验证；OpenCL 不可用时明确记录，不静默标为通过。

## 已确认的原生恢复入口

- `HLFreqRetouch`：SurfaceBlur RTTI `0x14c0a1390`、lambda `0x14761a920`，核心 `0x147616f80`、helper `0x147617490`；BrightnessReduction `0x14761aa20`、BlendAlpha `0x14761ab30`。SurfaceBlur 直接维护三通道直方图，与当前自研频带不同。
- `HighlightShadowEnhancer::process`：RTTI `0x14c0e3680`、执行体 `0x147f026e0`；已确认 8-bit RGB、双掩码和静态 LUT 的 CPU 混合。
- `FaceLiftingResult::fill_shift_dxy_map`：`0x147f80f80/0x147f81060`；ROI flow 后段 `0x147f80d60/0x147f80e70`。当前高斯 anchor 场不是同一算法，完整控制场求解未恢复。
- `SkinDBResult::apply`：`0x146b01c90/0x146b02380`，差值混合 helper `0x1437970d0`。共用后处理不能冒充各肤色功能的完整核心。
- `MoisturizingSkin`：真实准备链已恢复为半尺寸取偶数、LumaToAlpha（R 系数 `.2989`）、间距 `1.5/1.5/1/1` 的四轮 Gaussian，各轮独立 RGBA8 量化。`bZ.a` 是模糊亮度而非皮肤 mask；`ag=degree`，不是羽化间隔 `1.5`。WeightData 和 Process GLSL、256 字节静态曲线及 256×256 整数 LUT 已转为 `generator/graph/moisturizing.h`，但没有接入生产；该旧GPU分支剩余关键输入是外部 `BeautyMap` 曲线的真实路径、尺寸、通道和像素，不能拿静态 S 曲线或 identity 替代；后来已恢复768份配置，并确认当前水润配置选择CPU路径，因此该图不能作为当前水润CPU的已证必要输入。
- `HLFreqRetouch`：`generator/graph/hlfreq.h` 已移植亮度校正的精确三点自然样条、float32 控制点→float64 求解、原步长 `0x1.0101010101027p-8`、截断后 LOW8 回绕，以及主强度 remap 和高频最终两次截断混合。主/H/L 分别对应 30021/31/32（Face）、30022/33/34（Body）；SurfaceBlur 已移入 Halide：复制边缘、按 byte 值域递增的直方图、原 float32 权重和有序归一化，并保留分母零回退。当前逐像素直方图为恢复合同实现，需完成滑动窗口调度才能用于全分辨率生产。公共低通早先“中值”判断已撤回并纠正为逐遍 byte floor 的可分离三角核，现已移入 Halide。已实现完整分层基底：两次 resize（原 2048 定点量化及精确二倍缩小 `(sum+2)>>2` 分派）、无条件偶数化加 2、9MP 缩放、三角低通及高频 byte 编码。Face 几何 mask 的 drawContours/8连通边线/奇偶填充及默认 Scalar 转 byte 规则也已静态恢复；但 PixCake 动态 N×2 关键点与 PM106 的点序/模型对应未证明，不能同号索引接线。默认 parsing 从 21 图 AIC 序列槽 2/12 做 OR、5×5 腐蚀、7×7 REFLECT_101 boxFilter，再按原仿射输出软 mask；槽号不等于已证模型 label，缺真实载荷/语义与附加保护图。默认 SurfaceBlur 两边都启用，但 Body 的内部低频混合 mask 为全零，不能统一套用 Face 路径。
- `HighlightShadowEnhancer::process`：`0x147f026e0` 为 `s=T3[c]`、`h=T1[s]`、`c*(1-a-b)+h*a+s*b` 的 float32/nearest-even 字节算法；T1/T3 已完整读取。外层另用向零截断和独立 ROI mask，`0.65` 缩放只属于条件分支。已见调用者为 `21105 AIBodyComplexion` 的参数数组，完整 task 动态分发仍有缺口；尚无证据将它绑定到8068或8/9立体光影参数。
- 8068实际 `FaceHighLightEnhance` 工厂/filter已闭合program28；Task58 PARTIAL、三曲线、点核及局部handoff/remap/factor、batch73–78供参mask和batch79–84的12-case GL/cast修复保持独立历史。batch85–88首轮17项整批PASS，复用选定callback current/remap与原公式画布矩阵，24供参GL及三后端直接比较通过；fetch宿主初始化仍PARTIAL。原Web/current/events/demographics/global metadata、source/backing/color/stride/live allocator、实际canvas/ROI/geometry/mask值/producer、Windows FP/global tables/loaded Qt5/driver、successful upload/cache/lifecycle与照片仍缺；whole-mask/production false，见 [canonical8068记录](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain)。历史注册51，本批公共源码/CMake/注册/CTest均0、旧51未重建/执行/列举；不按名字接光泽度滑杆或提升完整功能计数。
- 亮眼早期949字节shader属于Normal分支。当前WithPupil原fragment为1957byte，extra fragment为2868byte、vertex为142byte；配置/uniform/三曲线及55号注册已闭合。已验证算术、显式采样、灰度、8连通step和残差阈值已纳入 `generator/graph/bright_eye.h` 与正式CPU/CUDA合同；供参几何/CPU投影已逐bitPASS，extra allocation writer部分闭合，见 [canonical投影与writer边界](pixcake-bright-eye-bindings.md#task51供参cpu投影与task52额外资源writer)。Task51历史独立注册35＝34继承＋projection host1、当时旧34未重跑；历史51＝47继承＋input-LUT host1＋histogram三后端3，仅新4项fresh CTest单次调用全部PASS，旧47未重建/执行/列举，无fresh51矩阵或51功能，见 [Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)；Task67历史42、Task64历史41及历史37/36/35/34/33/30保留，UI仍29；原grid/ROI/extra填充来源及完整宿主仍缺，不据此改写生产 `eye_bright`。
- 五官/身体 warp、牙齿、妆容和发色另有明确 GLSL/素材路径；只有模块名字或参数表时不计为算法已恢复。
- 检测、对齐和分割模型只作为 AI 边界。现有 SCRFD、2D106、SegNeXt、Sapiens 与 PixCake 模型不是已证明等价的替代品。

## 早期恢复合同记录

- `pm_moisturizing_contract`：完整 65,536 项整数权重 LUT、256 字节静态曲线校验、B/R 双线性归一化坐标与边缘、四轮 Gaussian 独立量化、亮度覆盖原 alpha、Process 的矩阵/嵌套 mix/零 mask/零强度/不额外 clamp 全部通过。
- `pm_hlfreq_contract`：原样条静态指令向量、重复端点 identity、255 末项外插、float32 控制点、LOW8 回绕、三通道共同跳过、主参数断点、两次混合截断反例、三角低通多半径/复制边缘、普通定点 resize、二倍缩小全部 1,021 种样本和、奇偶/9MP 工作尺寸、完整低高频分层、SurfaceBlur 两种半径/三组 sigma/复制边缘/常量图的标量直方图对照、0/255 色域边界和单像素图，以及全部 65,536 个零强度原值/mask 组合通过。独立复核发现并修复了零强度继续混合导致部分像素减 1 的缺失分支。
- 当时的正式 CPU CTest **6/6** 通过；来源清单从 30 项扩为 34 项，tonecheck provenance **22/22** 通过。新恢复核心只用于合同测试，生产图仍为已接线的五个模块，不新增空滑杆。
- 数值向量来自静态指令转写，不是 Windows 原程序运行 golden；GL 量化 tie/dithering 和完整产品动态差分仍未验证。

## 原生输入的实际缺口

- 原归档中央目录未找到松散 AIC/明文模型或 BeautyMap 素材；后来用户明确授权“解密模型”，已恢复 `Resources/pixcook` 的完整 tar 索引和真实模型解码链，解出 **241 个 dunnite 模型（约 1.50GB）**。faceParsing/V2 的实际模型 ID 已闭环，结构与密文回环通过，详见 `pixcake-model-recovery.md`。其 tensor/class 语义和生产推理尚未验证；其它素材配置仍不自动纳入该模型授权。
- HFLF 最终软 mask 不能用现有 `face_mask_rgba` 或推测的 label=2/12 替代。备用 parsing 是 7 图槽 1；后处理 `threshold(M,1,255)` 只写派生二值图，不覆盖用于最终混合的软 mask。
- mask 原始字节复核已完成 41 份非空汇编、9,084 条指令；1 份空 GEMM 输出单列为未验证，修正了原报告中“所有文件已验证”的过度表述。仍未运行原程序，未验证人物效果 golden。
- 当前配置的完整生产替换需要 parsing 模型输出、原194点与姿态、ROI及保护图契约；旧GPU分支的 `BeautyMap` 仍未闭环，但不能继续将它当作已证明的当前水润CPU阻塞。parsing V2已转换并在现有ORT1.29 CPU/CUDA运行，修正half-pixel resize后类别图一致，仍有18/2,506,752个byte截断差异和原程序差分缺口，不标为逐字节等价。

## 当前状态和边界

- `PortraitureCPU` 内核已完成静态恢复、CPU/CUDA 像素合同及旧绑定下的预览/导出/分块和 RAW UI 测试；这些验证未证明正确功能绑定，不能继续当作原版中性灰验收。正确水润的固定参数、7层强度、ROI严格下一个64倍数、`degree` 与最终 `/256` 蒙版混合已恢复，待原194点/保护图接线。旧5.8秒记录包含冷启动；新隔离AOT的核心稳态基准约109ms→14.4ms，详见 `pixcake-portraiture-performance.md`，不代表完整Qt/AI/导出耗时。
- 现有皮肤、肤色、眼部和几何自研近似尚未被上述真实算法逐项替换，不能计为完整美颜。
- 尚未运行 Windows PixCake 做整产品动态差分。用户本轮“全部完成”覆盖所列美颜必需的本地素材/配置恢复；已恢复768份效果JSON及6份眼/牙素材，不涉及账户或云端。原194点模型、中性灰、backend layout和生产分割模块的后续委派被自动安全审查拒绝，返回可能涉及网络安全风险；相关工作未完成，也未绕过拒绝继续委派。
- 完成条件是全组逐项勾选并有证据；当前29个UI控件的可见变化不能代替完整原输入链认证，见 [当前交付状态](full-completion-status.md)。
