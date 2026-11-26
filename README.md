# PixelMaster

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](docs/plans/pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

最新数值核见 [Whole batch122 frame colorize and dominant color](docs/plans/pixcake-readable-beauty-ports.md#whole-batch122-frame-colorize-and-dominant-color)：当前156＝历史150＋新注册6，fresh6；FrameColorize／24×24主导色仅限定提供纹理／varying／标量组件，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

最新数值核见 [Whole batch120 paint brush, liquify and blend consumers](docs/plans/pixcake-readable-beauty-ports.md#whole-batch120-paint-brush-liquify-and-blend-consumers)：当前150＝历史144＋新注册6，fresh9（RunWarp替换3＋新组件6）；brush/liquify/blend/symmetric/mask仅限定提供输入组件，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

AI 人像精修桌面软件，使用 Rust 引擎与 Halide 21 AOT workers。现有 GPUI 入口继续保留；`qt/` 已恢复 Qt6 Widgets 入口，接入 PixCake 原 QSS、SVG 和 PNG 资源，复用同一像素引擎、AI 运行时与 `.pmp` v2 工程。原包没有可直接编译的 `.ui` / QML 源码，窗口布局由本项目 Qt 控件重新接线。

## 文档导航

| 文档 | 内容 |
|------|------|
| `docs/01-需求与技术评审报告.md` | 原始 PRD/TDD（xuqiu.md）评审结论 |
| `docs/02-技术方案.md` | 开发技术方案基线（选型/管线/里程碑/风险） |
| `docs/03-AI精修功能矩阵.md` | 对标像素蛋糕 10 大功能区的功能分期 |
| `docs/04-M0验证报告.md` | wgpu→WebView 帧回传验证 + M0 实测 |
| `docs/05-M0任务拆解.md` | M0 实施单元拆解与验收 |
| `docs/06-M1任务拆解.md` | 图库、工程、历史与导出基础实施记录 |
| `docs/07-M2任务拆解.md` | AI 人像精修核心实施记录 |
| `docs/08-模型来源与合规清单.md` | 模型来源、SHA-256、研发隔离与发布门禁 |
| `docs/09-换机交接与后续开发指南.md` | Linux 换机恢复、U5 验收、M3/M4 与后续路线总入口 |
| `docs/10-HSL色相核对与导出验证.md` | HSL 与 darktable 数学语义核对、修复和全分辨率导出证据 |
| `docs/11-Qt原生AI与局部调整验证.md` | Qt 原生 AI、局部/人像/重塑 sidecar 与导出验证 |
| `docs/12-Qt工程缩放与RAW-D65修复验证.md` | 工程首页、滚轮缩放、清晰度核查与 RAW 白点色度域修复 |
| `docs/13-gpui迁移验证报告.md` | gpui 全量迁移：功能测试矩阵、性能基准、评审修复记录、回归入口 |
| `docs/plans/pixcake-qt-port.md` | PixCake Qt 资源来源、原生桥接、运行与真实工作流验收 |
| `docs/plans/qt-full-editing.md` | Qt 裁剪、共享历史、预设、批导及真实像素回归 |
| `docs/plans/skin-whiten-mask-fix.md` | 肤色美白矩形错区、源空间软保护及真实RAW前后验证 |
| `docs/plans/pixcake-skin-whiten-port.md` | 原美白色表与SKIN_WHITEN分支、独立GL参考和worker像素对照 |
| `docs/plans/pixcake-readable-beauty-ports.md` | 红润原LUT、眼牙原shader核心、实际绑定与未完成范围 |
| `docs/plans/full-completion-status.md` | 全量开发已完成部分、原版算法纠正与未完成阻塞 |
| `docs/plans/cuda-native-loading.md` | 五模块CUDA冷加载、原PTX回退及v42失败证据 |
| `docs/plans/v43-release.md` | 默认64寄存器修复、正式三后端/两卡/RAW与Linux/Debian交付 |
| `docs/plans/v45-release.md` | 当前错误链修复包、真实四核RAW、482/523源码身份及同版本升级验证 |
| `docs/plans/pixcake-skin-temperature-tint-port.md` | 原肤色冷暖/色调四张LUT、29控件、明确输入适配与v44最终交付 |
| `docs/plans/cpu-export-tile-budget.md` | 四核实际5秒超时根因、CPU1024分块及真实Qt/RPC全RAW验证 |
| `docs/plans/remaining-beauty-work.md` | 剩余工作、精确输入/验收条件与398条美颜记录的可筛选清单 |
| `docs/plans/pixcake-eye-whiten-port.md` | 原眼白baseline/独立FMA profile、actual M深度、供参每眼数值消费链及真实输入边界 |
| `docs/plans/pixcake-silkworm-port.md` | 原卧蚕数值核、供参13点mesh及90033 runtime标量/crop request、实际模板/CRT边界 |
| `docs/plans/pixcake-skin-sharpness-port.md` | 原8070清晰度/9点模糊核、默认全画布UV及纹理/采样边界 |
| `docs/plans/pixcake-face-highlight-port.md` | 原8068 program28、三张原曲线与供参点算术三后端PASS及实际输入边界 |
| `docs/plans/cpu-baseline-qualification.md` | SSE4.1后端、无AVX模拟执行及公开AI模型子集资格 |
| `docs/plans/long-session-soak.md` | 用户指定的连续10分钟worker验收、身份与资源门槛 |
| `docs/adr/0001-region-graph-and-effect-dag.md` | RegionGraph / RegionStore / Effect DAG 架构决策 |
| `docs/plans/2026-08-07-001-refactor-region-graph-foundation-plan.md` | U1–U8 区域架构迁移、验收和触发条件 |
| `design/` | UI 设计系统 + 高保真设计稿（打开 `design/index.html`） |

## 开发

```bash
# gpui release 构建并打包二进制、Halide workers 和现有模型清单
./scripts/build-gpui.sh

# 直接运行开发版（工作目录为 gpui，首个参数可传 RAW）
cd gpui
PM_HALIDE_WORKER=../build/backend-workers-v44/pm-halide-worker-cuda \
cargo run -- ../example-arw/DSC08947.ARW

# 无显示器冒烟：渲染 settle 帧后写 PNG 退出
xvfb-run -a ./gpui/target/debug/pixelmaster-gpui \
  example-arw/DSC08947.ARW --grab build/runtime/gpui-frame.png
```

`build-gpui.sh` 优先复用 `scripts/lib/worker-version.sh` 指定的当前 `build/backend-workers-v44/` 中已有的 CUDA/OpenCL/CPU worker；
全部缺失时，只有设置 `PM_HALIDE_ROOT` 才会调用 `build-halide-backend-workers.sh` 重建。
CPU/OpenCL/CUDA AOT 生成是 release qualification，不属于每次 UI 迭代。

滑块只更新运行时版本化参数块（当前 1792 个浮点槽），不重新编译。修改 Halide generator/schedule
后重跑对应 AOT worker；三后端仍由 `scripts/build-halide-backend-workers.sh`
并行构建，但资源门禁会限制 generator 并发度。

`PM_HALIDE_WORKER` 是严格单 worker override；自动选择顺序固定为 CUDA、OpenCL、CPU。

## PixCake Qt 界面

```bash
# 复用已签发 workers，构建 Rust native-capi 动态库与 Qt 界面
./scripts/build-qt.sh
PM_MODELS="$PWD/models" ./build/qt-build/pixelmaster-qt

# 直接打开真实照片；--tab 2 显示四组共29个人像控件
PM_MODELS="$PWD/models" ./build/qt-build/pixelmaster-qt \
  example-arw/DSC08947.ARW --tab 2
```

Qt 已接入裁剪／旋转／拉直、逐照片撤销重做与历史跳转、共享 `.pmpreset` 效果预设，以及带取消和逐图错误反馈的批量 JPEG 导出。工程、历史与预设的数据模型由 GPUI 和 Qt 共享，未知参数与裁剪元数据保留。JPEG 导出路径需要 `.jpg` 或 `.jpeg`；`--grab` 生成界面 PNG。

资源提取清单位于 `qt/assets/source-manifest.json`；可用部分共 221 份资源，包含 4 份原始 QSS 与其完整图标依赖。肤色美白和红润已接入原LUT及原shader分支，按美白→红润顺序执行并通过CPU/CUDA像素对照。v36牙齿美白也已替换为原Whiten→Bright双LUT，并提供默认70的祛黄/明度子项；CPU/CUDA实际RAW、零效果和预览/导出/分块通过，接线范围见 `docs/plans/pixcake-teeth-whiten-port.md`。v37修复现有瘦脸归零/撤销残留及全图Gaussian牵动背景，改为按人脸尺度的局部位移；这项仍非PixCake原AIReshape移植，范围与证据见 `docs/plans/face-slim-fix.md`。v38进一步纠正SCRFD半网格偏移、106点模型裁剪/二次归一化及Qt人像mask的身体B/眼下A接线，旧分析缓存自动失效；真实五官和作用区域验收见 `docs/plans/beauty-coordinate-fix.md`。v39进一步按固定106拓扑选取各五官点，并使塑形/眼下区域随人脸倾斜，复用v38渲染器；独立应用在 `build/pixelmaster-qt-release-feature-topology-v39/`，多人隔离与实际验证见 `docs/plans/beauty-feature-topology.md`。v40补齐未匹配身体姿态的人脸语义空槽，缺少身体模型时仍可精修人脸，并明确显示四槽外人物仅支持塑形；独立应用在 `build/pixelmaster-qt-release-face-slot-v40/`，详见 `docs/plans/face-slot-fallback.md`。v41进一步完成分块导出的全画布准备缓存、旧局部蒙版兼容修复和无原生half算术的OpenCL输入；三后端实际worker像素、Qt真实4096 RAW位置/归零与完整4688×7028缓存JPEG均通过。新Linux应用在 `build/pixelmaster-qt-release-export-platform-v41-final/`，性能与范围见 `docs/plans/export-portraiture-cache.md`，OpenCL首次编译的有界预算见 `docs/plans/opencl-half-compatibility.md`，Debian目标安装记录见 `docs/plans/debian-target-qualification.md`。v42的五模块CUDA加载和SSE4.1 CPU基线通过功能验收，但完整RAW持续性能后测失败，因此三后端v42包保留为功能候选。v43将离线编译匹配原Halide默认64寄存器，完整RAW持续导出恢复原水平，正式worker、两卡像素、三后端Qt/RAW和新包全部通过；该版Linux三后端包在 `build/pixelmaster-qt-release-cold-cpu-v43-final/`，Debian13原生CPU安装包在 `build/debian-native/v43-trixie-final/release/`，需配套同目录官方LibRaw0.22.2依赖包。测量、SHA和范围见 `docs/plans/v43-release.md`。冷加载及初始化成本见 `docs/plans/cuda-native-loading.md`；持续验收按用户要求改为10分钟；已有v43连续43分钟/106轮记录满足该标准，全部48小时任务已停止，不宣称多日稳定性。v44新增“皮肤冷暖”“皮肤色调”，使用原配置明确选择的四张LUT和原shader两分支，按美白→红润→冷暖→色调执行；默认0、范围−100..100。负冷/绿正暖/品红及现有源空间皮肤mask是明确目标适配，原consumer正负方向已证，上游handoff、实际GPU状态与原mask未认证；三后端实际worker与RAW十五项通过；额外四核检查定位并修复CPU普通导出块超过5秒期限的问题，共享CPU块上限1024、原deadline不变，四核完整RAW/新控件与35块计划通过。该版Linux三后端包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`；Debian13四核CPU包和配套LibRaw在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，两者均完成实际解包/安装运行。v44自身实际610秒/25轮/零重启通过，首次未定位初始化失败单独保留；完整证据、SHA和限制见 `docs/plans/pixcake-skin-temperature-tint-port.md` 与 `docs/plans/cpu-export-tile-budget.md`。原卧蚕和8070皮肤清晰度的数值核及原shader/参数绑定现已继续移入源码，通过独立CPU/CUDA/OpenCL和原GL检查；它们的原模板/face数据、语义蒙版或实际采样状态尚未闭合，没有新增生产控件，详见上列两份新记录。v45已把原错误链保留修复编入新包：最新Linux三后端包在 `build/pixelmaster-qt-release-client-errors-v45-final/`，Debian13四核CPU包在 `build/debian-native/v45-trixie-client-errors-final/release/`。18项Qt流程、同缓存旧/新完整RAW一致性、真实Debian四核导出和同版本 `--reinstall` 更新通过；图、ABI和29控件不变，见 `docs/plans/v45-release.md`。Qt界面移植不代表全部美颜算法已经移植；新恢复原配置已纠正此前中性灰与水润CPU核心的归属，算法完成状态见 `docs/plans/pixcake-full-beauty-port.md`。

HEAD仍为 `62d2afdc`；此后的未提交进展单独记录在 [原眼白供参组件](docs/plans/pixcake-eye-whiten-port.md) 和 [卧蚕供参mesh](docs/plans/pixcake-silkworm-port.md)。眼白actual M U8与raw delta F32分配已证，baseline gain新增25,214,976次F32精确检查，与旧数合为每后端38,076,928；58,592,768次byte不变，类型负例38项。原CV forward-affine与5bit线性零边界sampler已有独立实现和三后端精确检查，供参矩阵→实际sampler→coverage组合也已三后端通过。新增test-only每眼消费链直接组合既有helper，14个fixture贯通mask delta、两gain、仅第一delta的field、actual warp、独立crop residual及另一个original的Color4 composite；每后端44,067,856 F32/8,292,116 U8精确，target narrow-double-exp模型不认证原WinCRT。固定512×384前处理已证使用同一原affine而非普通resize；前处理与backprojection矩阵独立供参，未证明互逆。旧19项与另构建每眼3项保留，新host `pm_silkworm_runtime_contract` 单项另通过，历史合计23；当时既有22项源码合同未改且未重跑，不是一轮fresh23，证据见上述眼白文档。卧蚕完整5控制MLS/下缘/13位置/双UV/78索引CPU组件及128组mesh、512相似变换通过。原运行时CPU/FMA分支、Windows CRT、实际模板/ROI/照片输入和完整颜色语义仍未认证；选定caller两份original前三字节相等已证，条件零gain identity接到实际crop，但不是global NoEffect或FullEye。field的exp仍单列591项host expf≤1 ULP，不放宽其它数值门槛；各组件计数不合成整功能完成率。独立GPU组件要求FP64（OpenCL还需CLDoubles），CPU几何要求RNE/无FTZ/DAZ；未接入生产、未改29控件/ABI/AOT，不把v45旧包重新登记为当前工作区的新构建。

眼白新证据已绑定T1/M1/T2/M2及独立G，四次U8转换scale1/offset0；raw storage `material+0x328` 与尾部维度元数据仍是未认证decoded-image接口的硬边界。renderer按眼1→眼2直接写回入口image ROI，末端虚调用仅复制gray change/update points；外部别名与下游caller所有权仍未知。卧蚕新增选定90033的供参alpha/crop CPU组件和native setter/clear/reset来源证明，外部host/Qt绑定、scalar getter及真实事件时序仍未知。清晰度的 [私有采样校准](docs/plans/pixcake-skin-sharpness-port.md#私有point-sampler校准非原shader直接移植) 通过有限U8 point-profile验证，fixed21大尺寸失败和per-axis失败保留；不是原shader源码移植或通用driver证明，未启用生产。[完整链调查](docs/plans/pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断) 的组合模型旧样本回放精确，新留出仍失败；同视口Basic/Sharpness诊断排除了锐化特有插值解释，未解的是通用硬件插值平面建立规则。Integrity PASS与完整链numeric FAIL分列，既有历史23项源码合同和46批私有RGBA8点采样精确结果不变。父级最终接收已完成，见 [final-runtime-sampling/REPORT.md](newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.md)。

最新数值核见 [Whole batch120 paint brush, liquify and blend consumers](docs/plans/pixcake-readable-beauty-ports.md#whole-batch120-paint-brush-liquify-and-blend-consumers)：当前150＝历史144＋新注册6，fresh9（RunWarp替换3＋新组件6）；brush/liquify/blend/symmetric/mask仅限定提供输入组件，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

历史8068 [Whole batch85-88 supplied control and canvas GL chain](docs/plans/pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) 已通过首轮整批17项：四路开发全部闭合后，4来源门槛、8 host编译配置、GL捕获、三后端比较及实际mask独立回归全部PASS，无失败/阻塞/新修复轮。选定callback输入和原画布投影直接复用现有helper；24供参配置下每后端55,296直接literal RGB比较最大差5.960464477539063e-8（原5e-5门槛），alpha逐bit、768项GL矩阵回读及300万mask字节精确。fetch宿主能力仍PARTIAL，nonfetch/metadata/坐标明确供参；原Web事件、实际输入/ROI、Windows状态和照片位置仍缺。注册51不变，本批公共源码/CMake/新注册/CTest均0，旧51未重建/运行/列举；whole-mask/production/full-beauty仍false。完整指标只集中在上述canonical及manifest，旧注册批次47＋4/fresh4保持。

历史 [Whole batch79-84 supplied GL composition](docs/plans/pixcake-face-highlight-port.md#whole-batch79-84-supplied-gl-composition) 已完成实际Linux GL供参组合：全部开发完成后整批首轮来源5项PASS、捕获在draw前因私有caller把U8阈值隐式升为Int32而FAIL、三后端BLOCKED；保留失败轮，在新sibling显式cast修复一次后，整批第二轮5来源gate（30组/36变体）＋捕获＋三后端全部PASS。源选定NOWARPMASK/cG、12 cases不变；每后端27,648项直接literal RGB比较最大差5.960464477539063e-8（原门槛5e-5）、36,864 alpha bits精确，另有实际h mask 3,000,000 byte独立回归零差异。Qt5表槽的静态GL请求名已闭合，live allocator、原Windows Qt5/driver/fetch/upload/cache及原图像/ROI/mask producer/照片仍未认证；供参GL不是原照片位置证明。历史51不变，本批公共源码/CMake/新注册/CTest均0，旧51未重建/运行/列举，UI29/AOT33/ABI及生产接线不变。流程保持全部做完→整批验收→批量修bug→整批重验；whole-mask/production/full-beauty仍false。

以下为batch73–78历史注册扩展与更早历史（该轮GL未知项指当时边界；最新供参GL及仍未知的原Windows边界见上）：batch73–78历史独立合同注册 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新增4项fresh CTest单次调用全部PASS，旧47未重建、执行或列举，无fresh51矩阵或51功能；UI仍29。[Whole batch73-78 mask image chain](docs/plans/pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) 与 [父级实际PASS](newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) 记录五路准备＋依赖P全部完成后的一次整批验收：6 source gates、17 numeric jobs、36组/37变体负例全部PASS，无数值bugfix轮；4文件一起promote、CMake一次append。供参Byte LUT→masked histogram→cutoff→GE→另一mask AND→byte三角blur在CPU/CUDA/OpenCL各24,000,000字节检查零差异；两份mask保持独立。局部CV8UC1与format1路径条件闭合，dispatcher bit0更正为外部R9=-1，native step/continuity、producer/ROI、Windows运行时与GL采样/真实照片仍未认证，完整mask/production/full-beauty仍false。以下是历史Task72的47与reader故障/修复，不刷新旧收据：[Whole batch69-71 acceptance](docs/plans/pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 与 [父级实际PASS](newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) 集中记录供参GrayU8 unsigned GE、positive-I32 radius与logical-F32 histogram cutoff合同。三路并行开发全部READY后整批验收，首轮17项全PASS、6文件一起promote、CMake一次append；公共5项实际PASS后summary reader遇CTest4.4彩色格式而FAIL，保留raw run/旧reader，修复后ENTIRE original17＋public5记录只读重验及4项reader负例PASS，无numeric/CTest重跑或fit/tolerance修改。最新工作流为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收。Task67历史42＝41＋factor1、[batch65–67历史](docs/plans/pixcake-face-highlight-port.md#parallel-batch65-67)、Task64历史41与Task60历史40保持；当时actual image/depth/format与blur连接仍缺；当前已条件闭合局部CV8UC1、format1 byte blur与供参整链，剩余decoder/backing/color、mask/ROI/geometry、native allocator step/continuity、lifecycle/upload/sampling与Windows/photo仍缺，whole-mask与production均false，无新UI/AOT/adapter或feature完成状态。[BrightEye Task54/55](docs/plans/pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) 记录供参selected uniforms、P+0x62 Boolean writer/reset静态闭合，以及 [实际CPU/CUDA/OpenCL composition PASS](newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.md)：actual controls→parents→uniforms→既有颜色算术，仅供参sampled colors/masks，新增0注册。normalized steps仅上传/检查、不验证采样；P+0x62写入不证明payload有效或真实frame路径，原ROI/metadata/extra与Windows照片仍未认证。uniform child验收为文档同步前历史PASS，两份已授权asset文档漂移由[Task54/55历史父级PASS](newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md)单列old/current SHA，未改旧收据。55号shader静态注册继续CLOSED。[Task48 dispatch](docs/plans/pixcake-skin-temperature-tint-port.md#task48最终native-dispatch边界) 已证owner pair经holder首qword到source virtual+0xB8，具体source vptr/下游setter/worker边界仍未知。Task47历史33＝30＋export3及当时旧30未重跑保留。[SkinAdjust export scalar component](docs/plans/pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component) 记录有限F32→F64六位half-away scalar，各后端157901次F64逐bit零差异；独立current-F32路线不经过此量化。原resource静态字节身份与两条metadata条件注册已闭合，opaque source virtual+0xB8及worker handoff仍未闭合，见 [输入边界](docs/plans/pixcake-skin-temperature-tint-port.md#条件observer与intended-resource输入)。[选定FixedSize几何](docs/plans/pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件) 的fresh host PASS/旧preservation FAIL保留；[rsqrt诊断](docs/plans/pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断) 24候选均未通过旧22，GPU完整链仍FAIL、新holdout gate CLOSED。既有眼白FMA/consumer结果未重跑；生产adapter、资产SHA、旧包/AOT/ABI/29控件/398分类不变。

## 引擎工具（src-tauri/engine）

```bash
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --bin halideprotocol -- <worker>
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin halidecandidate -- <worker>
```

`halidecandidate` 验证 CUDA render/algorithm/performance contract，但不是 25MP SLA 的独立签发工具。reference tuple 和 ordinal-0 UUID 只由 release + final aggregate gates 绑定。

## 系统依赖（Linux）

`libraw`、`clang`（bindgen）、Vulkan/wayland 开发包（gpui）、`xvfb`（无显示器冒烟）。Qt 入口额外需要
Qt6 Core/Gui/Widgets/Concurrent/Svg、cmake、ninja；原生 QtTest 验收通过 `PM_BUILD_QT_TESTS=ON` 按需启用。CUDA backend 需要 NVIDIA driver；
OpenCL backend需要厂商ICD；CPU fallback不需要GPU runtime，AOT明确使用 `x86-64-linux-sse41`。CUDA原生加载桥需要系统 `libz.so.1`；Debian包通过真实依赖扫描记录运行库。物理旧CPU、全部AI模型和旧GPU驱动仍须单独认证，SSE4.1模拟结果不外推。

Arch Linux 的完整已验证依赖、工具版本、模型恢复和新机器验证步骤见 `docs/09-换机交接与后续开发指南.md`。

## 架构硬约束

1. 产品像素只由stock Halide 21 AOT graph执行；CUDA、OpenCL和CPU各自位于独立worker进程
2. 自动选择严格为`CUDA -> OpenCL -> CPU`，每个候选必须实际通过代表render、source-cache和fused adjusted product render probe；已知CPU/CUDA限2秒，OpenCL及尚未分类的显式override限20秒以覆盖首次设备编译
3. 像素永不走JSON IPC：参数走JSON，帧和sidecar走sealed二进制映射
4. RAW解码保留系统LibRaw；ONNX Runtime保留在明确AI边界

## gpui UI

`gpui/` 是原有桌面 UI（crate `pixelmaster-gpui`，gpui-kit 0.6），直接以
path 依赖链接 `pm-engine` 纯 Rust API。Qt 入口通过按需启用的 `native-capi`
链接相同引擎，C 头文件在 `qt/include/pm_engine.h`。GPUI 的引擎调用收束在 `bridge.rs` 的单渲染线程（latest-wins
合并 + 统一 4096 清晰预览策略，拖动时不切换低清帧）；状态层为
ProjectState/EditorState/RenderState 三个 gpui Entity，`AdjustParams`
是唯一参数事实来源。曲线、直方图、HSL 扇区为 gpui canvas 自绘控件。
`pm-ai` 分析器（人脸/姿态/语义）在 gpui 版暂未接线（见迁移计划 P4 遗留 TODO）。
Levels、Color Editor、Color Grading 已从 UI 和 Halide 效果图删除；固定
版本化参数块中的旧槽位保留为 reserved/default，避免旧工程和协议错位。

## M1：图库与工程

- **工程中心模式**（对标像素蛋糕）：启动即工程列表主页，新建工程 → 导入照片 → 所有修改自动保存（防抖 1s），工程目录 `~/PixelMaster/*.pmp`
- 批量导入（多选对话框）+ 底栏胶片带缩略图（RAW 内嵌预览，秒出）
- 每张照片独立参数/曲线，切换自动恢复
- Ctrl+滚轮缩放（0.2–16×）、Ctrl+Z / Ctrl+Shift+Z 撤销重做（拖动自动合并）
- 全分辨率 JPEG 导出

## 测试

```bash
# 主门禁：引擎测试 + gpui 真实 RAW 冒烟（PM_SMOKE_RAW 指向真实 RAW）
PM_SMOKE_RAW=example-arw/DSC08947.ARW scripts/verify-release.sh

# 三worker、打包与启动签发链（Qt/deb 段待移植为 gpui bundle，见脚本头注释）
scripts/verify-halide-release.sh

# Qt 原生回归（先以 PM_BUILD_QT_TESTS=ON 构建测试目标）
xvfb-run -a ctest --test-dir build/qt-pixcake --output-on-failure

# 仅在真实AMD GPU机器签发功能门；不包含长会话或性能SLA
scripts/verify-halide-amd.sh
```
