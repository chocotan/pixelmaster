# 全量开发交付状态

用户要求完成完整美颜、Qt编辑流程、性能与发布。当前不能标记全部完成；已完成的Qt功能、实验恢复结果和明确阻塞分别如下。

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

历史8068 [Whole batch85-88 supplied control and canvas GL chain](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) 为首轮整批PASS：四路开发先全部闭合，再统一通过4来源gate、8 host配置、GL捕获、3后端比较及实际mask回归，共17项；无失败、阻塞或新修复轮。选定callback输入与原画布投影直接复用既有helper，24供参配置实际GL及三个后端直接RGB比较通过，矩阵/alpha逐bit及300万实际mask字节精确。fetch宿主初始化仍PARTIAL；nonfetch、demographics和坐标是供参条件，原Web/current/event、输入/ROI、Windows状态和照片仍缺。51注册不变，本批公共源码/CMake/新注册/CTest均0，旧51未重建/执行/列举；whole-mask/production/full-beauty仍false。完整指标集中见canonical，历史注册批次47＋4/fresh4不刷新。

历史 [Whole batch79-84 supplied GL composition](pixcake-face-highlight-port.md#whole-batch79-84-supplied-gl-composition) 在全部准备闭合后整批验收：首轮5来源PASS、私有caller阈值U8→Int32导致捕获在draw前FAIL，三后端BLOCKED；保留失败记录，新sibling一次显式cast修复后，整批第二轮5来源gate/30组36变体＋捕获＋三后端全PASS。源选定NOWARPMASK/cG、nonfetch供参12 cases下，每后端27,648直接literal RGB比较最大差5.960464477539063e-8，原5e-5门槛不变；36,864 alpha bits精确，实际h mask独立3,000,000 byte回归零差异。Qt5槽位静态请求名已闭合；真实native allocator、原Windows状态/driver/fetch/upload/cache与原source/ROI/mask producer/照片仍未认证。历史51不变，本批公共源码/CMake/新注册/CTest均0，旧51未重建/执行/列举；whole-mask/production/full-beauty false，29控件/AOT33/ABI/旧包与停止边界不变。继续全部做完→整批验收收齐失败→批量修bug→整批重验。

以下为batch73–78历史注册批次和更早历史，GL未知项是当时边界，当前供参资格见上：batch73–78历史独立合同注册 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新增4项fresh CTest单次调用全部PASS，旧47未重建、执行或列举，无fresh51矩阵/51功能，UI仍29。[Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) 与 [父级报告](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) 记录五路准备和依赖P全部完成后，6来源gate＋17数值任务及36组/37变体负例整批PASS，无数值bugfix轮；4文件统一promote，CMake一次append。供参图像整链CPU/CUDA/OpenCL各24,000,000 byte检查零差异；局部CV8UC1、format1 byte blur条件闭合，bit0更正为外部R9=-1。两份mask不能合并；原producer/ROI、backing/color、allocator step/continuity、Windows FP/import/thread与GL采样/真实照片仍缺，完整mask/production/full-beauty仍false。以下47与reader故障/修复是Task72历史，收据不刷新：[Whole batch69-71 acceptance](pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 与 [父级报告](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) / [JSON收据](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.json) 集中记录供参GrayU8 unsigned GE、positive-I32 radius和logical-F32 histogram cutoff。三路并行开发全部READY后，首次whole private round17项全部PASS；6文件一起promote、CMake仅一次append。公共5项实际PASS后summary reader因CTest4.4彩色格式而FAIL，保留raw run/旧reader；reader修复后ENTIRE original17＋public5 records只读重验及4个reader regression mutations全部PASS，无numeric/CTest重跑、fit或tolerance变化。最新工作流：**全部开发完成→WHOLE BATCH acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复**，不逐项A→B→C验收。Task67历史42＝41＋factor1及[batch65–67历史](pixcake-face-highlight-port.md#parallel-batch65-67)、Task64历史41、Task60历史40和Task54历史37保持；历史actual image/depth/format及blur未知现由条件局部CV8UC1、format1 byte路径与供参整链取代；实际producer、mask/ROI/geometry、allocator step/continuity、lifecycle/upload/sampling与Windows/photo未闭合，whole-mask/production仍false，无UI/AOT/adapter或feature完成状态升级。[Task54/55历史合同](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) 记录供参selected uniforms、P+0x62 Boolean writer/reset静态闭合与 [实际CPU/CUDA/OpenCL composition PASS](../../newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.md)：仅供参sampled colors/masks，steps仅上传/检查，新增0注册。payload身份/有效性、真实frame/producer、ROI/采样及Windows照片仍未认证。uniform child验收为文档同步前历史PASS，两份授权asset文档漂移由[Task54/55历史父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md)单列old/current SHA，未改旧收据。[SkinAdjust export scalar component](pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component) 各后端157901次F64逐bit零差异；六位half-away export与unquantized current-F32路线独立。[原resource静态身份及metadata条件注册](pixcake-skin-temperature-tint-port.md#条件observer与intended-resource输入) 已闭合，live实例/current mutation、opaque source virtual+0xB8与worker delivery仍未知。[FixedSize host](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件) fresh PASS/旧preservation FAIL保留；[rsqrt诊断](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断) 24候选全部未过旧22，GPU完整链仍FAIL、新holdout gate CLOSED。既有眼白结果未重跑；生产adapter/AOT/ABI/29控件/资产SHA/旧包/398分类及停止边界不变，不升级feature完成状态。

[Task56 GPU倒数实验](../../newnewbuild/evidence/next-original-beauty/continuation-56/REPORT.md) 的8个预冻结profile已实际执行并独立复算；8项合格source域内全部候选失败，最佳7/8仍在769×515有776,105个UV分量不同。其余14项仅描述比较，不能算完整old22资格；硬件规则仍未知，holdout gate保持CLOSED，无公共代码或新增注册。详见[清晰度反例](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断)。

## 已完成的产品编辑流程

- Qt六组工具：调色、局部、人像、交互裁剪、历史、效果预设；原25人像参数保留，后续新增牙齿祛黄/明度及皮肤冷暖/色调，共29项；各阶段验收数保留为历史记录。
- 裁剪：比例/自定义、8控制点、移动、旋转、翻转、拉直、应用/取消；同Halide像素路径。
- 逐照片持久化撤销/重做与历史跳转/清空，实际手势合并与快捷键，GPUI/Qt共享原工程模型。
- `.pmpreset` v1保存/载入/应用/删除，共享参数校验与选择性应用，保留目标裁剪、人像、局部和未知字段。
- 私有快照批量JPEG导出、进度、逐图错误、取消与同名保护；原照片/工程不由批量任务覆盖。
- 裁剪后的蒙版鼠标、覆盖与矢量控制点保持源坐标一致，半尺寸旋转下仍保持10屏幕像素命中范围。
- 修复撤销后立即导出旧蒙版、裁剪退出丢失编辑hook、取消批导误提交草稿、重复重做快捷键、错误JPEG扩展名，以及图库往返/取消在途切图的状态问题。
- 修复AI缓存只以照片命名导致不同模型目录互相污染；新缓存包含实际8模型集合metadata身份。
- v37修复瘦脸/塑形归零与撤销残留，以及全图Gaussian导致背景位移大于脸颊、空人脸槽影响当前脸的问题；改为按脸部控制点范围的局部场。CPU/CUDA实际4096 RAW、正负强度、逐项10控件复位、预览/导出/分块、6项Qt和独立发布包通过，旧v36中性帧逐字节不变。此项是现有实现修复，原PixCake瘦脸网格和参数绑定仍未恢复，见 `face-slim-fix.md`。

验证：共享引擎84项通过、2项忽略；AI库71项通过、1项忽略；GPUI cargo check通过。Qt裁剪10/10、预设、实际应用批导像素、工程边界、真实快捷键与编辑像素流程、实际RAW+25控件+运行时退出均通过。120次切图/修改/撤销/重做/窗口缩放测试通过，RSS增长约90MB且每张历史最多200状态；不据此宣称多日运行或GPU显存稳定性。

Qt细节及复现命令见 `qt-full-editing.md`；150%缩放真实界面截图位于 `build/runtime/qt-full-edit-screens/`。

## 性能与发布

Portraiture旧绑定下的Halide GPU调度候选已证明完整RGBA逐字节等价，2732×4096核心稳态约109ms降至14.4ms；108次launch、256线程、0 shared、最大18buffer。数值只测AOT核心，不代表Qt/解码/AI/IPC端到端时间，这些是早期单帧结果；本轮分块准备缓存的实测见下文，冷编译仍单独处理。

v32三后端worker已按原生成资源预算、来源摘要、AOT与runtime门禁签发。canonical合同6/6、CUDA/CPU像素合同各8/8、Qt CUDA功能回归5/5、Qt CPU编辑和真实RAW25控件/退出验证通过。OpenCL runtime不可用，未标为真机通过；v31和原用户进程保持不变。

实际Qt已加载RAW+AI的4096预览，滑杆首张变化帧中位数152ms→52ms，GPU127.712ms→27.532ms；包含直方图和稳定等待仍499ms。整CLI进程（解码/缓存AI/截图/退出）6.426s→6.424s，无显著启动改善。这是v32历史端到端数据，不能覆盖本轮新分块缓存；冷编译仍未发布优化，不能标记性能所有事项完成。

Qt staging、tar和本地deb构造/解包启动流程已实现并实测；模型保持外置。Arch构建需要GLIBC_2.43等宿主ABI，deb依赖为显式本地声明、未经Debian安装认证。审查修复和缓存修复前的旧包已明确标记为中间产物。该历史阶段的最终包从提交`4c4969de`与v32 workers冻结于 `build/pixelmaster-qt-release-final-v32/`：tar和本地deb分别解包后都完成实际启动/导出/截图及库/worker来源验证。最终包错误PNG扩展名返回3、不生成伪装文件。应用已从该发布目录启动，原窗口保留。详情及SHA见 `qt-release-packaging.md`。后续v39/v40应用曾复用字节相同的v38 renderer/worker，见下文历史记录；当前v41应用和worker已独立签发，应用与worker是不同版本维度。

## v41性能与平台收尾

当前新后端集合为v41、AOT修订32，47项源码身份锁定。分块导出用同一个生成器准备全画布RGB8并由原SDR/HDR链消费，参数全文/源/侧车/几何更新失效，trim及失败回退保留；旧LocalTone兼容输入未消费和Subject更新误清现代bank的共享根因同步修复。完整4688×7028 RAW、35tile的native新旧输出严格byte一致：CPU SDR103261→9171ms、CPU HDR102826→8645ms、CUDA SDR2091→169ms、CUDA HDR2213→240ms。CPU跟踪scratch加RGB约3.115GB→1.155GB，CUDA采样GPU峰值4110→1954MiB；这些不含RAW解码/AI/Qt/JPEG编码。真实Qt随后发现首tile准备超过旧5秒期限，已仅将准备型分块导出改用既有30秒调整计算预算，普通tile/预览/AI期限保留；CPU实际Qt RAW/4096十一项区域、精确复位及完整缓存JPEG通过。见 `export-portraiture-cache.md`。

三后端预构建CPU12/12、CUDA13/13、OpenCL13/13与CUDA canonical13/13通过，生成器整构建cgroup峰值2.9G、0swap，原3GiB/线程/缓冲/PTX/对象预算未提高。CPU/CUDA/OpenCL release worker均通过实际probe和8组真实像素合同，包含缓存失效、legacy局部mask、几何、修复及HDR。三后端Qt各6/6工作流和实际2732×4096 RAW十一项作用区/精确归零/完整4688×7028缓存JPEG均通过，OpenCL使用全新私有驱动缓存。最终Linux staging/tar/deb解包实际启动、相对动态库与sealedworker来源通过，新窗口标题为“PixelMaster — 导出与OpenCL v41”。旧58个发布worker/身份文件hash保留，完整资格见 `build/evidence/v41-export-platform/report.json`。

OpenCL现在可用且已真实执行。原v38的原生half目标实际失败，改为 `host-opencl` 和Halide官方精确F16展开后，两张NVIDIA设备的全部half编码/HDR边界、代表效果、正式亮眼及完整新worker图合同通过。实际Qt干净HOME首次OpenCL设备编译8.1秒，已将OpenCL/未知override的probe上限改为20秒，已知CPU/CUDA仍2秒且15项回归通过。随后首次Portraiture大模块32.4秒、首tile含准备35.1秒另超旧30秒调整请求期限；现在仅resolver已认证OpenCL且非零Portraiture的大canvas调整请求有120秒总预算，其余后端/普通操作仍原期限。最终实际Qt冷目录重跑已通过；这是编译等待容忍度修复，未宣称编译加速。见 `opencl-half-compatibility.md`。

Debian13.7先完成历史源码阶段的release目标安装及8项AOT复用拒绝负例，再对完整v41修改和最终客户端三文件重新构建/安装。官方LibRaw0.22.2在任务容器中制成真实libraw25依赖包，修复0.21.4的RAW尺寸差异；干净apt依赖/Qt图像与像素、实际4688×7028缓存RAW JPEG及installed AOT32接受/31拒绝均通过。最终目标包在 `build/debian-native/v41-trixie-final/release`，需先安装同目录libraw25再安装应用，GPU/旧CPU ISA不外推。Debian12缺口保留，详见 `debian-target-qualification.md`。

冷启动已用隔离空驱动缓存实测；现有常驻worker没有每帧重复JIT。离线CUDA fatbin实验能减冷编译，但全部模块方案热export退化、旧驱动/容器兼容仍缺，未发布该候选，不用预热或热缓存冒充冷启动加速。

## v42/v43：冷启动、CPU基线与真实长跑

v41发布文件保持冻结。CUDA最终候选为预览、全图prepare、prepared SDR/HDR和旧SDR导出五模块嵌入sm86/89/120代码，完整保留原PTX；真实损坏容器、不兼容、未知输入及错误后state恢复、同步线程和后续handler更换均有实际测试。4080的1023×769 SourceCache冷首预览/prepare加首SDR/HDR tile分别4728/5731/4386ms→16.25/19.20/11.64ms；持续热调用约2.6–3.05ms，热缓存新进程首次初始化增加约5–10ms。54,942,060B完整caller回读一致，单tile旧HDR仍原PTX约5.66秒冷编译。新增payload7,856,394B、对象7,859,248B、总归档57成员，原8MiB/16MiB预算不放宽。实际Rust候选probe发现弱引用导致wrap对象未被静态提取而SIGSEGV，已在CMake/Rust添加两个强制提取参数和实际二进制probe回归；修复后CMake强符号和14项合同通过，正式release probe、新增二进制回归、CUDA9实际像素、两卡最终五模块功能和三后端Qt/RAW均已通过。主51项来源、工具SHA、对象/报告、sealed归档、完整资源及正式worker门禁均已通过，Linux解包和Debian13CPU实际安装也通过。完整RAW持续测量随后复现SDR+22.95%、HDR+15.26%退化，v42三后端包标为功能候选而不签发性能收尾。原Halide驱动JIT限制64寄存器，offline prepared内核却实测182/185，64限制候选正在验证性能和完整实际字节。见 `cuda-native-loading.md`。

v43随后匹配原SDK的64寄存器默认上限，并在原 `HL_CUDA_JIT_MAX_REGISTERS` 覆盖存在时走原PTX。prepare/SDR/HDR共122个内核寄存器逐个等于原JIT；完整RAW持续导出每格式/版本21轮、三个进程配对，SDR122.757→123.094ms（+0.274%）、HDR188.663→188.972ms（+0.163%），全回读SHA一致。新负载7,781,442B/对象7,784,336B低于原预算，实际canonical12分10秒、2.9GiB/0swap、14/14通过，三release worker probe、CPU/OpenCL各8和CUDA9套实际像素、三后端各6Qt流程、RAW11支持区/精确归零/完整4688×7028导出均通过。五模块两张NVIDIA真实禁JIT正负控、实际拒绝恢复、SDK32原路径和5090完整新旧RGBA/HDR也通过；Linux新包最后解包与Debian13安装资格分别留证，完整记录见 `v43-release.md`。这些共享机器测量不作普遍或p95性能承诺。

CPU候选改为显式 `x86-64-linux-sse41`。宿主及QEMU Penryn/Nehalem已执行SourceBuild全half、普通generator、custom mask和完整prepared Portraiture，两个仿真profile各176份输出与新SSE4.1宿主结果逐byte一致。与旧host编译的SDR最大通道差1byte，HDR最大绝对差7.7486e-7；小图同宿主合同耗时增加约33%–37%，不冒充物理旧CPU性能。无AVX的QEMU Penryn上，现有ORT1.29已实际完成公开SCRFD、106 landmark、YOLOv8n pose和ResNet18 face parsing的Session/Run及全部有限值回读；输出浮点最大差依次1.907e-6、1.192e-7、8.240e-4、2.861e-6，不宣称逐位一致。默认Sapiens2/SegNeXt22、其余模型和物理旧CPU仍未认证；新SSE4.1 worker的Debian13 Qt/RAW安装、AOT32接受/31拒绝及已安装worker Penryn probe/sourceRPC通过。见 `cpu-baseline-qualification.md`。

用户已明确连续验收10分钟即可。原三个48小时任务全部主动停止并留STOPPED记录，不计48小时通过。v43已有连续2588.482秒、106轮有效检查点，八类状态各13–14轮、106次空闲恢复、零重启、FD43不变、末次RSS较固定暖机基线增加约22.5MiB，按新600秒标准核验通过。worker/内嵌AOT清单SHA与正式交付相符。新脚本默认600秒，低于600秒仍只是三轮测试器自查；门槛边界自查通过。独立重评报告在 `build/evidence/soak-v43-ten-minute/report.json`，原运行报告未改写，多日稳定性不外推，见 `long-session-soak.md`。

## v44：原肤色冷暖/色调与四核CPU导出

v44按原SkinAdjust配置恢复冷/暖/绿/品红四张LUT，接入原shader温度/色调分支；在同一Halide图按美白→红润→冷暖→色调执行，Qt/GPUI29控件、signed−100..100/default0、C ABI16296、参数17/render18/AOT33齐全。负冷/绿正暖/品红与本项目source skin mask属于明确输入适配；新增 [原生consumer报告](../../newbuild/evidence/next-original-beauty/skin-temp-tint-host-binding/REPORT.md) 已证精确SkinAdjust_PixCook工厂/caller查询80003/21015时传F32 fallback0.5，实际有序 `s=F32(F32(u+u)-1)`，负冷/绿正暖/品红与目标方向一致，`abs(s)` 原样进入 `dA`/`dw`；u=.5中性0，host abs>.001及匹配片段mask×amount>.001。21 spans/13 direct calls与verify PASS，fallback不代表所有缺失/non-F32 variant状态或表默认的同一事实。Phase39 [program](../../newnewbuild/evidence/next-original-beauty/skin-adjust-program-binding/REPORT.md)、[texture](../../newnewbuild/evidence/next-original-beauty/skin-adjust-texture-binding/REPORT.md)、[UI](../../newnewbuild/evidence/next-original-beauty/skin-adjust-ui-value-binding/REPORT.md) 新证同次精确文件名/embedded源指针与explicit-source条件consumer、cold-load unsized GL_RGB/U8及linear/clamp请求、Web signed值与人物/FR context原样到条件mock序列化边界（160 matrix cases/164 total mock请求）。cache存program非source；SourceRegistry关联/实际program选择、reader/dispatch/cache/后续mutation、最终sampler/Windows storage/frame、原mask及raw→F32 u归一仍未知，不假定归一公式或生产分支实际调用。方向无需反转，生产适配不变；原始/可读SHA不同，仅TEMP/TINT/helper语义匹配，[continuation-39父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-39/REPORT.md) 与详细边界见 [冷暖/色调计划](pixcake-skin-temperature-tint-port.md#参数与适配范围)。无controls/AOT/ABI或398分类变更，23项既有源码合同未重跑。三后端各九套实际像素、Qt6、真实RAW15作用区域/归零/完整JPEG通过，v44归一化理想RGB32F色表测试最大差2.02e-6，不是完整byte等价；原RGB8硬件线性采样差异仍大于1e-5，未通过同一严格浮点门槛。默认0相对v43的134组/7.41GB完全一致，5模块原预算、两卡禁JIT正负控/真实坏native恢复也通过。

四核Debian安装进一步暴露普通4096² CPU tile约7.4秒超过原5秒。已在共享chooser按CPU backend cap1024，实际渲染和计划同步，大预览回退也一致，GPU/HDR/原deadline/AOT图不变。三后端当前客户端九套像素+Qt6、CPU RAW15重跑通过；真实4CPU/HL4/Rayon4安装版Qt/RPC导出4688×7028的neutral、温度正负、tint、组合和Portraiture全通过，普通约26–29秒，Portraiture35.26秒且恰好一次prepare；重复neutral decoded RGB逐字节相等，实际1024²/35块计划通过。

修正Linux最终包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`，tar `10cee5b56f80d2a2a0e57b3662651bac5a818659a24823b76cff9d1758f25f91`；Debian13 CPU包和真实LibRaw依赖交付在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，app deb `fa2b9b34368ce61cdd4f09af24f357fd4464e2937246e8f0b278329976f715ab`。旧v44修复前包原样保留并标中间产物。原构建来源仍以HEAD加完整diff记录，提交后逐471/512份生产文件核对，不伪称纯commit编译。

新v44自身已完成实际610.396秒/25轮/零重启/FD43的600秒标准；首次7.5秒初始化replay失败未定位，原失败和短诊断保留，后续完整检查通过不冒充已根治该暂态。无48小时任务。统一实际gate为 `build/evidence/v44-skin-temperature-tint/report.json`，详见 `pixcake-skin-temperature-tint-port.md` 和 `cpu-export-tile-budget.md`。

## 后续已完成的原肤色算法核心

v34已将肤色美白替换为原`whiten.png`色表及`SKIN_WHITEN` shader分支，v35将皮肤红润替换为原`ruddy_new.png`与`SKIN_RUDDY`，在同一sRGB域按原顺序美白→红润。CPU/CUDA独立GL标量参考、HDR、原保护图、零强度、预览/导出/分块及真实RAW均已验证。v35 canonical8/8、各5项原肤色和9项现有人像、各3项源图合同、23项tonecheck通过，来源集合精确39项。两项为零仍与旧版逐字节一致，非零美白兼容性最大1byte量化差明确记录；原runtime可选SKIN_GREY和整产品输入等价仍不冒充已认证。

v36牙齿旧去饱和/增白公式已替换为原 `WhitenTeethV3.frag` 的Whiten→Bright双LUT，明确以项目牙齿语义蒙版和归一化主项/子项适配。Qt/GPUI加入缺省70、显式0保留的祛黄/明度子项，原项目v2兼容、ABI与协议同步；这不证明原host109/110绑定与ROI已恢复。三后端预构建和canonical各9/9 Halide合同、原资源预算、43项来源及23项tonecheck通过；CPU/CUDA各2项原牙齿、5项肤色、9项人像及3项源图合同通过，独立参考最大1 byte。实际RAW+27控件在两后端通过，6/6 Qt工作流通过；独立发布目录 `build/pixelmaster-qt-release-original-teeth-v36/` 的staging/tar/deb解包运行已验证。273份受保护v35文件未变。

亮眼现已闭合WithPupil配置/uniform、3张原256曲线并通过真实原GLSL与Halide143360RGBA值对照；原15位灰度208组71472byte、8连通重建96组25464byte、byte三角模糊96组1018656byte，Halide CPU/CUDA分别与隔离原数值内核输出逐字节相等。后续灰度整2倍缩小505图/539437byte各CPU/CUDA精确，BaseOption、55号extra shader静态注册和原vertex人工ROI的实际GL均已核对；extra算法共享GL采样后各524288RGBA通过，理想extra采样浮点合同仍失败（8bit输出最大差1byte）。本轮原亮眼图像核、15位灰度、8连通step和残差已正式移入 `graph/bright_eye.h`，CMake/CTest和独立合成标量/最宽路径参考加入；正式源码再次通过原GL与原byte golden回归，新独立图模块测试9/9通过（含新增CPU/CUDA亮眼2项）。供参控制/父alpha及selected uniforms新增host合同通过，Task54历史注册37＝继承36＋uniform1、当时旧36未重跑；历史51＝47＋input-LUT host1＋histogram三后端3，仅新4项fresh CTest PASS，旧47未重建/执行/列举，见 [whole-batch canonical](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain)，UI仍29；controls36/projection35等历史快照保留。宿主enable与P+0x62 Boolean writer/reset静态闭合，actual sampled-color三后端composition PASS，新增0注册；不证明extra payload有效、真实frame/producer或原Windows资格，详见 [当前合同](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)。原网格/ROI、extra资源与采样精度、完整宿主及运行时仍缺，整项尚未生产替换。详见 `pixcake-skin-whiten-port.md`、`pixcake-teeth-whiten-port.md`、`pixcake-readable-beauty-ports.md` 和 `pixcake-bright-eye-bindings.md`。

## 后续原卧蚕与皮肤清晰度数值核

原卧蚕 `graph/silkworm.h` 已实现，CPU/CUDA/OpenCL各589,824RGBA、全部256通道组合、原可读GLSL及Program0x3e实际登记的原压缩GLSL均通过，最大差1.20e-6。实际原工厂、G/B通道、直接1.14/1.29上传、左右mask已闭合。新 `graph/silkworm_mesh.h` / `tests/silkworm_mesh_contract.cpp` 完整实现供参五控制MLS→13位置、精确atan2f/cosf/sinf下缘、双UV倒数乘法与原78索引/26三角形；canonical五点、actual五点与未变换13点独立供参，无PM106/default模板。128组mesh/512相似变换、SSE代数/控制插值/UV/拓扑/拒绝域及GCC strict/native/ASan+UBSan、Clang strict通过。公式/实现不再缺失；选定90033新增 `graph/silkworm_runtime.h` 的供参alpha/crop request，key0再key3、blur=1绕过0.7、opacity=.75及不对称inclusive裁切已有CPU独立检查。native callbacks/setters/clear/reset来源已证，外部host/Qt绑定、scalar getter与实际事件时序仍未知；实际模板/face/metadata、Windows CRT/FP、cache/SourceTexture/GL/frame与照片位置未认证，未新增生产控件。详见 `pixcake-silkworm-port.md` 的runtime、parameter-entry及template-assets新报告；T的context+0x50/virtual+0x38及眼矩形已绑定，但未证明194/originalFaceTemplate来源，29成员盘点仅有界负结果。新报告在 `newbuild/evidence/next-original-beauty/silkworm/{ring-tail,mesh-component}/REPORT.md`。此前只查日志引用就断言网格不可达的推论已撤回。见 `pixcake-silkworm-port.md`。

8070原 `SharpnessSkin` 已与普通/Face/Raw分支区分，确证Count468是4.68增强系数、Threshold/255与Radius步长、一轮3×3模糊和面积保持缩放。新 `graph/skin_sharpness.h` 三后端各22,528RGBA、原GL红mask锐化及同采样值模糊对照通过，锐化最大差1.20e-7。后续直接consumer已确认标准全画布VBO、默认0..1 UV；virtual+0x68的对象是独立texture-like mask输入，不是未知face vertex map。新中间纹理请求linear/clamp、无mipmap、unsized GL_RGBA/U8；实际incoming纹理、语义mask内容/注册、原GL上下文状态与精度仍未知。旧采样探针及odd/U8失败冻结保留。新 [extent校准](../../newbuild/evidence/next-original-beauty/sampler-extent-holdout/QUALIFIED.md) 的max-dimension规则两轴相同、两卡615驱动15尺寸通过7门禁，per-axis十尺寸失败及fixed21 16383×2失败保留。F32源→float仅≤5e-5（最大2.384e-7），U8/FBO bytes有限域精确。[私有Halide U8](../../newbuild/evidence/next-original-beauty/sampler-halide-u8/REPORT.md) 三后端46批冻结oracle精确、84批F32-source排除；这是功能校准而非原shader直接移植/硬件内部实现/通用driver证明。选定U8 point-profile已有校准，实际source/语义mask/frame/varyings/Windows context仍缺，无public API/生产adapter。直接consumer不要求读取194点，不据此推定mask生产者。既有8069皮肤纹理未替换。初期两项独立合同6/6及既有9/9结果作为历史保留；Task40/41历史26项注册的基数为旧19+另构建3+新runtime host1合计23项；既有22源码合同未改且未重跑，不是fresh23。不改生产61项AOT输入或旧包。见 `pixcake-skin-sharpness-port.md`、`build/evidence/next-original-beauty/skin-sharpness-sampling/REPORT.md` 和 `sampler-precision/REPORT.md`。

`bb743cab`错误链修复的debug worker全协议现已补齐，包括实际注入重启与重放、SIGSTOP保留首因、缺失worker、事务替换与显式重试；恢复8.23ms、原300ms门槛不变。49项协议合同、83项无native-capi引擎测试通过（2项原忽略），此前release/native-capi95项结果另留。没有新增48小时任务。

8070后续 [组合预测](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-combined-profile/REPORT.md) 的旧discovery回放精确，新留出图仍有四帧失败；捕获后代入实测UV解释差异，不是独立预测或修复。[同视口诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-roi-diagnostic/REPORT.md) 证明Basic与Sharpness ROI UV相同，769原顶点输出精确，18个预登记候选没有覆盖全部视口。当前未解点为通用硬件插值平面建立规则，完整链Integrity PASS、numeric FAIL，未恢复实际GPU FMA指令。实验仅用六份锁定原shader和自建RGBA8图/mask，不改公共 `skin_sharpness.h`；既有历史23项源码合同及46批私有点采样精确结果不变。原source/cached state、语义mask、sampler/frame及Windows资格仍缺，未生产启用。初始冻结反例与后续诊断详见 [清晰度记录](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断)。新增四focus视口的全局RTZ F32斜率可拟合、RN求值区间空，实测系数不进入预测；32个reciprocal/staging候选未覆盖22个capture，≥25位正确RN/RZ reciprocal的排除仅限精确numerator乘法→RTZ32系数族。33个accepted图元draw中顺序/绕序等原对角线变体零UV变化，换对角线只改U；alternate primitive0无可行零截距RZ U系数，指向setup/anchor staging，实际系数形成未知。新完整性/自检PASS不改discovery66帧/103766856 byte精确与fresh32/36帧、5864 byte/max3失败，不是source helper、修复或GPU plane source/Windows资格。

眼白净化/祛红血丝已从实际material派发推进到 `graph/eye_whiten.h` 供参数值组件：原分阶段byte截断、delta/combine/composite、residual/coverage、byte change/max、field准备、双灰度map与新增baseline gain求值。逐阶段F64及显式F32 nearest-even窄化已修复GPU FMA收缩，未放宽原点运算门槛；要求FP64，OpenCL还需CLDoubles。三后端每后端旧12,861,952加新增25,214,976共38,076,928次F32逐bit比较，旧58,592,768次byte精确比较不变，旧30加8共38项类型负例通过。field的7,091,712次pre-exp精确；exp用F64后显式F32 RNE，与host double exp零差异、与host expf仍有591项最大1 ULP差异，原Windows CRT未运行。双灰度map与原15位灰度穷举证据保留；新增31函数/140见证从实际image+0x64及type=channels*8−8、canvas/absdiff/max类型传播闭合成功非空normal-Mat M为CV8UC3/4。后续通道数测试仍掩掉depth位，但已不是深度缺口。

raw delta以type0x15分配，实际四处gain系数先MULSS再CVTSS2SD；`evaluate_degree_baseline_nearest_even(Color, Expr gainF32)` 对±1保留加正零/正零减x，其余独立F32乘后加正零。原优化CvScale先窄alpha再FMA，负subnormal下溢可为-0、baseline为+0；原运行时分支仍未知，不能称所有原分支通用等价。kind48填0/kind49额外单通道F32填1及静态expf/atan2f/cosf/sinf已核对。

新 `graph/eye_whiten_affine.h` / `tests/eye_whiten_affine_contract.cpp` 实现供参forward 2×3矩阵F64逆、1024分轴RNE量化、+16偏置/wrap/short饱和与5bit phase，5函数/22见证、每后端30,816个axis及4,963,275个packed值、16项拒绝通过。新 `graph/eye_whiten_warp.h` / `tests/eye_whiten_warp_contract.cpp` 已直接移植原5bit INTER_LINEAR零边界U8/F32 C3/C4；原15bit U8 phase0修正等价已证，F32四乘左累加显式RNE。三后端各2,867,200次U8与11,468,800次F32精确、18项拒绝通过。几何CPU准备要求host RNE/FTZ/DAZ关闭，GPU仅整数坐标；不是第二像素引擎或GL profile猜测。各组件数值计数分列，不合并为整效果百分比；供参矩阵→实际sampler→coverage组合现已三后端各39,648 U8、52,864 F32、13,216 coverage精确，另7个gate-only见证，报告在 `newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/REPORT.md`。历史旧19+另构建每眼3+新host1合计23项；既有22源码合同未改且未重跑。第三段仅 `pm_silkworm_runtime_contract` 单项build/CTest PASS，见 [ctest23.log](../../newbuild/evidence/next-original-beauty/runtime-component-ctest/ctest23.log)。前两段证据仍在 `newbuild/evidence/next-original-beauty/final-consumers-matrix19/` 与 `final-consumers-added3/`；不是一轮fresh23或23个功能。父级最终接收见 [final-runtime-sampling/REPORT.md](../../newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.md)。

新增 `tests/eye_whiten_eye_consumer_contract.cpp` 仅在test内直接组合现有helper，无新public wrapper。全部14个fixture的每眼全源阶段从mask delta→两baseline gain→ordered color，仅第一evaluated delta→field+常1→actual warp/coverage，再以warped baseline与独立original求residual、warped corrected与另一个original求Color4 composite；各后端44,067,856 F32逐bit/8,292,116 U8精确，独立SSE/整数oracle使用target narrow-double-exp模型，不认证原WinCRT。B的descriptor/clone baseline实际callbinding已证，byte3与第四字节、两份original来源保持独立；λ2不入field，兼容供参零gain仅为每眼identity，不是global NoEffect、FullEye或照片位置证明。实际coverage为1或≤31/32，不把1023/1024阈值见证当真实warp边界。固定512×384前处理 `0x14225d230→0x143a6dc30` 的format0x300/0x301、CV8UC3/2×3 CV32F、flags1/border0/scalar0已证调用同一原affine，复用现有实现而非普通resize。前处理与backprojection矩阵独立供参，互逆关系未证；此处关闭算法身份，不关闭ROI生产者/颜色语义。报告在 `newbuild/evidence/next-original-beauty/eye-whiten/{eye-consumer,image-preprocess}/REPORT.md`。

新报告在 `newbuild/evidence/next-original-beauty/eye-whiten/{caller-depth,gain-evaluation,gain-component,linear-remap}/REPORT.md`，affine结果在 `build/evidence/next-original-beauty/eye-whiten/affine-sampling/verification.json`。既有资源只读盘点241模型/768配置；lookup 0xb70fca85/0x88bd92aa无精确模型ID绑定，85条output-name匹配不是模型绑定，不作全局不存在断言或新转换/推理。新 [plane-extraction](../../newbuild/evidence/next-original-beauty/eye-whiten/plane-extraction/REPORT.md) 已证T1/M1/T2/M2槽及独立G、四处U8转换scale1/offset0；raw storage material+0x328与[+0x358,+0x360)尾部维度仍非认证decoded-image接口，无新pack API/生成输入。CurrentBitmapBlob normal路径Depth8已闭合，不因此成为RoutedLayer。[crop-output-binding](../../newbuild/evidence/next-original-beauty/eye-whiten/crop-output-binding/REPORT.md) 已证image+0x38非拥有Mat、zero-step=width×channels、无renderer内全帧clone、顺序逐眼ROI写回；两份crop clone分配不同但前三字节相等，code1丢alpha不swap，眼2读眼1当前frame。条件每眼零gain连接实际crop，旧独立original反例保留，不是global NoEffect。末端virtual复制gray change到material+0x100并更新point vectors，support另到+0x78，RGB copybacks此前完成。原目标平面/mask/gain语义与来源、raw metadata、source pose/实际ROI、native CPU替代分支/FP/CRT、完整颜色、外部别名及下游caller所有权和照片位置仍未闭合；未替换 `eyeBright`/`eyeRed`，生产启用仍为false。详细边界见 [原眼白组件](pixcake-eye-whiten-port.md)。

## v45：错误链修复包与同版本更新

v45按实际84a33909源码基线编译engine/AI/Qt，62d2afdc保留其文档证明，包含 `bb743cab` 原错误保留修复；Linux482份Qt/Rust输入、Debian523份生产/构建输入留证。Linux三后端18/18 Qt、同分析缓存旧/新neutral/signed/reset全RAW JPEG及预览逐字节一致，实际stage/tar/deb解包运行通过。Debian13实际4CPU/HL4/Rayon4的neutral、Portraiture85、冷暖/色调组合、重复neutral导出通过（约25/33/25/25秒），一次prepare、35块计划和release worker health/render错误链检查通过。

新Linux包在 `build/pixelmaster-qt-release-client-errors-v45-final/`，Debian13 CPU包及LibRaw在 `build/debian-native/v45-trixie-client-errors-final/release/`。包版本仍0.1.0，额外实际测试了旧v44→新v45的 `apt-get install --reinstall`，安装文件SHA变为新值，依赖、JPEG/PNG、loader/ORT/sealed worker通过；原八份交付文件和既有校验索引未改。详情见 `v45-release.md`。

该发布的图、参数17/render18/AOT33、ABI16296和29控件不变；卧蚕/清晰度仍未启用。HEAD仍为62d2afdc；后续未提交的眼白数值进展单独留证，未重建或重新登记v45包，原DELIVERY/校验索引不改。v44的610秒标准与v45源码包的验收范围分别保留；独立组件未生产接入，不需要重新签包或稳定性长跑，不声称完整新美颜或旧初始化超时根因已解决。逐条剩余任务见 `remaining-beauty-work.md`，398条记录清单在对应忽略证据目录；其中仅100004/100005两条改为nearest-even供参数值组件，其余396条分类不变，70条Makeup为子集、96条非Portrait排除，全部原宿主等价字段仍为false。

## 美颜定位更正

v37的局部场/归零验收没有证明人脸点位正确。v38随后发现并修正SCRFD网格半步长偏移、106点模型错误裁剪与二次归一化，以及Qt身体B未填/眼下A恒255导致黑眼圈作用全脸的问题。真实五官人工窗、106点与独立虹膜、八类语义在四组裁剪旋转翻转拉直下的位置合同，以及CPU/CUDA各11项4096实际效果区域检查通过；空间回归中区域外单字节量化差独立记录，没有算作逐字节完全相等。Qt/GPUI共享模型修复，旧AI缓存自动失效。详见 `beauty-coordinate-fix.md`，这仍不等于所有原版算法已移植。

v39继续删除半径簇的跨五官误选，固定当前106模型眼/鼻/嘴/轮廓拓扑，使10项塑形和眼下区域随人脸倾斜；75项AI、Qt倾斜/6项工作流、CPU/CUDA真实RAW/±24°/双人人物隔离以及自然六人逐脸3项塑形18帧通过。复用原v38 renderer，独立应用v39已验证并打开。自然六人图也暴露语义人物槽位依赖body-pose且最多4的限制，未被覆盖的人脸皮肤/眼牙效果仍待修复，见 `beauty-feature-topology.md`。

v40补齐该空槽遗漏：保留身体关联后将未关联人脸填入空语义槽，即使未安装身体/姿态模型也能生成人脸区域。自然六人图从3组增加为4组，原遗漏脸的美白/亮眼与CPU/CUDA未选人物隔离通过；无身体模型的双人实际语义与像素回归通过。Qt/GPUI按实际语义映射显示可用性，额外目标明确“仅塑形”，不再静默无效；GPUI27项分组索引同步修正。四语义槽上限仍保留，见 `face-slot-fallback.md`。

## 已取得、但不代表整项生产完成的原版恢复结果

- 241份原模型已恢复；本轮新增768份效果配置和6张眼/牙素材。
- parsingV2实验模型完成转换及现有ORT1.29 CPU/CUDA实际推理；half-pixel resize等关键语义已纠正，仍有layout/数值和原输入等价缺口，不生产启用。
- **此前“原版中性灰已完成”的判断撤回。** 新原配置证明PortraitureCPU对应水润，固定参数、7层强度、原194点保护和degree整数混合均与旧绑定不同。原中性灰走SkinUnify/SkinDB。
- 前期盘点398条美颜参数记录中40条已有本项目实现、358条缺失；已有实现包括近似/旧绑定与后续原shader适配，并非40条原产品整功能完成。不得把控件可用、内核自洽、局部原算法或模型可运行计成对应原版完整输入链已认证。

原中性灰、194点模型、backend layout和生产分割模块四项后续委派被自动安全审查拒绝，后来HairGloss原工厂绑定恢复也被拒绝；返回原因为可能涉及网络安全风险。没有通过改写请求或其它路径绕过拒绝；它们仍未完成。未启用模块草稿与全部原模型、密钥、明文配置保持忽略的build目录，不打包发布。

## 全部事项仍未完成的条件

| 事项 | 当前缺口/完成条件 |
| --- | --- |
| 原8068 FaceHighLightEnhance | 历史pixel/remap/factor、batch73–78供参mask及batch79–84的12-case GL/cast修复保留；batch85–88首轮17项整批PASS，复用选定callback/remap与原画布投影，24供参GL组合及三后端直接比较通过。fetch宿主能力仍PARTIAL；原Web/current/events/demographics/global metadata、source/backing/color/stride/live allocator、真实canvas/ROI/geometry/mask值、Windows FP/global tables/Qt5/driver、upload/cache/lifecycle与照片仍缺，whole-mask/production false。注册51、本批公共源码/CMake/注册/CTest均0、旧51未重建/执行/列举，详见 [canonical8068](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) |
| 原亮眼生产替换 | 核与供参几何/CPU投影/控制/父alpha/selected uniforms已入库，actual sampled-color三后端composition PASS；enable与P+0x62 Boolean writer/reset静态闭合，仍需原grid/ROI、metadata/逐人物与global输入、extra payload身份/有效性/真实frame路径/方向/采样、原Windows运行时资格；见 [当前合同](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) |
| 正确水润/原中性灰/HFLF及原分割输入 | 原194点/姿态/保护图及分割数值等价未完成，相关恢复按上述自动审查拒绝保持停止 |
| 其余美颜族 | 原卧蚕/8070三后端/GL数值合同及卧蚕完整供参CPU mesh通过；仍缺实际模板/face/语义mask/纹理、Windows CRT与实际采样/frame状态。眼白actual M U8、raw delta F32、baseline gain、供参CV affine/linear sampler、同一仿射前处理身份及每眼数值组合已验证；原运行时分支/CRT、raw storage/metadata、实际ROI/输入、完整颜色与外部别名/下游caller所有权未认证；material内逐眼RGB写回及末端map目的地已闭合。均未因此生产启用，原版全部美颜仍未完成。HairGloss恢复被自动审查拒绝后停止，不能扩张为所有头发族都被同一次拒绝。历史40/358是记录覆盖统计 |
| 性能收尾 | 分块重复金字塔已实现并通过native/三后端实际worker、Qt RAW及最终Linux/Debian包验收。v42持续吞吐失败已保留；v43默认64寄存器修复后完整RAW持续中位数与原版约差0.27%/0.16%，实际像素/两卡/worker/Qt/RAW资格通过，包按实测验收；原核心14.4ms不代表端到端 |
| 目标平台认证 | 本机NVIDIA OpenCL及最终Debian13CPU安装通过。新SSE4.1 AOT在无AVX的两个QEMU profile执行通过，正式worker/安装与四公开模型子集验收通过；AMD、物理旧CPU和旧驱动仍未认证，不外推 |
| 持续运行验收 | 用户要求连续10分钟；v43已有43分钟/106轮，新v44自身610秒/25轮均按600秒标准通过。旧48小时任务全停，不作为未完成交付条件，不外推多日稳定性 |
| 原产品动态等价 | 仍需对应Windows原产品环境与确定输入/参数的framebuffer；Linux独立GL不代替整产品输出 |

详细算法状态见 `pixcake-full-beauty-port.md`、模型记录见 `pixcake-model-recovery.md`。尚未完成原版所有美颜族、正确水润/中性灰生产替换、原194点保护输入、原程序动态逐像素对照；OpenCL本机NVIDIA真机已按上述范围验证，不据此外推未测试厂商/旧驱动或完整原产品等价。
