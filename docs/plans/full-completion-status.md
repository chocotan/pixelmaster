# 全量开发交付状态

用户要求完成完整美颜、Qt编辑流程、性能与发布。当前不能标记全部完成；已完成的Qt功能、实验恢复结果和明确阻塞分别如下。

## 已完成的产品编辑流程

- Qt六组工具：调色、局部、人像、交互裁剪、历史、效果预设；原25人像参数保留，并新增牙齿祛黄/明度两个真实子项，共27项。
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

v44按原SkinAdjust配置恢复冷/暖/绿/品红四张LUT，接入原shader温度/色调分支；在同一Halide图按美白→红润→冷暖→色调执行，Qt/GPUI29控件、signed−100..100/default0、C ABI16296、参数17/render18/AOT33齐全。负冷/绿正暖/品红与本项目source skin mask属于明确输入适配，未证明原host正负/上传/mask整链等价。三后端各九套实际像素、Qt6、真实RAW15作用区域/归零/完整JPEG通过，原GL浮点色表分支最大差2.02e-6；RGB8硬件线性采样没有通过同一严格浮点门槛并保留限制。默认0相对v43的134组/7.41GB完全一致，5模块原预算、两卡禁JIT正负控/真实坏native恢复也通过。

四核Debian安装进一步暴露普通4096² CPU tile约7.4秒超过原5秒。已在共享chooser按CPU backend cap1024，实际渲染和计划同步，大预览回退也一致，GPU/HDR/原deadline/AOT图不变。三后端当前客户端九套像素+Qt6、CPU RAW15重跑通过；真实4CPU/HL4/Rayon4安装版Qt/RPC导出4688×7028的neutral、温度正负、tint、组合和Portraiture全通过，普通约26–29秒，Portraiture35.26秒且恰好一次prepare；重复neutral decoded RGB逐字节相等，实际1024²/35块计划通过。

修正Linux最终包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`，tar `10cee5b56f80d2a2a0e57b3662651bac5a818659a24823b76cff9d1758f25f91`；Debian13 CPU包和真实LibRaw依赖交付在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，app deb `fa2b9b34368ce61cdd4f09af24f357fd4464e2937246e8f0b278329976f715ab`。旧v44修复前包原样保留并标中间产物。原构建来源仍以HEAD加完整diff记录，提交后逐471/512份生产文件核对，不伪称纯commit编译。

新v44自身已完成实际610.396秒/25轮/零重启/FD43的600秒标准；首次7.5秒初始化replay失败未定位，原失败和短诊断保留，后续完整检查通过不冒充已根治该暂态。无48小时任务。统一实际gate为 `build/evidence/v44-skin-temperature-tint/report.json`，详见 `pixcake-skin-temperature-tint-port.md` 和 `cpu-export-tile-budget.md`。

## 后续已完成的原肤色算法核心

v34已将肤色美白替换为原`whiten.png`色表及`SKIN_WHITEN` shader分支，v35将皮肤红润替换为原`ruddy_new.png`与`SKIN_RUDDY`，在同一sRGB域按原顺序美白→红润。CPU/CUDA独立GL标量参考、HDR、原保护图、零强度、预览/导出/分块及真实RAW均已验证。v35 canonical8/8、各5项原肤色和9项现有人像、各3项源图合同、23项tonecheck通过，来源集合精确39项。两项为零仍与旧版逐字节一致，非零美白兼容性最大1byte量化差明确记录；原runtime可选SKIN_GREY和整产品输入等价仍不冒充已认证。

v36牙齿旧去饱和/增白公式已替换为原 `WhitenTeethV3.frag` 的Whiten→Bright双LUT，明确以项目牙齿语义蒙版和归一化主项/子项适配。Qt/GPUI加入缺省70、显式0保留的祛黄/明度子项，原项目v2兼容、ABI与协议同步；这不证明原host109/110绑定与ROI已恢复。三后端预构建和canonical各9/9 Halide合同、原资源预算、43项来源及23项tonecheck通过；CPU/CUDA各2项原牙齿、5项肤色、9项人像及3项源图合同通过，独立参考最大1 byte。实际RAW+27控件在两后端通过，6/6 Qt工作流通过；独立发布目录 `build/pixelmaster-qt-release-original-teeth-v36/` 的staging/tar/deb解包运行已验证。273份受保护v35文件未变。

亮眼现已闭合WithPupil配置/uniform、3张原256曲线并通过真实原GLSL与Halide143360RGBA值对照；原15位灰度208组71472byte、8连通重建96组25464byte、byte三角模糊96组1018656byte，Halide CPU/CUDA分别与隔离原数值内核输出逐字节相等。后续灰度整2倍缩小505图/539437byte各CPU/CUDA精确，BaseOption、55号extra shader静态注册和原vertex人工ROI的实际GL均已核对；extra算法共享GL采样后各524288RGBA通过，理想extra采样浮点合同仍失败（8bit输出最大差1byte）。本轮原亮眼图像核、15位灰度、8连通step和残差已正式移入 `graph/bright_eye.h`，CMake/CTest和独立合成标量/最宽路径参考加入；正式源码再次通过原GL与原byte golden回归，新独立图模块测试9/9通过（含新增CPU/CUDA亮眼2项）。原网格/ROI、extra资源与采样精度、完整宿主及运行时仍缺，整项尚未生产替换。详见 `pixcake-skin-whiten-port.md`、`pixcake-teeth-whiten-port.md`、`pixcake-readable-beauty-ports.md` 和 `pixcake-bright-eye-bindings.md`。

## 后续原卧蚕与皮肤清晰度数值核

原卧蚕 `graph/silkworm.h` 已实现，CPU/CUDA/OpenCL各589,824RGBA、全部256通道组合、原可读GLSL及Program0x3e实际登记的原压缩GLSL均通过，最大差1.20e-6。实际原工厂、G/B通道、直接1.14/1.29上传、左右mask、13顶点/26三角形消费契约已闭合；模板/face数据、下缘修正尾段、有效degree与纹理宿主状态仍未认证，未新增生产控件。此前只查日志引用就断言网格不可达的推论已撤回。见 `pixcake-silkworm-port.md`。

8070原 `SharpnessSkin` 已与普通/Face/Raw分支区分，确证Count468是4.68增强系数、Threshold/255与Radius步长、一轮3×3模糊和面积保持缩放。新 `graph/skin_sharpness.h` 三后端各22,528RGBA、原GL红mask锐化及同采样值模糊对照通过，锐化最大差1.20e-7。硬件采样与理想插值的初次失败另存，不宣称缩放/采样等价；原mask/grid/UV生产者仍缺，既有8069皮肤纹理未替换。两项均从独立 `halide/tests/readable` 构建，最终6/6检查通过，不改v44生产61项AOT输入或旧包。见 `pixcake-skin-sharpness-port.md`。

`bb743cab`错误链修复的debug worker全协议现已补齐，包括实际注入重启与重放、SIGSTOP保留首因、缺失worker、事务替换与显式重试；恢复8.23ms、原300ms门槛不变。49项协议合同、83项无native-capi引擎测试通过（2项原忽略），此前release/native-capi95项结果另留。没有新增48小时任务。

眼白净化/祛红血丝的实际material派发也已补追到三个末端RGB子算子，完成16个原函数、13条调用边和3个vtable绑定核对，以及262,144组供参数值自检。两次mask混合之间的byte截断、有序float加法和第四通道保持已确定；原目标平面/mask/程度/ROI/MXCSR与完整合成仍缺，供参测试不当作原运行时等价。证据见 `build/evidence/next-original-beauty/eye-whiten/pixel-operator/REPORT.md`。

## v45：错误链修复包与同版本更新

v45实际编译了当前engine/AI/Qt，包含 `bb743cab` 原错误保留修复；Linux482份Qt/Rust输入、Debian523份生产/构建输入留证。Linux三后端18/18 Qt、同分析缓存旧/新neutral/signed/reset全RAW JPEG及预览逐字节一致，实际stage/tar/deb解包运行通过。Debian13实际4CPU/HL4/Rayon4的neutral、Portraiture85、冷暖/色调组合、重复neutral导出通过（约25/33/25/25秒），一次prepare、35块计划和release worker health/render错误链检查通过。

新Linux包在 `build/pixelmaster-qt-release-client-errors-v45-final/`，Debian13 CPU包及LibRaw在 `build/debian-native/v45-trixie-client-errors-final/release/`。包版本仍0.1.0，额外实际测试了旧v44→新v45的 `apt-get install --reinstall`，安装文件SHA变为新值，依赖、JPEG/PNG、loader/ORT/sealed worker通过；原八份交付文件和既有校验索引未改。详情见 `v45-release.md`。

本次图、参数17/render18/AOT33、ABI16296和29控件不变；卧蚕/清晰度仍未启用。v44的610秒标准与当前源码包的验收范围分别保留，不声称新功能或旧初始化超时根因已解决。逐条剩余任务见 `remaining-beauty-work.md`，398条记录清单在对应忽略证据目录。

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
| 原亮眼生产替换 | 已恢复核已入库；仍需经过认证的原grid/ROI、extra资源内容/方向、完整宿主参数与采样契约 |
| 正确水润/原中性灰/HFLF及原分割输入 | 原194点/姿态/保护图及分割数值等价未完成，相关恢复按上述自动审查拒绝保持停止 |
| 其余美颜族 | 原卧蚕与8070清晰度数值核、原shader及标量绑定已移入源码并完成三后端/GL合同，但真实模板/face数据、mask/grid/UV/采样或宿主状态仍缺；眼白已定位末端像素子算子，原输入/完整合成仍未闭合。HairGloss恢复被自动审查拒绝后停止，不能扩张为所有头发族都被同一次拒绝。历史40/358是记录覆盖统计 |
| 性能收尾 | 分块重复金字塔已实现并通过native/三后端实际worker、Qt RAW及最终Linux/Debian包验收。v42持续吞吐失败已保留；v43默认64寄存器修复后完整RAW持续中位数与原版约差0.27%/0.16%，实际像素/两卡/worker/Qt/RAW资格通过，包按实测验收；原核心14.4ms不代表端到端 |
| 目标平台认证 | 本机NVIDIA OpenCL及最终Debian13CPU安装通过。新SSE4.1 AOT在无AVX的两个QEMU profile执行通过，正式worker/安装与四公开模型子集验收通过；AMD、物理旧CPU和旧驱动仍未认证，不外推 |
| 持续运行验收 | 用户要求连续10分钟；v43已有43分钟/106轮，新v44自身610秒/25轮均按600秒标准通过。旧48小时任务全停，不作为未完成交付条件，不外推多日稳定性 |
| 原产品动态等价 | 仍需对应Windows原产品环境与确定输入/参数的framebuffer；Linux独立GL不代替整产品输出 |

详细算法状态见 `pixcake-full-beauty-port.md`、模型记录见 `pixcake-model-recovery.md`。尚未完成原版所有美颜族、正确水润/中性灰生产替换、原194点保护输入、原程序动态逐像素对照；OpenCL本机NVIDIA真机已按上述范围验证，不据此外推未测试厂商/旧驱动或完整原产品等价。
