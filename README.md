# PixelMaster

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
| `docs/plans/pixcake-silkworm-port.md` | 原卧蚕数值核、G/B绑定、原GL/三后端合同及13顶点输入缺口 |
| `docs/plans/pixcake-skin-sharpness-port.md` | 原8070清晰度/9点模糊核、真实标量映射及采样/grid边界 |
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

资源提取清单位于 `qt/assets/source-manifest.json`；可用部分共 221 份资源，包含 4 份原始 QSS 与其完整图标依赖。肤色美白和红润已接入原LUT及原shader分支，按美白→红润顺序执行并通过CPU/CUDA像素对照。v36牙齿美白也已替换为原Whiten→Bright双LUT，并提供默认70的祛黄/明度子项；CPU/CUDA实际RAW、零效果和预览/导出/分块通过，接线范围见 `docs/plans/pixcake-teeth-whiten-port.md`。v37修复现有瘦脸归零/撤销残留及全图Gaussian牵动背景，改为按人脸尺度的局部位移；这项仍非PixCake原AIReshape移植，范围与证据见 `docs/plans/face-slim-fix.md`。v38进一步纠正SCRFD半网格偏移、106点模型裁剪/二次归一化及Qt人像mask的身体B/眼下A接线，旧分析缓存自动失效；真实五官和作用区域验收见 `docs/plans/beauty-coordinate-fix.md`。v39进一步按固定106拓扑选取各五官点，并使塑形/眼下区域随人脸倾斜，复用v38渲染器；独立应用在 `build/pixelmaster-qt-release-feature-topology-v39/`，多人隔离与实际验证见 `docs/plans/beauty-feature-topology.md`。v40补齐未匹配身体姿态的人脸语义空槽，缺少身体模型时仍可精修人脸，并明确显示四槽外人物仅支持塑形；独立应用在 `build/pixelmaster-qt-release-face-slot-v40/`，详见 `docs/plans/face-slot-fallback.md`。v41进一步完成分块导出的全画布准备缓存、旧局部蒙版兼容修复和无原生half算术的OpenCL输入；三后端实际worker像素、Qt真实4096 RAW位置/归零与完整4688×7028缓存JPEG均通过。新Linux应用在 `build/pixelmaster-qt-release-export-platform-v41-final/`，性能与范围见 `docs/plans/export-portraiture-cache.md`，OpenCL首次编译的有界预算见 `docs/plans/opencl-half-compatibility.md`，Debian目标安装记录见 `docs/plans/debian-target-qualification.md`。v42的五模块CUDA加载和SSE4.1 CPU基线通过功能验收，但完整RAW持续性能后测失败，因此三后端v42包保留为功能候选。v43将离线编译匹配原Halide默认64寄存器，完整RAW持续导出恢复原水平，正式worker、两卡像素、三后端Qt/RAW和新包全部通过；该版Linux三后端包在 `build/pixelmaster-qt-release-cold-cpu-v43-final/`，Debian13原生CPU安装包在 `build/debian-native/v43-trixie-final/release/`，需配套同目录官方LibRaw0.22.2依赖包。测量、SHA和范围见 `docs/plans/v43-release.md`。冷加载及初始化成本见 `docs/plans/cuda-native-loading.md`；持续验收按用户要求改为10分钟；已有v43连续43分钟/106轮记录满足该标准，全部48小时任务已停止，不宣称多日稳定性。v44新增“皮肤冷暖”“皮肤色调”，使用原配置明确选择的四张LUT和原shader两分支，按美白→红润→冷暖→色调执行；默认0、范围−100..100。负冷/绿正暖/品红及现有源空间皮肤mask是明确目标适配，原host正负/上传/原mask未认证；三后端实际worker与RAW十五项通过；额外四核检查定位并修复CPU普通导出块超过5秒期限的问题，共享CPU块上限1024、原deadline不变，四核完整RAW/新控件与35块计划通过。该版Linux三后端包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`；Debian13四核CPU包和配套LibRaw在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，两者均完成实际解包/安装运行。v44自身实际610秒/25轮/零重启通过，首次未定位初始化失败单独保留；完整证据、SHA和限制见 `docs/plans/pixcake-skin-temperature-tint-port.md` 与 `docs/plans/cpu-export-tile-budget.md`。原卧蚕和8070皮肤清晰度的数值核及原shader/参数绑定现已继续移入源码，通过独立CPU/CUDA/OpenCL和原GL检查；它们的原网格、蒙版或采样输入尚未闭合，没有新增生产控件，详见上列两份新记录。v45已把原错误链保留修复编入新包：最新Linux三后端包在 `build/pixelmaster-qt-release-client-errors-v45-final/`，Debian13四核CPU包在 `build/debian-native/v45-trixie-client-errors-final/release/`。18项Qt流程、同缓存旧/新完整RAW一致性、真实Debian四核导出和同版本 `--reinstall` 更新通过；图、ABI和29控件不变，见 `docs/plans/v45-release.md`。Qt界面移植不代表全部美颜算法已经移植；新恢复原配置已纠正此前中性灰与水润CPU核心的归属，算法完成状态见 `docs/plans/pixcake-full-beauty-port.md`。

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
