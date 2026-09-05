# PixelMaster

原生 Qt6 Widgets 桌面端 AI 人像精修软件，使用 Rust + Halide 21 AOT workers 作为确定性像素引擎。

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
| `docs/adr/0001-region-graph-and-effect-dag.md` | RegionGraph / RegionStore / Effect DAG 架构决策 |
| `docs/plans/2026-08-07-001-refactor-region-graph-foundation-plan.md` | U1–U8 区域架构迁移、验收和触发条件 |
| `design/` | UI 设计系统 + 高保真设计稿（打开 `design/index.html`） |

## 开发

```bash
# 首次使用前准备 build/backend-workers-v24 中的 CUDA worker。
./scripts/build-qt.sh
./build/qt-build/pixelmaster-qt

# Native Debian package (Qt app + engine + CUDA/OpenCL/CPU workers)
./scripts/build-qt-package.sh

# 传入 RAW 可直接启动并打开；--grab 用于无显示器冒烟。
QT_QPA_PLATFORM=offscreen \
  ./build/qt-build/pixelmaster-qt \
  example-arw/DSC08947.ARW --grab build/runtime/qt-frame.png
```

`build-qt.sh` 复用 Cargo 增量缓存、CMake/Ninja 缓存和已签发的 worker。修改 Qt
只重编受影响的 C++ 对象；修改 Rust 只重编受影响的 crate。CPU/OpenCL/CUDA
AOT 生成是 release qualification，不属于每次 UI 迭代。

滑块只更新运行时固定 256-float 参数块，不重新编译。修改 Halide generator/schedule
后重跑对应 AOT worker；三后端仍由 `scripts/build-halide-backend-workers.sh`
并行构建，但资源门禁会限制 generator 并发度。

`PM_HALIDE_WORKER` 是严格单 worker override；自动选择顺序固定为 CUDA、OpenCL、CPU。

## 引擎工具（src-tauri/engine）

```bash
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --bin halideprotocol -- <worker>
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin halidecandidate -- <worker>
```

`halidecandidate` 验证 CUDA render/algorithm/performance contract，但不是 25MP SLA 的独立签发工具。reference tuple 和 ordinal-0 UUID 只由 release + final aggregate gates 绑定。

## 系统依赖（Linux）

`libraw`、`clang`（bindgen）、`Qt6 Widgets`、`cmake`、`ninja`。不再依赖
WebKit、Tauri、React、Vite 或 wgpu 前端。CUDA backend 需要 NVIDIA driver；
OpenCL backend 需要厂商 ICD；CPU fallback 不需要 GPU runtime。

Arch Linux 的完整已验证依赖、工具版本、模型恢复和新机器验证步骤见 `docs/09-换机交接与后续开发指南.md`。

## 架构硬约束

1. 产品像素只由stock Halide 21 AOT graph执行；CUDA、OpenCL和CPU各自位于独立worker进程
2. 自动选择严格为`CUDA -> OpenCL -> CPU`，每个候选必须通过2秒代表render、source-cache和真实fused adjusted product render probe
3. 像素永不走JSON IPC：参数走JSON，帧和sidecar走sealed二进制映射
4. RAW解码保留系统LibRaw；ONNX Runtime保留在明确AI边界

## Qt UI

`qt/` 是唯一桌面 UI：`CanvasPanel` 通过 `pm_engine.h` 调用
`pm_engine_create -> pm_source_open -> pm_engine_load_source -> pm_engine_render`。
`libpm_ai.so` 在 Qt 后台单线程队列中运行人脸、姿态、面部解析和人物语义
分析，并将 mask/warp sidecar 上传给同一个 Halide engine。
Levels、Color Editor、Color Grading 已从 Qt 控件和 Halide 效果图删除；固定
256-float ABI 中的旧槽位保留为 reserved/default，避免旧工程和协议错位。

## M1：图库与工程

- **工程中心模式**（对标像素蛋糕）：启动即工程列表主页，新建工程 → 导入照片 → 所有修改自动保存（防抖 1s），工程目录 `~/PixelMaster/*.pmp`
- 批量导入（多选对话框）+ 底栏胶片带缩略图（RAW 内嵌预览，秒出）
- 每张照片独立参数/曲线，切换自动恢复
- Ctrl+滚轮缩放（0.2–16×）、Ctrl+Z / Ctrl+Shift+Z 撤销重做（拖动自动合并）
- 全分辨率 JPEG 导出

## 测试

```bash
# 三worker、真实Debian、自动选择/fallback、fault和产品smoke
scripts/verify-halide-release.sh

# 仅在真实AMD GPU机器签发功能门；不包含长会话或性能SLA
scripts/verify-halide-amd.sh
```
