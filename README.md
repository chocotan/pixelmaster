# PixelMaster

桌面端 AI 人像精修软件（对标像素蛋糕/图灵精修）——Tauri v2 + stock Halide 21 AOT workers + React 19。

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
| `docs/adr/0001-region-graph-and-effect-dag.md` | RegionGraph / RegionStore / Effect DAG 架构决策 |
| `docs/plans/2026-08-07-001-refactor-region-graph-foundation-plan.md` | U1–U8 区域架构迁移、验收和触发条件 |
| `design/` | UI 设计系统 + 高保真设计稿（打开 `design/index.html`） |

## 开发

```bash
pnpm install
export PM_BUILD_ROOT="$PWD/build"
export PM_HALIDE_ROOT="$PM_BUILD_ROOT/qualified-v13/toolchain/Halide-21.0.0-x86-64-linux"
scripts/build-halide-dev-worker.sh --out "$PM_BUILD_ROOT/dev/halide-cuda"
PM_HALIDE_WORKER="$PM_BUILD_ROOT/dev/halide-cuda/pm-halide-worker-cuda-dev" \
  pnpm tauri dev
```

滑块只更新运行时256-float参数块，不重新编译。修改Halide generator/schedule后重跑`build-halide-dev-worker.sh`；脚本复用同一CMake目录做增量AOT，并只重链debug worker。算法定型后才运行CUDA/OpenCL/CPU canonical authority、release packaging和25MP qualification。`PM_HALIDE_DEV_AOT_DIR`仅允许未优化debug构建，release或自定义优化profile会直接拒绝。

`PM_HALIDE_WORKER` 是严格单worker override；probe失败时不会改选其他backend。自动选择仅用于已staging/package的`pm-halide-worker-{cuda,opencl,cpu}`，顺序固定为CUDA、OpenCL、CPU。

## 构建与运行

```bash
pnpm build
PM_HALIDE_ROOT="$PWD/build/qualified-v13/toolchain/Halide-21.0.0-x86-64-linux" \
PM_HALIDE_AOT_BUILD_DIR="$PWD/build/qualified-v13/authorities/cuda" \
PM_HALIDE_U8_EVIDENCE_DIR="$PWD/build/evidence/release" \
scripts/verify-halide-release.sh
```

该release入口构建CUDA/OpenCL/CPU三套独立worker、生成真实Debian包，并验证安装包自动选择和CPU fallback。不要用裸`cargo build --release`代替package authority。

## 引擎工具（src-tauri/engine）

```bash
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --bin halideprotocol -- <worker>
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin halidecandidate -- <worker>
```

`halidecandidate` 验证 CUDA render/algorithm/performance contract，但不是 25MP SLA 的独立签发工具。reference tuple 和 ordinal-0 UUID 只由 release + final aggregate gates 绑定。

## 系统依赖（Linux）

`libraw` `clang`（bindgen）`webkit2gtk-4.1` `cmake` `ninja`。CUDA backend需要NVIDIA driver；OpenCL backend需要厂商ICD；CPU fallback不需要GPU runtime。

Arch Linux 的完整已验证依赖、工具版本、模型恢复和新机器验证步骤见 `docs/09-换机交接与后续开发指南.md`。

## 架构硬约束

1. 产品像素只由stock Halide 21 AOT graph执行；CUDA、OpenCL和CPU各自位于独立worker进程
2. 自动选择严格为`CUDA -> OpenCL -> CPU`，每个候选必须通过2秒代表render、source-cache和真实fused adjusted product render probe
3. 像素永不走JSON IPC：参数走JSON，帧和sidecar走sealed二进制映射
4. RAW解码保留系统LibRaw；ONNX Runtime保留在明确AI边界

## 前端结构（src/）

```
api/ipc.ts          # invoke 唯一出口（openImage/renderFrame/setCurvePoints/...）
types/              # 引擎契约镜像（RenderParams/SourceInfo，对齐 serde）
store/              # zustand 状态 + panels.ts 面板配置
hooks/              # useRenderLoop（渲染订阅+曲线同步）/ useImageLoader
components/         # Histogram / CurveEditor / controls / panels/*（WbPanel、HslPanel）
App.tsx             # 纯组合，无业务逻辑
```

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
