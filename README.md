# PixelMaster

桌面端 AI 人像精修软件（对标像素蛋糕/图灵精修）——Tauri v2 + Rust(wgpu) + React 19。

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
pnpm tauri dev                      # 开发模式（vite + cargo）
```

## 构建与运行

```bash
pnpm build
cargo build --manifest-path src-tauri/Cargo.toml --release
PM_MODELS="$PWD/models" src-tauri/target/release/pixelmaster

# 无头回归（免鼠标预载指定文件）
PM_MODELS="$PWD/models" \
PM_OPEN="$PWD/example-raw/DSC08188.ARW" \
src-tauri/target/release/pixelmaster
```

## 引擎工具（src-tauri/engine）

```bash
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin spike
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin spike -- --decode <文件>
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin hslprobe
```

## 系统依赖（Linux）

`libraw` `clang`（bindgen）`webkit2gtk-4.1` `vulkan-icd-loader`

Arch Linux 的完整已验证依赖、工具版本、模型恢复和新机器验证步骤见 `docs/09-换机交接与后续开发指南.md`。

## 架构硬约束

1. 单 GPU 栈：仅 Rust 侧 wgpu 触碰像素，WebView 只贴最终帧
2. 像素永不走 JSON IPC：参数走 JSON，帧走二进制通道
3. RAW 解码用系统 LibRaw（RawTherapee 同款）；项目将开源（GPL-3.0 兼容）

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
# GPU 调色、人像区域、液化和修复的 release 像素门禁
cargo run --manifest-path src-tauri/Cargo.toml -p pm-engine --release --bin selftest
```
