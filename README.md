# PixelMaster

AI 人像精修与影调色彩处理桌面工作台：基于 **Electron + React 19** 桌面前端、**Rust + Halide 21 AOT**（CUDA / OpenCL / CPU）图像引擎、**ONNX Runtime** 推理边界与 **PyTorch 教师/学生蒸馏训练管线** 构建。

> 原历史 UI 入口（`qt/`、`gpui/`、`design/`）已清理下线，当前唯一桌面应用为 [`electron/`](electron/)，所有无界面与跨语言能力通过 [`sdk/`](sdk/) 与 [`rust/`](rust/) 统一暴露。

---

## 目录架构

| 目录 | 定位与职责 | Git 跟踪状态 |
|---|---|---|
| [`electron/`](electron/) | 桌面客户端（React 19 + Tailwind CSS v4 + WebGL2 + N-API 桥），对齐图灵修图与局部/AI/自定义蒙版工作流 | 源码受控 |
| [`rust/`](rust/) | Rust 核心工作区（原 `src-tauri/` 重命名）：含像素引擎、Halide worker、ONNX AI/学生模型执行器、Node N-API 及统一 SDK/CLI/C ABI | 源码受控（`target/` 忽略） |
| [`sdk/`](sdk/) | 无界面多语言 SDK 封装（`@pixelmaster/sdk` Node 包、集成测试、示例及打包产物说明） | 源码受控 |
| [`ml/`](ml/) | 模型蒸馏与训练工作区（迁移自原 `pixelmaster2`）：含教师推理 Python SDK、训练/导出/数据对生成脚本、pytest 用例及训练文档 | 代码与文档受控；大文件忽略 |
| [`models/`](models/) | 运行时基础 ONNX 模型目录（SCRFD 人脸、Parsing 分割、YOLOv8n-Pose、DCP/语义模型等） | 本地模型资产（已忽略） |
| [`config/`](config/) | 模型清单与合规策略配置（[`config/model-manifest.json`](config/model-manifest.json)） | 源码受控 |
| [`scripts/`](scripts/) | 启动、Halide AOT worker 构建/校验、RAW/视觉回归及 SDK 打包脚本 | 源码受控 |
| [`tests/`](tests/) | RAW 测试语料清单、`.pmp` 兼容性工程夹具与视觉基准测试资产 | 夹具受控 |
| [`docs/`](docs/) | 架构设计、ADR、Halide AOT 发布记录、学生模型接入与技术验证文档 | 源码受控 |

### 核心模块细分

#### 1. [`electron/`](electron/) — 桌面端 UI
- [`electron-src/`](electron/electron-src/)：Electron 主进程与预加载桥，负责加载 `pm_napi.node`、自动探测 `build/backend-workers-*`、`models/` 与 `ml/exports/`，暴露工程、预设、DCP、AI、局部/自定义蒙版及批量导出 IPC。
- [`src/components/`](electron/src/components/)：图灵风格编辑界面（首页工程管理、图库网格、WebGL2 原图/分屏对比/裁剪/画笔叠加视口、直方图、RGB 曲线、HSL、点颜色、三轮校色及右侧检查器）。
- [`src/components/inspector/LocalMaskSection.tsx`](electron/src/components/inspector/LocalMaskSection.tsx) & [`src/state/customMasks.ts`](electron/src/state/customMasks.ts)：全图/局部切换、AI 自动识别人物与人脸头像裁剪、点击部位自动添加到蒙版列表、悬停红膜实时预览、画笔/线性/径向/亮度/颜色/AI 语义自定义蒙版（最多 8 个独立槽位，对应引擎记录 `0..109`）。

#### 2. [`rust/`](rust/) — 核心引擎与 SDK 工作区
| Crate | 说明 |
|---|---|
| `engine` | LibRaw RAW 解码、DCP 色彩配置、历史/工程 `.pmp` v2、参数块序列化、Halide worker 进程编排 |
| `pm-render-contract` | Rust 与 Halide 共享的参数槽位映射（1792 浮点槽）、曲线/HSL/DCP/自定义蒙版契约校验 |
| `pm-halide-worker` | Stock Halide 21 AOT 渲染 worker（独立子进程运行 `cuda` / `opencl` / `cpu` 后端，二进制缓存隔离） |
| `pm-ai` | ONNX Runtime 人脸/姿态/语义分割、旧版皮肤修补器及独立学生端模型推理 (`student_endpoint`) |
| `pm-domain` | 领域参数、颜色空间与调整默认值定义 |
| `pm-sdk` | 统一有状态 `Session`、`Recipe`、进度/取消控制与模型缓存 |
| `pm-napi` | Node-API 原生扩展 (`pm_napi.node`)，供 Electron 与 [`sdk/node/`](sdk/node/) 调用 |
| `pm-sdk-cli` | 无界面命令行工具 (`pixelmaster`)：图像分析、预览、全分辨率导出与配方重放 |
| `pm-sdk-capi` | C ABI v1 动态库 (`libpm_sdk_capi.so` + [`pm_sdk.h`](rust/pm-sdk-capi/include/pm_sdk.h)) 与 C/Python 示例 |

#### 3. [`ml/`](ml/) — 教师模型、数据集与学生模型训练
- [`ml/turing_sdk/`](ml/turing_sdk/)：Python 教师推理 SDK 与统一学生模型评估接口（`pyproject.toml`）。
- [`ml/train/`](ml/train/)：PyTorch UNet / 带掩码分支 / LUT 学生训练与 ONNX 导出脚本。
- [`ml/tools/`](ml/tools/)：FFHQ / FiveK / 局部掩码配对数据集生成、特征评测与 ONNX smoke 工具。
- [`ml/tests/`](ml/tests/)：Python 教师/学生合约与导出测试（`pnpm run ml:test`）。
- [`ml/docs/`](ml/docs/)：训练复盘、学生模型限制与集成文档；[`ml/README.md`](ml/README.md) 记录具体用法。
- 本地大体积目录（已在 `.gitignore` 中忽略，不进 Git）：`ml/exports/`（供 SDK/Electron 运行时加载的自训练 ONNX 导出）、`ml/models/`（教师 ONNX 权重）、`ml/data/`（训练数据集与生成图像对）、`ml/runs*`（训练 checkpoints）、`ml/evaluations/`、`ml/logs/`。

---

## 快速开始

### 1. 启动 Electron 桌面端（含自训练学生模型与 GPU Worker）
```bash
# 首次或更新 Rust N-API 后先构建原生扩展
pnpm run electron:build:napi

# 构建前端与主进程代码
pnpm run electron:build

# 启动应用（自动设置 PM_STUDENT_MODELS=ml/exports, PM_MODELS=models, ORT 与 CUDA 路径）
pnpm dev
# 或携带示例 RAW 启动
./scripts/start-student-electron.sh example-arw/DSC08947.ARW
```

> 若从外部环境手动运行 Electron，请确保设置了 `PM_RUNTIME_DIR`（如 `build/backend-workers-v50`）、`PM_MODELS=$PWD/models` 及 `PM_STUDENT_MODELS=$PWD/ml/exports`。

### 2. 常用测试与构建命令

| 命令 | 用途 |
|---|---|
| `pnpm run electron:test` | TypeScript 类型检查 + Vitest 单元测试 |
| `pnpm run electron:build` | 编译 Electron 渲染进程与主进程产物 |
| `pnpm run sdk:build` | Release 构建 `pm-sdk-cli`、`pm-sdk-capi` 与 `pm-napi` |
| `pnpm run sdk:test` | 运行 Rust SDK / CLI / C ABI / `pm-ai` 集成测试 |
| `pnpm run sdk:package` | 打包独立 SDK 发布目录 |
| `pnpm run ml:test` | 运行 `ml/tests/` Python 单元测试（需要训练环境 Python 依赖） |
| `pnpm run models:list` / `models:verify` | 检查 `models/` 资产清单与 SHA-256 |
| `cargo test --manifest-path rust/Cargo.toml --workspace` | 运行完整 Rust 工作区单元测试 |

### 3. 无界面 E2E 冒烟与 SDK 文档
- Electron 无头 Xvfb 冒烟测试：`xvfb-run -a ./electron/node_modules/.bin/electron ./electron/scripts/smoke-e2e.cjs`
- SDK API 与跨语言调用文档见 [`sdk/README.md`](sdk/README.md)
- 学生三模型（质感磨皮 / 面部中性灰 / 祛斑）接入实测见 [`docs/plans/student-model-integration.md`](docs/plans/student-model-integration.md)
- 换机恢复与 Linux 依赖清单见 [`docs/09-换机交接与后续开发指南.md`](docs/09-换机交接与后续开发指南.md)

---

## 架构硬约束

1. **像素计算隔离**：产品像素仅由 Stock Halide 21 AOT graph 执行；`cuda`、`opencl`、`cpu` 各自位于独立 worker 子进程，后端自动探测顺序为 `CUDA -> OpenCL -> CPU`。
2. **零像素 JSON IPC**：参数、配方和工程配置走结构化 JSON；图像帧与局部/人像 sidecar 走二进制内存缓冲区或 sealed 映射。
3. **解码与推理边界**：RAW 解码统一走系统 `LibRaw`（含 DCP 色彩配置支持）；AI 语义/人脸/自训练学生模型推理统一隔离在 `pm-ai` / ONNX Runtime 边界。
4. **大资产合规与隔离**：`models/`、`ml/data/`、`ml/models/`、`ml/exports/`、`ml/runs*/` 等大体积模型权重与训练数据集均通过 `.gitignore` 严格隔离，仅在本地运行时按配置加载，不进入源码提交历史。

---

## 系统依赖（Linux）

- **基础构建**：Node.js 20+、`pnpm`、Rust 工具链、`clang`（bindgen）、`libraw` 开发包
- **GPU / 运行时**：NVIDIA CUDA + cuDNN（CUDA backend）或厂商 OpenCL ICD（OpenCL backend）；CPU fallback 面向 `x86-64-linux-sse41`
- **无显示器回归 / 训练**：`xvfb`（Xvfb 桌面与截图冒烟）；`ml/` 训练/评估需 Python 3.10+、PyTorch、ONNX Runtime、OpenCV
