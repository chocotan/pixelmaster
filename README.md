# PixelMaster Studio

本地离线运行的跨平台 AI 人像精修与 RAW 调色工具（桌面端 + CLI + Node.js / C SDK）。

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)](LICENSE)
[![Models on Hugging Face](https://img.shields.io/badge/HuggingFace-47%20ONNX%20Models%20(~1.03%20GB)-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/chocotan2026/pixelmaster)
[![Platforms](https://img.shields.io/badge/Platform-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-2b2b34?style=flat-square)](#下载安装)
[![Stack](https://img.shields.io/badge/Core-Rust%20%2B%20Halide%2021%20%2B%20ONNX%20Runtime-ee2b5b?style=flat-square)](#架构与目录结构)

> 界面截图将在获得模特肖像权授权后补充。

---

## 核心功能

### 1. RAW 解码与调色管线
- **RAW 显影**：基于 LibRaw 解码常见相机 RAW 格式，支持 DCP Camera Profile 与 RawNIND Bayer RAW 降噪。
- **色彩与影调**：曝光、对比度、高光/阴影/白/黑、清晰度/纹理/去朦胧、RGB/单通道点曲线与区域曲线、8 色 HSL、三轮色彩分级、点颜色吸管微调、黑白混合、直方图与原图对比（长按 `\` 或左右分屏）。
- **加速后端**：像素渲染管线由 Halide 21 AOT 编译，运行时自动选择 `CUDA → OpenCL → CPU`。

### 2. 本地 AI 人像精修（41 个独立 ONNX 模型）
全部在本地离线运行（CUDA / CPU），按人脸、身体、手部、服装等 ROI 裁剪推理，并以语义掩码约束作用区域，所有项目均支持 `0–100` 独立调节：

| 分类 | 模型能力 |
|---|---|
| **面部肤质** | 质感磨皮、面部中性灰、祛斑祛痘、肤色统一、AI 祛油光、妆容保护、祛痣 |
| **皱纹与结构** | 法令纹、抬头纹、鱼尾纹、眼袋、卧蚕保留、黑眼圈、川字纹、木偶纹、唇周纹、颈纹、双下巴、胡须淡化、祛红血丝 |
| **全身与手部** | 身体中性灰、身体高低频磨皮、身体祛痘 / 深层祛痘、副乳淡化、手部祛青筋、手部中性灰 |
| **眼唇美牙** | 眼睛去红血丝、眼神光、牙齿美白 / 提亮 / 祛黄、唇纹与唇色优化 |
| **美发** | 头发柔顺、发丝光泽、白发覆盖、发缝填补、去碎发 / 凌乱发丝、发色统一 |
| **服装与背景** | 服装精修祛皱、服装粗皱平整、去脏污、去灰尘 |

### 3. 人像几何塑形、手动液化与修复
- **自动几何塑形**：基于 106 点人脸关键点与 COCO-17 人体骨骼，提供 39 项五官微调与 15 项美体塑形（含孕妇腹部保护）。
- **手动液化**：推拉、重建、顺/逆时针旋转、褶皱、膨胀、冻结/解冻保护区，16-tap Catmull-Rom 重采样，支持 100% 缩放跨图块无缝渲染。
- **污点修复与仿制图章**：48 候选环形自动寻源祛污点、无缝修复画笔、多混合模式仿制图章。上述手动编辑状态均随工程持久化保存。

### 4. AI 语义蒙版与批量工作流
- **人物语义蒙版**：自动识别多个人物并按头像分组，点击即可创建部位局部调色图层（整人、面肤、身肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、衣服、背景、亮/灰/暗调），另提供 8 个自定义蒙版槽位（画笔、线性/径向渐变、明度/颜色范围）。
- **多图工程与批量同步**：`.pmp` 工程管理、星级/旗标筛选、胶片栏 `Ctrl`/`Shift` 多选、跨照片配置同步与**自动同步模式**（`Ctrl+Shift+S`，可按 6 大功能分组勾选同步范围）、批量导出 JPEG / PNG / TIFF。

---

## 下载安装

前往 **[GitHub Releases](../../releases)** 下载对应平台的预构建包（Release 安装包已内置全套 47 个 ONNX 模型，开箱即用）：

| 平台 | 桌面安装包 | 命令行工具（CLI） |
|---|---|---|
| **Linux (x64)** | `.AppImage` / `.deb` | `PixelMaster-CLI-*-linux-x64.tar.gz` |
| **macOS (Apple Silicon arm64)** | `.dmg` / `.zip` | `PixelMaster-CLI-*-macos-arm64.tar.gz` |
| **Windows (x64)** | `.exe` (NSIS) / `.zip` | `PixelMaster-CLI-*-windows-x64.zip` |

> **硬件建议**：支持纯 CPU 运行；推荐 NVIDIA CUDA 显卡（8 GB+ 显存）以获得交互级 AI 推理速度。

---

## 从源码构建

### 1. 系统依赖
- **Rust**（stable）与 **Node.js 22+ / pnpm 10+**
- 原生依赖库：`libraw`、`libturbojpeg`、`libclang`、`cmake`、`nasm`
  - **Ubuntu / Debian**：`sudo apt install libraw-dev libclang-dev libturbojpeg0-dev pkg-config cmake nasm`
  - **macOS (Homebrew)**：`brew install libraw jpeg-turbo llvm cmake nasm`
  - **Windows (vcpkg)**：`vcpkg install libraw:x64-windows libjpeg-turbo:x64-windows` + `choco install nasm`

### 2. 下载运行模型（47 个 ONNX，约 1.03 GB）
运行时所需的全部模型托管于 Hugging Face：**[`chocotan2026/pixelmaster`](https://huggingface.co/chocotan2026/pixelmaster)**：

```bash
# 方式 A：通过 Hugging Face CLI 下载完整 47 个运行模型（推荐）
pip install huggingface_hub
huggingface-cli download chocotan2026/pixelmaster --local-dir .

# 方式 B：或运行仓库脚本下载并校验哈希
pnpm run models:download
pnpm run models:verify
```

### 3. 编译与运行

```bash
pnpm --dir electron install
pnpm run build          # 编译 Rust pm-napi 原生扩展与前端资源
pnpm dev                # 启动桌面端（末尾可附加图片路径直接打开）
```

---

## 架构与目录结构

```text
pixelmaster/
├── rust/
│   ├── engine/             # RAW 解码 (LibRaw)、色彩/调色管线、.pmp 工程读写
│   ├── pm-halide-worker/   # Halide 21 AOT 像素渲染算子 (CUDA / OpenCL / CPU)
│   ├── pm-ai/              # ONNX Runtime 推理：检测、关键点、姿态、解析与 41 项精修
│   ├── pm-sdk/             # 多层缓存、稀疏 Feature Delta 调度、液化/修复、导出管线
│   ├── pm-napi/            # Electron / Node.js N-API 绑定
│   ├── pm-sdk-cli/         # 无界面 CLI 工具 (pixelmaster)
│   └── pm-sdk-capi/        # C ABI v1 动态库
├── electron/               # Electron + React + TypeScript 桌面客户端
├── sdk/                    # Node.js (@pixelmaster/sdk) 与 C SDK 文档及类型定义
├── config/                 # model-paths.json 与 SHA-256 model-manifest.json
└── ml/                     # 训练脚本与导出规范 (见 ml/README.md)
```

数据流：`Electron React UI` ⇄ `pm-napi (N-API)` ⇄ `pm-sdk (三层缓存 + 稀疏 Delta)` ⇄ `pm-engine (Halide 21)` + `pm-ai (ONNX Runtime)`。

- **SDK / CLI 接入示例**：[`sdk/README.md`](sdk/README.md)
- **模型训练与导出说明**：[`ml/README.md`](ml/README.md)
- **开发与排障笔记**：[`docs/09-换机交接与后续开发指南.md`](docs/09-换机交接与后续开发指南.md)

---

## 实测耗时参考

测试环境：NVIDIA RTX 5090 + 16 核 CPU，典型人像 RAW 预览分辨率：

| 场景 | 耗时 | 备注 |
|---|---|---|
| 38+ AI 模型开启下拖动单个滑块 | **20.5 ms** | 命中稀疏特征 Delta 缓存 |
| 35 个活跃 AI 模型全量热推理 | **382.6 ms** | 共享 ROI / 掩码与会话复用 |
| 29 类人体语义解析 (`ConvNeXt29`) | **21.9 ms** (GPU) / **177 ms** (CPU) | 模型体积 113 MB |
| 手动液化推拉 / 斑点自动修复 | **8.3 ms** / **4.0 ms** | 局部重算，不触发 AI 重跑 |

---

## 开源协议与第三方模型归属

- 本项目全部源代码及 43 个自研模型权重（41 个精修模型 + `body_parsing_convnext29.onnx` + `face_parsing_segnext22.onnx`）采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**。
- 运行时依赖的 **4 个第三方开源预训练基础模型**（总计 51 MB）各自遵循原有上游开源协议与权重条款：

| 模型文件 | 大小 | 用途 | 上游项目 | 原有协议 / 条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.2 MB | 人脸检测与五点定位 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `landmark_2d106.onnx` | 4.9 MB | 106 点人脸关键点 | [InsightFace (2d106det)](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `yolov8n_pose.onnx` | 13 MB | 人体 COCO-17 骨骼检测 | [Ultralytics YOLOv8-Pose](https://github.com/ultralytics/ultralytics) | **AGPL-3.0**（或 Ultralytics 商业授权） |
| `rawnind_bayer.onnx` | 30 MB | Bayer RAW 原生降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |

全部 47 个模型的路径与 SHA-256 校验清单见 [`config/model-manifest.json`](config/model-manifest.json)。
