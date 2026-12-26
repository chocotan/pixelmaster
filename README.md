<h1 align="center">PixelMaster Studio</h1>

<p align="center">
  <b>开源原生 RAW 调色暗房与本地 AI 人像精修工作台</b><br>
  Rust · egui · wgpu · ONNX Runtime · 全本地离线运行 · 高性能实时预览
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-1f1f24?style=flat-square&labelColor=0a0a0b"></a>
  <a href="https://pixmaster.art/"><img alt="Official Website" src="https://img.shields.io/badge/Website-pixmaster.art-e83e6b?style=flat-square&labelColor=0a0a0b"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/HuggingFace-Models-1f1f24?style=flat-square&labelColor=0a0a0b"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-1f1f24?style=flat-square&labelColor=0a0a0b">
</p>

<p align="center">
  <a href="#效果对比">效果对比</a> ·
  <a href="#界面预览">界面预览</a> ·
  <a href="#核心功能">核心功能</a> ·
  <a href="#下载安装">下载安装</a> ·
  <a href="#开发者快速开始">开发者构建</a> ·
  <a href="#架构与模型训练">架构与训练</a> ·
  <a href="#开源协议">开源协议</a>
</p>

> **开发状态**：项目正处于积极迭代期，核心 RAW 调色、语义蒙版、液化修复与本地人像精修管线已在 **Linux (x64)** 实机持续验收；macOS (Apple Silicon) 与 Windows (x64) 发布包由 GitHub Actions 自动构建。所有处理均在本地完成，照片与元数据不会上传至任何云端服务。

---

## 效果对比

<p align="center">
  <img src="website/assets/retouch-before-after.gif" width="460" alt="PixelMaster Studio 本地 AI 人像精修前后对比（祛斑祛痘、质感磨皮、祛法令纹、去红血丝、牙齿美白、头发柔顺与衣服祛皱）">
</p>
<p align="center">
  <sub>本机离线实机输出（原图 → PixelMaster Studio 实时渲染）：<b>祛斑祛痘 · 质感/中性灰磨皮 · 祛法令纹 · 眼部去红血丝 · 牙齿美白 · 头发柔顺 · 衣服祛皱</b></sub>
</p>

## 界面预览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="website/assets/screenshot-retouch.jpg" alt="PixelMaster Studio 人像美化工作台"><br>
      <sub><b>AI 人像美化工作台</b>（人脸/姿态自动分析 + 部位级 0–100 无级精修）</sub>
    </td>
    <td width="50%" align="center">
      <img src="website/assets/screenshot-mask.jpg" alt="PixelMaster Studio 人物语义蒙版与局部调色"><br>
      <sub><b>AI 人物语义蒙版与局部调色</b>（自动识别皮肤/五官/牙齿/头发/服装，支持多人独立隔离）</sub>
    </td>
  </tr>
</table>

---

## 核心功能

<table>
<tr>
<td width="50%" valign="top">

### RAW 解码与色彩科学
- 主流相机 RAW 场景线性解码（LibRaw）、自定义 `.dcp` 相机配置文件与 RawNIND Bayer RAW 降噪
- 基础影调、白平衡、点曲线与区域曲线、实时直方图与 HDR EXR 输出
- 8 色 HSL 混色器、三轮色彩分级、点颜色吸管微调、黑白混合、Lensfun 镜头畸变/暗角矫正、裁剪与自动水平/透视校正
- 原生 `.pmn` 多图工程、评星筛选、跨照片参数同步（`Ctrl+Shift+S`）与非阻塞批量导出（JPEG / PNG / TIFF / HDR EXR）

### 语义蒙版与局部调色
- **AI 人物语义蒙版**：29 类人体与 22 类人脸自动语义分割，支持多达 4 个单人槽位独立选择，一键隔离整人、面部/身体皮肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、服装与背景
- **自定义蒙版**：画笔、线性渐变、径向渐变、明度范围与颜色范围自由加/减/交集组合（支持将 AI 语义图层转为可编辑蒙版）
- 每个蒙版图层均支持独立局部影调、局部 HSL 与局部曲线

</td>
<td width="50%" valign="top">

### 液化、塑形与 AI 消除
- **自动面部与全身美型**：30+ 项五官精细微调（含左右独立调节）与 20+ 项全身比例塑形，多人照片支持按人物槽位独立生效
- **原生 GPU 液化**：wgpu 实时网格预览，支持推挤、左推、平滑、旋转、收缩、膨胀、重建与冻结保护区（支持人脸/五官/人物/背景一键保护）
- **修复与 AI 消除**：污点修复、泊松无缝修复画笔、多混合模式仿制图章；集成 **SAM 2** 点选吸附消除、**LaMa** 结构重建与 **Depth Anything V2** 辅助一键去背景路人

### 全量本地 AI 人像精修
内置 10 大分区本地离线精修模型、实时 GPU 着色器与妆容叠加能力，支持多人独立隔离、0–100 无级滑杆、双击归零与快速筛选（详见下表）。

</td>
</tr>
</table>

### 人像精修能力一览

| 分类 | 本地 AI 精修、GPU 美颜与美型覆盖范围 |
|---|---|
| **祛除瑕疵与纹路** | 祛斑祛痘（多头祛痘/祛斑/质感保留）、祛痣、祛油光、黑眼圈、祛眼袋（卧蚕保留）、祛法令纹（左右独立）、抬头纹、鱼尾纹、川字纹、木偶纹、唇周纹、鼻背纹、脸颊纹、去眼镜反光、颈纹、双下巴、胡须淡化、妆容减淡 |
| **皮肤质感与肤色** | 质感磨皮、面部中性灰磨皮、身体中性灰磨皮、手部中性灰、面部/身体肤色统一、肤色美白、肤色红润、立体高光/阴影、水润光泽、自定义肤色吸管、全局妆容保护 |
| **身体与手足精修** | 身体祛痘、深层祛痘、祛副乳、手部祛青筋、足部祛青筋、祛妊娠纹、祛纹身、锁骨增强、下颌线增强 |
| **眼部、唇齿与妆容** | 眼睛去红血丝、眼白提亮、亮眼、卧蚕提亮、AI 双眼皮、眼神光预设、AI 牙齿修复、牙齿美白/祛黄、主题妆容、口红色号、腮红、修容、眼妆增强 |
| **智能美发与服装** | 去碎发、发丝柔顺、发丝光泽、白发覆盖、发缝填补、发色统一与换色预设；服装粗皱平整、服装细节祛皱（支持上下装分别调节） |
| **面部与全身美型** | 瘦脸、脸部流畅、V 脸、颧骨、下颌角、眼部/鼻部/嘴角/发际线微调；AI 全身塑形、增高、长腿、小头、天鹅颈、直角肩、瘦手臂/腰/腿、孕妇护腹 |

---

## 下载安装

前往 **[GitHub Releases](../../releases)** 获取对应平台的**开箱即用发布包**（由 GitHub Actions 自动构建并附带 `SHA256SUMS.txt`，默认包含 ONNX Runtime 与已审核本地模型，无需手动下载模型）：

| 平台 | 发布归档 | 渲染与 AI 后端 | 当前状态 |
|---|---|---|---|
| **Linux (x64)** | `PixelMaster-<version>-linux-x64.AppImage` | Vulkan 渲染 · CUDA / CPU 推理 | 实机完整验证 |
| **macOS (Apple Silicon)** | `PixelMaster-<version>-macos-arm64.tar.gz` | Metal 渲染 · CoreML / CPU 推理 | GitHub Actions 自动构建 |
| **Windows (x64)** | `PixelMaster-<version>-windows-x64.zip` | DirectX 12 / Vulkan · CUDA / CPU 推理 | GitHub Actions 自动构建 |

Linux AppImage 直接赋予执行权限后即可运行（若环境无 FUSE，可附加 `--appimage-extract-and-run`）：

```bash
chmod +x PixelMaster-*-linux-x64.AppImage && ./PixelMaster-*-linux-x64.AppImage
```

> 桌面端 AI 推理默认 `Auto`：Linux / Windows 优先尝试与渲染 GPU 匹配的 CUDA，macOS 尝试 CoreML，加速后端不可用时自动回退 CPU；设置 `PM_AI_CPU=1` 可强制纯 CPU 推理而不影响 wgpu 渲染。Linux 运行需具备可用 Vulkan 驱动与图形会话（X11 / Wayland），建议安装 `fontconfig` 及 Noto Sans CJK 中文字体。

---

## 开发者快速开始

核心技术栈：**Rust + egui + winit**（原生界面）+ **wgpu / WGSL**（GPU 图像管线）+ **ONNX Runtime**（本地 AI 推理）+ **LibRaw**（RAW 解码）。

### 1. 系统依赖

安装稳定版 **Rust** 与各平台构建依赖：

- **Ubuntu / Debian**：
  ```bash
  sudo apt install python3 build-essential cmake nasm pkg-config clang libclang-dev \
    libraw-dev libssl-dev libwayland-dev libxkbcommon-dev libx11-dev libxcb1-dev
  ```
- **macOS**：
  ```bash
  brew install libraw llvm pkgconf cmake
  ```
- **Windows (x64)**：安装 Visual Studio C++ 构建工具、LLVM（`libclang`）、CMake、NASM 与 LibRaw（配置 `LIBRAW_DIR` 与 `LIBCLANG_PATH`）。

### 2. 获取本地模型（可选）

基础 RAW 解码、全局调色、裁剪与手工画笔无需模型即可运行；AI 分析、语义蒙版、智能消除与人像精修模型托管在 Hugging Face [**`chocotan2026/pixelmaster`**](https://huggingface.co/chocotan2026/pixelmaster)：

```bash
hf download chocotan2026/pixelmaster --local-dir .
```

程序优先读取可执行文件旁的 `models/`，其次读取仓库根目录 `models/`（路径映射由 [`config/model-paths.json`](config/model-paths.json) 统一管理）：

```text
models/
├── pretrained/
│   ├── face/{scrfd_2.5g_bnkps.onnx, landmark_2d106.onnx}
│   ├── person/{person_detector_dfine_s_obj2coco_fp16_folded.onnx, pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx}
│   ├── raw/rawnind_bayer.onnx
│   ├── inpaint/{inpaint_lama.onnx, sam2_hiera_tiny_encoder.onnx, sam2_hiera_tiny_decoder.onnx}
│   └── depth/depth_anything_v2_small.onnx
├── custom/{face_parser.onnx, body_parser.onnx, face_fluency_flow.onnx, pm_landmark_142.onnx, pm_landmark_ext52.onnx, ...}
├── retouch/*.onnx
└── onnxruntime-gpu/lib/libonnxruntime.so 及其配套动态库
```

常用环境变量：
- `PM_MODELS`：覆盖基础模型根目录
- `PM_RETOUCH_MODELS`：覆盖包含 `retouch/` 子目录的精修模型父目录（默认与 `models/` 一致）
- `ORT_DYLIB_PATH`：显式指定 `libonnxruntime` 动态库路径
- `PM_AI_CACHE_DIR`：自定义 AI 分析与 `.ort` 优化图缓存目录（默认 `$XDG_CACHE_HOME/pixelmaster-native/ai/`）
- `PM_AI_CPU=1`：强制 AI 推理使用 CPU（保留 wgpu GPU 渲染）
- `PM_DESKTOP_VSYNC=1` / `PM_DESKTOP_TRACE=1`：开启同步呈现或实时帧计时日志

### 3. 构建、启动与打包

```bash
# 标准 Release 构建并启动
cargo run --release --locked

# 启用本地精修清单特性启动
cargo run --release --locked --features local-retouch

# 指定照片目录或 .pmn 工程文件启动
cargo run --release --locked -- /path/to/photos
cargo run --release --locked -- '/path/to/项目.pmn'

# 打包完整开箱即用发布包（含 ONNX Runtime 与 HF 审核模型）
python3 scripts/package-desktop.py dev-local --bundle-models

# 打包轻量无模型开发包
python3 scripts/package-desktop.py dev-local --no-bundle-models
```

### 4. 常用快捷键

| 快捷键 | 作用 |
|---|---|
| `Ctrl + O` / `Ctrl + S` / `Ctrl + E` | 导入图片 / 保存 `.pmn` 工程 / 导出 |
| `Ctrl + Z` / `Ctrl + Shift + Z`（或 `Ctrl + Y`） | 撤销 / 重做 |
| `Ctrl + 0` / `Ctrl + 1` / `Ctrl + ±` | 适应窗口 / 100% 原始尺寸 / 缩放 |
| `Ctrl + Shift + S` | 跨照片同步调色与曲线配置 |
| `←` / `→` | 切换上一张 / 下一张照片 |
| `C` / `E` / `O` / `[` `]` | 构图裁剪 / 聚焦曝光滑杆 / 蒙版红膜 / 调整笔刷大小 |
| 按住 `\` / `Enter` / `Esc` | 按住查看原图 / 确认工具或构图 / 取消当前操作 |

---

## 架构与模型训练

### 原生 Rust 工作区（8 个核心 Crate）

```text
  RAW / Image / .pmn
         │
         ▼
  pm-domain · pm-engine · pm-cache    ── LibRaw 解码、DCP 色彩、工程与持久化缓存
         │
         ▼
  pm-render-contract · pm-gpu-engine  ── 单源 WGSL ABI 契约、wgpu 实时视口与分块导出
         │
         ▼
  pm-ai                               ── ONNX Runtime 推理池、语义分析与形变求解
         │
         ▼
  pm-sdk                              ── 无 GUI 依赖的无头照片会话与管线编排
         │
         ▼
  pm-desktop                          ── 原生 egui / winit 跨平台暗室工作台
```

- **桌面端设计与验收文档**：见 [**`docs/README.md`**](docs/README.md)（包含 [照片会话与工具接入](docs/technical/ui-sessions.md)、[推理管线设计](docs/technical/inference-pipeline.md) 与 [原生一期验收方法](docs/technical/phase-one.md)）。
- **模型训练与数据边界**：公开的通用网络定义、监督训练脚本、各模型接口说明与官方数据集获取指引见 [**`ml/README.md`**](ml/README.md)；项目目录职责与提交边界见 [**`AGENTS.md`**](AGENTS.md)。本源码仓库不包含原始图片、私有标注或模型权重。
- **官网源码**：静态多语言暗房官网位于 [`website/`](website/index.html)，推送至 `main` 时由 GitHub Pages 自动部署。

---

## 开源协议

本项目源代码采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**。补充第三方许可声明见：
- [algorithm-MIT.txt](docs/technical/licenses/algorithm-MIT.txt)
- [icons-ISC.txt](docs/technical/licenses/icons-ISC.txt)
- [lensfun-CC-BY-SA-3.0.txt](docs/technical/licenses/lensfun-CC-BY-SA-3.0.txt)

源码仓库不附带任何模型权重；单独下载的本地模型各自遵循原有上游协议与使用条款：

| 第三方预训练模型 | 大小 | 用途 | 上游项目 | 上游协议 / 使用条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.1 MB | 人脸检测 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `landmark_2d106.onnx` | 4.8 MB | 人脸 106 关键点 | [InsightFace (2d106det)](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `person_detector_dfine_s_obj2coco_fp16_folded.onnx` | 20.2 MB | 人物检测 | [D-FINE](https://github.com/Peterande/D-FINE) | 代码 Apache-2.0；预训练权重遵循上游项目条款 |
| `pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx` | 25.9 MB | 人体姿态估计 | [OpenMMLab RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | 代码 Apache-2.0；Body7 各训练集条款分别适用（含非商业研究限制） |
| `rawnind_bayer.onnx` | 29.6 MB | Bayer RAW 降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |
| `inpaint_lama.onnx` | 101.4 MB | AI 结构重建修复 | [Big-LaMa](https://github.com/advimman/lama) | **Apache-2.0** |
| `sam2_hiera_tiny_{encoder,decoder}.onnx` | 76.2 MB | AI 交互式选物分割 | [Meta SAM 2](https://github.com/facebookresearch/sam2) | **Apache-2.0** |
| `depth_anything_v2_small.onnx` | 25.7 MB | 单目深度估计（辅助去路人） | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | **Apache-2.0** |
