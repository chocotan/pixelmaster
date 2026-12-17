<h1 align="center">PixelMaster Studio</h1>

<p align="center">
  <b>开源本地 AI 人像精修与 RAW 调色工作台</b><br>
  原生 Rust · egui · wgpu · ONNX Runtime · 全本地离线运行 · 高性能实时预览
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/HuggingFace-Models-ffd21e?style=flat-square&logo=huggingface&logoColor=black"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-2b2b34?style=flat-square">
  <img alt="Tech Stack" src="https://img.shields.io/badge/Stack-Rust%20%C2%B7%20egui%20%C2%B7%20wgpu%20%C2%B7%20ONNX%20Runtime-ee2b5b?style=flat-square">
</p>

<p align="center">
  <a href="#效果演示">效果演示</a> ·
  <a href="#界面截图">界面截图</a> ·
  <a href="#核心功能">核心功能</a> ·
  <a href="#人像美颜">人像美颜</a> ·
  <a href="#未来功能规划">未来功能规划</a> ·
  <a href="#下载安装">下载安装</a> ·
  <a href="#开发者快速开始">开发者构建</a> ·
  <a href="#模型训练与架构">模型训练与架构</a>
</p>

> 原生桌面工作台现已晋升为仓库根目录主程序，采用 **Rust + egui + winit + wgpu** 在进程内直接调用图像处理与 AI 推理引擎。历史 Electron 工作区、N-API、命令行与旧版 SDK 绑定归档于 [electron-old](electron-old/README.md)，不参与原生构建。

---

## 效果演示

<p align="center">
  <img src="electron-old/docs/user/assets/retouch-before-after.gif" width="460" alt="PixelMaster Studio AI 人像精修前后对比（磨皮 / 祛法令纹 / 去红血丝 / 祛痘 / 牙齿美白 / 头发柔顺 / 衣服去褶皱）">
</p>
<p align="center">
  <sub>全本地离线 AI 精修实机输出（原始待修人像 → PixelMaster Studio 实时渲染）：<b>祛斑祛痘 · 质感/中性灰磨皮 · 祛法令纹 · 眼部去红血丝 · 牙齿美白 · 头发柔顺 · 衣服去褶皱</b></sub>
</p>

## 界面截图

<table>
  <tr>
    <td width="50%" align="center">
      <img src="electron-old/docs/user/assets/screenshot-retouch.jpg" alt="PixelMaster Studio AI 人像美化工作台"><br>
      <sub><b>AI 人像美化工作台</b>（人脸/姿态自动分析 + 全量 10 大分区局部精修）</sub>
    </td>
    <td width="50%" align="center">
      <img src="electron-old/docs/user/assets/screenshot-mask.jpg" alt="PixelMaster Studio AI 人物语义蒙版与局部调色"><br>
      <sub><b>AI 人物语义蒙版与局部调色</b>（自动识别皮肤/五官/牙齿/头发/服饰，支持多人独立隔离）</sub>
    </td>
  </tr>
</table>

---

## 核心功能

<table>
<tr>
<td width="50%" valign="top">

### 🎨 基础调色与工程管理
- 主流相机 RAW 解码（LibRaw）、自定义相机配置文件（`.dcp`）与 AI RAW 降噪（RawNIND）
- 基础影调、白平衡、点曲线与区域曲线、实时异步直方图、HDR / EXR 输出
- 8 色 HSL 混色器、三轮色彩分级、点颜色吸管微调、黑白混合、镜头畸变/暗角矫正、裁剪与自动水平/透视拉直
- 原生 `.pmn` 多图工程管理、评星筛选、跨照片参数同步（`Ctrl+Shift+S`）与批量无阻塞导出（JPEG / PNG / TIFF / HDR EXR）

### 🎭 智能语义蒙版
- **AI 人物语义蒙版**：本机自动识别画面人物并支持多达 4 个单人槽位独立选择，一键隔离整人、面部皮肤、身体皮肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、服装、背景及明暗范围
- **自定义蒙版**：画笔、线性渐变、径向渐变、明度范围与颜色范围自由加/减/交集组合（每张照片最多 8 个自定义蒙版，支持 AI 图层转可编辑蒙版）
- 每个蒙版图层均支持独立局部调色、局部 HSL 与局部曲线

</td>
<td width="50%" valign="top">

### 🧬 液化与修复
- **自动面部美型**：瘦脸（支持左右独立微调）、脸部流畅、V 脸、颧骨、下颌角、大小眼、眼距、开眼角、鼻翼/鼻梁、微笑嘴角、发际线、颅顶等精细五官微调
- **自动美体塑形**：AI 塑形（全身瘦身/程度增强）、增高、长腿（大腿/小腿独立调节）、小头、天鹅颈、直角肩、肩宽、丰胸/挺胸、瘦手臂/瘦腰/美臀/瘦腿、孕妇护腹
- **手动液化**：推挤、左推、平滑、旋转、收缩、膨胀、重建、冻结与解冻保护区（支持按人脸/五官/人物/背景一键生成保护蒙版）
- **污点修复与图章**：污点修复、修补画笔、多混合模式仿制图章（Alt 取样，支持原图对比与分屏预览）

### ✨ 全量人像美颜
内置 10 大分区本地离线 AI 精修、实时 GPU 美颜着色器与妆容叠加能力，支持单人精准隔离、实时低延迟滑块交互与一键搜索/`已调整`筛选（详见下表）。

</td>
</tr>
</table>

---

## 人像美颜

| 分类 | 支持的本地 AI 精修、GPU 美颜与美型功能（全部支持无级调节与双击归零） |
|---|---|
| **祛除瑕疵与纹路** | 祛斑祛痘（多头祛痘/祛斑/质感保留）、祛痣、祛油光、黑眼圈、祛眼袋（卧蚕保留）、祛法令纹（左右独立）、抬头纹、鱼尾纹、川字纹、木偶纹、唇周纹、表情纹、泪沟纹、褶皱纹、去眼镜反光、颈纹、双下巴（含阴影/程度）、胡须淡化（含保护）、妆容减淡 |
| **皮肤质感与肤色** | 质感磨皮、面部中性灰磨皮、身体中性灰磨皮、手部中性灰、面部/身体肤色统一、肤色美白、肤色红润、立体高光/阴影、水润光泽、自定义肤色吸管、全局妆容保护 |
| **身体与手足精修** | 身体祛痘、深层祛痘、祛副乳、手部祛青筋、足部祛青筋、祛妊娠纹、祛纹身、锁骨增强、下颌线增强 |
| **眼部、唇齿与妆容** | 眼睛去红血丝、眼白提亮、亮眼、卧蚕提亮、AI 双眼皮、眼神光预设、牙齿修复、牙齿美白/祛黄、主题妆容、口红色号、腮红、修容、眼妆增强 |
| **智能美发与服装** | 去碎发、发丝柔顺、发丝光泽、白发覆盖、发缝填补、发色统一与换色预设；服装粗皱平整、服装细节祛皱（支持上下装分别调节） |
| **面部与全身美型** | 30+ 项面部五官精细美型（含左右独立调节）与 20+ 项全身比例塑形，多人照片支持按 `全部人物` / `人物 #1..#4` 精准隔离生效 |

---

## 未来功能规划

- **高精度复杂场景生成式消除（扩展包）**：面向大面积复杂建筑与强地面投影场景的可选扩散消除高精度模型包
- **AI 仿色**：导入参考样片一键迁移影调与色彩风格，自动匹配人物肤色与氛围
- **内置影楼与胶片滤镜包**：内置影楼人像、清新人像、胶片模拟与黑白纪实等多套精选预设与滤镜
- **跨平台桌面安装包认证**：完善 macOS（Apple Silicon）与 Windows（x64）签名安装包与加速后端实机验收

---

## 下载安装

前往 **[GitHub Releases](../../releases)** 下载对应平台的**开箱即用完整包**（已内置全部本地 AI 模型、ONNX Runtime 与 LibRaw 动态库，解压后直接运行 `pm-desktop` 即可，无需手动下载模型）：

| 平台 | 发布包 | 渲染与 AI 加速 |
|---|---|---|
| **Linux (x64)** | `PixelMaster-<version>-linux-x64.tar.gz` | Vulkan 渲染 · CUDA / CPU 推理（实机与双卡性能已完整验证） |
| **macOS (Apple Silicon)** | `PixelMaster-<version>-macos-arm64.tar.gz` | Metal 渲染 · CoreML / CPU 推理（Actions 自动构建打包） |
| **Windows (x64)** | `PixelMaster-<version>-windows-x64.zip` | DirectX 12 / Vulkan 渲染 · CUDA / CPU 推理（Actions 自动构建打包） |

> 桌面端 AI 推理默认 `Auto`：Linux/Windows 优先尝试与渲染显卡匹配的 CUDA，macOS 尝试 CoreML，加速后端不可用时自动回退 CPU；设置 `PM_AI_CPU=1` 可强制 CPU 推理而不改变 wgpu 图像渲染后端。Linux 运行需具备可用 Vulkan 驱动与图形会话（X11/Wayland），建议安装 `fontconfig` 及 Noto Sans CJK 中文字体。

---

## 开发者快速开始

核心技术栈：**Rust + egui + winit**（原生界面）+ **wgpu / WGSL**（GPU 图像引擎）+ **ONNX Runtime**（本地 AI 推理）+ **LibRaw**（RAW 解码）。

### 1. 环境准备
安装稳定版 **Rust** 与系统构建依赖：
- **Ubuntu / Debian**：
  ```bash
  sudo apt install python3 build-essential cmake nasm pkg-config clang libclang-dev \
    libraw-dev libssl-dev libwayland-dev libxkbcommon-dev libx11-dev libxcb1-dev
  ```
- **macOS**：`brew install libraw llvm pkgconf cmake`
- **Windows (x64)**：安装 Visual Studio C++ 构建工具、LLVM（`libclang`）、CMake、NASM 与 LibRaw 0.22.3（配置 `LIBRAW_DIR` 与 `LIBCLANG_PATH`）。

### 2. 下载模型（开源免 Hash 校验，即放即用）
基础调色无需模型；人像识别与美颜模型可从 Hugging Face [**`chocotan2026/pixelmaster`**](https://huggingface.co/chocotan2026/pixelmaster) 获取：

```bash
hf download chocotan2026/pixelmaster --local-dir .
```

运行时不再对本地 `.onnx` 模型做阻塞式文件体 SHA-256 校验，开发者可直接替换或升级本地模型文件（并自动通过文件元数据戳刷新 `.ort` 优化图缓存）。程序默认优先读取可执行文件旁的 `models/`，其次读取仓库根目录 `models/`：

```text
models/
├── pretrained/face/scrfd_2.5g_bnkps.onnx
├── pretrained/face/landmark_2d106.onnx
├── pretrained/face/yolov8n_pose.onnx
├── custom/face_parsing_segnext22_det_v2.onnx
├── custom/body_parsing_v5_base.onnx
├── retouch/*.onnx
└── onnxruntime-gpu/lib/libonnxruntime.so 及其配套动态库
```

常用环境变量：
- `PM_MODELS`：自定义基础模型根目录
- `PM_RETOUCH_MODELS`：指向包含 `retouch/` 子目录的精修模型父目录（使用 `--features local-retouch` 时默认指向 `ml/exports`）
- `ORT_DYLIB_PATH`：指定 `libonnxruntime` 动态库路径
- `PM_AI_CACHE_DIR`：自定义 AI 分析与 `.ort` 优化图缓存目录（默认 `$XDG_CACHE_HOME/pixelmaster-native/ai/`）
- `PM_DESKTOP_VSYNC=1` / `PM_DESKTOP_TRACE=1`：开启同步呈现或实时帧计时日志

### 3. 构建并启动

```bash
# 标准构建并启动
cargo run --release --locked

# 启用本地 ml/exports 全部精修模型路径启动
cargo run --release --locked --features local-retouch

# 指定照片目录或原生工程文件启动
cargo run --release --locked -- /path/to/photos
cargo run --release --locked -- '/path/to/项目.pmn'

# 生成全量开箱即用包（含 ONNX Runtime 与 HF 完整模型）
python3 scripts/package-desktop.py dev-local --bundle-models

# 生成快速无模型开发包
python3 scripts/package-desktop.py dev-local --no-bundle-models
```

### 4. 常用快捷键

| 快捷键 | 作用 |
|---|---|
| `Ctrl + O` / `Ctrl + S` / `Ctrl + E` | 导入图片 / 保存 `.pmn` 工程 / 导出 |
| `Ctrl + Z` / `Ctrl + Shift + Z` | 撤销 / 重做 |
| `Ctrl + 0` / `Ctrl + 1` / `Ctrl + ±` | 适应窗口 / 100% 原始尺寸 / 缩放 |
| `Ctrl + Shift + S` | 跨照片同步调色与曲线配置 |
| `C` / `E` / `O` / `[` `]` / 按住 `\` | 裁剪构图 / 聚焦曝光滑杆 / 蒙版红膜 / 画笔大小 / 按住查看原图 |

---

## 模型训练与架构

- **原生工作区架构**：根目录 `Cargo.toml` 统一组织 `rust/` 下的 7 个核心 crate：
  - `pm-render-contract`：单源语义、WGSL ABI 常量生成、数学/几何/HDR 契约
  - `pm-cache`：无损 `FileStamp`、`SmallLru` / `ByteBudgetLru` / `WeakOwnerCache` 与持久化存储
  - `pm-domain` & `pm-engine`：RAW 解码、DCP 色彩配置、工程/历史与 CPU 参考路径
  - `pm-gpu-engine`：wgpu/WGSL 渲染管线（含编译期 ABI 注入与有界分块导出）
  - `pm-ai`：ONNX Runtime 分析与精修执行层（静态单表描述符、`ort-cache-v4` 并发安全缓存与面部/人体形变网格）
  - `pm-sdk`：无头会话、多阶段声明式注册表与策略合成层
  - `pm-desktop`：egui/winit 原生桌面工作台（详见 [照片会话与工具接入](docs/technical/ui-sessions.md)）
- **模型训练与导出**：通用训练入口、各模型方法/接口说明与公开数据获取指引见 [**`ml/README.md`**](ml/README.md)；项目目录规范与提交边界见 [**`AGENTS.md`**](AGENTS.md)。
- **历史 Electron 归档**：旧版 Electron 桌面端、CLI 与多语言 SDK 见 [**`electron-old/README.md`**](electron-old/README.md)。

---

## 开源协议

本项目源代码采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**；算法与图标的补充许可见 [algorithm-MIT.txt](docs/technical/licenses/algorithm-MIT.txt) 与 [icons-ISC.txt](docs/technical/licenses/icons-ISC.txt)。源码仓库不附带模型权重，单独获取的模型按各自上游条款使用。

运行时涉及的 **4 个第三方开源预训练模型**（共 51 MB）均保留各自原有上游协议与条款：

| 模型文件 | 大小 | 用途 | 上游项目 | 原有协议 / 条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.2 MB | 人脸检测 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `landmark_2d106.onnx` | 4.9 MB | 人脸关键点 | [InsightFace (2d106det)](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `yolov8n_pose.onnx` | 13 MB | 人体姿态检测 | [Ultralytics YOLOv8-Pose](https://github.com/ultralytics/ultralytics) | **AGPL-3.0**（或 Ultralytics 商业授权） |
| `rawnind_bayer.onnx` | 30 MB | Bayer RAW 降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |
