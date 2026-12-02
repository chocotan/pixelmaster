<h1 align="center">PixelMaster Studio</h1>

<p align="center">
  <b>开源本地 AI 人像精修与 RAW 调色工作台</b><br>
  支持 Linux、macOS 与 Windows · 全本地离线运行 · 提供桌面端、CLI 与多语言 SDK
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/HuggingFace-47%20Models%20(~1.03%20GB)-ffd21e?style=flat-square&logo=huggingface&logoColor=black"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-2b2b34?style=flat-square">
  <img alt="Tech Stack" src="https://img.shields.io/badge/Stack-Rust%20%C2%B7%20Halide%20%C2%B7%20ONNX%20Runtime%20%C2%B7%20Electron-ee2b5b?style=flat-square">
</p>

<p align="center">
  <a href="#核心功能">核心功能</a> ·
  <a href="#下载安装">下载安装</a> ·
  <a href="#开发者快速开始">开发者构建</a> ·
  <a href="#模型训练与-sdk">模型训练与 SDK</a> ·
  <a href="#开源协议">开源协议</a>
</p>

---

## 核心功能

<table>
<tr>
<td width="50%" valign="top">

### 🎨 RAW 显影与调色
支持主流相机 RAW 格式解码与相机配置文件（DCP），内置基础影调、曲线、HSL、三轮色彩分级、点颜色、黑白混合、镜头矫正与 AI RAW 降噪。

### 🧬 人像美形与手动修复
提供自动五官微调与美体塑形；内置手动液化（推拉、旋转、膨胀、褶皱、冻结保护）、智能祛污点、修复画笔与仿制图章。

</td>
<td width="50%" valign="top">

### ✨ 本地 AI 人像精修（41 项）
覆盖面部肤质磨皮与中性灰、斑痘与多部位皱纹淡化、全身与手部精修（去青筋/中性灰/副乳）、眼唇美牙、智能美发，以及服装祛皱与去脏污，全部离线运行。

### 🎭 智能蒙版与批量工作流
自动识别画面人物并按部位生成局部调色蒙版（人脸、身体、五官、头发、服装、背景），支持自定义画笔与渐变蒙版；提供多图工程管理、评星选片、跨照片配置同步 / 自动同步与批量导出。

</td>
</tr>
</table>

---

## 下载安装

前往 **[GitHub Releases](../../releases)** 下载安装包（已内置全部 47 个运行模型，开箱即用）：

| 平台 | 桌面安装包 | 命令行工具（CLI） |
|---|---|---|
| **Linux (x64)** | `.AppImage` / `.deb` | `PixelMaster-CLI-*-linux-x64.tar.gz` |
| **macOS (Apple Silicon)** | `.dmg` / `.zip` | `PixelMaster-CLI-*-macos-arm64.tar.gz` |
| **Windows (x64)** | `.exe` / `.zip` | `PixelMaster-CLI-*-windows-x64.zip` |

> 支持纯 CPU 运行；有 NVIDIA GPU（CUDA）时自动启用硬件加速。

---

## 开发者快速开始

核心技术栈：**Rust** + **Halide**（图像处理）+ **ONNX Runtime**（本地 AI 推理）+ **LibRaw**（RAW 解码）+ **Electron / React / TypeScript**（桌面端）。

### 1. 环境准备
安装 **Rust**（stable）、**Node.js 22+**、**pnpm 10+** 及系统构建依赖：
- **Ubuntu / Debian**：`sudo apt install libraw-dev libclang-dev libturbojpeg0-dev pkg-config cmake nasm`
- **macOS**：`brew install libraw jpeg-turbo llvm cmake nasm`
- **Windows**：`vcpkg install libraw:x64-windows libjpeg-turbo:x64-windows` + `choco install nasm`

### 2. 下载模型
全部 47 个运行模型托管在 Hugging Face [**`chocotan2026/pixelmaster`**](https://huggingface.co/chocotan2026/pixelmaster)：

```bash
hf download chocotan2026/pixelmaster --local-dir .
```

### 3. 构建并启动

```bash
pnpm --dir electron install
pnpm run build
pnpm dev
```

---

## 模型训练与 SDK

- **模型训练与导出**：数据集规范、训练脚本与 ONNX 导出流程见 [**`ml/README.md`**](ml/README.md)
- **CLI 与多语言 SDK**：命令行工具、Node.js（`@pixelmaster/sdk`）与 C ABI 接入文档见 [**`sdk/README.md`**](sdk/README.md)

---

## 开源协议

本项目源代码与自研模型权重采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**。

运行时包含的 **4 个第三方开源预训练模型**（共 51 MB）均保留各自原有上游协议与条款：

| 模型文件 | 大小 | 用途 | 上游项目 | 原有协议 / 条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.2 MB | 人脸检测 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `landmark_2d106.onnx` | 4.9 MB | 人脸关键点 | [InsightFace (2d106det)](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `yolov8n_pose.onnx` | 13 MB | 人体姿态检测 | [Ultralytics YOLOv8-Pose](https://github.com/ultralytics/ultralytics) | **AGPL-3.0**（或 Ultralytics 商业授权） |
| `rawnind_bayer.onnx` | 30 MB | Bayer RAW 降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |
