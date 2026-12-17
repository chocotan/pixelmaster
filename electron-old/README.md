> 历史 Electron 工作区。这里的命令以 `electron-old/` 为工作目录，旧版工作流仅作归档。当前主程序和发布方式请看[仓库根目录说明](../README.md)。模型、样片与构建产物不在 Git 内。

<h1 align="center">PixelMaster Studio</h1>

<p align="center">
  <b>开源本地 AI 人像精修与 RAW 调色工作台</b><br>
  当前交付验证 Linux · 全本地离线运行 · 提供桌面端、CLI 与多语言 SDK
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/HuggingFace-Models-ffd21e?style=flat-square&logo=huggingface&logoColor=black"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/Platform-Linux%20verified-2b2b34?style=flat-square">
  <img alt="Tech Stack" src="https://img.shields.io/badge/Stack-Rust%20%C2%B7%20wgpu%20%C2%B7%20ONNX%20Runtime%20%C2%B7%20Electron-ee2b5b?style=flat-square">
</p>

<p align="center">
  <a href="#效果演示">效果演示</a> ·
  <a href="#界面截图">界面截图</a> ·
  <a href="#核心功能">核心功能</a> ·
  <a href="#未来功能规划">未来功能</a> ·
  <a href="#下载安装">下载安装</a> ·
  <a href="#开发者快速开始">开发者构建</a> ·
  <a href="#模型训练与-sdk">模型训练与 SDK</a>
</p>

---

## 效果演示

<p align="center">
  <img src="docs/user/assets/retouch-before-after.gif" width="460" alt="PixelMaster Studio AI 人像精修前后对比（磨皮 / 祛法令纹 / 去红血丝 / 祛痘 / 牙齿美白 / 头发柔顺 / 衣服去褶皱）">
</p>
<p align="center">
  <sub>全本地离线 AI 精修实机输出（ComfyUI 原始待修人像 → PixelMaster Studio 实时渲染）：<b>祛斑祛痘 · 质感/中性灰磨皮 · 祛法令纹 · 眼部去红血丝 · 牙齿美白 · 头发柔顺 · 衣服去褶皱</b></sub>
</p>

## 界面截图

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/user/assets/screenshot-retouch.jpg" alt="PixelMaster Studio AI 人像美化工作台"><br>
      <sub><b>AI 人像美化工作台</b>（人脸/姿态自动分析 + 41 项局部精修）</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/user/assets/screenshot-mask.jpg" alt="PixelMaster Studio AI 人物语义蒙版与局部调色"><br>
      <sub><b>AI 人物语义蒙版与局部调色</b>（自动识别皮肤/五官/牙齿/头发/服饰）</sub>
    </td>
  </tr>
</table>

---

## 核心功能

<table>
<tr>
<td width="50%" valign="top">

### 🎨 基础调色
- 主流相机 RAW 解码与相机配置文件（DCP）、RAW 降噪
- 基础影调、白平衡、点曲线与区域曲线、直方图
- 8 色 HSL 混色器、三轮色彩分级、点颜色吸管微调、黑白混合、镜头矫正
- 多图工程管理、评星选片、跨照片配置同步 / 自动同步与批量导出

### 🎭 蒙版
- **AI 人物语义蒙版**：自动识别画面人物并分组，一键选中整人、面部皮肤、身体皮肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、服装、背景及亮/灰/暗调
- **自定义蒙版**：支持画笔、线性渐变、径向渐变、明度范围与颜色范围组合
- 每个蒙版图层均支持独立局部调色与局部曲线

</td>
<td width="50%" valign="top">

### 🧬 液化与修复
- **自动面部美形**：瘦脸、V 脸、颧骨、下颌、大小眼、眼距、开眼角、鼻翼/鼻梁、微笑嘴角、发际线、颅顶等五官微调
- **自动美体塑形**：全身瘦身、增高、长腿、小头、天鹅颈、直角肩、瘦手臂/瘦腰/美臀/瘦腿、孕妇护腹
- **手动液化**：向前/向左推拉、重建、旋转、褶皱、膨胀及冻结保护区
- **污点修复与 AI 消除**：智能祛污点、修复画笔、多混合模式仿制图章；内置 **AI 去杂物**（SAM 2 点击/框选精准吸附 + 自适应 LaMa 背景重建）与 **AI 一键去路人**（Depth Anything V2 景深 + 多人检测自动保护前景主角、批量消除背景路人）

### ✨ 人像美颜
内置 41 项全本地离线 AI 精修能力，按部位精准作用，保留自然皮肤质感与五官细节，支持 0–100 独立无级调节（详见下表）。

</td>
</tr>
</table>

---

## 人像美颜

| 分类 | 支持的本地 AI 精修功能（全部 0–100 独立调节） |
|---|---|
| **面部肤质** | 质感磨皮、面部中性灰、祛斑祛痘、面部肤色统一、AI 祛油光、妆容保护、祛痣 |
| **面部皱纹与结构** | 祛法令纹、抬头纹、鱼尾纹、眼袋、卧蚕保留、黑眼圈、川字纹、木偶纹、唇周纹、颈纹、双下巴、胡须淡化、祛红血丝 |
| **全身与手部** | 身体中性灰、身体高低频磨皮、身体祛痘、深层祛痘、副乳淡化、手部祛青筋、手部中性灰 |
| **眼唇美牙** | 眼睛去红血丝、眼神光、牙齿美白、牙齿提亮、牙齿祛黄、唇纹与唇色优化 |
| **智能美发** | 头发柔顺、发丝光泽、白发覆盖、发缝填补、去碎发 / 凌乱发丝、发色统一 |
| **服装与背景** | 服装精修祛皱、服装粗皱平整、去脏污、去灰尘 |

---

## 未来功能规划

- **高精度复杂场景生成式消除（扩展包）**：在现有极速本地去杂物/去路人基础上，提供可选扩散消除高精度模型包（应对大面积复杂建筑与强地面投影）
- **AI 仿色**：导入参考样片一键迁移影调与色彩风格，自动匹配人物肤色与氛围
- **修图预设**：支持一键套用人像精修与调色预设、批量同步及预设包导入导出
- **内置滤镜**：内置影楼人像、清新人像、胶片模拟与黑白纪实等多套精选调色滤镜
- **相机配置文件 / DCP 导入**：支持用户自定义导入 `.dcp` 相机色彩配置文件与机内直出色彩风格

---

## 下载安装

已有安装包见 **[GitHub Releases](../../releases)**。本轮新的渲染后端以 Linux 源码构建为准；源码提交不包含模型权重、训练材料或运行输出。

| 平台 | 本轮状态 |
|---|---|
| **Linux (x64)** | Vulkan 渲染、桌面端及 SDK 已实际验证，按下文构建 |
| **macOS / Windows** | 待验证，不作为本轮交付阻塞，不声称已通过 |

> 桌面端 AI 推理默认 Auto。Windows 优先尝试与渲染显卡匹配的 CUDA，再尝试当前 ONNX Runtime 支持的 DirectML；加速后端均无法初始化时使用 CPU。CUDA 需要兼容的驱动、CUDA 和 cuDNN 运行库，无需设置 `PM_CUDA_DEVICE_ID`。`PM_AI_CPU=1` 可强制使用 CPU 推理，不改变图像渲染后端。独立 SDK 和 CLI 默认使用 CPU 推理。Linux 默认使用 wgpu/Vulkan 渲染，需要可用的 Vulkan 设备。

---

## 开发者快速开始

核心技术栈：**Rust + wgpu/WGSL**（图像处理）+ **ONNX Runtime**（本地 AI 推理）+ **LibRaw**（RAW 解码）+ **Electron / React / TypeScript**（桌面端）。旧渲染进程与 AOT 构建链已退出生产路径。

### 1. 环境准备
安装 **Rust**（stable）、**Node.js 22+**、**pnpm 10+** 及系统构建依赖：
- **Ubuntu / Debian**：`sudo apt install python3 build-essential libjpeg-dev liblcms2-dev zlib1g-dev libclang-dev libturbojpeg0-dev pkg-config`
- **LibRaw 0.22.3**：Linux 运行 `python3 scripts/prepare-libraw.py`，Windows x64 运行 `python scripts/prepare-libraw.py`（打包脚本会自动执行），macOS 通过 Homebrew 安装或升级 `libraw`。脚本校验官方压缩包的 SHA-256，放在 `build/`，不覆盖系统库。离线构建时可预先放入 [官方](https://www.libraw.org/download) 的 `LibRaw-0.22.3.tar.gz` 或 `LibRaw-0.22.3-Win64.zip`。Windows 本地开发还需将脚本输出目录的 `bin` 加入当前进程的 `PATH`。
- 另需可用的 Vulkan 驱动；其他平台构建条件尚待验证。

### 2. 下载模型
运行模型可从 Hugging Face [**`chocotan2026/pixelmaster`**](https://huggingface.co/chocotan2026/pixelmaster) 单独获取；基础调色不要求先加载 AI 模型：

```bash
hf download chocotan2026/pixelmaster --local-dir .
```

运行 `pnpm models:verify` 可以检查本地文件完整性。带模型的安装包另需执行 `pnpm models:release-check`，按 `config/model-manifest.json` 的许可和摘要筛选文件，并核对精修预设的权重与报告。当前研究用途的模型和未完成审核的精修预设不能随安装包分发。需要生成无模型包时，在手动发布流程中关闭 `bundle_models`。

### 3. 构建并启动

```bash
pnpm --dir electron install
pnpm run build
pnpm dev
```

---

## 模型训练与 SDK

- **模型训练与导出**：通用训练入口、各模型的方法/接口说明与公共数据获取指引见 [**`ml/README.md`**](ml/README.md)。目录结构、数据准备、训练和提交边界统一见 [**`AGENTS.md`**](AGENTS.md)；权重、标签、运行产物及专用数据生成工具不随源码发布。
  - 成对精修数据需自行准备并核验对齐、掩码与授权，公开训练入口读取符合合同的输入和目标；方法说明不代表附带训练材料或全部模型训练链。
- **CLI 与多语言 SDK**：命令行工具、Node.js（`@pixelmaster/sdk`）与 C ABI 接入文档见 [**`sdk/README.md`**](sdk/README.md)

---

## 开源协议

本项目源代码采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**；本次源码不附模型权重，单独获取的模型按其发布条款使用。

运行时包含的 **4 个第三方开源预训练模型**（共 51 MB）均保留各自原有上游协议与条款：

| 模型文件 | 大小 | 用途 | 上游项目 | 原有协议 / 条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.2 MB | 人脸检测 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `landmark_2d106.onnx` | 4.9 MB | 人脸关键点 | [InsightFace (2d106det)](https://github.com/deepinsight/insightface/tree/master/alignment/coordinate_reg) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `yolov8n_pose.onnx` | 13 MB | 人体姿态检测 | [Ultralytics YOLOv8-Pose](https://github.com/ultralytics/ultralytics) | **AGPL-3.0**（或 Ultralytics 商业授权） |
| `rawnind_bayer.onnx` | 30 MB | Bayer RAW 降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |
