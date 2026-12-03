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
  <a href="#人像美颜">人像美颜</a> ·
  <a href="#ai-模型质量与验收状态">模型清单与质量</a> ·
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
- **污点修复**：智能祛污点、修复画笔与多混合模式仿制图章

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

<!-- MODEL_STATUS_START -->
## AI 模型质量与验收状态

PixelMaster 内置 **43 个自研 ONNX 模型**（2 个语义分割 + 41 个人像/头发/身体/服饰精修，不含 4 个第三方检测/降噪基础模型）。

> **质量评级标准（人工实测打分）**：`>80` 🟢 **好** ｜ `70–80` 🔵 **良好** ｜ `50–70` 🟡 **一般** ｜ `<50` 🔴 **较差**
> **当前汇总**：🟢 好 (>80): **21** ｜ 🔵 良好 (70–80): **14** ｜ 🟡 一般 (50–70): **4** ｜ 🔴 较差 (<50): **3** ｜ ⏳ 待确认: **1** ｜ 🔄 v2训练中: **0**
> **注**：**牙齿美白 / 牙齿明度 / 牙齿祛黄**直接基于 `face_parsing_segnext22` 牙齿蒙版在图像管线中实时处理（当前实测效果良好，保留现有实现）；下表中的 `ycby` 为「牙齿边缘补齐」模型。

<details open>
<summary>展开 / 收起全部 43 个自研模型清单与实测评级</summary>

| # | 分类 | 模型标识 | 功能 | 质量评级 | 说明 |
|---:|---|---|---|---|---|
| 1 | 语义分割 | `body_parsing_convnext29` | 人体 29 类语义分割 | **🟢 好** | 实测通过（mIoU29 56.9%, 空洞 88.5%） |
| 2 | 语义分割 | `face_parsing_segnext22` | 人脸 22 类语义分割 | **🟢 好** | 实测通过 |
| 3 | 面部基础 | `blemish` | 面部祛痘祛斑 | **🟢 好** | 实测通过 |
| 4 | 面部基础 | `textured` | 质感磨皮 | **🟢 好** | 实测通过 |
| 5 | 面部基础 | `neutral_gray` | 面部中性灰磨皮 | **🟢 好** | 实测通过 |
| 6 | 面部基础 | `face_skin_unify` | 面部肤色统一 | **🟢 好** | 实测通过 |
| 7 | 面部精修 | `flw` | 祛法令纹 | **🔵 良好** | 5级下采样 16x16 全局感受野 + 2-pass 深度法令纹，额头零误触，用户实测验收 70 分 |
| 8 | 面部精修 | `eye_hxs` | 祛眼部红血丝 | **🔵 良好 (80分)** | v2.1 居中眼部实测效果不错，彻底保留纯神经网络版 |
| 9 | 面部精修 | `quzhi` | 去痣 | **🟢 好** | 实测通过 |
| 10 | 面部精修 | `qyg` | 面部去油光 | **🔵 良好 (80分)** | v3 去油效果很强但略过（右侧亮眼皮被压暗），运行期下调 stage_gain 至 0.85 并加眼睑软保护 |
| 11 | 面部精修 | `ttw` | 祛抬头纹 | **🟢 好** | 实测通过 |
| 12 | 面部精修 | `czw` | 祛川字纹 | **🟢 好** | 实测通过 |
| 13 | 面部精修 | `yzw` | 祛眼周纹 | **🟢 好** | 实测通过 |
| 14 | 面部精修 | `hyq` | 祛黑眼圈 | **🔵 良好** | 5级下采样 16x16 全局感受野 + 全量 3,100 张 3-pass，并配 Rust 眉上安全带归零保护，用户实测验收 75 分 |
| 15 | 面部精修 | `qyd` | 祛眼袋 | **🔵 良好 (70分)** | v2 提升明显，人工评分 70 分（良好） |
| 16 | 面部精修 | `qwc` | 祛卧蚕 / 眼睑修饰 | **🟢 好** | 实测通过 |
| 17 | 面部精修 | `cw` | 唇纹修整 | **🔵 良好 (80分)** | v2 提升明显，人工评分 80 分（良好） |
| 18 | 面部精修 | `mow` | 祛木偶纹 | **🟢 好** | 实测通过 |
| 19 | 面部精修 | `qhq` | 祛胡青 | **🔵 良好 (70分)** | v2 人工评分 70 分（良好，眉毛/发际线干净无误伤） |
| 20 | 面部精修 | `qhz` | 祛胡渣 | **🔵 良好 (70分)** | v3 512 整脸零眉毛误伤，人工评分 70 分（良好） |
| 21 | 面部精修 | `wg` | 五官光影 | **🟢 好** | 实测通过 |
| 22 | 面部精修 | `lk` | 轮廓光影 | **🟢 好** | 实测通过 |
| 23 | 面部精修 | `ycxc` | 牙齿祛瑕疵 | **🔵 良好 (80分)** | 人工评分 80 分（良好） |
| 24 | 面部精修 | `ycby` | 牙齿边缘补齐 | **⏳ 待确认** | 实际功能为「牙齿边缘补齐」（非牙齿美白；牙齿美白由独立着色管线实现），待按边缘补齐重新评估 |
| 25 | 智能美发 | `hair_gray` | 祛白发 | **🟢 好** | 效果很好 |
| 26 | 智能美发 | `qsf` | 祛碎发 | **🟡 一般 (60分)** | 人工评分 60 分（一般） |
| 27 | 智能美发 | `hair_smooth` | 头发柔顺 | **🔵 良好 (80分)** | 人工评分 80 分（良好） |
| 28 | 智能美发 | `hair_gloss` | 头发光泽 | **🔵 良好 (80分)** | 人工评分 80 分（良好） |
| 29 | 智能美发 | `hair_strand` | 发丝质感 | **🟢 好** | 实测通过 |
| 30 | 智能美发 | `hair_col_pos` | 发色均匀（亮部） | **🟢 好** | 实测通过 |
| 31 | 智能美发 | `hair_col_neg` | 发色均匀（暗部） | **🟢 好** | 实测通过 |
| 32 | 智能美发 | `hair_part` | 发缝填补 | **🟢 好** | 实测通过 |
| 33 | 身体手部 | `jw` | 祛颈纹 | **🟡 一般 (50分)** | v3 去颈纹提升但部分纹未清净且外溢到锁骨/胸口（FFHQ 训练图缺少胸口负样本） |
| 34 | 身体手部 | `sxb` | 祛双下巴 | **🟡 一般 (60分)** | v3 从 10 分提升到 60 分（一般）；画廊第2张发丝微弱波及是评测旧蒙版羽化所致，App 内用 v2 人体分割严格排除了头发 |
| 35 | 身体手部 | `furu` | 祛副乳 | **🔴 较差 (40分)** | 人工评分 40 分（较差，待后续进一步优化） |
| 36 | 身体手部 | `body_hlsmooth` | 身体高低频磨皮 | **🔵 良好 (80分)** | v2 纯身体高低频分离磨皮，人工评分 80 分（良好，从 0 分大幅翻身） |
| 37 | 身体手部 | `body_neutral_gray` | 身体中性灰磨皮 | **🟡 一般 (60分)** | 人工评分 60 分（一般） |
| 38 | 身体手部 | `body_blemish` | 身体去瑕疵 | **🔵 良好 (70分)** | 人工评分 70 分（良好） |
| 39 | 身体手部 | `body_blemish_deep` | 身体去瑕疵（深度） | **🔵 良好 (80分)** | 人工评分 80 分（良好） |
| 40 | 身体手部 | `hand_veins` | 手部去青筋 | **🔴 较差 (0分)** | 人工评定 0 分（暂不重训） |
| 41 | 身体手部 | `hand_neutral` | 手部中性灰 | **🔴 较差 (30分)** | 人工评分 30 分（较差，待后续优化） |
| 42 | 服装精修 | `clothes_coarse` | 衣服去褶皱（粗） | **🟢 好** | 实测通过 |
| 43 | 服装精修 | `clothes_detail` | 衣服去褶皱（细） | **🟢 好** | 实测通过 |

</details>
<!-- MODEL_STATUS_END -->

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

- **模型训练与导出**：全部 43 个模型的逐目录训练手册（`ml/models/<model_id>/README.md`）、公开数据集下载、预处理脚本、训练源码与可视化对比图评估工具见 [**`ml/README.md`**](ml/README.md)
  - 支持**纯开源 ComfyUI 合成成对图训练方案**：先用 ComfyUI 生成带目标症状的人像原图，再在 ComfyUI 中保持人物身份与构图一致生成对应的“已精修干净”目标图，直接组成 `inputs/` + `targets/` 成对数据集喂入 `ml/train/train_retouch_v2.py` 训练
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
