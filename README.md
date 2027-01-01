<p align="center">
  <a href="https://pixmaster.art/">
    <img src="website/favicon.svg" width="84" height="84" alt="PixelMaster Studio">
  </a>
</p>

<h1 align="center">PixelMaster Studio</h1>

<h3 align="center">你的 RAW 暗房，你的人像精修台，100% 运行在你的机器上。</h3>

<p align="center">
  <b>简体中文</b> ·
  <a href="README.en.md">English</a>
</p>

<p align="center">
  <b>基于 Rust 构建的开源无损 RAW 调色暗房与全本地 AI 人像精修工作台。</b><br>
  <code>wgpu</code> 原生 GPU 实时渲染 · ONNX Runtime 本地 AI 推理 · 零云端上传 · 零按张扣费与订阅。
</p>

<p align="center">
  <a href="https://www.rust-lang.org/"><img alt="Rust" src="https://img.shields.io/badge/Rust-1f1f24?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="https://wgpu.rs/"><img alt="wgpu" src="https://img.shields.io/badge/wgpu-Vulkan%20%C2%B7%20Metal%20%C2%B7%20DX12-1f1f24?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-1f1f24?style=flat-square"></a>
  <a href="https://github.com/chocotan/pixelmaster/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/chocotan/pixelmaster?style=flat-square&color=e83e6b&labelColor=1f1f24"></a>
  <a href="https://pixmaster.art/"><img alt="Website" src="https://img.shields.io/badge/Website-pixmaster.art-e83e6b?style=flat-square"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Hugging Face Models" src="https://img.shields.io/badge/HuggingFace-Models-1f1f24?style=flat-square&logo=huggingface&logoColor=ffd21e"></a>
</p>

<br>

<p align="center">
  <img src="website/assets/screenshot-retouch.jpg" width="100%" alt="PixelMaster Studio 原生人像精修工作台界面">
  <br>
  <sub><i>PixelMaster Studio Linux 原生实机运行 — 自动多人分析与部位级 0–100 全本地无级人像精修。</i></sub>
</p>

<table width="100%">
  <tr>
    <td width="50%" valign="top" align="center">
      <h3>下载 PixelMaster Studio</h3>
      <p>开箱即用的 <b>Linux</b>、<b>macOS (Apple Silicon)</b> 与 <b>Windows</b> 发布包，内置 ONNX Runtime 与已校验本地模型。</p>
      <strong><a href="https://github.com/chocotan/pixelmaster/releases/latest">获取最新版本 →</a></strong>
    </td>
    <td width="50%" valign="top" align="center">
      <h3>官网与技术文档</h3>
      <p>了解暗房架构、多模型推理管线、公开数据集边界与模型接口说明。</p>
      <strong><a href="https://pixmaster.art/">访问官网 pixmaster.art →</a></strong> &nbsp;·&nbsp; <strong><a href="docs/README.md">阅读文档 →</a></strong>
    </td>
  </tr>
</table>

<p align="center">
  <a href="#完整原生-raw-暗房">RAW 暗房</a> ·
  <a href="#影楼级全本地-ai-人像精修">AI 人像精修</a> ·
  <a href="#实机效果对比">效果对比</a> ·
  <a href="#看得懂人物与场景的语义蒙版">语义蒙版</a> ·
  <a href="#液化美型与智能消除">液化与消除</a> ·
  <a href="#原生极速隐私优先">性能与隐私</a> ·
  <a href="#下载安装">下载安装</a> ·
  <a href="#从源码构建">源码构建</a> ·
  <a href="#开源协议与致谢">开源协议</a>
</p>

---

## 完整原生 RAW 暗房

PixelMaster Studio 首先是一套面向真实拍摄工作流的无损 RAW 暗房：原始文件永不被改动，所有调色与影调计算均运行在场景线性 `wgpu` GPU 管线上。

<table>
<tr>
<td width="50%" valign="top">

### ☀️ 光影与双引擎 RAW 解码
**曝光、对比度、高光、阴影、白色、黑色**、实时直方图、区域曲线与 RGB/分通道点曲线。**LibRaw + Rawler** 双解码引擎覆盖主流 Bayer RAW、富士 X-Trans、Apple ProRAW JPEG-XL DNG、LinearRaw 与 DNG Stage-2 `OpcodeList2/GainMap`，支持自定义 **`.dcp`** 相机配置、**Lightroom `.xmp` 预设导入**与 **HDR EXR** 高动态输出。

### 🎨 色彩、AI 追色与 3D 打光
Ohno 黑体白平衡与吸管、**8 色 HSL 混色器**、**三轮色彩分级**、**点颜色**微调与黑白混合；内置**离线空间语义 AI 追色**（自参照严格零漂移）与 **3D 法线人像重打光**，自由塑造主光、补光与轮廓光氛围。

</td>
<td width="50%" valign="top">

### ✨ 物理光学、X-Trans/Bayer AI 降噪与 2.5D 虚化
集成 **Lensfun** 镜头畸变/暗角矫正、无档案镜头**自动横向色差拟合**、自动水平与透视裁剪；支持 **RawNIND** Bayer RAW 降噪与**富士 X-Trans 联合 AI 去马赛克降噪**，以及基于单目深度的 **GPU 2.5D 光学镜头虚化**。

### ⚡ 5K 极速选片、批导出与无头 CLI
原生 **`.pmn`** 多图工程、**5,000+ 张级**胶片带高速看图选片与离线 AI 质量筛选、跨照片参数同步（`Ctrl+Shift+S`）、6 GB 显存即可稳定导出亿像素成片的多线程批量导出（支持 Display P3 / Adobe RGB / 目标体积上限 / 画框水印），并提供 **`pm-cli` 无头命令行工具**。

</td>
</tr>
</table>

---

## 影楼级全本地 AI 人像精修

传统商业人像修图软件通常按张扣费并要求上传客片到云端。PixelMaster Studio 将一整套人像精修能力**完整放进本地显卡与 CPU** —— 无需联网、不限量使用，支持多人合照最多 **4 人独立隔离**、**0–100** 连续滑杆、双击归零与即时原图对比。

### 实机效果对比

<table width="100%">
  <thead>
    <tr>
      <th width="33%">原图</th>
      <th width="33%">PixelMaster Studio（本地输出）</th>
      <th width="34%">动态前后对比</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="website/assets/demo-before.jpg" width="100%" alt="未精修原图"></td>
      <td align="center"><img src="website/assets/demo-after.jpg" width="100%" alt="PixelMaster Studio 本地离线精修输出"></td>
      <td align="center"><img src="website/assets/retouch-before-after.gif" width="100%" alt="PixelMaster Studio 祛斑祛痘、磨皮、祛皱、眼部去红血丝、牙齿美白、美发与服装祛皱前后对比"></td>
    </tr>
  </tbody>
</table>

<p align="center">
  <sub><i>100% 本机离线实时输出：祛斑祛痘 · 质感/中性灰磨皮 · 祛法令纹 · 眼部去红血丝 · 牙齿美白 · 头发柔顺 · 衣服祛皱。</i></sub>
</p>

- **祛除瑕疵与纹路** — 祛斑祛痘、祛痣、祛油光、去黑眼圈、祛眼袋（保留卧蚕）、统一面部 8 区去皱、去唇纹、去颈纹、去双下巴、双阶段眼镜祛反光（带佩戴门控）、胡渣/嘴角青黑淡化、妆容减淡。
- **皮肤质感与肤色** — 质感磨皮、面部/身体/手部中性灰磨皮、面部与身体肤色统一、立体轮廓与五官光影、美白红润与自定义肤色吸管。
- **眼部、唇齿与妆容** — 眼睛去红血丝、眼白净化、亮眼、眼神光预设、双阶段 AI 双眼皮、AI 补牙、牙齿祛瑕疵、牙齿边缘补齐、牙齿美白与主题妆容叠加。
- **智能美发、身体与服装** — 去碎发、双阶段头发柔顺、发丝光泽、白发覆盖、发缝填补、发色统一；身体祛痘、祛副乳、锁骨与下颌线增强、手部与足部去青筋、祛妊娠纹、AI 祛纹身，以及**双阶段服装去褶**（抚平折痕的同时保留织物纹理、印花与纽扣）。

<details>
<summary><strong>展开查看全部本地 AI 人像精修与美型清单</strong></summary>

<br>

| 分类 | 本地 AI 模型、GPU 着色器与美型覆盖范围 |
|---|---|
| **祛除瑕疵与纹路** | 祛斑祛痘、祛痣、祛油光、去黑眼圈、祛眼袋（卧蚕保留）、统一面部 8 区去皱（抬头/川字/鱼尾/鼻背/法令/脸颊/木偶/唇周）、去唇纹、去颈纹、去双下巴、双阶段眼镜祛反光（带佩戴门控）、胡渣/嘴角青黑淡化、妆容减淡 |
| **皮肤质感与肤色** | 质感磨皮、面部中性灰（平整/立体双模型）、身体中性灰、手部中性灰、面部/身体肤色统一、肤色美白/红润、面部轮廓与五官立体光影、水润光泽、自定义肤色吸管 |
| **身体与手足精修** | 身体祛痘、祛副乳、手部去青筋、足部去青筋、祛妊娠纹、AI 祛纹身、AI 锁骨增强、多视角下颌线增强 |
| **眼部、唇齿与妆容** | 眼睛去红血丝、眼白净化、亮眼、卧蚕提亮、双阶段 AI 双眼皮（生成/预处理）、眼神光预设、AI 补牙、牙齿祛瑕疵、牙齿边缘补齐、牙齿美白、主题妆容与唇/腮红/修容叠加 |
| **智能美发与服装** | 去碎发（人物区域与外缘）、双阶段头发柔顺、发丝光泽、白发覆盖、发缝填补、发色统一与压暗；双阶段服装去褶（结构引导 + 细节修复） |
| **面部与全身美型** | 脸部流畅位移场、瘦脸、V 脸、颧骨、下颌角、眼/鼻/嘴/发际线微调；AI 全身塑形位移场、条件路由与 11 类局部美体（增高、长腿、小头、天鹅颈、直角肩、瘦手臂/腰/腿、孕妇护腹） |

</details>

---

## 看得懂人物与场景的语义蒙版

<p align="center">
  <img src="website/assets/screenshot-mask.jpg" width="100%" alt="PixelMaster Studio 人物语义蒙版与局部调色">
  <br>
  <sub><i>自动识别人物部位、头发与场景元素，每个蒙版图层独立驱动 GPU 局部调色。</i></sub>
</p>

- **人物、发丝与场景自动解析**：26 通道面部语义分割、29 类人体与四任务解析（支持远景小占比人物自动局部放大重解析）、发丝边缘精细抠图、人物角色/年龄段识别，以及 12 类环境场景与宠物分割。
- **多人独立槽位**：合照自动区分最多 **4 个人物槽位**，一键隔离整人、面部/身体皮肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、服装、天空、宠物或背景。
- **自由组合与 GPU 局部调色**：AI 语义蒙版可与画笔、线性/径向渐变、明度范围、颜色范围自由加/减/交集组合，每个图层均拥有独立的局部影调、局部 HSL 与局部曲线。

---

## 液化、美型与智能消除

<table>
<tr>
<td width="50%" valign="top">

### 🪞 原生 GPU 液化与自动美型
- `wgpu` 实时网格液化：支持**推挤、左推、平滑、旋转、收缩、膨胀、重建**，并可一键开启人脸、五官、人物或背景**冻结保护**。
- **30+ 项面部微调**（含左右独立控制）与 **20+ 项全身比例塑形**，多人合照按槽位独立生效。

</td>
<td width="50%" valign="top">

### 🪄 修复画笔与智能消除
- 经典**污点修复**、**泊松无缝修复画笔**与多混合模式**仿制图章**。
- 集成 **SAM 2** 点选吸附选物、**LaMa** 结构重建与 **Depth Anything V2** 辅助去背景路人。

</td>
</tr>
</table>

---

## 原生、极速、隐私优先

- **纯原生桌面端**：基于 **Rust + egui + winit** 与 **wgpu**（Linux Vulkan / macOS Metal / Windows DirectX 12 & Vulkan），轻量低内存、即时响应。
- **自适应本地加速**：AI 推理默认 `Auto` 模式，Linux / Windows 自动匹配 CUDA、macOS 尝试 CoreML，加速后端不可用时无感回退多线程 CPU；设置 `PM_AI_CPU=1` 可强制纯 CPU 推理同时保留 GPU 渲染。
- **100% 本地离线**：免注册、免登录、无云端上传、无按张计费、无遥测收集，所有 RAW 客片始终留在你的本地硬盘。

---

## 当前状态

PixelMaster Studio 处于高速迭代期并持续发布版本：

- **Linux (x64)** 为主力实机持续验收平台（Vulkan 渲染 + CUDA / CPU 推理）。
- **macOS (Apple Silicon)** 与 **Windows (x64)** 发布包由 GitHub Actions 在每次发版自动构建，默认已内置 ONNX Runtime 与经校验的本地模型。
- RAW 解码、色彩分级、语义蒙版、GPU 液化、智能消除、本地 AI 追色与人像精修核心链路均已全本地可用。

---

## 下载安装

前往 **[GitHub Releases](https://github.com/chocotan/pixelmaster/releases)** 获取对应平台的开箱即用发布包（附带 `SHA256SUMS.txt`，内置 ONNX Runtime 与已校验本地模型，无需另行下载）：

| 平台 | 发布归档 | 渲染与 AI 后端 | 当前状态 |
|---|---|---|---|
| **Linux (x64)** | `PixelMaster-<version>-linux-x64.AppImage` | Vulkan · CUDA / CPU | 实机完整验证 |
| **macOS (Apple Silicon)** | `PixelMaster-<version>-macos-arm64.tar.gz` | Metal · CoreML / CPU | CI 自动构建 |
| **Windows (x64)** | `PixelMaster-<version>-windows-x64.zip` | DX12 / Vulkan · CUDA / CPU | CI 自动构建 |

Linux 赋予执行权限后直接启动（无 FUSE 环境可加 `--appimage-extract-and-run`）：

```bash
chmod +x PixelMaster-*-linux-x64.AppImage && ./PixelMaster-*-linux-x64.AppImage
```

> Linux 运行需具备可用 Vulkan 驱动与图形会话（X11 / Wayland），建议安装 `fontconfig` 及 Noto Sans CJK 中文字体。

---

## 从源码构建

需要稳定版 **Rust**、**LibRaw** 及平台基础编译工具：

```bash
# 1. 克隆仓库
git clone https://github.com/chocotan/pixelmaster.git
cd pixelmaster

# 2. （可选）从 Hugging Face 获取全套本地 AI 模型
hf download chocotan2026/pixelmaster --local-dir .

# 3. 编译并启动桌面端
cargo run --release --locked
```

基础 RAW 解码、全局调色、裁剪与手工画笔无需下载模型即可运行。

<details>
<summary><strong>系统依赖、常用构建/打包命令、模型目录与环境变量</strong></summary>

### 系统依赖
- **Ubuntu / Debian**：
  ```bash
  sudo apt install python3 build-essential cmake nasm pkg-config clang libclang-dev \
    libraw-dev libssl-dev libwayland-dev libxkbcommon-dev libx11-dev libxcb1-dev \
    libxkbcommon-x11-0 libx11-xcb1 libxcursor1 libxi6
  ```
- **macOS**：
  ```bash
  brew install libraw llvm pkgconf cmake
  ```
- **Windows (x64)**：安装 Visual Studio C++ 构建工具、LLVM（`libclang`）、CMake、NASM 与 LibRaw（配置 `LIBRAW_DIR` 与 `LIBCLANG_PATH`）。

### 常用命令
```bash
# 启用本地精修清单启动，或直接指定照片目录 / .pmn 工程启动
cargo run --release --locked --features local-retouch
cargo run --release --locked -- /path/to/photos
cargo run --release --locked -- '/path/to/项目.pmn'

# 使用无头 CLI 查看元数据、单张渲染或批量套用 .xmp 预设导出
cargo run --release --locked -p pm-cli -- info photo.arw
cargo run --release --locked -p pm-cli -- render photo.arw -o out.jpg --color-space p3 --max-kb 2048
cargo run --release --locked -p pm-cli -- batch ./raws ./exports --preset film.xmp

# 运行工作区单向依赖、管线缓存、双语翻译与着色器基线门禁
cargo run -p xtask -- baseline-run

# 校验发布模型清单与 SHA-256 锁定
python3 scripts/fetch-release-models.py --dry-run

# 打包完整开箱即用发布包 / 轻量无模型开发包
python3 scripts/package-desktop.py dev-local --bundle-models
python3 scripts/package-desktop.py dev-local --no-bundle-models
```

### 模型目录与环境变量
程序优先读取可执行文件旁的 `models/`，其次读取仓库根目录 `models/`（路径映射由 [`config/model-paths.json`](config/model-paths.json) 管理，SHA-256 校验锁定在 [`config/model-manifest.json`](config/model-manifest.json)、[`config/local-retouch.json`](config/local-retouch.json) 与 [`scripts/fetch-release-models.py`](scripts/fetch-release-models.py)）：

```text
models/
├── pretrained/
│   ├── face/scrfd_2.5g_bnkps.onnx
│   ├── person/{person_detector_dfine_s_obj2coco_fp16_folded.onnx, pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx}
│   ├── raw/{rawnind_bayer.onnx, xtrans-fast.onnx, xtrans-best.onnx}
│   ├── inpaint/{inpaint_lama.onnx, sam2_hiera_tiny_encoder.onnx, sam2_hiera_tiny_decoder.onnx}
│   └── depth/depth_anything_v2_small.onnx
├── custom/
│   ├── {face_parser, body_parser, matting_refine, person_role, scene_pet_seg}.onnx
│   ├── {pm_landmark_142, pm_landmark_ext52, ai_color_match}.onnx
│   └── {face_fluency_flow, body_condition, body_shaping, body_shaping_local}.onnx + *.template.bin
├── retouch/
│   └── *.onnx + 配套 *.onnx.export.json / *.template.{bin,json}
└── onnxruntime-gpu/lib/libonnxruntime.so（按平台可选）
```

| 环境变量 | 作用 |
|---|---|
| `PM_MODELS` / `PM_RETOUCH_MODELS` | 覆盖基础模型根目录 / 包含 `retouch/` 的精修模型父目录 |
| `ORT_DYLIB_PATH` | 显式指定 `libonnxruntime` 动态库路径 |
| `PM_AI_CACHE_DIR` | 自定义 AI 分析与 `.ort` 优化图缓存目录 |
| `PM_AI_CPU=1` | 强制 AI 使用 CPU 推理（保留 `wgpu` GPU 渲染） |
| `PM_DESKTOP_VSYNC=1` / `PM_DESKTOP_TRACE=1` | 开启 VSync 同步或输出实时帧计时日志 |

</details>

<details>
<summary><strong>常用快捷键</strong></summary>

<br>

| 快捷键 | 作用 |
|---|---|
| `Ctrl + O` / `Ctrl + S` / `Ctrl + E` | 导入图片 / 保存 `.pmn` 工程 / 导出 |
| `Ctrl + Z` / `Ctrl + Shift + Z`（或 `Ctrl + Y`） | 撤销 / 重做 |
| `Ctrl + 0` / `Ctrl + 1` / `Ctrl + ±` | 适应窗口 / 100% 原始尺寸 / 缩放 |
| `Ctrl + Shift + S` | 跨照片同步调色与曲线配置 |
| `←` / `→` | 切换上一张 / 下一张照片 |
| `C` / `E` / `O` / `[` `]` | 构图裁剪 / 聚焦曝光滑杆 / 蒙版红膜 / 调整笔刷大小 |
| 按住 `\` / `Enter` / `Esc` | 按住查看原图 / 确认工具或构图 / 取消当前操作 |

</details>

<details>
<summary><strong>工作区架构与模型训练文档</strong></summary>

### 原生 Rust 工作区（10 个 Crate）

```text
  RAW / Image / .pmn / .xmp
         │
         ▼
  pm-domain · pm-engine · pm-cache    ── 双引擎 RAW 解码、DCP/XMP/光学模型、工程与 9 分区缓存
         │
         ▼
  pm-render-contract · pm-gpu-engine  ── 单源 WGSL ABI、零回读 Direct-GPU 视口、2.5D 虚化/打光与分块导出
         │
         ▼
  pm-ai                               ── ONNX Runtime 推理池、多模态语义分析、AI 降噪与形变求解
         │
         ▼
  pm-sdk                              ── 无 GUI 依赖的无头照片会话、57 阶段精修与导出编排
         │
     ┌───┴────┐
     ▼        ▼
  pm-desktop  pm-cli                  ── 原生 egui/winit 暗室工作台 & 无头批处理 CLI（xtask 负责架构与质量门禁）
```

- **九大技术白皮书（[`docs/README.md`](docs/README.md)）**：
  1. [系统总架构、单源 WGSL ABI 与无头会话引擎](docs/technical/architecture.md)
  2. [双引擎场景线性 RAW、X-Trans/Bayer AI 降噪与色彩光学](docs/technical/raw-and-color-science.md)
  3. [零回读 Direct-GPU 渲染、L3 增量传递、2.5D 特效与亿像素导出](docs/technical/gpu-rendering-and-export.md)
  4. [多人检测配准、512px 测地归属切分与全场景语义蒙版](docs/technical/multi-person-and-masking.md)
  5. [57 阶段本地 AI 人像精修 DAG、双网协同与高低频肤质引擎](docs/technical/portrait-retouch-engine.md)
  6. [神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化](docs/technical/geometric-sculpting-and-liquify.md)
  7. [SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复](docs/technical/smart-removal-and-healing.md)
  8. [自适应显存分级治理、48 GiB 九分区缓存、5K 选片与 `.pmn` 容器](docs/technical/caching-vram-and-culling.md)
  9. [模型训练算法、抗弱正例塌缩损失体系与双层闭环验收](docs/technical/model-training.md)
- **模型合同与公开训练指引**：[`ml/README.md`](ml/README.md) 与 [`ml/models/`](ml/models/)；项目目录规范见 [`AGENTS.md`](AGENTS.md)。本源码仓库不包含原始图片、私有标注或模型权重。
- **官方网站源码**：[`website/`](website/index.html)（推送 `main` 时自动部署至 [pixmaster.art](https://pixmaster.art/)）。

</details>

---

## 开源协议与致谢

本项目源代码采用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**。补充第三方许可声明：[algorithm-MIT.txt](docs/technical/licenses/algorithm-MIT.txt) · [icons-ISC.txt](docs/technical/licenses/icons-ISC.txt) · [lensfun-CC-BY-SA-3.0.txt](docs/technical/licenses/lensfun-CC-BY-SA-3.0.txt)。

源码仓库不附带任何模型权重；单独下载的第三方预训练模型各自遵循原有上游协议与使用条款：

<details>
<summary><strong>查看第三方预训练模型许可表</strong></summary>

<br>

| 第三方预训练模型 | 大小 | 用途 | 上游项目 | 上游协议 / 使用条款 |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.1 MB | 人脸检测 | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | 代码 MIT；预训练权重遵循 InsightFace 非商业研究条款 |
| `person_detector_dfine_s_obj2coco_fp16_folded.onnx` | 20.2 MB | 人物检测 | [D-FINE](https://github.com/Peterande/D-FINE) | 代码 Apache-2.0；预训练权重遵循上游项目条款 |
| `pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx` | 25.9 MB | 人体姿态估计 | [OpenMMLab RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | 代码 Apache-2.0；Body7 各训练集条款分别适用（含非商业研究限制） |
| `rawnind_bayer.onnx` | 29.6 MB | Bayer RAW AI 降噪 | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0**（数据集 CC BY 4.0 / CC0） |
| `xtrans-fast.onnx` / `xtrans-best.onnx` | 4.7 / 19.4 MB | Fujifilm X-Trans 联合 AI 去马赛克与降噪 | [Greycard / CalibRaw](https://github.com/Duecki1/CalibRaw) | **GPL-3.0-or-later** |
| `inpaint_lama.onnx` | 101.4 MB | AI 结构重建修复 | [Big-LaMa](https://github.com/advimman/lama) | **Apache-2.0** |
| `sam2_hiera_tiny_{encoder,decoder}.onnx` | 76.2 MB | AI 交互式选物分割 | [Meta SAM 2](https://github.com/facebookresearch/sam2) | **Apache-2.0** |
| `depth_anything_v2_small.onnx` | 25.7 MB | 单目深度估计（辅助去路人） | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | **Apache-2.0** |

</details>

---

## Star 趋势

<p align="center">
  <a href="https://star-history.com/#chocotan/pixelmaster&Date">
    <img src="https://api.star-history.com/svg?repos=chocotan/pixelmaster&type=Date" alt="Star History Chart" width="620">
  </a>
</p>
