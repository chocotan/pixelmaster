// Bilingual editorial copy & verified developer snippets for PixelMaster Studio

window.PM_DATA = {
  repo: "chocotan/pixelmaster",
  defaultVersion: "NATIVE",

  i18n: {
    zh: {
      pageTitle: "PixelMaster Studio — 原生 RAW 暗房与全本地 AI 人像精修",
      skipToMain: "跳至正文",
      navComparison: "对比",
      navWorkspace: "工作台",
      navCapabilities: "能力",
      navArchitecture: "架构",
      navDownload: "下载",
      navDownloadBtn: "获取应用",
      themeToLight: "切换至浅色纸感主题",
      themeToDark: "切换至暗房深色主题",

      heroEyebrow: "GPL-3.0 开源 · 全本地离线暗房",
      heroTitle: "原生 RAW 暗房，全本地人像精修。",
      heroLead:
        "基于 Rust、wgpu 与 ONNX Runtime 构建的开源桌面工作台。RAW 场景线性解码、色彩分级、语义蒙版与部位级人像精修全部在本地完成，原片永不离开你的磁盘。",
      heroPrimaryCta: "获取桌面端",
      heroGithubCta: "GitHub 源码",
      heroHfCta: "Hugging Face 模型",

      spec1Key: "引擎",
      spec1Val: "Rust · wgpu",
      spec2Key: "解码",
      spec2Val: "LibRaw · DCP",
      spec3Key: "推理",
      spec3Val: "ONNX 本地",
      spec4Key: "隐私",
      spec4Val: "100% 离线",

      plateLabel: "PLATE 01 · LOCAL OUTPUT",
      compareBefore: "BEFORE",
      compareAfter: "AFTER",
      compareAriaLabel: "AI 人像精修前后对比滑块",
      compareCaption: "本机输出：祛斑 · 质感磨皮 · 祛法令纹 · 美牙 · 柔顺发丝",
      presetBefore: "原图",
      presetSplit: "50%",
      presetAfter: "精修",

      workspaceTitle: "面向商业人像与 RAW 调色的暗室界面",
      workspaceDesc:
        "原生 egui + wgpu 桌面界面，支持明暗双主题、胶片选片、参数同步与实时 GPU 预览。所见即所得，无需云端队列。",
      tabRetouch: "人像精修工作台",
      tabMask: "语义蒙版与局部调色",
      captionRetouch: "自动人脸与姿态分析配合部位级 0–100 无级滑杆，在去除瑕疵的同时保留真实皮肤肌理。",
      captionMask: "29 类人体与 22 类人脸自动语义分割，按人物槽位精准隔离皮肤、五官、头发、服装与背景，独立叠加局部调色与曲线。",

      capTitle: "四项核心能力，全链路本地闭环",
      capDesc: "从相机 RAW 解码到商业级人像精修与多图交付，所有计算都在本机硬件内完成。",

      c1Title: "RAW 解码与色彩科学",
      c1Desc:
        "基于 LibRaw 完成主流相机 RAW 场景线性解码，支持自定义 .dcp 相机配置文件、RawNIND Bayer 降噪、点曲线与区域曲线、8 色 HSL、三轮色彩分级、Lensfun 镜头矫正及 HDR EXR / TIFF 导出。",
      c1Specs: "LibRaw · DCP · RawNIND · 8-Band HSL · Lensfun · EXR",

      c2Title: "部位级本地 AI 人像精修",
      c2Desc:
        "按肤质磨皮、面部与身体瑕疵、多区域皱纹淡化、眼唇美牙、智能美发与服装除皱精细分区；所有参数支持 0–100 无级调节与双击归零，克制保留自然皮肤质感。",
      c2Specs: "Blemish · Skin · Wrinkles · Teeth · Hair · Cloth",

      c3Title: "语义蒙版与智能消除",
      c3Desc:
        "29 类人体与 22 类人脸自动语义分割，支持多人槽位独立选择，并可叠加画笔、线性/径向渐变及明度与颜色范围；内置泊松无缝修复、仿制图章、SAM 2 选物消除与深度辅助一键去路人。",
      c3Specs: "29-Class Body · 22-Class Face · Poisson · SAM 2 · LaMa",

      c4Title: "GPU 液化、塑形与多图工程",
      c4Desc:
        "原生 wgpu 实时液化网格配合人脸与背景一键冻结保护，内置面部五官微调与全身比例塑形；原生 .pmn 多图工程支持评星选片、跨照片参数同步与非阻塞批量导出。",
      c4Specs: "wgpu Liquify · Face & Body Sculpt · .pmn · Batch Sync",

      archTitle: "无头 Rust 工作区与透明开源边界",
      archDesc:
        "8 个职责清晰的 Rust crate 将解码、GPU 着色、本地 AI 推理与无头会话从界面彻底解耦。代码完全开源，模型权重独立托管，零云端调用。",

      p1Title: "解码与工程",
      p1Desc: "pm-domain · pm-engine · pm-cache — LibRaw 解码、DCP 色彩、.pmn 多图工程与持久化缓存",
      p2Title: "WGSL 渲染引擎",
      p2Desc: "pm-render-contract · pm-gpu-engine — 单源着色器契约、实时视口直出与有界分块全分辨率导出",
      p3Title: "本地 AI 执行层",
      p3Desc: "pm-ai — ONNX Runtime（CUDA / CoreML / DirectML / CPU）、语义分析缓存与形变网格计算",
      p4Title: "无头 SDK 与桌面",
      p4Desc: "pm-sdk · pm-desktop — 无 GUI 依赖的会话编排层，与基于 egui / winit 的原生桌面工作台",

      codeTabBuild: "构建与运行",
      copyBtn: "复制",
      copiedBtn: "已复制",
      copiedLive: "已复制到剪贴板",

      b1Title: "GPL-3.0 开源协议",
      b1Desc: "工作区源码遵循 GNU GPL-3.0，完整披露算法、图标与 Lensfun 校准数据库许可。",
      b2Title: "独立模型与数据边界",
      b2Desc: "源码仓库不包含图像素材或权重文件；本地模型通过 Hugging Face 单独分发，第三方预训练模型遵循各自上游条款。",
      b3Title: "离线运行，零遥测",
      b3Desc: "无需登录账号、无需订阅队列、不上传照片或元数据。支持硬件加速与纯 CPU 离线回退。",

      dlTitle: "获取原生桌面端",
      dlDesc:
        "GitHub Releases 提供跨平台发布包（默认内置 ONNX Runtime 与已审核本地模型）及 SHA256 校验清单。Linux x64 已完成实机验收，macOS 与 Windows 通过 Actions 自动构建打包。",
      detectedTag: "当前系统",
      linuxMeta: "Vulkan 渲染 · CUDA / CPU 推理 · 实机完整验证",
      linuxNote: "需要 Vulkan 驱动、X11 / Wayland 图形会话与系统 CJK 字体。",
      dlLinuxBtn: "下载 Linux (.tar.gz)",
      macMeta: "Metal 渲染 · CoreML / CPU 推理 · Actions 自动构建",
      macNote: "面向 Apple Silicon 的原生归档包，解压后直接运行 pm-desktop。",
      dlMacBtn: "下载 macOS (.tar.gz)",
      winMeta: "DirectX 12 / Vulkan · CUDA / CPU 推理 · Actions 自动构建",
      winNote: "绿色便携压缩包，解压后运行 pm-desktop.exe，加速不可用时自动回退 CPU。",
      dlWinBtn: "下载 Windows (.zip)",

      sourceBuildLabel: "从源码构建",
      allReleases: "全部版本与 SHA256 校验",

      footerDesc: "开源原生 RAW 暗房与本地 AI 人像精修工作台 · 源代码遵循 GNU GPL-3.0 协议。",
      footerRepo: "GitHub",
      footerReleases: "Releases",
      footerHf: "Hugging Face",
      footerDocs: "技术文档",
      footerTrain: "模型训练",
      footerLicense: "GPL-3.0",
    },

    en: {
      pageTitle: "PixelMaster Studio — Native RAW Darkroom & Local AI Portrait Studio",
      skipToMain: "Skip to content",
      navComparison: "Compare",
      navWorkspace: "Workspace",
      navCapabilities: "Capabilities",
      navArchitecture: "Architecture",
      navDownload: "Download",
      navDownloadBtn: "Download",
      themeToLight: "Switch to archival paper light theme",
      themeToDark: "Switch to obsidian darkroom theme",

      heroEyebrow: "GPL-3.0 Open Source · Local-First Darkroom",
      heroTitle: "Native RAW darkroom & local portrait studio.",
      heroLead:
        "An open-source desktop workbench built on Rust, wgpu, and ONNX Runtime. Scene-linear RAW decoding, color grading, semantic masks, and portrait retouching run entirely offline on your machine.",
      heroPrimaryCta: "Download Studio",
      heroGithubCta: "GitHub Source",
      heroHfCta: "Hugging Face Models",

      spec1Key: "Engine",
      spec1Val: "Rust · wgpu",
      spec2Key: "RAW",
      spec2Val: "LibRaw · DCP",
      spec3Key: "Inference",
      spec3Val: "ONNX Local",
      spec4Key: "Privacy",
      spec4Val: "100% Offline",

      plateLabel: "PLATE 01 · LOCAL OUTPUT",
      compareBefore: "BEFORE",
      compareAfter: "AFTER",
      compareAriaLabel: "Before and after local AI portrait retouching slider",
      compareCaption: "Local output: blemish · skin texture · wrinkles · teeth · hair",
      presetBefore: "Before",
      presetSplit: "50%",
      presetAfter: "After",

      workspaceTitle: "A darkroom built for commercial portraits and RAW color.",
      workspaceDesc:
        "Native egui + wgpu desktop interface with dark and archival light themes, filmstrip culling, cross-photo parameter sync, and real-time GPU preview.",
      tabRetouch: "Portrait Retouching",
      tabMask: "Semantic Masks & Local Color",
      captionRetouch:
        "Automatic face and pose analysis paired with stepless 0–100 controls that clear blemishes while preserving natural skin texture.",
      captionMask:
        "29-class body and 22-class face parsing with per-person isolation for skin, eyes, teeth, hair, garments, and independent local tone curves.",

      capTitle: "Four local engines. One offline pipeline.",
      capDesc: "From camera RAW decoding to targeted portrait retouching and batch studio delivery, every pass executes locally.",

      c1Title: "RAW Decoding & Color Science",
      c1Desc:
        "Scene-linear camera RAW decoding via LibRaw, custom .dcp camera profiles, RawNIND Bayer denoising, parametric and point curves, 8-band HSL, three-way color grading, Lensfun optical profiles, and HDR EXR / TIFF export.",
      c1Specs: "LibRaw · DCP · RawNIND · 8-Band HSL · Lensfun · EXR",

      c2Title: "Targeted Local AI Portrait Retouching",
      c2Desc:
        "Dedicated controls for skin texture and neutral-gray smoothing, facial and body blemishes, regional wrinkle softening, eyes and teeth, hair refinement, and garment de-wrinkling—stepless 0–100 without plastic smoothing.",
      c2Specs: "Blemish · Skin · Wrinkles · Teeth · Hair · Cloth",

      c3Title: "Semantic Masks & AI Object Removal",
      c3Desc:
        "29-class body and 22-class face segmentation with multi-person slot isolation, combinable with brush, linear/radial gradients, and luminance or color range masks. Includes Poisson healing, clone stamp, SAM 2 object removal, and depth-assisted passerby removal.",
      c3Specs: "29-Class Body · 22-Class Face · Poisson · SAM 2 · LaMa",

      c4Title: "GPU Liquify, Reshaping & Projects",
      c4Desc:
        "Real-time wgpu warp mesh previews with one-click AI face and background freeze protection, facial and full-body reshaping, plus native .pmn multi-photo projects, star culling, parameter sync, and non-blocking batch export.",
      c4Specs: "wgpu Liquify · Face & Body Sculpt · .pmn · Batch Sync",

      archTitle: "Headless Rust workspace with transparent boundaries.",
      archDesc:
        "Eight focused Rust crates cleanly separate RAW decoding, WGSL GPU rendering, local ONNX inference, and headless sessions from the desktop UI. Open source code, separate model weights, zero cloud calls.",

      p1Title: "Decode & Projects",
      p1Desc: "pm-domain · pm-engine · pm-cache — LibRaw decode, DCP color, .pmn projects, and persistent LRU caches.",
      p2Title: "WGSL GPU Engine",
      p2Desc: "pm-render-contract · pm-gpu-engine — Single-source shader ABI, direct viewport rendering, and bounded-tile export.",
      p3Title: "Local AI Runtime",
      p3Desc: "pm-ai — ONNX Runtime (CUDA / CoreML / DirectML / CPU), disk-cached analysis, and warp field solvers.",
      p4Title: "Headless SDK & UI",
      p4Desc: "pm-sdk · pm-desktop — GUI-free session orchestration paired with a native egui / winit studio workbench.",

      codeTabBuild: "Build & Run",
      copyBtn: "Copy",
      copiedBtn: "Copied",
      copiedLive: "Copied to clipboard",

      b1Title: "GNU GPL-3.0 Source",
      b1Desc: "All workspace source code is licensed under GPL-3.0, with explicit notices for algorithms, icons, and the Lensfun calibration database.",
      b2Title: "Clean Model & Data Boundary",
      b2Desc: "The source repository ships no images or weights. Local models are hosted separately on Hugging Face, and third-party weights retain their upstream terms.",
      b3Title: "Zero Cloud, Zero Telemetry",
      b3Desc: "No account sign-in, no upload queues, and no telemetry. Automatic GPU acceleration with clean CPU fallback.",

      dlTitle: "Download Native Desktop",
      dlDesc:
        "GitHub Releases publish platform bundles (including ONNX Runtime and reviewed models) alongside SHA256 checksums. Linux x64 is hardware-verified; macOS and Windows packages are built via GitHub Actions.",
      detectedTag: "Current OS",
      linuxMeta: "Vulkan render · CUDA / CPU inference · Hardware verified",
      linuxNote: "Requires a Vulkan driver, X11 or Wayland session, and system CJK fonts for Chinese UI.",
      dlLinuxBtn: "Download Linux (.tar.gz)",
      macMeta: "Metal render · CoreML / CPU inference · CI packaged",
      macNote: "Native Apple Silicon archive. Extract and launch ./pm-desktop directly.",
      dlMacBtn: "Download macOS (.tar.gz)",
      winMeta: "DirectX 12 / Vulkan · CUDA / CPU inference · CI packaged",
      winNote: "Portable x64 archive. Run pm-desktop.exe with automatic CPU fallback when CUDA is absent.",
      dlWinBtn: "Download Windows (.zip)",

      sourceBuildLabel: "From Source",
      allReleases: "All releases & SHA256 checksums",

      footerDesc: "Open-source native RAW darkroom & local AI portrait studio · Source licensed under GNU GPL-3.0.",
      footerRepo: "GitHub",
      footerReleases: "Releases",
      footerHf: "Hugging Face",
      footerDocs: "Documentation",
      footerTrain: "ML Training",
      footerLicense: "GPL-3.0",
    },
  },

  codeSnippets: {
    build: `# 1. Optional: download local AI models from Hugging Face
hf download chocotan2026/pixelmaster --local-dir .

# 2. Build and launch the native Rust desktop workbench
cargo run --release --locked

# 3. Open a photo folder or .pmn project directly
cargo run --release --locked -- /path/to/photos

# 4. Package a self-contained desktop release bundle
python3 scripts/package-desktop.py dev-local --bundle-models`,

    rust: `use pm_sdk::{ExportOptions, Recipe, SdkConfig, Session};

fn main() -> anyhow::Result<()> {
    // Reads PM_MODELS / PM_RETOUCH_MODELS / ORT_DYLIB_PATH from environment
    let mut session = Session::new(SdkConfig::from_environment())?;
    session.open("portrait.ARW")?;

    // Run local ONNX face & body analysis (cached atomically on disk)
    let _analysis = session.analyze(false)?;

    let mut recipe = Recipe::default();
    recipe.params.exposure = 0.25;
    recipe.params.blemish = 60.0;

    session.export(
        &recipe,
        ExportOptions {
            path: "output.jpg".into(),
            format: "jpg".into(),
            quality: 95,
        },
    )?;
    Ok(())
}`,
  },
};
