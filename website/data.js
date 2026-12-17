// Structured data & bilingual copy (zh / en) for PixelMaster Studio website

window.PM_DATA = {
  repo: "chocotan/pixelmaster",
  defaultVersion: "Native",
  hfUrl: "https://huggingface.co/chocotan2026/pixelmaster",

  i18n: {
    zh: {
      pageTitle: "PixelMaster Studio — 开源本地 AI 人像精修与 RAW 调色工作台",
      navDemo: "效果对比",
      navWorkspace: "界面预览",
      navFeatures: "核心功能",
      navSdk: "架构与 SDK",
      navDownload: "下载",
      navDownloadBtn: "免费下载",

      heroEyebrow: "GPL-3.0 开源 · 全本地离线运行",
      heroTitlePrefix: "全本地离线 ",
      heroTitleAccent: "AI 人像精修",
      heroTitleSuffix: "与 RAW 调色工作台",
      heroLead:
        "直接在本机完成 RAW 调色、人像精修、局部蒙版和液化修复。原生桌面程序使用 Rust 与 wgpu，AI 模型单独配置。",
      heroPrimaryCta: "查看下载",
      heroGithubCta: "GitHub 源码",
      heroHfCta: "Hugging Face 模型",

      stat1Val: "41 项",
      stat1Lbl: "本地 AI 精修能力",
      stat2Val: "ONNX",
      stat2Lbl: "本地模型推理",
      stat3Val: "100%",
      stat3Lbl: "离线隐私不出本地",
      stat4Val: "3 平台",
      stat4Lbl: "Linux · macOS · Win",

      compareBefore: "原图 BEFORE",
      compareAfter: "AI 精修 AFTER",
      compareCaption: "拖动滑块对比实机本地输出：祛痘祛斑 · 质感磨皮 · 祛法令纹 · 美牙 · 头发柔顺 · 衣服祛皱",
      presetBefore: "原图",
      presetSplit: "50% 分屏",
      presetAfter: "精修后",

      workspaceKicker: "Real Studio Workspace",
      workspaceTitle: "为商业人像与 RAW 后期打造的暗室工作台",
      workspaceDesc:
        "支持暗色 / 亮色双主题切换、多图工程管理、跨照片自动同步与实时 GPU 预览。所见即所得，无需云端队列等待。",
      tabRetouch: "AI 人像美化工作台",
      tabMask: "AI 语义蒙版与局部调色",
      captionRetouch: "自动人脸与人体姿态分析 + 41 项 0–100 独立无级调节，完整保留皮肤自然纹理与五官细节。",
      captionMask: "29 类人体 + 22 类人脸自动语义分割，一键选中皮肤 / 五官 / 牙齿 / 头发 / 服装并叠加独立局部曲线。",

      featuresKicker: "Core Capabilities",
      featuresTitle: "六大核心引擎，全链路本地闭环",
      featuresDesc: "RAW 解码、GPU 预览与人像精修均在本机运行。",

      f1Title: "41 项部位级本地 AI 人像美颜",
      f1Desc: "按面部肤质、皱纹结构、全身与手部、眼唇美牙、智能美发、服装祛皱六大类精细划分，0–100 无级调节，拒绝“塑料脸”。",
      f1Tags: ["质感磨皮", "面部中性灰", "祛斑祛痘", "祛法令纹", "去红血丝", "牙齿美白", "发缝填补", "衣服祛皱"],

      f2Title: "专业 RAW 解码与电影级调色",
      f2Desc: "基于 LibRaw 完整解码主流相机 RAW，支持自定义 .dcp 相机配置文件、RawNIND AI 降噪、点曲线 / 区域曲线、8 色 HSL 与三轮色彩分级。",
      f2Tags: ["RAW / DCP", "RawNIND 降噪", "8 色 HSL", "三轮分级", "点颜色吸管", "镜头矫正"],

      f3Title: "AI 人物语义蒙版与自定义蒙版",
      f3Desc: "自动识别画面多个人物并分组，一键生成皮肤、眉毛、眼白、眼瞳、嘴唇、牙齿、头发、服装与背景蒙版，并可叠加画笔 / 渐变 / 明度 / 颜色范围。",
      f3Tags: ["29 类人体分割", "22 类人脸分割", "红膜实时预览", "画笔与渐变", "独立局部曲线"],

      f4Title: "实时 GPU 液化、美形与美体塑形",
      f4Desc: "WebGL2 零延迟网格预览与 AI 人脸 / 背景一键冻结保护，同时内置自动五官微调与全身美体塑形算法。",
      f4Tags: ["向前 / 向左推拉", "冻结保护区", "五官精修美形", "全身美体塑形", "全分辨率一致"],

      f5Title: "泊松无缝修复与 AI 消除",
      f5Desc: "智能祛污点、泊松无晕修复画笔与实时叠影仿制图章；集成 SAM 2 精准吸附消除与 Depth Anything V2 一键去背景路人。",
      f5Tags: ["泊松无晕修复", "仿制图章叠影", "SAM 2 去杂物", "LaMa 重建", "一键去路人"],

      f6Title: "多图工程、选片同步与批量交付",
      f6Desc: "面向影楼与商业修图师的批量效率工具：多图工程管理、评星筛选、跨照片配置自动同步、自定义预设包与多格式高质导出。",
      f6Tags: ["多图工程", "评星选片", "跨图自动同步", "预设系统", "JPG / PNG / TIFF"],

      sdkKicker: "Architecture & Developer SDK",
      sdkTitle: "原生桌面端与 Rust 图像引擎",
      sdkDesc: "核心解码、色彩管理、AI 分析与精修完全沉底至独立 pm-sdk，无 GUI 依赖，可无缝嵌入服务端批处理或第三方宿主应用。",
      arch1Title: "RAW / 图像输入",
      arch1Desc: "LibRaw 场景线性解码、自定义 DCP 相机色彩与多图工程元数据",
      arch2Title: "Rust 核心引擎 (pm-sdk)",
      arch2Desc: "统一 Session 生命周期、配方校验、分析磁盘缓存与并发协作取消",
      arch3Title: "wgpu + ONNX Runtime",
      arch3Desc: "GPU 渲染与本地模型推理",
      arch4Title: "原生桌面端",
      arch4Desc: "egui 与 winit。下方旧版接口示例仅供查阅。",
      copyBtn: "复制代码",
      copiedBtn: "已复制",

      dlKicker: "Download PixelMaster Studio",
      dlTitle: "原生桌面版与构建状态",
      dlDesc: "Linux 原生包不含模型和 ONNX Runtime。macOS 与 Windows 当前只进行编译检查。",
      recBadge: "推荐你的系统",
      linuxDesc: "需要系统 LibRaw、Vulkan 驱动和图形会话。",
      macDesc: "Apple Silicon · 编译检查",
      winDesc: "Windows x64 · 编译检查",
      allReleases: "查看全部历史版本与 SHA256 校验",
      devModelNote: "在仓库根目录构建并启动原生程序：",

      footerDesc: "开源本地 AI 人像精修与 RAW 调色工作台 · 源代码与自研模型遵循 GNU GPL-3.0 协议。",
      footerRepo: "GitHub 仓库",
      footerReleases: "版本下载",
      footerHf: "Hugging Face 模型",
      footerTrain: "模型训练手册",
      footerSdk: "旧版 SDK 文档",
      footerLicense: "GPL-3.0 协议",
    },

    en: {
      pageTitle: "PixelMaster Studio — Open-Source Local AI Portrait Retouching & RAW Editor",
      navDemo: "Comparison",
      navWorkspace: "Workspace",
      navFeatures: "Features",
      navSdk: "Architecture & SDK",
      navDownload: "Download",
      navDownloadBtn: "Download Free",

      heroEyebrow: "GPL-3.0 Open Source · 100% Local & Offline",
      heroTitlePrefix: "Local-First ",
      heroTitleAccent: "AI Portrait Retouching",
      heroTitleSuffix: " & RAW Color Studio",
      heroLead:
        "Edit RAW files, retouch portraits, mask regions and reshape images locally. The native Rust desktop uses wgpu and separately installed AI models.",
      heroPrimaryCta: "View Downloads",
      heroGithubCta: "GitHub Repo",
      heroHfCta: "Hugging Face Models",

      stat1Val: "41 Tools",
      stat1Lbl: "Local AI Retouching",
      stat2Val: "ONNX",
      stat2Lbl: "Local inference",
      stat3Val: "100%",
      stat3Lbl: "Offline Privacy",
      stat4Val: "3 OSes",
      stat4Lbl: "Linux · macOS · Win",

      compareBefore: "BEFORE",
      compareAfter: "AFTER · AI",
      compareCaption: "Drag to inspect real local output: blemish removal, frequency skin smoothing, nasolabial softening, teeth whitening, hair & garment de-wrinkling.",
      presetBefore: "Original",
      presetSplit: "50% Split",
      presetAfter: "Retouched",

      workspaceKicker: "Real Studio Workspace",
      workspaceTitle: "Built for Commercial Portraits & RAW Color Workflows",
      workspaceDesc:
        "Switch effortlessly between Dark and Light studio themes, manage multi-photo projects, auto-sync edits across shoots, and preview changes in real time.",
      tabRetouch: "AI Portrait Retouching",
      tabMask: "AI Semantic Masks & Local Grading",
      captionRetouch: "Automatic face & body pose analysis paired with 41 stepless 0–100 controls that preserve natural skin texture and facial structure.",
      captionMask: "29-class body and 22-class face parsing—select skin, eyes, teeth, hair, or clothing in one click with independent local tone curves.",

      featuresKicker: "Core Capabilities",
      featuresTitle: "Six Local Engines, One Seamless Pipeline",
      featuresDesc: "RAW decoding, GPU previews and portrait retouching run locally.",

      f1Title: "41 Targeted Local AI Portrait Tools",
      f1Desc: "Dedicated models for facial skin, wrinkles, body & hands, eyes/lips/teeth, hair refinement, and garment de-wrinkling—each independently tunable from 0 to 100.",
      f1Tags: ["Texture Smooth", "Neutral Gray", "Blemish", "Nasolabial", "Eye Redness", "Teeth Whiten", "Hair Fill", "Cloth De-Wrinkle"],

      f2Title: "Camera RAW & Film-Grade Color",
      f2Desc: "Scene-linear LibRaw decoding with custom .dcp camera profiles, RawNIND AI Bayer denoising, parametric & point curves, 8-band HSL, and 3-way color grading.",
      f2Tags: ["RAW / DCP", "RawNIND Denoise", "8-Band HSL", "Color Wheels", "Point Color", "Lens Correction"],

      f3Title: "AI Semantic & Custom Masks",
      f3Desc: "Automatically detects and groups every person in frame for instant part masks, combinable with brush, linear/radial gradients, luminance, and color range masks.",
      f3Tags: ["29-Class Body", "22-Class Face", "Red Overlay", "Brush & Gradients", "Local Curves"],

      f4Title: "Real-Time GPU Liquify & Reshaping",
      f4Desc: "Instant WebGL2 warp mesh previews with one-click AI face/background freeze protection, alongside automatic facial and full-body reshaping.",
      f4Tags: ["Push / Left-Push", "Freeze Protect", "Face Reshape", "Body Sculpt", "Export Parity"],

      f5Title: "Poisson Seamless Healing & AI Removal",
      f5Desc: "Auto spot heal, gradient-matched Poisson healing brush, live ghost-overlay clone stamp, SAM 2 object removal with LaMa fill, and Depth Anything V2 passerby removal.",
      f5Tags: ["Poisson Heal", "Clone Ghost", "SAM 2 Select", "LaMa Inpaint", "Passerby Removal"],

      f6Title: "Projects, Culling & Batch Delivery",
      f6Desc: "Studio-ready batch efficiency: multi-photo projects, star ratings, selective & automatic sync across photos, reusable presets, and full-res batch export.",
      f6Tags: ["Multi-Photo", "Star Culling", "Auto Sync", "Presets", "JPG / PNG / TIFF"],

      sdkKicker: "Architecture & Developer SDK",
      sdkTitle: "Native Desktop and Rust Image Engine",
      sdkDesc: "Decoding, color science, AI analysis, and retouching live inside the headless pm-sdk crate—zero GUI dependencies for servers, pipelines, or custom apps.",
      arch1Title: "RAW & Image Input",
      arch1Desc: "LibRaw scene-linear decode, custom DCP camera profiles, and project recipes",
      arch2Title: "Rust Core (pm-sdk)",
      arch2Desc: "Cohesive Session lifecycle, recipe validation, atomic disk cache & cancellation",
      arch3Title: "wgpu + ONNX Runtime",
      arch3Desc: "GPU rendering and local inference",
      arch4Title: "Native Desktop",
      arch4Desc: "egui and winit. The API examples below are from the archive.",
      copyBtn: "Copy",
      copiedBtn: "Copied",

      dlKicker: "Download PixelMaster Studio",
      dlTitle: "Native Desktop and Build Status",
      dlDesc: "Linux packages exclude model weights and ONNX Runtime. macOS and Windows are build checks only.",
      recBadge: "Recommended for You",
      linuxDesc: "Requires system LibRaw, a Vulkan driver and a graphical session.",
      macDesc: "Apple Silicon · Build check",
      winDesc: "Windows x64 · Build check",
      allReleases: "Browse all releases & SHA256 checksums",
      devModelNote: "Build and run the native desktop from the repository root:",

      footerDesc: "Open-source local AI portrait retouching & RAW color studio · Licensed under GNU GPL-3.0.",
      footerRepo: "GitHub",
      footerReleases: "Releases",
      footerHf: "Hugging Face",
      footerTrain: "Training Docs",
      footerSdk: "Archived SDK Docs",
      footerLicense: "GPL-3.0 License",
    },
  },

  codeSnippets: {
    cli: `# Generate default recipe & inspect hardware backends
pixelmaster defaults > recipe.json
pixelmaster probe --config sdk.json

# Run local AI portrait analysis (cached atomically on disk)
pixelmaster analyze portrait.ARW --config sdk.json

# Render full-resolution RAW export with recipe
pixelmaster render portrait.ARW \\
  --config sdk.json \\
  --recipe recipe.json \\
  --analyze \\
  --output result.jpg`,

    rust: `use pm_sdk::{ExportOptions, Recipe, SdkConfig, Session};

fn main() -> anyhow::Result<()> {
    let mut session = Session::new(SdkConfig::from_file("sdk.json")?)?;
    session.open("portrait.ARW")?;
    let _analysis = session.analyze(false)?;

    let mut recipe = Recipe::default();
    recipe.params.blemish = 65.0;
    recipe.params.skin_smooth = 24.0;

    session.export(&recipe, ExportOptions {
        path: "result.jpg".into(),
        format: "jpg".into(),
        quality: 95,
    })?;
    session.close();
    Ok(())
}`,

    node: `import { PixelMasterSession } from "@pixelmaster/sdk";

const session = PixelMasterSession.fromConfigFile("sdk.json");
session.open("portrait.ARW");
session.analyze({ force: false });

const recipe = session.defaultRecipe();
recipe.params.blemish = 65;
recipe.params.retouchTextured = 40;

session.export(recipe, { path: "result.jpg", format: "jpg", quality: 95 });
session.close();`,

    cabi: `#include "pm_sdk.h"

pm_session_t *session = pm_session_create_from_file("sdk.json", &err);
pm_session_open(session, "portrait.ARW", &err);
pm_session_analyze(session, false, &err);

// Apply recipe JSON & export native full-resolution JPEG
pm_session_export(session, recipe_json, "result.jpg", "jpg", 95, &err);
pm_session_destroy(session);`,
  },
};
