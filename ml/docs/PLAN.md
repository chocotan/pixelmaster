# 图灵模型 → PixelMaster 整体开发与训练计划

> 目标：**PixelMaster 复刻图灵精修的开源版本**。本文件是唯一的计划入口，按阶段推进，每阶段有明确验收。
> 更新：2026-11-30
>
> **验收更正与当前执行**：旧版“12 tests通过、tile≈整图、训练提升若干dB”的结论不能作为验收：已发现单次Params未传递、分块覆盖空洞、基线口径不一致与小样本split泄漏。旧 `data/pairs`、`runs/` 保留为诊断资料；新数据使用 `data/pairs-v2`，新训练使用 `runs-v2`，教师manifest不可变且逐图工件校验。综合回归目前47项通过，不等同于图灵原软件像素一致性。
>
> AIInpaint核心传参已静态恢复：洞内C0/C1/C2先清零，图像/mask各乘1/255，按C0/C1/C2/mask拼NCHW；输出直接颜色。完整ROI、RGB/BGR名称、颜色匹配仍未知，见 [LaMa恢复报告](_re/tl/investigation/mapping/lama_recovery_findings.md)。祛斑教师尚待真实缺陷与干净负例资格验证；不使用旧减法黑点目标。
>
> 全部下载均使用DSH托管后台任务，不再使用nohup或优先级暂停守护脚本。FFHQ官方Google Drive目标为完整70,000张1024²图片；FiveK当前仅首1500张DNG，尚非全量；PPR10K与Faces-HQ下载范围仍需逐项闭合，不再以“后台下载中”统称完成。详见 [当前执行状态](EXECUTION_STATUS.md)。

---

## 0. 三个仓库的角色

| 仓库 | 现状 | 在本计划中的角色 |
|---|---|---|
| `pixelmaster2/` | 图灵模型已完整提取：94 Sentis→ONNX（含尾 512B 第二密钥解密）+ 47 原生 ONNX；`turing_sdk`（Python，GPU/CPU 推理、残差语义、mask）；训练框架 `train/` | **模型与训练中心**：产出 (a) 可直接部署的 ONNX；(b) 在 FFHQ 上蒸馏出的轻量学生模型 |
| `pixelmaster/` | Rust/Halide/Qt/GPUI 人像精修桌面软件 v45；已有 SCRFD/2d106/SegNeXt22/Sapiens2/LaMa(Carve)/ModelScope 皮肤修复；`pm-ai` 为 ORT 层，`config/model-manifest.json` 为模型注册门禁（含 SHA/合规） | **产品宿主**：接入图灵模型，替换 ModelScope 皮肤修复链，补齐 PixCake 移植未闭合的美颜核心 |
| `_re/` | 逆向证据（图灵/魔镜报告、UI 绑定、Sentis 解码） | 只读参考；新增 LaMa 预处理反编译结论 |

---

## 1. 图灵模型全景（94份Sentis、47份原生/外置ONNX，跨格式有重叠）

上述为两组制品数量，不能相加称为141个独立模型。另有1份MNN仅做格式校验，当前SDK注册63个可选角色；角色、模型文件、UI功能不是一一对应。完整SDK选择器见 `_re/tl/ui_binding/sdk_resource_bindings.md`，未闭合的映射继续标未知。

### 1.1 DeepRetouch 49 个（SDK 100–148，Unity Sentis 后端，本轮全部转 ONNX）

| 类别 | 模型 (SDK type) | PixelMaster 对应功能 | 优先级 |
|---|---|---|---|
| **祛瑕疵族** | blemish(100) 稀疏瑕疵图 · qxc(125) 残差 · qhq(121) 祛黑痣 · qhz(122) · scar(131) 祛疤 · ycby/ycxc(141/142) 眼周 | 祛斑祛痘、祛痣、祛疤、眼周 | **P0** |
| **磨皮/中性灰** | zxh(145) 中性灰(脸+身) · textured_skin_smoothing(135) 质感磨皮 · hand_neutral_gray(114) | 中性灰平整、质感磨皮 | **P0** |
| **均肤/肤色** | uniform_skin_tone(139) 均肤 · face_color(110) · body_color(101) · hxs(115) · sypt(134) 水肿 | AI 肤色统一、面部丰盈 | P1 |
| **皱纹族** | flw(113) 法令纹 · ttw(136) 抬头纹 · jw(117) 颈纹 · yzw(144) 眼周纹 · bbw(146) 鼻背 · ljw(147) 脸颊 · zzw(148) 嘴周 | 面部祛纹 8 种、祛颈纹 | P1 |
| **眼部** | hyq(116) 黑眼圈 · lk(118) 泪沟 · qwc(124) 卧蚕 · wg(140) · yjfg(143) 眼睛浮肿 · sxb(133) | 祛黑眼圈、泪沟、卧蚕保留 | P1 |
| **头发** | smooth_hair(132) · qsf(123) 碎发 · fix_hair_strand(112) · fill_hair_parting(111) 发缝 · remove_gray_hair(129) 白发 · enhance_hair_shine(109) | 柔顺/碎发/发缝/白发 | P2 |
| **衣物/背景** | clothes(102) Dodge/Burn · clothes_coarse/detail(103/104) 去皱 · cw/cwxz/czw(106–108) · rcw(128) | 服装去皱/平整 | P2 |
| **其他** | remove_hand_veins(130) 手部青筋 · mow(119) · pz(120) · qyd(126) · qyg(127) | 祛副乳/妊娠纹等 | P3 |

### 1.2 原生 ONNX（SugoiNativeSDK.dll 内嵌，47 个）

| 模型 | 用途 | PixelMaster 现状 | 优先级 |
|---|---|---|---|
| SkinSegmenter (302) / Clothes (301) / Bg (300) RegSeg | 608² 皮肤/衣物/背景分割 | 已有 Sapiens2 1B（更重）；图灵 RegSeg 仅 6–12 MB 可做轻量替代 | P2 |
| SkinSeg 24/32/27（面部/全身/颈部皮肤 matting） | 1ch 皮肤软 mask | 已有 SegNeXt22；图灵版 15 MB | P1 |
| MoleDetector YOLO12n (P05) + 区域分类 (P08) | 痣检测 768² | 无 | P1 |
| **LaMa/FFC inpaint (P03)** | 4ch→3ch 修复 | 有 Carve LaMa（不同导出）；**预处理待反编译确认** | P0（祛痣链） |
| FaceRecognizer det_10g + w600k_r50 | 人脸检测/ReID | 已有 SCRFD；ReID 用于「单人精修同步」 | P2 |
| PoseEstimator / ShoulderEstimator / Bodybox | 姿态 | 已有 Sapiens2 pose | P3 |
| FaceLiquify(女/男)/BodyLiquify/FacialFluency/BreastReshaper flow | 液化 flow field | 现为 MLS 液化 | P2 |
| Chin/Breast Removal (mask+texture) | 去双下巴/副乳 | 去双下巴用液化+补阴影 | P2 |
| SemanticColorMatch e/t/d/lutg | AI 仿色 | 无 | P3 |
| DeepTeethRestoration (9ch) | 牙齿修复 | 有牙齿美白 LUT | P2 |
| YOLO11s-seg zw7 (7 类杂物) | 背景穿帮 | 无 | P3 |

### 1.3 不采用的
- RAWCVT 系列（P09–P15）：图灵的 RAW→sRGB 风格转换，PixelMaster 有自己的 LibRaw/Halide RAW 管线，不替换。
- Matting 2–38 系列（36 个 316-chain）：与 Sapiens2/BiRefNet 功能重叠且更重，仅保留 skin 相关 3 个。

---

## 2. PixelMaster 现状对照（功能矩阵 → 图灵可填的坑）

| 功能 | PixelMaster 现状（v45） | 图灵方案 | 收益 |
|---|---|---|---|
| 祛斑祛痘 | ModelScope DetectionUNet+RetouchingNet+ABPN（72+144+54 MB，权重许可不明） | **blemish(100) 1.7 MB 检测 + 图灵 LaMa 修复** 或 蒸馏学生 | 模型小 50×，原厂行为 |
| 中性灰平整/立体 | 导向滤波磨皮（自研近似），「原中性灰」移植被审查停止 | **zxh(145)** 直接推理 | 一步到位，不再移植 shader |
| 质感磨皮 | 自研高低频 | **textured(135)** | 原厂 |
| 祛痣 | 用 LaMa+手工 mask | **mole_box YOLO12n → LaMa** | 自动检测 |
| 祛黑眼圈/眼袋/泪沟/卧蚕 | 部分PixCake 移植 | hyq(116)/lk(118)/qwc(124) | 补齐 |
| 面部祛纹 8 种 | 🔶 每纹局部 mask+频域 | flw/ttw/bbw/ljw/zzw/yzw/jw | 一次补 7 种 |
| 祛颈纹 | 🔶 | jw(117) | |
| AI 肤色统一 | 🔶 | uniform_skin_tone(139) | |
| 服装去皱/平整 | 无 | clothes_coarse/detail | 新功能 |
| 头发柔顺/碎发/发缝/白发 | HairGloss 停止 | smooth_hair/qsf/fill_hair_parting/remove_gray_hair | 新功能 |
| 祛疤痕 | 无 | scar(131) | 新功能 |
| 眼白净化/红血丝 | PixCake 移植中 | （图灵无对应）继续原路线 | — |
| 液化/塑形 | MLS | FaceLiquify flow 可选 | 不急 |

---

## 3. 分阶段计划

### 阶段 A · 模型资产固化（1 天）— **进行中**
- [x] 94 Sentis 完整解码 + →ONNX；47 原生 ONNX；`turing_sdk` 可推理
- [x] Sentis 版与原生版 P01 逐值一致（max diff 0）
- [ ] **A1 LaMa 预处理反编译**（subagent `lama-re` 进行中）：确定 4ch 拼法/归一化/padding/合成 → 写入 `turing_sdk.retouch.blemish_inpaint`
- [ ] **A2 模型打包**：`models/onnx/` 94 + `models/native/` 8 → 生成 `turing-models-manifest.json`（id/file/bytes/sha256/task/io/sdk_type/来源 GUID），对齐 pixelmaster `config/model-manifest.json` 的 schema，合规字段填「图灵精修 提取，非商业研究」
- [ ] **A3 每个 P0/P1 模型在 10 张 FFHQ 上的 IO 自检**（输入尺寸约束、输出范围、耗时 GPU/CPU）

### 阶段 B · 数据与蒸馏（2–3 天，GPU 1 = RTX 3080 20GB）— **进行中**
- [x] 下载 FFHQ Part1–3（30k，后台 aria2，429 已调参）；FiveK 缩略图/DNG；CRHD-3K src（后台）
- [x] `tools/gen_pairs_gpu.py`：GPU 批量生成 (input, target) 对，29 img/s
- [ ] **B1** 在 FFHQ 30k 上生成 3 套对：`blemish`(检测+LaMa 修复)、`textured`、`neutral_gray`
- [ ] **B2** 训练 3 个 LightUNet（4.9 M）：`train/train_unet.py`，mask 加权 L1 + SSIM，40 epoch，512→384 crop
- [ ] **B3** 验收：val PSNR ≥ 恒等基线 +3 dB，视觉网格无色斑/黑点；导出 ONNX（动态 H/W，16 倍数）
- [ ] **B4** 进阶：把 49 个 DeepRetouch 全部蒸到一个「多任务学生」（条件：preset embedding）——先做 3 个单模型再说

### 阶段 C · PixelMaster 接入（3–5 天）
- [ ] **C1** 把图灵 ONNX + 蒸馏学生复制到 `pixelmaster/models/`，`config/model-manifest.json` 注册（含 SHA/合规）
- [ ] **C2** `pm-ai/src/turing_retouch.rs`：通用「残差模型」执行器（RGB[0,1] NCHW → 3ch 残差 → `out = in + gain·(r−0.5)·mask`），复用 `tensor_boundary.rs` 的 tile/分块契约
- [ ] **C3** `pm-ai/src/blemish.rs`：blemish 检测 → 图灵 LaMa 修复（或蒸馏学生），替换 `retouch.rs` 的 ModelScope 链
- [ ] **C4** Qt 控件接线（tab 2 人像 29 控件）：中性灰、质感磨皮、祛瑕疵改走图灵；新增祛疤/颈纹/眼周等按 `03-功能矩阵` 的 🔶 项
- [ ] **C5** 三后端（CUDA/OpenCL/CPU）像素对照：图灵模型走 ORT（CUDA EP），CPU 走 ORT CPU；与 Halide 的合成步骤对齐
- [ ] **C6** 回归：现有 18 项 Qt 流程 + 分块导出 + 真实 RAW

### 阶段 D · 扩展（后续）
- D1 皱纹族 7 个 + 眼部 3 个 + 均肤（全部走 C2 通用执行器，只需注册+控件）
- D2 痣检测链（mole_box → mask → LaMa）
- D3 头发 6 个、衣物 4 个
- D4 多任务学生（一个模型学所有 preset）以减少 ORT session 数
- D5 用 PPR10K/FiveK 专家目标做「图灵风格 vs 人类修图师」对比评估

---

## 4. 执行顺序（当前）

```
A1 LaMa RE ──┐
             ├──► B1 blemish 对 ──► B2 训练 blemish ──┐
FFHQ 下载 ───┴──► B1 textured/neutral 对 ─► B2 训练 ×2 ─┼──► B3 验收/导出 ──► C1..C6
A2 manifest ─────────────────────────────────────────────┘
```

并行中：FFHQ/FiveK/CRHD 下载（后台）、`lama-re` subagent。
本会话立即做：A2 manifest → B1（先 textured/neutral_gray，不等 blemish）→ B2 训练启动。

---

## 5. 关键技术决策（已定）

### 程度参数更正：135/145不需要条件训练

已复查指定模型图：Textured135与ZXH145均只有单个3通道图像输入，无strength标量/通道。已恢复workflow在最终Blend阶段将value×0.01写入shader；因此程度不需要学习。产品应采用`R=student(image)`、`L=clamp(image+2R-1)`、`out=lerp(image,L,saturate(mask*degree/100))`，滑杆变化复用R。Body ZXH使用degree×0.02且额外肚脐保护；具体原始业务范围不外推。优先训练raw控制图，或训练未乘mask/degree的满强度LinearLight层，不能用固定70/60成品无条件外推整个范围。

用户最新指定：按程度100训练成品满强度端点，不训练程度。v3固定70/60训练已停止并保留检查点。新版本为`data/pairs-v4-strength100`、`runs-v4-strength100`，textured/neutral_gray目标程度均100。运行时`out=source+(endpoint-source)*(degree/100)`，mask已烘焙到endpoint时不可再乘一次mask。该端点混合对Face已证的0..100归一强度、相同源图和固定mask成立；Body业务×2与mask后饱和不能简单外推。DSH生成`bash-6d495101afc04480`，GPU1训练与导出`bash-00480effbd824f8c`。用0/25/50/75/100逐档与教师合成对照。祛斑预设值也改100但仍需教师资格验证，当前未启动祛斑训练。


1. **残差语义**：DeepRetouch 3ch 输出 ≈0.5 ± 残差，`gain` 把 ~1e-3 放大到可见；色度噪声随 gain 线性放大，默认 `chroma_keep=0.25`。换数据集先 `grid` 定标。
2. **祛瑕疵 = 检测 + 修复**，不是减法（已用真实斑点验证符号：减法会让斑点更黑）。LaMa 预处理以 A1 反编译为准；若 A1 不能闭合，用 PixelMaster 现有 Carve LaMa 做修复（输入 [0,1] RGB + 二值 mask，已验证可用），图灵 blemish(100) 只做检测。
3. **学生模型**：LightUNet 4.9 M，残差输出 ×0.1，全卷积可导出；训练目标 = 图灵输出，不是人类修图。
4. **不在 PixelMaster 替换 RAW/分割/检测**：图灵的 RAWCVT/Matting/Pose 与现有 Sapiens2/LibRaw 重叠，不动。
5. **合规**：图灵权重来自商业软件，manifest 标注「仅研发/非商业」，与现有 InsightFace/ModelScope 条目同级，不随安装包分发。
