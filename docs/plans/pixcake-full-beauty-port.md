# PixCake 完整美颜移植清单

## 目标与口径

目标是把 `pixcake_2.zip` 中美颜相关的真实算法逐项接入 PixelMaster 现有 GPUI、Halide 像素引擎和 AI runtime，而不是把现有自研近似重命名为 PixCake。背景替换、会员、挑图、衣物和宠物等非人像美颜功能单独记录，不用它们混淆美颜完成数。

分析对象仍是 SHA-256 `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84` 的 `pix-worker.exe`。参数证据为 `build/tmp/pixcake-defaultBeautifyParams.json`，版本说明为 `build/tmp/pixcake-version-guide-config.json`；这些大文件和分析导出继续留在未提交的 build 目录。

## 参数树审计

当前参数文件有 **494 条记录、442 个唯一 key、482 个 flag**。其中 398 条带 `Portrait`，70 条带 `Makeup`，370 条为根记录、124 条为子记录。重复 flag 包括 Female/Male/Child/Older 变体；重复 key 不一定表示同一效果，必须按完整记录及 `(flag,key,person)` 区分。

互斥审计分类如下。“真实核心”只表示已接入恢复的 `PortraitureCPU`，不表示整个 PixCake 产品逐像素一致；“自研近似”有实际像素或液化路径，但不是恢复的 PixCake 算法。

| 分类 | 记录 | 真实核心 | 自研近似 | 缺失 |
|---|---:|---:|---:|---:|
| 皮肤 | 69 | 4 | 12 | 53 |
| 脸部轮廓 | 63 | 0 | 9 | 54 |
| 眼睛 | 88 | 0 | 9 | 79 |
| 鼻子 | 11 | 0 | 1 | 10 |
| 嘴/牙 | 28 | 0 | 5 | 23 |
| 眉毛 | 20 | 0 | 0 | 20 |
| 头发 | 16 | 0 | 0 | 16 |
| 身体 | 33 | 0 | 0 | 33 |
| 妆容 | 70 | 0 | 0 | 70 |
| 其他/非美颜 | 96 | 0 | 0 | 96 |
| **合计** | **494** | **4** | **36** | **454** |

真实核心四项是 `NeutralGrayFlatness`、`NeutralGrayStereoscopic` 及其固定 0.8 子比例 `NeutralGrayFacial`/`NeutralGrayContour`，对应两个用户滑杆，不是四个独立控件。`keep_texture` 只有旧工程字段，没有有效效果接线，不计为实现。

## 逐组移植与验收

- [ ] 皮肤与瑕疵：质感磨皮、高低频、脸/身体水润、皮肤纹理、祛斑祛痘及子项、油光、肤色统一、美白/红润及皱纹等。
- [ ] 脸部轮廓：瘦脸/小脸、V 脸、左右独立参数、颧骨/下颌/额头、3D 塑颜、提拉和丰盈。
- [ ] 眼部：黑眼圈/眼袋/眼纹、眼形/眼距/瞳孔、亮眼/虹膜/眼神光、对称及左右独立参数。
- [ ] 鼻、嘴和牙齿：鼻形、嘴形、牙齿美白/整齐、微笑及嘴唇调整。
- [ ] 眉毛和头发：眉形/眉色、发际线、发量、发色及头发瑕疵。
- [ ] 身体：身体皮肤、身体塑形、手部/足部相关美颜。
- [ ] 妆容：完整妆容、卸妆、素材路径和程度/保护参数。

每个效果或 coherent 算法族必须完成：

1. 原生类、执行入口、常量和参数换算的静态证据；能动态差分时增加原生 golden。
2. 使用现有参数/工程兼容策略接入，不为未实现功能添加空滑杆。
3. 单一 Halide 像素管线和既有 AI runtime；不增加 Rust RGB 渲染旁路或第二导出器。
4. 零强度、非目标区域不变、正负/左右/人物变体、奇数尺寸、预览/导出/分块一致性测试。
5. CPU/CUDA 实际 worker 像素验证；OpenCL 不可用时明确记录，不静默标为通过。

## 已确认的原生恢复入口

- `HLFreqRetouch`：SurfaceBlur RTTI `0x14c0a1390`、lambda `0x14761a920`，核心 `0x147616f80`、helper `0x147617490`；BrightnessReduction `0x14761aa20`、BlendAlpha `0x14761ab30`。SurfaceBlur 直接维护三通道直方图，与当前自研频带不同。
- `HighlightShadowEnhancer::process`：RTTI `0x14c0e3680`、执行体 `0x147f026e0`，为 8-bit RGB、双掩码和 LUT 的 CPU 混合；LUT 生产者仍待恢复。
- `FaceLiftingResult::fill_shift_dxy_map`：`0x147f80f80/0x147f81060`；ROI flow 后段 `0x147f80d60/0x147f80e70`。当前高斯 anchor 场不是同一算法，完整控制场求解未恢复。
- `SkinDBResult::apply`：`0x146b01c90/0x146b02380`，差值混合 helper `0x1437970d0`。共用后处理不能冒充各肤色功能的完整核心。
- 五官/身体 warp、亮眼、牙齿、妆容和发色另有明确 GLSL/素材路径；只有模块名字或参数表时不计为算法已恢复。
- 检测、对齐和分割模型只作为 AI 边界。现有 SCRFD、2D106、SegNeXt、Sapiens 与 PixCake 模型不是已证明等价的替代品。

## 当前状态和边界

- `PortraitureCPU` 已完成静态恢复、release CPU/CUDA 像素合同、preview/export/分块一致性和真实 RAW 皮肤组 UI 验收，详见 `pixcake-portraiture-port.md`。全尺寸 CUDA preview 约 5.8 秒/帧，性能优化仍是独立任务。
- 现有皮肤、肤色、眼部和几何自研近似尚未被上述真实算法逐项替换，不能计为完整美颜。
- 尚未运行 Windows PixCake 做整产品动态差分；模型/资源不解密，不能用猜测补全 JSON 未提供的范围、默认值或算法。
- 完成条件是全组逐项勾选并有证据，不是 25 个现有滑杆都有可见变化。
