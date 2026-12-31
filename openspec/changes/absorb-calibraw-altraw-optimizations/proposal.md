# Proposal: 吸收 CalibRaw 与 AltRaw 核心工程与算法优化（30 项三波次实施）

## Why

基于对 [CalibRaw](file:///home/choco/Downloads2/pixelmaster/docs/research/2026-12-31-calibraw-analysis.md) 与 [AltRaw / AlcedoStudio](file:///home/choco/Downloads2/pixelmaster/docs/research/2026-12-31-alcedostudio-analysis.md) 的源码审计以及 RTX 5090 本机冷/热开图实测（`DSC08947.ARW` 32.95 MP / `383A0158.CR3` 45.12 MP），PixelMaster 现役引擎虽然拥有 35+ 商用 1:1 美颜模型和 `1.75 ms` 直通 GPU L3 管线，但在以下几个关键环节存在显著短板：

1. **冷启动 WGSL 编译与上传/缓存读放大**：首帧渲染 `CorePipeline` 同步编译耗时 `1,394.54 ms` 且 5 处辅助管线漏传 `cache: None`；`SourcePyramid::new` 对 RAW `f16` 重复洗白分配 360 MB 并做主机端 mip 下采样导致 `upload` 达 `318–371 ms`；`PMRAW01` 命中读取做第二遍全量 SHA-256 扫盘耗 `431–684 ms`；CPU LibRaw AHD 去马赛克达 `786–802 ms`。
2. **格式覆盖与光学/局部影调短板**：`LibRaw 0.22.3` 不支持 iPhone 16/17 ProRAW JPEG-XL DNG；富士 `DR200/DR400` 欠曝补偿未读取导致直出暗 1–2 档；富士 X-Trans 不支持 AI RAW 降噪；`lens_id` 已读取但未接入 Nikon 查表与 Lensfun 防错配校验；`tone_fields.wgsl` 无 `same_side_weight` 导致逆光拉影调易出白边；高 ISO LaMa 填充易出 FFC 周期伪影与假电子噪点。
3. **高阶色彩、选片 DAM 与工程质量防线**：缺切图保持缩放 (`KeptView`) 与 `RAW+JPEG` 折叠、MakerNote AF 框选片评分、`.xmp` 预设导入、P3/AdobeRGB/JXL/`max_kb` 导出、`.pmn` 5k 保存流式瘦身、`xtask` 架构/翻译/WGSL 结构体对齐校验与无头 UI 截图回归。

## What Changes

本变更将经详细源码评估（[36 项评估台账](file:///home/choco/Downloads2/pixelmaster/docs/research/2026-12-31-calibraw-altraw-36-optimizations-evaluation.md)）后拍板的 **30 项高 ROI 优化**拆分为三波实施（已按用户要求并结合架构边界明确排除 `#16`、`#32`、`#12`、`#15`、`#21` 静态换页、`#30` CLIP、`#38` 平板/签名更新器、机械盘 `serialized_reads`、`xtrans_interpolate.slang`、220 GMAC/MP 的 3ch RawNIND UtNet2 以及全链路强切 Rec.2020）：

- **Wave 1（15 项：开图提速、选片刚需、光学/AI 快赢与工程契约）**：
  - `#4` 补齐 5 处 `wgpu::PipelineCache` 泄露并后台非阻塞预热 UI `CorePipeline`；
  - `#5` `SourcePyramid::from_pre_sanitized` 去 360 MB 冗余洗白与 GPU mip 快路径 + `PMRAW01` 读校验/并行恢复加速；
  - `#22` `workspace.rs` 直方图手势防抖透传、`ThumbPool` epoch 取消、`pm-fast-preview` 最新优先原子取消；
  - `#25` 切图保持缩放与归一化中心 (`KeptView` 等待真实 `RenderExtent`) + 同目录 `RAW+JPEG` 伴生折叠与跳过重复选片；
  - `#2B-Fuji-DR` 富士 `DR200/DR400` (`+1/+2 EV`) 曝光补偿；
  - `#8` Nikon `LensID` 查找表接通与 Lensfun 焦段/型号防错配校验；
  - `#10` `tone_fields.wgsl` 2.0–3.5 EV `same_side_weight^8` 边缘止边；
  - `#9-Lateral` 无配置镜头自动横向去色差（64×64 块拟合写入 256-tap LUT）；
  - `#14` x86_64 RAII `MXCSR FTZ+DAZ` + 重模型 DirectML 禁用 Arena + `.ort` `Disable + mmap`；
  - `#17` LaMa 上下文双边预降噪与 96px 环带 `16×16` 结构张量真颗粒回填；
  - `#19-lite` 场景分割零成本 `Water` 抑制假天空倒影；
  - `#31-W1` 修复缩放 PNG/TIFF 漏插 ICC/EXIF 漏洞、增加 JPEG `max_kb` 二分、`Display P3` / `Adobe RGB` 纯 Rust ICC v2 与 `zune-jpegxl` `.jxl` 导出；
  - `#33` Lightroom `.xmp` (`crs:*`) 预设导入与兼容提示；
  - `#36` Naga AST Rust ↔ WGSL 结构体字节对齐契约单测 + `rust/xtask` (`arch-check` / `translations`)。
- **Wave 2（12 项：色彩科学、局部混合/虚化/修复、DAM 进阶与 CLI/UI 回归）**：
  - `#6`/`#7`/`#11`/`#13` 保 `linear sRGB + excess` 前端与选配 `ALDRT` DRT、1nm CIE Ohno 白平衡、S5 `calibration_matrix_v2`、`pcg3d` 高斯颗粒（全数版本门控保护旧工程）；
  - `#9-Defringe` `-105°..15°` 肤色保护纵向消紫绿边；
  - `#18`/`#20`/`#23`/`#24` 均值归一化+2D+Multigrid 修复、非 NVIDIA `VK_EXT_memory_budget`/DXGI LUID 显存探针、`local_pro_grading` `detail1[3]` 混合模式、按需 `DepthEstimator` 2.5D 镜头虚化；
  - `#26`–`#29` 历史悬停预览+命名快照、MakerNote AF 对焦点选片评分、连拍堆栈 (`group_id`) + 目录增量扫图、`Arc<PhotoEntry>` + 无 DOM 流式 `.pmn` 保存；
  - `#31-W2`/`#34`/`#35`/`#37` 导出水印与画框、2–4 条手动引导线 `Guided Upright`、无头 `rust/pm-cli`、精简无头 GPU UI 截图回归 (`ui_review_tests` + `xtask baseline-run`)。
- **Wave 3（Deep RAW 与富士 X-Trans AI 降噪）**：
  - `#2A` 纯 Rust `rawler` 双解码器互备（主攻 Apple ProRAW / JPEG-XL DNG + 15 行 `DRI` 重启标记预检 + `catch_unwind` 兜底，`.github/actions/setup-desktop` 同步支撑）；
  - `#2B` `sensor_defects` 热/死像素修补与 `dng_stage2` (`OpcodeList2` + `GainMap` 移至 HCG 后)；
  - `#1` `libraw_unpack` 紧凑 `PMRAW02` (2 B/px) + WGSL `21-tap LMMSE` 去马赛克与 `HCG` 高光重建（砍掉开 RawNIND 时重复调两次 `raw::develop`）；
  - `#3` 富士 X-Trans 1 通道 `6×6` 相位对齐 AI 联合去马赛克降噪（`Greycard` `[1,1,672,672] -> [1,3,672,672]` + Anscombe VST + 64px smoothstep 羽化 + 3×3 高光回退）。

## Capabilities

### New Capabilities
- `raw-color-ai-workbench-evolution`: 涵盖极速 RAW/WGSL 冷启动、高精度光学与边缘影调、扩展导出与 Lightroom XMP 导入、Ohno/ALDRT 色彩科学、高效 DAM/CLI/回归测试工具链、GPU LMMSE RAW 解码、Rawler JXL-DNG 互备及富士 X-Trans 直接马赛克 AI 降噪。

### Modified Capabilities

## Impact

- 涉及 Rust Crate：`rust/pm-cache`、`rust/pm-render-contract`、`rust/pm-gpu-engine`、`rust/engine`、`rust/pm-ai`、`rust/pm-sdk`、`rust/pm-desktop`，以及新增 `rust/xtask` 与 `rust/pm-cli`。
- 严格保留 35+ 商用美颜模型 `sRGB + excess` 契约与 `1.75 ms` 直通 GPU L3 视口；历史 `.pmn` 工程通过 `#[serde(default)]` 与版本门控保持像素向后兼容；不触碰外部未提交的 `config/model-manifest.json` 改动。
