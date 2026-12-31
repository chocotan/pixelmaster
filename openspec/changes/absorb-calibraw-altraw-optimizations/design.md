# Design: 吸收 CalibRaw 与 AltRaw 优化的三波架构设计

## 1. 核心架构不变量（Invariants）
1. **保卫 35+ 商用美颜与 `1.75 ms` GPU L3 直通护城河**：
   - `s3_surface` / `s4_skin_tone` / `s6_cosmetics`、`TransferL3Pass` 及 `pm-desktop` `direct_preview` 继续以 **sRGB `[0, 1]` + `excess`** 作为内部约定。
   - **#6 广色域与 `ALDRT` 采用“不破坏契约的末端孤岛”**：前端不再提前对合法宽色域负通道与 `>1.0` 线性高光做粗暴 `clamp(0.0, 1.0)`；`ALDRT` 作为可选 Tone Mapping 孤岛在 `s5_tone_local` / `s7_color_finish` 经显式 `tone_mapping_mode`（默认兼容旧工程）启用。
2. **所有改变像素数学的升级全部版本门控**：
   - 富士 `DR200/DR400` 补偿仅当实际存在 `DevelopmentDynamicRange >= 200` 时在 RAW 解码生效（Sony ARW / Canon CR3 为 `0.0 EV`，零像素漂移）；
   - `same_side_weight`（#10）、`wb_model_version` Ohno 白平衡（#7）、`calibration_matrix_v2`（#11）、`grain_v2`（#13）通过 `#[serde(default)]` 或版本标记向旧 `.pmn` 兼容；
   - `SHADER_ABI_REV` 每次修改 `.wgsl` 即自增，自动失效旧 `PMWGPUP1` 管道缓存并孤立异常块。
3. **CI `--locked`、`sparse-checkout` 与跨平台兼容**：
   - 新增 `rust/xtask` 与 `rust/pm-cli` 均放在 `rust/` 下以命中 `.github/workflows/ci.yml` 的 `sparse-checkout`。
   - `LibRaw` C 绑定与结构体访问必须兼容 CI 下载的 `LibRaw 0.22.3`；x86_64 SIMD/MXCSR 严格包裹 `#[cfg(target_arch = "x86_64")]`。

## 2. 分波关键设计细节

### Wave 1：零卡顿开图、选片、光学/AI 快赢与导出契约
- **`#4` 预热与零 `cache: None`**：
  - 将 `ctx.pipeline_cache()` 透传到 `raw_denoise`、`local_pro_grading`、`repair`、`ai_region`、`beauty_makeup/tile`；
  - `WgpuRenderEngine::prewarm_ui_core()` 先加短锁确认 `self.core.is_none()` 后释放 `self.inner`，在无锁状态构建仅 `Rgba16Float` 预览核 `CorePipeline::new_cached` 并写盘管道缓存，然后回锁安装，彻底消除首张 RAW 打开时 `1,394.54 ms` 同步阻塞。
- **`#5` & `#22`**：
  - `DecodedImage` 新增 `pre_sanitized_unit_alpha: bool`（由 `u16_to_f16_lut` / RAW LUT 直接保证有限性与 `0x3c00` Alpha），支持 `SourcePyramid::from_pre_sanitized` 跳过 360 MB 重分配和 8 核遍历；`pm-cache/src/blob.rs` 避免对大载荷在每块校验之外重复做高开销阻塞操作并提升 `restore_rgba_f16_from_rgb_f16` 并行度；
  - `pm-desktop/src/app/workspace.rs` 向 `display.histogram` 传 `self.editor.gesture`；`ThumbPool` 用 `epoch: Arc<AtomicU64>` 丢弃旧工程缩略图任务；`pm-fast-preview` 校验 `foreground_source` 抛弃过时帧请求。
- **`#25` & `#2B-Fuji-DR`**：
  - `Canvas` 引入 `KeptView { enabled, scale_ratio, center_uv }` 与 `pending_kept_view`，在切换照片时先挂起，避开 `seed_proxy_texture` 代理尺寸干扰，待完整 `RenderExtent` 返回后再锚定缩放和位置；
  - `filmstrip/index.rs` 按同目录小写 `stem` 构建 `RawCompanions` 伴生映射，默认折叠伴生 `.jpg/.jpeg` 且跳过重复 AI 选片；
  - `engine/src/raw.rs` 解析富士 `makernotes.fuji.DevelopmentDynamicRange` / `AutoDynamicRange`，计算 `withheld_exposure_ev` 并补偿至线性 RAW 归一化阶段。
- **`#8` / `#10` / `#9-Lateral`**：
  - 新增 `engine/src/optical/nikon_lens_id.rs` 对接 `raw.lens_id`，并在 `lensfun_provider.rs` 加入焦段范围与型号词校验；
  - `tone_fields.wgsl` 对周围 8 个 guide taps 引入 `pow(1.0 - smoothstep(2.0, 3.5, abs(lc - ln)), 8.0)`；
  - `engine/src/optical/auto_ca.rs` 对 64×64 块径向边缘求解 R/G、B/G 二次多项式位移并写入 `OpticalLut`。
- **`#14` / `#17` / `#19-lite`**：
  - `pm-ai/src/session.rs` 实现 `ScopedDenormalAsZero` (`MXCSR FTZ+DAZ`) 与重模型 DML Arena 禁用；`retouch_endpoint.rs` `.ort` 读盘启用 `GraphOptimizationLevel::Disable` + mmap；
  - `pm-ai/src/inpaint.rs` 加入上下文高 ISO 双边预降噪与 96px 环带 `16×16` 结构张量 `GrainBank`；
  - `pm-ai/src/scene_seg.rs` 利用已有 `Water` 通道抑制作假水面天空倒影。
- **`#31-W1` / `#33` / `#36`**：
  - 修复 `handler.rs` 缩放 PNG/TIFF 丢弃 ICC/EXIF；纯 Rust 实现 `ExportColorSpace`（`Srgb` / `DisplayP3` / `AdobeRgb` ICC v2）、JPEG `max_kb` 质量二分、`zune-jpegxl` `.jxl` 导出；
  - `quick-xml` 实现 Lightroom `.xmp` `crs:*` 解析器 `engine/src/presets/xmp.rs`；
  - 扩充 `pm-gpu-engine/tests/shaders.rs` Naga AST 偏移/大小/绑定断言，并新增 `rust/xtask` (`arch-check`, `translations`)。

### Wave 2：色彩、局部混合/虚化/修复、DAM 进阶、CLI 与截图回归
- 色彩四件套 (`#6`, `#7`, `#11`, `#13`) 以版本门控入驻 `s5_tone_local.wgsl` / `s7_color_finish.wgsl` 与 `wb_ohno.rs`；
- 纵向紫绿边消除 `s1_defringe.wgsl` (`#9-Defringe`)、均值归一化 + 2D + Multigrid 修复 (`#18`)、`VK_EXT_memory_budget` / DXGI LUID 非 NVIDIA 显存探针 (`#20`)、复用 `detail1[3]` 空闲槽的局部混合模式 (`#23`) 与按需 `DepthEstimator` 2.5D 镜头虚化 (`#24`)；
- 历史悬停 + 命名快照 (`#26`)、绕过 `exif_export` 剥离路径的 MakerNote AF 对焦点评分 (`#27`)、基于 `group_id` 的连拍堆栈 + 目录增量扫图 (`#28`)、`Arc<PhotoEntry>` + 流式无 DOM `.pmn` 保存 (`#29`)；
- 导出水印与画框 (`#31-W2`)、2–4 条手动引导线 `Guided Upright` (`#34`)、无头 `rust/pm-cli` (`#35`) 与精简无头 GPU `ui_review_tests` + `xtask baseline-run` (`#37`)。

### Wave 3：Deep RAW 管线重构与富士 X-Trans AI 联合降噪
- **`#2A` (`rawler = "=0.8.0"`)**：新增 `engine/src/rawler_loader.rs`，对 DNG（尤其是 iPhone 16/17 ProRAW JPEG-XL DNG）优先走 `rawler`、专有格式优先走 `LibRaw` 并以 `rawler` 兜底；封装 15 行 `ljpeg_has_restart_interval()` 检测 `0xFF 0xDD` DRI 重启标记转回 LibRaw 修复 Galaxy S24 DNG 花屏，全程以 `catch_unwind` 包裹；
- **`#2B` + `#1` (`PMRAW02` + GPU LMMSE/HCG)**：`raw.rs` 增加 `acquire_bayer_with_meta`、`sensor_defects.rs` 修复零值与热坏点、`dng_stage2.rs` 处理 `OpcodeList2` 与 HCG 后置 `GainMap`；在 `pm-gpu-engine` 新增 `s0_raw_demosaic.rs`（AltRaw 21-tap LMMSE + HCG 高光重建），缓存紧凑 `PMRAW02`（2 B/px U16）并消除 `RawNIND` 重复 `raw::develop`；
- **`#3`（富士 X-Trans AI 联合去马赛克降噪）**：泛化 `raw.rs` 为 `CfaPattern::Bayer([[u8;2];2]) | CfaPattern::XTrans([[u8;6];6])`；采用 **`Greycard` 1 通道 `6×6` 相位对齐直出模型 (`xtrans-fast.onnx` / `xtrans-best.onnx`, `[1, 1, 672, 672] -> [1, 3, 672, 672]`, 96px=16×6 重叠)** + Anscombe 泊松-高斯 VST 正逆变换，并复用 PixelMaster 现役 `64px` smoothstep 瓦片羽化与 `3×3` 高光截断保护混合；在 `ml/eval/` 或专用 X-Trans 验收集验证达标后完成集成。
