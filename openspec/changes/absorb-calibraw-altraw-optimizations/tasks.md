# Tasks: absorb-calibraw-altraw-optimizations

## 1. OpenSpec 提案、设计拆解与内部追踪台账
- [x] 1.1 更新评估报告 [2026-12-31-calibraw-altraw-36-optimizations-evaluation.md](file:///home/choco/Downloads2/pixelmaster/docs/research/2026-12-31-calibraw-altraw-36-optimizations-evaluation.md) 中的 `#2`（拆分为 `2A Rawler` 与 `2B DR200/400+GainMap+坏点`）与 `#3`（富士 X-Trans 采用 `Greycard` 1ch `6×6` 直出路线）最终决策。
- [x] 1.2 创建 OpenSpec 变更 `absorb-calibraw-altraw-optimizations`（`proposal.md` / `design.md` / `specs/raw-color-ai-workbench-evolution/spec.md` / `tasks.md`）并通过 `openspec validate --strict` 初检。
- [x] 1.3 创建内部实施追踪台账 `docs/internal/2026-12-31-calibraw-altraw-absorption-tracker.md` 记录 RTX 5090 开图基线、三波 30 项任务拆分与验收证据入口。

## 2. Wave 1：开图/首帧极速化、选片体验、光学/AI 快赢与工程契约（15 项）
- [x] 2.1 **#4 WGSL 管线缓存补全与 UI 核心异步预热**：在 `raw_denoise` / `local_pro_grading` / `repair` / `ai_region` / `beauty_makeup` 传入 `pipeline_cache`；新增无锁构建的 `WgpuRenderEngine::prewarm_ui_core()` 并在 `pm-desktop/src/render.rs` 启动阶段异步预热 `Rgba16Float` 核心管线。
- [x] 2.2 **#5 `SourcePyramid` 去 360MB 冗余洗白与 `PMRAW01` 读取优化**：新增 `SourcePyramid::from_pre_sanitized` 与 `DecodedImage::pre_sanitized_unit_alpha` 免除 RAW 重复遍历，减少 `<=5120px` 主机端 `linear_level(0)`，提高 `restore_rgba_f16_from_rgb_f16` 并行度并优化 `pm-cache/src/blob.rs` 读取校验瓶颈。
- [x] 2.3 **#22 UI 锁竞争、直方图防抖与无效解码取消**：`workspace.rs` 直方图传 `self.editor.gesture`；`ThumbPool` 增加工程 epoch 丢弃过期缩略图；`pm-fast-preview` 校验最新前台源 ID 原子取消过时预览，`warm_zoom_display` 避让手势互斥。
- [x] 2.4 **#25 切图保持缩放位置 (`KeptView`) 与 `RAW+JPEG` 自动折叠**：`canvas.rs` 在代理纹理期间挂起 `KeptView` 等真实 `RenderExtent` 就绪后锚定；`filmstrip/index.rs` 与 `culling.rs` 按同目录 stem 折叠伴生 JPG 并跳过重复 AI 选片。
- [x] 2.5 **#2B-Fuji-DR 富士 `DR200/DR400` 欠曝补偿**：`raw.rs` 解析富士 `DevelopmentDynamicRange` / `AutoDynamicRange` 与 DNG `baseline_exposure` 差值输出 `withheld_exposure_ev`，并在 `decode.rs` 线性归一化阶段补偿 `+1/+2 EV`（带单测）。
- [x] 2.6 **#8 Nikon `LensID` 查找表与 Lensfun 防错配校验**：从 `AltRaw` 移植 `nikon_lens_id.rs` 接通 `raw.rs` 已读出的 `lens_id`，并在 `lensfun_provider.rs` 加入焦段范围与型号词 `passes_shot_lens_check` 防错配护栏（带单测）。
- [x] 2.7 **#10 `SameSideWeight` 边缘感知局部影调**：在 `tone_fields.wgsl` 9-tap guide 引入 `pow(1.0 - smoothstep(2.0, 3.5, abs(lc - ln)), 8.0)`（版本/参数门控保历史兼容），并自增 `SHADER_ABI_REV`。
- [x] 2.8 **#9-Lateral 无配置镜头自动横向去色差**：新建 `engine/src/optical/auto_ca.rs`，在 64×64 块拟合高对比中性径向边 `[k1_r, k2_r, k1_b, k2_b]` 并烘焙入已有 256-tap 光学 LUT（带单测，零额外 Pass）。
- [x] 2.9 **#14 ORT `FTZ+DAZ` / DML 显存省 / `.ort` `Disable + mmap`**：在 `pm-ai/src/session.rs` 实现 x86_64 RAII `ScopedDenormalAsZero` (`MXCSR`) 与 CPU `set_denormal_as_zero=1`；Windows 重型单次模型禁用 DML Arena；`retouch_endpoint.rs` `.ort` 加载启用 `GraphOptimizationLevel::Disable + mmap`。
- [x] 2.10 **#17 LaMa 上下文双边预降噪与 `16×16` 结构张量真颗粒**：`pm-ai/src/inpaint.rs` 对高 ISO 未掩码上下文做保边预降噪防 FFC 网格，将 `apply_adaptive_luma_grain` 升级为 96px 环带 `16×16` 结构张量一致性过滤真颗粒（带单测）。
- [x] 2.11 **#19-lite 天空蒙版零成本抑水面倒影**：`pm-ai/src/scene_seg.rs` 利用已有的 `Water` 类概率图衰减低位断连水面天空倒影。
- [x] 2.12 **#31-W1 缩放 EXIF/ICC 修复、JPEG `max_kb`、P3/AdobeRGB ICC v2 与 `.jxl` 导出**：修复 `handler.rs` 缩放 PNG/TIFF 丢元数据漏洞，新增 JPEG 体积上限二分、纯 Rust `Display P3` / `Adobe RGB` ICC v2 及 `zune-jpegxl` `.jxl` 导出，接入桌面端（带单测）。
- [x] 2.13 **#33 Lightroom `.xmp` 预设导入**：引入 `quick-xml`，实现 `engine/src/presets/xmp.rs` 解析 `crs:*` 标签与点曲线/HSL/校准映射到 `EditPreset` 并接入 `preset_picker.rs`（带单测）。
- [x] 2.14 **#36 Naga AST 结构体契约测试与 `rust/xtask`**：扩展 `pm-gpu-engine/tests/shaders.rs` 校验 Rust ↔ WGSL 结构体字节大小与偏移；创建 `rust/xtask` 实现 `arch-check` 与 `translations` 检查并补齐 Wave 1 新增 UI 文案 `en.rs` 翻译。
- [x] 2.15 **Wave 1 验收集成**：完成全部检查、`cargo test`、RTX 5090 RAW 打开延时复测并与基线对比写入内部台账。

## 3. Wave 2：色彩科学、局部混合/虚化/修复、DAM 进阶与 CLI/UI 回归（12 项）
- [x] 3.1 **#6 广色域工作边界收敛与末端选配 `ALDRT` DRT**：移除前端过度 `clamp`，在 `s5_tone_local` / `s7_color_finish` 增加版本门控 `ALDRT` 色调映射选项。
- [x] 3.2 **#7 1nm CIE + Ohno 正交白平衡**：实现 `engine/src/wb_ohno.rs` 与 `wb_model_version` 门控，替换 `s5_tone_local.wgsl` 高/低色温固定轴偏移。
- [x] 3.3 **#11 S5 线性三原色 `calibration_matrix_v2`**：在 S5 线性光域实现版本门控 Camera Calibration，保留 S7 HSV 向后兼容。
- [x] 3.4 **#13 `pcg3d` + Box-Muller 高斯胶片颗粒**：升级 `s7_color_finish.wgsl` `grain_v2` 并做桌面端效果对比。
- [x] 3.5 **#9-Defringe 纵向消紫绿边**：在 S1 后新增可开关且带 `-105°..15°` 肤色保护的 `s1_defringe.wgsl`。
- [x] 3.6 **#18 消除修复均值亮度归一化 + 2D 粗精寻源 + Multigrid**：增强 `pm-sdk/src/repair/` Spot/Patch 均值扣除与 `>=128px` `rayon` V-Cycle。
- [x] 3.7 **#20 非 NVIDIA 显卡真实显存探针**：在 `pm-gpu-engine/src/device_identity.rs` 用 `ash` 接入 `VK_EXT_memory_budget` 与 Windows `LUID -> IDXGIAdapter3`。
- [x] 3.8 **#23 局部调色混合模式**：复用 `ProGradingRecordGpu.detail1[3]` 空闲槽支持 `Normal / Luminosity / Color / SoftLight / Multiply / Screen` 混合。
- [x] 3.9 **#24 2.5D Depth-Aware Lens Blur**：按需调用 `DepthEstimator` + 前景 `person_mask` 升级并接入桌面端多层散景虚化面板。
- [x] 3.10 **#26/#27/#28/#29 DAM 与序列化四大升级**：历史悬停实时预览+命名快照、`MakerNote` 直读 AF 对焦点评分、基于 `group_id` 的连拍堆栈+增量补扫、`Arc<PhotoEntry>` + 流式无 DOM `.pmn` 保存。
- [x] 3.11 **#31-W2 + #34 导出水印画框与 Guided Upright**：新增可配置文本/图片水印及画框导出；在 `auto_geometry.rs` 与构图面板新增 2–4 条手动引导线 3 参数求解。
- [x] 3.12 **#35 + #37 无头 `rust/pm-cli` 与无头 GPU UI 截图回归**：新建 `rust/pm-cli` 包装 `pm-sdk::Session`，完成 `ui_review_tests` + `xtask baseline-run` 关键界面截图回归并纳入验证。

## 4. Wave 3：Rawler 互备、GPU 21-tap LMMSE 去马赛克与富士 X-Trans AI 降噪
- [x] 4.1 **#2A `rawler` JPEG-XL DNG 双解码器与安全护栏**：引入 `rawler = "=0.8.0"` 实现 `DNG -> Rawler first` / `Proprietary -> LibRaw first`，内置 15 行 `0xFF 0xDD` DRI 重启间隔检测与 `catch_unwind`，验证 `.github/actions/setup-desktop` 兼容性。
- [x] 4.2 **#2B 传感器热/死坏点修补与 DNG Stage2**：新增 `sensor_defects.rs`（零值与 8× 邻域热像素修补）与 `dng_stage2.rs`（`OpcodeList2` 与将 `GainMap` 移至 HCG 高光重建后）。
- [x] 4.3 **#1 GPU `21-tap LMMSE` + `HCG` + 紧凑 `PMRAW02`**：扩展 `raw.rs` 为 `acquire_bayer_with_meta`、在 `pm-gpu-engine` 新增 `s0_raw_demosaic.rs`（移植 AltRaw `21-tap LMMSE` + `HCG`），缓存 2 B/px `PMRAW02` 并砍掉开 RawNIND 时重复调两次 `raw::develop`。
- [x] 4.4 **#3 富士 X-Trans 1 通道 `6×6` AI 联合去马赛克降噪**：泛化 `raw.rs` `CfaPattern::XTrans`、契约与 GPU `aux_raw_xtrans_prepare/finish.wgsl`（`672×672` / `96px=16×6` / Anscombe VST + 64px smoothstep 羽化 + 3×3 高光回退），接入 `Greycard` `xtrans-fast/best.onnx` 并完成专属 50 图与富士 RAF 实拍验证。

## 5. 全量编译、基准复测、视觉回归与 OpenSpec 严格校验
- [x] 5.1 运行全量 `cargo check --locked --workspace --all-targets`、`cargo test --locked --workspace` 与 `--features local-retouch` / 默认发布构建检查。
- [x] 5.2 使用真实 ARW / CR3 / RAF / JXL-DNG 样本跑完端到端速度基准与视觉验收，确认直通 `1.75 ms`、无像素回归、无内存/显存泄露并完整记录数据。
- [x] 5.3 完成 `tasks.md` 全部勾选项与 `docs/internal/2026-12-31-calibraw-altraw-absorption-tracker.md` 证据闭环，通过 `openspec validate --all --strict`。
