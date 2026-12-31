# RAW、色彩科学、AI 降噪与桌面工作台架构演进规格

## Purpose

通过吸收 `CalibRaw` 与 `AltRaw` 的核心工程实践与算法设计（包含去马赛克、Rawler 格式兼容、富士 DR/X-Trans AI 降噪、边缘止边影调、Ohno/ALDRT 色彩科学、局部虚化/混合、LaMa 真颗粒与高效选片/导出/自动化门禁），全面消除 PixelMaster 的首帧冷启动与 RAW 解码延迟瓶颈并补齐专业摄影全链路能力。

## ADDED Requirements

### Requirement: 首帧异步管线预热、零冗余源金字塔与无锁竞争交互
系统 SHALL 在桌面渲染器初始化时于后台异步预编译核心显示 WGSL 管线并修复持久化管道缓存漏传，同时消除已清洗 RAW 数据的主机侧重复遍历与 UI 手势/切图阻塞。

#### Scenario: 首次打开 RAW 时的冷着色器编译与管道缓存命中
- **WHEN** 用户启动 `pm-desktop` 后在图库停留并首次打开一张 RAW 照片，或者再次打开任意辅助管线（`raw_denoise` / `local_pro_grading` / `repair` / `ai_region` / `beauty_makeup`）
- **THEN** 后台 `prewarm_ui_core` 在不持有渲染互斥锁的情况下提前完成 `Rgba16Float` 核心管线编译并写入持久化 `ManagedPipelineCache`，全部 5 处辅助管线均传入 `pipeline_cache` 而不再使用 `cache: None`

#### Scenario: RAW 源图像零冗余上传与高速交互取消
- **WHEN** 引擎装载已经过有限值与单位 Alpha 清洗的 RAW `DecodedImage`，或用户在编辑手势中连续快速切换照片/工程
- **THEN** `SourcePyramid::from_pre_sanitized` 直接复用该缓冲避免 360 MB 重复扫描分配与主机端 mip 重建；`workspace` 向直方图传入 `gesture` 延迟回读；`ThumbPool` 与 `pm-fast-preview` 依据工程 epoch 和最新前台源 ID 立即放弃过时解码任务

### Requirement: 高速选片保持视角、伴生折叠、历史快照、AF 对焦点与富士 DR 补偿
工作台与解码引擎 SHALL 在快速切图、连拍筛选与富士机内动态范围模式下提供准确的曝光还原与高效选片体验。

#### Scenario: 切图保持缩放视角与 RAW+JPEG 伴生自动折叠
- **WHEN** 用户放大局部细节后使用「切图保持缩放」切换下一张照片，或工程目录中同时存在同名 RAW 与伴生 `.jpg/.jpeg`
- **THEN** 画布在代理预览阶段挂起 `KeptView`，待新照片真实 `RenderExtent` 就绪后恢复对应归一化焦点与缩放倍率；胶片条默认将同 stem `.jpg/.jpeg` 折叠至主 RAW 卡片并跳过伴生 JPEG 的重复 AI 选片推理

#### Scenario: 富士 DR200/DR400 曝光补偿、MakerNote AF 框与 .pmn 流畅保存
- **WHEN** 打开开启了富士 `DR200` / `DR400` 的 RAW 照片、执行无人脸偏心构图照片的 AI 选片清晰度评分、在历史记录中悬停或切换连拍堆栈、或保存 5,000+ 张大工程
- **THEN** `raw.rs` 自动读取富士动态范围标记并在线性域补偿 `+1.0` / `+2.0 EV`；`culling` 结合 MakerNote 原始 AF 对焦点评估清晰度；历史面板支持悬停预览与命名快照；胶片条支持 `group_id` 连拍堆栈折叠及增量扫描；`.pmn` 使用 `Arc<PhotoEntry>` 与流式直写避免主线程冻结

### Requirement: 光学防错配校验、边缘感知局部影调、自动去色差与版本门控色彩科学
引擎与 GPU 着色器 SHALL 在不破坏历史 `.pmn` 工程像素结果与 `sRGB + excess` 美颜契约的前提下，消除逆光白边、补全 Nikon/无配置镜头校正并引入 Ohno 白平衡与可选 ALDRT/pcg3d 能力。

#### Scenario: Nikon LensID 查表、Lensfun 焦段校验、Auto CA 与 SameSideWeight
- **WHEN** 导入仅有 numeric `LensID` 的尼康 RAW 或缺少 Lensfun 配置文件的高反差镜头 RAW，或对高反差剪影拉高阴影/降低高光
- **THEN** 引擎通过 `nikon_lens_id` 表匹配镜头且 `passes_shot_lens_check` 阻止焦段或型号不符的误匹配；无配置横向色差通过 64×64 块估计自动写入光学 LUT；`tone_fields.wgsl` 施加 2.0–3.5 EV `same_side_weight^8` 权重消除边缘光晕，同时按需支持 `-105°..15°` 肤色保护纵向消紫绿边

#### Scenario: 选配 ALDRT、Ohno 白平衡、S5 线性 Calibration 与 pcg3d 胶片颗粒
- **WHEN** 新修工程或启用新版色彩科学开关后调节色温/色调、三原色校准、高光压缩或胶片颗粒
- **THEN** 前端保留宽色域负通道与 `>1.0` 线性高光，采用 1nm Ohno 普朗克白平衡、线性 `calibration_matrix_v2`、可选 `ALDRT` DRT 及 `pcg3d` 高斯分布颗粒；既有的历史 `.pmn` 快照保持默认兼容不变

### Requirement: AI 运行时提速、LaMa 真颗粒、Multigrid 修复、局部混合与 2.5D 镜头虚化
AI 与修复模块 SHALL 在保持高精度分割的前提下加速 CPU/DML 推理，消除高 ISO 消除笔网格，并增强局部调色与景深虚化。

#### Scenario: ORT FTZ+DAZ/mmap、LaMa 真颗粒与水面倒影抑制作业
- **WHEN** 在 CPU/DirectML 运行 AI 会话、使用 LaMa 对高 ISO 噪声照片进行消除修复、使用手工修补大笔触，或生成「天空 (AI)」蒙版
- **THEN** CPU 推理启用 `MXCSR FTZ+DAZ` 与 `.ort` `Disable + mmap`、重型 DML 单次模型禁用显存池；LaMa 对高噪上下文施加双边预过滤并通过 96px 环带结构张量校验采集 `16×16` 真实颗粒填充；大于 `128px` 的修复改用 2D 粗精寻源与 Multigrid 泊松求解；`scene_seg` 利用已有 `Water` 通道抑制水面倒影误判

#### Scenario: 局部混合模式、非 NVIDIA 显存探测与 2.5D 镜头虚化
- **WHEN** 在局部精修蒙版切换混合模式、开启 2.5D 镜头虚化，或在 AMD/Intel 显卡启动多模型调度
- **THEN** `local_pro_grading` 复用 `detail1[3]` 槽位提供 `Luminosity` / `Color` / `SoftLight` 等模式；开启虚化时按需调用 `DepthEstimator` 与前景人像掩码隔离边界；`device_identity` 通过 `VK_EXT_memory_budget` 或 DXGI LUID 获取真实可用显存而非退化回 3.5 GB 默认值

### Requirement: 扩展导出格式、Lightroom XMP 导入、Guided Upright、无头 CLI 与契约回归
应用与工具链 SHALL 补齐专业交付格式、生态迁移、透视辅助与自动化结构/界面验收能力。

#### Scenario: 缩放 EXIF/ICC 修复、P3/AdobeRGB/JXL/max_kb 与水印画框导出
- **WHEN** 用户导出经长边缩放的 PNG/TIFF、指定 JPEG 最大文件体积 `max_kb`、选择 `Display P3` / `Adobe RGB` / `.jxl` 格式，或叠加自定义水印与画框
- **THEN** 缩放导出不再丢失 ICC 与 EXIF 元数据；JPEG 自动在质量区间二分满足体积上限；`.jxl` 与宽色域 ICC v2 仅用纯 Rust 生成并正确写入；水印/边框随成片稳定输出

#### Scenario: Lightroom .xmp 导入、Guided Upright、pm-cli 与自动化结构/UI 回归
- **WHEN** 导入 Lightroom `.xmp` 预设、在构图工具画 2–4 条透视引导线、通过 `pm-cli` 无头批处理，或运行 CI 架构/着色器/UI 基线门禁
- **THEN** `.xmp` 解析映射至 `EditPreset` 并给出不兼容项提示；Guided Upright 求解 `[straighten, keystone_v, keystone_h]` 而不破坏 S1 历史参数；`xtask` 强制校验分层依赖、中英文 `tr()` 覆盖率以及 Naga AST 结构体字节偏移；`ui_review_tests` 可执行无头关键界面与弹窗视觉回归

### Requirement: 混合 RAW 解码器（Rawler + GPU 21-tap LMMSE/HCG）与富士 X-Trans AI 降噪
系统 SHALL 支持苹果 JPEG-XL ProRAW DNG 与热坏点/GainMap 后置，并通过 GPU 21-tap LMMSE/HCG 与 1 通道 `6×6` 直接马赛克网络分别加速 Bayer 解码与解锁富士 X-Trans AI 降噪。

#### Scenario: Rawler JPEG-XL DNG 双解码防呆、坏点修补与 GPU 21-tap LMMSE/HCG
- **WHEN** 打开苹果 ProRAW JPEG-XL DNG、高对比高亮 Bayer RAW（含开与不开 AI RAW 降噪两种路径）或存在热/死像素的传感器的原始数据
- **THEN** JPEG-XL/Lossy DNG 经带 15 行 `0xFF 0xDD` DRI 重启标记检查与 `catch_unwind` 保护的 `rawler` 路径解码；`sensor_defects` 与 `dng_stage2` 完成坏点修复并将 `GainMap` 移至高光重建之后；常规 Bayer RAW 通过 `libraw_unpack` 写入紧凑 `PMRAW02` 后由 WGSL `21-tap LMMSE + HCG` 一步完成 GPU 去马赛克，且开启 Bayer AI 降噪时不再重复执行两次完整 RAW 开发

#### Scenario: 富士 X-Trans 1 通道 6×6 马赛克 AI 联合去马赛克降噪
- **WHEN** 用户为富士 X-Trans 传感器 `.RAF` 照片开启 AI RAW 降噪
- **THEN** `raw.rs` 保留 `6×6` CFA 相位与 `shot/read` 噪声分布而非报错拒绝；GPU 预处理着色器按 `6×6` 相位对齐与 `6 的整数倍` 步进（`672×672` 瓦片 / `96px` 重叠）执行 Anscombe 方差稳定变换并喂入 1 通道 `Greycard X-Trans` 模型一步输出相机 RGB，再经 `64px` smoothstep 羽化累加与 `3×3` 高光回退混合输出无蠕虫纹的干净成片
