# 零回读 Direct-GPU 实时渲染、L1/L2/L3 增量传递、2.5D 光学特效与亿像素受限显存导出

> **PixelMaster Studio 技术白皮书 · 第三章**
> 本文深入剖析原生 `wgpu 24`（Vulkan / Metal / DX12）场景线性计算图、共享设备零回读视口呈现、L1/L2/L3 跨层增量调色传递、深度感知 2.5D/3D 光学特效，以及面向 60MP–100MP 高像素 RAW 的有界显存分块流式导出引擎。

---

## 1. 行业痛点与核心性能壁垒

在传统“RAW 暗房 + AI 人像精修”桌面软件中，渲染与导出架构长期受困于三大工程瓶颈：

1. **AI 精修与实时调色强耦合导致滑杆卡顿**：祛斑、中性灰磨皮、祛眼袋、双下巴消除等数十个神经网络位于几何校正之后、全局影调与色彩终混之前。用户每拖动一次曝光、色温或局部蒙版滑杆，传统串行管线要么被迫重跑耗时的多模型合成，要么在 GPU 与 CPU 之间往返拷贝数十 MB 的全幅浮点帧，导致单帧延迟高达 50–200 ms。
2. **缺乏三维几何感知的二维平面光影修饰**：传统暗房的高斯模糊与径向渐变仅作用于二维像素坐标，无法区分合焦前景发丝与远景散景高光，极易在人物轮廓处产生刺眼的漏色光晕（Color Bleeding），更无法依据面部颅骨与鼻梁朝向重构真实的棚拍三维光影。
3. **亿像素全分辨率导出的显存雪崩（VRAM OOM）**：一张 100MP（如 `11648 × 8736` 中画幅或高像素全画幅合成）照片仅单张 `Rgba32Float` 工作纹理便占据约 1.63 GB 显存；叠加多级金字塔、多人语义掩码、深度法线场与回读暂存缓冲后，峰值显存极易突破 8–12 GB，导致主流 6 GB 入门独显或统一内存轻薄本直接崩溃。

PixelMaster Studio 在 `rust/pm-gpu-engine`、`rust/pm-sdk` 与 `rust/pm-desktop` 三层架构中通过纯原生 GPU 计算管线彻底消除了上述瓶颈：

> [!IMPORTANT]
> **核心渲染与导出性能壁垒速览**
> - **S0–S7 全链路场景线性 `wgpu` 计算图**：由编译期单源 ABI（`pm-render-contract::gpu_abi`）统一生成 WGSL 常量与结构体布局，驱动 `Rgba16Float` / `Rgba32Float` 全浮点着色器管线；配合 88 字节校验头防毒化二进制 `ManagedPipelineCache` 实现冷启动后亚秒级管线预热。
> - **低于 `5 ms` 零 CPU 回读直出屏幕（Direct-GPU）**：即使同时叠加 **20+ 本地 AI 人像精修模型**，拖动全局曝光、白平衡、曲线或局部专业调色滑杆时，通过 L1/L2/L3 线性光比率传递直接在共享 `wgpu::Device` 上写入 `egui_wgpu` 视口纹理，全程 **0 字节 CPU RGBA 回读**。
> - **单目深度驱动的 2.5D 光学散景与 3D 法线重打光**：共享单实例异步 `Depth Anything V2 Small` 深度底座，在 GPU 上实时解算 24 点黄金角口径蚀散景（防前景边缘漏色）以及包含预积分次表面散射（SSS）、Kajiya-Kay 发丝高光与 16 步高度场光线步进软阴影的 S4.5 场景线性 3D 人像重打光。
> - **6 GB 入门显存稳定导出 60MP–100MP RAW**：依靠 `2048 px` 自适应核心块、不超过 `192 px` 的严格零接缝 `Halo`、保守源窗口按需回溯与 `384 MiB` 硬上限事前显存审计，使亿像素级 RAW 成片的受控 GPU 峰值恒定有界（100MP 单块约 `318.90 MiB`），并以临时文件原子重命名保障 100% 崩溃安全。

---

## 2. `CorePipeline` 计算图（S0–S7）与编译管线缓存架构

`CorePipeline`（见 `rust/pm-gpu-engine/src/core_pipeline.rs` 与 `rust/pm-gpu-engine/src/core/execute.rs`）是预览与导出共用的唯一像素计算内核。常规 SDR 交互默认运行于场景线性 `Rgba16Float` 工作表面；一旦开启原生 HDR、超白余量保留、修复合成或高精度人像链路，各阶段自动切换至 `Rgba32Float` 全精度管线，彻底规避 `f16` 往返量化损失。

### 2.1 S0–S7 完整阶段计算图

```mermaid
flowchart TD
    subgraph Infra["底层调度与显存治理底座"]
        Graph["RenderGraph (11类 NodeId 前缀哈希 DAG + NodeArtifactLease 围栏租约)"]
        Pool["TexturePool (384 MiB 受控账本 + 96 MiB 软水位纹理/Buffer 复用)"]
        PCache["ManagedPipelineCache (88B 校验头二进制缓存 + 5s 节流原子持久化)"]
    end

    subgraph Base["线性几何与导引底座 (S0 - S2)"]
        S0["S0 源金字塔与细节导引 (SourcePyramid / RawDemosaic / 最大 512px DetailGuide)"]
        S1["S1 几何光学形变与修复 (GeometryPass: 裁剪旋转 + OpticalCorrectionLut + 液化场 + RepairComposition)"]
        S2["S2 线性去雾与双边降噪 (DenoiseDehazePass: 4px Halo 导引明度色度降噪 + 局部去雾)"]
    end

    subgraph Portrait["人像肤质与三维物理重打光 (S3 - S4.5)"]
        S3["S3 稀疏精修合成与高低频肤质 (RetouchComposite + KeepTexture + PortraitBeauty 64px 相位对齐 HLF)"]
        S4["S4 肤色统一映射 (SkinToneLut: 单人/多人目标肤色查找表)"]
        S45["S4.5 场景线性 3D 人像重打光 (PortraitRelightPass: 深度法线融合 + 皮肤 SSS + 16步高度场软阴影)"]
    end

    subgraph Grading["影调、专业局部调色与光学终混 (S5 - S7 + Overlay)"]
        S5["S5 全局影调与局部控制场 (ToneFieldsPass + TonePass: 曲线 + 68/69ch 语义库 + 32路自定义蒙版 + HDR Headroom)"]
        S6["S6 眼部增强与程序化美妆 (BeautyMakeup: 眼神光 + 线性/显示域妆容混合)"]
        S65["S6.5 进阶局部专业调色 (LocalProGradingPass: Oklab 4色样点颜色 + 6四面体 3D LUT + 去摩尔纹锐化)"]
        S7["S7 色彩终混与显示/导出编码 (ColorPass: 全局 HSL/3D LUT/肤色保护追色 -> Rgba8Unorm 或 Rgba32Float)"]
        Post["后处理 2.5D 光学景深虚化 (LensBlurPass: 24点黄金角散景 + 口径蚀猫眼 + 前景深度防漏色)"]
    end

    S0 --> S1 --> S2 --> S3 --> S4 --> S45 --> S5 --> S6 --> S65 --> S7 --> Post
    Infra -.-> Base
    Infra -.-> Portrait
    Infra -.-> Grading
```

### 2.2 核心阶段数据合同与局部专业调色内核

`RenderGraph`（`rust/pm-gpu-engine/src/graph/node.rs`）定义了严格拓扑递增的 11 类 `NodeId`（`SourcePyramid`、`GeomWarp`、`DenoiseDehaze`、`PortraitReferences`、`PortraitBeauty`、`SkinToneLut`、`PortraitRelight`、`ToneFields`、`ToneExposureLocal`、`BeautyMakeup`、`ColorGradeFinish`），并在 S6 与 S7 之间挂载局部专业调色、在 S7 之后按需衔接 2.5D 景深虚化：

| 阶段与图节点归属 | 核心实现模块 | 工作纹理格式 | 空间支撑 / 特殊对齐 | 核心计算职责与零开销旁路条件 |
|---|---|---|---|---|
| **S0 `NodeId::SourcePyramid`** | `rust/pm-gpu-engine/src/passes/s0_source_pyramid.rs` | `Rgba16Float` / `Rgba32Float` | `512` 行条带分批上载 | 64K LUT 清洗 NaN/Inf 源像素，构建预览 Mip 与长边 `<= 512 px` 的双通道线性导引图 `DetailGuide`。 |
| **S1 `NodeId::GeomWarp`** | `rust/pm-gpu-engine/src/passes/s1_geometry.rs` | `Rgba16Float` / `Rgba32Float` + `Rgba32Float` `fields` | 动态采样包络 + 修复覆盖场 | 单次融合裁剪/旋转/透视、`OpticalCorrectionLut` 镜头畸变暗角、液化位移场与印章修复，输出归一化源坐标 `fields`。 |
| **S2 `NodeId::DenoiseDehaze`** | `rust/pm-gpu-engine/src/passes/s2_denoise_dehaze.rs` | `Rgba16Float` / `Rgba32Float` | `DENOISE_HALO = 4 px` | 基于 `DetailGuide` 系数场执行明度/色度降噪及全局/局部去雾；四项参数全零时直接恒等旁路。 |
| **S3 `NodeId::PortraitBeauty`** | `rust/pm-gpu-engine/src/passes/retouch_composite.rs` 及 `passes/portrait_beauty/` | `Rgba16Float` / `Rgba32Float` | `64 px`（$2^6$）金字塔相位对齐 | 先融合 L2 AI 稀疏 ROI 差分图集与微肤质回注，再执行面部/全身高低频肤质分离（HLF）、水润光感与清晰度重构。 |
| **S4 / S4.5 `SkinToneLut` & `PortraitRelight`** | `rust/pm-gpu-engine/src/passes/skin_tone/`、`portrait_relight.rs` | `Rgba16Float` / `Rgba32Float` | 复用 S1 `fields` 源空间 UV | S4 统一面部与颈部肤色；S4.5 在影调压缩前的纯线性光域并行解算最多 4 路三维光源、软阴影与皮肤 SSS（`master_amount <= 1e-4` 旁路）。 |
| **S5 / S6 `ToneExposureLocal` & `BeautyMakeup`** | `rust/pm-gpu-engine/src/passes/s5_tone_local.rs`、`passes/beauty_makeup/` | `Rgba16Float` / `Rgba32Float`（+ `R32Float` 余量） | `4 px` 梯度支撑 | 解算曝光、高光阴影、12 通道局部控制（4 人稠密 `68ch` 或最高 50 人 `ROI1` 稀疏 `69` 判别库 + `32` 自定义蒙版）、HDR 高光余量与眼神光美妆。 |
| **S6.5 `LocalProGradingPass`**（复用 `ToneExposureLocal` 槽） | `rust/pm-gpu-engine/src/passes/local_pro_grading.rs` | `Rgba16Float` / `Rgba32Float` | `5 × 5` 邻域 + `2/4 px` 织物跨步 | 单趟融合局部 4 色样 Oklab 点颜色、6 四面体 `.cube` 3D LUT、局部降噪/去摩尔纹/防光晕锐化及 6 种混合模式（`records` 为空 0 开销）。 |
| **S7 `NodeId::ColorGradeFinish`** | `rust/pm-gpu-engine/src/passes/s7_color_finish.rs` | `Rgba8Unorm`（SDR）/ `Rgba32Float`（HDR） | 源空间 UV 映射 | 全局曲线、HSL、3D LUT、暗角颗粒与 AI 肤色掩码保护追色；SDR 直写视口纹理或导出缓冲，HDR 保持原生线性超白余量。 |
| **Post-S7 `LensBlurPass`**（SDR 光学叠层） | `rust/pm-gpu-engine/src/passes/lens_blur.rs`、`rust/pm-sdk/src/overlays/lens_blur.rs` | `Rgba8Unorm` + `R32Float` 深度 | `2..48 px` 自适应弥散圆 | 终混后在线性光域执行 24 点 Vogel 黄金角散景积分、机械口径蚀猫眼与前景人物深度门控（`lens_blur_amount <= 0.1` 零开销跳过）。 |

位于 S6 与 S7 之间的 `LocalProGradingPass`（`rust/pm-gpu-engine/src/shaders/local_pro_grading.wgsl`）将高阶局部精修浓缩在单次 `@workgroup_size(8, 8)` 派发内：
- **Oklab LCh 局部点颜色与恒定色相色域压缩**：每条局部蒙版记录可挂载最多 4 组目标色样（`LocalPointColorGpu`），按平滑余弦窗口独立调制色相、彩度与明度；当高饱和拉伸越出线性 sRGB `[0, 1]^3` 色域时，`oklab_to_linear_gamut` 在固定明度 $L$ 与色相角下执行 **7 步二分搜索** 收敛彩度，并支持 Normal、Oklab 明度、Oklab 颜色、Pegtop 柔光、正片叠底与滤色 6 种混合模式（`detail1.w`）。
- **精确 6 四面体局部 3D LUT 与色度频率去摩尔纹**：局部 `.cube` 查找表摒弃容易在肤色对角线产生折痕的三线性插值，采用电影工业级 **6 四面体插值（`sample_lut3d_tetrahedral`）**；同时在单趟 `5 × 5` 扫描内联合统计高频亮度方差与自适应跨步（`moire > 0.35` 时由 `2 px` 扩至 `4 px`）对立色度低频场，精准压制婚纱与西装细密斜纹上的彩虹摩尔纹而不模糊织物边缘，辅以 `[-0.22, 0.22]` 软限幅多尺度 USM 边缘锐化杜绝高反差轮廓白边。

### 2.3 `RenderGraph` 前缀缓存、`TexturePool` 账本与 `ManagedPipelineCache` 二进制预热

- **拓扑前缀哈希 `RenderGraph`（`rust/pm-gpu-engine/src/graph/mod.rs`、`node.rs`、`cache.rs`）**：每个节点输出由 `NodeKey { node, upstream, parameters, sidecars, roi }` 寻址。恒等节点（`is_identity() == true`）零分配跳过；任意阶段参数变化仅使该阶段及其下游后代失效，上游结果全部从 `NodeHashCache`（`SourcePyramid` 保留 3 槽，其余节点保留 8 槽）直接命中。所有已提交 GPU 读取的缓存纹理均由引用计数租约 `NodeArtifactLease` 挂载至 `queue.on_submitted_work_done` 回调，即使主线程中途取消或重置设备世代（`device_generation`），在途 GPU 命令也绝不会访问悬垂纹理。
- **NVML 同步 `TexturePool`（`rust/pm-gpu-engine/src/texture_pool.rs`）**：所有瞬态工作纹理、纹理数组与 `STORAGE` 缓冲区统一由 `TexturePool` 池化分配与回收（默认受控预算 `DEFAULT_TEXTURE_BUDGET = 384 MiB`，空闲保留软水位 `SOFT_IDLE_BYTES = 96 MiB`，恰好常驻 3 张 `2048²` `Rgba16Float` 预览表面）。每次 `device.create_texture` 或 `create_buffer` 在图形驱动内同步落盘物理显存后立即调用 `confirm_created` 冲销 `pending_bytes`，避免与 `GpuBudgetCoordinator` 的 NVML 实时剩余显存采样发生重复扣减。
- **防崩溃隔离 `ManagedPipelineCache`（`rust/pm-gpu-engine/src/pipeline_cache.rs`）**：
  - **88 字节自校验二进制信封**：持久化文件 `wgpu-pipe-{ui|worker}-{key16}.bin` 严格遵循固定 88 字节头部合同，任何版本、槽位、硬件驱动、ABI 或负载校验失配均在送入底层图形驱动前被拦截：

    | 字节偏移 | 字段名称 | 宽度 | 校验语义与安全边界 |
    |---|---|---|---|
    | `0..8` | `MAGIC` | `8 B` | 固定魔数 `PMWGPUP1`，区分不同代际管线容器。 |
    | `8..12` | `FORMAT_VERSION` | `4 B` | 小端 `u32` 容器格式版本（当前固定为 `1`）。 |
    | `12..16` | `slot` | `4 B` | 小端 `u32` 槽位隔离（`Ui = 1` / `Worker = 2`，严禁跨槽混读）。 |
    | `16..48` | `key_sha256` | `32 B` | 聚合后端类型、显卡名、Vendor/Device ID、`driver`、`driver_info`、`wgpu=24`、`SHADER_ABI_REV`（`pm-wgsl-abi-v6`）与 `LAYOUT_ABI_REV`（`pm-layout-v1`）的 SHA-256 指纹。 |
    | `48..56` | `data_len` | `8 B` | 小端 `u64` 驱动二进制负载长度，强制校验 `<= 128 MiB`（`MAX_PIPELINE_CACHE_SLOT_BYTES`）。 |
    | `56..88` | `data_sha256` | `32 B` | 驱动负载完整 SHA-256 摘要，结合总文件长度相等校验，防范磁盘位翻转或断电截断。 |

  - **后台全量预热与坏文件自动隔离**：启动时 `CorePipeline::prewarm_all` 在单设备线程可重入校验锁 `ValidationScopeGuard` 保护下，一次性编译并预热 `f16`、`f32`、原生 HDR、精修合成与 6 类分块导出管线，随后由 `5 s` 节流后台线程 `pm-pipeline-cache-save` 写入唯一临时文件、`file.sync_all()`、原子 `rename` 并对父目录执行 `dir.sync_all()`。若遇显卡驱动升级或损坏文件，`unwrap_pipeline_cache_blob` 立即捕获异常并调用 `isolate_corrupt_file` 将坏文件重命名为 `.corrupt.<pid>.<seq>` 隔离，无损回退至空缓存构建，绝不因缓存污染迫使渲染器进入不可用状态。

---

## 3. 零回读 Direct-GPU 呈现、L1/L2/L3 增量传递与真实窗口帧时序验证

<p align="center">
  <img src="assets/ch03-l3-zero-readback.svg" width="100%" alt="Direct-GPU 零回读视口渲染、L1/L2/L3 线性光比率传递与 2.5D/3D 光学内核全景图">
  <br>
  <sub><i>图 3.1：L1/L2/L3 正交解耦与 TransferL3Pass 双环比率平滑零回读上屏架构、单帧延迟对比，以及 24 点 Vogel 黄金角散景核与 S4.5 颅面 3D 重打光矢量场。</i></sub>
</p>

### 3.1 L1 / L2 / L3 三级正交解耦架构

为破解“开启 20+ AI 人像模型后拖动曝光/色温滑杆必卡顿”的行业难题，PixelMaster Studio 在 `rust/pm-sdk/src/retouch/render/display.rs`、`rust/pm-sdk/src/retouch/l3_transfer.rs` 与 `rust/pm-gpu-engine/src/passes/retouch_composite/transfer_l3.rs` 中将图像状态解耦为三个正交层级：

```mermaid
flowchart LR
    subgraph L1_Tier["L1 源几何与分析基准层 (低频变更)"]
        L1Base["中性几何基准帧 L1 + 68/69ch 语义掩码库"]
    end

    subgraph L2_Tier["L2 AI 精修合成层 (仅修图滑杆变动时重算)"]
        Atlas["20+ ONNX 稀疏 ROI 差分图集 (RetouchDeltaAtlas)"]
        Comp["RetouchCompositePass + KeepTexture 微肤质回注"]
        L2Tex["驻留 GPU 精修帧 L2"]
        EffPyr["只读 effect_pyramid (256/512/1024/2048px 落盘)"]
        Atlas --> Comp --> L2Tex --> EffPyr
    end

    subgraph L3_Tier["L3 实时调色与 Direct-GPU 上屏层 (低于 5ms 零 CPU 回读)"]
        LiveL3["CorePipeline 实时纯净调色帧 L3 (曝光/白平衡/曲线/局部蒙版)"]
        Trans["TransferL3Pass::encode_u8 (线性光比率 + 16-Tap 干净邻域平滑)"]
        ViewTex["共享 wgpu::Device 视口纹理 (egui_wgpu Rgba8UnormSrgb)"]
        Hist["异步 GPU 直方图 (histogram.wgsl 4KiB 原子桶)"]
        LiveL3 --> Trans --> ViewTex --> Hist
    end

    L1Base --> Comp
    L1Base --> Trans
    L2Tex --> Trans
```

- **L1（源几何与语义分析基准层）**：固定曝光与色彩中性状态下的 S0–S2 几何基准图及 `PhotoAnalysis` 语义资产（SCRFD 人脸检测、194 关键点、4 人稠密 `68` 通道或最高 50 人 `ROI1` 稀疏 `69` 判别人物语义库）。只要裁剪旋转、镜头校正与 `.dcp` 基准不变，L1 在会话期内恒定有效。
- **L2（AI 精修合成层与单向只读 `effect_pyramid`）**：20+ 本地 ONNX 人像模型在各自局部 ROI 内产出的稀疏增量块（`RetouchDeltaAtlas`），经 `RetouchCompositePass`（支持分头祛斑、双下巴折叠与阴影、祛眼袋护卧蚕、上下装去褶等 11 种 `RetouchBlendModeCode`）及 `RetouchKeepTexturePass`（`5 × 5` 自适应跨步微肤质高频回注）单次 GPU 提交合成为 L2 精修帧。预览定稿后，后台在 `rust/pm-sdk/src/retouch/effect_pyramid.rs` 中异步生成 `256 / 512 / 1024 / 2048 px` 四级只读显示金字塔，写入 `CachePartition::EffectPyramidAndSnapshots`（单级上限 `32 MiB`，强绑定 `source_sha256`、`final_recipe_digest`、`analysis_component_digest`、`custom_mask_digest`、`target_epoch`、`render_dependency_digest` 与编译期 `PM_EFFECT_PRODUCER_SHA256`，绝不上采样，且**严格单向下游隔离**，永不回流污染 AI 模型输入或 L3 调色）。
- **L3（实时影调、曲线、HSL 与局部蒙版传递层）**：所有曝光、对比度、色温色调、全局/局部曲线、HSL 及 `LocalProGrading` 均属于 L3。用户高频拖动 L3 滑杆时，管线**零 ONNX 推理、零 L2 图集重合成**，仅由 `CorePipeline` 快速渲染当前调色参数下的纯净帧 $L_3$，再在 GPU 上单趟把 $L_1 \to L_2$ 的精修增量物理传递至 $L_3$。

### 3.2 `TransferL3Pass` 线性光比率传递与 16-Tap 双环干净邻域平滑

若直接在伽马编码 sRGB 域叠加像素差值 $S_3 + (S_2 - S_1)$，大幅压暗曝光或拉升曲线会使修图区域边缘出现灰斑与饱和度断层。`eval_transfer_l3`（`rust/pm-gpu-engine/src/shaders/retouch_composite.wgsl` 与 `rust/pm-render-contract/src/gpu_abi.rs`）严格在**非负场景线性光域**按辐射比率传递：

$$
m_c(x, y) = \min\!\left(\frac{L_{3,c}(x, y) + \varepsilon}{L_{1,c}(x, y) + \varepsilon},\ R_{\max}\right), \qquad L_{\text{out},c}(x, y) = \bigl(L_{2,c}(x, y) + \varepsilon\bigr)\cdot \tilde{m}_c(x, y) - \varepsilon
$$

其中防零除稳定常数 $\varepsilon = 0.004$（`TRANSFER_L3_EPS`），最大增益上限 $R_{\max} = 16.0$（`TRANSFER_L3_MAX_RATIO`），线性域超出 `1.0` 的高光余量 $\text{excess} = \max(L_3 - 1, 0)$ 在末端无损加回。为彻底消除极端调色下的边界伪影，内核引入两项关键保护：

1. **16-Tap 双环干净邻域比率平滑（`CLEAN_NEIGHBORHOOD`）**：在重度祛痘或消除深色黑眼圈位置，$L_1$ 原本为暗沉瑕疵像素而 $L_2$ 已被修复为干净健康肤色（$\|S_2 - S_1\|_\infty > \tau_{\text{diff}} = 0.025$）。此时若直接采用中心点比率 $L_3 / L_1$，强烈暗部提亮曲线会把原本暗沉痘印处的超高放大倍率错误施加在已修复的明亮肤色上，导致痘印呈“亮斑鬼影”复现。定稿帧（`!interactive`）自动激活双环 16 向邻域检索（内环轴向 `±8 px` / 对角 `±6 px` 共 8 点，外环轴向 `±16 px` / 对角 `±11 px` 共 8 点），按邻点精修改动量 $\Delta_{\text{nb}}(q_k) = \|S_2(q_k) - S_1(q_k)\|_\infty$ 与肤色接近度 $d_{\text{col}}(q_k) = \frac{1}{3}\|S_2(q_k) - S_2(p)\|_1$ 计算双指数置信权重：

$$
w_k = \exp\!\bigl(-32\,\Delta_{\text{nb}}(q_k) - 12\,d_{\text{col}}(q_k)\bigr), \qquad \tilde{m} = \operatorname{mix}\!\left(m,\ \frac{\sum_{k=1}^{16} w_k m(q_k)}{\sum_{k=1}^{16} w_k},\ \operatorname{smoothstep}(0.025, 0.085, \|S_2 - S_1\|_\infty)\cdot \operatorname{clamp}\!\left(\frac{\sum w_k - 0.15}{1.35}, 0, 1\right)\right)
$$

   由此自动从紧邻的“未被大幅修改的真实干净皮肤”借入准确调色比率 $\tilde{m}$，根除瑕疵原位反现；而在拖拽交互态（`interactive == true`）下则自动切换单点比率直通，兼顾亚毫秒级响应与松手定稿零伪影。
2. **黑白/低饱和度去彩收敛保护**：当 L3 调色将画面推向黑白或低饱和风格（线性通道跨度 $C_3 < 0.25\,C_1$，`TRANSFER_L3_DESAT_FRAC = 0.25`）时，输出按 $\operatorname{clamp}(C_3 / (0.25\,C_1), 0, 1)$ 向 Rec.709 线性亮度 $Y_{\text{out}} = 0.2126 R + 0.7152 G + 0.0722 B$ 平滑插值，防止去色画面中残留局部彩色修图印迹。

### 3.3 共享 `wgpu::Device` 零回读上屏（Direct-GPU Display）

在原生桌面工作台（`rust/pm-desktop/src/display.rs`、`rust/pm-desktop/src/window.rs` 与 `rust/pm-desktop/src/render.rs`）中，`egui_wgpu::RenderState` 与后台渲染会话默认共享同一 `wgpu::Device` 与 `wgpu::Queue`（交换链优先选用低延迟无撕裂 `PresentMode::Mailbox` 并将 `desired_maximum_frame_latency` 设为 `1`），构建三条零/极低延迟交互快车道：

- **同设备原生视口纹理直写**：`Display` 创建兼具 `STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC` 权限的 `Rgba8Unorm` 视口纹理（允许 `Rgba8UnormSrgb` 视图格式），并以 `Rgba8UnormSrgb` 视图直接注册进 `egui_wgpu`（`register_native_texture`）。当无 AI 精修仅调色时，`CorePipeline` 的 S7 `ColorPass` 直接将 sRGB 字节写入该视口纹理并提交队列（返回 `CoreOutput::Submitted`），省去全部 `StagingRing` 映射与 CPU 内存拷贝。
- **融合单 Pass `TransferL3Pass::encode_u8`**：当 20+ AI 人像精修处于激活且预览 L2 缓存已就绪时，`Session::try_render_beauty_l3_display` 直接在 GPU 上渲染实时 $L_3$ 并调用绑定 `Rgba32Float` 运算精度的融合内核 `transfer_l3_u8`——在单次计算着色器派发内完成 `u8_to_work + eval_transfer_l3 + work_to_u8`，省去两张全画幅浮点中间纹理与两次计算屏障，与 `Rgba32Float` 独立路径保持 **0-LSB 逐位一致**，将整套“AI 精修 + 全局/局部调色”拖拽响应稳定压入 **`< 5 ms`**。
- **高倍放大稀疏残差投影与异步 GPU 直方图**：在 `> 25 MP` 原图上放大检视细节时，S3 通过 `resolve_s3_roi_window` 仅围绕与视口相交的人脸/身体区域展开对齐 `64 px` 相位的有界局部窗口，且 `project_display_residual_with_hd_rois` 仅将稀疏 ROI 精修残差投影至单次采样的视口底图，杜绝整图二次重采样模糊；与此同时，直方图由 `rust/pm-desktop/src/histogram.wgsl`（`@workgroup_size(16, 16)`，共享内存 `local_bins: array<atomic<u32>, 1024>`，按 `(54·R + 183·G + 19·B) >> 8` 统计亮度与 RGB 四通道）在同一 GPU 上按 `100 ms` 间隔节流与 `16 ms` 交互退避异步派发，每次仅异步映射 `4 KiB` 计数桶，绝不抢占画布帧率。

### 3.4 真实桌面窗口 RAW 帧时序追踪与 `< 5 ms` SLA 实测校验（`PM_DESKTOP_TRACE=1`）

为杜绝以小尺寸 JPEG 或无头虚拟帧缓冲（`Xvfb`）掩盖真实高分屏交换链延迟，原生桌面端在 `rust/pm-desktop/src/app/preview.rs`、`rust/pm-desktop/src/window.rs`、`rust/pm-desktop/src/trace.rs` 与 `rust/pm-desktop/src/diagnostics.rs` 中内置了非阻塞全链路帧时序取证管线。在真实物理显示器窗口下以发布模式启动原片追踪：

```bash
PM_DESKTOP_TRACE=1 cargo run --release --locked -p pm-desktop
```

每次调色参数变更均以**参数实际赋值前的单调时钟 `Instant::now()`**（`e.changed_at`）为统一起点，通过三类结构化日志完成从 UI 输入到 GPU 硬件围栏完结的精确配对：

1. **`[direct]`（Direct-GPU 计算编码与提交，见 `rust/pm-desktop/src/app/preview.rs`）**：`Display::grade` 完成计算命令编码并提交队列后即刻输出：
   `[direct] source=<id> edit=<rev> interactive=<bool> ev=<f32> encode_submit_ms=<sdk_ms> parameter_to_submit_ms=<ms> size=<W>x<H>`
   其中 `encode_submit_ms` 度量纯 SDK/GPU 命令编码与提交耗时，`parameter_to_submit_ms` 度量从 UI 滑杆赋值到 GPU 计算入队的总主机延迟；同时向无锁有界通道（`pm-trace-log` 后台线程，`CHANNEL_CAP = 2048`，单文件 `32 MiB` 滚动落盘）写入 `direct_gpu_grade` 事件，并向 `pm-diagnostics-v1` 隐私白名单脱敏日志登记分辨率与耗时（零文件路径、零文件名）。
2. **`[display]`（交换链获取、UI 合成与 `present` 返回，见 `rust/pm-desktop/src/window.rs`）**：窗口重绘周期通过相同的 `(source, edit)` 二元组消费本次呈现凭证，分配严格递增的帧序号 `seq` 并细分五段耗时：
   `[display] seq=<seq> source=<id> edit=<rev> start_ns=<ns> before_acquire_ms=<ms> acquire_ms=<ms> encode_ms=<ms> submit_ms=<ms> present_ms=<ms> present_return_ms=<ms>`
   完整拆解交换链纹理获取（`acquire_ms`）、`egui_wgpu` 顶点与渲染通道编码（`encode_ms`）、图形队列提交（`submit_ms`）、窗口系统 `frame.present()` 调用（`present_ms`）以及从滑杆赋值至 `present()` 返回的端到端主机总耗时 `present_return_ms`。
3. **`[gpu-done]`（异步硬件完成围栏配对，见 `rust/pm-desktop/src/window.rs`）**：`Trace` 在 `queue.submit` 后立即注册 `queue.on_submitted_work_done` 回调，并由独立后台线程 `"pm-display-trace"` 以 `1 ms` 周期非阻塞轮询 `device.poll(wgpu::Maintain::Poll)`，绝不在主线程等待 GPU：
   `[gpu-done] seq=<seq> gpu_done_ms=<ms>`
   按 `seq` 与 `[display]` 一一配对，给出从 UI 参数变更到 GPU 硬件队列实际执行完毕的闭环耗时上界（含驱动回调调度延迟）。

在交互 SLA 验收中，系统严格区分**冷打开**与**预热后热编辑**，并将鼠标连续拖动、键盘步进、松手定稿（`settled`）与快速往复操作分桶统计，同时采样照片内容像素区（剔除文字、滑杆、光标与直方图区域）核验画面与曝光值同步更新；验收报告必须同时给出帧数 $N$、**P50**、**P95**、**最大值**、**严格 `< 5.0 ms` 的达标帧数**以及未配对/合并帧计数——任何存在超限帧的批次均严禁笼统宣称“帧帧 `< 5 ms`”。

---

## 4. 深度感知 GPU 光学特效：2.5D 镜头虚化与 3D 人像重打光

2.5D 镜头虚化与 S4.5 3D 人像重打光共用单实例懒加载深度估计器 `SHARED_DEPTH_ESTIMATOR`（`rust/pm-sdk/src/overlays/lens_blur.rs`）。仅当任一特效激活时，后台线程 `"pm-depth-async"`（由 `IN_FLIGHT_DEPTH` 哈希集防并发重复触发）才以长边 `518 px` 的线性转 sRGB 探针图运行 `Depth Anything V2 Small` ONNX 推理，并将归一化深度图按 `source_sha256` 缓存在文档实例上供两项特效零拷贝共享；在后台首次推理尚在热身的数十毫秒窗口内，系统即时合成长边 `<= 256 px`、融合人脸框与躯干椭圆径向衰减的解析回退深度图（`fallback_depth_map`），保证首次拖动零冻结。

### 4.1 2.5D 光学景深虚化（`LensBlurPass`）

`LensBlurPass`（`rust/pm-gpu-engine/src/passes/lens_blur.rs` 与 `rust/pm-gpu-engine/src/shaders/lens_blur.wgsl`，无头环境自动回退至 `rayon` 并行同数学核 `cpu_lens_blur`）结合人物语义掩码与物理光学采样，根除了单图虚化的前景边缘漏色与散景干瘪问题：

1. **前景人物掩码深度加固与 `3 × 3` 中值拾取对焦**：`reinforce_with_person_mask` 提取 `WholePerson >= 128` 掩码像素的第 **65 百分位**深度（限幅于 `[0.45, 0.98]`）作为前景保底深度 `fg_floor`，对覆盖率 `cov > 0.1` 的人物边缘与发丝执行 $\max(d,\ \text{cov}\cdot d_{\text{floor}} + (1 - \text{cov})\cdot d)$ 平滑抬升，防止单目深度在细碎发丝处跌落至背景层。默认焦平面自动取首张人脸框深度中位数（限幅 `[0.15, 0.98]`），并支持画布点击执行 `3 × 3` 邻域中值测距（`sample_depth_at_uv`）无抖动切换前后景焦点。
2. **弥散圆（CoC）深度曲线、24 点 Vogel 黄金角螺旋与机械口径蚀猫眼**：画布自适应最大散景半径按 $R_{\max} = \operatorname{clamp}\!\bigl(\max(W_{\text{full}}, H_{\text{full}})\cdot 0.022\cdot \frac{W_{\text{frame}}}{W_{\text{region}}},\ 2.0,\ 48.0\bigr)$ 缩放。设像素深度 $d \in [0, 1]$、焦平面 $d_{\text{focus}}$、景深范围 $w_{\text{range}} \in [0.05, 0.50]$、虚化强度 $a \in [0, 1]$，弥散圆半径与第 $i \in \{0,\dots,23\}$ 个 Vogel 黄金角（$\phi = 2.39996323\ \text{rad}$）采样坐标满足：

$$
r_{\text{CoC}}(d) = a \cdot R_{\max} \cdot \operatorname{smoothstep}\!\bigl(0.45\,w_{\text{range}},\ w_{\text{range}} + 0.28,\ |d - d_{\text{focus}}|\bigr), \qquad f_i = \sqrt{\frac{i + 0.5}{24}}, \qquad \mathbf{u}_i = (\cos(i\phi),\ \sin(i\phi))
$$

   对 $r_{\text{CoC}} \le 0.35\ \text{px}$ 的合焦像素直接原样写回；失焦像素先转换至线性光空间保留点光源高光能量。开启口径蚀（$c_{\text{cat}} \in [0, 1]$）时，记画面中心径向向量 $\mathbf{e}_r = \frac{\mathbf{uv} - 0.5}{\|\mathbf{uv} - 0.5\|}$ 及边缘渐晕系数 $\kappa = c_{\text{cat}}\cdot \operatorname{clamp}(\sqrt{2}\|\mathbf{uv} - 0.5\|, 0, 1)$，外圈采样点按径向投影 $p_i = |\mathbf{u}_i \cdot \mathbf{e}_r|$ 施加机械镜筒遮挡衰减（当 $\kappa > 0.05$ 且 $w_{\text{cat},i} \le 10^{-3}$ 时直接跳过采样）：

$$
w_{\text{cat},i} = 1 - \operatorname{smoothstep}\!\bigl(0.65 - 0.45\kappa,\ 1.05 - 0.40\kappa,\ f_i\cdot(0.55 + 0.45\,p_i)\bigr)
$$

3. **非对称深度门控防前景漏色（Anti-Bleeding）**：每个采样点 $q_i$ 同时校验邻点弥散圆匹配度 $m_{\text{coc}} = \operatorname{clamp}\!\bigl(\frac{r_{\text{CoC}}(d_i)}{\max(0.45\,r_{\text{CoC}}(d_c),\,0.5)},\ 0.15,\ 1.0\bigr)$ 与深度先后门控 $g_{\text{bg}} = \operatorname{smoothstep}(-0.08,\ 0.04,\ d_i - d_c + 0.06)$；若采样点比中心点更远（$d_i > d_c + 0.04$）则向 `1.0` 放宽 `0.85` 权重以保持背景散景饱满融合，反之当背景虚化圆盘撞上锐利近景人物（$d_i < d_c$）时迅速压零权重，彻底消除人物轮廓外围的彩色光晕渗漏。

### 4.2 S4.5 场景线性 3D 法线人像重打光（`PortraitRelightPass`）

`PortraitRelightPass`（`rust/pm-gpu-engine/src/passes/portrait_relight.rs`、`rust/pm-gpu-engine/src/shaders/s45_portrait_relight.wgsl` 与 `rust/pm-sdk/src/overlays/relight.rs`）嵌入在 S4 肤色统一之后、S5 影调映射之前，直接在无损场景线性光域（`Rgba16Float` / `Rgba32Float`）以零动态数组变长寻址（规避 NVIDIA GLVK SPIR-V 寄存器溢出）执行物理级三维布光：

- **单侧防断崖深度法线、LM194 解剖法线融合与双环高度场 AO**：着色器读取 S1 `fields` 精确对齐的源空间 UV 并按针孔相机逆深度线性插值反投影至视图空间 $\mathbf{p}_{\text{view}}$。求取深度偏导时自动选取左右/上下 $|\Delta z|$ 跳变较小的一侧（`select(dx_l, dx_r, abs(dx_r.z) < abs(dx_l.z))`），彻底避免人物轮廓深度断崖处生成黑边伪法线。以 `1.5 texel` 步长求取锐利几何法线 $\mathbf{n}_{\text{sharp}}$、以 `5.0 texel` 步长求取低频法线 $\mathbf{n}_{\text{blur}}$，并在皮肤掩码 $M_{\text{skin}}$（`mat.r`）内与经头姿欧拉角（Pitch / Yaw / Roll）旋转的解剖先验法线 $\mathbf{n}_{\text{lm}}$（融合椭球颅面穹顶与 `lm194` 鼻梁山根至鼻尖线段有向距离场 SDF 脊线，置信度 $w_{\text{lm}} = \text{lm\_pack.w}$）融合，进而导出局部曲率 $\kappa_{\text{curv}}$ 与 `3 texel` / `9 texel` 双环 16 向高度场环境光遮蔽 $\text{AO}$：

$$
\mathbf{n}_{\text{face}} = \operatorname{normalize}\!\bigl(\operatorname{mix}(\mathbf{n}_{\text{sharp}},\ \mathbf{n}_{\text{lm}},\ 0.32\,w_{\text{lm}}\,M_{\text{skin}})\bigr), \qquad \kappa_{\text{curv}} = \operatorname{clamp}\!\bigl(3.2\,\|\mathbf{n}_{\text{face}} - \mathbf{n}_{\text{blur}}\|,\ 0,\ 1\bigr)
$$

- **4 路并行三维光源、16 步 IGN 高度场软阴影与皮肤 SSS / Kajiya-Kay 发丝高光**：并行展开解算最多 4 路虚拟光源（`1 = 点光源`、`2 = 内外锥平滑聚光灯`、`3 = 柔光箱`、`4 = 菲涅尔轮廓边缘光` $(1 - \max(\mathbf{n}_{\text{face}}\cdot\mathbf{v}, 0))^{2.2}$）：
  - **16 步二次分布高度场软阴影（`raymarch_height_shadow`）**：对非轮廓光源沿投影射线（最大跨度 `0.065 UV`）叠加交错梯度噪声（IGN）像素级抖动，按二次步长 $t_k = \bigl(\frac{k + \text{ign}}{16}\bigr)^2$ 加密近处采样，在视距自适应厚度窗 $(0.14 + 0.16 t_k)|z|$ 内平滑解算鼻翼、眼窝与下颌投射半影；
  - **预积分次表面散射（`preintegrated_skin_sss`）与各向异性高光**：令混合漫反射因子 $x = \operatorname{clamp}\!\bigl(0.5\,\operatorname{mix}(\mathbf{n}_{\text{face}}\cdot\mathbf{l},\ \mathbf{n}_{\text{blur}}\cdot\mathbf{l},\ 0.35) + 0.5,\ 0,\ 1\bigr)$，皮肤区按曲率权重 $1 - (1 - \kappa_{\text{curv}})^4$ 在两组 RGB 非对称散射曲线（低曲率 `smoothstep([0.18, 0.32, 0.38], [0.78, 0.84, 0.88], x)` 与高曲率幂次包络 `pow(..., [1.35, 1.65, 1.85])`）间插值，并与包裹漫反射 $D_{\text{wrap}} = \operatorname{clamp}\!\bigl(\frac{\mathbf{n}_{\text{face}}\cdot\mathbf{l} + 0.22}{1.22},\ 0,\ 1\bigr)$ 按 $M_{\text{skin}}\cdot s_{\text{sss}}$ 混合，真实还原明暗交界线的温润血色过渡；高光项叠加双瓣皮肤镜面反射 $\bigl(0.04(\mathbf{n}_{\text{sharp}}\cdot\mathbf{h})^{28} + 0.015(\mathbf{n}_{\text{sharp}}\cdot\mathbf{h})^{8}\bigr)M_{\text{skin}}(1 - 0.7 M_{\text{prot}})$ 与发丝切向 $\mathbf{t} = \operatorname{normalize}(\mathbf{n}_{\text{face}} \times \mathbf{e}_x)$ 的 **Kajiya-Kay 24 次幂各向异性高光** $0.14\,M_{\text{hair}}\,\sin^{24}(\mathbf{t}, \mathbf{h})\,\operatorname{smoothstep}(-0.2, 0.4, \mathbf{n}_{\text{face}}\cdot\mathbf{l})$；
  - **原图去光照比率合成与五官镜片保护**：通过 `±6 px` 十字对数亮度双边滤波估计原图低频照明 $S_{\text{orig}} \ge 0.03$，按 `delight_strength` 在纯乘性布光与去阴影重布光比率 $L_{\text{target}} / \max(S_{\text{orig}}, 0.08)$（上限权重 `0.65`）间平滑过渡，并对 `material_mask.b`（眼/眼白/虹膜/唇/齿/眉 + `FineSemantic::EyeGlasses` 镜片）施加 $\operatorname{mix}(R,\ \max(R, 0.78),\ 0.75\,M_{\text{prot}})$ 的增益保底下限，杜绝重打光压暗眼神或破坏镜片通透度。

### 4.3 `LensBlurPass` 与 `PortraitRelightPass` Sidecar 及 Uniform 数据合同

| 模块与绑定槽位 | 资源 / 结构体名称 | 规格与字节布局 | 核心字段语义、物理范围与回退默认值 |
|---|---|---|---|
| **`LensBlurPass`** `@binding(1)` | `depth_tex` | `R32Float`（探针 `<= 518 px`，回退 `32..256 px`） | 单实例 `Depth Anything V2 Small` 归一化深度 `[0, 1]`，经 `WholePerson` 65% 分位前景保底加固。 |
| **`LensBlurPass`** `@binding(3)` | `LensBlurUniform`（`48 B`） | `controls` / `region` / `scale`（`3 × vec4<f32>`） | `controls = [amount(0..1), focus(0..1), range(0.05..0.5), catseye(0..1)]`；`scale.x = max_radius_px (2..48)`。 |
| **`PortraitRelight`** `@binding(2)` | `depth_r32f` Sidecar | `R32Float`（`64..512 px`；内置回退 `1×1 = 0.5`） | `5 × 5` 双边平滑（$\sigma_s = 1.6,\ \sigma_r = 0.055$）消除脸颊深度阶梯 + `3 × 3` 极值切换（跨度 `> 0.10`）收紧轮廓。 |
| **`PortraitRelight`** `@binding(3)` | `lm194_normal` Sidecar | `Rgba8Unorm`（`64..512 px`；回退 `[128,128,255,0]`） | `RGB` 编码头姿欧拉角旋转后的颅面椭球穹顶 + `lm194` 鼻梁 SDF 脊线法线；`A` 为融合置信度 $w_{\text{lm}}$。 |
| **`PortraitRelight`** `@binding(4)` | `material_mask` Sidecar | `Rgba8Unorm`（`64..512 px`；回退 `[0,0,0,0]`） | `R = 皮肤`（面/颈/身体），`G = 头发`，`B = 眼/虹膜/唇/齿/眉/眼镜` 高保护区，`A = 整人掩码`。 |
| **`PortraitRelight`** `@binding(5)` | `s1_fields` | `Rgba32Float`（核心瓦片同尺寸） | S1 几何阶段产出的精确归一化源空间坐标 `UV`，确保裁剪旋转、镜头校正与分块导出下法线零错位。 |
| **`PortraitRelight`** `@binding(6)` | `RelightParams`（`320 B`） | `4 × vec4<f32>` + `4 × RelightLightGpu (64 B)` | `global_ctrl = [master(0..1), ambient(0..2), bg_dim(0..1), delight(0..1)]`；`surface_ctrl = [sss(0..1), softness(0..1), normal(0..2), ao(0..1)]`；`camera = [aspect, tan_half_fov, near_z, far_z]`（默认 `[1.5, 0.42, 0.6, 3.2]`）；每盏光源含视空间位置/类型（`0..4`）、线性颜色/强度（`0..4`）、聚光锥余弦角、软阴影与距离衰减（$d_{\text{ref}} = 0.95$）。 |

---

## 5. 亿像素级受限显存分块导出引擎（Bounded-VRAM Tiled Export）

面向最高 `100 MP`（`MAX_SOURCE_PIXELS = 100,000,000`，单边上限 `MAX_SOURCE_DIMENSION = 16,384 px`）的全画幅与中画幅 RAW 商业交付，`pm-gpu-engine::export`（`rust/pm-gpu-engine/src/export/`）与 `pm-sdk::bounded_export`（`rust/pm-sdk/src/bounded_export.rs`、`rust/pm-sdk/src/export_file.rs`）以严格的数学边界消除了全幅 GPU 纹理分配：

<p align="center">
  <img src="assets/ch03-tiled-export-halo.svg" width="100%" alt="100MP 受限显存分块导出几何拓扑、单瓦片流式流水线与 MemoryAudit 318.90 MiB 显存账本图">
  <br>
  <sub><i>图 3.2：100MP (10000×10000) 画布 5×5 惰性瓦片网格、2048px 核心块与 192px Halo 外扩几何、按需 SourceWindow 回溯流水线及 318.90 MiB 受控显存账本拆解。</i></sub>
</p>

```mermaid
sequenceDiagram
    participant SDK as "pm-sdk::Session (ExportJob)"
    participant Plan as "TilePlan & SourceWindowPlanner"
    participant Audit as "MemoryAudit (384 MiB 硬上限门禁)"
    participant Src as "SliceSource / SourceReader"
    participant GPU as "CorePipeline (TileRenderer)"
    participant Sink as "TileSink & PendingExport"

    SDK->>SDK: "冻结 RevisionSnapshot + 锁定源图/DCP/ORT/ONNX 权重 FilePin"
    SDK->>Plan: "依据物理空闲显存选定 core_edge (2048..64px) 与串行 Halo (最大 192px)"
    loop "按行主序惰性迭代每个瓦片 Tile (零全幅画布与瓦片数组分配)"
        Plan->>Plan: "反推含 8*EPSILON 舍入包络、光学畸变极值与插值核的最小 SourceWindow"
        Plan->>Audit: "事前核算常驻 + 源窗口 + 工作帧 + 上载暂存 + 256B对齐回读"
        Audit-->>SDK: "断言受控 GPU 峰值不超 384 MiB 且主机内存峰值不越界"
        SDK->>Src: "按行切片零克隆拷贝局部源窗口 (RGBA f16 / f32 直通)"
        Src->>GPU: "原生源密度上载 + 全源空间限幅减偏移 + Rgba32Float 坐标场渲染"
        GPU->>GPU: "RenderedTile::crop 精确剥离四边外扩 Halo 重叠区"
        GPU->>Sink: "流式写入核心像素 (JPEG/PNG/TIFF/OpenEXR 或交付层 JXL/广色域编码)"
    end
    Sink->>SDK: "同目录临时文件 sync_all + FileId 防覆写原片校验 + 取消锁内原子 rename"
```

### 5.1 `TilePlan` 阶梯自适应、`<= 192 px` 零接缝 `Halo` 与 `SourceWindowPlanner`

- **自适应核心块与 6 GB 低显存阶梯降档（`rust/pm-gpu-engine/src/export/tiles.rs`）**：`TilePlan` 默认以 `DEFAULT_CORE_EDGE = 2048 px` 的零分配惰性迭代器（`TilePlan::tiles`）切分画布。进入导出作用域时，会话主动卸载空闲的 RawNIND、AI 消除与局部分割等独立 ORT 会话，并在紧显存标记（`should_defer_preview_mips`）下跳过预览专用 GPU Mip 上载；若处于 `LowVram6GB` 分级或运行中捕获显存压力，`adaptive_core_edge`、`step_down_core_edge` 与自动重试机制沿 `2048 -> 1024 -> 512 -> 256 -> 128 -> 64` 幂次阶梯平滑降档（同步将单块显存上限从 `384 MiB` 收缩至最低 `64 MiB`），且每块提交后在 `commit_core_batch` 内立即清空 `NodeHashCache` 与空闲池（`low_vram_export`），确保不留一字节跨块死纹理。
- **串行滤波支撑半径累加与零接缝裁切（`rust/pm-gpu-engine/src/export/halo.rs`、`render.rs`）**：多阶段空间卷积（S2 `4 px` 降噪、S3 高低频肤质分离、局部双边细节等）串联时，有效支撑半径通过 `Halo::serial(&radii)` 严格累加（并行分支先取最大值）并强制校验 `MAX_RENDER_HALO = 192 px` 合同上限——任何超出 `192 px` 的非局部统计场必须在分块前预计算，严禁静默截断滤波半径引发接缝。`Tile` 使用带符号 64 位 `render_origin` 允许外边界 Halo 自然伸出画布之外（如左上首块 `[-192, -192]`）而不挤压边缘坐标；GPU 产出含外扩区的渲染结果后，由 `RenderedTile::crop` 精确剥离四边重叠区（不做二次量化、伽马转换或 Alpha 替换），实现分块导出与整图参考 **SDR 最大误差 `<= 1 LSB`、Float 尾段逐字节一致**。
- **保守源窗口回溯与原生密度局部上载（`rust/pm-gpu-engine/src/export/source_window.rs`）**：`AffineSource`（显式计入 $8 \cdot \varepsilon_{f32}\cdot(|a_0 u| + |a_1 v| + |a_2| + 1)$ 着色器乘加舍入误差包络及双线性 `[0, +1]` / Catmull-Rom `[-1, +2]` 插值核支撑）与非线性镜头畸变/液化边界规划器（不依赖仅变换四角的非保守近似，而是求取连续位移后的真实极值包围盒），为每个带 Halo 的输出瓦片反推最小源图窗口 `SourceWindow`。`SliceSource` / `SourceReader` 仅按行拷贝该局部窗口字节并以原生源像素密度上载至 S1；着色器在全幅源空间 `[0, full_size - 1]` 完成限幅后再减去 `window.origin` 读取局部纹理，且几何坐标与覆盖场全程保持 `Rgba32Float`，既不克隆全幅源图，也不损失亚像素采样精度。

### 5.2 `MemoryAudit` 100MP 事前显存账本、`RevisionSnapshot` 隔离与流式原子提交

每块瓦片在分配任何纹理或收集源像素之前，必须先通过 `MemoryAudit::for_tile`（`rust/pm-gpu-engine/src/export/memory.rs`）的零分配预算审计。以一张 **`10000 × 10000`（100MP）场景线性 `RGBA f16` 源图**（宿主原始字节 `800,000,000 B`）、标准 `2048 px` 核心块 + `192 px` Halo（外扩渲染尺寸 `2432 × 2432`、计入浮点包络与双线性核后的内部源窗口 `2434 × 2434`）为例，单块受控 GPU 峰值账本严格有界：

| `MemoryAudit` 审计分项 | 物理尺寸与格式规格 | 单块受控字节数 | 约束机制说明 |
|---|---|---|---|
| `resident_gpu_bytes` | LUT、轻量 Sidecar 与管线常量资产 | `50,331,648 B`（`48.00 MiB`） | 紧显存导出时自动跳过预览 Mip 并清空跨块节点缓存。 |
| `source_texture_bytes` | `2434 × 2434` 局部源窗口（`Rgba16Float`，`8 B/px`） | `47,394,848 B`（`45.20 MiB`） | 仅上载当前瓦片所需源窗口，无需上载 `800 MB` 全幅源图。 |
| `working_gpu_bytes` | `2432 × 2432` 全精度工作帧（`Rgba32Float`，`16 B/px`） | `94,633,984 B`（`90.25 MiB`） | 保留完整线性 HDR 高光余量与 S1 32 位坐标精度。 |
| `upload_staging_gpu_bytes` | 局部源窗口显式上载暂存区 | `47,394,848 B`（`45.20 MiB`） | 条带确认后即刻冲销并释放传输预留。 |
| `readback_gpu_bytes` | 单回读槽位（`256 B` 行对齐 `Rgba32Float`） | `94,633,984 B`（`90.25 MiB`） | 双回读槽将达 `429,023,296 B`（`409.15 MiB > 384 MiB`）并在事前审计直接拒止。 |
| **`tracked_gpu_bytes` 峰值总计** | **单瓦片全链路受控 GPU 账本** | **`334,389,312 B`（`318.90 MiB`）** | **严格 `<= 384.00 MiB` 全局预算硬上限（留有 `65.10 MiB` 安全余量），与整图分辨率解耦。** |

配套宿主峰值账本 `host_peak_bytes`（含只读借用的 `800,000,000 B` 宿主源切片、局部 gather 缓冲与核心瓦片缓冲）同样控制在 `1,103,771,680 B`（约 `1,052.64 MiB`），事前校验越界即拒绝执行。在此之上，导出事务由两道一致性防线闭环保护：

1. **`RevisionSnapshot` 与输入 `FilePin` 防篡改快照锁**：`ExportJob` 冻结源图、分析、参数与全体 Sidecar 修订号（逐块核验 `base.generation + tile.index` 返回值）；同时 `FilePin`（`rust/pm-sdk/src/bounded_export.rs`）对原片文件、激活的 `.dcp` 配置、ONNX Runtime 动态库及所有参训激活的 ONNX 模型与 `.template.bin` 权重记录规范化路径、`(len, mtime)` 与操作系统级 inode 身份（Unix `(dev, ino, ctime, ctime_nsec)`），导出期间任何外部覆盖或同尺寸源文件替换均在写块前精准拦截。
2. **多格式广色域交付与 `PendingExport` 防毁原片原子提交**：原生有界瓦片流（`export_bounded`）直通编码 **JPEG**、**无损 8/16-bit PNG 与 TIFF**，以及携带线性 sRGB / D65 / `100 nit` 参考白与 `peak_linear`（$2^{\text{EV}}$）元数据的 **32-bit Float OpenEXR HDR**；扩展交付层（`rust/pm-sdk/src/session/export/handler.rs`）进一步支持 **JPEG XL（`.jxl`）**、目标 KB 体积逼近 JPEG、长边缩放、**sRGB / Display P3 / Adobe RGB** 广色域转换、边框水印以及可选剥离 GPS 的 EXIF 保留。所有输出始终先写入目标同目录内的 `PendingExport` 临时文件并调用 `sync_all()` 刷入物理介质，同时由 `rust/pm-sdk/src/export_file.rs` 通过底层文件唯一标识（Unix `(dev, ino)`、Windows `GetFileInformationByHandleEx(FILE_ID_INFO)` 64 位卷号 + 128 位文件 ID）强制阻断向原片路径（含软链接与硬链接别名）的覆写；仅当全量瓦片像素计数 100% 吻合且处于当前 `OperationStamp` 取消互斥锁内时，才执行原子 `rename` 或非覆盖递增落盘（`_1, _2, ...`），确保用户取消、显存耗尽（`LowVramExhaustion`）或进程异常终止时绝不残留半截损坏图像。

> [!TIP]
> **前台 `< 5 ms` 交互与后台百张批导完全隔离**：桌面端批量导出队列（`rust/pm-desktop/src/export/queue.rs`）运行于独立 `pm-export` 线程所持有的专属无头 `Session`（绑定 `PipelineCacheSlot::Worker`）之上，仅经跨进程 `pm-cache` 复用只读解码与语义分析缓存；后台连续导出百张 100MP 全画幅/中画幅 RAW 时，前台修图视口依然保持零阻塞的 Direct-GPU `< 5 ms` 交互体验。

---

## 6. 核心工程权衡对比与兄弟章节导航

| 架构维度 | 传统暗房 / 串行 AI 修图管线 | PixelMaster Studio 原生工程架构 | 核心技术收益与工程权衡 |
|---|---|---|---|
| **交互调色上屏路径** | GPU 离屏渲染 → `MAP_READ` 回读至 CPU → 重新上传 UI 纹理 | 共享 `wgpu::Device` + `Rgba8UnormSrgb` 视图直写 `egui_wgpu` 原生纹理 | 彻底省去 CPU/GPU 往返带宽与帧缓冲克隆，滑杆延迟经 `[direct]/[display]/[gpu-done]` 实测压至 `< 5 ms`；非驻留重型手工工具透明回退异步工作线程。 |
| **AI 精修与调色耦合** | 拖动曝光/色温触发重跑 AI 合成，或 sRGB 差值直加导致暗部高光偏色 | L1 / L2 / L3 三级解耦 + `TransferL3Pass` 线性光比率传递与 16-Tap 干净邻域平滑 | 叠加 20+ AI 模型仍零推理实时调色，彻底消除大幅曲线提亮下的痘印原位鬼影及黑白去彩渗色。 |
| **计算图与管线编译** | 全链固定重算；首次点击功能时主线程同步编译着色器造成界面卡死 | `NodeKey` 前缀哈希 `RenderGraph` + 88B 校验头防毒化 `ManagedPipelineCache` 后台预热 | 局部调参仅重跑下游脏节点；二次启动管线亚秒级就绪，驱动升级或缓存位翻转自动隔离零崩溃。 |
| **光学散景与人像布光** | 二维高斯模糊与平面渐变叠加，人物轮廓漏色、面部扁平缺乏立体光影 | 共享单目深度底座 + 24 点黄金角防漏色散景 + S4.5 线性光 3D 法线/SSS/高度场软阴影 | 单张 2D 照片呈现大光圈口径蚀猫眼、鼻翼投射半影、皮肤透光血色过渡与 Kajiya-Kay 发丝高光；未开启时零 ONNX 与显存开销。 |
| **亿像素高分辨导出** | 全尺寸纹理整幅进显存，60MP–100MP 在 6–8 GB 显卡频繁 OOM | `2048..64 px` 自适应 `TilePlan` + `<= 192 px` 零接缝 `Halo` + 局部 `SourceWindow` + `384 MiB` `MemoryAudit` | 受控 GPU 峰值恒定有界（100MP 单瓦片 `318.90 MiB`），结合 `FilePin`、`FileId` 防覆写与临时文件原子重命名保障成片零接缝、零残损。 |

### 兄弟章节延伸阅读

- **第一章**：[系统总架构、10-Crate 单向分层、单源 WGSL ABI 与无头会话引擎](architecture.md)
- **第二章**：[双引擎场景线性 RAW、X-Trans/Bayer AI 降噪与色彩光学管线](raw-and-color-science.md)
- **第四章**：[多人检测配准、测地归属切分与全场景语义蒙版体系](multi-person-and-masking.md)
- **第五章**：[57 阶段本地 AI 人像精修 DAG、双网协同与高低频肤质引擎](portrait-retouch-engine.md)
- **第六章**：[神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化](geometric-sculpting-and-liquify.md)
- **第七章**：[SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复](smart-removal-and-healing.md)
- **第八章**：[自适应显存分级治理、48 GiB 九分区缓存、5K 选片与 `.pmn` 工程容器](caching-vram-and-culling.md)
- **第九章**：[模型训练算法、抗弱正例塌缩损失体系与双层闭环验收](model-training.md)
