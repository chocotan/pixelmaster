# 零回读 Direct-GPU 实时渲染、L1/L2/L3 增量传递、2.5D 光学特效与亿像素受限显存导出

> **PixelMaster Studio 技术白皮书 · 第三章**
> 本文深入剖析原生 `wgpu 24`（Vulkan / Metal / DX12）场景线性计算图、共享设备零回读视口呈现、L1/L2/L3 跨层增量调色传递、深度感知 2.5D/3D 光学特效，以及面向 60MP–100MP 高像素 RAW 的有界显存分块流式导出引擎。

---

## 1. 行业痛点与核心性能壁垒

在传统“RAW 暗房 + AI 人像精修”桌面软件中，渲染与导出架构长期受困于三大工程瓶颈：

1. **AI 精修与实时调色强耦合导致滑杆卡顿**：祛斑、中性灰磨皮、去眼袋、双下巴消除等数十个神经网络位于几何校正之后、全局影调与色彩终混之前。用户每拖动一次曝光、色温或局部蒙版滑杆，传统串行管线要么被迫重跑耗时的多模型合成，要么在 GPU 与 CPU 之间往返拷贝数十 MB 的全幅浮点帧，导致单帧延迟高达 50–200 ms。
2. **缺乏三维几何感知的二维平面光影修饰**：传统暗房的高斯模糊与径向渐变仅作用于二维像素坐标，无法区分合焦前景发丝与远景散景高光，极易在人物轮廓处产生刺眼的漏色光晕（Color Bleeding），更无法依据面部颅骨与鼻梁朝向重构真实的棚拍三维光影。
3. **亿像素全分辨率导出的显存雪崩（VRAM OOM）**：一张 100MP（如 `11648 × 8736` 中画幅或高像素全画幅合成）照片仅单张 `Rgba32Float` 工作纹理便占据约 1.63 GB 显存；叠加多级金字塔、68 通道语义掩码、深度法线场与回读暂存缓冲后，峰值显存极易突破 8–12 GB，导致主流 6 GB 入门独显或统一内存轻薄本直接崩溃。

PixelMaster Studio 在 `rust/pm-gpu-engine`、`rust/pm-sdk` 与 `rust/pm-desktop` 三层架构中通过纯原生 GPU 计算管线彻底消除了上述瓶颈：

> [!IMPORTANT]
> **核心渲染与导出性能壁垒速览**
> - **S0–S7 全链路场景线性 `wgpu` 计算图**：由编译期单源 ABI（`pm-render-contract::gpu_abi`）统一生成 WGSL 常量与结构体布局，驱动 `Rgba16Float` / `Rgba32Float` 全浮点着色器管线；配合防毒化二进制 `PipelineCache` 实现冷启动后亚秒级管线预热。
> - **`< 5 ms` 零 CPU 回读直出屏幕（Direct-GPU）**：即使同时叠加 **20+ 本地 AI 人像精修模型**，拖动全局曝光、白平衡、曲线或局部专业调色滑杆时，通过 L1/L2/L3 线性光比率传递直接在共享 `wgpu::Device` 上写入 `egui_wgpu` 视口纹理，全程 **0 字节 CPU RGBA 回读**。
> - **单目深度驱动的 2.5D 光学散景与 3D 法线重打光**：共享单实例异步 `Depth Anything V2` 深度底座，在 GPU 上实时解算 24 点黄金角口径蚀散景（防前景边缘漏色）以及包含预积分次表面散射（SSS）与高度场光线步进软阴影的 S4.5 场景线性 3D 人像重打光。
> - **6 GB 入门显存稳定导出 60MP–100MP RAW**：依靠 `2048 px` 自适应核心块、`<= 192 px` 严格零接缝 `Halo`、保守源窗口按需回溯与 `384 MiB` 硬上限事前显存审计，使亿像素级 RAW 成片的峰值显存恒定有界，并以临时文件原子重命名保障 100% 崩溃安全。

---

## 2. `CorePipeline` 计算图（S0–S7）与编译管线缓存架构

`CorePipeline`（见 `rust/pm-gpu-engine/src/core_pipeline.rs` 与 `rust/pm-gpu-engine/src/core/execute.rs`）是预览与导出共用的唯一像素计算内核。常规 SDR 交互默认运行于场景线性 `Rgba16Float` 工作表面；一旦开启原生 HDR、超白余量保留或高精度人像链路，各阶段自动切换至 `Rgba32Float` 全精度管线，彻底规避 `f16` 往返量化损失。

### 2.1 S0–S7 完整阶段计算图

```mermaid
flowchart TD
    subgraph Infra["底层调度与显存治理底座"]
        Graph["RenderGraph (NodeKey 前缀哈希 DAG + NodeArtifactLease 围栏租约)"]
        Pool["TexturePool (384 MiB 受控账本 + 96 MiB 软水位纹理/Buffer 复用)"]
        PCache["ManagedPipelineCache (88B 校验头二进制缓存 + 后台防抖原子持久化)"]
    end

    subgraph Base["线性几何与导引底座 (S0 - S2)"]
        S0["S0 源金字塔与细节导引 (SourcePyramid / RawDemosaic / <=512px DetailGuide)"]
        S1["S1 几何光学形变与修复 (GeometryPass: 裁剪旋转 + Lensfun 畸变暗角 + 液化位移场 + RepairComposition)"]
        S2["S2 线性去雾与双边降噪 (DenoiseDehazePass: 4px Halo 导引亮度色度降噪 + 局部去雾)"]
    end

    subgraph Portrait["人像肤质与三维物理重打光 (S3 - S4.5)"]
        S3["S3 稀疏精修合成与高低频肤质 (RetouchComposite + KeepTexture + PortraitBeauty 64px 相位对齐 HLF)"]
        S4["S4 肤色统一映射 (SkinToneLut: 单人/多人目标肤色查找表)"]
        S45["S4.5 场景线性 3D 人像重打光 (PortraitRelightPass: 深度法线重建 + 皮肤 SSS + 高度场软阴影)"]
    end

    subgraph Grading["影调、专业局部调色与光学终混 (S5 - S7)"]
        S5["S5 全局影调与局部控制场 (ToneFieldsPass + TonePass: 曲线 + 4人语义槽 + 32路自定义蒙版 + HDR Headroom)"]
        S6["S6 眼部增强与程序化美妆 (BeautyMakeup: 眼神光 + 线性/显示域妆容混合)"]
        S65["S6.5 进阶局部专业调色 (LocalProGradingPass: Oklab 4色样点颜色 + 6四面体 3D LUT + 去摩尔纹锐化)"]
        S7["S7 色彩终混与显示/导出编码 (ColorPass: 全局 HSL/3D LUT/肤色保护色彩匹配 -> Rgba8Unorm 或 Rgba32Float)"]
        Post["后处理 2.5D 光学景深虚化 (LensBlurPass: 24点黄金角散景 + 口径蚀猫眼 + 前景遮挡防漏色)"]
    end

    S0 --> S1 --> S2 --> S3 --> S4 --> S45 --> S5 --> S6 --> S65 --> S7 --> Post
    Infra -.-> Base
    Infra -.-> Portrait
    Infra -.-> Grading
```

### 2.2 核心阶段数据合同与局部专业调色内核

| 阶段节点 (`NodeId`) | 核心实现模块 | 工作纹理格式 | 空间支撑 / 特殊对齐 | 核心计算职责与零开销旁路条件 |
|---|---|---|---|---|
| **S0 `SourcePyramid`** | `rust/pm-gpu-engine/src/passes/s0_source_pyramid.rs` | `Rgba16Float` / `Rgba32Float` | `512 px` 条带分批上载 | LUT 清洗 NaN/Inf 源像素，构建预览 Mip 与长边 `<= 512 px` 的双通道线性导引图 `DetailGuide`。 |
| **S1 `GeomWarp`** | `rust/pm-gpu-engine/src/passes/s1_geometry.rs` | `Rgba16Float` / `Rgba32Float` + `Rgba32Float` 坐标场 | 动态采样包络 + 修复覆盖场 | 单次融合裁剪/旋转/透视、`OpticalCorrectionLut` 镜头畸变暗角、液化场与印章修复，输出归一化源坐标 `fields`。 |
| **S2 `DenoiseDehaze`** | `rust/pm-gpu-engine/src/passes/s2_denoise_dehaze.rs` | `Rgba16Float` / `Rgba32Float` | `DENOISE_HALO = 4 px` | 基于 `DetailGuide` 系数场执行明度/色度降噪及全局/局部去雾；四项参数全零时直接旁路。 |
| **S3 `PortraitBeauty`** | `rust/pm-gpu-engine/src/passes/retouch_composite.rs` 及 `portrait_beauty` | `Rgba16Float` / `Rgba32Float` | `64 px`（$2^6$）金字塔相位对齐 | 先应用 L2 AI 稀疏 ROI 差分图集与微肤质回注，再执行面部/全身高低频肤质分离、水润光感与清晰度重构。 |
| **S4 / S4.5 `SkinToneLut` & `PortraitRelight`** | `rust/pm-gpu-engine/src/passes/portrait_relight.rs` | `Rgba16Float` / `Rgba32Float` | 复用 S1 `fields` 源空间 UV | S4 统一面部与颈部肤色；S4.5 在影调压缩前的纯线性光域计算最多 4 路三维光源、软阴影与皮肤 SSS。 |
| **S5 / S6 `ToneExposureLocal` & `BeautyMakeup`** | `rust/pm-gpu-engine/src/passes/s5_tone_local.rs` | `Rgba16Float` / `Rgba32Float`（+ `R32Float` 余量） | `4 px` 梯度支撑 | 解算曝光、高光阴影、12 通道局部控制（4 人 × 17 语义 + 32 自定义蒙版）、HDR 高光余量及程序化眼神光美妆。 |
| **S6.5 `LocalProGrading`** | `rust/pm-gpu-engine/src/passes/local_pro_grading.rs` | `Rgba16Float` / `Rgba32Float` | `5 × 5` 邻域 + 织物跨步采样 | 单趟融合局部 4 色样 Oklab 点颜色、6 四面体 `.cube` 3D LUT 与局部双边降噪/去摩尔纹/防光晕 USM 锐化。 |
| **S7 `ColorGradeFinish` & `LensBlur`** | `rust/pm-gpu-engine/src/passes/s7_color_finish.rs`、`lens_blur.rs` | `Rgba8Unorm`（SDR）/ `Rgba32Float`（HDR） | `2..48 px` 动态散景半径 | 全局 HSL、曲线、3D LUT 与 AI 肤色保护色彩匹配；终混后按需执行 24 点黄金角 2.5D 景深虚化。 |

值得强调的是，位于 S6 与 S7 之间的 `LocalProGradingPass`（`rust/pm-gpu-engine/src/shaders/local_pro_grading.wgsl`）将高阶局部精修浓缩在单次计算派发内（`records` 为空时 0 开销）：
- **Oklab LCh 局部点颜色与色域压缩**：每条局部蒙版记录可挂载最多 4 组目标色样，按平滑余弦窗口独立调制色相、彩度与明度；当高饱和拉伸越出线性 sRGB 色域时，`oklab_to_linear_gamut` 在固定明度 $L$ 与色相角下执行 **7 步二分搜索** 收敛彩度，彻底杜绝局部调色引发的通道削顶偏色。
- **精确 6 四面体局部 3D LUT 与色度频率去摩尔纹**：局部 `.cube` 查找表摒弃容易在肤色对角线产生折痕的三线性插值，采用电影工业级 **6 四面体插值（`sample_lut3d_tetrahedral`）**；同时在单趟 `5 × 5` 扫描内联合统计高频亮度方差与自适应跨步（`2..4 px`）对立色度低频场，精准压制婚纱与西装细密斜纹上的彩虹摩尔纹而不模糊织物边缘。

### 2.3 `RenderGraph` 前缀缓存、`TexturePool` 账本与 `PipelineCache` 二进制预热

- **拓扑前缀哈希 `RenderGraph`（`rust/pm-gpu-engine/src/graph/mod.rs`、`node.rs`、`cache.rs`）**：每个节点输出由 `NodeKey { node, upstream, parameters, sidecars, roi }` 寻址。恒等节点（`is_identity() == true`）零分配跳过；任意阶段参数变化仅使该阶段及其下游后代失效，上游结果全部从 `NodeHashCache`（`SourcePyramid` 保留 3 槽，其余节点保留 8 槽）直接命中。所有已提交 GPU 读取的缓存纹理均由引用计数租约 `NodeArtifactLease` 挂载至 `queue.on_submitted_work_done` 回调，即使主线程中途取消或重置设备，在途 GPU 命令也绝不会访问悬垂纹理。
- **NVML 同步 `TexturePool`（`rust/pm-gpu-engine/src/texture_pool.rs`）**：所有瞬态工作纹理、纹理数组与 `STORAGE` 缓冲区统一由 `TexturePool` 池化分配与回收（默认上限 `DEFAULT_TEXTURE_BUDGET = 384 MiB`，空闲保留软水位 `SOFT_IDLE_BYTES = 96 MiB`，恰好常驻 3 张 `2048²` `Rgba16Float` 预览帧）。每次 `device.create_texture` 驱动同步分配完成后立即调用 `confirm_created` 冲销 `pending_bytes`，避免与 `GpuBudgetCoordinator` 的 NVML 实时剩余显存采样发生重复扣减。
- **防崩溃隔离 `ManagedPipelineCache`（`rust/pm-gpu-engine/src/pipeline_cache.rs`）**：
  - **88 字节自校验二进制封装**：持久化文件严格遵循固定 88 字节头部合同，任何版本、槽位、硬件驱动或字节校验失配均在送入底层图形驱动前被拦截：

    | 字节偏移 | 字段名称 | 宽度 | 校验语义与安全边界 |
    |---|---|---|---|
    | `0..8` | `MAGIC` | `8 B` | 固定魔数 `PMWGPUP1`，区分不同代际管线容器。 |
    | `8..16` | `FORMAT_VERSION` + `slot` | `4 B + 4 B` | 容器版本（`1`）与槽位隔离（`Ui = 1` / `Worker = 2`，严禁跨槽混读）。 |
    | `16..48` | `key_sha256` | `32 B` | 聚合后端类型、显卡名、Vendor/Device ID、驱动字符串、`wgpu=24` 与 `pm-wgsl-abi-v6` 的 SHA-256 指纹。 |
    | `48..56` | `data_len` | `8 B` | 驱动二进制负载长度，强制校验 `<= 128 MiB`（`MAX_PIPELINE_CACHE_SLOT_BYTES`）。 |
    | `56..88` | `data_sha256` | `32 B` | 驱动负载完整 SHA-256 摘要，防范磁盘静默位翻转或断电截断。 |

  - **后台全量预热与坏文件自动隔离**：启动时 `CorePipeline::prewarm_all` 在后台一次性编译并预热全部 `f16`、`f32` 与分块导出着色器，随后由 `5 s` 防抖线程 `pm-pipeline-cache-save` 写入临时文件、`sync_all` 并原子重命名。若遇显卡驱动升级或断电损坏缓存，`unwrap_pipeline_cache_blob` 立即捕获校验失败并调用 `isolate_corrupt_file` 将坏文件重命名隔离，无损回退至空缓存构建，配合单设备线程可重入锁 `ValidationScopeGuard`，绝不因缓存异常导致渲染器不可用。

---

## 3. 零回读 Direct-GPU 呈现与 L1 / L2 / L3 三级增量状态传递

### 3.1 L1 / L2 / L3 三级正交解耦架构

为破解“开启 20+ AI 人像模型后拖动曝光/色温滑杆必卡顿”的行业难题，PixelMaster Studio 在 `rust/pm-sdk/src/retouch/render/display.rs`、`rust/pm-sdk/src/retouch/l3_transfer.rs` 与 `rust/pm-gpu-engine/src/passes/retouch_composite/transfer_l3.rs` 中将图像状态解耦为三个正交层级：

```mermaid
flowchart LR
    subgraph L1_Tier["L1 源几何与分析基准层 (低频变更)"]
        L1Base["中性几何基准帧 L1 + 68/69通道语义库"]
    end

    subgraph L2_Tier["L2 AI 精修合成层 (仅修图滑杆变动时重算)"]
        Atlas["20+ ONNX 稀疏 ROI 差分图集 (RetouchDeltaAtlas)"]
        Comp["RetouchCompositePass + KeepTexture 微肤质回注"]
        L2Tex["驻留 GPU 精修帧 L2"]
        EffPyr["异步只读 effect_pyramid (256/512/1024/2048px 落盘)"]
        Atlas --> Comp --> L2Tex --> EffPyr
    end

    subgraph L3_Tier["L3 实时调色与 Direct-GPU 上屏层 (< 5 ms 零 CPU 回读)"]
        LiveL3["CorePipeline 实时纯净调色帧 L3 (曝光/白平衡/曲线/局部蒙版)"]
        Trans["TransferL3Pass::encode_u8 (线性光比率 + 16-Tap 干净邻域平滑)"]
        ViewTex["共享 wgpu::Device 视口纹理 (egui_wgpu Rgba8UnormSrgb)"]
        Hist["异步 GPU 直方图 (histogram.wgsl 4KiB 桶)"]
        LiveL3 --> Trans --> ViewTex --> Hist
    end

    L1Base --> Comp
    L1Base --> Trans
    L2Tex --> Trans
```

- **L1（源几何与语义分析基准层）**：固定曝光与色彩中性状态下的 S0–S2 几何基准图及 `PhotoAnalysis` 语义资产（SCRFD 人脸检测、194 关键点、68/69 通道人物语义分割）。只要裁剪旋转与 `.dcp` 基准不变，L1 在会话期内恒定有效。
- **L2（AI 精修合成层与只读 `effect_pyramid`）**：20+ 本地 ONNX 人像模型在各自局部 ROI 内产出的稀疏增量块（`RetouchDeltaAtlas`），经 `RetouchCompositePass`（支持分头祛斑、双下巴折叠与阴影、眼袋卧蚕保护、上下装去褶等 11 种混合策略）及 `RetouchKeepTexturePass`（`5 × 5` 自适应跨步微肤质高频回注）单次 GPU 提交合成为 L2 精修帧。预览定稿后，后台在 `rust/pm-sdk/src/retouch/effect_pyramid.rs` 中异步生成 `256 / 512 / 1024 / 2048 px` 四级只读显示金字塔，写入 `EffectPyramidAndSnapshots` 磁盘缓存分区（绑定 `source_sha256`、`final_recipe_digest` 与 `target_epoch`，从不上采样，且**严格单向下游隔离**，永不回流污染 AI 模型输入或 L3 调色）。
- **L3（实时影调、曲线、HSL 与局部蒙版传递层）**：所有曝光、对比度、色温色调、全局/局部曲线、HSL 及 `LocalProGrading` 均属于 L3。用户高频拖动 L3 滑杆时，管线**零 ONNX 推理、零 L2 图集重合成**，仅由 `CorePipeline` 快速渲染当前调色参数下的纯净帧 $L_3$，再在 GPU 上单趟把 $L_1 \to L_2$ 的精修增量物理传递至 $L_3$。

### 3.2 `TransferL3Pass` 线性光比率传递与 16-Tap 干净邻域平滑数学模型

若直接在伽马编码 sRGB 域叠加像素差值 $S_3 + (S_2 - S_1)$，大幅压暗曝光或拉升曲线会使修图区域边缘出现灰斑与饱和度断层。`eval_transfer_l3`（`rust/pm-gpu-engine/src/shaders/retouch_composite.wgsl`）严格在**非负场景线性光域**按辐射比率传递：

$$
m_c(x, y) = \min\!\left(\frac{L_{3,c}(x, y) + \varepsilon}{L_{1,c}(x, y) + \varepsilon},\ R_{\max}\right), \qquad L_{\text{out},c}(x, y) = \bigl(L_{2,c}(x, y) + \varepsilon\bigr)\cdot \tilde{m}_c(x, y) - \varepsilon
$$

其中防零除稳定常数 $\varepsilon = 0.004$，最大增益上限 $R_{\max} = 16.0$，线性域超出 `1.0` 的高光余量 $\text{excess} = \max(L_3 - 1, 0)$ 在末端无损加回。为彻底消除极端调色下的边界伪影，内核引入两项关键保护：

1. **16-Tap 双环干净邻域比率平滑（`CLEAN_NEIGHBORHOOD`）**：在重度祛痘或消除深色黑眼圈位置，$L_1$ 原本为暗沉瑕疵像素而 $L_2$ 已被修复为干净健康肤色（$|S_2 - S_1|_\infty > \tau_{\text{diff}}$）。此时若直接采用中心点比率 $L_3 / L_1$，强烈暗部提亮曲线会把原本暗沉痘印处的超高放大倍率错误施加在已修复的明亮肤色上，导致痘印呈“亮斑鬼影”复现。`eval_transfer_l3` 自动在半径 `8 px` 与 `16 px` 的双环 16 个方向检索邻点 $q_k$，按邻点精修改动量 $\Delta_{\text{nb}}$ 与肤色接近度 $d_{\text{col}}$ 计算双指数置信权重：

$$
w_k = \exp\!\bigl(-32\,\Delta_{\text{nb}}(q_k) - 12\,d_{\text{col}}(q_k)\bigr), \qquad \tilde{m} = \operatorname{mix}\!\left(m,\ \frac{\sum_{k=1}^{16} w_k m(q_k)}{\sum_{k=1}^{16} w_k},\ \beta\right)
$$

   由此自动从紧邻的“未被大幅修改的真实干净皮肤”借入准确调色比率 $\tilde{m}$，根除瑕疵原位反现。
2. **黑白/低饱和度去彩收敛保护**：当 L3 调色将画面推向黑白或低饱和风格（色度跨度 $C_3 < 0.25\,C_1$）时，输出按 $C_3 / (0.25\,C_1)$ 向 Rec.709 线性亮度 $Y_{\text{out}}$ 平滑插值，防止去色画面中残留局部彩色修图印迹。

### 3.3 共享 `wgpu::Device` 零回读上屏（Direct-GPU Display）

在原生桌面工作台（`rust/pm-desktop/src/display.rs` 与 `rust/pm-desktop/src/render.rs`）中，`egui_wgpu::RenderState` 与后台预览会话默认共享同一 `wgpu::Device` 与 `wgpu::Queue`，实现三条零/极低延迟交互快车道：

- **同设备原生视口纹理直写**：`Display` 创建兼具 `STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC` 权限的 `Rgba8Unorm` 视口纹理，并以 `Rgba8UnormSrgb` 视图注册进 `egui_wgpu`（`register_native_texture`）。当无 AI 精修仅调色时，`CorePipeline` 的 S7 `ColorPass` 直接将输出编码进该视口纹理并提交队列（`CoreOutput::Submitted`），省去全部 `StagingRing` 映射与 CPU 内存拷贝。
- **融合单 Pass `TransferL3Pass::encode_u8`**：当 20+ AI 人像精修处于激活且 L2 缓存已就绪时，`Session::try_render_beauty_l3_display` 直接在 GPU 上渲染实时 $L_3$ 并调用融合内核 `transfer_l3_u8`——在单次计算着色器派发内融合 `u8_to_work + eval_transfer_l3 + work_to_u8`，省去两张全画幅浮点中间纹理与两次计算屏障，与 `Rgba32Float` 独立路径保持 **0-LSB 一致性**，将整套“AI 精修 + 全局/局部调色”拖拽响应稳定压入 **`< 5 ms`**。
- **高倍放大稀疏残差投影与异步 GPU 直方图**：当在 >25MP 原图上放大检视细节时，S3 通过 `resolve_s3_roi_window` 仅围绕与视口相交的人脸/身体区域展开对齐 `64 px` 相位的有界局部窗口，且 `project_display_residual_with_hd_rois` 仅将稀疏 ROI 精修残差投影至单次采样的视口底图，杜绝整图二次重采样模糊；与此同时，直方图由 `histogram.wgsl` 在同一 GPU 上按 `100 ms` 节流异步统计（仅回读 `4 KiB` 计数桶），绝不抢占画布帧率。

---

## 4. 深度感知 GPU 光学特效：2.5D 镜头虚化与 3D 人像重打光

2.5D 镜头虚化与 S4.5 3D 人像重打光共用单实例懒加载深度估计器 `SHARED_DEPTH_ESTIMATOR`（`rust/pm-sdk/src/overlays/lens_blur.rs`）。仅在任一特效开启时，后台线程 `"pm-depth-async"` 才以长边 `518 px` 的线性转 sRGB 探针图运行 `Depth Anything V2 Small` ONNX 推理，并将归一化深度图按 `source_sha256` 缓存在文档实例上供两项特效零拷贝复用；在后台首次推理尚在热身的数十毫秒窗口内，系统即时生成基于人脸检测框与躯干椭圆的解析深度回退图，保证首次拖动零冻结。

### 4.1 2.5D 光学景深虚化（`LensBlurPass`）

`LensBlurPass`（`rust/pm-gpu-engine/src/passes/lens_blur.rs` 与 `rust/pm-gpu-engine/src/shaders/lens_blur.wgsl`）结合人物语义掩码与物理光学采样，解决了单图虚化的边缘漏色与散景干瘪问题：

1. **前景人物掩码深度加固与中值测距对焦**：`reinforce_with_person_mask` 统计 `WholePerson` 语义掩码覆盖像素的第 65 百分位深度作为前景保底值 `fg_floor`，对人物边缘与发丝做平滑深度抬升，防止单目深度在细碎边缘跌落至背景层。未手动设焦时自动以首张人脸框深度中位数作为焦平面 `focus_depth`，并支持画布点击 `3 × 3` 邻域中值拾取（`sample_depth_at_uv`）交互式切换前后景焦点。
2. **线性光 24 点黄金角螺旋积分与口径蚀“猫眼”**：根据像素深度 $d$ 与焦平面距离 $|d - d_{\text{focus}}|$ 计算平滑弥散圆半径 $r_{\text{CoC}}$（最大半径随画布长边自适应缩放至 `2..48 px`）。对 $r_{\text{CoC}} \le 0.35\ \text{px}$ 的合焦像素直接原样写回；失焦像素先转换至线性光空间以保留高光点光源散景能量，再按 Vogel 黄金角 $\phi \approx 2.39996323\ \text{rad}$ 分布 24 个等面积圆盘采样点：

$$
r_i = \sqrt{\frac{i + 0.5}{24}}\cdot r_{\text{CoC}}, \qquad \theta_i = i\cdot \phi
$$

   开启口径蚀控制（`catseye`）后，着色器按采样方向与画面中心径向矢量的投影动态压缩外圈采样权重，逼真模拟大光圈镜头边缘机械镜筒遮挡所产生的猫眼椭球光斑。
3. **非对称深度门控防前景漏色（Anti-Bleeding）**：每个采样点 $q$ 同时检验自身弥散圆匹配度 `tap_coc_match` 与相对中心点的深度先后关系 `bg_allow = smoothstep(-0.08, 0.04, d_tap - d_center + 0.06)`。当背景虚化圆盘向外采样撞上更近的锐利前景人物像素时，门控立即压低其采样权重，彻底消除人物轮廓外围的彩色虚化光晕渗漏。

### 4.2 S4.5 场景线性 3D 法线人像重打光（`PortraitRelightPass`）

`PortraitRelightPass`（`rust/pm-gpu-engine/src/passes/portrait_relight.rs`、`rust/pm-gpu-engine/src/shaders/s45_portrait_relight.wgsl` 与 `rust/pm-sdk/src/overlays/relight.rs`）嵌入在 S4 肤色统一之后、S5 影调曲线之前，直接在无损场景线性域（`Rgba16Float` / `Rgba32Float`）执行物理级三维布光：

- **三通道几何与解剖材质 Sidecar（`<= 512 px`）**：`build_relight_sidecar` 生成并按内容哈希缓存三张紧凑纹理：① 经 `5 × 5` 双边平滑（消除脸颊深度量化阶梯）与 `3 × 3` 极值切换轮廓收紧的 `depth_r32f`；② 基于 `lm194` 关键点鼻梁顶点至鼻尖连线有向距离场（SDF）构造立体鼻梁脊线法线、叠加椭球颅面穹顶并按人脸 `pose_euler`（Pitch / Yaw / Roll）旋转对齐真实头姿的 `lm194_normal`；③ 聚合 68 通道语义与精细眼镜分割的四通道材质图 `material_mask`（`R = 皮肤`，`G = 头发`，`B = 眼/唇/齿/眉/眼镜` 高保护区，`A = 整人掩码`）。
- **单侧边缘感知法线、曲率与双环高度场 AO**：着色器读取 S1 精确几何对齐的源空间 UV 并反投影至相机视图三维空间 `p_view`；求取法线偏导时自动选取左右/上下深度跳变绝对值较小的一侧（`abs(dx_r.z) < abs(dx_l.z)`），彻底避免人物轮廓断崖处生成错误黑边法线。融合 `1.5 texel` 锐利深度法线与 `lm194_normal` 解剖法线得到 `n_face`，并与 `5.0 texel` 宽步长法线 `n_blur` 求差导出局部表面曲率 `curvature`，辅以 `3 texel` / `9 texel` 双环 16 向采样计算高度场环境光遮蔽 `height_field_ao`。
- **4 路虚拟光源、16 步高度场软阴影与预积分皮肤 SSS**：着色器以无动态数组寻址的展开形式并行解算最多 4 路三维光源（点光源、内外锥平滑聚光灯、菲涅尔边缘轮廓光）：
  - **高度场光线步进软阴影（`raymarch_height_shadow`）**：沿光源投影射线以二次分布步长执行 16 步交错梯度噪声（IGN）抖动采样，根据遮挡高度与视距厚度窗口平滑解算鼻翼、眼窝与下颌投射半影；
  - **预积分次表面散射（`preintegrated_skin_sss`）与各向异性发丝高光**：皮肤区按局部曲率混合红、绿、蓝三通道非对称漫反射包络（红光散射带显著宽于蓝绿光，真实还原明暗交界线的温润血色过渡），叠加双瓣皮肤镜面高光与 Kajiya-Kay 切向发丝各向异性高光（`hair_anisotropic_spec`）；
  - **原图去光照比率合成与五官保护**：利用十字双边亮度滤波估计原始低频光照 `s_orig_est`，支持将新布光与原图阴影抵消（De-lighting）按比例融合，并对 `material_mask.b`（瞳孔、唇齿、眼镜片）施加 `>= 0.78` 的增益下限保护，杜绝重打光压暗眼神或破坏镜片通透感。

---

## 5. 亿像素级受限显存分块导出引擎（Bounded-VRAM Tiled Export）

面向最高 `100 MP`（单边上限 `16384 px`）的全画幅与中画幅 RAW 商业交付，`pm-gpu-engine::export`（`rust/pm-gpu-engine/src/export/`）与 `pm-sdk::bounded_export`（`rust/pm-sdk/src/bounded_export.rs`、`rust/pm-sdk/src/export_file.rs`）以严格的数学边界消除了全幅 GPU 纹理分配：

```mermaid
sequenceDiagram
    participant SDK as "pm-sdk::Session (ExportJob)"
    participant Plan as "TilePlan & SourceWindowPlanner"
    participant Audit as "MemoryAudit (<= 384 MiB 硬门禁)"
    participant Src as "SliceSource / SourceReader"
    participant GPU as "CorePipeline (TileRenderer)"
    participant Sink as "TileSink & PendingExport"

    SDK->>SDK: "冻结 RevisionSnapshot + 锁定源图/DCP/ONNX 权重 FilePin"
    SDK->>Plan: "依据物理空闲显存选定 core_edge (2048..64px) 与串行 Halo (<=192px)"
    loop "按行主序惰性迭代每个瓦片 Tile (零全幅画布与瓦片数组分配)"
        Plan->>Plan: "反推含浮点误差包络、光学畸变与插值核的最小 SourceWindow"
        Plan->>Audit: "事前核算驻留 + 源窗口 + 工作纹理 + 上载暂存 + 256B对齐回读"
        Audit-->>SDK: "断言受控 GPU 峰值 <= 384 MiB 且主机内存不越界"
        SDK->>Src: "按行切片零克隆拷贝局部源窗口 (f16 / f32 直通)"
        Src->>GPU: "原生源密度上载 + 全源空间限幅减偏移 + Rgba32Float 坐标场渲染"
        GPU->>GPU: "RenderedTile::crop 精确剥离四边外扩 Halo 重叠区"
        GPU->>Sink: "流式推送核心像素 (色彩空间转换 + JPEG/PNG/TIFF/JXL/EXR 编码)"
    end
    Sink->>SDK: "同目录临时文件 sync_all + 防覆盖原片校验 + 取消锁内原子 rename"
```

### 5.1 `TilePlan` 阶梯自适应、`<= 192 px` 零接缝 `Halo` 与 `SourceWindowPlanner`

- **自适应核心块与 6 GB 低显存阶梯降档（`rust/pm-gpu-engine/src/export/tiles.rs`）**：`TilePlan` 默认以 `DEFAULT_CORE_EDGE = 2048 px` 的零分配惰性迭代器（`TilePlan::tiles`）切分画布。进入导出作用域时，会话主动卸载空闲的 RawNIND / AI 消除等独立 ORT 模型并跳过预览专用 GPU Mip 上载（`should_defer_preview_mips`）；若处于 `LowVram6GB` 分级或运行中捕获显存压力，`adaptive_core_edge` 与自动重试机制沿 `2048 -> 1024 -> 512 -> 256 -> 128 -> 64` 幂次阶梯平滑降档（同步将单块显存上限从 `384 MiB` 收缩至 `64 MiB`），且每块渲染完毕后立即清空瞬态图缓存（`low_vram_export`），确保不留一字节跨块死纹理。
- **串行滤波支撑半径累加与零接缝裁切（`rust/pm-gpu-engine/src/export/halo.rs`）**：多阶段空间卷积（S2 `4 px` 降噪、S3 高低频肤质分离、局部双边细节等）串联时，有效支撑半径通过 `Halo::serial(&radii)` 严格累加（并行分支取最大值）并强制校验 `MAX_RENDER_HALO = 192 px` 合同上限——任何超出 `192 px` 的全局统计场必须在分块前预计算，严禁静默截断滤波半径引发接缝。`Tile` 使用带符号 64 位 `render_origin` 允许外边界 Halo 自然伸出画布之外而不挤压边缘坐标；GPU 产出含外扩区的渲染结果后，由 `RenderedTile::crop` 精确裁出核心块，实现分块导出与整图参考 **SDR 最大误差 `<= 1 LSB`、Float 尾段逐字节一致**。
- **保守源窗口回溯与原生密度局部上载（`rust/pm-gpu-engine/src/export/source_window.rs`）**：`AffineSource`（显式计入 `8 * f32::EPSILON` 着色器乘加舍入误差包络及双线性/Catmull-Rom 插值核半径）与非线性镜头畸变/液化边界规划器（不依赖仅变换四角的非保守近似，而是求取连续位移后的真实极值包围盒），为每个带 Halo 的输出瓦片反推最小源图窗口 `SourceWindow`。`SliceSource` / `SourceReader` 仅按行拷贝该局部窗口字节并以原生源像素密度上载至 S1；着色器在全幅源空间 `[0, full_size - 1]` 完成限幅后再减去 `window.origin` 读取局部纹理，且几何坐标与覆盖场全程保持 `Rgba32Float`，既不克隆全幅源图，也不损失亚像素采样精度。

### 5.2 `MemoryAudit` 100MP 事前显存账本、`RevisionSnapshot` 隔离与流式原子提交

每块瓦片在分配任何纹理或收集源像素之前，必须先通过 `MemoryAudit::for_tile`（`rust/pm-gpu-engine/src/export/memory.rs`）的零分配预算审计。以一张 **`10000 × 10000`（100MP）场景线性 `RGBA f16` 源图**、标准 `2048 px` 核心块 + `192 px` Halo（外扩渲染尺寸 `2432 × 2432`、内部源窗口 `2434 × 2434`）为例，单块受控 GPU 峰值账本严格有界：

| `MemoryAudit` 审计分项 | 物理尺寸与格式规格 | 单块受控字节数 | 约束机制说明 |
|---|---|---|---|
| `resident_gpu_bytes` | LUT、轻量 Sidecar 与管线常量资产 | `50,331,648 B`（48.0 MiB） | 紧显存导出时自动跳过预览 Mip 并清空跨块节点缓存。 |
| `source_texture_bytes` | `2434 × 2434` 局部源窗口（`Rgba16Float`） | `47,394,848 B`（45.2 MiB） | 仅上载当前瓦片所需源窗口，无需上载 800 MB 全幅源图。 |
| `working_gpu_bytes` | `2432 × 2432` 全精度工作帧（`Rgba32Float`） | `94,633,984 B`（90.2 MiB） | 保留完整线性 HDR 高光余量与 S1 32 位坐标精度。 |
| `upload_staging_gpu_bytes` | 局部源窗口显式上载暂存区 | `47,394,848 B`（45.2 MiB） | 条带确认后即刻释放传输预留。 |
| `readback_gpu_bytes` | 单回读槽位（`256 B` 行对齐 `Rgba32Float`） | `94,633,984 B`（90.2 MiB） | 双回读槽位将超 `384 MiB` 硬上限并在事前审计被直接拒绝。 |
| **`tracked_gpu_bytes` 峰值总计** | **单瓦片全链路受控 GPU 账本** | **`334,389,312 B`（318.9 MiB）** | **严格 `<= 384 MiB` 全局预算上限，与整图 100MP 像素总量解耦。** |

在此之上，导出事务由两道一致性防线闭环保护：
1. **`RevisionSnapshot` 与跨平台 `FilePin` 快照锁**：`ExportJob` 冻结源图、分析、参数与全体 Sidecar 修订号（按 `base.generation + tile.index` 逐块校验返回值）；同时 `FilePin` 对源文件、`.dcp` 及所有激活的 ONNX 模型文件记录字节长度、`mtime` 与操作系统级文件唯一标识（Unix `dev/ino/ctime`、Windows `FILE_ID_INFO` 128 位卷/文件 ID），导出期间任何外部覆盖或源文件替换均在写块前精准拦截。
2. **多色彩空间流式 `TileSink` 与防毁原片原子提交**：核心瓦片流式送入编码器（`rust/pm-sdk/src/session/export/handler.rs`、`rust/pm-sdk/src/export_file.rs`），完整支持 **JPEG**（含目标 KB 体积逼近）、**无损 8/16-bit PNG 与 TIFF**、**JPEG XL**，以及携带 D65 / 100 nit / `peak_linear` 元数据的 **32-bit Float OpenEXR HDR**；支持 **sRGB / Display P3 / Adobe RGB** 广色域转换与可选剥离 GPS 的 EXIF 保留。编码器始终写入目标目录内的 `PendingExport` 临时文件并调用 `sync_all()` 刷入物理介质，且通过底层文件 ID 强制拦截向原片路径（含软链接与硬链接别名）的导出；仅当全量瓦片像素计数 100% 吻合且处于当前 `OperationStamp` 取消互斥锁内时，才执行原子 `rename` 或非覆盖递增落盘（`_1, _2`），确保用户取消、显存耗尽（`LowVramExhaustion`）或进程异常终止时绝不残留半截损坏图像。

> [!TIP]
> **前台交互与后台百张批导完全隔离**：桌面端批量导出运行于独立 `pm-export` 线程所持有的专属无头 `Session` 上，仅经跨进程 `pm-cache` 复用只读解码与语义分析缓存；后台连续导出百张 100MP 全画幅/中画幅 RAW 时，前台修图视口依然保持零阻塞的 Direct-GPU `< 5 ms` 交互体验。

---

## 6. 核心工程权衡对比与兄弟章节导航

| 架构维度 | 传统暗房 / 串行 AI 修图管线 | PixelMaster Studio 原生工程架构 | 核心技术收益与工程权衡 |
|---|---|---|---|
| **交互调色上屏路径** | GPU 离屏渲染 → `MAP_READ` 回读至 CPU → 重新上传 UI 纹理 | 共享 `wgpu::Device` + `Rgba8UnormSrgb` 视图直写 `egui_wgpu` 原生纹理 | 彻底省去 CPU/GPU 往返带宽与帧缓冲克隆，滑杆延迟压至 `< 5 ms`；非驻留复杂工具操作透明回退异步工作线程。 |
| **AI 精修与调色耦合** | 拖动曝光/色温触发重跑 AI 合成，或 sRGB 差值直加导致暗部高光偏色 | L1 / L2 / L3 三级解耦 + `TransferL3Pass` 线性光比率传递与 16-Tap 干净邻域平滑 | 叠加 20+ AI 模型仍零推理实时调色，彻底消除大幅曲线提亮下的痘印原位鬼影及黑白去彩渗色。 |
| **计算图与管线编译** | 全链固定重算；首次点击功能时主线程同步编译着色器造成界面卡死 | `NodeKey` 前缀哈希 `RenderGraph` + 88B 校验头防毒化 `ManagedPipelineCache` 后台预热 | 局部调参仅重跑下游脏节点；二次启动管线亚秒级就绪，驱动升级或缓存位翻转自动隔离零崩溃。 |
| **光学散景与人像布光** | 二维高斯模糊与平面渐变叠加，人物轮廓漏色、面部扁平缺乏立体光影 | 共享单目深度底座 + 24 点黄金角防漏色散景 + S4.5 线性光 3D 法线/SSS/高度场软阴影 | 单张 2D 照片呈现大光圈口径蚀猫眼、鼻翼投射半影与皮肤透光血色过渡；未开启时零 ONNX 与显存开销。 |
| **亿像素高分辨导出** | 全尺寸纹理整幅进显存，60MP–100MP 在 6–8 GB 显卡频繁 OOM | `2048..64 px` 自适应 `TilePlan` + `<= 192 px` 零接缝 `Halo` + 局部 `SourceWindow` + `384 MiB` `MemoryAudit` | 峰值显存恒定有界（100MP 保守受控 GPU 峰值约 `318.9 MiB`），结合 `FilePin` 与临时文件原子重命名保障成片零接缝、零残损。 |

### 兄弟章节延伸阅读

- **第一章**：[系统架构总览与 8-Crate 单向依赖边界](architecture.md)
- **第二章**：[场景线性 RAW 解码、DCP 相机配置与色彩科学管线](raw-and-color-science.md)
- **第四章**：[多模型 AI 人像精修、194 关键点解剖网格与语义掩码引擎](portrait-retouch-engine.md)
- **第五章**：[跨进程内容寻址缓存、分级显存治理与千张级 AI 智能选片](caching-vram-and-culling.md)
