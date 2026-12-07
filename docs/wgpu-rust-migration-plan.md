# PixelMaster 渲染引擎全量迁移开发文档：Halide → 原生 Rust + `wgpu` (WGSL)

> **文档状态**：待评审（审阅通过后即按 Phase 0 → Phase 5 顺序落地）  
> **目标范围**：将 `rust/pm-halide-worker/` 下全部 **33,355 行 C++/Halide 渲染代码与独立 Worker 进程**，平滑迁移为 **100% 原生 Rust + `wgpu` (WGSL Compute) + darktable 式节点哈希缓存（Pixelpipe DAG）** 进程内渲染引擎。

---

## 1. 迁移目标与量化验收指标（KPIs）

| 维度 | 当前 Halide 现状 | 迁移后目标（`pm-gpu-engine`） | 验收方式 |
|---|---|---|---|
| **1024px 交互调色延迟** | `9.1 ms`（14 Pass / 单巨石图） | **`1.5 – 3.0 ms`**（节点缓存仅跑尾部 1~3 Pass） | `bench_interactive_latency.mjs` |
| **2560px 定帧渲染延迟** | `50.8 ms` | **`8 – 15 ms`**（`Rgba16Float` 带宽减半） | `bench_interactive_latency.mjs` |
| **AI 美颜激活下调色** | `10.4 ms` | **`≤ 4.0 ms`**（S3 美颜结果驻留 GPU 纹理） | `bench_interactive_latency.mjs` |
| **33MP RAW 显存峰值** | `992 MiB`（定帧）/ `1,720 MiB`（放大） | **`≤ 600 MiB`**（定帧）/ **`≤ 1,100 MiB`**（放大） | `bench_vram_footprint.mjs` |
| **增量编译耗时** | `~7 分钟`（Halide 21 + LLVM + NVCC PTX） | **`< 30 秒`**（纯 `cargo build`，零 C++/CMake） | 实测 `cargo build --release` |
| **跨平台支持** | CUDA / OpenCL / Metal 三套 AOT 产物 | **单套 WGSL 通吃 Vulkan / DX12 / Metal / 软件兜底** | Linux Vulkan 1.4 实测 + naga 校验 |
| **像素精度一致性** | 商业精度基线（Halide 黄金参考） | **SDR `Max \|Δ\| ≤ 1 LSB`，`PSNR ≥ 52 dB`** | 双引擎自动化逐像素回归套件 |
| **二进制体积与进程数** | `pm_napi.node` + 独立 worker 进程 + `memfd` IPC | **单进程内直连 GPU，零子进程、零 `memfd` 拷贝** | 任务管理器 / 进程数检查 |

---

## 2. 总体分层架构与模块目录设计

### 2.1 架构演进图（进程内直连 + 策略模式平滑切换）

```mermaid
flowchart TD
    UI["Electron Renderer (React + WebGL2 Display)"] -->|N-API| NAPI["pm-napi"]
    NAPI --> SDK["pm-sdk (Session / Interceptor / EventBus / VramStrategy)"]
    SDK --> ENGINE["pm-engine (trait RenderBackend)"]
    ENGINE -->|默认新引擎| WGPU["pm-gpu-engine (纯 Rust + wgpu + WGSL)"]
    ENGINE -->|迁移期对照基准| HALIDE["ProductHalideEngine (Phase 5 下线)"]

    subgraph WGPU_INNER["pm-gpu-engine 内部结构"]
        CTX["GpuContext (Vulkan/DX12/Metal/Fallback)"]
        POOL["TexturePool (fp16 纹理池 + VRAM 预算策略)"]
        LUTS["LutRegistry (32 个原生 3D/2D 纹理 LUT)"]
        DAG["RenderGraph + NodeHashCache (darktable 式)"]
        PASSES["8 个独立 WGSL Compute Stage"]
        AUX["辅助管线: CustomMask / Repair / RawDenoise / AiRegion"]
        CTX --> POOL
        CTX --> LUTS
        DAG --> POOL
        DAG --> PASSES
        PASSES --> LUTS
    end
    WGPU --> WGPU_INNER
```

### 2.2 新增 Crate `rust/pm-gpu-engine` 目录规范（严格控制单文件 `< 500` 行）

```text
rust/
├── Cargo.toml                           # workspace 新增 "pm-gpu-engine"
├── engine/src/
│   ├── backend/
│   │   ├── mod.rs                       # trait RenderBackend (Strategy 统一渲染接口)
│   │   ├── halide_adapter.rs            # ProductHalideEngine 适配 RenderBackend (过渡期)
│   │   └── wgpu_adapter.rs              # WgpuRenderEngine 适配 RenderBackend
└── pm-gpu-engine/
    ├── Cargo.toml                       # wgpu = "24", bytemuck, half, rayon, anyhow, xxhash-rust
    ├── assets/luts/                     # 从 halide/assets 迁移的 32 个二进制 LUT/轮廓图资产
    └── src/
        ├── lib.rs                       # WgpuRenderEngine 门面 (< 250 行)
        ├── context.rs                   # wgpu Instance/Adapter/Device/Queue + Vulkan/DX12/Metal/Fallback 选择
        ├── texture_pool.rs              # 显存纹理池（Rgba16Float / Rgba8Unorm）+ 空闲回收 + VramBudgetStrategy
        ├── staging_ring.rs              # 双缓冲 GPU->CPU 回读 Ring Buffer（256B 对齐）
        ├── lut_registry.rs              # 32 个二进制 LUT 资产解析与 GPU 3D/2D 纹理懒加载
        ├── uniforms/
        │   ├── mod.rs                   # 强类型按 Stage 拆分的 #[repr(C)] Uniform 结构体
        │   ├── pack_geom.rs             # S1 几何/裁剪/畸变/Warp 参数打包
        │   ├── pack_beauty.rs           # S3/S4/S6 人像美颜与妆容参数打包 + 宿主统计（肤色均值/LAB差/人脸姿态）
        │   ├── pack_tone.rs             # S2/S5 降噪去雾、曝光、白平衡、色调、局部参数打包
        │   └── pack_color.rs            # S7 HSL、曲线、点色、黑白、暗角、颗粒参数打包
        ├── graph/
        │   ├── mod.rs                   # RenderGraph DAG 执行器
        │   ├── node.rs                  # trait RenderPassNode + NodeId + DirtyMask
        │   └── cache.rs                 # darktable 式 NodeHashCache（按 NodeId + ROI + 上游哈希缓存 fp16 纹理）
        ├── passes/
        │   ├── mod.rs                   # Pipeline 缓存与 Shader 编译校验
        │   ├── s0_source_pyramid.rs     # RAW/RGB f16 上传、Mipmap、DetailGuide、ToneStats
        │   ├── s1_geom_warp.rs          # 裁剪/畸变/增高/Warp/Inpaint/散景/色散/径向模糊
        │   ├── s2_denoise_dehaze.rs     # 空域降噪/彩噪 + Guided-Filter 去雾
        │   ├── s3_portrait_beauty.rs    # 表面模糊/高低频磨皮/中性灰/肤色统一/水光肌/去油/黑眼圈
        │   ├── s4_skin_tone_lut.rs      # 肤色美白/红润/冷暖/8预设 3D LUT + 透亮曲线
        │   ├── s5_tone_local.rs         # 色温曝光/校准/高光阴影白黑对比亮度/局部融合/清晰度锐化
        │   ├── s6_beauty_makeup.rs      # 美牙/亮眼/眼神光/去红血丝/卧蚕/3D修容/眉眼唇妆
        │   └── s7_color_finish.rs       # 局部曲线HSL + 全局HSL/饱和/分级/曲线/褪色/柔光/暗角/颗粒/输出打包
        ├── aux/
        │   ├── custom_mask.rs           # 替代 custom_mask.cpp（画笔/渐变/径向/色彩范围 WGSL 光栅化）
        │   ├── local_controls.rs        # 局部控制场生成（GPU Compute 替代原 C++ CPU 多线程！）
        │   ├── repair.rs                # 替代 remove_cache.cpp（自动/手动修复、红眼、污点诊断）
        │   ├── denoise_blend.rs         # 替代 denoise_cache.cpp（RawNIND Bayer 混合）
        │   └── ai_region.rs             # 替代 ai_host.cpp（进程内直接裁切/前处理，零 IPC）
        └── shaders/                     # 纯 WGSL Compute Shaders（每个 100~350 行，清晰可调试）
            ├── common_math.wgsl         # sRGB/Linear/ProPhoto/Lab/HSL/LUT3D 公共函数
            ├── s0_mip_guide.wgsl
            ├── s0_tone_stats.wgsl
            ├── s1_geom_warp.wgsl
            ├── s2_denoise_dehaze.wgsl
            ├── s3_surface_blur.wgsl     # 可分离/多尺度表面模糊 & 双边滤波
            ├── s3_hlfreq_beauty.wgsl    # 高低频磨皮/中性灰/水光肌/去油/肤色统一
            ├── s4_skin_tone.wgsl
            ├── s5_tone_local.wgsl
            ├── s6_eye_teeth.wgsl
            ├── s6_makeup_contour.wgsl
            ├── s7_color_finish.wgsl
            ├── aux_local_controls.wgsl
            ├── aux_custom_mask.wgsl
            └── aux_repair.wgsl
```

---

## 3. 核心设计：darktable 式 8 阶段 `RenderGraph` 与节点哈希缓存

### 3.1 管线 DAG 与缓存拓扑

彻底打破原 `rust/pm-halide-worker/halide/generator/tone_color.cpp` 的 2,702 行单体巨石，拆分为 **8 个职责单一、以 `Rgba16Float`（8 B/px，比 f32 减半）为纹理契约的节点**：

```mermaid
flowchart LR
    S0["S0: SourcePyramid<br/>(Mip0..N + DetailGuide + ToneStats)"]
    S1["S1: GeomWarpInpaint<br/>(Crop/Lens/Warp/Inpaint/Bokeh)"]
    S2["S2: DenoiseDehaze<br/>(NR/ColorNR/Dehaze)"]
    S3["S3: PortraitBeauty<br/>(磨皮/高低频/水光/去油/黑眼圈)"]
    S4["S4: SkinToneLut<br/>(美白/红润/冷暖/肤色预设 3D LUT)"]
    S5["S5: ToneExposureLocal<br/>(WB/曝光/影调/局部/纹理清晰度锐化)"]
    S6["S6: BeautyMakeup<br/>(美牙/亮眼/眼神光/3D修容/妆容)"]
    S7["S7: ColorGradeFinish<br/>(局部HSL曲线/全局HSL/曲线/分级/颗粒/输出)"]

    S0 -->|Cache Key: source_rev + denoise_blend| S1
    S1 -->|Cache Key: H0 + crop/lens/warp/inpaint + ROI| S2
    S2 -->|Cache Key: H1 + nr/dehaze| S3
    S3 -->|Cache Key: H2 + beauty + face_mask| S4
    S4 -->|Cache Key: H3 + skin_lut| S5
    S5 -->|Cache Key: H4 + tone/wb/local_tone| S6
    S6 -->|Cache Key: H5 + eye/teeth/makeup| S7
```

### 3.2 节点级哈希失效规则与实测预期耗时（1024px 交互拖拽）

| 用户交互操作 | 命中缓存（0 ms 跳过） | 实际重算节点 | 预期 GPU 耗时 |
|---|---|---|---|
| **拖曲线 / 全局 HSL / 饱和度 / 鲜艳度 / 色彩分级 / 暗角 / 颗粒 / 黑白** | **`S0 ~ S6` 全命中** | 仅 **`S7`**（1 个 Pass） | **`0.6 – 1.2 ms`** |
| **拖曝光 / 色温 / 色调 / 对比度 / 高光 / 阴影 / 白色 / 黑色 / 清晰度 / 锐化** | **`S0 ~ S4` 全命中**（含全部人像磨皮！） | **`S5 → S6(直通) → S7`** | **`1.4 – 2.5 ms`** |
| **拖局部蒙版调色（人物/背景/自定义画笔）** | **`S0 ~ S4` 全命中** | `aux_local_controls` (GPU `<0.2ms`) + **`S5 → S7`** | **`1.8 – 3.0 ms`** |
| **拖美白 / 红润 / 肤色冷暖 / 肤色预设** | **`S0 ~ S3` 全命中** | **`S4 → S5 → S7`** | **`1.6 – 2.8 ms`** |
| **拖人像磨皮 / 高低频 / 去油 / 黑眼圈** | **`S0 ~ S2` 全命中** | **`S3 → S4 → S5 → S7`** | **`4.5 – 8.0 ms`**（前端同时支持 `<0.5ms` f0/f100 混合） |
| **拖裁剪 / 畸变 / 瘦脸液化（Warp）** | **`S0` 全命中** | **`S1 → S7`**（前端拖拽期用 `<2ms` 192×192 WebGL2 网格预览） | **`5 – 10 ms`** |

> [!TIP]
> **零拷贝空阶段直通（Identity Bypass）**：如果某个阶段（如 `S2` 降噪去雾全 0、`S3` 美颜全 0、`S4` 肤色 LUT 全 0、`S6` 妆容亮眼全 0）所有输入参数为默认零值，`RenderGraph` 直接将该节点输出指针**别名指向输入纹理**，**0 显存分配、0 Shader Dispatch**！这意味着普通纯调色照片实际上只跑 **`S1 → S5 → S7` 三个轻量 Kernel**！

---

## 4. 关键技术方案细节

### 4.1 `trait RenderBackend` 统一抽象（彻底替代 `ProductHalideEngine`）

实查 `rust/engine/src/product_halide/` 全部公开方法，在 `rust/engine/src/backend/mod.rs` 定义清晰的分层 Trait：

```rust
pub trait RenderBackend: Send + Sync {
    // 1. 身份与生命周期
    fn backend_identity(&self) -> &GpuIdentity;
    fn renderer_state(&self) -> Result<RendererState>;
    fn explicit_retry_renderer(&self) -> Result<()>;
    fn trim_vram(&self, aggressive: bool) -> Result<()>;

    // 2. 源图管理（原图保留宿主 RAM，仅 Mip0..N 驻留 GPU 节省 527~976 MiB）
    fn load_source(&self, decoded: &DecodedImage) -> Result<()>;
    fn source_size(&self) -> Option<(u32, u32)>;
    fn source_identity(&self) -> Option<(u64, u64)>;
    fn output_size(&self, params: &AdjustParams) -> Result<(u32, u32)>;
    fn source_rgb_statistics(&self, roi: Option<[u32; 4]>) -> Result<[f32; 3]>;

    // 3. Sidecar 上传（直接写入 wgpu 纹理 / Uniform Buffer，零 memfd）
    fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()>;
    fn set_local_curve_points(&self, record: u8, channel: u8, points: &[(f32, f32)]) -> Result<()>;
    fn set_face_mask_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> Result<()>;
    fn set_local_mask_bank(&self, width: u32, height: u32, channels: u16, bank: &[u8]) -> Result<()>;
    fn set_custom_mask_document_for_crop(&self, doc: CustomMaskDocument, diag: Option<u8>, crop: Option<CropSettings>) -> Result<Option<Vec<u8>>>;
    fn set_geometry_anchors(&self, faces: &[[[f32; 4]; 64]]) -> Result<()>;
    fn set_warp_field(&self, width: u32, height: u32, warp_xy: &[f32]) -> Result<()>;
    fn replace_automatic_inpaint_patches(&self, patches: &[([u32; 4], &[u8])]) -> Result<()>;

    // 4. 渲染输出（预览 / 局部 ROI / 100MP 全图分块导出 / HDR f32）
    fn render_preview_rgba(&self, max_w: u32, max_h: u32, params: &AdjustParams) -> Result<Frame>;
    fn render_region_rgba(&self, ox: u32, oy: u32, w: u32, h: u32, params: &AdjustParams) -> Result<Frame>;
    fn export_rgba(&self, params: &AdjustParams) -> Result<Frame>;
    fn export_hdr_f32(&self, params: &AdjustParams) -> Result<HdrFrame>;

    // 5. 修复工具 & AI 区域桥接
    fn remove_patch(&self, op: &RemoveOperation) -> Result<Vec<u8>>;
    fn remove_scores(&self, op: &RemoveOperation) -> Result<Vec<f32>>;
    fn install_cleaned_base(&self, width: u32, height: u32, rgba_f32: &[f32]) -> Result<()>;
}
```

### 4.2 32 个二进制 LUT 资产原生 3D 纹理化

当前 Halide 把 27 个 `.rgb`（每个 `64³ × 3 = 786,432 B` 或 `33³ × 3`）、3 个 256B `.lut` 曲线表、以及 `portrait-contour-maps.bin` 通过 C++ 头文件手工做 8 点软件三线性插值。
迁移到 `wgpu` 后：
- 所有 3D LUT 直接在加载时补齐 Alpha 通道上传为 **`wgpu::TextureDimension::D3` (`Rgba8Unorm`)**，使用硬件 `FilterMode::Linear` Sampler：
  - WGSL 中 `textureSampleLevel(lut3d, linear_sampler, uvw, 0.0).rgb` **单条硬件纹理指令**即可完成精确三线性插值（精度对齐 `(val * (N-1) + 0.5) / N` 半像素偏移）！
  - 采用 **按需懒加载 + LRU**：仅当对应滑块非 0 时才上传该 LUT 纹理（如 8 个肤色预设不同时占显存），常驻显存 `< 8 MiB`！

### 4.3 彻底重构 1920 槽位扁平数组为强类型 Uniform Struct

- 原来 `parameters[0..1920]` 的魔法下标（如 `parameters[1732]`、`parameters[1799]`）全部废除；
- 在 `pm-gpu-engine/src/uniforms/` 中按 Stage 拆分为 5 个 `#[repr(C)] #[derive(Copy, Clone, Pod, Zeroable)]` 结构体（每个 `128 – 512` 字节，严格遵循 WGSL 16-byte 对齐规范，编译期 `static_assert` 校验结构体大小）；
- 局部调色控制场 `aux_local_controls.wgsl` 移至 GPU Compute 计算（原 Halide 在 CPU 8 线程跑双线性采样 `1~4ms`，移至 GPU 只需 **`< 0.15 ms`**！）。

### 4.4 显存预算与防 OOM 架构（33MP / 100MP 全覆盖）

| 缓冲区 | 生命周期 | 33MP RAW 显存占用 |
|---|---|---|
| 原图 `full_linear` | **常驻宿主 RAM（`Arc<[u8]>` f16），0 VRAM**；仅 100% 缩放/导出时按 Tile 裁切上传所需 ROI+Halo！ | **`0 MiB`**（对比 Halide 省 `527 MiB`） |
| 源图 Mipmap (`mips[0..N]`, 首级 `≤ 2560px`) | 照片驻留期常驻 `Rgba16Float` | **`~45 MiB`** |
| `RenderGraph` 节点缓存（最多保留 3 个 `fp16` 关键节点：`S1`, `S3`, `S6`） | 交互期 1024px (`~16 MiB` total)；定帧 2560px 仅保留 1 份 `S3` (`~35 MiB`)，其余释放回池 | **`~20 – 75 MiB`** |
| 局部/人脸语义 Mask 纹理（`R8Unorm` / `Rgba8Unorm`，`≤ 1024px` 代理） | 照片驻留期常驻 | **`~35 MiB`** |
| 按需加载的 3D LUT + 双缓冲 Staging Ring | 复用池 | **`~30 MiB`** |
| **合计 GPU 显存（含 wgpu/Vulkan 驱动开销 ~150 MiB）** | **稳态峰值** | **`~320 – 550 MiB`**（对比优化前 2,306 MiB 暴降 **75%+**！） |

> [!IMPORTANT]
> **100MP 导出防 OOM**：导出路径复用 Tile 分块引擎（`2048×2048` Core + `192px` Halo），仅在需要时从宿主 RAM 裁切对应 Tile 上传 GPU，单张 100MP 照片导出峰值显存恒定 `< 450 MiB`。

### 4.5 跨平台与无独显兜底策略

1. **后端优先级**：
   - Linux: `Vulkan`（RTX 5090 / A4000 / AMD / Intel）→ `Mesa llvmpipe`（软件兜底）
   - Windows: `DX12` → `Vulkan` → `Microsoft WARP`（系统内置软件光栅，无需额外 DLL）
   - macOS: `Metal`（Apple Silicon 统一内存零拷贝，优势最大！）
2. **多 GPU 选择策略**：优先选 `DiscreteGpu`，可通过 `PM_GPU_INDEX` / `PM_GPU_PREFER=low_power|high_performance` 指定（默认优先选非训练空闲显卡或主显卡）。
3. **Shader 编译期强校验**：在 `cargo test -p pm-gpu-engine` 中使用 `naga::front::wgsl::parse_str` + `Validator` 对**全部 `.wgsl` 文件做静态类型与绑定校验**，杜绝运行时 Shader 报错。

---

## 5. 分阶段迁移路线图（绞杀者模式，6 个可独立验收里程碑）

| 阶段 | 交付内容 | 核心文件 / 产出 | 验收门禁（硬标准） |
|---|---|---|---|
| **Phase 0：脚手架与双引擎比对框架** | 1. 新建 `rust/pm-gpu-engine` Crate 与 `GpuContext`/`TexturePool`/`StagingRing`<br>2. 在 `pm-engine` 引入 `trait RenderBackend` 并适配现有 `ProductHalideEngine`<br>3. 实现 `S0_SourcePyramid` + `S1` 基础采样<br>4. 新增双引擎逐像素校验工具 `ml/tools/verify_wgpu_parity.mjs` | `pm-gpu-engine/src/{lib,context,texture_pool,staging_ring}.rs`<br>`engine/src/backend/{mod,halide_adapter,wgpu_adapter}.rs` | `cargo test -p pm-gpu-engine` 全绿；Vulkan 1.4 识别 RTX 5090；原图直通渲染 vs Halide **`PSNR ≥ 65 dB`** |
| **Phase 1：80% 高频核心调色 + 节点哈希缓存** | 实现 **`S1_GeomWarp`**、**`S2_DenoiseDehaze`**、**`S5_ToneExposureLocal`**、**`S7_ColorGradeFinish`**、**`aux_local_controls.wgsl`** 与 **`NodeHashCache`**（完整支持 RAW/JPEG、白平衡、曝光、影调、局部蒙版、曲线、HSL、点色、黑白、色彩分级、畸变/裁剪/Warp、颗粒/暗角/褪色/柔光） | `passes/{s1,s2,s5,s7}_*.rs`<br>`graph/{mod,node,cache}.rs`<br>`shaders/{common_math,s1,s2,s5,s7,aux_local_controls}.wgsl` | 1. 覆盖 20 组调色参数组合（含 33MP RAW），vs Halide **`Max \|Δ\| ≤ 1 LSB`, `PSNR ≥ 54 dB`**<br>2. 实测 1024px 拖拽 **`≤ 3.0 ms`**，2560px 定帧 **`≤ 15 ms`** |
| **Phase 2：人像美颜 + 32 个原生 3D LUT** | 实现 **`LutRegistry`** + **`S3_PortraitBeauty`**（表面模糊/双边/高低频磨皮/中性灰/水光肌/去油/黑眼圈/肤色统一）+ **`S4_SkinToneLut`**（美白/红润/冷暖/8 预设/透亮）+ **`S6_BeautyMakeup`**（美牙/亮眼/眼神光/去红血丝/卧蚕/3D 修容/眉眼唇妆） | `lut_registry.rs`<br>`passes/{s3,s4,s6}_*.rs`<br>`shaders/{s3_*,s4_*,s6_*}.wgsl`<br>`assets/luts/*` | 对齐原 Halide 全部人像契约用例（`skin_whiten`, `skin_color`, `teeth_whiten`, `bright_eye`, `hlfreq`, `moisturizing`, `portraiture_cpu`），**`PSNR ≥ 52 dB`** |
| **Phase 3：辅助子系统 + 100MP 分块导出 + HDR** | 迁移 `custom_mask`（WGSL 光栅化）、`remove_cache`（修复/红眼/污点）、`denoise_blend`（RawNIND 混合）、`ai_host`（进程内直接裁切，零 IPC）、100MP Tile 导出、HDR `Rgba32Float` 导出 | `aux/{custom_mask,repair,denoise_blend,ai_region}.rs`<br>`shaders/{aux_custom_mask,aux_repair}.wgsl` | 自定义蒙版、修复笔、AI 分析、AI 美颜（L1/L2/L3）、RAW 降噪、JPG/PNG/TIFF 导出全链路通过端到端测试 |
| **Phase 4：灰度切换与全面压测验收** | 1. `SdkConfig` 新增 `PM_RENDER_BACKEND=wgpu\|halide`（默认 `wgpu`）<br>2. 实测 33MP RAW 延迟 + 显存 + AI 美颜共存 + 连续切换 20 张图防泄漏<br>3. Electron 全量测试（Vitest + 启动与诊断日志验证） | `pm-sdk/src/{config,lib}.rs`<br>端到端性能与显存对比报告 | 全部性能与显存 KPI 达标，零回归、零崩溃、零显存泄漏 |
| **Phase 5：彻底下线 Halide 与 C++ 工具链** | 移除 `rust/pm-halide-worker`、Halide 21 SDK / CMake / PTX 脚本、`halide_adapter.rs`；清理 `Cargo.toml` 与打包脚本 | 删减 **~35,000 行** C++/Halide 代码 | 100% 纯 Rust 编译（`< 30s`），全部单元测试与端到端测试绿灯 |

---

## 6. 风险识别与缓解措施

| 风险点 | 潜在影响 | 缓解与兜底方案 |
|---|---|---|
| **1. `fp16` 精度导致极暗部色带或高光溢出** | 极高动态范围 RAW 线性运算在 `f16` 下精度不足（最大 65504，尾数 10 bit） | **Shader 内部计算全程 `f32`**，仅节点间存储纹理用 `Rgba16Float`（10-bit 尾数在 `[0, 64]` 内精度远超 8-bit 输出的 256 级；HDR 导出通道可选 `Rgba32Float`） |
| **2. 复杂多尺度磨皮（`portraiture_cpu.h`）与 Halide 存在微弱浮点差异** | 不同 GPU `fma` 舍入或边界采样引起 1~2 LSB 差异 | Phase 2 逐算子对照原 Halide 单元测试，用 `PSNR ≥ 52 dB` + 人工四方对比图（原图 / Halide / wgpu / 6×Diff）视觉确认 |
| **3. 双卡环境下 Vulkan 默认设备与 PyTorch 训练争抢显存** | 开发/训练期同时跑模型训练和压测 | 支持 `PM_GPU_INDEX` 环境变量；显存池严格受 `VramBudgetStrategy` 上限管控，空闲自动释放 Staging 与非活跃缓存 |
| **4. 现有 Electron 工程有 376 个调色字段，遗漏某字段映射** | 某个冷门滑块失效 | Phase 1 建立字段覆盖率单元测试：逐一扰动 `AdjustParams` 每一个字段，断言 `wgpu` 与 `Halide` 的像素变化方向和幅度一致（**376/376 自动化全覆盖**） |

---

## 7. 待您确认的决策点

请您审阅上述开发文档后确认（或直接点击 **Proceed** 开始执行 Phase 0）：

1. **迁移策略确认**：先以 `PM_RENDER_BACKEND=wgpu` 并行构建并逐像素对齐 Halide（Phase 0~4），全部通过后再于 Phase 5 删除 `pm-halide-worker`（零业务中断风险）。
2. **`wgpu` 版本选择**：使用 `wgpu = "24"`（与当前 `rust/Cargo.lock` 的 Rust 1.8x 工具链及本机 Vulkan 1.4 完美兼容）。
3. **无独显兜底**：优先依赖系统级软件光栅化（Windows WARP / Linux llvmpipe），避免维护 CPU/GPU 双份 30,000 行算子代码。
