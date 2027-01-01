# 双引擎场景线性 RAW 解码、AI 联合去马赛克降噪、光学矫正与色彩科学

> **PixelMaster Studio 技术白皮书 · 第二章**
> 本文深入剖析从异构传感器光子计数直达广色域 ICC v2.1 / 原生 HDR OpenEXR 交付的全链路场景线性色彩引擎：涵盖 `Rawler 0.8 + LibRaw` 双解码协同、DNG 1.4/1.6 `OpcodeList2` 与延迟 `GainMap` 求值、Bayer 与富士 X-Trans `6×6` 传感器域联合 AI 去马赛克降噪、256 抽头单调光学矫正与无档案 Auto CA 拟合、Ohno 普朗克轨迹双向色温求解、Adobe XMP（`crs:*`）生态互通，以及代数级自参照 `0.0` 漂移的空间语义 AI 追色。

现代商业摄影暗房在底层像素链路上面临四重核心挑战：**异构 RAW 容器碎片化**（Apple ProRAW JPEG-XL `LinearRaw` DNG、计算摄影 DNG 1.6 空间 `GainMap` 与部分安卓旗舰无损 JPEG `DRI` 重启流并存）、**高感散粒噪声与插值伪色强耦合**（传统“先去马赛克、后 RGB 降噪”会将单点光子散粒噪声扩散为跨像素迷宫纹与富士 X-Trans 水彩伪色）、**无配置老镜头色差与大跨度色温串扰**（转接镜头缺失校准档案、经验多项式色温轴在极端冷暖调下诱发绿品红漂移），以及**参考图追色的黑盒偏色**（端到端生成网络在同图自参照时亦会产生色阶漂移，且缺乏多人物肤色保护与明度/色度解耦控制）。

PixelMaster Studio 在 `pm-render-contract`、`pm-engine`、`pm-gpu-engine` 与 `pm-ai` 四层原生 Rust 工作区内构建了端到端物理精确的场景线性色彩管线。

> [!IMPORTANT]
> **核心技术壁垒速览**
> 1. **全链路 `RGBA f16 / f32` 场景线性无损主干**：RAW 解码后全程运行于 D65 场景线性浮点空间（原生 HDR 与超白保留路径自动升维至 `Rgba32Float`，完整保留最高 `+5 EV` 即 `32.0` 倍漫反射白的高光动态余量），彻底根除早期 Gamma 截断造成的高光死白与色相扭曲。
> 2. **`Rawler 0.8.0 + LibRaw` 双引擎分流与延迟 `GainMap` 求值**：无缝覆盖专有机身 RAW、Apple ProRAW JPEG-XL `LinearRaw` DNG 与 Samsung Galaxy S24 LJPEG 16 行 `DRI` 异常流自动回退；从 `OpcodeList2` 尾部逆向剥离全幅乘性 `GainMap` 并推迟至高光重建（HCG）之后求值，防止暗角增益提前压低满井像素而破坏过曝检测。
> 3. **Bayer + 富士 X-Trans `6×6` 传感器域联合 AI 去马赛克降噪**：Bayer 路线以黑电平网格扣除后的四平面 RGGB 驱动 `RawNIND`（UtNet2）与 64 位定点增益归约；富士 X-Trans 路线通过 `0..6 × 0..6` 36 相位对齐、基于 ISO 与白电平物理标定的 **Anscombe 方差稳定变换（VST）** 与 `672×672` 整周期重叠分块，一步消除马赛克伪色与泊松-高斯混合噪声。
> 4. **Ohno (2013/2014) `1 nm` 普朗克轨迹双向精确色温求解**：内置 CIE 018:2019 `1201` 点 CIE 1960 UCS `(u, v)` 黑体轨迹表，结合近轨迹三角余弦投影与远轨迹抛物线极值混合插值，实现微秒级正交 `CCT / Tint` 双向可逆求解（往返误差 `< 3 K`、`< 0.25 Tint`）。
> 5. **4,160 字节单调 `OpticalCorrectionLut` 与无档案镜头 Auto CA 拟合**：通过 Strategy 模式将 Sony 内嵌表、DNG `OpcodeList3` 与纯 Rust `lensfun 0.7` 预烘焙为 `+1 ULP` 严格单调的 256 抽头径向表；对无配置镜头自动在外四象限 `48×48` 降采样块采样中性边缘，`< 12 ms` 拟合岭正则偶次多项式消除紫绿边。
> 6. **代数级自参照严格 `0.0` 漂移的空间语义 AI 追色**：`SpatialColorMatchNet`（16.00 MiB 纯 FP32，6 线程 CPU `3.45 ms`）以反对称全局差分与自上下文对消交叉注意力驱动 48 基 `17³` 残差 3D LUT 与 `8×16×16×12` 双边仿射网格，无需哈希短路即可代数保证同图自参照 `0.00 u8` 漂移，并在 GPU S7 提供 CIE Lab 四滑杆解耦与 4 人物语义肤色保护。

---

## 1. 双引擎 RAW 解码、异构容器路由与原生 GPU 去马赛克

### 1.1 场景线性 RAW 至广色域 / HDR 输出全链路管线

```mermaid
flowchart LR
    IN["RAW / DNG 源文件"] --> ROUTER{"双解码分流器 (raw.rs / rawler_loader.rs)"}
    ROUTER -->|".dng 优先 (JXL / LinearRaw / CFA)"| RAWLER["Rawler 0.8.0 (ActiveArea 相位补偿 + DRI 预检)"]
    ROUTER -->|"专有 RAW 优先 / DRI 拦截回退"| LIBRAW["系统 LibRaw (独立栈句柄无锁并发 unpack)"]
    RAWLER --> DEFECT["死点与 8x 同相位热噪修复 (sensor_defects.rs)"]
    LIBRAW --> DEFECT
    DEFECT --> ST2PRE["DNG OpcodeList2 前置算子 (dng_stage2.rs)"]
    ST2PRE --> DEMOSAIC{"传感器域解马赛克与 AI 降噪路由"}
    DEMOSAIC -->|"标准 Bayer 快速路径"| S0GPU["GPU 21-tap LMMSE + HCG (s0_raw_demosaic.wgsl)"]
    DEMOSAIC -->|"Bayer AI 联合降噪"| RAWNIND["RawNIND 4平面 UtNet2 + 定点增益归约 (denoise.rs)"]
    DEMOSAIC -->|"X-Trans 6x6 AI 联合降噪"| XTRANS["36相位对齐 + Anscombe VST Greycard (xtrans.rs)"]
    S0GPU --> GAIN["HCG 后延迟 GainMap + rgb_cam 矩阵"]
    RAWNIND --> GAIN
    XTRANS --> GAIN
    GAIN --> F16["紧致小端 RGBA f16 场景线性缓冲"]
    F16 --> S1OPT["S1 256-tap 单调光学反投与 Auto CA"]
    S1OPT --> S5TONE["DCP 三光源插值 + Ohno WB + S5 ALDRT 影调"]
    S5TONE --> S7COLOR["S7 ProPhoto HSL + Oklab 分级 + 空间 AI 追色"]
    S7COLOR --> OUT["ICC v2.1 广色域光栅 / JXL / HDR EXR"]
```

### 1.2 五类异构传感器与容器路径对比及异常流保护

单一解码库无法同时兼顾最新计算摄影 DNG 编码（如 JPEG-XL 压缩 `LinearRaw`）与数十年的专有机身私有压缩格式。`rust/engine/src/raw.rs` 与 `rust/engine/src/rawler_loader.rs` 按传感器晶格与容器特征实施双向互补路由：

| 传感器 / 容器类型 | 采样拓扑与位流编码 | 主解码器 → 回退路径 | 相位对齐、动态余量与安全防护机制 | 下游显影 / AI 通路 |
|---|---|---|---|---|
| **专有机身 Bayer CFA**（`.ARW` / `.CR3` / `.NEF` / `.RW2` / `.ORF`） | 单平面 `2×2` RGGB/BGGR/GRBG/GBRG 12–16 bit 专有无损流 | 系统 `LibRaw`（`bindgen`）→ `Rawler 0.8.0` | 每次调用独占栈上 `RawHandle` 实现无锁多线程并发；禁用外置 `RawSpeed`/`DNG SDK`；单帧 `MAX_BAYER_RAW_BYTES = 512 MiB` 内存硬封顶；`DefaultCropOrigin` 模 2 相位平移 | GPU 21-tap LMMSE + HCG 或 `RawNIND` 四平面 AI 联合降噪 |
| **富士 X-Trans `6×6` CFA**（`.RAF` / X-Trans `.dng`） | 单平面 `6×6` 非周期晶格（`filters == 9`，20G + 8R + 8B） | `.RAF` 走 `LibRaw`；`.dng` 走 `Rawler 0.8.0` → `LibRaw` | `start_patterns_at_sensor_corner` 逆向补偿 `ActiveArea` 左上角引发的 CFA 与黑电平周期偏移；裁切窗口按 `(cy + y) % 6, (cx + x) % 6` 保持零点精确相位；读取隐藏 `DR200`/`DR400` 增益 $2^{\text{withheld\_ev}}$ | `Greycard`（Fast / Best）36 相位对齐 + Anscombe VST AI 降噪或 `5×5` 双线性回退 |
| **Apple ProRAW JPEG-XL / `LinearRaw` `.dng`** | 3 通道已解马赛克 12/16-bit 整数或 FP16/FP32 `LinearRaw` | `Rawler 0.8.0` 原生直通 | 校验 `PhotometricInterpretation == LinearRaw` 且 `cpp == 3`；逐通道扣除 `BlackLevel` 并除以 `WhiteLevel - BlackLevel`（保留 `> 1.0` 超白）；解析 `BaselineExposure` 写入 `withheld_exposure_ev` | 直接对接 `Stage2Corrections` RGB 延迟 `GainMap`、`rgb_cam` 与 EXIF 旋正 |
| **计算摄影 DNG 1.4 / 1.6（含 `OpcodeList2` + `GainMap`）** | 单平面 CFA 或 3 通道线性流 + 大端序二进制算子流 | `Rawler 0.8.0`（单边 `<= 32768`、总像素 `<= 300 MP`、`catch_unwind` 隔离） | 逆向扫描 `OpcodeList2` 剥离尾部全幅乘性 `GainMap` 至 `deferred_gains`；前置算子仅修改未削顶采样（`recorded < 1.0`），同步解析 `OpcodeList3` 几何畸变与暗角参数 | 前置算子传感器域并行就地求值；`deferred_gains` 推迟至 **HCG 高光恢复之后** |
| **Samsung Galaxy S24 LJPEG `.dng`（16 行 `DRI` 流）** | `Compression == 7` 无损 JPEG 且携带非零 `DRI (0xFF 0xDD)` | `check_dng_dri_safety` 零开销预检拦截 → **无缝切 `LibRaw`** | `Rawler 0.8.0` 在 `RST0..RST7` 重启标记处不复位差值预测器会产生 16 行周期水平色带；预检器仅扫描各 Strip/Tile 头部至 `SOS (0xFF 0xDA)` 前，检出非零重启间隔即刻切换 `LibRaw` | `LibRaw` 完整复位 LJPEG 预测器后交付统一 `RawMosaic` 进入标准坏点修复与 S0 |

### 1.3 传感器坏点边缘感知修复与 DNG `OpcodeList2` 延迟求值

在原始马赛克进入去马赛克或 AI 降噪网络前，引擎在单平面传感器域依次执行两道物理预处理：

- **死点与 darktable 判据 `8×` 热噪点修复（`rust/engine/src/sensor_defects.rs`）**：
  1. `find_all_defects` 使用 Rayon 并行收集两类缺陷：原始采样值严格为 `0` 的死点，以及扣除黑电平归一化后信号 `> 0.05`（`HOT_PIXEL_THRESHOLD`）且亮度高于 `NEIGHBOUR_SEARCH`（`20` 邻域模板）锁定的最近 `4` 个同 CFA 通道邻点均超过 **`8` 倍**（`v * 0.125 > norm_nb`）的孤立热噪点。其中 Bayer 奇偶行的 `G1` 与 `G2` 被显式拆分为独立通道 `1` 与 `3`，防止高反差水平阶跃边缘因跨行微差误触发热噪点判据。
  2. `repair_mosaic_defects` 构建紧凑的 `u64` 位图（`(W * H).div_ceil(64)`）阻断相邻坏点互读，沿 `REPAIR_PAIRS` 的 `12` 组中心对称方向采样健康同色像素对 $(a_k, b_k)$，按欧氏距离 $d_k$ 与反梯度加权执行 RawTherapee 风格边缘保持插值（极端团簇坏点退回 `5×5` 健康同色均值）：

$$\hat{v} = \frac{\sum_{k=1}^{12} w_k (a_k + b_k)}{2 \sum_{k=1}^{12} w_k}$$

$$w_k = \frac{1}{d_k \cdot \big(|a_k - b_k| + 1/65535\big)}$$

- **DNG `OpcodeList2` 解析与 HCG 后延迟 `GainMap`（`rust/engine/src/dng_stage2.rs`）**：
  - 完整解析大端序 DNG 1.4/1.6 Stage-2 算子（`MAX_OPCODE_VERSION = 0x0104_0000`），逐项校验 `Region` 边界、步距 `row_pitch`/`col_pitch` 与浮点数有限性：

| Opcode ID | 算子名称 | 参数结构与数值求值方式 | 求值时机与饱和保护策略 |
|---|---|---|---|
| `7` | `MapTable` | `u16` 一维查找表，在 `[0, 1]` 归一化域按 `65535` 刻度执行分段线性插值 | HCG 前（仅作用于 `recorded < 1.0` 未饱和点） |
| `8` | `MapPolynomial` | 最高 `8` 阶 `f64` 多项式系数，按 Horner 秦九韶法则求值后转回 `f32` | HCG 前（仅作用于 `recorded < 1.0` 未饱和点） |
| `9` | `GainMap` | 二维网格 `points × spacing × origin × planes` `f32` 双线性空间乘性增益 | 尾部满足乘性可交换且 `reaches_edges` 时**延迟至 HCG 后** |
| `10` / `11` | `DeltaPerRow` / `DeltaPerColumn` | 按 `row_pitch` / `col_pitch` 步进的逐行或逐列加性 `f32` 偏置补偿 | HCG 前（仅 `recorded < 1.0`，同时终止尾部乘性可移链） |
| `12` / `13` | `ScalePerRow` / `ScalePerColumn` | 按 `row_pitch` / `col_pitch` 步进的逐行或逐列乘性 `f32` 增益补偿 | HCG 前求值，但保持乘性可交换标志 `movable &= true` |

  - **逆序可交换性剥离原理**：手机与无反机身常在 `OpcodeList2` 末尾写入边缘增益高达 `1.8×–3.0×` 的暗角与彩色阴影补偿 `GainMap`。若在解马赛克前直接乘入原始马赛克，中心与四角的满井削顶值将从统一阈值 `1.0` 分裂为随坐标变化的曲面，导致高光重建（HCG）误判削顶边界并在太阳或灯具边缘残留刺眼的洋红伪色。`Stage2Corrections::parse` 从算子流尾部逆向扫描，只要后续算子保持纯乘性（`GainMap` / `ScalePerRow` / `ScalePerColumn`），便将覆盖全幅边缘（`reaches_edges`）的 `GainMap` 全部剥离至 `deferred_gains`，严格推迟至 **HCG 高光恢复之后**再行乘入。

### 1.4 原生 GPU 21 抽头 LMMSE 去马赛克与高光重建

标准 Bayer 快速路径由 `rust/pm-gpu-engine/src/passes/s0_raw_demosaic.rs` 调度 `rust/pm-gpu-engine/src/shaders/s0_raw_demosaic.wgsl` 的三趟 `wgpu` Compute Pass 完成：

1. **`lmmse_encode`（带脚趾平方根压扩编码）**：按每词双采样解包 `u32` 中的 `u16` 原始值，扣除四通道（`R, G1, B, G2`）黑电平并乘以最小通道归一化的日光白平衡（限幅 `[0.1, 16.0]`），随后在 `[0, 8.0]`（`range_max = 8.0`，保留 `3 EV` 超白余量）上施加压扩变换 $\text{compand}(x) = \sqrt{x + \text{toe}^2} - \text{toe}$（`toe = 0.01`），稳定暗部泊松噪声方差并重新量化回 `16-bit` 原地缓冲。
2. **`lmmse_diff`（Zhang-Wu 21-tap 方向性 LMMSE 维纳色差融合）**：对每个 `2×2` 晶胞内的 R 与 B 采样点，沿水平与垂直轴分别读取镜像反射补边的 `21` 个采样（`REACH = 10`），先用 5 点二阶拉普拉斯核 `[0.25, -0.5, 0.5, -0.5, 0.25]`（按奇偶符号交错解调）提取 `17` 个高频色差观测 $o_k$，再经 9 抽头高斯低通核（中心权重 `0.20416369`）求得 `9` 个平滑色差 $\tilde{o}_k$，在线统计局部信号方差 $\sigma_s^2$ 与噪声方差 $\sigma_n^2$（地板 $\epsilon = 10^{-10}$），以先验后验误差方差 $\sigma_{e,\text{axis}}^2 = \frac{\sigma_s^2 \sigma_n^2}{\sigma_s^2 + \sigma_n^2 + \epsilon}$ 完成正交维纳融合并打包为双 `i16`：

$$\hat{d}_{\text{axis}} = \mu + \frac{\sigma_s^2}{\sigma_s^2 + \sigma_n^2 + \epsilon}(o_8 - \mu)$$

$$\hat{d} = \frac{(\sigma_{e,y}^2 + \tfrac{\epsilon}{2})\hat{d}_x + (\sigma_{e,x}^2 + \tfrac{\epsilon}{2})\hat{d}_y}{\sigma_{e,x}^2 + \sigma_{e,y}^2 + \epsilon}, \qquad \sigma_{e,\text{axis}}^2 = \frac{\sigma_s^2 \sigma_n^2}{\sigma_s^2 + \sigma_n^2 + \epsilon}$$

3. **`lmmse_hcg_develop`（局部色比 HCG 高光恢复 + 延迟 `GainMap` + 矩阵打包）**：由轴向 6 邻域（近邻权重 `0.375`、远邻 `0.0625`）与对角 4 邻域重建全分辨 RGB 并逆压扩 $\text{comp} \cdot (\text{comp} + 2\,\text{toe})$ 回线性域；当任一通道踏入 `[0.88, 1.0] × clip` 削顶过渡带时，`reconstruct_hcg` 在 `9×9` 跨度（步长 2 的 `5×5` 子采样网格）内搜集未饱和邻点（`< 0.92 clip`）的平均色度比例并乘以当前像素三通道峰值亮度，平滑修复单/双通道过曝；**紧接着才双线性采样乘入延迟 DNG `GainMap`**，按 `LibRaw` `max_wb` 归一后左乘 `rgb_cam` 矩阵、叠加动态范围增益 `dr_gain` 并按 EXIF `flip` 位掩码一步写出小端 `RGBA f16`。

---

## 2. 双路线传感器域 AI 降噪（Bayer RawNIND + 富士 X-Trans Greycard）

在已插值的 RGB 域降噪无法消除解马赛克阶段跨像素扩散的低频彩斑与伪迷宫纹。PixelMaster Studio 直接在**未解马赛克的传感器原始域**部署双路线联合 AI 去马赛克降噪（权重字节数与 SHA-256 校验清单见 [模型配置清单](../../config/model-manifest.json)）：

| 技术维度 | Bayer 路线（`RawNIND` UtNet2） | 富士 X-Trans `6×6` 路线（`Greycard` Fast / Best） |
|---|---|---|
| 模型文件与精确体积 | `rawnind_bayer.onnx`（`31,056,425 B` / 31.06 MB FP32） | `xtrans-fast.onnx`（`4,959,937 B` / 4.96 MB）<br>`xtrans-best.onnx`（`20,345,043 B` / 20.35 MB） |
| 输入 → 输出张量合同 | `[1, 4, 512, 512]` RGGB → `[1, 3, 1024, 1024]` 相机 RGB | `[1, 1, 672, 672]` 单平面 → `[1, 3, 672, 672]` 相机 RGB |
| 物理噪声与增益标定 | 公共+通道+周期网格黑电平扣除（`fma` 除法余数补偿）+ `10⁶` 标称增益 64 位定点归约 | 基于 EXIF ISO 与绿通道白电平跨度的 **Anscombe VST** 有理化正变换与无偏逆变换 |
| 滤镜相位对齐与补边 | `rggb_offsets` 四相位统一映射 `[R, G1, G2, B]` + 传感器偶周期镜像反射 | `0..6 × 0..6` 36 相位穷举对齐 `XTRANS_TEMPLATE` + `stride = 3` 中心对称反射 |
| 分块步距与重叠羽化 | 半分辨 `512²` 瓦片、最大步距 `448`（最小重叠 `64` 晶胞 = 全分辨 `128 px`）`smoothstep` | `672×672`（`112×6`）瓦片 = `480×480`（`80×6`）核心 + 四周 `96 px`（`16×6`）感受野 + `64 px` 羽化 |
| 满井过曝防振铃回退 | `aux_raw_finish.wgsl` `3×3` 晶胞峰值在 `[0.96, 0.99]` 三次 Hermite 退回原始四平面 | `3×3` 原始马赛克邻域峰值在 `[0.72, 0.98]` 三次 Hermite 平滑退回原始单通道采样 |

### 2.1 Bayer 传感器：五段 GPU 辅助计算与 `RawNIND` 事务化分块推理

`rust/pm-ai/src/denoise.rs`、`rust/pm-render-contract/src/denoise.rs` 与五段 GPU 辅助着色器协同执行高保真 Bayer 联合去马赛克降噪：

1. **周期黑电平网格扣除与 IEEE-754 除法余数补偿（`aux_raw_prepare.wgsl`）**：无论传感器原始排列为 RGGB、BGGR、GRBG 或 GBRG，着色器均按 `rggb_offsets` 将 `1024×1024` 采样窗口拆解为 `[1, 4, 512, 512]` 标准 `[R, G1, G2, B]` 四平面，逐点扣除 `black + channel_black[c] + black_pattern[y % ph, x % pw]`，并通过 `q + fma(-q, denom, num) / denom` 消除 GPU 快速倒数近似指令的尾数误差，确保极暗部 `0.003` 阈值分支与参考实现逐位一致。
2. **64 位定点暗场守卫与百万倍标称增益恢复（`aux_raw_gain.wgsl`）**：`rawnind_bayer.onnx` 输出保留了约 `10⁶` 量级的标称增益。`aux_raw_gain.wgsl` 通过两级 `256` 线程工作组归约，利用双 `u32` 精确模拟 64 位定点累加校验有效晶胞信号是否跨越 `0.003 × valid_cells` 暗场门槛，进而求取各通道预测均值与输入均值之比并钳位至 `[950000.0, 1050000.0]`（暗场自动锁定 `1000000.0`），彻底杜绝夜景纯黑分块增益发散。
3. **满井高光 `[0.96, 0.99]` 防振铃回退与无缝拼块（`aux_raw_finish.wgsl` / `aux_raw_accumulate.wgsl` / `aux_raw_develop.wgsl`）**：深度卷积核跨越硬削顶高光边缘时易产生负过冲伪色。`aux_raw_finish.wgsl` 扫描周围 `3×3` RGGB 晶胞最大值 $m_{3\times 3}$，通过 `clamp(maximum * 0x1.0aaaacp+5f, 32.0, 33.0)`（其中十六进制浮点常量 `0x1.0aaaacp+5 = 100/3`）在 **`[0.96, 0.99]`** 区间构建精确三次 Hermite 权重，将过曝区无缝混回原始四平面均值 `(R, 0.5*(G1+G2), B)`；随后按 `BayerMetadata::tiles` 的最大 `448` 晶胞步距在 `64` 晶胞（全分辨 `128 px`）重叠带累加二维 `smoothstep` 权重（下限 `0.001`），最后经 `aux_raw_develop.wgsl`（及支持降噪强度滑杆混合的 `aux_raw_blend.wgsl`）完成日光白平衡、`rgb_cam` 变换与旋正。全部瓦片均绑定在携带修订纪元的 `AiTransaction` 票据下，用户切图或调参时可即刻中止并零泄漏回收显存。

### 2.2 富士 X-Trans `6×6`：36 相位对齐与物理标定 Anscombe VST

<p align="center"><img src="assets/ch02-xtrans-anscombe-tile.svg" width="100%" alt="富士 X-Trans 6x6 相位对齐、Anscombe 方差稳定变换与 672x672 整周期瓦片融合"><br><sub><i>图 2.1：富士 X-Trans 6×6 标准训练晶格与 stride=3 中心对称反射（左）、跨 ISO 物理标定 Anscombe VST 方差拉平曲线（中）及 672×672 整周期瓦片 64px 羽化剖面（右）。</i></sub></p>

富士 X-Trans `6×6` 滤镜在每个 `3×3` 子晶格内交错排布对角绿像素十字与互换的红蓝对，传统方向插值极易涂抹出“水彩画”伪影。`rust/pm-ai/src/denoise/xtrans.rs` 与 `aux_raw_xtrans_prepare.wgsl` / `aux_raw_xtrans_finish.wgsl` 构建了端到端物理标定管线：

- **`0..6 × 0..6` 36 相位自动对齐与 `stride = 3` 中心对称反射**：不同富士机身的 `ActiveArea` 与裁切偏移会使 `6×6` 周期矩阵发生任意二维循环移位。`align_xtrans_phase` 穷举全部 36 种相位偏移 `(dx, dy)`，求解出对齐 `Greycard` 标准训练模板 `XTRANS_TEMPLATE` 所需的前导补边 `pad_x = (6 - dx) % 6`、`pad_y = (6 - dy) % 6`。在画幅外边界补边时，普通步长 1 镜像反射会破坏 `6×6` 颜色拓扑；`reflect_xtrans` 严格围绕 X-Trans `3×3` 子晶格对称中心（左/上锚点 `low = (phase + 1) % 3`，右/下锚点满足 `(high - low) % 3 == 0`）执行周期反射（如图 2.1 左所示 `x = -1` 精确映射至 `x = 3`，`x = 0` 与 `x = 2` 关于 `x = 1` 对称），保证补边区域 100% 维持合法的 X-Trans 滤镜排布。
- **基于 ISO 与白电平跨度的物理标定 Anscombe 方差稳定变换（VST）**：传感器采样 $x \in [0, 1]$ 同时叠加方差正比于信号的泊松散粒噪声与恒定方差的高斯读出噪声。`AnscombeStabilizer::estimate` 读取 EXIF `ISO`（缺失时默认 `800`，归一化倍率 $k_{\text{iso}} = \text{clamp}(\text{ISO}/100, 0.5, 128)$）、绿通道有效量化跨度 $\Delta W_G = \max(W_G - B_G, 1023)$ 以及各通道相对绿通道的白平衡增益 $g_c = \text{clamp}(w_c / w_G, 0.5, 3.0)$，按传感器物理噪声模型逐通道解算散粒系数 $s_c$、读出方差 $r_c$ 与 Anscombe 偏移量 $\sigma_c$：

$$s_c = g_c \cdot \text{clamp}(1.8\times 10^{-4} k_{\text{iso}},\, 10^{-5},\, 0.04)$$

$$r_c = g_c^2 \cdot \text{clamp}\!\left(\left(\frac{2}{\Delta W_G}\sqrt{k_{\text{iso}}}\right)^2,\, 10^{-8},\, 10^{-3}\right), \qquad \sigma_c = \sqrt{\frac{3}{8}s_c^2 + r_c}$$

  随后在送入 ONNX 前执行消除大数相减误差的有理化正变换，并在网络输出后施加无偏代数逆变换：

$$d = f_{\text{VST}}(x) = \frac{2x}{\sqrt{s_c x + \sigma_c^2} + \sigma_c}$$

$$\hat{x} = f_{\text{VST}}^{-1}(d) = \frac{1}{4}s_c \max(d, 0)^2 + \sigma_c \max(d, 0)$$

  该有理化形式严格满足 $f_{\text{VST}}(0) = 0$ 且正逆往返误差 `< 1e-5`，将 `ISO 100–12800+` 全感光度下的异方差泊松-高斯混合噪声拉平为单位同方差分布（图 2.1 中），使单套轻量级权重在全感光度区间均处于最优贝叶斯去噪工作点。
- **`672×672` 整周期瓦片几何与 `3×3` 削顶高光回退**：每个 `672×672`（`112×6` 整周期）推理窗口由中央 `480×480`（`80×6`）有效输出核心与四周各 `96 px`（`16×6` 整周期）感受野护边组成；瓦片按 `480 px` 步进滑动使所有瓦片左上角恒定锁定 `XTRANS_TEMPLATE` 零相位，并在核心区内缘 `64 px` 带宽内施加下限 `0.001` 的 `smoothstep` 羽化融合。逆变换阶段同步扫描原始马赛克 `3×3` 邻域峰值，在 `[0.72, 0.98]` 区间经三次 Hermite 曲线平滑过渡，对 `>= 0.98` 的满井高光回退至原始单通道采样值，并乘入富士 `DR200`/`DR400` 隐藏曝光增益 $2^{\text{withheld\_ev}}$。

---

## 3. 物理光学矫正系统（Lensfun + Auto CA + Nikon Lens ID）

### 3.1 4,160 字节单源 ABI `OpticalCorrectionLut` 与多源策略烘焙

`rust/engine/src/optical/`（`baker.rs`、`embedded.rs`、`lensfun_provider.rs`）采用 **Strategy 模式**统一消解多来源光学档案，预烘焙为 `rust/pm-render-contract/src/optical.rs` 定义的固定 **`4,160 B`**（`48 B` 对齐头部 + `4 × 1,024 B` 径向表）单一结构 `OpticalCorrectionLut`，直接绑定至 GPU S1 `@binding(7)` 并供 CPU 逆向回溯共用：

| 字段 / 径向表槽位 | 类型与字节布局 | 物理语义、定义域与数学不变量 |
|---|---|---|
| `flags` / `auto_crop_scale` | `u32` + `f32`（`8 B`） | 位掩码（`DISTORTION \| TCA \| VIGNETTE`）与 `solve_auto_crop_scale` 二分求解的内接无黑边缩放率 `∈ [0.25, 1.0]` |
| `optical_center_px` | `[f32; 2]`（`8 B`） | 经 `SensorCropTransform` 补偿非对称传感器边距与 90° 旋转后的解码画幅像素边界光心 |
| `inv_r_dist_px` / `r_max_dist` | `f32` × 2（`8 B`） | 畸变与 TCA 归一化半径倒数及四角外扩 `1.02×` 最大采样半径（抽头 `255` 覆盖全部解码四角） |
| `inv_r_vig_px` / `r_max_vig` | `f32` × 2（`8 B`） | 独立的暗角归一化半径倒数与最大半径（兼容 DNG `WarpRectilinear` 与 `FixVignetteRadial` 不同光心） |
| `tangential` / `_pad` | `[f32; 2]` × 2（`16 B`） | 预留切向畸变槽位（当前阶段强制校验 `[0.0, 0.0]`）与 16 字节 GPU 结构体对齐填充 |
| `distortion_scale` | `[f32; 256]`（`1,024 B`） | 径向畸变反向采样倍率 $d(r) \in [0.05, 4.0]$，`+1 ULP` 护栏强制 $r \cdot d(r)$ 严格单调递增 |
| `tca_r_scale` / `tca_b_scale` | `[f32; 256]` × 2（`2,048 B`） | 红/蓝相对绿通道的横向色差径向倍率（定义域 `[0.5, 2.0]`，Auto CA 注入限幅 `[0.996, 1.004]`） |
| `vignette_gain` | `[f32; 256]`（`1,024 B`） | 线性光域乘性暗角补偿增益 `∈ [0.25, 4.0]`，滑杆强度 $k_{\text{vig}} \in [0, 2]$ 按 EV 对数线性 $g(r)^{k_{\text{vig}}}$ 混合 |

- **三级档案择优与光栅防重机制**：`Auto`（`mode = 1`）模式下自动跳过未指定手动覆盖的非 RAW 光栅图像（避免对机内已做畸变校正的直出 JPEG 重复反向拉伸）；对 RAW 按 **Sony MakerNote 内嵌表** $\rightarrow$ **DNG `OpcodeList3`（`WarpRectilinear` / `FixVignetteRadial`）** $\rightarrow$ **纯 Rust `lensfun 0.7` 校准库** 顺序择优匹配（支持外部 XML 覆盖目录，自动将 `RF35mm`、`F2.8` 等紧凑 EXIF 字符串规整为 `RF 35mm`、`f/2.8` 并补全焦段/光圈上下限）。
- **双射可逆 `+1 ULP` 单调性护栏**：`enforce_radial_monotonicity` 逐抽头检查映射半径 $r_i \cdot d_i$；若极端桶形/枕形滑杆叠加或 `f32` 舍入导致 $r_i \cdot d_i \le r_{i-1} \cdot d_{i-1} + 10^{-7}$，则按最小步长抬升并循环执行 `f32::from_bits(bits + 1)` 递增 IEEE-754 尾数最低位，确保 GPU S1 正向反投与 CPU `optical_inverse_backmap`（`48` 步极坐标二分逆映射，用于 AI 掩码对齐、液化交互与亿像素分块导出源窗口求取）在全定义域严格双射一致。

### 3.2 无配置 RAW 自动横向色差（Auto CA）估计器

当使用手动转接老镜头或校准库缺失横向色差（TCA）项时，`rust/engine/src/optical/auto_ca.rs` 直接从解码后的 `RGBA f16` 缓冲自动拟合亚像素径向色差曲线（通过自适应步距 `stride = max(max(W, H) / 1600, 1)`，45–60 MP 全画幅耗时 `< 12 ms`）：

1. **外四象限 `48×48` 降采样网格与感知域三重边缘过滤**：先对场景线性输入施加平方根感知变换（$\sqrt{v}$）平衡暗部与高光梯度权重，剔除径向力臂过短的中心区（$r_{\text{norm}} < 0.25$）；在外围 `48×48` 降采样网格块（对应原图 `(48 · stride)²` 窗口）内实施三重过滤——剔除暗部噪底（$\max < 0.04$）、剔除近饱和高光（$\max > 0.90$，防止轴向高光紫边溢色污染几何横向位移），并剔除固有高饱和色块边界（$\max - \min > 0.18 \cdot (\max + 0.05)$），仅保留绿通道径向中心差分梯度平方 $g_r^2 = (\nabla G \cdot \mathbf{u}_r)^2 \ge 8 \times 10^{-4}$ 的锐利消色差边缘。
2. **一维径向 Lucas-Kanade 亚像素位移投影**：在有效边缘点 `>= 16` 且梯度总能量 $\sum g_r^2 > 0.02$ 的分块内，沿径向单位向量 $\mathbf{u}_r$ 一阶线性化求解 R/B 相对 G 通道的原图亚像素偏移 $\Delta_c = -\text{stride} \cdot \big(\sum g_r (C - G)\big) / \sum g_r^2$，剔除 `>= 4.5 px` 的异常伪匹配并以 $w_j = \min(\sum g_r^2, 4.0)$ 赋权。
3. **岭正则化偶次多项式正规方程**：汇聚全图至少 `8` 个外围分块观测 $(r_j^2, y_{c,j}, w_j)$（其中相对倍率偏差 $y_{c,j} = \Delta_{c,j} / r_{\text{px},j}$），构建岭正则系数 $\lambda = 10^{-4}$ 的 $2 \times 2$ 加权最小二乘方程解析求解四次偶多项式：

$$\begin{bmatrix} \lambda + \sum_j w_j r_j^4 & \sum_j w_j r_j^6 \\ \sum_j w_j r_j^6 & \lambda + \sum_j w_j r_j^8 \end{bmatrix} \begin{bmatrix} c_1 \\ c_2 \end{bmatrix} = \begin{bmatrix} \sum_j w_j r_j^2 y_{c,j} \\ \sum_j w_j r_j^4 y_{c,j} \end{bmatrix}, \qquad \text{scale}_c(r) = 1 + c_1 r^2 + c_2 r^4$$

  仅当最外缘色差倍率处于合理物理光学区间 `[0.02%, 0.40%]` 时采纳该解（逐抽头限幅 `[0.996, 1.004]`），直接回填至 `OpticalCorrectionLut` 在 S1 单次重采样中消除红青/紫绿边。

### 3.3 Nikon 镜头 ID 精准消歧与跨品牌对焦点解析

- **Nikon Z / F 双制式 LensID 映射（`rust/engine/src/optical/nikon_lens_id.rs`）**：针对尼康 `.NEF` 标准 EXIF 常缺失镜头型号字符串的问题，内置完整 Z 卡口数值 ID 表（涵盖 Nikkor Z 全系、机身内置 `1.4×` 增距镜状态及副厂 Z 口协议镜头）与 F 卡口 `8` 字节十六进制复合特征码表，结合实拍焦段自动消歧并回填标准镜头名供 Lensfun 精确检索。
- **跨品牌 MakerNote 对焦点提取（`rust/engine/src/focus_point.rs`）**：直接解析 Canon（CR2 与 CR3 `uuid` 元数据盒）、Nikon（过滤手动对焦并兼容 `0100`–`0301` 相位对焦结构）、Sony、Fujifilm（RAF 偏移头）、Panasonic（RW2）、Olympus / OM SYSTEM、Leica、Adobe DNG `MakN` 私有块及 EXIF `SubjectArea`，经画幅覆盖校验与 8 种 EXIF `Orientation` 几何旋正后输出归一化 `FocusArea`（联动智能选片对焦锐度评估）。

---

## 4. 精确色彩科学、工作空间流转、XMP 互通与空间语义 AI 追色

### 4.1 Ohno (2013/2014) 黑体色温求解与 DNG `.dcp` 三光源管线

- **Ohno `1 nm` 普朗克轨迹 + 三角/抛物线混合双向求解（`rust/engine/src/wb_ohno.rs`）**：
  - 内置基于 CIE 018:2019 `1 nm` 光谱积分预计算的 `1201` 点 CIE 1960 UCS `(u, v)` 普朗克轨迹表（节点覆盖 `1000 K–20000 K` 几何步长，求解域 `1667 K–25000 K`）。
  - **正向映射（`temperature_tint_to_xy`）**：在目标 `CCT` 处以 $\pm 0.1\%$ 差分步长求取轨迹单位切向量并逆时针旋转 $90^\circ$ 得正交法线 $\mathbf{n}_\perp$，按 $\text{Duv} = \text{tint} / 3000$（滑杆 `[-100, +100]` 精确对应 $\text{Duv} \in [-0.0333, +0.0333]$）执行法向偏移后转回 CIE 1931 `xy`，送入 `s5_tone_local.wgsl` Bradford 锥体适应变换（CAT，RAW 参考白 `6500 K`）；同时对 RAW 三通道最小值 `> 0.96` 的满井像素在 `0.035` 跨度内平滑锁定中性白，防止极端色温将过曝高光染为电青或洋红。
  - **逆向吸管求解（`xy_to_temperature_tint`）**：锁定最近邻三轨迹点 $(p_0, p_1, p_2)$ 后，同步计算**三角弦长余弦投影**与**三点距离抛物线极值**：在近轨迹带（$|\text{Duv}| < 0.002$）采用三角投影彻底消除离散表格折点跳变，在远轨迹带无缝切换至抛物线极值，再沿正交法线反解 `Tint`（正逆往返误差 `< 3 K`、`< 0.25 Tint`）。
- **DNG 1.4 / 1.6 `.dcp` 三光源插值与 Sony Creative Look（`rust/engine/src/dcp/`、`aux_raw_dcp.wgsl`、`sony_look.rs`）**：
  - 纯 Rust 解析大小端（`IIRC` / `MMCR`）`.dcp` 档案：双光源按倒数色温（Mired，$1/T$）线性插值；**DNG 1.6 三光源**（`CalibrationIlluminant3`、`ColorMatrix3`、`ForwardMatrix3`、`ProfileHueSatMapData3` 及 `IlluminantData1/2/3`）将当前白平衡投射至二维色温-色调平面 $\mathbf{q}(T, \text{tint}) = \big(\min(1500/T, 1),\, 0.005 \cdot \text{tint}\big)$，按反距离平方与三次 `smoothstep` 归一化求取三光源权重 $w_i$：

$$u_i = \frac{d_i^{-2}}{\sum_{j=1}^{3} d_j^{-2}}, \qquad w_i = \frac{u_i^2 (3 - 2 u_i)}{\sum_{j=1}^{3} u_j^2 (3 - 2 u_j)}, \qquad \mathbf{M}_{\text{in}} = \mathbf{M}_{\text{XYZ(D50)}\to\text{ProPhoto}} \cdot \Big(\sum_{i=1}^{3} w_i \mathbf{F}_i\Big) \cdot \tilde{\mathbf{M}}_{\text{rgb\_cam}}^{-1}$$

  - 优先采用经 D50 白点行归一化的前向矩阵 $\mathbf{F}_i$（缺失时回退至列缩放逆 `ColorMatrix`）进入 **D50 线性 ProPhoto RGB**，顺序执行三光源插值 `ProfileHueSatMap`、`BaselineExposureOffset`（$2^{\Delta \text{EV}}$）、`ProfileLookTable` 与 `4096` 点保色相单调三次 `ProfileToneCurve`（`> 1.0` 超白斜率恒为 `1.0` 线性延伸）；`aux_raw_dcp.wgsl` 以显式 `fma(..., 0.0)` 锁定单步 IEEE-754 舍入，确保 GPU 与 CPU `apply.rs` 逐像素一致。
  - 对索尼 `.ARW`，`sony_look.rs` 直接解析机内 `SR2SubIFD`（或通过 `inv(rgb_cam_donor)` 跨机身传感器矩阵桥接外部 Donor `.ARW`），完整复现相对标准曲线逆桥接、`SSCS` 高光抑色、16 结点 1024 段环形插值 `LinearMatrix16`、128 结点 `MainGamma` 及三光源 `YCC` 色度抑制，烘焙为带 12 槽进程级缓存的 `33³` GPU 3D LUT。

### 4.2 S0 → S7 全链路工作色彩空间精确流转

PixelMaster Studio 摒弃了“单一色彩空间算到底”的妥协做法，在 S0 至导出编码的每个算子边界处严格切换至物理辐射度或人眼感知最优的工作空间：

```mermaid
flowchart LR
    S0["S0 传感器线性相机 RGB"] -->|"rgb_cam"| L65["D65 线性 sRGB (f16/f32 超白保留)"]
    L65 -->|"DCP 前向矩阵 ↔ Bradford 返回"| D50["D50 线性 ProPhoto RGB (4096点保色相曲线)"]
    D50 --> L65
    L65 -->|"S5 Bradford CAT + 线性原色校准 3x3"| ALDRT["ALDRT 渲染基 (4色相不动点) / 原生 HDR Rgba32Float"]
    ALDRT -->|"S7 sRGB OETF"| SRGB["显示域 sRGB [0, 1]"]
    SRGB -->|"3x3 + 感知曲线 LUT (offset 0/257)"| PPHSL["D50 感知域 ProPhoto (8段非对称 HSL + 护肤 Vibrance)"]
    PPHSL -->|"逆表与 ProPhoto 转 sRGB"| OKLAB["Oklab / Oklch (8色样点颜色 + 四路分级 + C1 双级二分色域拟合)"]
    OKLAB -->|"1024点区域曲线 + Master∘RGB 单调样条"| CIELAB["CIE Lab D65 (空间 AI 追色 + 4人语义护肤)"]
    CIELAB -->|"5种输入空间 6-四面体 3D LUT + PCG3D 颗粒"| EXPORT["ICC v2.1 (sRGB / Display P3 / Adobe RGB) 或 OpenEXR"]
```

从 S0 传感器采样直达最终容器封装，色彩空间流转严格遵循以下六步物理与感知契约：

1. **相机原生线性域 → D65 场景线性主干（`S0`）**：解马赛克与 HCG 高光重建均在相机原生线性通道内完成，随后乘入延迟 `GainMap` 与行归一 `rgb_cam` 矩阵进入 D65 线性 sRGB（`Rgba16Float` 或 `Rgba32Float`），全程不设 `1.0` 上限截断。
2. **D50 线性 ProPhoto 相机特性化往返（`DCP`）**：启用 `.dcp` 档案时，通过 $\tilde{\mathbf{M}}_{\text{rgb\_cam}}^{-1}$ 退回白平衡中性相机空间，再左乘三光源插值前向矩阵进入 **D50 线性 ProPhoto RGB**，顺序执行三维色相饱和度表、基准曝光偏移、Look 表与 `4096` 点 `min/max` 比例保色相曲线（`> 1.0` 斜率恒为 `1.0`），最后经 Bradford `D50 → D65` 适应矩阵回到场景线性主干。
3. **Bradford CAT、线性三原色校准与 ALDRT 影调渲染（`S5`）**：在 D65 线性域完成 Ohno 目标白点 Bradford 锥体适应与行和恒等于 `1.0` 的三原色旋转校准；高光滚降由 **ALDRT** 在专用渲染基内施加 `1.16` 对数对比度与 `{0°, 70°, 138°, 222°}` 四不动点色相流补偿，从根源消除传统逐通道 S 曲线在落日、烛光与暖肤高光处产生的黄偏；原生 HDR 导出则保留 `[0, 32.0]`（`+5 EV`）线性辐射度并拆出归一化比例通道。
4. **D50 感知域 ProPhoto 广色域混色（`S7::native`）**：进入 S7 显示域后，8 色段非对称 HSL 与自然饱和度先逆解码并映射至 **D50 ProPhoto RGB**，经正向感知 LUT（`offset = 0`）压扩后调整色相/彩度/明度，再经逆 LUT（`offset = 257`）返回，彻底规避 sRGB 窄色域边界提前削顶。
5. **Oklab 感知均匀分级与 $C^1$ 自适应色域压缩（`S7::perceptual`）**：8 色样点颜色、黑白混色与四路色轮均在正交性优异的 **Oklab / Oklch** 空间运行；任何越出线性 sRGB 立方体的高饱和色彩均经 `oklab_to_srgb_gamut` 两级各 `10` 步二分搜索平滑牵引明度与彩度，确保域内像素逐位零漂移、域外高饱和边缘无色相折断。
6. **CIE Lab 四维护肤追色、五空间 6-四面体 LUT 与广色域/HDR 交付（`S7 → Export`）**：经 `1024` 点区域曲线与 `Master ∘ R/G/B` 单调三次点曲线调制后，在 **CIE Lab (D65)** 完成空间 AI 追色四滑杆混合，再支持切换至 `sRGB / Linear / ProPhoto(γ1.8) / S-Log3 / ARRI LogC3` 五种输入空间执行 6-四面体外部 3D LUT 查表，最终由 `encode.rs` / `hdr.rs` 封装为内嵌 9 标签 **ICC v2.1** 的 `sRGB`、`Display P3`、`Adobe RGB (1998)` 光栅文件或 `100 nits` 参考白无损浮点 `OpenEXR`。

| 管线阶段与着色器 / 模块 | 精确工作色彩空间与编码态 | 核心色彩算子、变换矩阵与色域保护不变量 |
|---|---|---|
| **S0 & DCP 相机特性化**（`s0_raw_demosaic.wgsl` / `aux_raw_dcp.wgsl`） | 相机原生线性 RGB → **D50 线性 ProPhoto RGB** → **D65 线性 sRGB** | HCG 后乘入延迟 `GainMap`；DCP 在 D50 线性 ProPhoto 内完成三光源 HSV 表与 `4096` 点 `min/max` 比例保色相曲线，再经 Bradford D50→D65 返回场景线性 `RGBA f16/f32`。 |
| **S5 白平衡、原色校准与 ALDRT 影调**（`s5_tone_local.wgsl` / `s5_hdr_display.wgsl`） | **D65 线性 sRGB** ↔ **ProPhoto 感知 LUT** → **ALDRT 渲染基** | Bradford LMS 锥体适应白平衡；`Exposure / Whites / Blacks / Contrast` 在 ProPhoto 感知域按 `preserve(lo, hi)` 保色相映射且对 `keep_headroom()` 保留 `> 1.0` 线性超白；左乘行和恒为 `1.0` 的三原色校准矩阵（`[27°, 36°, 27°]` 防奇异旋转）；SDR 终段采用含 **`{0°, 70°, 138°, 222°}`** 四组色相流不动点的 **ALDRT**（对比度 `1.16`、`0.18` 中灰锚定、64 阶范数高光色度软滚降）根除高光黄偏，原生 HDR 则输出峰值 `2^max_ev`（最高 `32.0`）的线性光与归一化尺度通道。 |
| **S7 广色域 8 色段 HSL 与自然饱和度**（`s7_color_finish.wgsl::native`） | 显示 sRGB → **D50 感知域 ProPhoto RGB** → 显示 sRGB | 解码至线性 D65 后乘入 D50 ProPhoto 矩阵并查正向感知表 `preserve(pp, 0u)`；在广色域内执行带暖肤色相保护楔的 `Vibrance`、中心位于 **`{0°, 30°, 55°, 95°, 160°, 230°, 275°, 330°}`** 的非对称扇区 8 段 HSL 及全局饱和度，经逆表 `preserve(pp, 257u)` 返回，避免窄色域提前削顶。 |
| **S7 点颜色、四路分级与 $C^1$ 色域压缩**（`point_color.rs` / `s7::perceptual`） | **Oklab / Oklch** 感知均匀空间（由线性 D65 立方根 LMS 变换） | 支持最多 `8` 组三维 `(L, C, h)` 吸管色样（含 `Variance` 凝聚/发散）、`8` 色段余弦平滑黑白混色器，以及阴影/中间调/高光/全局四路色轮；越出线性 sRGB `[0, 1]³` 时，`oklab_to_srgb_gamut` 执行**双级 `2 × 10` 步二分保色相色域拟合**：域内像素逐位零漂移直通，越界像素按超调量 $\Delta C$ 以 $0.35\frac{\Delta C}{\Delta C + 0.12}$ 自适应向 $L = 0.5$ 牵引明度锚点后二次二分收敛彩度，消除纯彩度裁切造成的高亮荧光死斑。 |
| **S7 区域与点曲线、AI 追色及多空间 3D LUT**（`curves.rs` / `cube_lut.rs` / `s7`） | 显示 sRGB ↔ **CIE Lab (D65)** ↔ **5 种可选 3D LUT 空间** | `display_curve` 串联 `1024` 点 4 段参数化区域曲线与 **Master ∘ R/G/B** 级联 **Fritsch-Carlson 单调三次 Hermite 点曲线**（异号斜率置零 + $a^2 + b^2 \le 9$ 防过冲，保留分通道交叉调色表现力）；随后在 CIE Lab (D65) 执行空间 AI 追色；外部 `.cube`（`2³..=65³`）与 HaldCLUT PNG（Level `4..=16`）支持 `sRGB`、`Linear`、`ProPhoto (γ1.8, ISO 22028-2)`、`Sony S-Log3 / S-Gamut3.Cine`、`ARRI LogC3 (EI 800) / AWG3` 五种输入空间与 **6-四面体插值**；终段叠加按 `max(W, H) / 2048` 跨分辨率缩放的 `PCG3D` 精确有理高斯胶片颗粒。 |
| **广色域光栅与原生 HDR OpenEXR 导出**（`encode.rs` / `hdr.rs`） | **ICC v2.1 广色域** / **D65 线性 `Rgba32Float`** | 光栅导出先由 `256` 点精确表反线性化，经 $3\times 3$ 矩阵变换至 **sRGB IEC61966-2.1**、**Display P3**（sRGB TRC）或 **Adobe RGB (1998)**（$\gamma = 2.19921875 = 563/256$），动态封装含 `9` 个标准标签（D50 PCS `acsp`）的 **ICC v2.1** 档案嵌入 JPEG（支持 `6` 步质量二分控体积 `max_file_size_kb`）、PNG（`iCCP` + `eXIf`）、Deflate TIFF（Tag `34675`）及纯 Rust 无损 `.jxl`；`OpenEXR` 直出无损 `Rgba32Float`，写入 Rec.709/D65 色度、`100 nits` 参考白与 `pixelmasterPeakLinear`（最高 `+5 EV = 32.0`），并在落盘前硬拦截任何 `NaN` 或越界像素。 |

### 4.3 Adobe Lightroom `.xmp`（`crs:*`）参数映射与线性管线转译

`rust/engine/src/xmp_presets.rs` 基于零树分配流式 `quick_xml` 状态机解析 Adobe Camera Raw / Lightroom `.xmp` 预设（自动剥离 UTF-8 BOM 并屏蔽嵌套深度 `> 4` 的附属子对象标签），将 `crs:*` 属性与 RDF `<rdf:Seq>` 序列无损转译入模块化 `PresetGroups`：

| 模块分组 | 识别的 `crs:*` 属性与旧版回退标签 | 数值归一化与定义域钳位规则 | PixelMaster 线性/感知管线执行落点与诊断保护 |
|---|---|---|---|
| **`TONE`（基础影调与结构）** | `Exposure2012`（回退 `Exposure`）；`Contrast2012`、`Highlights2012`、`Shadows2012`、`Whites2012`、`Blacks2012`、`Clarity2012`（均回退无后缀旧名）；`Texture`、`Dehaze` | 曝光钳位 `[-5.0, +5.0] EV`；其余八项统一钳位 `[-100, +100]` | `Dehaze` 进入 S2 线性暗通道去雾；`Exposure` 在 S5 对超白像素保持 $2^{\text{EV}}$ 线性缩放、对 `[0, 1]` 执行分段 Hermite 压扩；`Highlights / Shadows` 基于图像对数亮度分位导引场调制；`Texture / Clarity` 在对数亮度金字塔上叠加多频带微反差。 |
| **`COLOR`（白平衡与原色校准）** | `Temperature`、`IncrementalTemperature`、`Tint`、`IncrementalTint`；`Vibrance`、`Saturation`；`Red/Green/BlueHue` 与 `Red/Green/BlueSaturation` | `Temperature >= 2000` 写入绝对 `kelvin ∈ [2000, 12000] K`；`< 2000` 或 `Incremental*` 写入相对偏移 `[-100, +100]`；校准六项 `[-100, +100]` | 绝对色温产出跨照片微调提示；三原色色相/饱和度在 S5 烘焙为保持中性白 `[1,1,1]` 不动的 $3\times 3$ 线性矩阵（并在 S7 联动原色 HSV 加权）；若检出 `\|ShadowTint\| > 0.5` 或外置 `CameraProfile` / `Look`，自动生成非阻断式结构化警告。 |
| **`COLOR`（8 段 HSL、黑白与分级）** | 8 色（`Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta`）`Hue/Saturation/LuminanceAdjustment*`、`ConvertToGrayscale` + `GrayMixer*`；`ColorGrade{Shadow,Midtone,Highlight,Global}{Hue,Sat,Lum}`、`ColorGradeBlending/Balance` 及旧版 `SplitToning*` | HSL 与 `GrayMixer*` `[-100, +100]`；分级色相 `rem_euclid(360°)`、饱和度 `[0, 100]`、明度 `[-100, +100]`、`Blending [0, 100]`、`Balance [-100, +100]` | 8 段 HSL 投射至 S7 D50 ProPhoto 广色域扇区；当未定义新版 `ColorGradeShadowHue` 时，自动将旧版 `SplitToningShadow*` 与 `SplitToningHighlight*` 无损折算入 Oklab 四路分级的阴影槽 `[0]` 与高光槽 `[2]`。 |
| **`CURVES`（参数化与点曲线）** | `Parametric{Shadows,Darks,Lights,Highlights}`；`Parametric{Shadow,Midtone,Highlight}Split`；`<crs:ToneCurvePV2012{,Red,Green,Blue}>`（回退 `ToneCurve*`）`<rdf:Seq><rdf:li>x, y</rdf:li>` | 区域强度 `[-100, +100]`；三分割点保留 XMP 百分数，须满足 `10 ≤ 阴影 < 中间调 < 高光 ≤ 90`，传入渲染器时再除以 `100`；点曲线 `0..255` 除以 `255.0` 归一至 `[0, 1]`、升序重排并以 `\|Δx\| < 1e-4` 去重 | 至少含 `2` 个有效结点的通道载入 `CurveBank`，由宿主预采样为 Fritsch-Carlson 单调三次样条表，在 S7 `display_curve` 中按区域曲线 → 主曲线 → 单通道曲线顺序级联求值。 |
| **`DETAIL` / `EFFECTS`（细节、颗粒与暗角）** | `Sharpness`、`Sharpen{Radius,Detail,EdgeMasking}`、`LuminanceSmoothing`、`ColorNoiseReduction`；`Grain{Amount,Size,Roughness}`；`PostCropVignette{Amount,Midpoint,Feather,Roundness}`（回退 `VignetteAmount`） | `Sharpness [0, 150]`、`Radius [0.5, 3.0]`；**`GrainSize = (v / 25.0).clamp(0.2, 4.0)`**；暗角强度/圆度 `[-100, +100]`、中点/羽化 `[0, 100]` | 降噪进入 S2 导引双边滤波，锐化进入 S5 梯度掩码细节层；颗粒在 S7 按 `max(W, H) / 2048` 动态放大粒子网格，保证 60 MP 全尺寸导出与视口预览颗粒粗细 1:1 一致。 |

### 4.4 离线空间语义 AI 追色（`SpatialColorMatchNet`）与 `<= 200 B` 统计兜底

<p align="center"><img src="assets/ch02-spatial-color-match.svg" width="100%" alt="SpatialColorMatchNet 反对称特征差分、残差 3D LUT + 双边网格与 Lab 肤色保护"><br><sub><i>图 2.2：SpatialColorMatchNet 双分支共享 MobileNetV3-Large 反对称差分架构、48 基 17³ 残差 3D LUT + 8×16×16×12 双边仿射网格切片，以及 GPU S7 CIE Lab 四维解耦与 4 人物语义肤色保护管线。</i></sub></p>

`rust/pm-ai/src/ai_color_match.rs`、`rust/engine/src/color_match.rs`、`ml/tasks/ai_color_match/arch.py` 与 `s7_color_finish.wgsl` 联合构建了兼具空间局部光影迁移能力与严格代数恒等性的离线 AI 追色系统（网络训练损失与消融规范见 [模型训练算法、架构与工程方法论](model-training.md)）：

- **双源同构预处理与 100% 权重共享编码器**：
  - `ai_color_match.onnx`（`16,776,035 B` = `16.00 MiB` 纯 FP32，导出期经 `fp64` 精确折叠全部 `Conv+BN` 层满足 `Erf = BN = IN = GN = 0`，6 线程 CPU 中位推理延迟 **`3.45 ms`**）接收两个 `[1, 3, 256, 256]` 显示域 sRGB 张量：若源图为场景线性 RAW，`decoded_to_srgb_256_nchw` 先按 S5 完全同构的曝光基准 $y_0 = 2^{-(0.7 - \text{bias})}$ 与胶片肩部曲线 $f / (0.35435542 + f)$（$f = (0.0014263709 + \text{scene})^{1.5}$）预映射至显示 sRGB，确保源图统计域与 S7 追色入口严丝合缝；参考图支持任意光栅（JPEG/PNG/TIFF/WebP 自动读取 EXIF 方向旋正）或 RAW 文件。
  - 共享 `MobileNetV3-Large` 骨干提取 `16×16`（`112 ch`）与 `8×8`（均值+标准差池化 `320 D`）特征，并在网络内部并联 `4` 类 `16×16` 语义分割头（`[skin, person_hair, sky_water, foliage_bg]`）与纯加减乘除开方实现的 **`111 D` Oklab 可微软直方图**（含 12 扇区二维色相统计与 4 类语义区域色彩锚点），汇总编码为全局风格向量 $g \in \mathbb{R}^{256}$ 与影调分层空间特征 $S \in \mathbb{R}^{96 \times 16 \times 16}$。
- **反对称特征差分与代数级 `0.0` 自参照恒等定理**：
  1. **反对称全局残差 3D LUT 头**：全局差分向量定义为 $\Delta g = W_g(g_{\text{ref}} - g_{\text{src}}) + \frac{1}{2}\big[\phi(g_{\text{src}}, g_{\text{ref}}, g_{\text{ref}} - g_{\text{src}}) - \phi(g_{\text{ref}}, g_{\text{src}}, g_{\text{src}} - g_{\text{ref}})\big] \in \mathbb{R}^{96}$，再经**无偏置**线性层 $w_{\text{lut}} = W_{\text{lut}}\Delta g \in \mathbb{R}^{48}$ 线性组合 **48 组学习基表**输出 `delta_lut [1, 17, 17, 17, 3]`（幅度包络 $0.45\tanh(\cdot)$）。宿主烘焙 $\text{clamp}(I_{17} + \Delta\text{LUT}, 0, 1)$ 后上传 GPU，由 S7 执行无对角折痕的 **6-四面体插值**得全局基底色 $c_{\text{lut}}$。
  2. **自上下文对消空间双边网格头**：对 `16×16` 空间特征执行 L2 归一化余弦交叉注意力（缩放因子 `12.0`），显式减去源图自注意力上下文 $\Delta S = \text{Attn}(S_{\text{src}}, S_{\text{ref}}) - \text{Attn}(S_{\text{src}}, S_{\text{src}})$，拼接 $\Delta g$ 送入三层**全无偏置**卷积头输出 `bilateral_grid [1, 8, 16, 16, 12]`（`8` 档亮度 $\times 16 \times 16$ 空间网格，含 $3\times 3$ 残差矩阵 $\Delta W = 0.25\tanh(\cdot)$ 与偏置 $b = 0.18\tanh(\cdot)$），在全分辨归一化坐标 $(u, v)$ 与 Rec.709 引导亮度 $Y$ 处经半像素对齐三线性切片求得候选色 $c_{\text{cand}} = \text{clamp}\big((I + \Delta W)\,c_{\text{lut}} + b,\, 0, 1\big)$。
  3. **结构级零漂移证明**：当 `source == reference` 时，$g_{\text{src}} = g_{\text{ref}} \implies \Delta g \equiv 0$ 且 $S_{\text{src}} = S_{\text{ref}} \implies \Delta S \equiv 0$；因下游投影矩阵与卷积层全部无偏置且 $\tanh(0) = 0$，网络在浮点代数层面直接输出 `delta_lut == 0` 与 `bilateral_grid == 0`，无需任何文件或像素哈希短路特判即可实现**同图自参照严格 `0.00 u8` 漂移**。
- **GPU 端 CIE Lab 四滑杆实时解耦与 4 人物语义肤色保护**：在 `s7_color_finish.wgsl::apply_color_match` 中，原图与候选色 $c_{\text{cand}}$ 均转换至 CIE Lab（D65），解耦为总强度 $s \in [0, 1]$、明度权重 $k_L \in [0, 2]$、色彩权重 $k_{ab} \in [0, 2]$ 与肤色保护 $p \in [0, 1]$ 四个零延迟实时滑杆（拖动滑杆全程 `0 ms` 重跑 ONNX）：

$$L_{\text{out}} = \text{clamp}\!\Big(L_{\text{src}} + (L_{\text{cand}} - L_{\text{src}}) \cdot s \, k_L \, (1 - 0.30 \, p \, w_{\text{skin}}),\, 0,\, 100\Big)$$

$$(a, b)_{\text{out}} = (a, b)_{\text{src}} + \big((a, b)_{\text{cand}} - (a, b)_{\text{src}}\big) \cdot s \, k_{ab} \, \big(1 - \min(1.35 \, p, 0.96) \, w_{\text{skin}}\big)$$

  其中肤色权重 $w_{\text{skin}}$ 优先按 S1 几何逆坐标合并最多 **4 个人物语义槽位**的皮肤蒙版（取 `AllSkin`、`FaceSkin`、`BodySkin`、`NeckSkin` 与 `0.90 × AllFace` 的最大值），在尚未运行人物分割时自动平滑回退至以 $(L^*, a^*, b^*) = (58, 14, 19)$ 为中心的 CIE Lab 三维肤色椭球解析模型，并将逆变换越界色交由 `oklab_to_srgb_gamut` 保色相收敛，确保强烈青橙或复古胶片色调绝不污染人物面颈肤色。
- **零像素 `<= 200 B` CIE Lab 统计兜底（`ColorMatchStats`）**：在未安装 AI 权重或导出轻量级可分享预设时，自动切换为仅 `48 B` 二进制（两位小数量化后 `<= 200 B` JSON，零参考图像素与路径留存）的统计描述子——记录 `7` 个单调 `L*` 分位数 `[2%, 10%, 25%, 50%, 75%, 90%, 98%]` 与 `(a*, b*)` 均值/标准差，结合 `[0.55, 1.65]` 色度标准差比限幅与 `tanh` 软包络（`±20 L*` / `±34 a*b*`）执行稳健色彩迁移。

---

## 5. 关键架构设计权衡与兄弟章节导航

| 设计维度 | PixelMaster 采用方案 | 放弃的传统替代方案 | 工程权衡依据与实测收益 |
|---|---|---|---|
| **RAW 解码架构** | `Rawler 0.8.0`（DNG 优先 + `DRI` 预检）+ `LibRaw`（专有 RAW 优先 & 兜底）双引擎 | 单一 `LibRaw` 或单一纯 Rust 解码器 | 兼顾 Apple ProRAW JPEG-XL `LinearRaw` DNG 与海量历史专有机身格式，并零开销规避 Samsung S24 LJPEG 16 行 `DRI` 色带故障 |
| **DNG `GainMap` 时机** | 逆向剥离尾部全幅乘性 `GainMap`，严格推迟至 HCG 高光恢复之后求值 | 解马赛克前按序直接将 `GainMap` 乘入原始马赛克 | 保持满井饱和像素在 HCG 阶段的真实统一削顶包络，彻底消除大倍率暗角补偿诱发的洋红高光伪色 |
| **X-Trans AI 降噪域** | 36 相位对齐 + ISO 物理标定 Anscombe VST 单通道联合去马赛克降噪 | 先传统插值解马赛克再在 RGB 域降噪 | 从源头阻断 `6×6` 插值扩散出的水彩迷宫纹；物理 VST 令单套权重跨 `ISO 100–12800+` 恒定维持单位方差最优去噪 |
| **光学矫正与色差** | `4,160 B` 256 抽头 `+1 ULP` 单调 `OpticalCorrectionLut` + `48×48` 块 Auto CA 岭回归 | 着色器内实时分支求值多模型高阶畸变 / 无档案时放弃去紫边 | S1 着色器零分支一次查表且与 CPU `48` 步二分逆映射严格双射；无配置转接老镜头 `< 12 ms` 自动消除横向色差 |
| **色温与多空间调色** | CIE 018:2019 `1 nm` 1201 点 Ohno 正交求解 + ALDRT / ProPhoto / Oklab / Lab 按阶段分工 | 经验多项式色温轴 + 单一显示 sRGB 空间全程调色 | 消除极端冷暖调下的绿品红串扰；兼顾 `+5 EV` 线性高光滚降、广色域 HSL 防削顶与 Oklab $C^1$ 双级二分无死斑色域压缩 |
| **参考图 AI 追色** | 反对称差分驱动 48 基 `17³` 残差 LUT + `8×16×16×12` 双边网格 + Lab 四维护肤解耦 | 全分辨率端到端图像生成网或纯全局直方图匹配 | `3.45 ms` 推理即可赋予亿像素成片零伪影局部光影迁移、4 人物语义肤色保护、零延迟滑杆解耦与代数级自参照 `0.0` 漂移 |

### 兄弟章节导航

- [工作区架构、单源 WGSL ABI 与无头 SDK 设计](architecture.md)
- [零回读 Direct-GPU 实时渲染、S0–S7 计算图与亿像素受限显存导出](gpu-rendering-and-export.md)
- [多模态多人配准与 512px 测地距离语义蒙版系统](multi-person-and-masking.md)
- [模型训练算法、架构与工程方法论](model-training.md)
- [模型配置与 SHA-256 校验清单](../../config/model-manifest.json)
