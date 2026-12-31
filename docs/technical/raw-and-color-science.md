# 双引擎场景线性 RAW 解码、AI 联合去马赛克降噪、光学矫正与色彩科学

现代商业摄影暗房面临四重底层技术挑战：**异构 RAW 容器碎片化**（Apple ProRAW JPEG-XL DNG、计算摄影 DNG 1.6 `OpcodeList2` 空间增益表与部分安卓旗舰无损 JPEG 异常重启标记并存）、**高感传感器噪声与伪色耦合**（传统“先插值去马赛克、后 RGB 降噪”会将单点光子散粒噪声扩散为跨像素迷宫纹与富士 X-Trans 紫绿伪色）、**无档案镜头色差与色温串扰**（手动转接老镜头缺失校准配置、经验多项式色温轴在大跨度调节时引发绿品红偏移），以及**参考图追色的黑盒失真**（端到端生成网络在同图自参照时亦会产生色阶漂移，且缺乏肤色保护与影调解耦控制）。

PixelMaster Studio 在 `pm-engine`、`pm-gpu-engine` 与 `pm-ai` 三层原生 Rust 工作区内构建了从传感器原始光子计数直达广色域 ICC / HDR OpenEXR 输出的全链路场景线性色彩引擎。

> [!IMPORTANT]
> **核心技术壁垒速览**
> 1. **全链路 `RGBA f16` 场景线性无损色彩主干**：RAW 解码后全程运行于 D65 场景线性浮点空间（原生 HDR 导出自动升维至 `Rgba32Float`，保留最高 `+5 EV` 即 `32.0` 倍漫反射白的高光动态余量），彻底杜绝早期 Gamma 截断造成的高光死白与色相扭曲。
> 2. **`Rawler 0.8 + LibRaw` 双解码协同与延迟 `GainMap` 求值**：无缝覆盖专有相机 RAW、Apple ProRAW JPEG-XL `LinearRaw` DNG 与 Samsung Galaxy S24 LJPEG 16 行 `DRI` 异常流自动回退；逆序剥离全幅乘性 `GainMap` 并推迟至高光重建（HCG）之后求值，防止暗角增益提前压低饱和像素而破坏过曝检测。
> 3. **Bayer + 富士 X-Trans `6×6` 双路线传感器域联合 AI 去马赛克降噪**：Bayer 路线以四平面黑电平归一化 RGGB 运行 `RawNIND`（UtNet2）；富士 X-Trans 路线通过 `0..6 × 0..6` 36 相位自动对齐、基于 ISO 与白电平物理标定的 **Anscombe 方差稳定变换（VST）** 与 `96 px` 整周期重叠拼块，一步完成去马赛克与泊松-高斯降噪。
> 4. **Ohno (2013/2014) 1nm 普朗克轨迹双向精确色温求解**：内置 CIE 018:2019 `1201` 点 CIE 1960 UCS `(u, v)` 黑体轨迹表，结合近轨迹三角余弦投影与远轨迹抛物线极值混合插值，实现微秒级正交 `CCT / Tint` 双向可逆求解（往返误差 `< 3 K`、`< 0.25 Tint`）。
> 5. **多源融合 256 抽头光学矫正与无档案镜头 Auto CA 拟合**：预烘焙机身内嵌表与纯 Rust `lensfun` 至严格单调的 `OpticalCorrectionLut`；对无配置镜头自动在外四象限采样高对比中性边缘，经径向亚像素位移投影拟合正则化偶次多项式消除紫绿边。
> 6. **结构级自参照严格 `0.0` 漂移的空间语义 AI 追色**：双输入共享编码器以特征差分 `(feat_ref - feat_src)` 驱动 48 基 `17³` 残差 3D LUT 与 `8×16×16×12` 双边仿射网格，代数保证同图自参照恒等 `0.0`，并在 GPU 端提供 CIE Lab 四维解耦、AI 肤色保护与 `<= 200 B` 零像素统计兜底。

---

## 1. 双引擎 RAW 解码、DNG Stage-2 与原生 GPU 去马赛克

### 1.1 场景线性 RAW 至广色域输出全链路管线

```mermaid
flowchart LR
    IN["RAW / DNG 源文件"] --> ROUTER{"双解码分流器 (raw.rs / rawler_loader.rs)"}
    ROUTER -->|".dng 优先 (JXL / LinearRaw)"| RAWLER["Rawler 0.8 (ActiveArea 相位补偿 + DRI 守卫)"]
    ROUTER -->|"专有 RAW 优先 / DRI 回退"| LIBRAW["系统 LibRaw (独立实例无锁并发 unpack)"]
    RAWLER --> DEFECT["传感器死点与 8x 热噪修复 (sensor_defects.rs)"]
    LIBRAW --> DEFECT
    DEFECT --> ST2PRE["DNG OpcodeList2 前置算子 (dng_stage2.rs)"]
    ST2PRE --> DEMOSAIC{"传感器解马赛克与 AI 降噪路由"}
    DEMOSAIC -->|"标准 Bayer 快速路径"| S0GPU["GPU 21-tap LMMSE + HCG (s0_raw_demosaic.wgsl)"]
    DEMOSAIC -->|"Bayer AI 降噪"| RAWNIND["RawNIND 4平面 UtNet2 (denoise.rs)"]
    DEMOSAIC -->|"X-Trans 6x6 AI 降噪"| XTRANS["36相位对齐 + Anscombe VST Greycard (xtrans.rs)"]
    S0GPU --> GAIN["HCG 后延迟 GainMap + rgb_cam 矩阵"]
    RAWNIND --> GAIN
    XTRANS --> GAIN
    GAIN --> F16["紧致小端 RGBA f16 场景线性缓冲"]
    F16 --> S1OPT["S1 256-tap 光学反投与 Auto CA (OpticalCorrectionLut)"]
    S1OPT --> S5TONE["DCP 三光源插值 + Ohno WB + S5 ALDRT 影调"]
    S5TONE --> S7COLOR["S7 Oklab 点颜色 + 空间 AI 追色 + 多空间 3D LUT"]
    S7COLOR --> OUT["sRGB / Display P3 / Adobe RGB / JXL / HDR EXR"]
```

### 1.2 `Rawler 0.8 + LibRaw` 协同分流策略与异常流保护

单一解码后端无法同时兼顾最新计算摄影 DNG 编码与海量历史专有相机格式。`rust/engine/src/raw.rs` 与 `rust/engine/src/rawler_loader.rs` 按容器特征实施双向互补分流：

| 输入源类型 / 异常工况 | 主解码路径 | 回退路径 | 关键一致性与安全防护机制 |
|---|---|---|---|
| 标准 Bayer / X-Trans `.dng` | `Rawler 0.8.0` | `LibRaw` | `catch_unwind` 崩溃隔离；尺寸包络校验（单边 `<= 32768`、总像素 `<= 300 MP`）；`start_patterns_at_sensor_corner` 修正 `ActiveArea` CFA 与黑电平相位 |
| Apple ProRAW JPEG-XL / `LinearRaw` `.dng` | `Rawler 0.8.0` | — | 原生解码 3 通道整数/浮点 `LinearRaw`，保留 `BaselineExposure` 动态余量并对接延迟 `GainMap` |
| Samsung Galaxy S24 LJPEG `.dng`（16 行 `DRI`） | `check_dng_dri_safety` 拦截 | `LibRaw` | 预扫 Strip/Tile 头部至 `SOS (0xFF 0xDA)`，检出非零 `DRI (0xFF 0xDD)` 即刻切换 `LibRaw`，规避 `RSTn` 预测器未复位导致的水平色带 |
| 专有相机 RAW（`.ARW`/`.CR3`/`.NEF`/`.RAF` 等） | 系统 `LibRaw`（`bindgen`） | `Rawler 0.8.0` | 每次调用独占栈上 `RawHandle` 实现无锁多线程并发；禁用外置 `RawSpeed`/`DNG SDK`；锁定单帧 `512 MiB` 内存封顶 |

在裁剪有效成像区（`DefaultCropOrigin` / `DefaultCropSize`）时，解码器同步对 Bayer `2×2` 或 X-Trans `6×6` 周期执行模运算相位平移，确保交付给下游的 `RawMosaic` 在 `(0, 0)` 坐标处具备逐像素精确的滤镜相位。

### 1.3 传感器坏点检测修复与 DNG 1.4/1.6 `OpcodeList2` 延迟求值

在原始采样进入去马赛克或神经网络前，引擎在单平面传感器域完成两项关键物理预处理：

- **死点与 `8×` 同相位热噪点边缘感知修复（`rust/engine/src/sensor_defects.rs`）**：
  1. `find_all_defects` 并行定位采样值严格为 `0` 的死点，以及满足 darktable 判据的热噪点——扣除黑电平归一化后信号 `> 0.05`，且亮度高于 `20` 邻域搜索锁定的最近 `4` 个同 CFA 通道邻点均达 `8` 倍以上（Bayer `G1` 与 `G2` 按奇偶行拆分为独立通道 `1` 与 `3`，防止高反差水平边缘误触发）。
  2. `repair_mosaic_defects` 建立 `u64` 压缩坏点位图阻断坏点互读，沿 `REPAIR_PAIRS` 的 `12` 组中心对称方向采样健康同色像素对 $(a_k, b_k)$，按距离 $d_k$ 与反梯度加权完成 RawTherapee 风格边缘保持插值：

$$\hat{v} = \frac{\sum_{k=1}^{12} w_k (a_k + b_k)}{2 \sum_{k=1}^{12} w_k}, \qquad w_k = \frac{1}{d_k \cdot \big(|a_k - b_k| + 1/65535\big)}$$

- **DNG `OpcodeList2` 解析与 HCG 后延迟 `GainMap`（`rust/engine/src/dng_stage2.rs`）**：
  - 完整支持大端序 DNG 1.4/1.6 Stage-2 算子（版本上限 `0x0104_0000`，逐个校验 `Region` 边界、间距 `row_pitch`/`col_pitch` 与有限浮点数）：

| Opcode ID | 算子名称 | 参数结构与数值求值方式 | 求值阶段（HCG 前 / 后） |
|---|---|---|---|
| `7` | `MapTable` | `u16` 查找表，在 `[0, 1]` 归一化域按 `65535` 刻度执行一维线性插值 | HCG 前（仅 `recorded < 1.0`） |
| `8` | `MapPolynomial` | 最高 `8` 阶 `f64` 系数，按 Horner 秦九韶法则求值后转回 `f32` | HCG 前（仅 `recorded < 1.0`） |
| `9` | `GainMap` | 二维网格 `points × spacing × origin × planes` `f32` 双线性空间增益 | 尾部覆盖全幅边缘时**延迟至 HCG 后** |
| `10` / `11` | `DeltaPerRow` / `DeltaPerColumn` | 按 `row_pitch` / `col_pitch` 步进的逐行或逐列加性 `f32` 偏置补偿 | HCG 前（仅 `recorded < 1.0`） |
| `12` / `13` | `ScalePerRow` / `ScalePerColumn` | 按 `row_pitch` / `col_pitch` 步进的逐行或逐列乘性 `f32` 增益补偿 | HCG 前（保持尾部可交换性判定） |

  - **逆序可交换性剥离**：移动端与微单 DNG 常在 `OpcodeList2` 末尾附带大倍率暗角与色彩阴影补偿 `GainMap`。若在去马赛克前直接乘入原始马赛克，空间变化的增益会扭曲满井饱和（`1.0`）像素的削顶包络，导致高光重建（HCG）漏判过曝区并残留洋红伪色。`Stage2Corrections::parse` 从列表尾部逆向扫描，将所有满足乘性可交换且覆盖全幅边缘（`reaches_edges`）的 `GainMap` 剥离至 `deferred_gains`；前置算子仅作用于未饱和采样（`recorded < 1.0`），而 `deferred_gains` 严格推迟至 **HCG 高光恢复之后**求值。

### 1.4 原生 GPU 21 抽头 LMMSE 去马赛克与高光重建

标准 Bayer 快速路径由 `rust/pm-gpu-engine/src/passes/s0_raw_demosaic.rs` 驱动 `rust/pm-gpu-engine/src/shaders/s0_raw_demosaic.wgsl` 的三趟 `wgpu` Compute Pass 完成：

1. **`lmmse_encode`（压扩抑噪编码）**：解包 `u32` 中的成对 `u16` 原始采样，扣除四通道黑电平并乘以最小通道归一化的日光白平衡，随后施加带脚趾平方根压扩 $\text{compand}(x) = \sqrt{x + \text{toe}^2} - \text{toe}$（`toe = 0.01`、`range_max = 8.0`），在稳定暗部散粒噪声方差的同时保留 `3 EV` 线性高光余量。
2. **`lmmse_diff`（Zhang-Wu 21-tap 方向性 LMMSE 色差估计）**：对每个 `2×2` 晶胞的 R 与 B 采样点，沿水平与垂直方向分别读取镜像补边的 `21` 个采样（`REACH = 10`），先通过 5 点二阶拉普拉斯算子提取 `17` 个高频色差观测 $o_k$，再经 9 抽头高斯低通滤波求得平滑色差 $\tilde{o}_k$，在线统计局部信号方差 $\sigma_s^2$ 与噪声方差 $\sigma_n^2$ 并执行正交维纳融合：

$$\hat{d}_{\text{axis}} = \mu + \frac{\sigma_s^2}{\sigma_s^2 + \sigma_n^2 + \epsilon}(o_8 - \mu), \qquad \hat{d} = \frac{(\sigma_{e,y}^2 + \tfrac{\epsilon}{2})\hat{d}_x + (\sigma_{e,x}^2 + \tfrac{\epsilon}{2})\hat{d}_y}{\sigma_{e,x}^2 + \sigma_{e,y}^2 + \epsilon}$$

3. **`lmmse_hcg_develop`（HCG 高光恢复 + 延迟 `GainMap` + 矩阵输出）**：由轴向 6 邻域与对角 4 邻域重建全分辨 RGB 并逆压扩回线性域；当像素踏入 `[0.88, 1.0] × clip` 削顶区时，`reconstruct_hcg` 在 `5×5`（步长 2）邻域搜集未削顶像素（`< 0.92 clip`）的平均色度比例乘以局部三通道峰值亮度平滑修复单通道过曝；**随后才乘以双线性采样的延迟 DNG `GainMap`**、左乘 `rgb_cam` 矩阵并按 EXIF 翻转一步打包输出 `RGBA f16`。

---

## 2. 双路线传感器域 AI 降噪（Bayer RawNIND + 富士 X-Trans Greycard）

后期在已插值的 RGB 图像上降噪无法挽回插值阶段扩散的低频彩斑。PixelMaster Studio 直接在**未解马赛克的传感器原始域**部署双路线联合 AI 去马赛克降噪（模型清单与 SHA-256 签名见 [模型配置清单](../../config/model-manifest.json)）：

| 技术指标 | Bayer 路线（`RawNIND` UtNet2） | 富士 X-Trans `6×6` 路线（`Greycard` Fast / Best） |
|---|---|---|
| 模型文件与规格 | `rawnind_bayer.onnx`（31.06 MB FP32） | `xtrans-fast.onnx`（4.96 MB）/ `xtrans-best.onnx`（20.35 MB） |
| 输入 → 输出张量 | `[1, 4, 512, 512]` RGGB → `[1, 3, 1024, 1024]` 相机 RGB | `[1, 1, 672, 672]` 单平面 → `[1, 3, 672, 672]` 相机 RGB |
| 物理噪声归一化 | 公共+通道+周期网格黑电平精确扣除（`fma` 余数补偿） | ISO 与白电平物理标定 **Anscombe VST** 正逆无偏变换 |
| 相位对齐与补边 | `rggb_offsets` 四相位归一 + 传感器边界镜像反射 | `0..6 × 0..6` 36 相位对齐 + `stride = 3` 中心对称反射 |
| 分块重叠与羽化 | 半分辨 `64 px`（全分辨 `128 px`）`smoothstep` 累加 | 核心 `480×480` + `96 px`（`16×6` 整周期）重叠 + `64 px` 羽化 |
| 过曝高光回退 | `aux_raw_finish.wgsl` `3×3` 邻域三次平滑混回原始四平面 | `>= 0.98` 过曝高光 `3×3` 邻域 `[0.72, 0.98]` 三次平滑回退 |

### 2.1 Bayer 传感器：四平面 `RawNIND` 分块重叠推理

`rust/pm-ai/src/denoise.rs` 协同四段 GPU 辅助着色器实现高保真 Bayer 联合去马赛克降噪：

- **黑电平周期网格扣除与 RGGB 归一（`rust/pm-gpu-engine/src/shaders/aux_raw_prepare.wgsl`）**：无论机身原始排列为 RGGB、BGGR、GRBG 还是 GBRG，着色器均按 `BayerRaw::rggb_offsets` 将 `1024×1024` 传感器块拆解为 `[1, 4, 512, 512]` 标准 `[R, G1, G2, B]` 平面，逐点扣除 `black + channel_black[c] + black_pattern[y % ph, x % pw]`，并以 `q + fma(-q, denom, num) / denom` 修正 GPU 快速除法近似误差，保留暗部极微弱光子梯度。
- **满井高光防振铃与无缝融合（`aux_raw_finish.wgsl` / `aux_raw_accumulate.wgsl` / `aux_raw_develop.wgsl`）**：`UtNet2` 卷积核跨越硬削顶高光边界时易产生负过冲伪色。`aux_raw_finish.wgsl` 在还原标称增益的同时统计周围 `3×3` RGGB 晶胞峰值，在逼近满井 `1.0` 时经三次 Hermite 曲线无缝退回原始四平面均值 `(R, 0.5*(G1+G2), B)`；随后由 `aux_raw_accumulate.wgsl` 在重叠带施加 `64 px` `smoothstep` 权重累加，最后经 `aux_raw_develop.wgsl` 完成日光白平衡、`rgb_cam` 色彩变换与方向校正。全过程封装于受修订号保护的 `AiTransaction` 中，支持切图或调参时即刻中止回收。

### 2.2 富士 X-Trans `6×6`：36 相位对齐与物理标定 Anscombe VST

富士 X-Trans `6×6` 非周期滤镜在每个 `3×3` 子块内交错布置对角绿像素十字与红蓝对，极易在传统插值下出现水彩涂抹感。`rust/pm-ai/src/denoise/xtrans.rs` 与 `aux_raw_xtrans_prepare.wgsl` / `aux_raw_xtrans_finish.wgsl` 构建了专用的物理标定推理管线：

- **`0..6 × 0..6` 36 相位自动对齐与 `stride = 3` 中心对称反射**：不同富士机身的有效窗口裁剪会导致 `6×6` 滤镜矩阵发生任意二维循环移位。`align_xtrans_phase` 自动穷举 36 种偏移，求解出对齐标准训练模板 `XTRANS_TEMPLATE` 所需的精确前导补边 `(pad_x, pad_y)`；画幅外边界采用围绕 X-Trans `3×3` 子晶格对称中心（起始锚点 `low = (phase + 1) % 3`，跨度满足 `stride = 3` 周期约束）的反射函数 `reflect_xtrans`，确保镜像补边区不破坏任何红绿蓝局部拓扑关系。
- **基于 ISO 与白电平物理标定的 Anscombe 方差稳定变换（VST）**：传感器原始信号同时携带方差正比于光强的泊松散粒噪声与恒定方差的高斯读出噪声。`AnscombeStabilizer::estimate` 读取拍摄 `ISO`（$k_{\text{iso}} = \text{clamp}(\text{ISO}/100, 0.5, 128)$）、绿通道有效白电平跨度 $W - B$ 及各通道相对白平衡增益 $g_c = \text{clamp}(w_c / w_G, 0.5, 3.0)$，按物理噪声模型标定散粒项 $s_c = g_c \cdot \text{clamp}(1.8\times 10^{-4} k_{\text{iso}}, 10^{-5}, 0.04)$ 与偏移项 $\sigma_c = \sqrt{\frac{3}{8}s_c^2 + r_c}$，执行有理化正变换与无偏逆变换：

$$d = f_{\text{VST}}(x) = \frac{2x}{\sqrt{s_c x + \sigma_c^2} + \sigma_c}, \qquad \hat{x} = f_{\text{VST}}^{-1}(d) = \frac{1}{4}s_c \max(d, 0)^2 + \sigma_c \max(d, 0)$$

  该有理化公式满足 $f_{\text{VST}}(0) = 0$ 且消除了大数相减精度损失（正逆往返误差 `< 1e-5`），将全感光度范围的异方差混合噪声统一拉平为同方差高斯近似分布。
- **整周期分块几何与过曝高光 `3×3` 回退**：

```text
|<-------------------------- 672 px 推理瓦片 (112 × 6 整周期) -------------------------->|
|<- 96 px (16×6) 重叠 ->|<---------- 480 px (80×6) 核心区 ---------->|<- 96 px 重叠 ->|
                        |<-- 64 px smoothstep 羽化带 (下限 0.001) -->|
```

  `96 px = 16 × 6` 整周期外扩使每个瓦片左上角恒定锁定 `XTRANS_TEMPLATE` 零相位，`64 px` 二维 `smoothstep` 权重彻底消除分块接缝；逆变换阶段扫描原始马赛克 `3×3` 邻域峰值 $m_{3\times 3}$，在 `[0.72, 0.98]` 区间平滑过渡，对 `>= 0.98` 削顶高光回退至原始单通道采样值，并自动恢复富士 `DR200` / `DR400` 隐藏动态范围增益（$2^{\text{withheld\_ev}}$）。

---

## 3. 物理光学矫正系统（Lensfun + Auto CA + Nikon Lens ID）

### 3.1 多源策略预烘焙 `OpticalCorrectionLut`

`rust/engine/src/optical/`（`mod.rs`、`baker.rs`、`lensfun_provider.rs`）通过 **Strategy 模式**统一消解多来源光学档案，预烘焙为 `pm-render-contract` 定义的单一 `256` 抽头径向结构 `OpticalCorrectionLut`：

| 字段 / 曲线槽位 | 类型与维度 | 物理语义与不变量约束 |
|---|---|---|
| `optical_center_px` | `[f32; 2]` | 经 `SensorCropTransform` 补偿传感器裁切偏移后的解码画幅像素光心 |
| `inv_r_dist_px` / `r_max_dist` | `f32` / `f32` | 全画幅半对角线倒数归一化比例与四角外扩 `1.02×` 最大采样半径 |
| `distortion_scale` | `[f32; 256]` | 径向畸变反向采样倍率，经 `+1 ULP` 护栏强制 $r \cdot d(r)$ 严格单调递增 |
| `tca_r_scale` / `tca_b_scale` | `[f32; 256]` × 2 | 红/蓝通道相对绿通道的横向色差径向倍率（Auto CA 回填区间 `[0.996, 1.004]`） |
| `vignette_gain` | `[f32; 256]` | 线性光域暗角补偿增益，滑杆强度 $k_{\text{vig}} \in [0, 2]$ 在 EV 对数域按 $g(r)^{k_{\text{vig}}}$ 混合 |
| `auto_crop_scale` | `f32` | `solve_auto_crop_scale` 自动求解的内接无黑边中心缩放倍率 |

- **三级档案择优与光栅防重机制**：`Auto` 模式下默认跳过非 RAW 光栅图像（避免对机内已做畸变校正的直出 JPEG 重复反向拉伸），对 RAW 依次匹配 **Sony MakerNote 内嵌表** $\rightarrow$ **DNG `OpcodeList3`（`WarpRectilinear` / `FixVignetteRadial`）** $\rightarrow$ **纯 Rust `lensfun 0.7` 校准库**（支持外部 XML 目录覆盖，并自动把 `RF35mm`、`F2.8` 等紧凑 EXIF 字符串标准化为 `RF 35mm`、`f/2.8` 并补全焦段上下限）。
- **双射可逆 `+1 ULP` 单调性护栏**：`enforce_radial_monotonicity` 逐抽头检查映射半径 $r_i \cdot d_i$；若极端桶形/枕形滑杆叠加或 `f32` 舍入导致 $r_i \cdot d_i \le r_{i-1} \cdot d_{i-1} + 10^{-7}$，则按最小步长抬升并用 `f32::from_bits(bits + 1)` 递增尾数最低位，确保 GPU S1 反向采样与分块导出源窗口逆映射严格双射可逆。

### 3.2 无配置 RAW 自动横向色差（Auto CA）估计器

当使用手动转接镜头或档案库缺失横向色差（TCA）校准项时，`rust/engine/src/optical/auto_ca.rs` 自动从解码后的 `RGBA f16` 图像中直接拟合亚像素径向色差曲线（45–60 MP 全画幅自适应步进降采样耗时 `< 12 ms`）：

1. **外四象限高对比中性边缘采样**：剔除径向力臂不足的中心圆（$r_{\text{norm}} < 0.25$），在外围网格分块（对应原图外四象限 `64×64` 级观测窗口）内实施三重过滤——排除暗部噪底（$\max < 0.04$）、排除近饱和高光（$\max > 0.90$，防止高光紫边溢色污染几何位移估计），并排除固有高饱和色块交界（$\max - \min > 0.18 \cdot (\max + 0.05)$），仅收集绿通道径向梯度平方 $g_r^2 = (\nabla G \cdot \mathbf{u}_r)^2 \ge 8 \times 10^{-4}$ 的中性锐利边缘。
2. **径向亚像素 R/G 与 B/G 位移投影**：在有效边缘点 `>= 16` 且梯度能量 $\sum g_r^2 > 0.02$ 的分块内，利用一维径向 Lucas-Kanade 线性化直接求解 R 与 B 相对 G 通道的亚像素径向偏移 $\Delta_c = -\text{stride} \cdot (\sum g_r (C - G)) / \sum g_r^2$，剔除 `>= 4.5 px` 伪匹配并以 $w_j = \min(\sum g_r^2, 4.0)$ 赋权。
3. **正则化偶次多项式拟合**：汇聚全图至少 `8` 个外围分块观测 $(r_j^2, y_{c,j}, w_j)$（其中 $y_{c,j} = \Delta_{c,j} / r_{\text{px},j}$），建立岭正则系数 $\lambda = 10^{-4}$ 的 $2 \times 2$ 加权最小二乘正规方程求解偶次光学倍率曲线：

$$\begin{bmatrix} \lambda + \sum_j w_j r_j^4 & \sum_j w_j r_j^6 \\ \sum_j w_j r_j^6 & \lambda + \sum_j w_j r_j^8 \end{bmatrix} \begin{bmatrix} c_1 \\ c_2 \end{bmatrix} = \begin{bmatrix} \sum_j w_j r_j^2 y_{c,j} \\ \sum_j w_j r_j^4 y_{c,j} \end{bmatrix}, \qquad \text{scale}_c(r) = 1 + c_1 r^2 + c_2 r^4$$

  仅当最外缘相对倍率落在合理物理区间 `[0.02%, 0.40%]` 时采纳该解（限幅 `[0.996, 1.004]`），无缝注入 `OpticalCorrectionLut` 在 S1 一次重采样中彻底消除边缘红青/紫绿伪影。

### 3.3 Nikon 镜头 ID 精准匹配与跨品牌对焦点解析

- **Nikon Z / F 双制式 LensID 映射（`rust/engine/src/optical/nikon_lens_id.rs`）**：针对尼康 NEF 标准 EXIF 常缺失镜头名称的问题，内置完整 Z 卡口数值 ID 表（含 Nikkor Z 全系、机身 `1.4×` 增距镜状态与副厂 Z 口镜头）及 F 卡口 `8` 字节十六进制复合特征码表，结合当前焦段自动消歧并回填标准镜头名供 Lensfun 检索。
- **跨品牌 MakerNote 对焦点提取（`rust/engine/src/focus_point.rs`）**：直接解析 Canon（CR2 与 CR3 `uuid` 元数据盒）、Nikon（过滤手动对焦并兼容 `0100`–`0301` 相位对焦记录）、Sony、Fujifilm（RAF 偏移头）、Panasonic（RW2）、Olympus / OM SYSTEM、Leica、Adobe DNG `MakN` 私有块及 EXIF `SubjectArea`，经画幅覆盖校验与 8 种 EXIF `Orientation` 旋正后输出归一化 `FocusArea`。

---

## 4. 精确色彩科学、XMP 生态互通与空间语义 AI 追色

### 4.1 Ohno (2013/2014) 黑体色温求解与 DNG `.dcp` 多光源管线

- **Ohno 普朗克轨迹 + 抛物线/三角混合 CCT/Tint 双向求解（`rust/engine/src/wb_ohno.rs`）**：
  - 内置基于 CIE 018:2019 `1 nm` 光谱积分构建的 `1201` 点 CIE 1960 UCS `(u, v)` 普朗克轨迹表（`1000 K–20000 K` 几何步长节点，求解范围 `1667 K–25000 K`）。
  - **正向映射**：在目标 `CCT` 处数值差分求取轨迹切线并旋转 $90^\circ$ 得单位正交法线 $\mathbf{n}$，按 $\Delta_{uv} = \text{tint} / 3000$（`[-100, +100]` 精确对应 $\text{Duv} \in [-0.0333, +0.0333]$）偏移后转回 CIE 1931 `xy` 送入 `s5_tone_local.wgsl` Bradford 锥体适应矩阵（CAT）；同时对 RAW 三通道均 `> 0.96` 的满井削顶像素执行平滑中性锁白，避免极端白平衡将过曝高光染为电青或洋红。
  - **逆向吸管求解**：锁定最近邻三节点 $(p_0, p_1, p_2)$ 后，并行求解**三角弦长余弦投影**与**三点距离抛物线极值**：在近轨迹带（$|\text{Duv}| < 0.002$）采用三角投影消除离散节点折点误差，在远轨迹带无缝切换至抛物线极值，再沿正交法向量反解 `Tint`。
- **DNG 1.4 / 1.6 `.dcp` 三光源插值与 Sony Creative Look（`rust/engine/src/dcp/`、`aux_raw_dcp.wgsl`、`sony_look.rs`）**：
  - 纯 Rust 解析大小端（`IIRC` / `MMCR`）`.dcp` 档案：双光源按倒数色温（Mired，$1/T$）线性插值；**DNG 1.6 三光源**（`CalibrationIlluminant3`、`ColorMatrix3`、`ForwardMatrix3`、`ProfileHueSatMapData3` 及自定义 `IlluminantData1/2/3`）将当前色温与色调投射至二维坐标 $\mathbf{q}(T, \text{tint}) = \big(\min(1500/T, 1),\, 0.005 \cdot \text{tint}\big)$，计算到三校准光源的距离平方 $d_i^2 = \lVert \mathbf{q} - \mathbf{q}_i \rVert_2^2$ 并经三次 `smoothstep` 归一化：

$$u_i = \frac{d_i^{-2}}{\sum_{j=1}^{3} d_j^{-2}}, \qquad w_i = \frac{u_i^2 (3 - 2 u_i)}{\sum_{j=1}^{3} u_j^2 (3 - 2 u_j)}, \qquad \mathbf{M}_{\text{in}} = \mathbf{M}_{\text{XYZ(D50)}\to\text{ProPhoto}} \cdot \Big(\sum_{i=1}^{3} w_i \mathbf{F}_i\Big) \cdot \tilde{\mathbf{M}}_{\text{rgb\_cam}}^{-1}$$

  - 优先采用前向矩阵 $\mathbf{F}_i$（`ForwardMatrix1/2/3`，确保白平衡中性相机色 `[1, 1, 1]` 精确落于 D50 PCS）进入线性 ProPhoto RGB，顺序执行三光源插值 `ProfileHueSatMap`、`BaselineExposureOffset`、`ProfileLookTable` 与 `4096` 点保色相单调三次 `ProfileToneCurve`；`aux_raw_dcp.wgsl` 通过显式 `fma(..., 0.0)` 锁定单步 IEEE-754 舍入以保证 CPU/GPU 逐像素一致。
  - 对索尼 `.ARW`，`sony_look.rs` 解析机内 `SR2SubIFD`（或经 `inv(rgb_cam_donor)` 跨机身传感器矩阵桥接 Donor `.ARW`），完整复现 `SSCS`、16 结点 1024 段环形插值 `LinearMatrix16`、`MainGamma` 与三光源 `YCC` 色度抑制，烘焙为带缓存的 `33³` GPU 3D LUT。

### 4.2 全管线工作色彩空间分工、XMP 生态互通与广色域 / HDR 导出

PixelMaster Studio 在 S5–S7 各阶段严格选用物理或感知最优的工作色彩空间：

| 管线阶段与模块 | 工作色彩空间 | 关键算子与数学不变量 |
|---|---|---|
| S5 影调与高光滚降（`s5_tone_local.wgsl`） | D65 线性 sRGB + ALDRT 渲染基 | 保留 `> 1.0` 场景线性余量（`keep_headroom`）；ALDRT 含 `{0°, 70°, 138°, 222°}` 色相流不动点消除高光黄偏 |
| 点曲线与区域曲线（`curves.rs` / `s7`） | 显示域（保色相比例映射） | **Fritsch-Carlson 单调三次 Hermite 样条**（异号斜率置零 + $a^2 + b^2 \le 9$ 约束），联动 4 段参数化区域曲线 |
| 三原色相机校准（`color_math.rs`） | D65 线性 sRGB（$3\times 3$ 矩阵） | 原色绕 D65 旋转（`[27°, 36°, 27°]` 防交叠奇异限幅）+ 饱和缩放，矩阵行和恒为 `1.0` 锁定中性白不动 |
| 8 色段 HSL 与自然饱和度（`s7_color_finish.wgsl`） | D50 ProPhoto RGB | 广色域内执行非对称色相扇区权重 HSL 与带肤色色相保护的 Vibrance，避免窄色域提前削顶 |
| 点颜色、三轮分级与黑白混色（`point_color.rs`） | **Oklab / Oklch** 感知均匀空间 | 最多 8 组三维 `(L, C, h)` 吸管色样平滑衰减窗；四路（阴影/中间调/高光/全局）分级；`oklab_to_srgb_gamut` 双级二分保色相色域压缩 |
| 外部 3D LUT（`cube_lut.rs` / `s7`） | 5 种可选输入空间（6-四面体插值） | 原生支持 `.cube`（`2³..=65³`）与 HaldCLUT PNG（Level `4..=16`），覆盖 `sRGB`、`Linear`、`ProPhoto (γ1.8)`、`Sony S-Log3`、`ARRI LogC3` |
| 广色域光栅与原生 HDR 导出（`encode.rs` / `hdr.rs`） | ICC v2 广色域 / D65 线性 `Rgba32Float` | 嵌入 `sRGB` / `Display P3` / `Adobe RGB` ICC v2（JPEG 二分控体积 / PNG / TIFF / 无损 `.jxl`）；`OpenEXR` 支持 `+5 EV`（峰值 `32.0`、`100 nits` 参考白）并硬拦截 `NaN` |

在生态互通侧，`rust/engine/src/xmp_presets.rs` 基于流式 XML 状态机无损导入 Adobe Lightroom `.xmp`（`crs:*`）预设（过滤深度 `> 4` 的嵌套附属块），按模块化分组精确映射：

| 预设分组 | 映射的 `crs:*` 核心属性与 RDF 序列 | 兼容归一化与安全诊断规则 |
|---|---|---|
| `TONE` | `Exposure2012`、`Contrast2012`、`Highlights2012`、`Shadows2012`、`Whites2012`、`Blacks2012`、`Clarity2012`、`Texture`、`Dehaze` | 自动回退兼容旧版非 `2012` 同名标签并严格钳位至物理定义域 |
| `COLOR` | `Temperature`/`IncrementalTemperature`、`Tint`、`Vibrance`、`Saturation`、8 色 `Hue/Saturation/LuminanceAdjustment*`、`GrayMixer*`、`ColorGrade*`、`Red/Green/BlueHue & Saturation` | `>= 2000 K` 写入绝对 `kelvin` 并提示跨照片微调；自动将旧版 `SplitToning*` 折算入阴影/高光色轮；提示外部 `CameraProfile`/`ShadowTint` 忽略项 |
| `CURVES` | `ParametricShadows/Darks/Lights/Highlights`、3 个 `Parametric*Split`、`ToneCurvePV2012` + `Red/Green/Blue` RDF `<rdf:Seq>` | `0..255` 整数结点归一至 `[0, 1]`、排序去重后喂入 Fritsch-Carlson 单调三次样条 |
| `DETAIL` / `EFFECTS` | `Sharpness`、`SharpenRadius/Detail/EdgeMasking`、`LuminanceSmoothing`、`ColorNoiseReduction`、`GrainAmount/Size/Roughness`、`PostCropVignette*` | `GrainSize` 按 `/ 25.0` 映射至跨分辨率粒子尺度（S7 自动按 `max_edge / 2048` 缩放保证 45 MP 导出与预览颗粒一致） |

### 4.3 离线空间语义 AI 追色（`ai_color_match`）与 200B Lab 统计兜底

`rust/pm-ai/src/ai_color_match.rs`、`rust/engine/src/color_match.rs` 与 `s7_color_finish.wgsl` 联合构建了兼顾空间局部光影层次与严格恒等确定性的 AI 追色系统（网络训练规范见 [模型训练算法、架构与工程方法论](model-training.md)）：

```text
源图 RGBA-f16 (RAW 经 S5 同构胶片肩部预映射) ──► [1,3,256,256] sRGB ─┐
                                                                     ├─► 共享 MobileNetV3-Large ──► ΔF = F_ref - F_src
参考图 (JPEG / PNG / TIFF / WebP / RAW 旋正) ──► [1,3,256,256] sRGB ─┘                                    │
       ┌──────────────────────────────────────────────────────────────────────────────────────────────────┘
       ├──► 48 基 3D LUT 线性头 ──► delta_lut [1,17,17,17,3] ──► clamp(I_17 + ΔLUT) ──► S7 6-四面体插值 c_lut
       └──► 空间双边仿射网格头   ──► bilateral_grid [1,8,16,16,12] ──► (u,v,Y) 三线性切片 (I + ΔW)·c_lut + b ──► CIE Lab 四维解耦
```

- **双输入共享编码器与结构级 `0.0` 自参照恒等**：
  - `ai_color_match.onnx`（16.00 MiB 纯 FP32，`Erf=BN=IN=GN=0`，6 线程 CPU 中位延迟 `3.45 ms`）将源图（若为场景线性 RAW 先施加与 S5 完全同构的曝光基准与胶片肩部曲线预映射至显示 sRGB）与任意格式参考图下采样至 `[1, 3, 256, 256]`，输入共享 MobileNetV3-Large 编码器。
  - 两路无偏置预测头纯粹由特征差分 `(feat_ref - feat_src)` 线性/卷积映射生成：其一以 **48 组学习基**合成残差表 `delta_lut [1, 17, 17, 17, 3]`，宿主烘焙为 $\text{clamp}(I_{17} + \Delta\text{LUT}, 0, 1)$ 供 GPU 执行 **6-四面体插值**得全局基底色 $c_{\text{lut}}$；其二输出空间双边仿射网格 `bilateral_grid [1, 8, 16, 16, 12]`（8 档亮度 $\times 16 \times 16$ 空间网格），在全分辨坐标 $(u, v)$ 与引导亮度 $Y$ 处经三线性切片求得 $c_{\text{cand}} = \text{clamp}\big((I + \Delta W)\,c_{\text{lut}} + b,\, 0, 1\big)$。
  - 当源图与参考图相同时，特征差分张量代数恒零，直接保证 `delta_lut == 0` 且 `bilateral_grid == 0`，无需任何哈希短路特判即可达成**同图自参照严格 `0.0` 像素漂移**。
- **GPU 端 CIE Lab 四维解耦与 AI 肤色保护**：在 S7 着色器中，原图与候选色 $c_{\text{cand}}$ 均变换至 CIE Lab（D65），解耦为总强度 $s \in [0, 1]$、明度权重 $k_L \in [0, 2]$、色彩权重 $k_{ab} \in [0, 2]$ 与肤色保护 $p \in [0, 1]$ 四个实时滑杆：

$$L_{\text{out}} = L_{\text{src}} + (L_{\text{cand}} - L_{\text{src}}) \cdot s \, k_L \, (1 - 0.30 \, p \, w_{\text{skin}}), \qquad (a, b)_{\text{out}} = (a, b)_{\text{src}} + \big((a, b)_{\text{cand}} - (a, b)_{\text{src}}\big) \cdot s \, k_{ab} \, \big(1 - \min(1.35 \, p, 0.96) \, w_{\text{skin}}\big)$$

  其中 $w_{\text{skin}}$ 优先合并最多 4 个人物槽位的 AI 语义皮肤蒙版（`AllSkin` / `FaceSkin` / `BodySkin` / `NeckSkin` / `0.9 × AllFace`），无分割蒙版时平滑回退至 CIE Lab 三维肤色椭球解析模型，防止强烈电影感色调污染人像肤色。
- **零像素 `<= 200 B` CIE Lab 统计兜底（`ColorMatchStats`）**：在未加载模型或导出极简分享预设时，自动切换为仅 `48 B` 二进制（量化后 `<= 200 B` JSON，零参考图像素与路径留存）的统计描述子——记录 7 个单调 `L*` 分位数 `[2%, 10%, 25%, 50%, 75%, 90%, 98%]` 与 `(a*, b*)` 均值/标准差，结合 `[0.55, 1.65]` 色度标准差比限幅与 `tanh` 软包络（`±20 L*` / `±34 a*b*`）执行稳健迁移。

---

## 5. 关键设计权衡与延伸阅读

| 设计维度 | PixelMaster 采用方案 | 放弃的传统替代方案 | 工程权衡依据与实测收益 |
|---|---|---|---|
| **RAW 解码架构** | `Rawler 0.8`（DNG 优先 + `DRI` 预检）+ `LibRaw`（专有 RAW 优先 & 兜底）双引擎 | 单一 `LibRaw` 或单一纯 Rust 解码器 | 同时支持 Apple ProRAW JPEG-XL DNG 与海量专有机身格式，并彻底规避 Samsung S24 LJPEG 16 行 `DRI` 条带故障 |
| **DNG `GainMap` 时机** | 逆序剥离全幅乘性 `GainMap`，推迟至 HCG 高光恢复之后求值 | 解马赛克前按序直接将 `GainMap` 乘入原始马赛克 | 保持满井饱和像素在 HCG 阶段的真实削顶阈值，消除大幅度暗角补偿诱发的洋红高光伪色 |
| **X-Trans AI 降噪域** | 36 相位对齐 + ISO 物理标定 Anscombe VST 单通道联合去马赛克降噪 | 先传统插值解马赛克再在 RGB 域降噪 | 从源头阻断 `6×6` 插值扩散出的迷宫纹伪影；物理 VST 令单套权重跨 `ISO 100–12800+` 保持同方差最优去噪 |
| **光学矫正与色差** | 256 抽头严格单调 `OpticalCorrectionLut` + 外象限中性边 Auto CA 岭回归 | 着色器内实时跑复杂高阶畸变模型 / 无档案时放弃去紫边 | 预烘焙 `256-tap` LUT 令 S1 仅需一次一维查表且双射可逆；无档案老镜头 `< 12 ms` 自动拟合消除横向色差 |
| **色温与白平衡** | CIE 018:2019 `1 nm` 1201 点轨迹 + Ohno 三角/抛物线混合正交求解 | 经验三次多项式 + 固定斜率色调偏置 | 消除极端色温下 `Kelvin` 与 `Tint` 交叉串扰，吸管取色与滑杆正逆往返误差 `< 3 K` / `< 0.25 Tint` |
| **参考图 AI 追色** | 特征差分驱动 `17³` 残差 LUT + `8×16×16×12` 双边网格 + Lab 四维解耦 | 全分辨率端到端图像生成网或纯全局直方图匹配 | 兼顾空间局部光影迁移、高像素全分辨零伪影实时滑杆解耦、AI 肤色保护与代数级同图自参照 `0.0` 漂移 |

### 兄弟章节导航

- [工作区架构、场景线性 GPU 渲染与多级缓存设计](architecture.md)
- [场景线性 GPU 计算图、S0–S7 着色管线与受限显存分块导出](gpu-rendering-and-export.md)
- [模型训练算法、架构与工程方法论](model-training.md)
- [模型配置与校验清单 `config/model-manifest.json`](../../config/model-manifest.json)
