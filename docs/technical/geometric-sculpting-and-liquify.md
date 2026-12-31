# 神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化

在高像素 RAW 商业人像与全身摄影后期中，几何形变与液化塑形长期面临五项核心工程难题：**多道图像级形变串联导致的重采样高频糊化**、**多滑杆极限叠加引发的局部网格折叠与像素撕裂**、**瘦脸或瘦身牵连背景门框与邻座人物弯曲**、**手指托腮或手臂交叠时的前景拉扯鼓包**，以及**高分辨率画布上手工笔刷液化的交互延迟**。PixelMaster Studio 在 `pm-ai`、`pm-gpu-engine`、`pm-sdk` 与 `pm-desktop` 四层原生架构中构建了端到端统一逆映射几何引擎，从微分同胚拓扑与 GPU 计算图层面系统性消除了上述痛点。

> [!IMPORTANT]
> **核心技术壁垒与关键指标速览**
> - **四层统一逆映射位移场与单次高阶采样**：将解析局部核、移动最小二乘与薄板样条（MLS / TPS）、解剖参数化网格（526 顶点 UV 图集、125 顶点小脸与 3D 旋转网格、160 顶点颅顶网格、173 顶点蓬松网格、197 顶点 3 环小头网格）及神经网络稠密流（`face_fluency_flow`、`body_shaping`）在连续位移空间严格反向复合，最终在 `s1_geometry.wgsl` 中与光学畸变合并执行**单次**自适应 Catmull-Rom 双三次逆映射采样，保持 100MP 原片毛孔与发丝锐度。
> - **全自由度解剖微塑体系**：提供 **30+ 项面部与五官滑杆**（支持轮廓、眼、眉、鼻、嘴、额头与发际线左右独立微调、90 顶点口腔牙龈微缩及男女老幼角色自适应倍率）与 **20+ 项全身比例塑形**（覆盖 `F1 -> O1 -> F2` 双阶段全身美体、11 类局部语义引导塑形、孕妇护腹安全模式及四向姿态自适应增高/长腿）。
> - **正雅可比行列式（Positive Jacobian）防折叠硬保证**：建立中心差分与双线性单元四角分层阈值（`0.30 / 0.25 / 0.20`），配合 `7×7` 脏区膨胀、`5×5` / `3×3` 迭代调和松弛（Harmonic Relaxation）与增量位集（Bitset）局部重算，确保任意组合滑杆满强度叠加实现**零网格自交、零镜像翻转、零阶跃断崖**。
> - **像素级语义阻尼、多人隔离与遮挡护栏**：联动多槽位人体与面部精细分割掩码，刚性锁定眼球虹膜、牙齿、眼镜框与帽饰；利用狄利克雷（Dirichlet）硬钉选与 C¹ 预衰减保护托腮手指不拉扯变形；结合高斯邻座排斥掩码与躯干/面部交叠熔断器，杜绝多人合照串扰与背景门框弯曲。
> - **0 帧延迟 60fps `wgpu` 交互液化（`LiveLiquify`）**：显存常驻全图与视口瓦片双槽底图，提供 **9 种交互笔刷模式**（7 种几何形变核 + 冻结/解冻蒙版笔刷），鼠标拖拽仅增量更新局部笔刷包围盒并调度 `warp.wgsl`（单帧 GPU 分发耗时 `~0.3 ms`），支持一键 AI 语义冻结与 `.pmn` 工程无损序列化重放。

---

## 1. 四层复合几何形变架构与统一坐标空间

传统修图管线往往按“美体 → 瘦脸 → 五官 → 手工液化”顺序多次读写像素缓冲，每经过一次双线性或双三次插值便损失一层奈奎斯特高频纹理。PixelMaster Studio 严格区分**位移场代数复合**与**像素重采样**：所有自动几何算子统一表达为目标像素 $\mathbf{p}_{\text{dst}}$ 到源图坐标 $\mathbf{p}_{\text{src}}$ 的逆映射后向位移场（Backward Displacement Field）$\Phi(\mathbf{p}) = \mathbf{p} + \Delta\mathbf{u}(\mathbf{p})$。

对于正向依次施加的两个几何变换 $T_2 \circ T_1$（例如先执行源图面部微塑 $T_1 = T_{\text{face}}$，再执行全身比例拉伸与头胸刚体平移 $T_2 = T_{\text{body}}$），其逆映射并非简单向量相加，而是遵循严格的**反向重映射复合律（Backward Remap Composition）**：

$$\Phi_{1 \to 2}(\mathbf{p}) = T_1^{-1}\!\left(T_2^{-1}(\mathbf{p})\right) = \mathbf{p} + \mathbf{d}_2(\mathbf{p}) + \mathbf{d}_1\!\left(\mathbf{p} + \mathbf{d}_2(\mathbf{p})\right)$$

`rust/pm-ai/src/warp/dense.rs` 与 `rust/pm-ai/src/warp/dense/execute.rs` 按与正向解剖形变相反的次序，将四类异构几何求解器统一归约至最大长边 `768` 的宽高比保持晶格 `DenseWarpField`（单元中心严格对齐半像素坐标 $(i + 0.5) \cdot S / G - 0.5$），同源服务于 S1 线性主渲染管线与 L2 AI 精修语义掩码反向对齐：

| 形变求解层级 | 代表模块与着色器 | 空间表征与坐标约定 | 承载的核心塑形功能 |
|---|---|---|---|
| **L1 神经网络稠密流层** | `rust/pm-ai/src/face_flow.rs`、`rust/pm-ai/src/body_shaping_v1.rs` | 人脸 `512×512` / 人体 `256×256` 规范对齐光流，仿射逆投影回源像素 | 面部轮廓流畅度（消除颧弓外扩与脸颊凹凸）、`F1 -> O1 -> F2` 双阶段条件全身美体 |
| **L2 解剖参数化网格层** | `rust/pm-ai/src/warp/uv_mesh/field.rs`、`face_surgery.wgsl`、`body_shaping_legs.rs` | 526 点 UV 图集、125 点面部三角网、160/173 点颅顶蓬松网、197 点小头网、10 点长腿条带 | 小脸、3D 姿态微调、V 脸、三庭人中、高颅顶/蓬松、小头、四向长腿与 4 节点增高 |
| **L3 MLS / TPS 与解析核层** | `aux_warp_mls.wgsl`、`aux_warp_analytic.wgsl`、`neck_local_warp.rs` | Mode A 刚性移动最小二乘、正则化薄板样条、Mode B 椭圆局部核、升余弦核 | 左右对称液化、颧骨/下颌/太阳穴轮廓、眼眉鼻嘴微调、瘦脖/天鹅颈与肩臂腰胯胸 |
| **L4 手工交互差分液化层** | `rust/pm-sdk/src/liquify/`、`rust/pm-desktop/src/display/warp.wgsl` | 长边上限 `1024` 的归一化 UV 差分场 `(dx, dy)` 与 `freeze` 掩码平面 | 9 种实时交互笔刷（7 种几何形变 + 冻结/解冻）、AI 一键语义冻结、固定边缘 |

![四层逆映射位移场复合、单次 Catmull-Rom 重采样与全身分段比例求解](assets/ch06-four-layer-warp.svg)
<sub><i>图 6.1：左：四层逆映射位移场在连续坐标空间按 Φ₁→₂(p) 反向复合后交由 s1_geometry.wgsl 单次采样，消除传统 4 遍级联扭曲的高频 MTF 衰减；右：F1 → O1 → F2 双阶段闭环美体流与保持头胸刚体平移、鞋底锚定的 4 节点无损增高逆映射曲线。</i></sub>

```mermaid
flowchart TD
    subgraph Inputs["多模态解剖与语义输入 (pm-ai)"]
        LM["194 点全头颅关键点 + 3D 姿态角"]
        POSE["17 点人体骨骼姿态 + 四向朝向判定"]
        SEM["多槽位语义库 + 11 类局部部位掩码"]
    end

    subgraph PreS1["S1 前置源图口腔重塑 (pm-gpu-engine::gingiva)"]
        GING["remove_gingiva.wgsl: 口腔镂空 + 90 顶点唇龈双三次重塑回填 SourcePyramid"]
    end

    subgraph FaceSolver["面部多层逆映射求解器 (warp::dense::execute)"]
        F_MESH["解剖拓扑网格层: 125 点小脸/3D + 173 点蓬松 + 160 点颅顶 + 526 点 UV 图集"]
        F_CONT["光滑轮廓与 TPS 层: 33 节轮廓 RBF + 136x2 前额网 + 正则化 TPS 对称"]
        F_ORG["解析五官核层: 眼部对称调和 + Mode B 椭圆缩放/推挤/旋转"]
        F_FLOW["神经稠密流层: face_fluency_flow (512x512 轮廓流畅光流)"]
        F_JAC["语义钉选 + 正雅可比调和松弛 (阈值 0.30 / 0.25 / 0.20)"]
        F_MESH --> F_CONT --> F_ORG --> F_FLOW --> F_JAC
    end

    subgraph BodySolver["全身条件路由与比例求解器 (PreparedBodyProgram)"]
        B_COND["body_condition 体型路由 + 孕妇护腹模式 (cond = 2)"]
        B_FLOW["双阶段神经美体闭环: F1 -> O1 骨骼阻尼牛顿投射 -> F2"]
        B_LOC["局部网格与解析核: 长脖可行网 + 197 点小头 + 天鹅颈/肩臂腰胯胸 + 瘦脖"]
        B_PROP["分段比例积分: 5 行 10 点四向长腿条带 -> 4 节点无损增高 / 11x11 晶格"]
        B_COND --> B_FLOW --> B_LOC --> B_PROP
    end

    subgraph GpuExec["单次高阶重采样与实时交互液化 (pm-gpu-engine & pm-desktop)"]
        COMP["全身逆坐标采样面部场: DenseWarpField (最大长边 768, RG32Float)"]
        S1["s1_geometry.wgsl: 裁剪/透视 + 256 点 Lensfun 畸变 + 单次 Catmull-Rom 采样"]
        LIVE["LiveLiquify + warp.wgsl: 1024 归一化差分 UV 笔刷场 (0 帧延迟 ~0.3 ms)"]
    end

    LM --> PreS1
    SEM --> PreS1
    LM --> FaceSolver
    SEM --> FaceSolver
    POSE --> BodySolver
    LM --> BodySolver
    SEM --> BodySolver
    F_JAC --> COMP
    B_PROP --> COMP
    GING --> S1
    COMP --> S1 --> LIVE
```

在 GPU 渲染侧，该统一架构通过四条协同通路兼顾几何精度与实时吞吐：

1. **S1 前置全尺寸源图口腔牙龈重塑**：针对露龈笑收龈（`gum_reduce`），`rust/pm-gpu-engine/src/gingiva.rs` 在构建 `SourcePyramid` **之前**对全分辨率线性 `Rgba32Float` 源图执行一次 `remove_gingiva.wgsl`（保留原始未重塑底图于 `before_gingiva`），使所有预览金字塔层级与分块导出窗口共享同一份与原始 194 点关键点精确对齐的无损唇齿底图。
2. **硬件辅助网格复合与 Mode A / Mode B 指令表构建**：针对包含多脸重叠保护的 `HeadNarrow`（内部算子代号 `222`）125 顶点窄脸手术网格，`rust/pm-gpu-engine/src/passes/face_surgery.rs` 驱动 `rust/pm-gpu-engine/src/shaders/face_surgery.wgsl` 在 `floor(source / 4)` 尺寸的 `Rgba32Float` 帧缓冲上执行硬件三角形光栅化与反向纹理查表复合；局部控制点与五官解析指令表亦支持由 `rust/pm-gpu-engine/src/passes/warp_build/` 串联 `aux_warp_common.wgsl`、`aux_warp_mls.wgsl`（Mode A 刚性移动最小二乘）与 `aux_warp_analytic.wgsl`（Mode B 解析核）生成 `Rg32Float` 位移纹理。其中 `aux_warp_mls.wgsl` 在人脸外扩 `35%` 的局部包围盒内融合四边静态边界锚点（权重 $1 / (d^2 + 10^{-5})^2$）与控制点奇异核权重 $w_i(\mathbf{c}) = 3 / (\|\mathbf{c} - \mathbf{p}_i\|_2^2 + 10^{-4})^2$，计算加权质心 $(\mathbf{p}_*, \mathbf{q}_*)$ 与保长刚性旋转算子，消除仿射最小二乘常见的局部面积异常膨胀。
3. **S1 几何阶段单次自适应 Catmull-Rom 采样与分块源窗口回溯**：在 `rust/pm-gpu-engine/src/shaders/s1_geometry.wgsl` 中，旋转裁剪、三点透视校正、256 点 Lensfun 径向/切向光学畸变（及红蓝通道横向色差 `tca_r_scale` / `tca_b_scale`）与 `DenseWarpField` 位移向量在连续浮点坐标域一次性叠加：
   - **恒等短路与自适应三次过渡**：对于无位移且无镜头径向畸变的像素（`disp_len <= 1e-4`），着色器直接走恒等双线性路径以避免平坦区高频振铃；在 `disp_len ∈ (1e-4, 0.25]` 微位移过渡带内，通过 `smoothstep(1e-4, 0.25, disp_len)` 将双线性采样平滑混入 16-tap 精确 FMA 双三次卷积核 `catmull`（权重 $w_0(t) = -0.5t + t^2 - 0.5t^3,\; w_1(t) = 1 - 2.5t^2 + 1.5t^3,\; w_2(t) = 0.5t + 2t^2 - 1.5t^3,\; w_3(t) = -0.5t^2 + 0.5t^3$），或对归一化场启用合并内侧正双瓣抽头的 9-tap 加速核 `catmull9`；
   - **受限显存亿像素分块一致性**：在 100MP 分块导出期间，主渲染器先沿目标分块四边与内部晶格反查 `coordinates(pixel)` 反向采样包络，自动外扩 `mip_window` 源图读取边距（并叠加 `4×4` 双三次抽头所需的 `2 px` 护栏），使任意跨分块大尺度增高、长腿或瘦脸均与整图直出逐像素无接缝一致。
4. **手工液化后置解耦**：配方几何产出的场景线性画面经 S2–S7 精修与调色定稿后，再由 `pm-sdk::liquify` 的归一化 UV 差分场在末端独立映射，使手工推拉笔触永远无需触发上游 RAW 解码或 AI 模型重算。

---

## 2. 面部精细微塑、解剖子域求解与神经轮廓流畅场

面部几何引擎（`rust/pm-ai/src/warp/mod.rs`、`rust/pm-ai/src/warp/face/`、`rust/pm-ai/src/warp/uv_mesh/`）建立在 **194 点高精度全头颅关键点**（`pm_landmark_142` 基础五官下颌点 + `pm_landmark_ext52` 额头、太阳穴与颅顶扩展点）及 3D 欧拉姿态角之上，在任意歪头、侧脸与多人合影下维持严密的解剖一致性。

### 2.1 局部解剖坐标系与 30+ 五官左右独立求解

求解器以双瞳连线与鼻根—鼻尖轴构建眼对齐局部标架 `FaceFrame`。针对大角度姿态变化，引擎按物理职责拆分三维旋转处理：在 `HeadNarrow` 窄脸手术网格（`rust/pm-ai/src/warp/head_narrow.rs`）中，求解器将检测欧拉旋转 $R_z(\text{roll}) R_y(\text{yaw}) R_x(\text{pitch})$ 转换为单位四元数并取对数映射（Quaternion Logarithm）提取无万向节耦合的轴角分量以稳定缩放枢轴，且当大侧脸双颊透视比超过 `3.06:1` 时自动切换侧脸轮廓系数；在 `FaceWarp3D`（`face3d_pitch` / `face3d_yaw` / `face3d_roll`）中，`rust/pm-ai/src/warp/dense/small_face.rs` 为 101 个内面部顶点赋予解剖伪三维深度轮廓（虚拟焦距 $f = 2.6 \cdot \text{bw}$，俯仰/偏航趋零时通过 `smoothstep` 平滑退化为纯平面正交旋转，消除翻滚角微调时的透视跳变）；`smile_3d` 则在 `rust/pm-ai/src/warp/face/mouth.rs` 中协同嘴角上扬与口周肌群联动。同时，`LiquifyParams::scale_face_controls` 支持按人物角色智能路由形变倍率（女性 `1.0x`、男性 `0.25x`、长者 `0.15x`、儿童 `0.0x` 原生防变形保护）。

在 `rust/pm-ai/src/warp/dense/organ.rs` 与 `rust/pm-gpu-engine/src/shaders/aux_warp_analytic.wgsl` 中，五官 Mode B 解析核定义在局部旋转椭圆坐标系 $\mathbf{u} = R^T(\mathbf{p} - \mathbf{c}) \oslash \mathbf{r}$（紧支集 $r^2 = \|\mathbf{u}\|_2^2 < 1$）内，具备严格的 C¹ 零导数边界衰减 $(1 - r^2)^2$。设局部归一化推挤偏移钳位为 $\Delta\mathbf{u} = \operatorname{clamp}\!\big((R^T\mathbf{v}) \oslash \mathbf{r},\, -0.40,\, 0.40\big)$，各向同性缩放、定向推挤与局部旋转算子分别定义为：

$$\Delta\mathbf{p}_{\text{scale}}(\mathbf{p}) = -\operatorname{clamp}(k,\, k_{\min},\, k_{\max})\,(1 - r^2)^2\,(\mathbf{p} - \mathbf{c})$$

$$\Delta\mathbf{p}_{\text{push}}(\mathbf{p}) = -\left[\frac{1 - r^2}{\|\mathbf{u} - \Delta\mathbf{u}\|_2^2 + (1 - r^2) + 10^{-6}}\right]^2 \mathbf{v}, \qquad \theta_{\text{rot}}(r) = -\operatorname{clamp}(\theta_0, -0.22, 0.22)\,(1 - r^2)^2$$

其中缩放增益在 CPU `DenseWarpField` 主路径钳位于 $[k_{\min}, k_{\max}] = [-0.30, 0.325]$（辅助 GPU 核钳位于 $[-0.25, 0.25]$，各向异性缩放钳位于 $[-0.32, 0.32] \times [-0.40, 0.40]$），而 $\Delta\mathbf{u} \in [-0.40, 0.40]^2$ 确保推挤焦点永不逼近椭圆边界 $r = 1$。每步位移均乘以目标点与源采样点的**双向保护权重乘积**：

$$w_{\text{eff}}(\mathbf{p}) = w(\mathbf{p}) \cdot w\!\left(\mathbf{p} + \Delta\mathbf{p}(\mathbf{p}) \cdot w(\mathbf{p})\right)$$

从数学上阻断鼻翼、山根或嘴角位移矢量侵入邻近眼球虹膜、镜框或暴露牙齿。

此外，当用户同时开启**左右对称液化（`sym_liquify`）**与**高低眼/大小眼对称（`eye_sym`）**时，`rust/pm-ai/src/warp/dense/symmetry.rs` 先通过加权二维主成分分析（2D PCA）拟合鲁棒面部中轴线，采用径向基核 $\phi(r^2) = r^2 \ln(r^2 + 10^{-10})$ 求解带外环零位移锚点的正则化薄板样条（TPS）线性方程组并预采样为局部双线性网格；随后 `execute.rs` 先将面部关键点经 `tps_sym` 前向投射，在对称化后的新眼位上构建 `eye_sym` Mode B 指令表，并于逆映射阶段按**先 `eye_sym`、后 `tps_sym`** 的逆序求值，彻底杜绝双通道叠加造成的眼位过冲。

### 2.2 `face_fluency_flow` 神经轮廓流畅场与关键点前向对齐

手工滑杆难以单独抚平颧弓外扩与下颌缘局部凹凸。`rust/pm-ai/src/face_flow.rs` 引入 `512×512` 神经稠密光流模型 `face_fluency_flow.onnx`：

1. **Umeyama 相似变换与 45 点轮廓环掩码**：通过闭式二维 Umeyama 最小二乘拟合（双颊比在 `[0.33, 3.0]` 内取前 `142` 点、大侧脸取全 `194` 点，并强校验 `template.bin` 的 SHA-256 摘要），将人脸对齐至 `512×512` 规范空间；前 3 通道输入 `[-1, 1]` 归一化 RGB，第 4 通道光栅化 `45` 点太阳穴—下颌轮廓圆环带（`P159..164` 与 `P109..147`，内外半径 `13.0..39.5 px`）并与剔除手部后的前景掩码相乘、施加 11-tap $\sigma = 1.5$ 可分离高斯柔化，引导网络仅针对真实颌面骨相轮廓预测光滑后向位移流。
2. **双曲正切幅值软限幅与 3 步不动点前向对齐**：采样位移在 `0.65 * max_res` 之上接入 `tanh` 软膝盖限幅（`max_res = max(0.080 * frame_bw, 3.5)`），并在 `8 px` 裁剪边界处以三次平滑窗归零。在正向解剖顺序中，轮廓流畅度先于瘦脸与五官生效；因此 `rust/pm-ai/src/warp/dense/execute.rs` 中的 `forward_warp_face_with_smooth_flow` 先通过 **3 次不动点迭代**（$\mathbf{p}_{k+1} = \mathbf{p}_{\text{src}} - \Delta\mathbf{u}(\mathbf{p}_k)$）将全部 194 个关键点前向映射至流畅化后的脸缘，再构建下游 UV 网格与五官算子，并在逆映射求值末尾采样 `face_fluency_flow`，确保复合滑杆严丝合缝、绝不脱靶。

### 2.3 托腮手指防拉扯保护与 `remove_gingiva.wgsl` 90 顶点牙龈微缩

- **手指/手掌遮挡 C¹ 预衰减与条件硬钉选**：当人物托腮、比心或手部贴近脸颊时，普通液化会将手指一并向内拉弯甚至在指尖边缘制造脸颊鼓包。`SemanticWarpGuard`（`rust/pm-ai/src/warp/dense/semantic.rs`）融合精细部位分割 `FineSemantic::{LeftHand, RightHand, LeftLowArm, RightLowArm}` 与 11 类局部美体手部掩码（ID `5 / 6`），构造与最小脸宽成比例的高斯预衰减场 `hand_occ_keep`（在脸颊侧约 `10%` 脸宽范围内以斜率 $|\partial u / \partial x| < 0.65$ 平滑衰减至 `0.0`）及双向射线门控 `keep_dst * keep_src`。在神经轮廓流、小脸与五官局部形变中，手部像素同时激活狄利克雷硬钉选掩码 `hand_pin_mask`；而在宏观瘦脸/削颌（`face_slim`、`v_face`、`quangu`、`hegu`）中则仅采用光滑 C² 衰减而不施加指尖阶跃硬截断，既锁住手指刚性又避免产生单侧脸颊鼓包。
- **90 顶点口腔牙龈微缩与唇齿重塑**：针对露龈笑修饰（`gum_reduce` 及左右独立分量），直接拉伸全图网格极易导致门牙拉长。专用准备模块 `rust/pm-ai/src/warp/gingiva.rs` 与 `rust/pm-ai/src/warp/gingiva/native.rs` 先校验人脸置信度（`>= 20`）、18 点唇周可见度及张口度阈值（`opening >= 0.20`），提取所属人物槽位的 `min(OralCavity + Teeth, 255)` 写入局部口腔 ROI 绿通道掩码（保留 `Lips` 可自由移动）。GPU 通道 `rust/pm-gpu-engine/src/passes/remove_gingiva.rs` 驱动 `remove_gingiva.wgsl` 在 `Rgba32Float` 全画幅纹理上依次执行：可选上唇预位移（`fs_upper_lip`）→ 多脸乒乓口腔 Alpha 镂空（`fs_cutout_lip` / `fs_cutout`）→ `90` 顶点唇龈三角网 9-tap 双三次下拉重塑（`vs_mesh` + `fs_reshape`，内含 `2.49 - |4.98 * (source - 0.5)|` 边框保护）→ 原图牙齿回填（`fs_backfill`），实现牙釉质零形变的自然收龈效果。

---

## 3. 条件路由驱动的 AI 全身美型、比例求解与多人同框隔离

全身几何引擎由 `PreparedBodyProgram`（`rust/pm-ai/src/warp/body_shaping_program.rs`）统一编排，正向严格遵循 **`F1 -> O1 -> F2 -> 长脖可行网格 (LocalMesh) -> 13 阶解析与 197 点小头结构网格 (PreparedAnalyticBody) -> 瘦脖椭圆核 (PreparedNeckLocalWarp) -> 四向长腿 -> 4 节点无损增高`** 的解剖因果链，逆映射阶段按严格逆序求值后再在源坐标处采样面部场（`face.sample_at_source(body_source)`）。

### 3.1 体型条件路由、`F1 -> O1 -> F2` 闭环神经流与局部塑形

1. **体型条件判别与孕妇护腹安全模式**：`rust/pm-ai/src/body_condition_v1.rs`（`body_condition.onnx`）在对齐人像代理图上输出二分类 Logits，为每位关联人脸的人物匹配常规美体路由（`condition ∈ {0, 1}`）。一旦开启**孕妇保护**（`pregnant_protect > 0.5`），`SceneKey::for_materials`（`rust/pm-ai/src/body_shaping_scene.rs`）立即将所有选中人物的条件码强制切换至护腹专用的 `condition = 2`，并在 `PreparedAnalyticBody` 中同步禁用 `slim_waist`、`body_fluency`、`waist_len` 与 `upper_body_len` 四项腰腹算子。
2. **双阶段闭环神经美体流（`F1 -> O1 -> F2`）**：`rust/pm-ai/src/body_shaping_v1.rs`（`body_shaping.onnx`）接收 `[1, 3, 256, 256]` 图像裁片、`[1, 14, 256, 256]` 骨骼热力图与 `Int64` 离散 `condition`，输出第一阶段后向流 `F1`。当主滑杆推满（`|body_slim - 100| <= 0.01`）且启用进阶强化（`body_slim_inc > 0`）时，引擎绝不线性放大 `F1`，而是由 `infer_feedback_scopes` 执行三步闭环推理：
   - **共享中间图 `O1` 重构**：按 `SceneKey` 将选中人物的 `F1` 场在同点求和，经 `warp_rgb_bilinear_v1_into` 重构整幅阶段一代理图 `O1`（以共享 `stage_rgb_sha256` 强校验多人物同源一致性）；
   - **阻尼牛顿骨骼前向投射**：`pose_in_stage_space` 调用带 12 步回溯线搜索的 40 步中心差分（$h = 0.125$）阻尼牛顿求解器 `RawBodyScene::forward`（$\ell_\infty$ 残差阈值 `<= 0.002 px`），将高置信度骨骼关节点精确投射至 `O1` 空间，同时**严格保持原始 `pose.bbox` 与流场仿射矩阵不变**；
   - **二次真实推理与 `768` 晶格联合防折叠复合**：在 `O1` 与前向骨骼上真实执行第二次 `body_shaping.onnx` 推理获得 `F2`，最终在 `rust/pm-ai/src/warp/dense/body_field.rs` 的 `768` 规范晶格上按 $\mathbf{d}(\mathbf{p}) = \mathbf{d}_2(\mathbf{p}) + \mathbf{s}_1(\mathbf{p} + \mathbf{d}_2(\mathbf{p}))$ 反向复合，并在单阶段与复合后双重施加头部/手部保护型正雅可比松弛。
3. **11 类局部掩码与头颈/躯干/四肢模块化精雕**：`rust/pm-ai/src/body_shaping_local_v1.rs`（`body_shaping_local.onnx`，输出 `[1, 11, 512, 384]`）独立预测 11 类局部肢体标签（ID `5 / 6` 专用于手部与前臂刚性保护，ID `1..=4` 与 `7..=10` 按骨骼距离自适应配对上下臂与大小腿）。在此之上：
   - **197 点小头与无惧遮挡颈部三算子**：`little_head`（`body_local_kernels/head_mesh.rs`）以鼻根 `F54` 为位似中心构建 197 顶点 3 环 200 三角形结构化头网（最大缩放约 `8%`，当头网外环触及 `4%` 画幅边缘带或重叠手部掩码时，按位移与掩码梯度乘积自动拆分为 $K \in [2, 10]$ 步位似因子 $1 - (1 - k_{\text{scale}})^{1/K}$ 的微分同胚子步复合）；`neck_anchors.rs` 仅凭 194 点下颌线及可选耳肩点即可在长发或高领遮挡下稳健估计颈椎轴线 `u_neck`（并可选探测干净的 `NeckSkin -> Background` 边缘做中位数微调），统一驱动 `neck_len`（可行三角网 `LocalMesh`）、`swan_neck`（升余弦核）以及 `slim_neck`（`neck_local_warp.rs` 颈轴对齐椭圆四次推拉核）。其中 `slim_neck` 通过 Felzenszwalb-Huttenlocher $O(WH)$ 精确欧氏距离变换（EDT）对 194 点下颌多边形做圆形形态学膨胀与双遍可分离高斯模糊生成 `FaceMask15`，在逆映射求值时连续施加目标点与源点双重颌面保护（以及 `2.49 - |4.98(u - 0.5)|` 边框衰减 $e_{\text{eg}}$）：

$$\mathbf{p}_1 = (1 - M_{15}(\mathbf{p}))\,\mathbf{u}_{\text{neck}}(\mathbf{p}) + M_{15}(\mathbf{p})\,\mathbf{p}, \qquad \mathbf{p}_{\text{src}} = \mathbf{p} + e_{\text{eg}}(\mathbf{p})\,(1 - M_{15}(\mathbf{p}_1))\,(\mathbf{p}_1 - \mathbf{p})$$
   - **躯干与四肢解析核**：`rust/pm-ai/src/warp/body_local_kernels.rs` 按解剖次序串联无网格升余弦核（`right_shoulder`、`shoulder_width`、`slim_arm`、`slim_waist`、膝部平滑过渡的大小腿纤细 `thigh + calf`、`body_fluency`，单核位移硬限幅 `<= 0.42 * R` 保证单核 $\det J > 0.34$）、双中心球面径向丰胸（`chest_enlarge`）、双轮自刷新圆滑美胯（`hips`）、30 步序贯上提（`chest_lift`）以及髋部锚定并刚体上移胸肩头的连贯上身比例微调（`waist_len` / `upper_body_len`）。

### 3.2 面部与全身几何求解子域全景对照表

下表汇总了面部与全身核心几何求解子域的锚点拓扑、局部坐标标架及刚性保护钉选机制：

| 求解子域与代表模块 | 核心锚点与网格拓扑 | 局部坐标标架与形变算子 | 器官锁与边界保护钉选机制 |
|---|---|---|---|
| **小脸与 3D 姿态网格**（`head_narrow.rs` / `small_face.rs`） | 194 点提取 `101` 内点（含 7 额点）+ `24` 外环固定点 = **125 顶点** Delaunay 网 | 眼对齐 `FaceFrame`；`pose_euler` 四元数对数映射枢轴 + $f = 2.6\,\text{bw}$ 伪 3D 透视旋转 | 24 外环锚点位移恒 `0`；33 点包含门禁；`small_face_allow` + 手部 `hand_pin_mask`；三角形面积比 `>= 0.28` |
| **V 脸、三庭与面部轮廓**（`uv_mesh/` / `dense/contour.rs`） | 194 点样条扩展至 **526 顶点** UV 图集；33 节双侧下颌样条 + Engine A RBF 核 | 规范 UV 图集重心插值（`v_face`、`short_face`、`philtrum`、`mid/lower_face`）+ 眼轴局部标架升余弦/RBF | `organ_lock` 锁死眼眉唇齿；`ear_shield` 防耳廓外扩；`face_slim_bg_keep` 紧贴脸宽护背景直线；多脸邻近衰减 |
| **前额、发际线与颅顶蓬松**（`forehead.rs` / `cranial.rs` / `crown_mesh.rs` / `hair_volume_mesh.rs`） | **136×2** 半盘前额网（235 三角形/侧）；27 射线发际线；**160 点** 5 环颅顶网（259 三角形）；**173 点** 5 环×29 槽蓬松网 | 眉心极点 `F190` 与鼻根 `F54` 极坐标射线标架；双肩 U 型颅顶轮廓与中顶正交的侧向蓬松展开 | `face_core_lock` 锁死前额五官与双耳；独立 `hat_mask`（`headwear`）保持帽饰刚性；纯背景自动收紧外环跨度 |
| **双侧眼、眉、鼻、唇与对称**（`face/{eyes,brow,nose,mouth}.rs` / `symmetry.rs`） | 194/106 点五官亚区锚点 + 加权 PCA 面部中轴线控制点对 | 正则化 2D 薄板样条（TPS $r^2 \ln r^2$）对称场 + Mode B 旋转椭圆缩放/推挤/旋转表（`eye_sym` 先于 TPS 逆序求值防过冲） | 双向射线乘积 $w(\mathbf{p}) w(\mathbf{p}+\Delta\mathbf{p} w)$；`PROTECT_SEM_GLASSES`（`~2 px` 膨胀锁金属镜框）、`BROWS`、`EYES`、`TEETH` |
| **口腔牙龈微缩重塑**（`warp/gingiva.rs` / `remove_gingiva.wgsl`） | 唇齿局部 `Q[143]` / `P[144]` 锚点构建 **90 顶点**唇龈三角网 | 全画幅源像素 UV 空间；双对称半剖面权重下拉上唇（S1 前置渲染写入 `SourcePyramid`） | `OralCavity + Teeth` 局部绿通道镂空护牙（`Lips` 可动）；张口度 `< 0.20` 或低可见度自动门控跳过 |
| **小头、瘦脖、长脖与天鹅颈**（`head_mesh.rs` / `neck_anchors.rs` / `neck_local_warp.rs`） | **197 顶点** 3 环 200 三角形头网（`77` 内核 + `40×3` 环）；下颌线与耳肩估计颈四点 `kp[0,1,20,21]` | 鼻根 `F54` 位似缩放（`2..=10` 子步复合）；颈椎轴 `(u_neck, u_lat)` 正交标架椭圆四次核（偏心率 `0.5`）与可行网格 | Ring 2 外环 40 点恒静止；FH-EDT 欧氏膨胀 + 双高斯 `FaceMask15` 目标/源点双向护下颌；邻脸间距重叠门禁 |
| **肩臂胸腰胯与上身比例**（`body_local_kernels/{kernels,builders}.rs`） | 前向投射后的 17 点 COCO 骨架 + 11 类局部肢体掩码轮廓采样 | 骨骼切向/法向无网格升余弦核（重叠自动归一化）、双中心球面径向核、双轮自刷新核、30 步序贯提胸、髋锚定纵向拉伸 | 11 类掩码 ID `5 / 6` 刚性护手与前臂；`body_bg_protect` 紧致前景光晕；`pregnant_protect` 一键熔断腰腹挤压 |
| **四向长腿与 4 节点无损增高**（`body_shaping_legs.rs` / `body_shaping_height.rs`） | **5 行 10 顶点**有向长腿条带（负向缩腿动态插入第 6 刚性鞋底行）；**4 节点**分段积分条带 / `11×11` 单调晶格 | 四向主轴规范标架 `[cross, along]`；大腿 $0.88(1+\Delta u)p$ 与小腿 $(1+\Delta v)p$ 耦合；头胸刚体平移 $y + \Delta$ | 拦截坐姿/深蹲/特写/裁切照；膝线下移 `-0.20L` 护髌骨；踝上 `+0.08L` 护鞋领；`WholePerson` 实测鞋底净空锚定地面 |

### 3.3 四向长腿与 4 节点分段等距无损增高

针对传统拉腿增高工具常见的“膝盖拉扁、头脸变窄、鞋底悬空切边、坐姿误拉”缺陷，比例求解器在经过前序 AI 与局部形变前向投射后的实时几何空间中执行严格门禁与分段积分：

- **四向分段长腿求解（`rust/pm-ai/src/warp/body_shaping_legs.rs`）**：自动识别站立、倒置与左右横卧四种主轴朝向（躯干与双侧髋踝轴偏角 `<= 50°`），并拦截大头特写（头高占比 `> 0.45`）、坐姿/深蹲（双膝角 `< 142°`、大腿夹角 `> 60°` 伴弯曲，或正面坐姿大腿透视缩短比 `thigh/calf < 0.72` 且 `thigh/torso < 0.65`）及小腿裁切半身照。设主滑杆归一化强度为 $p \in [-1, 1]$，大腿与小腿子滑杆微调量为 $\Delta u, \Delta v \in [-1, 1]$，有效拉伸率按 $t = 0.88(1 + \Delta u)p,\; c = (1 + \Delta v)p$ 耦合；控制膝线下移 $-0.20 L_{\text{calf}}$ 避开髌骨变形，踝部上方保留 $+0.08 L_{\text{calf}}$ 鞋履保护领口，并从前向映射后的 `WholePerson` 语义掩码实测最远鞋底净空点（`measure_sole`），在公共增益上限（保持大腿/小腿设定比例不变）与单段正向应变上限（$\le 0.65$，负向压缩跨度下限 $\ge 0.35$）约束下生成 5 行 10 顶点有向条带网格 `LongLegStripMesh`（负向缩腿时在踝与底边之间额外插入刚性鞋底控制行，仅拉伸纯地面留白）。
- **4 节点分段积分无损增高（`rust/pm-ai/src/warp/body_shaping_height.rs` & `body_shaping_height_items.rs`）**：经四向姿态旋转至规范底边坐标系后，当头顶上方留白充足（$y_{\text{head}} \ge 0.015 H$，其中已预留 `4.5%` 身长护发净空）时，`HeightStripWarp` 令向上增高量 $\Delta \le \min(0.085 L_{\text{person}} s,\, 0.24(y_{\text{ankle}} - y_{\text{start}}),\, 0.70 y_{\text{head}})$，定义四段连续逆映射 $y_{\text{src}}(y)$（设 $d_1 = y_{\text{head}} - \Delta,\; d_2 = y_{\text{start}} - \Delta,\; d_3 = y_{\text{ankle}}$，且拉伸起点 $y_{\text{start}} = y_{\text{shoulder}} + 0.28(y_{\text{ankle}} - y_{\text{shoulder}})$ 位于胸腔下方）：

$$y_{\text{src}}(y) = \begin{cases} y \cdot \dfrac{y_{\text{head}}}{d_1}, & 0 \le y \le d_1 \quad\text{（仅压缩头顶上方纯空白背景留白）} \\ y + \Delta, & d_1 < y \le d_2 \quad\text{（头、肩、胸刚体向上平移 }\Delta\text{，零脸型变窄、零横向拉伸）} \\ y_{\text{start}} + (y - d_2)\dfrac{d_3 - y_{\text{start}}}{d_3 - d_2}, & d_2 < y \le d_3 \quad\text{（下躯干与腿部区间均匀等距拉长）} \\ y, & d_3 < y \le H \quad\text{（踝部以下鞋底与地面完全锚定不动）} \end{cases}$$

  若人物头顶紧贴画幅顶边导致头顶留白不足，求解器自动回退至严格单调的 `11×11` 等比修长晶格（`HeightLattice11`，横向最大柔和收敛仅 `4%` 且全宽无接缝，踝部以下施加 `0.25x` 脚部阻尼）。

### 3.4 多人同框隔离、高斯排斥掩码与交叠熔断机制

在双人情侣照或多人合影中，若不加空间隔离地执行全身塑形或全局比例拉伸，收缩人物 A 的腰线极易把紧邻人物 B 的手臂向内吸弯，或拉弯两人之间的门框直线。引擎在 `body_shaping_scene.rs`、`warp/dense/body_field.rs`、`body_shaping_legs.rs` 与 `neck_anchors.rs` 中构建了三层立体隔离防线：

```mermaid
flowchart LR
    subgraph S_Flow["1. 神经美体流多人隔离 (body_shaping_scene & body_field)"]
        K1["SceneKey 同点求和构建共享 O1 (SHA-256 一致性校验)"]
        K2["独立身份筛选: other_face != own_face 或 score>=0.5 且 IoA<0.60"]
        K3["768 晶格高斯排斥掩码: sigma=3.0 衰减邻座方形框渗漏"]
        K4["merge_people 逐人反向复合: d'(p) = f_k(p) + d_acc(p + f_k(p))"]
        K1 --> K2 --> K3 --> K4
    end

    subgraph S_Prop["2. 比例求解资格否决与跨人物熔断 (body_shaping_legs & height_items)"]
        P1["主人物站姿必过 + >=40% 面积同伴坐姿一票否决 + 朝向一致性门禁"]
        P2["保守独立极值聚合: min(髋) / max(护鞋领踝) / min(实测鞋底)"]
        P3["跨人物交叠熔断器: 全场人脸区间 FaceProtection + 躯干 >20% 交叠或 >1% 拉伸 TorsoOverlap"]
        P1 --> P2 --> P3
    end

    S_Flow --> S_Prop
```

设当前人物姿态索引为 $i$（包围盒 $B_i$），其余通过独立身份过滤的人物包围盒集合为 $\{B_j\}_{j \neq i}$，`neighbor_exclusion_mask` 在 `768` 规范晶格上构造指示场 $I_i(\mathbf{p}) = \mathbb{I}\!\big[\mathbf{p} \notin B_i \land \exists j \neq i,\, \mathbf{p} \in B_j\big]$ 并经核宽 $\sigma_{768} = 3.0 \cdot \max(L_w, L_h)/768$ 的可分离高斯卷积得到排斥场 $e_i(\mathbf{p}) = (G_{\sigma_{768}} * I_i)(\mathbf{p})$，结合头/手/背景紧致保护场 $P_{\text{body}}(\mathbf{p})$ 对单人流场做乘性截断：

$$\tilde{\mathbf{f}}_i(\mathbf{p}) = \big(1 - e_i(\mathbf{p})\big)\,\big(1 - P_{\text{body}}(\mathbf{p})\big)\,w_{\text{crop}}(\mathbf{p})\,\big(G_{\sigma_{\text{roi}}} * (g_i \mathbf{f}_i^{\text{raw}})\big)(\mathbf{p})$$

1. **阶段一共享场景重构与 `768` 晶格高斯邻座排斥（`neighbor_exclusion_mask`）**：
   - 在 `body_shaping_scene.rs` 构建 `O1` 反馈图时，`RawBodyScene` 按选中姿态集合 `SceneKey` 在同点精确求和原始流场（不做按人数均摊的错误除法，使不重叠个体保持 100% 标定幅度）；
   - 进入 `warp/dense/body_field.rs` 后，`person_lattice` 先对每位人物的 `256×256` 流场施加 `4` 网格单元裁剪边界平滑窗与 ROI 高斯平滑，随后针对画面中所有其他独立身份（`other_face != own_face`，或置信度 `>= 0.5` 且包围盒交叠比 `< 0.60` 的无脸独立人物，自动忽略同一主体的低分嵌套碎片框），在当前人物自身包围盒之外的他人包围盒区域生成排斥掩码，经 $\sigma = 3.0$（`NEIGHBOR_EXCLUSION_SIGMA_768`）高斯柔化后乘以保留权重 $1 - e(\mathbf{p})$，彻底切断方形网络裁片向邻座手臂或躯干的位移渗漏；
   - 同时，`body_protect.rs` 聚合全槽位 `WholePerson ∪ AllFace` 前景并集，在开启 `body_bg_protect`（默认开启）时仅保留 `4..=10` 晶格单元的圆盘膨胀与高斯羽化紧致包络，包络外背景保护权重直达 `1.0`，确保人物腰侧与脸侧的门框、墙砖直线纹丝不动；
   - 对真实空间交叠的多人位移场，`merge_people` 放弃同点线性相加，改用**逐人反向重映射复合** $\mathbf{d}_{\text{acc}}'(\mathbf{p}) = \mathbf{f}_k(\mathbf{p}) + \mathbf{d}_{\text{acc}}\!\big(\mathbf{p} + \mathbf{f}_k(\mathbf{p})\big)$，避免交叠带位移翻倍折叠。
2. **全局比例求解的多人资格否决与独立极值聚合**：
   - 全局模式下（`active_face == None`），`body_shaping_legs.rs` 要求画面最大主人物必须通过站姿校验，且任何包围盒面积达主人物 `>= 40%`（`SUBSTANTIAL_GROUP_AREA_RATIO`）的显著同伴一旦被判定为坐姿或深蹲，立即触发**全局一票否决**，防止站立者拉腿把旁侧坐姿同伴拉变形；`body_shaping_height_items.rs` 亦强制校验全员主轴朝向一致（否则报 `multi-stretch orientations differ` 安全跳过）；
   - 对同向站立的多位有效人物，长腿控制线采用**保守独立极值聚合**：髋线取全员最低髋部 `min(hip_along)`（保护所有人躯干不被误拉）、保护踝线取最高鞋领 `max(ankle_protected_along)`（保护所有人鞋履）、鞋底净空取最低鞋底 `min(sole_along)`（防止最靠边人物切底）。
3. **跨人物面部/躯干交叠熔断器（Circuit-Breakers）**：
   - **面部保护熔断（`FaceProtection`）**：长腿网格生成后，遍历场景内**全部**检出人脸（含未选中路人或怀抱儿童），一旦任意人脸在主轴上的投影区间与拉伸带 `[ankle_target, hip_along]` 发生部分或完全交叠，立即安全熔断归零；
   - **躯干交叠与拉伸熔断（`TorsoOverlap`）**：遍历全场所有高置信度姿态，若任一人物的肩髋躯干区间与全局腿部拉伸带交叠超过其躯干长度的 `20%`（`MAX_TORSO_OVERLAP_RATIO = 0.20`），或前向映射后其躯干纵向形变率超过 `1%`（`MAX_TORSO_STRETCH_RATIO = 0.01`），即刻熔断；`neck_anchors.rs` 同样在颈下控制点 `kp1 / kp20` 逼近邻脸中心时置位 `overlap_blocked` 跳过颈部形变，确保错位合影绝对安全。

---

## 4. 正雅可比（Positive Jacobian）调和松弛防折叠与语义阻尼护栏

### 4.1 二维逆映射雅可比行列式的拓扑物理意义

设二维连续逆映射为 $\Phi(x, y) = \big(x + u_x(x, y),\; y + u_y(x, y)\big)$，其局部线性化由 $2 \times 2$ 雅可比矩阵 $J(x, y) = I + \nabla \mathbf{u}(x, y)$ 描述：

$$J(x, y) = \begin{bmatrix} 1 + \dfrac{\partial u_x}{\partial x} & \dfrac{\partial u_x}{\partial y} \\ \dfrac{\partial u_y}{\partial x} & 1 + \dfrac{\partial u_y}{\partial y} \end{bmatrix}, \qquad \det J(x, y) = \left(1 + \frac{\partial u_x}{\partial x}\right)\left(1 + \frac{\partial u_y}{\partial y}\right) - \frac{\partial u_x}{\partial y}\frac{\partial u_y}{\partial x}$$

在微分几何与连续介质力学中，$\det J(x, y)$ 度量目标微元面积映射回源图微元面积的**有向局部面积比**：$\det J = 1$ 代表等面积保向映射；$0 < \det J < 1$ 代表源图局部拉伸放大；$\det J > 1$ 代表源图局部收缩；一旦某点出现 $\det J(x, y) \le 0$，即意味着逆映射在该处丧失局部单射性并发生**空间折叠与定向翻转**——反映在画面上便是多滑杆大强度叠加时的重影折痕、锯齿撕裂或像素镜像倒置。因此，严格维持全域 $\det J(x, y) \ge \tau > 0$ 是保证形变场构成保向微分同胚（Orientation-Preserving Diffeomorphism）的充要局部条件。

![二维逆映射雅可比行列式 det J 调和松弛防折叠与语义狄利克雷钉选](assets/ch06-jacobian-relaxation.svg)
<sub><i>图 6.2：二维形变晶格实算对比。左：强瘦脸推挤与局部收缩未受控叠加时，多处四边形出现 det J ≤ 0 自交翻转（亮红高亮），且连带拉弯虹膜、托腮手指与背景门框；右：经三级正雅可比调和松弛（0.30 / 0.25 / 0.20）与器官/手指/边框 Dirichlet 硬钉选后，全域维持 det J ≥ +0.20 的光滑保向微分同胚。</i></sub>

### 4.2 分层阈值（`0.30 / 0.25 / 0.20`）调和松弛与增量脏区重算

`rust/pm-ai/src/warp/dense/jacobian/`（含 `metrics.rs`、`relax.rs`、`corner_guard.rs` 与 `scratch.rs`）实现了零堆页中断的三级防折叠求解器。对于网格步长 $(s_x, s_y)$ 上的双线性单元 $[i, i+1] \times [j, j+1]$，中心二阶差分行列式 $\det J_{\text{cen}}(i, j)$ 与单元四角仿射极值行列式 $\det J_{\text{corner}}(i, j)$ 分别由下式精确求值：

$$\det J_{\text{cen}}(i, j) = \left(1 + \frac{u_x^{i+1,j} - u_x^{i-1,j}}{2 s_x}\right)\left(1 + \frac{u_y^{i,j+1} - u_y^{i,j-1}}{2 s_y}\right) - \frac{u_x^{i,j+1} - u_x^{i,j-1}}{2 s_y}\frac{u_y^{i+1,j} - u_y^{i-1,j}}{2 s_x}$$

$$\det J_{\text{corner}}(i, j) = \min_{p, q \in \{0, 1\}} \Big[\big(1 + \Delta_x u_x^{i, j+q}\big)\big(1 + \Delta_y u_y^{i+p, j}\big) - \Delta_y u_x^{i+p, j}\,\Delta_x u_y^{i, j+q}\Big]$$

其中 $\Delta_x u^{i, \eta} = (u^{i+1, \eta} - u^{i, \eta}) / s_x$，$\Delta_y u^{\xi, j} = (u^{\xi, j+1} - u^{\xi, j}) / s_y$。三级流水线依次消除不同空间频段的拓扑退化：

| 防折叠阶段 | 判定算子与正雅可比阈值 | 松弛核与最大迭代轮数 | 针对性消除的拓扑退化形态 |
|---|---|---|---|
| **Stage 1 中心差分调和松弛** | 内部二阶中心差分 `CENTRAL_DET_MIN = 0.30` | `7×7` 脏区膨胀 + `5×5` 均值滤波，最多 `40` 轮 | 多滑杆叠加引起的宏观挤压折叠与锐利折痕 |
| **Stage 2a 内部收敛复核** | 松弛后中心差分 `INTERIOR_POST_DET_MIN = 0.25` | 合并纳入四角护栏局部 `3×3` 调和松弛队列 | 40 轮松弛后仍处于临界高应变的深层局部鞍点 |
| **Stage 2b 单元四角反棋盘格** | 双线性单元四角仿射行列式 `CORNER_DET_MIN = 0.20` | `[-2..=3]` 邻域 `3×3` 极值原理松弛（最多 `32` 轮，第 9 轮起 `0.94` 阻尼）+ `0.75` 全局兜底衰减（最多 `48` 步） | 中心差分盲视的 `[0, 1.2, 0, 1.2]` 棋盘格高频振荡及网格边缘半单元折叠 |

1. **增量脏区与线程局部零分配工作区**：Stage 1 复用线程局部预分配内存 `JacobianScratch`，当违例点 `<= 128` 个或小网格时走时间戳（Stamped）单线程快速路径，大面积形变时自动切换至紧凑位集（Bitset）与 Rayon 并行路径；每轮仅快照拷贝活跃行跨度（`copy_active_spans`），且下一轮**仅增量检测上一轮修改点的 4-邻域**（`collect_next_bad`），正常滑杆拖拽零违例时单次扫描即刻返回。
2. **极值原理无断崖收敛**：双线性网格单元内的雅可比行列式关于局部坐标呈仿射线性，其极小值必取在四个顶点之一。Stage 2 精确检验全部单元四角行列式，其局部 `3×3` 调和平均严格满足离散调和函数极值原理（Discrete Maximum Principle），在平抑棋盘格奇异点的同时，绝不在局部修正区与外围未修正区之间制造新的阶跃断崖。

### 4.3 刚性器官锁死、狄利克雷边界钉选与斜率受限边框羽化

- **刚性语义锁定与零渗漏狄利克雷钉选**：`SemanticWarpGuard` 为眼球虹膜（`eye_lock`）、暴露牙齿（`teeth_lock`）、眼镜框（`glasses_lock`，对 `> 20/255` 细金属镜框先做 `1..=3` 单元膨胀再高斯羽化）、眉毛（`brow_lock`）及帽饰（`headwear`）建立刚性锁定掩码。在调和松弛阶段，面部手部硬钉选掩码 `hand_pin_mask` 与全身头部/手部核心保护区（`enforce_protected_fold_free`，`CORE_PROTECT = 0.90`）充当**狄利克雷零渗漏边界**：一旦对称滤波将位移反向扩散进核心保护区超过 `1e-4 px`，求解器立即重钉选保护核并在非保护侧执行最多 `48` 轮局部 `3×3` 调和松弛，确保手指与头部绝对刚性且交界处无折叠。
- **斜率受限边框羽化（Slope-Bounded Frame Feather）**：在全身晶格四周外框 `5%` 羽化带（乘以 $\sqrt{d / w_{\text{band}}}$）与最外 `2%` 严格限幅带（阶段一上限 `0.00070 * max(W, H)`、阶段二上限 `0.00045 * max(W, H)`）向内过渡时，`feather_frame` 施加最大空间恢复斜率约束（`EDGE_RECOVER_SLOPE = 0.35` px/px），因最坏单轴梯度满足 $(1 - 0.35)^2 = 0.4225 > 0.30$，从数学上保证边框归零过程自身绝不诱发雅可比折叠。

---

## 5. 60fps 原生 GPU 交互液化（`LiveLiquify`）与一键语义冻结

除参数化智能塑形外，专业修图师仍需像素级自由推拉微调。手工液化引擎由无头核心 `rust/pm-sdk/src/liquify/`、GPU 直通显示层 `rust/pm-desktop/src/display/live_liquify.rs`（管线封装 `rust/pm-desktop/src/display/warp.rs`，计算着色器 `rust/pm-desktop/src/display/warp.wgsl`）与交互面板 `rust/pm-desktop/src/tools/panel/liquify.rs` 协同构成。

### 5.1 九种交互笔刷模式、各向同性正交核与升余弦衰减

`LiquifyState` 在长边上限 `1024` 的等比例网格 $(W_m, H_m)$ 上维护归一化 UV 差分位移平面 `(dx, dy)` 与可动权重平面 `freeze ∈ [0, 1]`（`1.0` 为完全可动，`0.0` 为完全冻结保护）。笔刷半径以 $\min(W, H)$ 归一化表达，确保预览与 100MP 全尺寸导出几何形态严格一致。为兼顾微距精修与大面积推拉手感，`field.rs` 与 `dab.rs` 将面板密度百分比 $D \in [0, 100]$ 与压力百分比 $P \in [1, 100]$ 映射为非线性连续响应曲线：

$$\gamma(D) = 0.5 + 2.0\!\left[1 - \cos\!\left(\frac{\pi}{2}\sqrt{\frac{D}{100}}\right)\right] \in [0.5, 2.5], \qquad s_{\text{push}}(P) = 0.0075 + 0.72\!\left[1 - \cos\!\left(\frac{\pi}{2}\sqrt{\frac{P - 1}{99}}\right)\right]$$

径向衰减预计算为以 $t = r^2 = (d / R)^2 \in [0, 1]$ 线性插值索引的 1000 点升余弦密度查找表（命中同一 $0.1\%$ 量化键时零内存分配复用）：

$$w(r) = 1 - \left[\frac{1}{2}(1 - \cos \pi r)\right]^{\gamma(D)}, \qquad w(0) = 1,\quad w(1) = 0,\quad w'(1) = 0$$

从而保证笔刷外缘一阶导数严格连续无折痕。除平滑与重建外，每步局部笔触目标采样点 $\mathbf{u}_{\text{dst}}$ 均通过 `compose_warp` 与既有位移场执行反向复合 $\mathbf{u}'_{\text{src}}(\mathbf{u}) = \mathbf{u}_{\text{dst}} + \Delta\mathbf{u}_{\text{prev}}(\mathbf{u}_{\text{dst}})$（对越出 $[0, 1]^2$ 边界的采样点切换线性外推并钳位于 $[-0.5, 1.5]$）：

| 笔刷模式（共 9 种） | 核心局部逆映射更新算子（`rust/pm-sdk/src/liquify/dab.rs`） | 防折叠与边缘连续性机制 |
|---|---|---|
| **推挤 (`Push`)** | 沿鼠标位移反向采样 $\mathbf{u}_{\text{dst}} = \mathbf{u} - s \cdot (\Delta u, \Delta v)$ 后复合既有场 | 双线性单元四角雅可比检测 `DabGeometry::folds`（$\det \le 0$）；若折叠则执行 $2^5 = 32$ 细分步速度积分 `integrate_push`，仍折叠则安全拒收该笔触 |
| **左推 (`PushLeft`)** | 在各向同性网格像素空间正交旋转 $90^\circ$：$u_{\text{dst}} = u - s \Delta v \frac{H_m}{W_m},\; v_{\text{dst}} = v + s \Delta u \frac{W_m}{H_m}$ | 消除非正方形画幅直接旋转 UV 导致的斜交畸变；乘以 `freeze * edge_w * direction`，支持 `Alt` 键即时反转为右推 |
| **擦除重建 (`Reconstruct`)** | 向恒等零位移场线性收敛 $\Delta\mathbf{u}' = (1 - \alpha)\Delta\mathbf{u}$，$\alpha = \operatorname{clamp}(w(r) k_{\text{rec}} f, 0, 1)$ | 仅乘 `freeze_w` 而不乘 `edge_w`，允许修图师在开启“固定边缘”时仍能彻底擦除靠近画幅边界的既有形变 |
| **平滑 (`Smooth`)** | 半径自适应跨步（`clamp(round(0.08 * R), 1, 8)`）5-tap 拉普拉斯位移均值插值 | 仅平滑累积变形场 `(dx, dy)` 的高频褶皱，绝不模糊底层图像像素纹理 |
| **旋转 (`Twirl`)** | 在各向同性像素坐标围绕笔刷中心旋转局部角 $\theta = w(r) k_{\text{twirl}} m$ 后映射回 UV 复合 | 随径向升余弦权重在圆周边界平滑退化为 $0^\circ$ 恒等旋转，支持 `Alt` 键反向旋转 |
| **收缩 (`Pucker`)** | 源坐标径向外扩采样 $\mathbf{u}_{\text{dst}} = \mathbf{c} + (\mathbf{u} - \mathbf{c})\big(1 + w(r) k_{\text{pucker}} f \cdot e\big)$ | 视觉向中心平滑聚拢，受冻结遮罩 $f$ 与 `pin_edges` 三次平滑边权 $e$（边距 `0.8%`）双重保护 |
| **膨胀 (`Bloat`)** | 源坐标径向内收采样 $\mathbf{u}_{\text{dst}} = \mathbf{c} + (\mathbf{u} - \mathbf{c})\max\!\big(1 - w(r) k_{\text{bloat}} f \cdot e,\, 0.05\big)$ | `0.05` 下界硬钳位防止笔刷中心点发生奇异坍缩或符号翻转 |
| **冻结 (`Freeze`)** | 基于单笔基准快照 `MaskStroke::base` 取极小值更新：$f' = \min\!\big(f,\, f_{\text{base}}(1 - w \cdot s_p)\big)$ | 最强笔触胜出，同一笔内反复涂抹绝不叠加不透明度，实时渲染半透明红宝石色 `[238, 43, 91]` 蒙版叠加层 |
| **解冻 (`Thaw`)** | 基于单笔基准快照取极大值恢复可动性：$f' = \max\!\big(f,\, f_{\text{base}}(1 - w \cdot s_p) + w \cdot s_p\big)$ | 支持同一笔触中途按下/松开 `Alt` 自动刷新基准快照并无缝反转冻结与解冻方向 |

### 5.2 0 帧延迟 `LiveLiquify` 显存直通与 `.pmn` 无损序列化

- **显存双槽直通渲染（`~0.3 ms`）**：
  - `LiveLiquify` 在显存中持久驻留液化前基准纹理的两个槽位——全画幅 `overview` 与放大视口 `tile`（当用户缩放平移而新瓦片尚在后台准备时，按 `(source, base_fingerprint, size)` 自动回退至 `overview` 槽位，杜绝黑屏闪烁）。
  - 鼠标拖拽过程中，CPU 仅快照并更新单次笔触圆域包围盒内的网格点，随即将紧凑位移缓冲上传 GPU 存储缓冲并同步调度 `warp.wgsl`（`16×16` 计算工作组，`|\Delta| < 1e-6` 零位移像素短路直拷贝，活跃像素执行 16-tap Catmull-Rom 双三次采样，单帧 GPU 分发耗时仅 `~0.3 ms`）。
  - 计算结果在当前 `egui` 渲染通道提交前直写已注册的原生显示纹理，达成 **0 帧延迟、稳定 60fps+** 的跟手交互，并支持实时叠加变形网格线、红宝石保护蒙版、“还原变形 / 全局减弱 50%”（`LiquifyState::scale_warp`）及按住 `\` 键瞬时原图对比。
- **一键 AI 语义冻结与 `LiquifySavedStateV3` 无损持久化**：
  - 工具面板提供 **保护人脸、保护五官、保护人物、保护背景** 四个 AI 一键冻结按钮（以及反选冻结、清除冻结），通过 `LiquifyState::freeze_from_mask` 将上游语义分割掩码双线性重采样后以 `min` 并集写入 `freeze` 通道，令修图师在推拉背景杂物或局部裙摆时绝不误伤五官与主体轮廓，同时支持 `map_display_box_to_repair` 将液化后显示空间选区精确逆投回液化前修复空间。
  - 持久化层面，`LiquifySavedStateV3`（`rust/pm-sdk/src/liquify/field.rs`）不保存冗长且存在跨平台浮点重放漂移的历史笔触序列，而是将 `{ version: 3, width, height, pinEdges, data }` 中的三平面 `[dx, dy, freeze]` 编码为 IEEE-754 小端二进制 Base64 JSON（共 `12 * width * height` 原始字节，1024 网格序列化仅需 `~2 ms`，导入时向下兼容 V2 并在跨尺寸复用时自动双线性重采样）。同时，`LiquifyState::content_digest` 仅针对活跃几何平面 `(width, height, pin_edges, dx, dy)` 计算 SHA-256 摘要（故意排除 `freeze` 蒙版变动以避免无效重渲染缓存失效），序列化载荷随 `.pmn` 多图工程容器经 `zstd` 压缩与 `$pmBlob` 内容寻址去重落盘，兼顾 `32` 步会话级撤销/重做与 100MP 分块全分辨率无损导出（通过 `max_displacement_uv` 自动外扩分块采样窗口，实现跨块零接缝）。

---

## 6. 核心设计权衡与工程取舍

| 架构决策维度 | 采用方案 | 放弃的替代方案 | 核心工程收益与取舍依据 |
|---|---|---|---|
| **多算子复合与重采样** | 位移空间反向重映射复合 + `s1_geometry.wgsl` 单次自适应 Catmull-Rom 采样 | 按功能模块顺序执行多道图像级纹理扭曲 | 彻底消除多遍插值引起的高频细节衰减与累积量化噪声，同时复用到 L2 精修语义掩码对齐。 |
| **大强度多滑杆防折叠** | 分层雅可比阈值（`0.30 / 0.25 / 0.20`）+ 脏区位集 `5×5` / 四角 `3×3` 调和松弛 | 全局限制单滑杆最大幅度，或放任向量线性叠加 | 保留单滑杆与组合滑杆的充足塑形上限，同时在数学上根除中心差分盲视的棋盘格振荡与边缘撕裂。 |
| **遮挡、多人与背景保护** | 双向射线阻尼 + 狄利克雷硬钉选 + $\sigma=3.0$ 邻座高斯排斥 + 交叠熔断器 | 在 Delaunay 三角网中直接插入大量静态背景/手指固定顶点 | 避免密集刚性三角顶点在交界处产生折线断崖与狭长退化三角形，实现托腮手指零拉扯、邻座零串扰与门框笔直。 |
| **口腔露龈笑修饰** | S1 前置 `remove_gingiva.wgsl` 口腔镂空 + 90 顶点双三次下拉上唇回填 | 在全局面部位移场中直接向下推拉上唇网格点 | 彻底隔离上唇下拉与门牙纹理，杜绝门牙随上唇一并被拉长变形，且金字塔各层级与导出切片严格一致。 |
| **全身增高与长腿几何** | 4 节点头顶留白积分条带（刚体上移头胸）+ 实测鞋底净空四向长腿条带 | 全画幅均匀纵向拉伸或无姿态校验的固定区间拉伸 | 杜绝增高导致脸型变窄、鞋底切边或坐姿/半身照畸变，多人合影遇到面部或躯干越界交叠自动安全熔断。 |
| **手工交互液化与持久化** | 显存双槽底图 `LiveLiquify`（`~0.3 ms` `warp.wgsl`）+ `LiquifySavedStateV3` 场快照 | 每次笔刷移动重跑全管线，或持久化无限增长的鼠标笔触序列 | 将交互延迟降至 0 帧亚毫秒级，工程体积恒定可控，且跨平台加载与分块导出严格逐位一致。 |

---

## 7. 相关技术文档导航

- **上游语义理解与多人身份关联**：参阅 [多人检测配准、测地归属切分与全场景语义蒙版体系](multi-person-and-masking.md)，了解 194 点全头颅关键点、17 点人体骨架与精细部位掩码如何驱动本章的 `SemanticWarpGuard` 及分角色形变倍率路由。
- **下游人像肤质、五官与妆容精修**：参阅 [AI 人像肤质、五官与妆容精修引擎](portrait-retouch-engine.md)，了解 `DenseWarpField` 如何反向对齐 L2 精修掩码并与双下巴、法令纹及程序化美妆无缝协同。
- **场景线性计算图与分块全分辨率导出**：参阅 [场景线性 GPU 渲染管线与受限显存分块导出](gpu-rendering-and-export.md) 与 [工作区架构、场景线性 GPU 渲染与多级缓存设计](architecture.md)，了解 `s1_geometry.wgsl` 在 100MP 分块导出中的保守源窗口回溯与 `Rgba32Float` 坐标精度保障。
- **神经流与分割模型蒸馏验收**：参阅 [模型训练算法、损失设计与双层验收方法](model-training.md)，了解 `face_fluency_flow`、`body_condition`、`body_shaping` 与 `body_shaping_local` 的在线蒸馏训练与双层实拍验收标准。
