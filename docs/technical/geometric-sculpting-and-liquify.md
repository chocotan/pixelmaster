# 神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化

在高像素 RAW 商业人像与全身摄影后期中，几何形变与液化塑形长期面临五项核心工程难题：**多道图像级形变串联导致的重采样高频糊化**、**多滑杆极限叠加引发的局部网格折叠与像素撕裂**、**瘦脸或瘦身牵连背景门框与墙砖弯曲**、**手指托腮或手臂交叠时的前景拉扯鼓包**，以及**高分辨率画布上手工笔刷液化的交互延迟**。PixelMaster Studio 在 `pm-ai`、`pm-gpu-engine`、`pm-sdk` 与 `pm-desktop` 四层架构中构建了端到端统一逆映射几何引擎，从数学拓扑与 GPU 管线层面系统性消除了上述痛点。

> [!IMPORTANT]
> **核心技术壁垒与关键指标速览**
> - **四层统一逆映射位移场与单次高阶采样**：将解析局部核、移动最小二乘与薄板样条（MLS / TPS）、解剖参数化网格（526 顶点 UV 图集、125 顶点小脸与 3D 旋转网格、197 顶点小头网格）及神经网络稠密流（`face_fluency_flow`、`body_shaping`）在连续位移空间严格反向复合，最终在 `s1_geometry.wgsl` 中与光学畸变合并执行**单次** Catmull-Rom 双三次逆映射采样，保持 100MP 原片毛孔与发丝锐度。
> - **全自由度解剖微塑体系**：提供 **30+ 项面部与五官滑杆**（支持轮廓、眼、眉、鼻、嘴、额头与发际线左右独立微调及男女老幼角色自适应倍率）与 **20+ 项全身比例塑形**（覆盖双阶段全身美体、11 类局部语义引导塑形、孕妇护腹安全模式及四向姿态自适应增高/长腿）。
> - **正雅可比行列式（Positive Jacobian）防折叠硬保证**：建立中心差分与双线性单元四角分层阈值（`0.30 / 0.25 / 0.20`），配合 `5×5` / `3×3` 迭代调和松弛（Harmonic Relaxation）与增量脏区位集（Bitset）局部重算，确保任意组合滑杆满强度叠加实现**零网格自交、零镜像翻转、零阶跃断崖**。
> - **像素级语义阻尼与遮挡护栏**：联动多槽位人体与面部精细分割掩码，刚性锁定眼球、牙齿、眼镜框与帽饰；利用狄利克雷（Dirichlet）硬钉选与 C¹ 预衰减保护托腮手指不拉扯变形，并在人物轮廓外快速平滑衰减以守护背景直线。
> - **0 帧延迟 60fps `wgpu` 交互液化（`LiveLiquify`）**：显存常驻全图与视口瓦片双槽底图，鼠标拖拽仅增量更新局部笔刷包围盒并调度 `warp.wgsl`（单帧 GPU 分发耗时 `~0.3 ms`），支持一键 AI 语义冻结与 `.pmn` 工程无损序列化重放。

---

## 1. 四层复合几何形变架构与统一坐标空间

传统修图管线往往按“美体 → 瘦脸 → 五官 → 手工液化”顺序多次读写像素缓冲，每经过一次双线性或双三次插值便损失一层奈奎斯特高频纹理。PixelMaster Studio 严格区分**位移场代数复合**与**像素重采样**：所有自动几何算子统一表达为目标像素 $\mathbf{p}_{\text{dst}}$ 到源图坐标 $\mathbf{p}_{\text{src}}$ 的逆映射后向位移场（Backward Displacement Field）$\Phi(\mathbf{p}) = \mathbf{p} + \Delta\mathbf{u}(\mathbf{p})$。

对于正向依次施加的两个几何变换 $T_2 \circ T_1$，其逆映射并非简单向量相加，而是遵循严格的**反向重映射复合律（Backward Remap Composition）**：

$$\Phi_{1 \to 2}(\mathbf{p}) = T_1^{-1}\!\left(T_2^{-1}(\mathbf{p})\right) = \mathbf{p} + \mathbf{d}_2(\mathbf{p}) + \mathbf{d}_1\!\left(\mathbf{p} + \mathbf{d}_2(\mathbf{p})\right)$$

`rust/pm-ai/src/warp/dense.rs` 与 `rust/pm-ai/src/warp/dense/execute.rs` 按与正向解剖形变相反的次序，将四类异构几何求解器统一归约至最大长边 `768` 的宽高比保持晶格 `DenseWarpField`（单元中心严格对齐半像素坐标 $(i + 0.5) \cdot S / G - 0.5$），并同源服务于 S1 线性主渲染管线与 L2 AI 精修语义掩码反向对齐：

| 形变求解层级 | 代表模块与着色器 | 空间表征与坐标约定 | 承载的核心塑形功能 |
|---|---|---|---|
| **L1 神经网络稠密流层** | `rust/pm-ai/src/face_flow.rs`、`rust/pm-ai/src/body_shaping_v1.rs` | 人脸 `512×512` / 人体 `256×256` 规范对齐光流，仿射逆投影回源像素 | 面部轮廓流畅度（消除颧弓外扩与脸颊凹凸）、双阶段条件全身美体 |
| **L2 解剖参数化网格层** | `rust/pm-ai/src/warp/uv_mesh/field.rs`、`face_surgery.wgsl`、`body_shaping_legs.rs` | 526 点 UV 图集、125/222 面部三角网、197 点小头网、10 点长腿条带 | 小脸、3D 姿态微调、V 脸、三庭人中、发际线/颅顶蓬松、小头、长腿/增高 |
| **L3 MLS / TPS 与解析核层** | `aux_warp_mls.wgsl`、`aux_warp_analytic.wgsl`、`neck_local_warp.rs` | Mode A 刚性移动最小二乘、正则化薄板样条、Mode B 椭圆局部核 | 左右对称液化、颧骨/下颌/太阳穴轮廓、眼眉鼻嘴微调、天鹅颈与肩臂腰胯胸 |
| **L4 手工交互差分液化层** | `rust/pm-sdk/src/liquify/`、`rust/pm-desktop/src/display/warp.wgsl` | 长边上限 `1024` 的归一化 UV 差分场 `(du, dv)` 与 `freeze` 掩码平面 | 7 种实时推拉/旋转/缩放/平滑/重建笔刷、AI 一键语义冻结、固定边缘 |

```mermaid
flowchart TD
    subgraph Inputs["多模态解剖与语义输入 (pm-ai)"]
        LM["194 点面部关键点 + 3D 姿态角"]
        POSE["17 点人体骨骼姿态 + 朝向判定"]
        SEM["多槽位语义库 + 11 类局部部位掩码"]
    end

    subgraph FaceSolver["面部多层逆映射求解器 (warp::dense::execute)"]
        F_MESH["解剖拓扑网格层: 125 点小脸/3D + 27 射线颅顶 + 5 环蓬松 + 526 点 UV 图集"]
        F_CONT["光滑轮廓与 MLS/TPS 层: 颧骨/下颌/额头基函数 + 正则化 TPS 对称液化"]
        F_ORG["解析五官核层: Mode B 局部椭圆缩放/推挤/旋转 + 眼部对称调和"]
        F_FLOW["神经稠密流层: face_fluency_flow (512x512 轮廓流畅光流)"]
        F_JAC["语义钉选 + 正雅可比调和松弛 (阈值 0.30 / 0.25 / 0.20)"]
        F_MESH --> F_CONT --> F_ORG --> F_FLOW --> F_JAC
    end

    subgraph BodySolver["全身条件路由与比例求解器 (PreparedBodyProgram)"]
        B_COND["body_condition 体型路由 + 孕妇护腹开关"]
        B_FLOW["双阶段神经美体流: body_shaping F1 -> 骨骼前向传递 -> F2"]
        B_LOC["局部解析与结构网格: 197 点小头 / 天鹅颈 / 肩臂腰胯胸"]
        B_PROP["分段比例积分: 四向长腿条带网格 + 4 节点无损增高晶格"]
        B_COND --> B_FLOW --> B_LOC --> B_PROP
    end

    subgraph GpuExec["单次高阶重采样与实时交互液化 (pm-gpu-engine & pm-desktop)"]
        COMP["全身逆坐标采样面部场: DenseWarpField (RG32Float)"]
        S1["s1_geometry.wgsl: 裁剪/透视 + Lensfun 光学畸变 + 单次 Catmull-Rom 采样"]
        GING["remove_gingiva.wgsl: 口腔镂空与 90 顶点牙龈微缩回填"]
        LIVE["LiveLiquify + warp.wgsl: 归一化差分 UV 笔刷场 (0 帧延迟 60fps)"]
    end

    LM --> FaceSolver
    SEM --> FaceSolver
    POSE --> BodySolver
    LM --> BodySolver
    SEM --> BodySolver
    F_JAC --> COMP
    B_PROP --> COMP
    COMP --> S1 --> GING --> LIVE
```

在 GPU 渲染侧，该统一架构通过三条协同通路保证精度与吞吐：

1. **硬件辅助网格复合与指令表构建**：针对包含多脸重叠保护的 `HeadNarrow` 窄脸手术网格，`rust/pm-gpu-engine/src/passes/face_surgery.rs` 驱动 `rust/pm-gpu-engine/src/shaders/face_surgery.wgsl` 在 `1/4` 源图尺寸的 `Rgba32Float` 帧缓冲上执行硬件三角形光栅化与反向纹理查表复合；局部控制点与五官解析指令表亦支持由 `rust/pm-gpu-engine/src/passes/warp_build/` 串联 `aux_warp_common.wgsl`、`aux_warp_mls.wgsl`（Mode A 刚性移动最小二乘）与 `aux_warp_analytic.wgsl`（Mode B 解析核）直接生成 `Rg32Float` 位移纹理。
2. **S1 几何阶段单次自适应 Catmull-Rom 采样**：在 `rust/pm-gpu-engine/src/shaders/s1_geometry.wgsl` 中，旋转裁剪、透视校正、256 点 Lensfun 径向/切向光学畸变与 `DenseWarpField` 位移向量在连续浮点坐标域一次性叠加。对于未发生位移且无镜头畸变的像素（`disp_len <= 1e-4`），着色器保持恒等双线性采样以消除无谓振铃；在 `disp_len ∈ (1e-4, 0.25]` 过渡带内通过 `smoothstep` 平滑混入 16-tap 精确 FMA Catmull-Rom（`catmull`）或硬件双线性合并的 9-tap 双三次核（`catmull9`），实现零接缝锐利重采样。
3. **手工液化后置解耦**：配方几何产出的场景线性画面经 S2–S7 精修与调色定稿后，再由 `pm-sdk::liquify` 的归一化 UV 差分场在末端独立映射，使手工推拉笔触永远无需触发上游 RAW 解码或 AI 模型重算。

---

## 2. 面部精细微塑与神经轮廓流畅场

面部几何引擎（`rust/pm-ai/src/warp/mod.rs`、`rust/pm-ai/src/warp/face/`、`rust/pm-ai/src/warp/uv_mesh/`）建立在 **194 点高精度解剖关键点**（142 基础点 + 52 扩展轮廓与五官亚区点）及 3D 欧拉姿态角之上，在任意歪头、侧脸与多人合影下维持严密的解剖一致性。

### 2.1 局部解剖坐标系与 30+ 五官左右独立求解

求解器以双瞳连线与鼻根—鼻尖轴构建眼对齐局部标架 `FaceFrame`。在计算窄脸与 `FaceWarp3D`（`face3d_pitch` / `face3d_yaw` / `face3d_roll` 及 `smile_3d`）时，`rust/pm-ai/src/warp/head_narrow.rs` 将欧拉旋转 $R_z(\text{roll}) R_y(\text{yaw}) R_x(\text{pitch})$ 转换为单位四元数并取对数映射（Quaternion Logarithm），彻底规避大角度平面倾斜下的欧拉角万向节耦合畸变；当检测到大侧脸（鼻翼至两侧太阳穴距离比超过 `3.06:1`）时自动收紧远端脸缘自由度。同时，`LiquifyParams::scale_face_controls` 支持按人物角色智能路由形变倍率（女性 `1.0x`、男性 `0.25x`、长者 `0.15x`、儿童 `0.0x` 防变形保护）。

| 面部解剖分区 | 细分控制滑杆（支持主控与左右独立分量） | 核心几何求解器 | 关键语义保护位与边界约束 |
|---|---|---|---|
| **宏观脸型与三庭** | 小脸、瘦脸（左/右）、脸宽（左/右）、V 脸（左/右）、短脸、中庭、下庭、人中、3D 俯仰/偏航/翻滚 | `SmallFaceField` (125 点) + `UvMeshField` (526 点 UV 图集) + `HeadNarrow` | 锁死内五官刚性（`organ_lock`），前额至颈部连续羽化，多脸邻近距离衰减 |
| **颌面骨相与下巴** | 轮廓流畅、颧骨（左/右）、下颌（左/右）、太阳穴（左/右）、下巴长短、尖下巴（左/右）、丰/收下巴、缩双下巴、左右对称 | `face_fluency_flow` + `CanonicalContourField` + `TpsSymmetryField` | 耳廓膨胀护栏（`ear_shield`）、衣领与背景衰减、托腮手指 C¹ 预衰减 |
| **前额、发际与颅顶** | 额宽（左/右）、额高（左/右）、发际线、高颅顶、颅顶最高点、头发蓬松（总/左/右） | `ForeheadField` + 27 射线 `CranialArchField` + 5 环 `HairVolumeMeshField` | 保护面部核心区（`face_core_lock`）、纯背景零泄漏与帽饰刚性（`headwear`） |
| **眼部与眉部精雕** | 眼大小/眼高/眼宽/眼位/眼距/倾斜/内外眼角/眼睑下至/瞳孔（均含左/右）、高低眼对称；眉高低/粗细/长短/倾斜/眉尾/眉距/眉形（均含左/右） | Mode B 椭圆各向异性缩放、推挤与旋转指令表（`face/eyes.rs`, `face/brow.rs`） | `PROTECT_SEM_GLASSES` 锁死镜框镜片，`PROTECT_SEM_BROWS` 防大眼拉动眉弓 |
| **鼻部、唇部与牙龈** | 鼻大小/鼻长/鼻尖/鼻翼/鼻梁/山根/移位；嘴大小/嘴宽/嘴位/上下唇/M 唇/微笑/3D 微笑；收牙龈（总/左/右） | Mode B 局部算子（`face/nose.rs`, `face/mouth.rs`）+ `remove_gingiva.wgsl` | `PROTECT_SEM_EYES` 防山根拉扯内眼角，`PROTECT_SEM_TEETH` 与口腔镂空护牙 |

在 `rust/pm-gpu-engine/src/shaders/aux_warp_analytic.wgsl` 与 CPU 对齐求值器中，五官 Mode B 解析核在局部旋转椭圆坐标系 $\mathbf{u} = R^T(\mathbf{p} - \mathbf{c}) \oslash \mathbf{r}$（紧支集 $r^2 = \|\mathbf{u}\|_2^2 < 1$）内具备严格的 C¹ 零导数边界衰减：

$$\Delta\mathbf{p}_{\text{scale}}(\mathbf{p}) = -\operatorname{clamp}(k, -0.25, 0.25)\,(1 - r^2)^2\,(\mathbf{p} - \mathbf{c})$$

$$\Delta\mathbf{p}_{\text{push}}(\mathbf{p}) = -\left[\frac{1 - r^2}{\|\mathbf{u} - \Delta\mathbf{u}\|_2^2 + (1 - r^2) + 10^{-6}}\right]^2 \mathbf{v}$$

每步位移均乘以目标点与源采样点的**双向保护权重乘积** $w_{\text{eff}}(\mathbf{p}) = w(\mathbf{p}) \cdot w\!\left(\mathbf{p} + \Delta\mathbf{p} \cdot w(\mathbf{p})\right)$，从根本上阻止鼻翼或嘴角形变侵入邻近眼球或牙齿。

### 2.2 `face_fluency_flow` 神经轮廓流畅场与关键点前向对齐

手工滑杆难以单独抚平颧弓外扩与下颌缘局部凹凸。`rust/pm-ai/src/face_flow.rs` 引入 `512×512` 神经稠密光流模型 `face_fluency_flow.onnx`：

1. **Umeyama 相似变换与 45 点轮廓环掩码**：通过闭式二维 Umeyama 最小二乘拟合（正脸取前 142 点、大侧脸取全 194 点，并校验模板 SHA-256），将人脸对齐至 `512×512` 规范空间；第 4 输入通道光栅化 `45` 点脸颊—下颌轮廓带（`P159..164` 与 `P109..147`，内外半径 `13..39.5 px`）并与剔除手部后的前景掩码相乘、施加 $\sigma = 1.5$ 高斯柔化，引导网络仅针对真实颌面骨相轮廓预测光滑后向位移流。
2. **双曲正切幅值软限幅与关键点前向传播**：采样位移在 `0.65 * max_res` 之上接入 `tanh` 软膝盖限幅（`max_res = max(0.08 * frame_bw, 3.5)`），并在 `8 px` 裁剪边界处以三次平滑窗归零。更为关键的是，在正向逻辑中轮廓流畅度先于瘦脸与五官生效；因此 `rust/pm-ai/src/warp/dense/execute.rs` 中的 `forward_warp_face_with_smooth_flow` 先通过 **3 次不动点迭代**（$\mathbf{p}_{k+1} = \mathbf{p}_{\text{src}} - \Delta\mathbf{u}(\mathbf{p}_k)$）将 194 个关键点前向映射至流畅化后的脸缘，再构建下游 UV 网格与五官算子，并在逆映射求值时将 `face_fluency_flow` 置于末尾采样，确保复合滑杆严丝合缝、绝不脱靶。

### 2.3 托腮手指防拉扯保护与 `remove_gingiva.wgsl` 牙龈微缩

- **手指/手掌遮挡防拉扯护栏**：当人物托腮、比心或手部贴近脸颊时，普通液化会将手指一并向内拉弯甚至在指尖边缘制造脸颊鼓包。`SemanticWarpGuard`（`rust/pm-ai/src/warp/dense/semantic.rs`）融合精细部位分割 `FineSemantic::{LeftHand, RightHand, LeftLowArm, RightLowArm}` 与局部美体手部类别（ID `5 / 6`），构造与脸宽成比例的 C¹ 高斯预衰减场 `hand_occ_keep` 及目标/源点双向射线乘积门控（`keep_dst * keep_src`）。在神经轮廓流、保角小脸与局部五官形变中，确认手部像素同时激活硬钉选掩码 `hand_pin_mask`，令贴脸手指纹丝不动且邻近脸颊位移平滑过渡（斜率 $|\partial u / \partial x| < 0.65$）。
- **口腔牙龈微缩与唇齿重塑**：针对露龈笑修饰（`gum_reduce` 及左右独立分量），直接拉伸全图网格极易导致门牙变形。引擎将其独立为专用 GPU 渲染通道 `rust/pm-gpu-engine/src/passes/remove_gingiva.rs`（着色器 `rust/pm-gpu-engine/src/shaders/remove_gingiva.wgsl`，数据准备 `rust/pm-ai/src/warp/gingiva/native.rs`）：首先提取所属人脸的 `OralCavity + Teeth` 语义并集写入局部口腔掩码（保留 `Lips` 可自由移动），依次执行上唇预位移（`fs_upper_lip`）与口腔前景 Alpha 镂空（`fs_cutout_lip`），随后在 `90` 顶点唇龈重塑网格上以 9-tap 双三次核下拉上唇覆盖暴露牙龈（`fs_reshape`），最后经 `fs_backfill` 将重塑唇缘无损回填至原图牙齿之上，实现牙釉质零形变的自然收龈效果。

---

## 3. 条件路由驱动的 AI 全身美型与增高/长腿比例求解器

全身几何引擎由 `PreparedBodyProgram`（`rust/pm-ai/src/warp/body_shaping_program.rs`）统一编排，按 **`F1 -> F2 -> 局部解析与结构网格 -> 长腿 -> 增高`** 的解剖因果链构建，在逆映射阶段再与面部场精确复合（`face_field.sample_at_source(body_source)`）。

### 3.1 体型条件路由、双阶段神经流与 11 类局部塑形

1. **体型条件判别与孕妇护腹安全开关**：`rust/pm-ai/src/body_condition_v1.rs`（`body_condition.onnx`）在对齐人像代理图上输出严格校验的二分类 Logits，为每位人物自动匹配常规美体条件路由（`condition ∈ {0, 1}`）。一旦用户开启**孕妇保护**（`pregnant_protect > 0.5`），`SceneKey::for_materials`（`rust/pm-ai/src/body_shaping_scene.rs`）立即将目标人物的条件码强制切换至护腹专用的 `condition = 2`，并在局部腰腹算子中联动抑制腹部向内挤压。
2. **双阶段闭环神经美体流（`body_shaping`）**：`rust/pm-ai/src/body_shaping_v1.rs`（`body_shaping.onnx`）接收 `[1, 3, 256, 256]` 图像裁片、`[1, 14, 256, 256]` 骨骼热力图与离散 `condition` 张量，输出第一阶段后向流 `F1`。当主滑杆推满（`body_slim ≈ 100`）且启用进阶增量（`body_slim_inc > 0`）时，引擎绝不简单放大 `F1` 向量，而是由 `infer_feedback_scopes` 先重构阶段一中间图像 `O1`，利用带回溯线搜索的阻尼牛顿法（`RawBodyScene::forward`，残差收敛阈值 `0.002 px`）将高置信度骨骼关节点前向投射至 `O1` 空间，再真实执行第二次网络推理获得 `F2`，最终在 `768` 规范晶格上按 `d(p) = d2(p) + d1(p + d2(p))` 完成双阶段无折叠复合（`rust/pm-ai/src/warp/dense/body_field.rs`）。
3. **11 类局部掩码与解析/结构网格塑形**：`rust/pm-ai/src/body_shaping_local_v1.rs`（`body_shaping_local.onnx`，输出 `[1, 11, 512, 384]`）独立预测 11 类局部身体部位标签（其中类别 `5 / 6` 专用于手部与前臂刚性保护，类别 `1..=4` 定位上下臂）。在此基础上，`rust/pm-ai/src/warp/body_local_kernels.rs`、`rust/pm-ai/src/warp/neck_anchors.rs` 与 `rust/pm-ai/src/warp/neck_local_warp.rs` 依次执行模块化局部塑形：
   - **小头与颈部精修**：`little_head` 构建 197 顶点 3 环结构化头部缩放网格；`neck_anchors.rs` 仅凭 194 点下颌线与可选耳肩关键点即可在不依赖裸露颈部皮肤掩码的前提下稳健估计颈椎轴线（无惧长发或高领遮挡），驱动 `slim_neck` / `neck_len`（椭圆形四次推拉核 + Felzenszwalb-Huttenlocher 欧氏距离变换生成的 `Mask 15` 双向颌面保护）与 `swan_neck` 天鹅颈；
   - **躯干与四肢精雕**：采用无网格升余弦光滑核求解直角肩（`right_shoulder`）、肩宽（`shoulder_width`）、瘦手臂（`slim_arm`）、瘦腰（`slim_waist`）、大小腿联动纤细（`thigh` / `calf`）与身体线条流畅（`body_fluency`）；辅以双中心球面径向丰胸（`chest_enlarge`）、30 步序贯上提（`chest_lift`）、双轮自刷新美胯（`hips`）及连贯上身比例微调（`waist_len` / `upper_body_len`）。

| 全身塑形子系统 | 覆盖参数（20+ 项全身与局部控制） | 几何求解核与空间网格 | 安全门禁与语义保护策略 |
|---|---|---|---|
| **全局双阶段美体** | 全身美型 `body_slim`、进阶强化 `body_slim_inc`、线条流畅 `body_fluency` | `256×256` 条件神经流 `F1` + 骨骼牛顿前向投射 `O1 -> F2`，`768` 晶格复合 | `body_condition` 自动路由；`pregnant_protect` 切换 `condition = 2` 护腹模式 |
| **头颈比例与天鹅颈** | 小头 `little_head`、瘦脖 `slim_neck`、长脖 `neck_len`、天鹅颈 `swan_neck` | 197 顶点 3 环结构化头网 + 194 点颈椎轴估计 + 椭圆四次推拉核 | `Mask 15` 欧氏距离变换双向护脸，无惧长发与高领遮挡 |
| **肩臂胸腰胯局部精雕** | 直角肩、肩宽、瘦手臂、丰胸、提胸、瘦腰、腰长、上身长、美胯、瘦大腿/小腿 | 无网格升余弦核、双中心球面径向核、30 步序贯上提、双轮自刷新圆滑核 | 11 类局部掩码 ID `5 / 6` 刚性护手，`body_bg_protect` 紧致前景光晕防背景弯曲 |
| **四向长腿与无损增高** | 长腿 `long_legs`、大腿比例 `long_legs_thigh`、小腿比例 `long_legs_calf`、增高 `body_height` | 5 行 10 顶点四向有向条带网格 + 4 节点头顶留白积分条带 / `11×11` 单调晶格 | 拦截坐姿/特写/裁切照；头胸刚体平移保脸型；实测鞋底净空防切边；多人交叠熔断 |

### 3.2 四向长腿、4 节点无损增高与多人同框隔离

针对传统拉腿工具常见的“膝盖拉扁、鞋底悬空或切边、坐姿误拉、多人串扰”缺陷，比例求解器构建了分段等距积分比例模型：

- **四向分段长腿求解（`rust/pm-ai/src/warp/body_shaping_legs.rs`）**：自动识别站立、倒置与左右横卧四种主轴朝向（`VerticalDown / VerticalUp / HorizontalRight / HorizontalLeft`），并拦截大头特写（头部占比 `> 0.45`）、坐姿/深蹲（双膝角 `< 142°` 或大腿透视缩短比 `< 0.72`）及半身裁切照。设主滑杆归一化强度为 $p$，大腿与小腿子滑杆微调量为 $u, v$，有效拉伸率按 $t = 0.88(1 + u)p,\; c = (1 + v)p$ 耦合；控制膝线下移 $-0.20 L_{\text{calf}}$ 避开髌骨变形，踝部上方保留 $+0.08 L_{\text{calf}}$ 鞋履保护领口，并从前向映射后的 `WholePerson` 语义掩码实测鞋底净空（`measure_sole`），在公共增益上限与单段应变上限（$\le 0.65$）约束下生成 5 行 10 顶点有向条带网格 `LongLegStripMesh`。
- **4 节点分段积分无损增高（`rust/pm-ai/src/warp/body_shaping_height.rs` & `body_shaping_height_items.rs`）**：当头顶上方留白充足（$y_{\text{head}} \ge 0.015 H$）时，`HeightStripWarp` 令向上增高量 $\Delta \le 0.70 y_{\text{head}}$，定义四段连续逆映射 $y_{\text{src}}(y)$（设 $d_1 = y_{\text{head}} - \Delta,\; d_2 = y_{\text{start}} - \Delta,\; d_3 = y_{\text{ankle}}$）：

$$y_{\text{src}}(y) = \begin{cases} y \cdot \dfrac{y_{\text{head}}}{d_1}, & 0 \le y \le d_1 \quad\text{（仅压缩头顶纯空白留白）} \\ y + \Delta, & d_1 < y \le d_2 \quad\text{（头、肩、胸刚体平移，零脸型变窄）} \\ y_{\text{start}} + (y - d_2)\dfrac{d_3 - y_{\text{start}}}{d_3 - d_2}, & d_2 < y \le d_3 \quad\text{（腰腿区间均匀拉长）} \\ y, & d_3 < y \le H \quad\text{（踝部以下鞋底与地面完全锚定）} \end{cases}$$

  若头顶紧贴画幅顶边，则自动回退至严格单调的 `11×11` 等比修长晶格（`HeightLattice11`，最大横向收敛 `4%`，脚部施加 `0.25x` 阻尼）。
- **多人同框防串扰机制**：在 `rust/pm-ai/src/warp/dense/body_field.rs` 中，每位人物的 `256×256` 方形流场在他人包围盒区域乘以高斯排斥掩码（`NEIGHBOR_EXCLUSION_SIGMA_768 = 3.0`），重叠人物间采用反向重映射复合而非同点累加；全局长腿/增高模式下自动校验主人物资格，一旦拉伸带与他人的面部或躯干发生越界交叠（`FaceProtection` / `TorsoOverlap`）即刻安全熔断，确保多人合影各自独立、互不拉扯。

---

## 4. 正雅可比（Positive Jacobian）调和松弛防折叠与语义阻尼护栏

### 4.1 二维逆映射雅可比行列式的拓扑物理意义

设二维连续逆映射为 $\Phi(x, y) = \big(x + u_x(x, y),\; y + u_y(x, y)\big)$，其局部线性化由 $2 \times 2$ 雅可比矩阵 $J(x, y) = I + \nabla \mathbf{u}(x, y)$ 描述：

$$J(x, y) = \begin{bmatrix} 1 + \dfrac{\partial u_x}{\partial x} & \dfrac{\partial u_x}{\partial y} \\ \dfrac{\partial u_y}{\partial x} & 1 + \dfrac{\partial u_y}{\partial y} \end{bmatrix}, \qquad \det J(x, y) = \left(1 + \frac{\partial u_x}{\partial x}\right)\left(1 + \frac{\partial u_y}{\partial y}\right) - \frac{\partial u_x}{\partial y}\frac{\partial u_y}{\partial x}$$

在微分几何与连续介质力学中，$\det J(x, y)$ 度量目标微元面积映射回源图微元面积的**有向局部面积比**：$\det J = 1$ 代表等面积保向映射；$0 < \det J < 1$ 代表源图局部拉伸放大；$\det J > 1$ 代表源图局部收缩；一旦某点出现 $\det J(x, y) \le 0$，即意味着逆映射在该处丧失局部单射性并发生**空间折叠与定向翻转**——反映在画面上便是多滑杆大强度叠加时的重影折痕、锯齿撕裂或像素镜像倒置。因此，严格维持全域 $\det J(x, y) > \tau > 0$ 是保证形变场构成保向微分同胚（Orientation-Preserving Diffeomorphism）的充要局部条件。

### 4.2 分层阈值（`0.30 / 0.25 / 0.20`）调和松弛与增量脏区重算

`rust/pm-ai/src/warp/dense/jacobian/`（含 `metrics.rs`、`relax.rs`、`corner_guard.rs` 与 `scratch.rs`）实现了零堆页中断的多级防折叠求解器：

| 防折叠阶段 | 判定算子与正雅可比阈值 | 松弛核与最大迭代轮数 | 针对性消除的拓扑退化形态 |
|---|---|---|---|
| **Stage 1 中心差分调和松弛** | 内部二阶中心差分 `CENTRAL_DET_MIN = 0.30` | `7×7` 脏区膨胀 + `5×5` 均值滤波，最多 `40` 轮 | 多滑杆叠加引起的宏观挤压折叠与锐利折痕 |
| **Stage 2a 内部收敛复核** | 松弛后中心差分 `INTERIOR_POST_DET_MIN = 0.25` | 纳入四角护栏局部 `3×3` 调和松弛队列 | 40 轮松弛后仍处于临界高应变的深层局部鞍点 |
| **Stage 2b 单元四角反棋盘格** | 双线性单元四角仿射行列式 `CORNER_DET_MIN = 0.20` | `3×3` 极值原理松弛（最多 `32` 轮，第 8 轮起 `0.94` 阻尼）+ `0.75` 兜底衰减 | 中心差分盲视的 `[0, 1.2, 0, 1.2]` 棋盘格高频振荡及网格边缘半单元折叠 |

1. **增量脏区与线程局部零分配工作区**：Stage 1 复用线程局部预分配内存 `JacobianScratch`，当违例点 `<= 128` 个时走时间戳（Stamped）单线程快速路径，大面积形变时自动切换至紧凑位集（Bitset）与 Rayon 并行路径；每轮仅快照拷贝活跃行跨度（`copy_active_spans`），且下一轮**仅增量检测上一轮修改点的 4-邻域**（`collect_next_bad`），正常滑杆拖拽零违例时单次扫描即刻返回。
2. **极值原理无断崖收敛**：Stage 2 的局部 `3×3` 调和平均严格满足离散调和函数极值原理（Discrete Maximum Principle），在平抑双线性纹理采样四角奇异点的同时，绝不在局部修正区与外围未修正区之间制造新的阶跃断崖。

### 4.3 刚性器官锁死、狄利克雷边界钉选与背景直线保护

- **刚性语义锁定与零渗漏钉选**：`SemanticWarpGuard` 为眼球虹膜（`eye_lock`）、暴露牙齿（`teeth_lock`）、眼镜框（`glasses_lock`，对细金属镜框先做 `~2 px` 形态学膨胀再高斯羽化）、眉毛（`brow_lock`）及帽饰（`headwear`）建立刚性锁定掩码。在调和松弛阶段，手部硬钉选掩码 `pin_mask` 与全身头部/手部核心保护区（`enforce_protected_fold_free`，`CORE_PROTECT = 0.90`）充当**狄利克雷零渗漏边界**，阻止 `5×5` 滤波将邻近脸颊或躯干的位移反向扩散进刚性手指或头部。
- **前景紧致包络与斜率受限边框羽化**：通过按最小脸宽自适应缩放轮廓光晕半径（`face_slim_bg_keep`）及全身前景双掩码（`BodyProtectMasks::fg_slim` / `fg_expand`，默认开启 `body_bg_protect`），位移在人物剪影外迅速平滑归零，紧贴脸侧或腰侧的门框、窗格与地砖直线依然笔直；同时画幅外框 `2%` 边缘带实施最大恢复斜率约束（`EDGE_RECOVER_SLOPE = 0.35`，满足 $(1 - 0.35)^2 = 0.4225 > 0.30$），确保边框归零过程自身绝不诱发雅可比折叠。

---

## 5. 60fps 原生 GPU 交互液化（`LiveLiquify`）与一键语义冻结

除参数化智能塑形外，专业修图师仍需像素级自由推拉微调。手工液化引擎由无头核心 `rust/pm-sdk/src/liquify/`、GPU 直通显示层 `rust/pm-desktop/src/display/live_liquify.rs`（着色器 `rust/pm-desktop/src/display/warp.wgsl`）与交互面板 `rust/pm-desktop/src/tools/panel/liquify.rs` 协同构成。

### 5.1 七种实时变形笔刷核与升余弦无折痕衰减

`LiquifyState` 在长边上限 `1024` 的等比例网格上维护归一化 UV 差分位移平面 `(dx, dy)` 与冻结平面 `freeze ∈ [0, 1]`。笔刷半径以 $\min(W, H)$ 归一化表达，确保预览与 100MP 全尺寸导出几何形态严格一致；径向权重预计算为 1000 点升余弦密度查找表 $w(r) = 1 - \big[\frac{1}{2}(1 - \cos \pi r)\big]^\gamma$（$\gamma \in [0.5, 2.5]$），保证笔刷外缘 $r = 1$ 处一阶导数 $w'(1) = 0$：

| 笔刷模式 | 核心局部逆映射更新算子（`rust/pm-sdk/src/liquify/dab.rs`） | 防折叠与边缘连续性机制 |
|---|---|---|
| **推挤 (`Push`)** | 沿鼠标位移方向反向采样复合 $\mathbf{u}_{\text{dst}} = \mathbf{u} - s \cdot \Delta\mathbf{m}$ | 四角雅可比检测 `DabGeometry::folds`；若自交则执行 5 步速度二分缩放复合 `integrate_push`，仍折叠则安全拒收 |
| **左推 (`PushLeft`)** | 沿笔触切线左法向正交推挤 $\mathbf{u}_{\text{dst}} = \mathbf{u} + s \cdot (-\Delta m_y, \Delta m_x)$ | 乘以 `freeze * edge_w * direction`，支持按住修饰键即时反转法向推拉 |
| **平滑 (`Smooth`)** | 半径自适应步长（`round(0.08 * R)`）5-tap 拉普拉斯位移均值插值 | 仅平滑累积变形场高频褶皱，不模糊底层图像像素纹理 |
| **旋转 (`Twirl`)** | 围绕笔刷中心施加局部角度 $\theta = w(r) \cdot k_{\text{twirl}} \cdot m$ 的二维旋转矩阵 | 随径向升余弦权重在圆周边界平滑退化为 0° 恒等旋转 |
| **收缩 (`Pucker`)** | 源坐标径向外扩采样 $\mathbf{u}_{\text{dst}} = \mathbf{c} + (\mathbf{u} - \mathbf{c})(1 + w(r) k_{\text{pucker}} m)$ | 视觉向中心平滑聚拢，受冻结遮罩与 `pin_edges` 边界双重保护 |
| **膨胀 (`Bloat`)** | 源坐标径向内收采样 $\mathbf{u}_{\text{dst}} = \mathbf{c} + (\mathbf{u} - \mathbf{c})\max(1 - w(r) k_{\text{bloat}} m, 0.05)$ | `0.05` 下界硬钳位防止中心点奇异坍缩翻转 |
| **擦除重建 (`Reconstruct`)** | 向恒等零位移场线性收敛 $\Delta\mathbf{u}' = (1 - \alpha)\Delta\mathbf{u}$ | 遵循 `freeze` 权重，仅擦除未冻结区域的既有液化变形 |
| **冻结 / 解冻 (`Freeze / Thaw`)** | 基于单笔基准快照 `MaskStroke` 取极值更新 `freeze` 通道 | 同一笔内反复涂抹绝不叠加不透明度，支持半途按键无缝反转 |

### 5.2 0 帧延迟 `LiveLiquify` 显存直通与 `.pmn` 无损序列化

- **显存双槽直通渲染（`~0.3 ms`）**：
  - `LiveLiquify` 在显存中持久驻留液化前基准纹理的两个槽位——全画幅 `overview` 与放大视口 `tile`（放大平移未命中新瓦片时无缝回退至 `overview`）。
  - 鼠标拖拽过程中，CPU 仅计算单次笔触圆域包围盒内的网格点更新，随即将轻量位移缓冲上传 GPU 并同步调度 `warp.wgsl`（`16×16` 计算工作组，零位移像素短路直拷贝，活跃像素执行 16-tap Catmull-Rom 双三次采样，单帧 GPU 耗时仅 `~0.3 ms`）。
  - 计算结果在当前 `egui` 渲染通道提交前直写显示纹理，达成 **0 帧延迟、稳定 60fps+** 的跟手体验，并支持实时叠加变形网格线、红宝石半透明保护蒙版及“按住对比 / 全局减弱 50%”。
- **一键 AI 语义冻结与 `.pmn` 无损序列化重放**：
  - 工具面板提供 **保护人脸、保护五官、保护人物、保护背景** 四个 AI 一键冻结按钮（及反选/清除冻结），通过 `LiquifyState::freeze_from_mask` 将上游语义分割掩码双线性重采样并取并集写入冻结通道，令修图师在推拉背景杂物或局部服装时绝不误伤五官与主体轮廓。
  - 持久化层面，`LiquifySavedStateV3`（`rust/pm-sdk/src/liquify/field.rs`）不保存冗长且存在跨平台浮点重放漂移的历史笔触日志，而是将定稿归一化场 `(dx, dy, freeze)` 编码为紧凑小端二进制 Base64 JSON（1024 网格序列化仅需 `~2 ms`），随 `.pmn` 多图工程容器经 `zstd` 压缩与 `$pmBlob` 内容寻址去重落盘，并由 SHA-256 `content_digest` 校验一致性，兼顾 `32` 步会话级撤销/重做与跨分辨率无损重放。

---

## 6. 核心设计权衡与工程取舍

| 架构决策维度 | 采用方案 | 放弃的替代方案 | 核心工程收益与取舍依据 |
|---|---|---|---|
| **多算子复合与重采样** | 位移空间反向重映射复合 + `s1_geometry.wgsl` 单次 Catmull-Rom 采样 | 按功能模块顺序执行多道图像级纹理扭曲 | 彻底消除多遍插值引起的高频细节衰减与累积量化噪声，同时复用到 L2 精修语义掩码对齐。 |
| **大强度多滑杆防折叠** | 分层雅可比阈值（`0.30 / 0.25 / 0.20`）+ 脏区位集 `5×5` / 四角 `3×3` 调和松弛 | 全局限制单滑杆最大幅度，或放任向量线性叠加 | 保留单滑杆与组合滑杆的充足塑形上限，同时在数学上根除中心差分盲视的棋盘格振荡与边缘撕裂。 |
| **遮挡与背景直线保护** | 语义掩码双向射线阻尼 + 狄利克雷硬钉选（`pin_mask`）+ 前景紧致包络 | 在 Delaunay 三角网中直接插入大量静态背景/手指固定顶点 | 避免密集刚性三角顶点在交界处产生折线断崖与狭长退化三角形，实现托腮手指零拉扯与门框笔直。 |
| **全身增高与长腿几何** | 4 节点头顶留白积分条带（刚体上移头胸）+ 实测鞋底净空四向长腿网格 | 全画幅均匀纵向拉伸或无姿态校验的固定区间拉伸 | 杜绝增高导致脸型变窄、鞋底切边或坐姿/半身照畸变，多人合影遇到躯干交叠自动安全熔断。 |
| **手工交互液化预览** | 显存常驻双槽基准纹理 `LiveLiquify` + `~0.3 ms` `warp.wgsl` 直通分发 | 每次笔刷移动重新触发全管线渲染或整幅 CPU 图像扭曲 | 将笔刷帧耗时从数十毫秒降至亚毫秒级，实现 0 帧延迟 60fps 交互且不阻塞后台异步精修。 |
| **`.pmn` 液化工程持久化** | 序列化归一化差分位移场与冻结场快照（`LiquifySavedStateV3`） | 记录无限增长的原始鼠标笔触序列并在打开工程时逐笔重放 | 工程体积恒定可控、加载耗时稳定在毫秒级，且跨平台打开与分块全分辨率导出严格逐位一致。 |

---

## 7. 相关技术文档导航

- **上游语义理解与多人身份关联**：参阅 [多人身份路由与多槽位语义蒙版体系](multi-person-and-masking.md)，了解 194 点面部关键点、人体姿态与精细部位掩码如何驱动本章的 `SemanticWarpGuard` 及角色化形变路由。
- **下游人像肤质、五官与妆容精修**：参阅 [AI 人像肤质、五官与妆容精修引擎](portrait-retouch-engine.md)，了解 `DenseWarpField` 如何反向对齐 L2 精修掩码并与双下巴、法令纹及眼唇美妆无缝协同。
- **场景线性计算图与分块全分辨率导出**：参阅 [场景线性 GPU 渲染管线与受限显存分块导出](gpu-rendering-and-export.md) 与 [工作区架构、场景线性 GPU 渲染与多级缓存设计](architecture.md)，了解 `s1_geometry.wgsl` 在 100MP 分块导出中的保守源窗口回溯与 `Rgba32Float` 坐标精度保障。
- **神经流与分割模型蒸馏验收**：参阅 [模型训练算法、损失设计与双层验收方法](model-training.md)，了解 `face_fluency_flow`、`body_condition`、`body_shaping` 与 `body_shaping_local` 的在线蒸馏训练与双层实拍验收标准。
