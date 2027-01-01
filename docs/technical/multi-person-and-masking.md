# 多人检测配准、测地归属切分与全场景语义蒙版体系

在商业婚礼跟拍、影楼多人合照与户外旅拍暗房中，局部修图与分区调色长期面临四大工程顽疾：
1. **贴脸与交叠串色**：多人肩并肩贴脸或挽手落座时，单人修图与局部调色蒙版极易向邻座溢出；
2. **欧氏框切分截断**：按检测框中心或垂直平分线切分重叠区域，必然把甲飘向乙肩头的碎发、平伸衣袖或铺地的宽摆婚纱强行划归乙；
3. **远景小人物失真**：风光人像中占比极小的远景人物在全图固定输入尺寸下有效像素骤降，五官、手指与鞋袜边界严重糊连；
4. **非人像场景失明**：传统人像分割器无法覆盖宠物绒毛、树冠漏光天空、建筑水体与桌面静物等全题材局部调色需求。

PixelMaster Studio 在 `pm-ai`、`pm-render-contract`、`pm-engine`、`pm-gpu-engine`、`pm-sdk` 与 `pm-desktop` 原生 Rust 架构之上，构建了一套从多模态人物发现、全局二分图配准、双层概率校准语义解析、自适应局部重解析、**`512 px` 测地距离流形实例切分**，到全场景布尔组合、跨图动态重算同步与 GPU 局部专业调色的一体化语义蒙版体系。

> [!IMPORTANT]
> **核心技术指标与架构壁垒速览**
> - **多模态联合配准与稳定槽位**：融合 `SCRFD` 人脸检测、`D-FINE-S` 全身检测与 `RTMPose-M` 17 点人体骨架执行 Kuhn-Munkres 全局最优二分图配准，原生支持 **4 个稠密实时人物独立槽位**（`ROI1` 稀疏目录最高扩展至 **50 槽位**），完整兼容无脸背影主体与半身特写，并由 `person_role`（女/男/童/长四分类 + 年龄回归）驱动分角色自适应美颜保护。
> - **CPU 极速双层高精语义解析**：DINOv2-Small + DPT `body_parser`（`[1,3,1024,768]`，即 `768×1024` 等比 Letterbox 输入）在 6 线程 CPU 上中位耗时仅 **`171 ms`**，并行完成 **29 类全身解剖语义 + 4 路 Platt 概率校准软任务**推理；EfficientNet-B2 26 通道 `face_parser`（`512×512`）仅需 **`22 ms`** 完成 `22 softmax + 4 sigmoid` 亚器官级面部与毛发解析。
> - **远景自动放大与四边越界补解析**：单人远景中当姿态框与服饰框面积占比均 **`< 35%`** 时自动切换高分辨率局部 ROI 重解析；沿初始裁片上/下/左/右四边扫描连续触边游程，按非对称几何比例外扩二次推理并经四连通 BFS 羽化融合拖尾婚纱、披风、张开双臂与高耸头冠。
> - **`512 px` 测地距离流形（Geodesic Dijkstra）多人归属切分**：在前景概率—色彩—肤衣流形上从各人物面部核心与三级净化骨架种子并行传播最短测地路径，凭 `+2500` 背景高势垒与有界测地让渡门控阻断跨空隙“隔空偷发丝”与跨膝盖爬升“抢占邻座头肩”，彻底终结合照串色。
> - **全场景精细抠图、跨图动态同步与 GPU 局部专业调色**：结合 `256×256` 仅边缘瓦片激活的 `matting_refine` 软抠图、12 类 `scene_pet_seg` 场景宠物分割、支持加/减/交布尔运算与 `Replace`/`Append` 百图批量动态重算的 32 槽自定义蒙版，直接驱动 `LocalProGradingPass` 局部点颜色、6 四面体 3D LUT 与局部细节引擎。

---

## 1. 多模态人物发现、主次排序与角色感知

单一检测模态难以招架商业实拍的复杂构图：纯人脸检测会漏掉背影新娘与大角度侧颜；纯全身检测在紧密群像中易产生包裹多人的冗余复合框；重度欠曝逆光原片与占画幅逾 70% 的特写大脸则会击穿常规锚点感受野。`pm-ai` 通过多模态交叉互救与确定性二分图配准实现全场景鲁棒建槽：

```mermaid
flowchart TD
    subgraph L1["1. 多模态人物发现与交叉补救"]
        Proxy["2048px 场景线性转 sRGB 分析代理图"] --> SCRFD["SCRFD 人脸检测 (640 多尺度 + 0.5x 特写回退 + p93 低于 0.35 双曲提亮)"]
        Proxy --> DFINE["D-FINE-S 全身检测 (640x640, 300 Queries, 阈值 0.40, NMS 0.65)"]
        SCRFD --> Protect["subjects.rs 冗余复合框剥离 + 头肩框合成 (FaceSynthesis) + 语义补救"]
        DFINE --> Protect
        Protect --> Pose["RTMPose-M 骨架推理 (192x256, SPLIT=2 SimCC 17 点微批解码)"]
        Pose --> Rescue["无脸显著骨架头部裁片二次补检 (detect_pose_head_fallback, p93 低于 0.40)"]
    end

    subgraph L2["2. 全局二分图配准、主次排序与身份对账"]
        SCRFD --> Assoc["Kuhn-Munkres 最大权 1:1 配准 + 重复骨架抑制 + 散景路人过滤"]
        Rescue --> Assoc
        Assoc --> Rank["subject_ranking 构图自适应五维主次排序 + reconcile 单图几何双射账本"]
    end

    subgraph L3["3. 解剖几何、角色路由与双层语义解析"]
        Rank --> LM194["两阶段 194 点全头颅关键点 (pm_landmark_142 + Umeyama 33点对齐 ext52)"]
        Rank --> Role["person_role 128x128 头肩四角色分类与年龄回归 (单脸低于 3ms CPU)"]
        Rank --> BodyP["DINOv2-Small 29+4 全身解析 (低于 35% 远景局部放大 + 四边触边外扩)"]
        Rank --> FaceP["EfficientNet-B2 26ch 面部解析 (22 softmax + 4 sigmoid, 项链 2px 膨胀净空)"]
    end

    subgraph L4["4. 测地实例归属切分与稀疏落库"]
        BodyP --> Geodesic["instance_partition.rs 512px 多源测地距离流形归属切分"]
        FaceP --> Geodesic
        Geodesic --> Bank["4x17 稠密页 / ROI1 稀疏语义库 (最高 50 槽) + 20ch FineSemantic 解剖库"]
    end
```

### 1.1 多尺度抗暗光发现与跨模态双向互救

1. **`SCRFD` 特写回退与无损暗光双曲提亮（`rust/pm-ai/src/scrfd.rs`）**：
   - 在 `640×640` 等比画布、步长 `8 / 16 / 32` 的三级特征金字塔上以主阈值 `0.50` 解码边界框与 5 点面部锚点。当 `1.0×` 常规尺度检出为空，或未检出任何最大边 `>= 0.38 × min(W, H)` 的近景大脸时，自动在居中填充的 `0.5×` 画布上补跑回退推理（空检时阈值放宽至 `0.35`；非空时保持 `0.50` 且仅并入最大边 `>= 0.35 × min(W, H)` 的新增前景大脸），使超近景特写落回最佳锚点尺度并经 `NMS = 0.40` 合并。
   - 通过跨步采样直方图在 `< 0.5 ms` 内计算代理图亮度第 93 分位数 `p93`；若判定为重度暗光或逆光剪影（`p93 < 0.35`），自动按平滑斜坡（跨度 `0.08`）生成单调双曲提亮查找表 $y = \frac{g \cdot x}{1 + (g - 1)x}$（增益 $g \in [1.0, 4.0]$，仅作用于独立检测副本，绝不污染渲染图像素），额外运行一轮提亮检测并与原图结果做 `NMS = 0.40` 融合。
2. **`D-FINE-S` 复合框净化、头肩框合成与语义补救（`rust/pm-ai/src/person_detector.rs`、`rust/pm-ai/src/analyzer/subjects.rs`）**：
   - `D-FINE-S` 在 `640×640` 输入上以对齐 OpenCV 11 位定点权重的双线性采样推理 300 条查询（常规置信度 `>= 0.40`，路人消除模式 `0.20`，`NMS = 0.65`）。
   - `prune_redundant_composite_boxes` 自动剔除两类冗余多人外包框：一是其内部所有子人脸均已被“覆盖更少人脸且面积更小”的紧凑框覆盖；二是被覆盖完全相同人脸集、面积 `< 85%`、分数更高且内含度 `>= 85%` 的检测框严格支配。随后 `protect_faces` 对面积居前 50 或不低于最大脸 `25%`、却仍无独立全身框的显著人脸，按几何比例向外合成紧凑头肩躯干框（左右各扩 `0.7w`、上扩 `0.4h`、下扩 `3.0h`，标记为 `FaceSynthesis`）；若全图语义前景仍发现占幅 `>= 15%`、与既有框 `IoU < 0.15` 且局部拉普拉斯锐度不低于全图均值的无主清晰人像，则追加 `SemanticRescue` 补救框并触发局部人脸重检。
3. **`RTMPose-M` 亚像素 SimCC 骨架与头部靶向补检（`rust/pm-ai/src/pose/simcc.rs`）**：
   - 每个人物框外扩 `1.25×` 采样至 `192×256`（`[N, 3, 256, 192]`），按 `POSE_MICROBATCH = 4` 微批推理水平 `384` 桶与垂直 `512` 桶（`SPLIT = 2` 亚像素精度）的一维 `SimCC` 分布，输出 COCO 17 点人体骨架及基于 9 个核心上身/髋关节计算的可靠度 `reliability = 0.65 × visible_ratio + 0.35 × mean_conf`（可见阈值 `0.35`）。
   - 对未匹配人脸但骨架显著（`score >= 0.45`，多人场景同时要求占全画面积 `>= 2%` 且相对最大主体面积 `>= 15%`，并至少有 2 个头部关键点置信度 `>= 0.35`）的个体，自动围绕头部关键点质心裁切方形窗口（边长 `max(3.2 × kp_span, 0.42 × min(bw, bh), 96 px)`），结合局部暗光提亮（`p93 < 0.40`）执行 `detect_pose_head_fallback` 挽救远景小脸；真实背影人物则作为无脸（`headless`）独立槽位进入全身解析与美体管线。

### 1.2 全局二分图配准、主次排序与单图几何身份账本

- **人脸尺度归一化的 Kuhn-Munkres 配准（`rust/pm-ai/src/pose/mod.rs`）**：`face_pose_affinity` 首先要求人脸中心落在外扩骨架框 `[-0.12w, -0.12h, +0.12w, +0.04h]` 内；当头部关键点直接可见时，**强制以各向异性人脸宽高 `(max(1.15·face_w, 8), max(1.15·face_h, 8))` 而非全身框宽度归一化头心偏移**（`head_dist_score = clamp(1 - dist / 2.6, 0, 1)`），防止宽摆婚纱或虚胖外包框放大匹配半径。几何得分融合头心距离（`0.55`）、头部关键点落入外扩 `0.20 × face_scale` 人脸框覆盖率（`0.30`）与双眼中心对齐度（`0.15`），再按 `score = 0.65·geo + 0.22·pose_score + 0.08·face_score + 0.05·upper_bonus`（惩罚 `rel_y > 0.40` 的下半身错配）送入 **Kuhn-Munkres 最大权二分图算法**求解全局最优 `1:1` 关联。随后 `deduplicate_overlapping_poses` 清理同人半身/全身重复骨架（以双鼻间距 `> 0.20 × scale` 保护贴面相拥情侣不被误合，其余要求 `>= 6` 个共见点中位距离 `< 0.10 × scale`），`filter_bystander_poses` 滤除无脸背景散景路人（无脸骨架须同时满足 `score >= 0.60`、置信度 `>= 0.30` 的可见点 `>= 8`、占全画面积 `>= 2%` 且相对最大主体面积 `>= 15%`）。
- **构图感知的五维主次排序（`rust/pm-ai/src/subject_ranking.rs`）**：系统综合面积根号比 `Size`、相对近景深度 `Depth`、局部拉普拉斯清晰度 `Sharpness`、画面中心度 `Center` 与人脸显著度 `Face` 五项归一化指标对候选人排序，并根据构图与任务动态切换策略权重：

| 排序策略与触发场景 | 面积 (`Size`) | 近景深度 (`Depth`) | 对焦锐度 (`Sharpness`) | 中心构图 (`Center`) | 人脸显著度 (`Face`) |
|---|---|---|---|---|---|
| **常规单人 / 双人构图**（默认 `AnalysisRankingPolicy`） | **`0.49`** | `0.00` | `0.06` | `0.13` | **`0.32`** |
| **横排多人合影**（`>= 3` 个面积根号比 `> 0.55` 的含脸主体且人脸纵向跨度 `< 0.20`） | `0.08` | `0.00` | `0.16` | **`0.60`** | `0.16` |
| **深度辅助路人保护**（`PasserbyRankingPolicy` 含深度图） | **`0.34`** | **`0.28`** | `0.18` | `0.12` | `0.08` |

- **单图修订身份账本（`rust/pm-ai/src/reconcile/mod.rs`）**：同一源图（`source_key` 一致）因二次裁剪或参数联动重跑分析时，`geometry-bijection-v1`（上限 `12` 条活跃记录 + `64` 条退役记录，定点尺度 `10^6`）在继承上限 `MAX_INHERIT_COST = 0.32`（对比新建代价 `NEW_ID_COST = 0.40`）内求解最小代价双射：含脸个体要求人脸 `IoU >= 0.25`、5 点归一化均方根误差 `d5 <= 0.18`、106 点兼容关键点 90% 截尾均方根误差 `d106 <= 0.12`（并否决 `min_reliability >= 0.75` 且 `pose_iou < 0.10` 的骨架冲突）；无脸纯骨架个体要求新旧 `reliability >= 0.85` 且 `pose_iou >= 0.80`。若禁用当前边后的全局次优总代价差或同行/同列竞争边差值 `< 0.08`（`AMBIGUITY_MARGIN = 80_000`），则判定存在歧义并拒绝盲目复用旧 `InstanceId`；用户手动移除的人物会转为最高保留优先级的 `UserDeleted` 墓碑记录，任何落入该墓碑几何门限的新观测均被整行否决继承，阻止邻座抢占已删身份。

### 1.3 两阶段 194 点全头颅关键点与 `PersonRole` 角色保护路由

- **194 点解剖关键点（`rust/pm-ai/src/landmark.rs`）**：Stage 1（`pm_landmark_142`）将 `1.48×` 人脸方框采样至 `192×192`，预测 142 个五官下颌关键点、逐点遮挡可见度 `visibility_142 ∈ [0, 1]` 与三维欧拉姿态角 `pose_euler`（限幅 `±90°`）。Stage 2（`pm_landmark_ext52`）取前阶段输出的 33 点下颌轮廓（`109..142`），与标准模板 `EXT_TARGET_33` 闭式拟合 **Umeyama 相似变换**（复数旋转缩放 $w = a + bi$，逆映射 $\det = a^2 + b^2$）对齐至 `128×128`，回归 52 个额头、太阳穴与颅顶扩展点并逆投影回原图（同时零开销投影生成 106 点兼容拓扑）。
- **四角色分类与防失真美颜路由（`rust/pm-ai/src/person_role.rs`）**：`PersonRoleClassifier` 截取边长 `1.65 × base`、中心下移 `0.06 × base` 的 `128×128` 头肩框（6 线程 CPU 单脸 `< 3 ms`），输出 `Female / Male / Child / Elder` 四角色概率与连续年龄 `age_years = clamp(age_norm × 100, 1, 99)`。`RoleBeautyPolicy` 支持工具栏按角色筛选或单脸手动覆盖（最多 16 脸），并按角色自动缩放 8 大精修类别强度：

| 角色 (`PersonRole`) | 磨皮匀肤 (`SkinSmooth`) | 祛斑祛痘 (`Blemish`) | 祛皱淡纹 (`Wrinkles`) | 眼周修护 (`EyeCare`) | 祛油光 (`Deoil`) | 面部/身材塑形 (`Reshape`) | 彩妆立体光 (`Makeup`) | 发丝与衣物 (`HairAndClothes`) |
|---|---|---|---|---|---|---|---|---|
| **女士 (`Female`)** | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | `1.00×` |
| **男士 (`Male`)** | `0.45×` | `0.85×` | `0.55×` | `0.75×` | **`1.00×`** | `0.25×` | **`0.00×`** | `1.00×` |
| **儿童 (`Child`)** | **`0.00×`** | `0.25×` | **`0.00×`** | `0.20×` | `0.30×` | **`0.00×`** | **`0.00×`** | `1.00×` |
| **长辈 (`Elder`)** | `0.25×` | `0.45×` | `0.35×` | `0.40×` | `0.70×` | `0.15×` | `0.20×` | `1.00×` |

---

## 2. 双层高精人体与面部语义解析（DINOv2-Small 29+4 & EfficientNet-B2 26ch）

PixelMaster 将全身拓扑解析、亚器官级面部解析、亚像素发丝抠图与环境宠物分割解耦为四组职责正交的纯 FP32 模型，并在连续浮点空间一次性完成确权融合与层序约束投影：

| 模型组件 | 骨干与输入规格 | 输出张量与激活机制 | 6 线程 CPU 延迟 | 核心职责与边界保障 |
|---|---|---|---|---|
| **`body_parser`** | DINOv2-Small + DPT 解码器，`rgb [1,3,1024,768]`（`768×1024` 等比 Letterbox，`PAD_RGB=[124,116,104]`） | `semantic_logits [1,29,512,384]` (`softmax`) + `task_logits [1,4,512,384]` (Platt `sigmoid`) | **`171 ms`** | 29 类全身左右肢体/服饰语义 + `0:BodySkin / 1:Clothes / 2:Hair / 3:Person` 四路校准软蒙版（兼融 `Clean30` 框先验合同） |
| **`face_parser`** | EfficientNet-B2，`input [1,3,512,512]`（`1.6×` 人脸居中方框，ImageNet RGB 归一化） | `output [1,26,512,512]`（`0..22` 互斥 `softmax` + `22..26` 独立 `sigmoid`） | **`22 ms`** | 聚合 15 路精细五官/巩膜/虹膜/饰品平面 + 睫毛/鼻孔/胡须/外延皮肤 4 路非互斥毛发叠加层 |
| **`matting_refine`** | 轻量残差精修网，`x [B,4,256,256]`（镜像补边 RGB + 粗 Alpha） | `alpha [B,1,256,256]`（`overlap=32` 升余弦拼合，纯内外块 `0 ms` 跳过） | 按活跃边缘块数线性缩放 | 人物碎发、婚纱薄纱、猫狗绒毛与复杂背景交界带的亚像素软抠图（缺省无缝回退 RGB 引导滤波） |
| **`scene_pet_seg`** | 轻量语义分割网，`rgb [1,3,512,512]` 等比 Letterbox | `logits [1,12,256,256]`（`softmax` + 逆投影 RGB 引导滤波 `r=8, eps=1e-3`） | **`< 25 ms`** (`0 MB` 显存) | 背景/其他 + 天空、植物、建筑、水体、地面、道路、室内墙面、车辆、美食桌面、猫咪、狗狗共 12 类语义分割 |

### 2.1 面部 `22 + 4` 双头通道映射表与项链/彩绘保护（`rust/pm-ai/src/parser.rs`、`rust/pm-ai/src/anatomy.rs`）

`face_parser.onnx` 采用 **`22 + 4` 双头解耦输出**：前 22 个互斥解剖类经数值稳定 `softmax` 后按器官语义无损聚合为 15 路 `soft_parts`，后 4 个半透明毛发/阴影辅助层跳过 `softmax` 执行逐通道独立 `sigmoid`，彻底避免细碎睫毛与胡须被大面积皮肤类挤压归零：

| 原始输出通道 | 枚举名 (`FaceParseClass` / `AUX_*`) | 激活函数 | 聚合目标平面 (`soft_parts` / `aux_parts`) | 下游融合与修图保护职责 |
|---|---|---|---|---|
| `0` | `Background` | `0..22` `softmax` | 不写入前景平面（作归一化分母） | 抑制面部裁片内的背景像素响应 |
| `1, 2, 8, 9` | `Skin`, `Nose`, `LeftEar`, `RightEar` | `0..22` `softmax` | `SOFT_FACE_SKIN (0)`，并入 `SOFT_ALL_FACE (6)` | 驱动 `FaceSkin` 与 `AllSkin`；在 `masks.rs` 中受彩绘与妆容保护衰减 |
| `3` | `EyeGlasses` | `0..22` `softmax` | `SOFT_EYE_GLASSES (12)`，并入 `SOFT_ALL_FACE (6)` | 写入 `FineSemantic::EyeGlasses (17)`，供祛眼镜反光与除碎发镜框保护调用 |
| `4, 5` | `LeftEyeWhite`, `RightEyeWhite` | `0..22` `softmax` | `SOFT_EYE_WHITE (8)`，累加至 `SOFT_EYES (3)` 及 `SOFT_ALL_FACE (6)` | 独立巩膜区域，精确限定祛眼红血丝与眼白提亮边界 |
| `6, 7` | `LeftBrow`, `RightBrow` | `0..22` `softmax` | `SOFT_BROWS (2)`，并入 `SOFT_ALL_FACE (6)` | 写入 `LocalToneSemantic::Brows (6)` 及 8 通道五官磨皮保护集 |
| `10` | `Mouth`（口腔内腔） | `0..22` `softmax` | `SOFT_ORAL_CAVITY (5)`（别名 `SOFT_MOUTH`），并入 `SOFT_ALL_FACE (6)` | 写入 `OralCavity (14)`，并与唇、齿取最大值合成为广义唇齿 `Mouth (10)` |
| `11, 12` | `UpperLip`, `LowerLip` | `0..22` `softmax` | `SOFT_LIPS (4)`，并入 `SOFT_ALL_FACE (6)` | 驱动唇部美妆、丰唇高光及唇纹修护掩码 |
| `13` | `Hair` | `0..22` `softmax` | `SOFT_HAIR (10)`（多人模式乘测地权重 $w_s$） | 与全身 `Hair` 取最大值，补齐前额刘海与鬓角细碎发丝 |
| `14` | `Hat` | `0..22` `softmax` | `SOFT_HAT (11)`（多人模式乘测地权重 $w_s$） | 导出独立 `hat_mask` 并折入 `Clothes`，防止颅顶美型拖拽硬质帽饰 |
| `15` | `Earring` | `0..22` `softmax` | 作为 `softmax` 互斥分母项隔离皮肤与头发 | 自动在耳坠处挖空 `SOFT_FACE_SKIN` 与 `SOFT_HAIR`，防止磨皮涂抹耳饰 |
| `16` | `Necklace` | `0..22` `softmax` | `SOFT_NECKLACE (13)`（检出 `>= 25` 时做可分离膨胀） | 半径 `clamp(W/256, 1, 3)`（`512` 下为 `2 px`）膨胀后按 `1 - clamp(2.5×p, 0, 1)` 挖空颈皮 |
| `17` | `Neck` | `0..22` `softmax` | `SOFT_NECK (1)`（多人模式乘测地权重 $w_s$） | 仅在 `neck_owned == true` 时扣除项链保护带后写入 `NeckSkin` 与 `BodySkin` |
| `18` | `Cloth` | `0..22` `softmax` | `SOFT_CLOTH (14)`（多人模式乘测地权重 $w_s$） | 折入 `LocalToneSemantic::Clothes (1)`，锁定紧贴下颌的衣领边界 |
| `19, 20` | `LeftIris`, `RightIris` | `0..22` `softmax` | `SOFT_IRIS (9)`，累加至 `SOFT_EYES (3)` 及 `SOFT_ALL_FACE (6)` | 驱动美瞳眼神光；`SOFT_EYES` 直接累加眼白+虹膜概率，消除角膜环 `max(0.5,0.5)` 凹陷 |
| `21` | `Teeth` | `0..22` `softmax` | `SOFT_TEETH (7)`，并入 `SOFT_ALL_FACE (6)` | 驱动 AI 美牙美白、牙缝修补与唇齿边界隔离 |
| `22` | `AUX_EYELASH (0)` | 独立 `sigmoid` | `aux_parts[0]`（可与眼睑皮肤/巩膜非互斥共现） | 眼周祛黑眼圈、眼袋与磨皮时的纤细睫毛高频纹理保护 |
| `23` | `AUX_NOSTRIL (1)` | 独立 `sigmoid` | `aux_parts[1]`（鼻孔暗腔独立叠加概率） | 防止鼻翼祛斑磨皮或面部提亮冲淡鼻孔自然立体阴影 |
| `24` | `AUX_BEARD (2)` | 独立 `sigmoid` | `aux_parts[2]`（胡茬与络腮胡非互斥叠加概率） | 男士面颊与下巴磨皮匀肤时的胡须毛囊细节保护 |
| `25` | `AUX_OTHER_SKIN (3)` | 独立 `sigmoid` | `aux_parts[3]`（颈肩外延裸肤辅助概率） | 辅助面部裁片边缘的肩颈裸肤平滑过渡校验 |

此外，`rust/pm-sdk/src/masks.rs` 在构建人像四通道掩码（`[FaceSkinAndNeck, Protection, BodySkin, UnderEyePouch]`）时实施双重护妆：一方面在 `1.6×` sRGB 面部裁片上常驻运行 `attenuate_rgb_f32_mask_u8_for_paint` 自动识别并衰减非肤色面颊彩绘；另一方面在开启 `makeup_protect` 时构建妆容保护代理图，按 `1 - w` 衰减重度腮红与眼唇彩妆区的磨皮权重，防止水润磨皮漂白艺术妆容。

### 2.2 全身 `29 + 4` Platt 校准、脸颈确权与层序不变量（`rust/pm-ai/src/body_parser.rs`）

1. **SHA-256 合同锁死与零填充逆投影**：会话初始化时，`rust/pm-ai/src/body_parser/contract.rs` 强制校验 ONNX 内嵌元数据与 [goliath29_v1.json](../../ml/config/body_parsing/goliath29_v1.json) 及 [retouch_mask_v1.json](../../ml/config/body_parsing/retouch_mask_v1.json) 的编译期 SHA-256 摘要。逆投影函数 `CropGeometry::output_axis` 采用像素中心半偏移映射 $q = ((p + 0.5) \cdot s + \text{pad}) \cdot \frac{O}{I} - 0.5$，并将双线性插值抽头严格钳制在有效非填充区间 $[\lceil a - 0.5 \rceil, \lceil b - 0.5 \rceil - 1]$ 内，绝不采样中性灰补边像素（`[124, 116, 104]`）。
2. **逆回投后正斜率 Platt 概率标定**：4 路修图软任务（`0:BodySkin / 1:Clothes / 2:Hair / 3:Person`）不在 `512×384` 低分网格上预烘焙 `sigmoid`，而是先在原图目标像素中心双线性插值连续 logit $z_k$，再通过独立校准集拟合的正斜率 Platt 参数计算 $P_k = \sigma(a_k z_k + b_k)$（强制断言 $a_k > 0$），消除上采样阶梯伪影并保持极低的二值期望校准误差（ECE）。
3. **脸颈归属确权与锁骨下颈无缝延伸**：29 类中的类别 3（`Face_Neck`）混杂脸颈，故 `sample_crop` 从不由其直接生成皮肤，仅在该槽位拥有同主 `FaceParser`（`neck_owned == true`）时拆分写入 `FaceSkin` 与 `NeckSkin`。若长颈超出 `1.6×` 面部裁片底边，`extend_lower_neck_from_body_skin` 扫描面部框底边 `2 px` 带内 `NeckSkin >= 64` 的种子列，在下方 `max(round(0.35 × face_side), 4)`、左右外扩 `0.08 × face_side` 的锁骨窗口内，沿 `BodySkin >= 48 && Clothes < 128 && Hair < 128 && AllFace < 64` 四连通 BFS 向下延伸，并在最下端 `20%` 高度线性渐隐，彻底消除颈部横向截断痕。
4. **严格层序包含不变量与上线门禁**：单次 `u8` 量化落库前，`finalize_pixel` 将所有子通道严格钳制于总人物前景 `Person` 之下，并生成零额外羽化的精确互补背景：

$$M_{\text{Person}, s} \in [0, 1], \quad \forall k \neq \text{Background}: M_{k, s} = \min\!\big(\max(M_{k, s}, 0),\, M_{\text{Person}, s}\big)$$

$$M_{\text{AllSkin}, s} = \min\!\big(M_{\text{Person}, s},\, \max(M_{\text{BodySkin}, s}, M_{\text{FaceSkin}, s})\big), \quad M_{\text{Background}} = 1 - \max_{s} M_{\text{Person}, s}$$

准入侧配套 [retouch_mask_v1.json](../../ml/config/body_parsing/retouch_mask_v1.json) 一票否决门禁：在长边 `2048 px`（`±2 px` 欧氏容差）基准下，单图凡出现衣物/背景上的裸肤误检 8 连通块面积 `>= 0.2% × Person`、真裸肤漏检面积 `>= 2.0% × BodySkin`、纯空场景出现 `>= 1 px` 假阳性前景，或终态层序违例 `> 1e-6`，候选权重即被直接拦截。

---

## 3. 远景小人物自动放大与四边越界礼服/发饰自适应外扩

![远景小人物自动放大与四边触边非对称补解析](assets/ch04-small-roi-and-garment.svg)
<sub><i>图 4.1：两阶段自适应分辨率重解析——左：风光远景单人（面积占比 &lt; 35%）自动聚焦至 D-FINE 局部框送入 768×1024 模型获 3×–5× 像素增益；右：沿初始 +8% 姿态框四边扫描连续触边游程，按非对称比例外扩二次推理并经截断边种子四连通 BFS 与内侧 fade 带平滑融合。</i></sub>

### 3.1 单人远景 `< 35%` 自动高分辨率局部重解析

中近景单人照直接在全幅代理图上执行一次 `BodyParser` 推理，实现零裁切损耗。但在大场景风光旅拍中，远景单人占全画面积往往不足一成，全图直缩入 `768×1024` 会令人物细节退化。`should_crop_single_person` 对唯一主体画面（`faces.len() + headless.len() <= 1`）实施自动门控：当唯一主体的姿态框与服饰框宽高均 `>= 16 px` 且面积占比均 **`< 35%`**（`SINGLE_PERSON_CROP_AREA_THRESHOLD = 0.35`）时，自动切换至 `parse_slot_crop` 局部放大模式——由 `person_rect` 将人物框**四周单侧各外扩 `8%`**（总跨度 `1.16×`）后独立送入 `768×1024` 模型，赋予远景小人物 `3×–5×` 的等效采样分辨率；而在检出多张人脸的合照中，即便仅有一个骨架配准成功也严禁退回全图单框路径，防止背景小路人借全图框吞并前景主角。

### 3.2 四边触边扫描与连通生长二次补解析（`rust/pm-ai/src/body_parser/garment.rs`）

针对坐姿拖尾婚纱、宽摆礼服、披风、张开双臂或高耸戏曲头冠超出四周各外扩 `8%` 初始姿态框的场景，`garment.rs` 对未贴紧画面物理边界的四条内部裁切边执行连续游程扫描与按需二次补解析：

| 越界边方向 | 触边判定准则 (`clipped_edges`) | 二次外扩比例 (`expanded_rect`) | 融合与保护策略 (`extend_garment`) |
|---|---|---|---|
| **上边 (`top`)** | `top > 0` 且顶行连续 `>= ceil(w / 6)` 像素 `Person >= 0.5` | 向上外扩 `ceil(h / 3)` | 补齐高耸头冠、发髻与举手肢体（同步生长 `Person / Clothes / BodySkin / AllSkin / Hair`） |
| **下边 (`bottom`)** | `bottom < H` 且底行连续 `>= ceil(w / 4)` 像素 `min(Clothes, Person) >= 0.5` | 向下外扩 `1.0h`；未侧越界时左右联动各扩 `floor(w / 3)` | 补齐坐姿长裙摆与拖尾婚纱（自原框下 `1/4` 高度起算渐隐融合） |
| **左边 (`left`)** | `left > 0` 且左列连续 `>= ceil(h / 6)` 像素 `Person >= 0.5` | 向左外扩 `1.0w`；未底越界时向下联动外扩 `floor(h / 4)` | 补齐左侧宽大披风、水袖与平伸手臂（同步生长衣袖与裸露手臂皮肤） |
| **右边 (`right`)** | `right < W` 且右列连续 `>= ceil(h / 6)` 像素 `Person >= 0.5` | 向右外扩 `1.0w`；未底越界时向下联动外扩 `floor(h / 4)` | 补齐右侧宽摆礼服与伸展肢体，严格受测地归属权重 $w_s(x,y)$ 门控 |

融合补充裁片时，`extend_garment` **仅以原框被截断边上新旧置信度均 `>= 128` 的已确权像素为唯一起始种子**，在他人竞争前景 `other < 128` 且测地权重 `own_w > 0` 的条件下向外做四连通 BFS 扩展（`alpha >= 32` 继续传播，弱边缘仅柔化轮廓而不跨空隙桥接断连的旁人裙角）；原框内侧 `fade = max((x1 - x0) / 12, 1)` 宽度内平滑过渡，且原框内既有的 `AllSkin`、`Hair` 与 `AllFace` 预测受严格保护不被覆盖。

---

## 4. 512px 测地距离流形（Geodesic Dijkstra）多人实例归属切分

![传统欧氏切分与 512px 测地流形归属切分对比](assets/ch04-geodesic-vs-euclidean.svg)
<sub><i>图 4.2：多人贴邻合照归属切分对比——左：传统欧氏框/中垂线切分无视背景空隙与织物边界，发生跨空隙“瞬移”偷碎发及腰斩伸臂衣袖/宽摆婚纱两大病理；右：PixelMaster 在 512px 栅格上从三级净化种子沿前景流形并行运行 8 邻域测地 Dijkstra，以 +2500 背景势垒与色彩/肤衣梯度精准隔离发梢与交叠肢体。</i></sub>

### 4.1 欧氏切分失效机理与三级净化种子（`rust/pm-ai/src/body_parser/instance_partition.rs`）

在多人紧挨或肢体交叠合照中，各槽位外扩后的 `PersonCrop` 大面积重叠，语义分割器在重叠区内会对邻座身体同样输出 `WholePerson ≈ 1.0`。当活跃人物裁片 `>= 2` 时，`OwnershipMap::build` 构建长边 **`512 px`**（`GRID_MAX_EDGE = 512`）的工作栅格，汇聚联合前景 $U(p)$、面积平均色彩 $\mathbf{I}_p$（`ProxyRgb`）、肤衣主导标志 $S_p = \mathbb{I}[\max\text{Skin}(p) > \max\text{Clothes}(p)]$ 以及包含 `trace_reachable_garment` 可达外扩服饰在内的各槽真实可发射集 `slot_emits`，并按三级冲突消解规则提纯初始种子：
1. **面部核心最高优先权**：`FaceParser` 面部核心（`SOFT_ALL_FACE >= 160`；无面部掩码但有人脸框时取内缩 `15%` 核心框）独占落种，排斥一切外源骨架；
2. **自体前景校验的躯干骨架**：四处肩髋关节（置信度 `>= 0.30`）与 6 条躯干颈部骨骼段仅在**该槽位自身主裁片预测 `primary_cov >= 0.50`**、骨骼沿线连续低前景（`< 0.35`）`<= 2` 格、总背景占比 `<= 20%` 且未侵入他人面部核心（`>= 140`）或四周各外扩 `8%`（`1.16×`）的人脸排斥框时落种；
3. **有向父子四肢链与躯干核排斥**：肩→肘→腕、髋→膝→踝 8 条有向肢体链必须自已连通父关节向下游光栅化延伸（连续低前景断点 `<= 1` 格）；断连的孤立远端关键点须满足置信度 `>= 0.50`、位于自身姿态框内，且严禁落入他人肩髋包络各内缩 `10%` 的躯干核心框（`torso_cores`），彻底杜绝遮挡错位手腕点落在邻座裙摆上“污染水源”。

### 4.2 测地边权函数与两大经典合照边界病理阻断

区别于 `body_parser.rs::feather_mask` 用于形态学羽化的 `3 / 4` 双遍整数 Chamfer 距离变换，`OwnershipMap` 在 8 邻域浮点栅格（正交步长 $\ell_{uv} = 1$、对角步长 $\ell_{uv} = \sqrt{2}$）上以 Rayon 并行运行多源测地 Dijkstra 最短路，边转移代价定义为：

$$c(u \to v) = \ell_{uv} \cdot \begin{cases} 2500.0, & U(v) < 0.20 \ \text{或对角两侧正交邻格均满足}\ U < 0.20\ (\text{diag\_pinch}) \\ 1.0 + 10.0\,\|\mathbf{I}_u - \mathbf{I}_v\|_2 + 2.5\,|S_u - S_v| + 4.0\,\big(1 - U(v)\big), & \text{前景流形内部} \end{cases}$$

- **阻断隔空“瞬移”偷发丝**：当甲的外扩框跨过背景墙或沙发间隙（$U < 0.20$）扫到乙外侧一缕弱碎发（例如甲预测 `0.35 >= 0.15` 具备发射资格，而乙在此处仅预测 `0.12 < 0.15` 未达直接发射门槛）时，乙种子因零空隙毗邻仍以极小距离 `gd` 赢得全局最短路 `global_best`。此时若盲目让渡给最近有效发射槽甲，就会发生隔空偷发丝；而 `+2500.0` 单步势垒与 `diag_pinch` 对角夹断保护令甲的测地距离 `vd >= gd + 0.80 × 2500.0`（`+2000`），触发 `vk_crossed_extra_bg` 直接否决让渡，碎发端正保留在乙侧而绝不被甲吞并。
- **阻断跨膝盖接触“逆流爬升”偷头肩**：当两人并排落座、双膝或裙摆相连（底部存在合法前景通路）而上半身分离时，甲虽可经膝盖接触点沿乙全身前景绕行至乙头顶边缘，但沿途累积的几何距离、衣色跳变（`10.0 × ΔRGB`）与肤衣跳变（`2.5 × ΔS`）令 `vd` 远超乙的本地测地距离 `gd`。系统仅允许在有界连续测地裕度（常规 `vd < gd + 120.0` 且 `vd < 1.8·gd + 40.0`；显式裁片否决且对侧强前景 `>= 0.70` 时放宽至 `1.8 × 120.0`）内重分配归属，彻底封死跨下肢接触向上偷取邻座头发的通路。
- **单侧 1 格无缝交叠与面部外围门控**：仅在两人真实物理接触的前景分界线上（排除对角背景夹断），向对侧主裁片覆盖度完备（`>= 0.85 × U`，次选 `>= 0.50 × U`）的一方施加 1 格（`2048 px` 代理图约 `~3 px`）单侧交叠权重，确保 `所有人`、`一键主体` 与 `背景 (AI)` 拼接处零凹陷；同时以双线性采样权重 $w_s(x,y)$ 门控 `FaceParser` 外围 `Hair / Hat / Cloth / Neck`，实现贴脸合照发丝分明而五官内部无损。

| 测地求解器关键常量 (`instance_partition.rs`) | 设定值 | 物理含义与防串色职责 |
|---|---|---|
| `GRID_MAX_EDGE` | `512 px` | 测地流形工作栅格长边上限，兼顾毫秒级并行 Dijkstra 吞吐与约 `~3 px` 边界定位精度 |
| `BG_FOREGROUND_THRESHOLD` / `BG_BARRIER_COST` | `0.20` / `2500.0` | 联合前景低于 `0.20` 视为背景间隙（含对角夹断 `diag_pinch`），施加 `+2500` 单步势垒阻断隔空跳跃 |
| `RGB_EDGE_WEIGHT` / `SKIN_CLOTH_WEIGHT` / `WEAK_FG_WEIGHT` | `10.0` / `2.5` / `4.0` | 惩罚跨衣物颜色突变、裸肤—织物跳变与弱边缘穿越，使分界线自动吸附至真实衣领、肩线与裙摆边缘 |
| `OWN_SEED_COV_MIN` / `OWN_BONE_COV_MIN` / `EMIT_PRIMARY_COV_MIN` | `0.50` / `0.35` / `0.15` | 骨架落种、骨骼光栅化与前景发射资格门槛，过滤跨人漂移伪关键点并防止零响应槽位在合集中挖洞 |
| `FACE_SEED_THRESHOLD` / `FACE_EXCLUDE_THRESHOLD` | `160` / `140` | 面部核心种子独占门槛与异体骨骼排斥禁区（叠加单侧 `+8%` 人脸排斥框与内缩 `10%` `torso_cores` 保护） |
| `VALID_REASSIGN_MARGIN` | `120.0` | 非发射槽位让渡给最近有效发射槽位的最大连续测地裕度，封死经双膝接触爬升全身偷取头肩发丝 |

---

## 5. 全场景语义通道编码、跨图动态同步与 GPU 局部专业调色

### 5.1 边缘瓦片精抠与 12 类 `scene_pet_seg` 场景宠物映射表（`rust/pm-ai/src/scene_seg.rs`、`rust/pm-sdk/src/masks/ai_local.rs`）

- **纯内外块 `0 ms` 跳过的 `MattingRefiner`（`rust/pm-ai/src/matting_refine.rs`）**：以 `overlap = 32`、批上限 `max_batch_tiles = 32` 切分 `256×256` 瓦片，仅激活同时满足 `max_u8 >= 10 && min_u8 <= 245` 的过渡边缘块，纯内部（`min_u8 > 245`）与纯外部（`max_u8 < 10`）瓦片零推理直接跳过并用 $C^1$ 升余弦窗无缝融合；长边 `> 2048 px` 时自动执行 `1536 px` 粗纠偏 + 原生全分辨率精修两阶段管线（未安装权重时无缝回退快速 RGB 引导滤波）。
- **通用主体、精修天空与 `SAM 2` 点框选区**：`一键主体`在有人像时合并全体 `WholePerson` 并经 `MattingRefiner` 精修，无人像时融合 `Depth Anything V2` 近景深度、边缘色差与中心显著度自动推导正负提示点/框驱动缓存嵌入的 **`SAM 2`**（`AI 智能点选` 共享同一嵌入缓存实现毫秒级交互）；`天空 (AI)` 融合顶部 25% 远景色彩种子、深度无穷远先验、顶部 15% 连通泛洪（`prob >= 0.38` 起种、`>= 0.28` 漫延，并保留上半幅 `v < 0.55` 树冠枝叶间 `prob >= 0.70` 漏光天际）、人物扣除及两级 RGB 引导滤波 `(r=12, eps=2e-3) → (r=4, eps=4e-4)`。
- **12 类 `scene_pet_seg` 权威通道映射表**（`scene-pet-12-v1`，输入 `512×512` Letterbox，输出 `[1, 12, 256, 256]`）：

| 类别 ID | 枚举与协议键 (`SceneClass`) | 界面名称 | 后处理与精细边界机制 | 典型商业局部调色场景 |
|---|---|---|---|---|
| `0` | `Background` (`background`) | 背景/其他 | `softmax` 基准互斥背景类，不列入 `SceneClass::SELECTABLE` | 承接未归入 11 类专项语义的其余背景区域 |
| `1` | `Sky` (`sky`) | 天空 | 逆 Letterbox 双线性回投 + **水面天空倒影抑制** (`suppress_water_reflection_sky`) + RGB 引导滤波 | 户外旅拍压暗过曝天际、渲染晚霞冷暖渐变且不误伤湖面倒影 |
| `2` | `Vegetation` (`vegetation`) | 植物 | 逆投影 + 快速三通道 RGB 引导滤波 (`r=8, eps=1e-3`) 贴合树叶锯齿 | 森系人像与园林外景统一绿植色相、降低杂乱草木荧光饱和度 |
| `3` | `Architecture` (`architecture`) | 建筑 | 逆投影 + RGB 引导滤波锁定砖墙、窗框与廊柱硬朗几何边缘 | 城市街拍与古建婚纱局部增强建筑微反差、去摩尔纹与色温校正 |
| `4` | `Water` (`water`) | 水体 | 逆投影 + RGB 引导滤波；与 `Sky` 协同区分真实低地平线天空与下半幅水体反射 | 海景、泳池与湖泊摄影独立提纯水体青蓝色调与波光通透感 |
| `5` | `GroundFloor` (`ground_floor`) | 地面/地板 | 逆投影 + RGB 引导滤波平滑贴合鞋底与裙摆接缝 | 室内影棚地板去脏偏色、草坪沙地明度压暗以突出主体 |
| `6` | `RoadPavement` (`road_pavement`) | 道路/路面 | 逆投影 + RGB 引导滤波保持路缘石与斑马线锐利分界 | 街拍沥青路面去杂色、冷调青灰电影感铺底 |
| `7` | `InteriorWall` (`interior_wall`) | 室内墙面 | 逆投影 + RGB 引导滤波隔离人物发丝、画框与室内背景墙 | 婚礼酒店宴会厅与室内写真剔除墙面环境杂光偏色、纯净背景白平衡 |
| `8` | `Vehicle` (`vehicle`) | 车辆 | 逆投影 + RGB 引导滤波紧贴车漆轮廓与车窗玻璃 | 汽车商业摄影与街景跑车合影独立提升金属漆面质感与点颜色改色 |
| `9` | `FoodTabletop` (`food_tabletop`) | 美食/桌面 | 逆投影 + RGB 引导滤波分离餐盘佳肴与背景环境 | 美食静物与探店摄影局部提升食物暖调食欲感与清晰锐度 |
| `10` | `Cat` (`cat`) | 猫咪 | **自动串联 `MattingRefiner`**（回退 `r=8, eps=1e-3` 引导滤波）精抠耳尖绒毛与胡须 | 宠物写真与携宠合照独立提亮猫咪眼神毛色、局部锐化绒毛纹理 |
| `11` | `Dog` (`dog`) | 狗狗 | **自动串联 `MattingRefiner`**（回退 `r=8, eps=1e-3` 引导滤波）精抠卷毛与飞散毛发 | 户外草地携犬旅拍精准分离毛发与草叶背景，支持 `PETS` 猫狗联合选区 |

### 5.2 17 通道 `LocalToneSemantic` 权威语义表与 `ROI1` 稀疏容器（`rust/pm-render-contract/src/semantics.rs`、`bank.rs`）

每名逻辑人物固定拥有 **17 通道 `LocalToneSemantic`** 与局部包围盒 **20 通道 `FineSemantic`**（单图总预算上限 `512 MiB`）。`1..=4` 人采用 `68 B/px` 稠密交错页；`5..=50` 人自动切换为 `ROI1` 稀疏包围盒目录（`MaskMetadata` 标记 `SPARSE_CHANNELS = 69`，强制奇数总字节长度 `end | 1` 与稠密页严格自区分）。局部调色线缆目标 ID 编码为 `1=所有人`、`2=背景`、`3..=6=人物 1..4`、`7..=38=自定义蒙版 0..31`（叠加层几何 ID 为 `0=所有人, 1=背景, 2..=51=人物 0..49`）：

```text
[1..=4 人 稠密交错页 (68 B/px, DENSE_SLOTS = 4)]
  Pixel i: [Slot0(17B) | Slot1(17B) | Slot2(17B) | Slot3(17B)]   (全局互补背景位于每像素 byte 11)

[5..=50 人 ROI1 稀疏包围盒目录容器 (SPARSE_CHANNELS = 69, 奇数总长 end | 1)]
  Header (16B):    magic = "ROI1" | slot_count (u32) | width (u32) | height (u32)
  Directory:       slot_count × 20B [x0, y0, x1, y1, abs_byte_offset]
  Background:      W × H bytes (1 - max_s WholePerson_s)
  Owner Payloads:  Slot 0 [(x1-x0)×(y1-y0)×17B] | ... | Slot (N-1) [...] | 1B 奇偶补齐尾字节

[20 通道 FineSemantic 局部解剖库 (每人物 ROI 行主序交错, 供精细遮挡排除与分装精修调用)]
  0..7 (左侧):   LeftFoot(0), LeftHand(1), LeftLowArm(2), LeftLowLeg(3), LeftShoe(4), LeftSock(5), LeftUpArm(6), LeftUpLeg(7)
  8..15 (右侧):  RightFoot(8), RightHand(9), RightLowArm(10), RightLowLeg(11), RightShoe(12), RightSock(13), RightUpArm(14), RightUpLeg(15)
  16..19 (躯干): Torso(16), EyeGlasses(17, FaceParser 注入), UpperCloth(18, argmax 门控), LowerCloth(19, argmax 门控)

[自定义 AI 软栅格 GPU 存储缓冲 (pack_custom_raster_planes, 最高 64 平面, 4B 对齐)]
  Header:          [plane_count (u32), 0 (u32)] + plane_count × 16B [plane_id, w, h, byte_offset]
  Alpha Payload:   Plane 0 (w×h u8 + pad4) | Plane 1 (w×h u8 + pad4) | ... (供 aux_custom_mask.wgsl 采样)
```

| 通道索引 | `LocalToneSemantic` 枚举 | 界面部位名称 | 概率合成来源与层序不变量 (`finalize_pixel`) | 核心局部调色与保护消费方 |
|---|---|---|---|---|
| `0` | `WholePerson` | 整个人 / 所有人 | `BodyParser` Platt 校准 `task_logits[3]`，与同主 `FaceParser` `Hair/Hat`（无身框时含 `AllFace/Neck`）取 `max` | 单人/全体人物总前景上界（强制所有子通道 $M_k \le M_{\text{WholePerson}}$）及 AI 液化人物冻结 |
| `1` | `Clothes` | 衣服 | `BodyParser` Platt 校准 `task_logits[1]`，并折入 `FaceParser` `SOFT_HAT` 与 `SOFT_CLOTH` 及 `garment.rs` 延伸裙摆 | 婚纱礼服局部明度/色相精调、织物局部去摩尔纹与护衣防染色 |
| `2` | `AllSkin` | 所有皮肤 | $\min(M_{\text{WholePerson}},\, \max(M_{\text{BodySkin}}, M_{\text{FaceSkin}}))$（单次量化前重建） | 全身+面部统一肤色提亮、冷白皮通透感调色（兼容首张稠密页 `RGBA` 快速预览） |
| `3` | `FaceSkin` | 面部皮肤 | 仅由同主 `FaceParser` `SOFT_FACE_SKIN`（`Skin + Nose + L/R_Ear`）确权供给，`Face_Neck` 绝不直写 | 面部独立磨皮匀肤、水润高光及与颈/身体肤色统一基准 |
| `4` | `BodySkin` | 身体皮肤 | `BodyParser` Platt 校准 `task_logits[0]`，并与确权去项链后的 `NeckSkin` 及侧边外扩裸臂取 `max` | 肩颈锁骨、手臂与腿部裸肤独立匀肤美白及身体瑕疵修护 |
| `5` | `Hair` | 头发 | `BodyParser` Platt 校准 `task_logits[2]`、顶边外扩发髻与 `FaceParser` 测地门控 `SOFT_HAIR` 取 `max` | 染发追色、发丝柔顺光泽增强及发际线光晕排除保护 |
| `6` | `Brows` | 眉毛 | 同主 `FaceParser` `SOFT_BROWS`（`LeftBrow + RightBrow`） | 眉色深浅局部调整，列入 `FACE_PROTECTION` 8 通道磨皮禁区 |
| `7` | `Eyes` | 眼睛 | 同主 `FaceParser` `SOFT_EYES`（巩膜 + 虹膜概率直接相加，确保角膜环 `1.0` 无凹陷） | 整眼明眸提亮与局部微锐化，列入五官磨皮与液化冻结核心保护区 |
| `8` | `Lips` | 嘴唇 | 同主 `FaceParser` `SOFT_LIPS`（缺省时由 `goliath29` `Low_Lip + Up_Lip` 兜底） | 唇色点颜色精调、水润唇彩与唇部去死皮干纹 |
| `9` | `Teeth` | 牙齿 | 同主 `FaceParser` `SOFT_TEETH`（缺省时由 `goliath29` `Low_Teeth + Up_Teeth` 兜底） | 牙齿独立去黄提亮与自然冷白校准，严防溢出至牙龈与嘴唇 |
| `10` | `Mouth` | 唇齿（广义口部） | $\max(\text{Lips}, \text{OralCavity}, \text{Teeth})$（缺省时取 `goliath29` `24..29` 概率和） | 整个口唇齿区域的整体色彩保护与肖像液化防拉扯冻结 |
| `11` | `Background` | 背景 | 全局精确互补背景 $1 - \max_s M_{\text{WholePerson}, s}$（稠密页存 `byte 11`，`ROI1` 存独立全图平面） | 环境背景压暗、氛围偏色渲染及手动液化一键背景冻结 |
| `12` | `AllFace` | 面部（含五官眼镜） | 同主 `FaceParser` `SOFT_ALL_FACE`（15 个面颅五官与眼镜子类概率之和） | 面部整体曝光补光、测地核心落种（`>= 160`）与发际光晕排除 |
| `13` | `NeckSkin` | 颈部皮肤 | `neck_owned` 确权 `SOFT_NECK` 扣除 `2 px` 膨胀项链带，加 `extend_lower_neck_from_body_skin` 锁骨延伸 | 颈纹淡化、脸颈色差无缝衔接及 `FaceSkinAndNeck` 联合选区 |
| `14` | `OralCavity` | 口腔（内腔/舌） | 同主 `FaceParser` `SOFT_ORAL_CAVITY`（`FaceParseClass::Mouth`，缺省取 `goliath29::TONGUE`） | 口腔暗部与舌体自然阴影保护，避免美牙提亮令口腔内部发灰 |
| `15` | `EyeWhite` | 眼白（巩膜） | 同主 `FaceParser` `SOFT_EYE_WHITE`（`LeftEyeWhite + RightEyeWhite`） | 亚器官级巩膜去黄去红血丝，零侵入虹膜边缘 |
| `16` | `Iris` | 眼瞳（虹膜） | 同主 `FaceParser` `SOFT_IRIS`（`LeftIris + RightIris`） | 虹膜通透度、瞳色微调与眼神光增强 |

### 5.3 32 槽布尔组合、百图跨图动态同步与 GPU `LocalProGradingPass`

1. **32 槽布尔加减交与逆液化投影（`rust/pm-render-contract/src/custom_mask.rs`、`rust/pm-sdk/src/custom_mask_overlay.rs`）**：`CustomMaskDocument` 提供 **32 个自定义蒙版槽位**（映射局部记录 `102..=133`，按最高非空槽位以 `4` 通道步进按需分配代理纹理，长边 `CUSTOM_MASK_PROXY_EDGE = 1024`），全文档共享最高 `1024` 个几何组件与 `4096` 个笔刷控制点配额。每槽内组件按序执行 **`Add`（$\max(a,b)$）、`Subtract`（$a(1-b)$）与 `Intersect`（$a \cdot b$）**，支持将 AI 人物语义（`Semantic`）、64 平面自描述缓冲池（`pack_custom_raster_planes`）中的 AI 软栅格（`Raster`）与手绘笔刷（`Brush`）、线性渐变（`Linear`）、径向/旋转椭圆渐变（`Radial` / `RotatedRadial`）、线性明度范围（`LuminanceRange`）及 D65 场景线性 sRGB 色彩范围（`ColorRange`）任意布尔组合（例如“一键主体 ∪ 地面 − 底部压暗线性渐变”）。`MaskProjection` 在裁剪旋转、Lensfun 光学畸变矫正及手动液化位移场下通过 `16` 步全步长 + `48` 步 `0.5` 阻尼不动点迭代高精度求逆（收敛容差 `1e-5`），确保画布交互与不可变源图坐标严丝合缝；同时支持一键导出面部（10 通道 `FACE_FREEZE`）、五官（8 通道 `FACE_PROTECTION`）、全身与背景四类 AI 液化冻结掩码。
2. **百图连拍跨图动态蒙版同步工作流（`MaskSyncMode::Replace | Append`）**：在婚礼跟拍或旅拍整组 100 张连拍照片的批量调色中，人物站位、姿态与取景构图逐张变化，传统“直接拷贝光栅掩码像素”会导致严重重影错位。PixelMaster 通过 `rust/pm-render-contract/src/custom_mask.rs`、`rust/engine/src/project/mod.rs` 与 `rust/pm-sdk/src/masks/ai_local.rs` 协同实现**语义溯源 + 逐图原地重算**：

```mermaid
flowchart LR
    Src["源照片局部蒙版 (AI 语义 + 自定义 32 槽)"] --> Classify["sync_local_masks 资格审查与 extract_syncable_base 剥离"]
    Classify -->|"纯所有人/背景 AI 记录"| CopyAI["同步记录 0..17, 跳过单人槽 3..6 防跨图错配"]
    Classify -->|"含手绘笔刷的混合蒙版"| Strip["自动剥离单图 Brush/SmartObject, 保留语义+渐变基底"]
    Classify -->|"纯手绘或纯点选对象"| Skip["安全跳过并记入 LocalMaskSyncReport.skipped_names"]
    CopyAI --> Mode{"MaskSyncMode"}
    Strip --> Mode
    Mode -->|"Replace (覆盖模式)"| DstR["清空目标图 0..134 记录并按原槽号写入"]
    Mode -->|"Append (追加模式)"| DstA["保留目标图既有蒙版, 寻址首个空闲槽位追加"]
    DstR --> Recomp["Session::recompute_synced_custom_masks"]
    DstA --> Recomp
    Recomp --> Engine["按 RasterMaskOrigin 逐图动态重算主体/天空/场景宠物并上传 GPU"]
```

   - **组件级同步资格过滤与混合蒙版底座提纯**：`sync_local_masks` 同步跨图通用的 `AllPeople`（记录 `0..17`）与 `Background`（记录 `17`）AI 语义调整（含基础影调、24 维局部 HSL、局部曲线与 `LocalProGradingRecord`），自动跳过与单张照片站位强绑定的 `Person 1..4` 单人槽位（计入 `skipped_person_specific`）。对 32 个自定义槽位，`CustomMaskSlot::extract_syncable_base` 校验 `semantic_intact` 与组件几何类型：归一化渐变（`Linear / Radial / RotatedRadial`）、线性明度/色彩范围、`AllPeople/Background` 语义引用以及携带可重算溯源标签 `RasterMaskOrigin`（`Subject`、`Background`、`Sky`、`SceneClasses(u16)`）的 AI 软栅格全部放行；若摄影师在“天空 AI + 顶部线性渐变”之上补画了几笔手绘擦除笔刷（`Brush`），提取器会自动剥离照片绑定的手绘笔刷与首部悬空非 `Add` 算子（计入 `stripped_hybrid_slots`），保留纯净的“天空 + 渐变”参数化底座（纯手绘或 `SmartObject` 交互点选蒙版则安全跳过并汇报名称）。
   - **`Replace` / `Append` 双模式槽位编排与目标图按需重算**：在 `MaskSyncMode::Replace`（替换现有蒙版）下，引擎先清空目标照片全部 `134` 条局部记录再按源槽号一一落位；在 `MaskSyncMode::Append`（叠加保留现有蒙版）下，目标照片原有局部精修完整保留，新同步的自定义蒙版自动寻址首个空闲槽位写入（超出 32 槽上限时精确统计 `dropped_capacity_slots`），并同步清除源图的 `smartPrompt` 缓存元数据。当任一目标照片在会话中打开或进入批量导出渲染时，`Session::recompute_synced_custom_masks` 扫描槽内所有 `RasterMaskOrigin`，若当前会话尚未驻留对应语义平面，即刻针对该目标照片的新人物位置、新天际线或新宠物姿态原地调用 `compute_subject_mask`、`compute_background_mask`、`compute_sky_mask` 或 `compute_scene_pet_mask`，原地热更新 `plane_id` 并通过 `sync_custom_raster_planes_to_engine` 同步至 GPU 存储缓冲，实现百图连拍“一次布光调色、张张精准贴合”。
   - **`LocalMaskSyncReport` 可审计同步回执**：每次跨图同步均输出结构化统计回执，涵盖同步成功的通用 AI 记录数 `synced_ai_records`、同步成功的自定义槽数 `synced_custom_slots`、自动剥离笔刷保留语义底座的混合槽数 `stripped_hybrid_slots`、安全跳过的纯手绘/点选槽数及名称 `skipped_brushed_slots / skipped_names`、跳过的单人专属记录数 `skipped_person_specific`、`Append` 满载溢出数 `dropped_capacity_slots` 以及待目标图原地重算的 `(dst_slot, RasterMaskOrigin)` 列表 `recompute_origins`。
3. **GPU `LocalProGradingPass` 局部专业调色引擎（`rust/engine/src/local_pro_grading.rs`、`rust/pm-gpu-engine/src/passes/local_pro_grading.rs`、`local_pro_grading.wgsl`）**：激活蒙版在 `wgpu` 计算管线（S5/S6 与 S7 之间的 `Rgba16Float` 场景线性帧，无活跃记录时零派发开销）上按 `8×8` 工作组驱动三大高级局部算子，并支持 **6 种图层混合模式**（`Normal`、Oklab 明度保持 `Luminosity`、Oklab 色度保持 `Color`、Pegtop `SoftLight`、`Multiply`、`Screen`）：
   - **局部点颜色（`LocalPointColor`）**：单蒙版最多 **4 组 Oklab LCh 靶向色板**，独立控制色相偏移（`[-100, 100]` 映射 `±0.5 rad`）、饱和度偏移、明度偏移、色彩均匀度 `variance` 以及总范围/色相/饱和度/明度四维平滑容差，内置 7 步二分搜索保持明度与色相不变的线性色域压缩（`oklab_to_linear_gamut`）；
   - **局部 3D LUT（`LocalLut3DRef`）**：支持内置胶片预设、自定义 `.cube` 与 HaldCLUT 查找表，在 GPU 存储缓冲上执行精确 **6 四面体分片插值（`sample_lut3d_tetrahedral`）** 与 `[0, 1]` 强度混合；
   - **局部细节（`LocalDetailParams`）**：单遍 `5×5` 邻域扫描同步完成双边保边明度降噪（`σ_r ∈ [0.035, 0.14]`）、亮度引导对立色度降噪（`σ_r ∈ [0.06, 0.22]`）、自适应步长（`2 px / 4 px` 跨越织物编织周期）色度频域去摩尔纹，以及带边缘掩码与 `±0.22` 光晕钳制的多尺度非锐化掩模（Unsharp Mask，半径 `0.5..=3.0`）。

### 5.4 选人、智能提示与发布

[人物选择](../../rust/pm-render-contract/src/semantics.rs)将配方中的 `-1` 解为全体，非负整数解为检测到的人脸序号。还要在当前照片中查找该人对应的语义槽。50 个逻辑人物位置、4 个密集页位置和局部调整的记录编号用途不同。指定人脸没有可靠归属时，不借用第一人或全体掩码。重打光在单人缺槽时可用该脸的局部法线范围，多人缺槽或所选人不存在时报告受限原因。

[工程记录](../../rust/pm-desktop/src/masks/records.rs)保留未知的外层字段，实际几何按渲染合同读取。智能选区的临时编号只在相应会话内有意义。切图、重新打开、撤销或重做后，[绑定器](../../rust/pm-desktop/src/masks/install.rs)核对来源、提示与版次。如果同一个编号已经指向另一份内容，就在运行文档中重新分配编号。点击的正负分组和各组内顺序同时用于首次推理和重建。

[SDK 发布操作](../../rust/pm-sdk/src/tools/mask_publish.rs)只打包当前文档引用的平面，并在上传前释放平面锁。[GPU 提交](../../rust/pm-gpu-engine/src/sidecars/custom_document.rs)核对来源、资源预算和当前版次，成功后才交换新旧文档。失败时下次重新上传，诊断覆盖层仍核对上次成功的内容标识。清空最后一层也需要提交，以释放不再被使用的 GPU 平面。

---

## 6. 核心架构设计权衡

| 架构决策点 | PixelMaster Studio 选择的方案 | 备选方案及放弃原因 | 核心工程收益 |
|---|---|---|---|
| **多人实例归属切分** | 语义 `body_parser` + **`512 px` 多源测地距离流形（Geodesic Dijkstra）** + 三级净化种子 | 重型端到端实例分割网（如 Mask2Former）或欧氏边界框中心切分 | 重型实例网 CPU 耗时超秒级且边缘粗糙；欧氏切分必导致合照发梢/裙摆串色。`512 px` 测地传播仅耗数毫秒即可贴合色彩与前景流形精准分界，阻断隔空与跨膝偷发丝。 |
| **概率激活与标定位置** | 面部 `22 softmax + 4 sigmoid` 双头解耦；全身逆投影回源坐标后再执行正斜率 **Platt 校准** | 全通道单一 `softmax`/`argmax` 或在模型低分网格预烘焙 `sigmoid` | 保护睫毛/胡须不被皮肤概率淹没；先对连续 logit 双线性插值再做 Platt 标定，消除上采样阶梯伪影并严格保障层序包含不变量。 |
| **远景与大礼服分辨率自适应** | 单人全图直出 + **`< 35%` 远景自动局部重解析** + **四边越界按需外扩 BFS 生长** | 一律固定全图推理，或无条件以 `2048×2048` 超高分运行分割网 | 兼顾常规人像 `171 ms` 极速响应与远景小人物 3–5 倍细节增益，按需补齐拖尾婚纱与凤冠且绝不误吸旁人断连衣角。 |
| **多人语义内存与 GPU 布局** | `1..=4` 人 `4×17` 稠密交错页 + `5..=50` 人 **`ROI1` 稀疏包围盒目录** + 单次 `u8` 量化 | 为所有人物常驻全分辨率多通道 `f32` 张量 | 1–4 人合照 GPU 单次采样即可获取全部 17 语义，多人团体照内存随局部 ROI 面积线性收敛（硬上限 `512 MiB`）。 |
| **局部蒙版跨图批量同步** | `RasterMaskOrigin` 语义溯源标签 + `extract_syncable_base` 剥离手绘笔刷 + `Replace`/`Append` **逐图原地重算** | 直接将源照片的光栅 Alpha 像素掩码缩放拷贝至目标图 | 百图连拍批量同步“压暗天空 + 提亮主体 + 绿植调色”预设时，每张目标照片按自身新站位与天际线动态重算严丝合缝的语义蒙版，零错位残影。 |

---

## 7. 兄弟章节导航

- [GPU 场景线性渲染管线与受限显存分块导出](gpu-rendering-and-export.md)：深入 `4×17` 语义库、32 槽自定义蒙版与 `LocalProGradingPass` 在 `wgpu` S0–S7 线性计算图及分块导出中的执行机制。
- [AI 人像精修引擎、频域保护与神经美妆管线](portrait-retouch-engine.md)：深入 26 通道亚器官面部掩码、项链/彩绘/妆容保护区与 `RoleBeautyPolicy` 驱动的像素级精修与立体美妆算法。
- [解剖几何塑形、神经轮廓流与实时网格液化](geometric-sculpting-and-liquify.md)：深入 194 点全头颅关键点、17 点人体骨架及 AI 语义冻结蒙版约束下的防折叠几何形变管线。
- [PixelMaster Studio 原生 Rust 总体架构设计](architecture.md) · [模型训练算法、架构与工程方法论](model-training.md)
