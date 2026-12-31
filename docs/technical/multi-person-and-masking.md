# 多人检测配准、测地归属切分与全场景语义蒙版体系

在商业婚礼跟拍、影楼多人合照与户外旅拍暗房中，局部修图与分区调色长期面临四大工程顽疾：
1. **贴脸与交叠串色**：多人肩并肩贴脸或挽手落座时，单人修图与局部调色蒙版极易向邻座溢出；
2. **欧氏框切分截断**：按检测框中心或垂直平分线切分重叠区域，必然把甲飘向乙肩头的碎发或铺地的宽摆婚纱强行划归乙；
3. **远景小人物失真**：风光人像中占比极小的远景人物在全图固定输入尺寸下有效像素骤降，五官、手指与鞋袜边界严重糊连；
4. **非人像场景失明**：传统人像分割器无法覆盖宠物绒毛、树冠漏光天空、建筑水体与桌面静物等全题材局部调色需求。

PixelMaster Studio 在 `pm-ai`、`pm-render-contract`、`pm-sdk` 与 `pm-desktop` 四层原生 Rust 架构之上，构建了一套从多模态人物发现、全局二分图配准、双层概率校准语义解析、自适应局部重解析、**`512 px` 测地距离流形实例切分**，到全场景布尔组合与 GPU 局部专业调色的一体化语义蒙版体系。

> [!IMPORTANT]
> **核心技术指标与架构壁垒速览**
> - **多模态联合配准与稳定槽位**：融合 `SCRFD` 人脸检测、`D-FINE-S` 全身检测与 `RTMPose-M` 17 点人体骨架执行 Kuhn-Munkres 全局最优二分图配准，原生支持 **4 个稠密实时人物独立槽位**（`ROI1` 稀疏目录最高扩展至 **50 槽位**），完整兼容无脸背影主体与半身特写，并由 `person_role`（女/男/童/长四分类 + 年龄回归）驱动分角色自适应美颜保护。
> - **CPU 极速双层高精语义解析**：DINOv2-Small `body_parser`（`768×1024` 等比输入）在 6 线程 CPU 上仅需 **`171 ms`** 并行完成 **29 类全身解剖语义 + 4 路 Platt 概率校准软任务**推理；EfficientNet-B2 26 通道 `face_parser`（`512×512`）仅需 **`22 ms`** 完成 `22 softmax + 4 sigmoid` 亚器官级面部与毛发解析。
> - **远景自动放大与四边越界补解析**：单人远景中当人物框与衣物框面积占比 **`< 35%`** 时自动切换高分辨率局部 ROI 重解析；沿初始裁片上/下/左/右四边扫描连续触边游程，自动按几何比例外扩二次推理并羽化融合拖尾婚纱、披风、张开双臂与高耸头冠。
> - **`512 px` 测地距离场（Geodesic Chamfer）多人归属切分**：在前景概率—色彩—肤衣流形上从各人物面部核心与净化骨架种子并行传播最短测地路径，凭高势垒阻断跨背景空隙“隔空偷发丝”与跨膝盖爬升“抢占邻座头肩”，彻底终结合照串色。
> - **全场景精细抠图与布尔局部调色**：结合 `256×256` 仅边缘瓦片激活的 `matting_refine` 软抠图、12 类 `scene_pet_seg` 场景宠物分割、支持加/减/交布尔运算与 `Replace`/`Append` 跨图动态重算的 32 槽自定义蒙版，直接驱动 GPU `LocalProGrading` 局部点颜色、3D LUT 与局部细节引擎。

---

## 1. 多模态人物发现、主次排序与角色感知

单一检测模态难以招架商业实拍的复杂构图：纯人脸检测会漏掉背影新娘与大角度侧颜；纯全身检测在紧密群像中易产生包裹多人的冗余复合框；重度欠曝逆光原片与占画幅逾 70% 的特写大脸则会击穿常规锚点感受野。`pm-ai` 通过多模态交叉互救与确定性二分图配准实现全场景鲁棒建槽：

```mermaid
flowchart TD
    subgraph L1["1. 多模态人物发现与交叉补救"]
        Proxy["2048px 场景线性转 sRGB 分析代理图"] --> SCRFD["SCRFD 人脸检测 (640 多尺度 + 0.5x 特写回退 + p93<0.35 双曲提亮)"]
        Proxy --> DFINE["D-FINE-S 全身检测 (640x640, 300 Queries, 阈值 0.40)"]
        SCRFD --> Protect["subjects.rs 冗余复合框剥离与头肩框几何合成 (FaceSynthesis)"]
        DFINE --> Protect
        Protect --> Pose["RTMPose-M 骨架推理 (192x256, SPLIT=2 SimCC 17 点微批解码)"]
        Pose --> Rescue["无脸显著骨架头部裁片二次补检 (pose_head_rescue, p93<0.40)"]
    end

    subgraph L2["2. 全局二分图配准、主次排序与身份对账"]
        SCRFD --> Assoc["Kuhn-Munkres 最大权 1:1 配准 + 重复骨架抑制 + 散景路人过滤"]
        Rescue --> Assoc
        Assoc --> Rank["subject_ranking 构图自适应五维主次排序 + reconcile 单图几何双射账本"]
    end

    subgraph L3["3. 解剖几何、角色路由与双层语义解析"]
        Rank --> LM194["两阶段 194 点全头颅关键点 (pm_landmark_142 + Umeyama 33点对齐 ext52)"]
        Rank --> Role["person_role 128x128 头肩四角色分类与年龄回归 (<3ms CPU)"]
        Rank --> BodyP["DINOv2-Small 29+4 全身解析 (<35% 远景局部放大 + 四边触边外扩)"]
        Rank --> FaceP["EfficientNet-B2 26ch 面部解析 (22 softmax + 4 sigmoid, 项链膨胀净空)"]
    end

    subgraph L4["4. 测地实例归属切分与稀疏落库"]
        BodyP --> Geodesic["instance_partition.rs 512px 多源测地距离场 (Geodesic Chamfer) 归属切分"]
        FaceP --> Geodesic
        Geodesic --> Bank["4x17 稠密页 / ROI1 稀疏语义库 (最高 50 槽) + 20ch FineSemantic 解剖库"]
    end
```

### 1.1 多尺度抗暗光发现与跨模态双向互救

1. **`SCRFD` 特写回退与无损暗光双曲提亮（`rust/pm-ai/src/scrfd.rs`）**：
   - 在步长 `8 / 16 / 32` 的三级特征金字塔上解码边界框与 5 点面部锚点。当常规 `1.0×` 尺度未检出大脸（最大边 `< 0.38 × min(W, H)`）或检出为空时，自动在居中填充的 `0.5×` 画布上补跑推理，使超近景大特写落回最佳锚点尺度并经 `NMS = 0.40` 合并。
   - 通过跨步采样直方图在 `< 0.5 ms` 内计算代理图亮度第 93 分位数 `p93`；若判定为重度暗光或逆光剪影（`p93 < 0.35`），自动生成单调双曲提亮查找表 $y = \frac{g \cdot x}{1 + (g - 1)x}$（增益 $g \in [1.0, 4.0]$，仅作用于独立检测缓冲，绝不修改渲染图像素），大幅拉升暗部人脸召回率。
2. **`D-FINE-S` 复合框净化与头肩框合成（`rust/pm-ai/src/person_detector.rs`、`rust/pm-ai/src/analyzer/subjects.rs`）**：
   - `D-FINE-S` 在 `640×640` 输入上以对齐 11 位定点权重的双线性采样推理 300 条查询（置信度 `>= 0.40`，`NMS = 0.65`）。
   - `prune_redundant_composite_boxes` 自动剔除内部所有子人脸均已被更紧凑框覆盖的多人外包大框；对仍被复合框共享而无独立全身框的显著人脸，`protect_faces` 按人脸几何比例向外合成紧凑头肩躯干框（左右各扩 `0.7w`、上扩 `0.4h`、下扩 `3.0h`，标记为 `FaceSynthesis`），保障每位主角拥有独立初始 ROI。
3. **`RTMPose-M` 亚像素 SimCC 骨架与头部靶向补检（`rust/pm-ai/src/pose/simcc.rs`）**：
   - 每个人物框外扩 `1.25×` 采样至 `192×256`，按 `POSE_MICROBATCH = 4` 微批推理水平 `384` 桶与垂直 `512` 桶（`SPLIT = 2` 亚像素精度）的一维 `SimCC` 分布，输出 COCO 17 点人体骨架与核心关节可靠度 `reliability`。
   - 对未匹配人脸但骨架显著（`score >= 0.45` 且至少 2 个头部关键点置信度 `>= 0.35`）的个体，自动围绕头部关键点质心裁切高分局部窗口，结合局部暗光提亮（`p93 < 0.40`）执行 `detect_pose_head_fallback` 挽救远景小脸与侧脸；真实背影人物则作为无脸（`headless`）独立槽位进入全身分割与美体流程。

### 1.2 全局二分图配准、主次排序与单图几何身份账本

- **人脸尺度归一化的 Kuhn-Munkres 配准（`rust/pm-ai/src/pose/mod.rs`）**：`face_pose_affinity` 在评估人脸与骨架亲和度时，**强制以人脸尺寸（`1.15 × face_size`）而非全身框宽度归一化头心偏移**，防止宽大婚纱或多人复合框借虚胖宽度放大匹配半径。几何项融合头心距离（`0.55`）、头部关键点落入扩展人脸框覆盖率（`0.30`）与双眼中心对齐度（`0.15`），配合上半身位置约束（惩罚 `rel_y > 0.40` 的下半身错配），经 **Kuhn-Munkres 最大权二分图算法**求解全局最优 `1:1` 关联。随后 `deduplicate_overlapping_poses` 清理同人半身/全身重复骨架（以双鼻间距 `> 0.20 × scale` 保护贴面相拥情侣不被误合），`filter_bystander_poses` 滤除无脸低置信背景散景路人（无脸骨架须满足 `score >= 0.60`、可见点 `>= 8` 且相对最大主体面积 `>= 15%`）。
- **构图感知的五维主次排序（`rust/pm-ai/src/subject_ranking.rs`）**：系统综合面积根号比 `Size`、相对近景深度 `Depth`、局部拉普拉斯清晰度 `Sharpness`、画面中心度 `Center` 与人脸显著度 `Face` 五项归一化指标对候选人排序，并根据构图与任务动态切换策略权重：

| 排序策略与触发场景 | 面积 (`Size`) | 近景深度 (`Depth`) | 对焦锐度 (`Sharpness`) | 中心构图 (`Center`) | 人脸显著度 (`Face`) |
|---|---|---|---|---|---|
| **常规单人 / 双人构图**（默认分析策略） | **`0.49`** | `0.00` | `0.06` | `0.13` | **`0.32`** |
| **横排多人合影**（`>= 3` 大脸且纵向中心跨度 `< 0.20`） | `0.08` | `0.00` | `0.16` | **`0.60`** | `0.16` |
| **深度辅助路人保护**（`PasserbyRankingPolicy` 含深度图） | **`0.34`** | **`0.28`** | `0.18` | `0.12` | `0.08` |

- **单图修订身份账本（`rust/pm-ai/src/reconcile/mod.rs`）**：当同一源图（`source_key` 一致）因二次裁剪或参数联动重跑分析时，`geometry-bijection-v1` 综合人脸 IoU（`>= 0.25`）、5 点均方根误差（`<= 0.18`）、稠密关键点 90% 截尾均方根误差（`<= 0.12`）与高可靠骨架 IoU 计算继承代价。若次优解与最优解总代价差 `< AMBIGUITY_MARGIN` 则判定存在歧义，拒绝盲目复用旧 `InstanceId`；用户手动移除的人物会写入 `UserDeleted` 墓碑记录，阻止相邻活跃身份抢占该几何位置。

### 1.3 两阶段 194 点全头颅关键点与 `PersonRole` 角色保护路由

- **194 点解剖关键点（`rust/pm-ai/src/landmark.rs`）**：Stage 1（`pm_landmark_142`）将 `1.48×` 人脸框采样至 `192×192`，预测 142 个五官下颌关键点、逐点遮挡可见度 `visibility_142 ∈ [0, 1]` 与三维欧拉姿态角 `pose_euler`（Pitch / Yaw / Roll）。Stage 2（`pm_landmark_ext52`）取前阶段输出的 33 点下颌轮廓，与标准模板 `EXT_TARGET_33` 闭式拟合 **Umeyama 相似变换**（复数旋转缩放 $w = a + bi$，逆映射 $\det = a^2 + b^2$）对齐至 `128×128`，回归 52 个额头、太阳穴与颅顶扩展点并逆投影回原图，构建完整的 194 点全头颅几何基准。
- **四角色分类与防失真美颜路由（`rust/pm-ai/src/person_role.rs`）**：`PersonRoleClassifier` 截取边长 `1.65 × base`、下移 `0.06 × base` 的 `128×128` 头肩框（6 线程 CPU 单脸 `< 3 ms`），输出 `Female / Male / Child / Elder` 四角色概率与连续年龄 `age_years`。`RoleBeautyPolicy` 支持工具栏按角色筛选或单脸手动覆盖，并按角色自动缩放 8 大精修类别强度，保护儿童原生肤质毛孔、杜绝男士误上红唇腮红、保留长辈自然神韵：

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
| **`body_parser`** | DINOv2-Small + 多尺度头，`768×1024` 等比 Letterbox | `semantic_logits [1,29,512,384]` (`softmax`) + `task_logits [1,4,512,384]` (Platt `sigmoid`) | **`171 ms`** | 29 类全身左右肢体/服饰语义 + `BodySkin / Clothes / Hair / Person` 四路校准软蒙版 |
| **`face_parser`** | EfficientNet-B2，`512×512` (`1.6×` 人脸居中框) | `output [1,26,512,512]` (`0..22` `softmax` + `22..26` 独立 `sigmoid`) | **`22 ms`** | 15 路精细五官/眼白/虹膜/饰品平面 + 睫毛/鼻孔/胡须/外延皮肤 4 路非互斥叠加层 |
| **`matting_refine`** | 轻量残差精修网，`[B,4,256,256]` (RGB + 粗 Alpha) | `alpha [B,1,256,256]` (`overlap=32` 升余弦拼合，纯内外块 `0 ms` 跳过) | 按边缘块数线性缩放 | 人物碎发、婚纱薄纱、宠物绒毛与复杂背景交界带的亚像素软抠图（支持 RGB 引导滤波回退） |
| **`scene_pet_seg`** | 轻量语义分割网，`512×512` 等比 Letterbox | `logits [1,12,256,256]` (`softmax` + 逆投影 RGB 引导滤波) | **`< 25 ms`** (`0 MB` 显存) | 天空、植被、建筑、水体、地面、道路、墙面、车辆、美食桌面、猫、狗 12 类环境宠物蒙版 |

### 2.1 面部 `22 + 4` 双头解耦与项链/彩妆保护（`rust/pm-ai/src/parser.rs`、`rust/pm-sdk/src/masks.rs`）

- **角膜环零凹陷与项链膨胀净空**：`FaceParser` 前 22 个互斥通道经稳定 `softmax` 聚合为 15 路 `soft_parts`。其中整眼掩码 `SOFT_EYES` 直接累加巩膜与虹膜概率，保证虹膜边缘角膜环维持 `1.0` 满覆盖，避免对两通道取 `max(0.5, 0.5)` 造成环形保护塌陷；当检测到项链（`SOFT_NECKLACE >= 25`）时，自动执行半径 `1..3 px` 的可分离最大值膨胀，在颈部融肤时乘以 `1 - clamp(2.5 × necklace, 0, 1)`，防止颈部磨皮模糊金属细链与吊坠。
- **非互斥微毛发叠加层**：通道 `22..26`（`AUX_EYELASH` 睫毛、`AUX_NOSTRIL` 鼻孔、`AUX_BEARD` 胡须、`AUX_OTHER_SKIN` 外延皮肤）跳过 `softmax`，各自通过独立 `sigmoid` 输出可与主器官重叠的概率平面，使叠覆在眼睑与面颊皮肤上的半透明细碎毛发不再被大面积皮肤类挤压归零。此外，`pm-sdk/src/masks.rs` 在构建人像四通道掩码（`[FaceSkinAndNeck, Protection, BodySkin, UnderEyePouch]`）时，还会自动检测面颊彩绘与重度腮红（`makeup_protect`）并按比例衰减磨皮通道，防止水润磨皮漂白妆容艺术细节。

### 2.2 全身 `29 + 4` Platt 校准、脸颈确权与层序不变量（`rust/pm-ai/src/body_parser.rs`）

1. **SHA-256 合同锁死与零填充逆投影**：会话初始化时，`contract.rs` 强制校验 ONNX 内嵌元数据与 [goliath29_v1.json](../../ml/config/body_parsing/goliath29_v1.json) 及 `ml/config/body_parsing/retouch_mask_v1.json` 的编译期 SHA-256 摘要。逆投影函数 `CropGeometry::output_axis` 采用像素中心半偏移映射 $q = ((p + 0.5) \cdot s + \text{pad}) \cdot \frac{O}{I} - 0.5$，并将双线性插值抽头严格钳制在有效非填充区间 $[\lceil a - 0.5 \rceil, \lceil b - 0.5 \rceil - 1]$ 内，绝不采样中性灰补边像素。
2. **逆回投后正斜率 Platt 概率标定**：4 路修图软任务（`BodySkin / Clothes / Hair / Person`）并不在 `512×384` 低分网格上提前做 `sigmoid`，而是先在目标像素坐标双线性插值连续 logit $z_k$，再通过独立校准集拟合的正斜率 Platt 参数计算 $P_k = \sigma(a_k z_k + b_k)$（强制校验 $a_k > 0$），消除上采样阶梯伪影并保持极低的二值期望校准误差（ECE）。
3. **脸颈归属确权与锁骨下颈无缝延伸**：29 类中的类别 3（`Face_Neck`）混杂脸颈，故 `sample_crop` 从不由其直接生成皮肤，仅在该槽位拥有同属一人的 `FaceParser`（`neck_owned == true`）时拆分写入 `FaceSkin` 与 `NeckSkin`。若长颈超出 `1.6×` 面部裁切框底边，`extend_lower_neck_from_body_skin` 从底边 `NeckSkin >= 64` 种子出发，在下方 `0.35 × face_side` 锁骨带内沿四连通 `BodySkin >= 48`（排斥衣服、头发与面部）自动向下生长并在末端 20% 平滑渐隐，消除颈部横向截断痕。
4. **严格层序包含不变量与上线门禁**：单次量化前，`finalize_pixel` 将所有子通道严格钳制于总人物前景 `Person` 之下，并生成零额外羽化的精确互补背景：

$$M_{\text{Person}, s} \in [0, 1], \quad \forall k \neq \text{Background}: M_{k, s} = \min\!\big(\max(M_{k, s}, 0),\, M_{\text{Person}, s}\big)$$

$$M_{\text{AllSkin}, s} = \min\!\big(M_{\text{Person}, s},\, \max(M_{\text{BodySkin}, s}, M_{\text{FaceSkin}, s})\big), \quad M_{\text{Background}} = 1 - \max_{s} M_{\text{Person}, s}$$

```text
raw logits [1, 29+4, 512, 384]
  └─► 有效非填充中心逆双线性采样 (CropGeometry::output_axis)
        ├─► semantic_logits (29ch) ──► 稳定 softmax ──► 20ch FineSemantic + 唇齿口腔辅助通道
        └─► task_logits (4ch)      ──► 正斜率 Platt 标定 P_k = σ(a_k·z_k + b_k), a_k > 0
                                            │
  ┌─────────────────────────────────────────┘
  ▼
测地归属权重门控 w_s(x,y) ──► 同主 FaceParser 确权融脸颈 (项链 2px 膨胀净空 + 下颈锁骨 4 连通延伸)
  └─► 层序上界闭区间投影 (M_k <= M_Person) ──► 重建 AllSkin 与互补 Background ──► 单次 u8 量化落库
```

训练与准入侧配套 `ml/config/body_parsing/retouch_mask_v1.json` 严格一票否决门禁：在长边 `2048 px`（`±2 px` 欧氏容差）基准下，单图凡出现衣物或背景上的裸肤误检连通块面积 `>= 0.2% × Person`、真裸肤漏检面积 `>= 2.0% × BodySkin`、纯空场景出现 `>= 1 px` 假阳性前景，或终态层序违例 `> 1e-6`，候选权重即被直接拦截。

---

## 3. 远景小人物自动放大与四边越界礼服/发饰自适应外扩

### 3.1 单人远景 `< 35%` 自动高分辨率局部重解析

中近景单人照直接在全幅代理图上执行一次 `BodyParser` 推理，实现零裁切损耗。但在风光旅拍、大场景环境人像中，远景单人占全画面积往往不足一成，全图缩入 `768×1024` 会令人物细节严重退化。`should_crop_single_person` 对单人画面实施自动门控：当唯一主体的姿态框与前景服饰框宽高均 `>= 16 px` 且面积占比均 **`< 35%`**（`SINGLE_PERSON_CROP_AREA_THRESHOLD = 0.35`）时，自动切换至 `parse_slot_crop` 局部放大模式——按 `D-FINE-S` 人物框外扩 `8%` 独立送入 `768×1024` 模型，赋予远景小人物 `3×–5×` 的等效分辨率提升；而在检出多张人脸的合照中，即便仅有一个骨架配准成功也严禁使用全图单框路径，防止小路人借全图框吞并前景主角。

### 3.2 四边触边扫描与连通生长二次补解析（`rust/pm-ai/src/body_parser/garment.rs`）

针对坐姿拖尾婚纱、宽摆礼服、披风、张开双臂或高耸戏曲头冠超出 `1.08×` 初始姿态框的场景，`garment.rs` 对未贴紧画面物理边界的四条内部裁切边执行连续游程扫描与按需二次补解析：

| 越界边方向 | 触边判定准则 (`clipped_edges`) | 二次外扩比例 (`expanded_rect`) | 融合与保护策略 (`extend_garment`) |
|---|---|---|---|
| **上边 (`top`)** | 顶行连续 `>= ceil(w / 6)` 像素 `Person >= 0.5` | 向上外扩 `ceil(h / 3)` | 补齐高耸头冠、发髻与举手肢体（同步生长 `Person / BodySkin / Hair`） |
| **下边 (`bottom`)** | 底行连续 `>= ceil(w / 4)` 像素 `Clothes >= 0.5` | 向下外扩 `1.0h`，左右联动各扩 `w / 3` | 补齐坐姿长裙摆与拖尾婚纱（自原框下部 `1/4` 起算渐隐） |
| **左边 (`left`)** | 左列连续 `>= ceil(h / 6)` 像素 `Person >= 0.5` | 向左外扩 `1.0w`，向下联动外扩 `h / 4` | 补齐左侧宽大披风、水袖与平伸手臂（同步生长衣袖与裸露手臂皮肤） |
| **右边 (`right`)** | 右列连续 `>= ceil(h / 6)` 像素 `Person >= 0.5` | 向右外扩 `1.0w`，向下联动外扩 `h / 4` | 补齐右侧宽摆礼服与伸展肢体，严格受测地归属权重门控 |

在融合补充裁片时，`extend_garment` **仅以原框被截断边上置信度 `>= 128` 的已确权像素为唯一起始种子**，在他人竞争前景 `< 128` 且测地权重 `> 0` 的条件下向外做四连通 BFS 扩展（`alpha >= 32` 继续传播），阻断跨空隙误吸旁人衣物；原框内侧 `fade = max((x1 - x0) / 12, 1)` 宽度内平滑过渡，且原框内既有的皮肤、头发与面部预测受到严格保护不被覆盖。

---

## 4. 512px 测地距离场（Geodesic Chamfer）多人实例归属切分

### 4.1 欧氏切分失效机理与 `512 px` 多源流形建模（`rust/pm-ai/src/body_parser/instance_partition.rs`）

在多人紧挨或肢体交叠合照中，各槽位外扩后的 `PersonCrop` 存在大面积重叠，语义分割器在重叠区内会对邻座身体同样输出 `WholePerson ≈ 1.0`。欧氏几何切分无法感知背景空隙与衣物色彩边界，必然把跨过中线的发丝、搭肩手臂或交叠裙摆错划给邻座。

当活跃人物裁片 `>= 2` 时，`OwnershipMap::build` 构建长边 **`512 px`**（`GRID_MAX_EDGE = 512`）的工作栅格，汇聚联合前景 $U(p)$、面积平均色彩 $\mathbf{I}_p$（`ProxyRgb`）、肤衣主导标志 $S_p$ 以及包含 `trace_reachable_garment` 可达外扩服饰在内的各槽真实可发射集 `slot_emits`，并按三级冲突消解规则提纯初始种子：
1. **面部核心最高优先权**：`FaceParser` 面部核心（`SOFT_ALL_FACE >= 160`）独占落种，排斥一切外源骨架；
2. **自体前景校验的躯干骨架**：肩、髋关节与 6 条躯干颈部骨骼段仅在**该槽位自身主裁片预测 `primary_cov >= 0.50`**、骨骼沿线连续低前景（`< 0.35`）`<= 2` 格、总背景占比 `<= 20%` 且未侵入他人 `1.08×` 面部框时落种；
3. **有向父子四肢链与躯干核排斥**：肩→肘→腕、髋→膝→踝必须沿已连通父节点向下游延伸（连续背景断点 `<= 1` 格），且独立高分远端关键点严禁落入他人内缩 10% 的躯干核心框（`torso_cores`），彻底防止遮挡错位手腕关键点落在邻座裙摆上“污染水源”。

### 4.2 测地边权函数与两大经典合照边界病理阻断

与 `body_parser.rs` 形态学羽化 `chamfer_distance` 的 `3 / 4` 正交/对角 Chamfer 距离同构，`OwnershipMap` 在 8 邻域栅格（正交步长 $1$、对角步长 $\sqrt{2}$）上以 Rayon 并行运行多源测地 Dijkstra 最短路，边转移代价为：

$$c(u \to v) = \ell_{uv} \cdot \begin{cases} 2500.0, & U(v) < 0.20 \ \text{或对角两侧正交邻格均满足}\ U < 0.20\ (\text{diag\_pinch}) \\ 1.0 + 10.0\,\|\mathbf{I}_u - \mathbf{I}_v\|_2 + 2.5\,|S_u - S_v| + 4.0\,\big(1 - U(v)\big), & \text{前景流形内部} \end{cases}$$

```text
病理一：隔空背景空隙“瞬移”偷发丝                 病理二：双膝接触“逆流爬升”偷邻座头肩
[人物乙 躯干+外侧弱碎发]  |空隙 U<0.20|  [人物甲]     [人物乙 头肩+弱发丝]  |空隙|  [人物甲 头肩]
       cov_乙=0.12        | +2500/步 |  外扩框扫及          ▲ 禁逆流爬升    |    |        │
       cov_甲=0.35 ───────┴── 阻断! ─┴── 甲种子            └─ (vd >> gd+120) [双膝相接 U≈1.0]
```

- **阻断隔空“瞬移”偷发丝**：当甲的外扩框跨过背景墙或沙发间隙（$U < 0.20$）扫到乙外侧一缕碎发并给出高于乙的微弱响应时，`+2500.0` 的背景高势垒与 `diag_pinch` 对角夹断保护使甲抵达该碎发的测地距离暴增数千，在 `vk_crossed_extra_bg` 校验中被直接否决。
- **阻断跨膝盖接触“逆流爬升”偷头肩**：当两人并排落座、双膝或裙摆相连（底部存在合法前景通路）而上半身分离时，甲虽可经膝盖接触点沿乙全身前景绕行至乙头顶边缘，但沿途累积的几何距离、衣色跳变（`10.0 × ΔRGB`）与肤衣边界代价（`2.5 × ΔS`）令 `vd` 远超乙的本地测地距离 `gd`。系统仅允许在有界连续裕度（`vd < gd + 120.0` 且 `vd < 1.8·gd + 40.0`）内重分配归属，彻底封死跨下肢接触向上偷取邻座头发的通路。
- **单侧 1 格无缝交叠与面部外围门控**：仅在两人真实接触的前景分界线上，向对侧覆盖度完备（`>= 0.85 × U`）的一方施加 1 格（代理图约 `~3 px`）单侧交叠权重，确保 `所有人`、`一键主体` 与 `背景 (AI)` 拼接处零凹陷；同时以双线性采样权重 $w_s(x,y)$ 门控 `FaceParser` 外围 `Hair / Hat / Cloth / Neck`，实现贴脸合照发丝分明而五官内部无损。

| 测地求解器关键常量 (`instance_partition.rs`) | 设定值 | 物理含义与防串色职责 |
|---|---|---|
| `GRID_MAX_EDGE` | `512 px` | 测地流形工作栅格长边上限，兼顾毫秒级并行 Dijkstra 吞吐与约 `~3 px` 边界定位精度 |
| `BG_FOREGROUND_THRESHOLD` / `BG_BARRIER_COST` | `0.20` / `2500.0` | 联合前景低于 `0.20` 视为背景间隙（含对角夹断 `diag_pinch`），施加 `+2500` 单步势垒阻断隔空跳跃 |
| `RGB_EDGE_WEIGHT` / `SKIN_CLOTH_WEIGHT` | `10.0` / `2.5` | 惩罚跨衣物颜色突变与裸肤—织物跳变，使归属分界线自动吸附至真实衣领、肩线与裙摆边缘 |
| `OWN_SEED_COV_MIN` / `OWN_BONE_COV_MIN` | `0.50` / `0.35` | 骨架落种与骨骼连线光栅化必须位于该槽位自身主裁片预测的前景内部，过滤跨人漂移伪关键点 |
| `FACE_SEED_THRESHOLD` / `FACE_EXCLUDE_THRESHOLD` | `160` / `140` | 面部核心种子独占门槛与异体骨骼排斥禁区（叠加 `1.08×` 人脸框与内缩 10% `torso_cores` 保护） |
| `VALID_REASSIGN_MARGIN` | `120.0` | 非发射槽位让渡给最近有效发射槽位的最大连续测地裕度，封死经双膝接触爬升全身偷取头肩发丝 |

---

## 5. 发丝精抠、场景宠物分割与布尔局部调色蒙版

### 5.1 边缘瓦片精抠、12 类环境宠物与通用主体/天空（`rust/pm-sdk/src/masks/ai_local.rs`）

- **纯内外块 `0 ms` 跳过的 `MattingRefiner`（`rust/pm-ai/src/matting_refine.rs`）**：以 `overlap = 32` 切分 `256×256` 瓦片，纯内部（`min_u8 > 245`）与纯外部（`max_u8 < 10`）瓦片零推理直接跳过，仅将含过渡边缘的活跃瓦片打包推理并用 $C^1$ 升余弦窗无缝融合；长边 `> 2048 px` 时自动执行 `1536 px` 粗纠偏 + 原生分辨率精修两阶段管线。
- **12 类场景宠物与全题材通用蒙版**：`scene_pet_seg.onnx` 覆盖天空、植被、建筑、水体、地面、道路、室内墙面、车辆、美食桌面、猫、狗等 12 类目标（猫狗自动串联 `MattingRefiner` 精抠绒毛胡须）。`一键主体`在有人像时输出精修全体人物掩码，无人像时融合 `Depth Anything V2` 近景深度、边缘色差与中心显著度自动生成正负点/框驱动缓存嵌入的 **`SAM 2`**（`AI 智能点选` 共享同一嵌入缓存支持毫秒级点框交互）；`天空 (AI)` 融合深度无穷远平面、顶部 15% 连通泛洪（保留上半幅树冠枝叶间 `prob >= 0.70` 漏光天际）、人物扣除与两级 RGB 引导滤波（`r=12 → r=4`）。

### 5.2 稀疏 `ROI1` 语义库、32 槽布尔组合、动态同步与 GPU `LocalProGrading`

1. **`4×17` 稠密页与 `ROI1` 稀疏编码（`rust/pm-render-contract/src/semantics.rs`、`bank.rs`）**：每槽固定 **17 通道 `LocalToneSemantic`** 与局部包围盒 **20 通道 `FineSemantic`**（单图总预算上限 `512 MiB`）。`1..=4` 人采用 `68 B/px` 稠密交错页；`5..=50` 人自动切换为 `ROI1` 稀疏目录（标记 `SPARSE_CHANNELS = 69`，以奇数总字节长度 `end | 1` 与稠密页严格自区分）：

```text
[1..=4 人 稠密交错页 (68 B/px)]
  Pixel 0: [Slot0(17B) | Slot1(17B) | Slot2(17B) | Slot3(17B)]  ...  Pixel (W*H-1)  (全局背景位于 byte 11)

[5..=50 人 ROI1 稀疏目录容器 (奇数总字节长度 end | 1)]
  Header (16B):   magic = "ROI1" | slot_count (u32) | width (u32) | height (u32)
  Directory:      slot_count × 20B [x0, y0, x1, y1, abs_byte_offset]
  Background:     W × H bytes (1 - max_s Person_s)
  Owner Payloads: Slot 0 [(x1-x0)×(y1-y0)×17B] | Slot 1 [...] | ... | Trailing 1B Pad (若偶数长)

[自定义 AI 软栅格 GPU 存储缓冲 (pack_custom_raster_planes, 最高 64 平面, 4B 对齐)]
  Header:         [plane_count (u32), 0 (u32)] + plane_count × 16B [plane_id, w, h, byte_offset]
  Alpha Payload:  Plane 0 (w×h u8 + pad4) | Plane 1 (w×h u8 + pad4) | ... (供 aux_custom_mask.wgsl 采样)
```

| 语义缓冲体系 | 通道数与寻址编码 | 具体语义通道定义 |
|---|---|---|
| **`LocalToneSemantic`** | 每槽 `17` 通道（线缆目标 ID：`1=所有人`、`2=背景`、`3..=6=人物 1..4`、`7..=38=自定义 0..31`） | `0:WholePerson`、`1:Clothes`、`2:AllSkin`、`3:FaceSkin`、`4:BodySkin`、`5:Hair`、`6:Brows`、`7:Eyes`、`8:Lips`、`9:Teeth`、`10:Mouth`、`11:Background`、`12:AllFace`、`13:NeckSkin`、`14:OralCavity`、`15:EyeWhite`、`16:Iris` |
| **`FineSemantic`** | 每槽 `20` 通道（`FineMasks` 局部包围盒行主序交错） | 左/右侧 `Foot`、`Hand`、`LowArm`、`LowLeg`、`Shoe`、`Sock`、`UpArm`、`UpLeg`（`0..15`），以及 `16:Torso`、`17:EyeGlasses`、`18:UpperCloth`、`19:LowerCloth`（供祛眼镜反光、手部遮脸排除与上下装独立精修调用） |
2. **32 槽布尔加减交与逆液化投影（`rust/pm-render-contract/src/custom_mask.rs`、`rust/pm-sdk/src/custom_mask_overlay.rs`）**：`CustomMaskDocument` 支持 32 个自定义蒙版槽位（按最高激活槽位以 4 通道步进分配纹理），每槽支持最多 1024 个组件按序执行 **`Add`（$\max(a,b)$）、`Subtract`（$a(1-b)$）与 `Intersect`（$a \cdot b$）**，将 AI 人物语义（`Semantic`）、64 平面自描述缓冲池（`pack_custom_raster_planes`）中的 AI 软栅格（`Raster`）与画笔（`Brush`）、线性渐变（`Linear`）、径向/旋转椭圆渐变（`Radial` / `RotatedRadial`）、线性明度范围（`LuminanceRange`）及 D65 线性 sRGB 色彩范围（`ColorRange`）任意布尔组合。`MaskProjection` 在裁剪旋转、Lensfun 光学矫正及手动液化位移场下通过 `16 + 48` 步阻尼不动点迭代求逆，保证画布交互与源图坐标严格对齐；同时一键导出面部、五官、全身与背景四类 AI 液化冻结掩码。
3. **`Replace` / `Append` 动态重算同步与 `LocalProGrading`（`rust/pm-desktop/src/masks/pro_grading.rs`）**：跨图批量同步时，`extract_syncable_base` 自动识别 `semantic_intact` 状态并剥离单图绑定的手绘笔刷，支持 **`Replace`（覆盖）** 与 **`Append`（追加至空闲槽位）** 两种模式，由 `recompute_synced_custom_masks` 按 `RasterMaskOrigin` 在每张目标照片上原地动态重算语义栅格。激活蒙版在 GPU 侧直接驱动 **`LocalProGradingPass`**：单蒙版支持最多 **4 组 Oklab LCh 局部点颜色**（色相/饱和度/明度偏移、均匀度与四维容差）、**局部 `.cube` / HaldCLUT 3D LUT 四面体插值**、**局部防光晕锐化、明度/色彩降噪、去摩尔纹**及 6 种图层混合模式。

---

## 6. 核心架构设计权衡

| 架构决策点 | PixelMaster Studio 选择的方案 | 备选方案及放弃原因 | 核心工程收益 |
|---|---|---|---|
| **多人实例归属切分** | 语义 `body_parser` + **`512 px` 多源测地距离场（Geodesic Chamfer）** + 三级净化种子 | 重型端到端实例分割网（如 Mask2Former）或欧氏边界框中心切分 | 重型实例网 CPU 耗时超秒级且边缘粗糙；欧氏切分必导致合照发梢/裙摆串色。`512 px` 测地传播仅耗数毫秒即可贴合色彩与前景流形精准分界，阻断隔空与跨膝偷发丝。 |
| **概率激活与标定位置** | 面部 `22 softmax + 4 sigmoid` 双头解耦；全身逆投影回源坐标后再执行正斜率 **Platt 校准** | 全通道单一 `softmax`/`argmax` 或在模型低分网格预烘焙 `sigmoid` | 保护睫毛/胡须不被皮肤概率淹没；先对连续 logit 双线性插值再做 Platt 标定，消除上采样阶梯伪影并严格保障层序包含不变量。 |
| **远景与大礼服分辨率自适应** | 单人全图直出 + **`< 35%` 远景自动局部重解析** + **四边越界按需外扩连通生长** | 一律固定全图推理，或无条件以 `2048×2048` 超高分运行分割网 | 兼顾常规人像 `171 ms` 极速响应与远景小人物 3–5 倍细节增益，按需补齐拖尾婚纱与凤冠且绝不误吸旁人衣物。 |
| **多人语义内存与 GPU 布局** | `1..=4` 人 `4×17` 稠密交错页 + `5..=50` 人 **`ROI1` 稀疏包围盒目录** + 单次 `u8` 量化 | 为所有人物常驻全分辨率多通道 `f32` 张量 | 1–4 人合照 GPU 单次采样即可获取全部 17 语义，多人团体照内存随局部 ROI 面积线性收敛（硬上限 `512 MiB`）。 |
| **局部蒙版跨图批量同步** | `RasterMaskOrigin` 语义溯源标签 + 剥离手绘笔刷后 `Replace`/`Append` **逐图动态重算** | 直接将源照片的光栅 Alpha 像素掩码缩放拷贝至目标图 | 批量同步“压暗天空 + 提亮肤色 + 绿植调色”预设时，每张目标照片按自身构图动态重算严丝合缝的语义蒙版，零错位残影。 |

---

## 7. 兄弟章节导航

- [GPU 场景线性渲染管线与受限显存分块导出](gpu-rendering-and-export.md)：深入 `4×17` 语义库、32 槽自定义蒙版与 `LocalProGradingPass` 在 `wgpu` S0–S7 线性计算图及分块导出中的执行机制。
- [AI 人像精修引擎、频域保护与神经美妆管线](portrait-retouch-engine.md)：深入 26 通道亚器官面部掩码、项链/彩妆保护区与 `RoleBeautyPolicy` 驱动的像素级精修与立体美妆算法。
- [解剖几何塑形、神经轮廓流与实时网格液化](geometric-sculpting-and-liquify.md)：深入 194 点全头颅关键点、17 点人体骨架及 AI 语义冻结蒙版约束下的防折叠几何形变管线。
- [PixelMaster Studio 原生 Rust 总体架构设计](architecture.md) · [模型训练算法、架构与工程方法论](model-training.md)
