# 57 阶段本地 AI 人像精修 DAG、双网协同管线与高低频肤质保护引擎

商业人像精修在面对 45MP–100MP 全画幅 RAW 原片与多人合影时，长期受困于三组核心工程矛盾：
一是**数十项局部修图神经网络串联引发的推理延迟与显存峰值爆炸**；
二是**传统磨皮去瑕对原生毛孔高频肌理、肤色色相及既有彩妆层次的破坏**；
三是**单一端到端网络在复杂结构部位（衣物大折痕与织物印花、多层眼皮褶皱、镜片镀膜反光与深色瞳孔、疲态眼袋与笑眼卧蚕、大偏航角下颌线）上的频段耦合失真**。

PixelMaster Studio 在 `rust/pm-sdk/src/retouch/`、`rust/pm-ai/src/` 与 `rust/pm-gpu-engine/src/shaders/` 中构建了全本地、零云端依赖的声明式 AI 人像精修与程序化美妆引擎，在消费级硬件上同时达成影楼级像素保真与微秒级滑杆响应。

> [!IMPORTANT]
> **核心技术壁垒速览**
> 1. **按需剪枝的 57 阶段 `DomainMask` 精修 DAG**：以 6 位语义像素域掩码与 7 区 `WarpZoneMask` 解剖形变足迹精确刻画阶段依赖；零强度节点 `O(1)` 恒等短路，互不交叠的像素域自动合并波次调度，局部五官微调绝不触发无关皮肤或发丝模型重推。
> 2. **两级缓存边界与微秒级滑杆混合**：`StageCacheBoundary` 将几何语义准备态与有序上游像素态严格分离，仅缓存满强度（`degree = 100`）端点残差；拖动强度或子滑杆全程**零 ONNX Runtime 推理**，由 `retouch_composite.wgsl` 单次 GPU 提交完成 11 种混合策略与 L3 线性光调色传递。
> 3. **4 人合影批调度与 `PersonRole` 分角色自适应精修**：结合 `person_role.onnx`（女/男/童/长辈）将 57 个阶段映射至 8 大功能类别乘子，对最多 4 个人物槽位实施 `B <= 4` 同尺寸 ROI 批推理与合成期分角色调制，实现儿童零磨皮零瘦脸保护、男士哑光去油零妆感及长辈自然留纹。
> 4. **毛孔级肌理保留的 `768²` 双中性灰与多头祛瑕**：6 通道多头解耦祛斑祛痘支持痘印、色斑与原生高频毛孔三路独立合成；`768²` 平光/立体双中性灰磨皮配合 GPU 5 层定点 YCC 定向水润金字塔，在匀净肤质的同时实现零色偏骨相塑光。
> 5. **五组高难部位双阶段 / 多视角协同神经网络与 S6 程序化美妆**：通过“折痕引导 + 纹理修复”“原褶抹除 + 曲线生成”“5 维佩戴门控 + 炫光剥离”“眼袋双头修复 + 卧蚕概率保护”与“欧拉偏航角三路下颌线 + 颈颌双网”攻克结构与微纹理解耦难题；在 `FaceDeoil` 锚点单次回滚原生彩妆后，衔接 `s6_*.wgsl` 实时渲染 72 三角形虹膜网格眼神光与姿态贴合彩妆。

<p align="center">
  <img src="assets/ch05-retouch-57stage-dag.svg" alt="57 阶段 6 组 DomainMask 精修 DAG、两级缓存边界与 S3/S6 光学美妆架构" width="960" />
  <br />
  <sub><i>图 5.1：57 阶段 6 组 DomainMask 精修 DAG、两级缓存边界（0 ms ORT 滑杆混合）、单锚点妆容回滚与 S3/S6 WGSL 渲染总览</i></sub>
</p>

---

## 1. 需求反推的 57 阶段精修 DAG、两级缓存与多人角色路由

### 1.1 拓扑域隔离、六大解剖执行组与 57 阶段完整拓扑契约

[阶段定义](../../rust/pm-sdk/src/retouch/registry.rs)保留 57 个稳定的 `StageId`。编号用于索引和兼容旧数据，表中的 `#` 表示执行位置。[登记表](../../rust/pm-sdk/src/retouch/registry/catalog.rs) 按编号保存 `STAGE_SPECS`，[依赖关系](../../rust/pm-sdk/src/retouch/registry/dependencies.rs) 按 `EXEC_ORDER_IDS` 给出执行顺序。编译时检查编号连续、表项对齐，每个阶段在序列中恰好出现一次。

`DomainMask` 覆盖面部皮肤、身体皮肤、眼睛、牙齿、头发和服装。额外的 `FACE_TONE_REFERENCE` 表示身体肤色统一会读取脸部参考色。相交的阶段默认按顺序读取上游结果。八个去皱区域、祛红血丝与眼白、碎发与发丝分别有共享输入约定。[调度器](../../rust/pm-sdk/src/execution/plan.rs) 只为当前启用且与视口相关的阶段建立依赖图。不同执行波次描述依赖关系，具体的并发和批量大小取决于算子和设备。

```mermaid
flowchart LR
    subgraph PrepStage["第一级准备边界 GeometryAndSemantics"]
        L1["L1 几何基准帧 + 194/142 关键点 + 4 人语义槽位"] --> Align["11 份 SHA-256 锁定模板 Umeyama 配准"]
        Align --> Mask["7 区 WarpZoneMask 隔离 + 18 路原生 HD ROI 取样"]
    end

    subgraph ExecStage["第二级像素边界 OrderedUpstreamPixels"]
        Pool["进程共享 RetouchModelPool (SHA-256 / 显存租约)"] --> Wave["57 阶段 DomainMask 波次级联 (B<=4 批推理)"]
        Mask --> Wave
        Wave --> Endpoint["满强度 (degree=100) 端点残差缓存 (剥离自身强度)"]
    end

    subgraph GpuStage["单次提交 GPU 合成管线 retouch_composite.wgsl"]
        Endpoint --> Patch["composite_patch 11 模式混合 + PersonRole 乘子"]
        Patch --> Makeup["#46 FaceDeoil 锚点单次 L1 原生彩妆回滚"]
        Makeup --> Tex["keep_texture 自适应步长毛孔回注 + transfer_l3"]
    end
```

57 个精修阶段在 `EXEC_ORDER_IDS` 中按人像空间遮挡、频段尺度与妆容回滚时序划分为六大有序功能组，其完整拓扑契约如下表所示：

| 执行序与功能组 | 组内完整有序 `StageId` 清单（共 57 阶段） | `DomainMask` 域位 | 缓存边界与合成路径 | ROI 分辨率与 `native_hd_roi` 策略 | 零掩码直通与解剖保护不变量 |
|---|---|---|---|---|---|
| **G1 `[0..12]`**<br>全身衣物、颈颌轮廓与发丝组（12） | `#0 ClothesWrinkle` → `#1 ArmpitFold` → `#2 DoubleChin` → `#3 JawlineEnhance` → `#4 DoubleChinShadow` → `#5 HairColPos` → `#6 HairColNeg` → `#7 HairGray` → `#8 HairFlyaway` → `#9 HairStrand` → `#10 HairSmooth` → `#11 HairGloss` | `CLOTHES`、`BODY_SKIN`、`FACE_SKIN \| BODY_SKIN`、`HAIR` | 准备态缓存 ROI/配准；`#0/#2/#3/#4/#10` 显式 `disable_gpu512()` 走原生字节域，其余驻留 `Gpu512` 图集 | `#8 HairFlyaway`、`#9 HairStrand` 启用 `native_hd_roi`（`512²` 原生 L1 高清裁片 + 预热优先级 `0/1`）；`#10` 串联 `448²→384²`；`#2/#4` 为 `576×384` | `mask == 0` 逐比特直通；衣物去褶跨槽位否决脸/发/皮；`HairStrandRefiner` `2..4 px` 腐蚀保护 `>= 9 px` 实心刘海；`FuruRefiner` 约束副乳过渡 |
| **G2 `[12..20]`**<br>脸体肤色统一与深层祛瑕组（8） | `#12 FaceSkinUnify` → `#13 BodySkinUnify` → `#14 HairPart` → `#15 NeckWrinkles` → `#16 StretchMarks` → `#17 FaceBlemish` → `#18 FaceMole` → `#19 TattooRemove` | `FACE_SKIN`、`BODY_SKIN`、`HAIR` | `#19 TattooRemove` 声明 `disable_gpu512()`；`#15 NeckWrinkles` 以 `StageData::JwV6` 走原生字节合成；`#13` 支持 `allow_gpu_fallback` | `#17 FaceBlemish`（`512²` 6ch）与 `#18 FaceMole`（`768²`）启用 `native_hd_roi`；`#15` 旋正 `1536×1280` 颈部画布（`768×640` 粗网 + 稀疏 `128²` 细网） | 磨皮前先剥离离散色斑、深痣与纹身；`#17` 滚转睫毛椭圆护栏防误擦下睫毛；`#18` 软椭圆硬排除鼻孔/鼻中隔/眼核/唇内暗腔 |
| **G3 `[20..26]`**<br>手足与躯干肤质组（6） | `#20 HandVeins` → `#21 HandNeutral` → `#22 BodyBlemish` → `#23 BodyBlemishDeep` → `#24 BodyNeutralGray` → `#25 FootVeins` | `BODY_SKIN` | `#25 FootVeins` 显式 `disable_gpu512()` 走原生分辨率门控；`#20..24` 驻留 `Gpu512`（`#24` 走 `MODE_BODY_NEUTRAL_GRAY_SAT`） | `#20 HandVeins`、`#21 HandNeutral`、`#22 BodyBlemish`、`#25 FootVeins` 共 4 阶段启用 `native_hd_roi`（`512²`）；`#24` 为 `768²` 双头网 | 手部中性灰排在身体中性灰前以消除腕部接缝；`#24` 单次软掩码条件化仅在 `mask <= 0` 硬门控；`#25` 原生级排除鞋履与跨人归属 |
| **G4 `[26..40]`**<br>面部八分区去皱、眼周与胡须组（14） | `#26 CrowFeet` → `#27 ForeheadWrinkles` → `#28 FrownWrinkles` → `#29 NasalWrinkles` → `#30 CheekWrinkles` → `#31 PerioralWrinkles` → `#32 NasolabialFolds` → `#33 MarionetteLines` → `#34 EyeDarkCircles` → `#35 EyeBag` → `#36 EyeAegyosalRemove` → `#37 EyelidTape` → `#38 BeardStubble` → `#39 BeardShadow` | `FACE_SKIN`、`FACE_SKIN \| EYE`（`#37`） | `#26..33` 共用 4 槽位 `SharedFaceRun`（单次推理，8 路分区零重推）；原生 `Wrinkles323`/`Hyq`/`Qyd` 走字节域精确投影；`#34` 支持 `allow_gpu_fallback` | `#34 EyeDarkCircles` 与 `#35 EyeBag` 启用 `native_hd_roi`（`384` ROI / `1536²` 与 `1024²` LM194 配准）；8 去皱共享 `1536²→1024²` 配准画布 | `t126` 双侧鼻孔打孔防暗腔坍塌；嘴周纹硬排除红唇与口腔；`#35` 融合 `eye_aegyosal_seg`（`r=25` 平滑）保护卧蚕；`#38/#39` 支持 `MODE_QHQ_PROTECT` 保胡须 |
| **G5 `[40..47]`**<br>面部质感、双中性灰与去油光组（7） | `#40 FaceTexturedSmooth` → `#41 FaceNeutralGrayFlat` → `#42 FaceNeutralGrayStereo` → `#43 FaceFeatureLighting` → `#44 FaceContourLighting` → `#45 Plump` → `#46 FaceDeoil` **（★ 妆容回滚锚点）** | `FACE_SKIN` | `#40/#41/#42` 声明 `disable_gpu512()` 并在 `127` 中性字节域重放；`#41/#42/#46` 支持 `allow_gpu_fallback`；**`#46` 完成后插入唯一一次 `MAKEUP_PROTECT_ANCHOR` 回滚** | `#46 FaceDeoil` 启用 `native_hd_roi`（142 点 `512×640` / 大脸 `1024×1280` 超采样）；`#40` 为 `288×384 ⊂ 320×384`；`#41/#42` 为 `768²` | `#40..42` 严格限定纯 `FaceSkin`（硬排除 `NeckSkin` 与五官）；双中性灰执行 BT.601 保色相正交分解与直流归零；锚点一次性无损恢复眼影与腮红 |
| **G6 `[47..57]`**<br>后置美眼美唇与齿镜锁骨豁免组（10） | `#47 EyelidEnhance` → `#48 EyeRedness` → `#49 EyeWhiten` → `#50 LipWrinkles` → `#51 MakeupRemoval` → `#52 TeethRepair` → `#53 TeethBlemish` → `#54 TeethEdge` → `#55 GlassesGlare` → `#56 ClavicleEnhance` | `EYE`、`FACE_SKIN`（`#50`）、`FACE_SKIN \| EYE`（`#51/#55`）、`TEETH`、`BODY_SKIN`（`#56`） | 置于妆容回滚锚点之后免遭擦除；`#47/#55` 显式 `disable_gpu512()`，连同原生 `CwV6`/`Teeth` 走原生字节域；`#49` 支持 `allow_gpu_fallback` | `#47..50` 及 `#52..54` 共 **7 阶段**启用 `native_hd_roi`（眼部 `256²`、唇齿 `512` / 64 倍数动态横带）；`#55` 为 `256²` 门控 + `768×384` 眼带 | `#47` 巩膜/虹膜/眉毛硬归零；牙齿三网双端校验 `Teeth + OralCavity >= 0.5` 防染唇；`#55` 裸脸/墨镜短路 + 暗瞳 `< 0.22` 禁变暗；`#56` 胸颈裸肤 `< 2%` 自动跳过 |

`rust/pm-sdk/src/retouch/render/stage_executor/mod.rs` 在执行器内划定严格的两级缓存边界（`StageCacheBoundary`）：

- **第一级准备态边界（`GeometryAndSemantics`）**：仅绑定源图几何与 `PhotoAnalysis` 版本，缓存各人物槽位 ROI 坐标、语义支持域与基于 142/194 关键点的二维闭合 Umeyama 相似变换矩阵。变换目标由 `scripts/fetch-release-models.py`（`COMPANION_PINS`）锁定字节长度与 SHA-256 的 **11 份配准模板**（10 份位于 `models/retouch/`，1 份轮廓流模板位于 `models/custom/`）驱动：
  - **9 份 194 点二进制模板（`194 × 8 = 1552 B`）**：`face_neutral_gray.template.bin`（`768²`）、`face_wrinkles.template.bin`（`1536²`）、`eye_dark_circles.template.bin`（`1536²`）、`eyelid_gen.template.bin`（`1024²`）、`eye_bag.template.bin`（`1024²`）、`lip_wrinkles.template.bin`（`1152×1536`）、`jawline_enhance.template.bin`（`1536²`）、`double_chin.template.bin`（`1536²`）及 `models/custom/face_fluency_flow.template.bin`（`512²`）；
  - **2 份 142 点专有模板**：`face_deoil.template.bin`（`142 × 8 = 1136 B`，`1024×1280` 宽×高规范网格）与 `face_textured_smooth.template.json`（`9000 B`，`288×384` 有效区居中左右各补 16 列零边嵌入 `[1,4,384,320]` 张量）。
  - **形变范围与原尺寸取样**。每个阶段记录画幅、眼、鼻、嘴、下颌脸颊、身体和头发七种几何影响。缓存复用同时考虑目标区域和保护区的形变。18 个阶段登记了 `supports_native_hd_roi`。预览比源图小时，对于小于模型输入的裁片，可从原尺寸基准帧取样，保留细小瑕疵和发丝。
- **第二级像素依赖（`OrderedUpstreamPixels`）**。可复用的模型输出与本阶段合成强度分开存放。连续编辑时，[输入准备](../../rust/pm-sdk/src/retouch/render/stage_executor/input.rs)按顺序合成所需的上游像素。大图按 [`stage_input_ordered`](../../rust/pm-sdk/src/retouch/stages/tiled.rs) 逐行处理。共享或持久化缓存还要校验实际模型、伴随模板和活跃上游生产者，避免模型更新后使用旧结果。交互近似只供拖动时显示。

### 1.2 “功能滑杆 ≠ 权重文件 ≠ ORT 会话 ≠ 推理节点”的四层解耦

为避免 UI 控件数量膨胀导致显存失控，精修子系统在控制层、资产层、会话层与调度层实现四重正交解耦：

| 解耦层级 | 核心载体 | 架构映射关系与运行时收益 |
|---|---|---|
| **功能滑杆层** | `AdjustParams` / `SparseSubParams` | 多滑杆扇入同一推理产物（痘印/色斑/肌理三滑杆共用 `face_blemish`；8 去皱滑杆与左右法令纹共用单次 `face_wrinkles` 推理；五官/轮廓立体滑杆共用 `Stereo768`）；双向发色滑杆按符号单侧激活 `HairColPos` 或 `HairColNeg`，零值双侧零开销 |
| **权重资产层** | `RETOUCH_COMPANIONS` / `REPORTLESS_RETOUCH` | 单一功能可编排多张协同 `.onnx` 与模板（13 组伴生映射 + 7 项 `ACTIVE_RETOUCH_CUSTOM`）；6 类原生 1:1 预设（共 9 张模型权重）列入 `REPORTLESS_RETOUCH`，由 `COMPANION_PINS` 直接校验字节大小与 SHA-256，免除历史 `.onnx.export.json` 侧车文件 |
| **ORT 会话层** | `RetouchModelPool`（`model_pool.rs`） | 进程级单例池按 `(preset, graph_sha256, ext_sha256, provider, device_uuid, tiling)` 复用会话；`ForegroundLease` 原子递增代数，前台交互瞬间抢占后台 `pm-retouch-prewarm` 预热线程并联动 `GlobalGpuBudgetCoordinator` 回收显存 |
| **推理调度层** | `prepare_masked_batch` / `role_routing.rs` | 跨最多 4 人物槽位或双侧对称器官合并同尺寸 ROI 为 `B <= 4` 批张量推理（CUDA OOM 时同卡自动降级 `B = 1` 逐项执行，严禁静默退化 CPU）；`RoleBeautyPolicy` 在合成期按角色动态缩放各人物槽位强度 |

### 1.3 `PersonRole` 分角色自适应精修路由与 4 人合影批调度

在家庭合照、婚礼合影与商业群像中，对不同性别与年龄段人物施加同质化磨皮或轮廓重塑会造成严重的审美失真（如儿童失去婴儿肥与原生细腻毛孔、男士出现脂粉感或过度瘦脸、长辈特征皱纹被抹成塑胶脸）。`rust/pm-ai/src/person_role.rs` 与 `rust/pm-sdk/src/retouch/role_routing.rs` 构建了与缓存体系深度解耦的分角色自适应路由机制：

- **轻量化头肩角色与连续年龄分类（`person_role.onnx`）**：作为 `body_parser.onnx` 的固定伴生模型（`3,328,315 B`，约 `3.17 MiB`），`crop_face_role_nchw` 将 SCRFD 人脸框外扩 `1.65 × max(bw, bh)` 并下移 `+0.06 × base` 纳入发型、下颌、颈部与上肩上下文，双线性采样为 `face_rgb [1,3,128,128]`（FP32 `[0, 1]`），单次 CPU 推理（约 `0.8 ms/人`）输出 4 类角色概率 `role_logits [1,4]`（`Female` 女士 / `Male` 男士 / `Child` 儿童 / `Elder` 长辈）及归一化年龄 `age_norm [1,1]`（映射为 `1..99` 岁）。预测结果按人脸几何指纹 `faces_geometry_key` 存入进程级旁路表，兼容磁盘历史分析缓存且支持手动覆盖 `face_role_overrides: [u8; 16]` 与角色筛选标签页 `RoleTargetFilter`（`All` / `Only(Role)`）。
- **57 阶段 8 类别分角色调制矩阵（`RoleBeautyProfile`）**：`stage_category` 将全部 57 个 `StageId` 完备划分为 8 个语义美颜类别，开启智能角色保护（`role_beauty_enabled`）时按以下乘子自动调制每人各阶段有效强度：

| 美颜功能类别（`RoleBeautyCategory`） | 覆盖阶段数与代表 `StageId`（合计 57 阶段） | 女士 `FEMALE` | 男士 `MALE` | 儿童 `CHILD` | 长辈 `ELDER` | 分角色人像美学与解剖保护意图 |
|---|---|---|---|---|---|---|
| `SkinSmooth`（肤质磨皮与匀色） | **7**：`FaceTexturedSmooth`、`FaceNeutralGray{Flat,Stereo}`、`{Face,Body}SkinUnify`、`{Body,Hand}Neutral` | `1.00×` | `0.45×` | **`0.00×`** | `0.25×` | **儿童 `0.00×` 绝对保留原生毛孔与绒毛质感**；男士保留粗犷肤理；长辈轻度匀净忌假面感 |
| `Blemish`（表皮与躯干祛瑕） | **8**：`FaceBlemish`、`FaceMole`、`BodyBlemish{,Deep}`、`StretchMarks`、`{Hand,Foot}Veins`、`TattooRemove` | `1.00×` | `0.85×` | `0.25×` | `0.45×` | 男士高比例清理痘印；儿童仅微幅淡化偶发抓痕蚊虫印；长辈保留岁月质感不强擦老年斑 |
| `Wrinkles`（面颈唇去皱与双下巴） | **12**：8 面部去皱分区、`LipWrinkles`、`NeckWrinkles`、`DoubleChin{,Shadow}` | `1.00×` | `0.55×` | **`0.00×`** | `0.35×` | 儿童零去皱防破坏笑肌卧蚕凹陷；男士与长辈按 `0.55×` / `0.35×` 柔和减浅沟壑、保留神态骨相 |
| `EyeCare`（眼周焕亮与护眼） | **6**：`EyeRedness`、`EyeDarkCircles`、`EyeBag`、`EyeAegyosalRemove`、`EyeWhiten`、`EyelidTape` | `1.00×` | `0.75×` | `0.20×` | `0.40×` | 适度改善男士与长辈熬夜疲态，避免长辈眼袋被 `100%` 抹平导致下睑悬浮失真 |
| `Deoil`（面部高光去油） | **1**：`FaceDeoil` | `1.00×` | **`1.00×`** | `0.30×` | `0.70×` | **男士保持 `1.00×` 满幅去油**，精准压制 T 区与额头油光，塑造干净哑光肤感 |
| `Reshape`（颌骨腋窝锁骨轮廓） | **3**：`JawlineEnhance`、`ArmpitFold`、`ClavicleEnhance`（并同步约束 L1 瘦脸大眼形变） | `1.00×` | `0.25×` | **`0.00×`** | `0.15×` | **儿童 `0.00×` 严禁削改面部婴儿肥与颌骨比例**；男士/长辈仅微幅收紧轮廓线 |
| `Makeup`（立体光影与妆感） | **5**：`Face{Feature,Contour}Lighting`、`Plump`、`EyelidEnhance`、`MakeupRemoval`（及 S6 彩妆） | `1.00×` | **`0.00×`** | **`0.00×`** | `0.20×` | **男士与儿童强制关闭腮红唇彩、双眼皮生成与膨润高光**，彻底杜绝合影串妆 |
| `HairAndClothes`（发丝齿镜与服装） | **15**：8 发丝阶段、`Beard{Stubble,Shadow}`、`Teeth{Repair,Blemish,Edge}`、`ClothesWrinkle`、`GlassesGlare` | `1.00×` | `1.00×` | `1.00×` | `1.00×` | 碎发清理、服装平褶、镜片去反光与牙齿整洁属全年龄通用仪容整饰，四类角色均满幅生效 |

- **4 人槽位批推理、缓存复用与器官零串扰**：在最多 4 个主体人物槽位（`PM_PERSON_SLOTS = 4`）同时在线的合影中，当某角色在当前阶段乘子 `role_scale <= 1e-4`（如儿童在 `SkinSmooth`/`Wrinkles` 阶段或未被 `RoleTargetFilter` 选中的人物）时，准备器直接跳过该槽位 ROI 提取以节省算力；对其余活跃槽位，通用 `512²`/`768²` 阶段通过 `prepare_masked_batch` 合并为单次 `B <= 4` GPU 批推理并缓存**未缩放满强度残差**，而在 `gpu_compose/execute.rs` 的 `plan_gpu512_stage`（以及 `SkinDbStage`、`Qyd`、`QygV21`、`Jawline` 等原生阶段 `apply`）中按槽位即时乘算 `eff_degree = degree * role_scale`（同步缩放 `sxb_master`、`flw_left/right`、`sypt_left/right` 子滑杆）。同时，每个槽位构建皮肤支持域时都会遍历全部 `0..slot_count()` 人物的 `Eyes / Brows / Lips / Teeth / Hair / Clothes` 语义掩码执行**跨槽位一票否决**，结合 FNV-1a 64 位策略摘要 `role_policy_key`，确保切换角色过滤标签或手动改判人物角色时**零 ORT 重推、零跨人边缘溢色**。

---

### 1.4 如何新增和维护一个精修阶段

先确认新的调节项由谁处理。只改变已有模型的混合比例时，沿用该阶段的输出和合成参数。需要独立推理或独立失效的功能才分配新的阶段编号。纯几何、局部调色和 GPU 叠加效果仍走各自的执行路径。

| 需要回答的问题 | 修改位置 | 核对要点 |
|---|---|---|
| 哪些滑杆会激活这个效果 | [参数与强度](../../rust/pm-sdk/src/retouch/params.rs) 和 [分析需求](../../rust/pm-sdk/src/session/analysis/requirements.rs) | 检查零档、负档、左右分侧、单人覆盖、首次编辑和直接导出。被动子参数不能单独启动主效果。 |
| 模型读取哪些像素 | [登记表](../../rust/pm-sdk/src/retouch/registry/catalog.rs) 和 [依赖关系](../../rust/pm-sdk/src/retouch/registry/dependencies.rs) | 在编号末尾追加新 ID，单独确定执行位置。声明像素域、区域尺寸、重叠归一化、原图方向、高清裁片和保护范围。共享输入的阶段要核对停止位置。 |
| 需要哪些模型、模板和设备 | [请求策略](../../rust/pm-sdk/src/retouch/request.rs)、[执行器](../../rust/pm-sdk/src/retouch/render/stage_executor/process.rs) 和 [模型标识](../../rust/pm-sdk/src/cache_hub.rs) | 让预热与实际推理按同一模型合同选路。普通裁片检测为空时可跳过加载，自行定位的专用算子仍需执行。主图、附加权重和模板都要参与缓存身份计算。 |
| 模型能看到和修改哪些位置 | [区域采样](../../rust/pm-sdk/src/retouch/features/rois/semantic_sample.rs)、[蒙版策略](../../rust/pm-sdk/src/retouch/features/mask_cache/modes.rs) 和 [遮挡保护](../../rust/pm-sdk/src/retouch/features/occlusion.rs) | 分别选择模型输入及最终回贴的保护方式。明确读取当前人物还是合并所有人物，区分标签不存在、空蒙版和不可用的分析。 |
| 成片如何合成 | [原生投影](../../rust/pm-sdk/src/retouch/render/native.rs)、[强度与条带](../../rust/pm-sdk/src/retouch/stages/projection.rs) 和 [GPU 混合](../../rust/pm-sdk/src/retouch/gpu_compose/blend_policy.rs) | 先应用强度，再投影到目标画布。只有每个活跃阶段都能直接投影时，才能跳过通用合成。混合配方、原尺寸局部与导出都要验证。 |

**坐标与保护区**。物理方向由 [`Orientation`](../../rust/pm-render-contract/src/orientation.rs) 表示。宽高参数始终使用画布尺寸。整数像素镜像用 `w - 1 - x`，半开矩形的边界用 `w - x`，位移向量只换轴和变号。输入 RGB、语义通道和保护蒙版一起转正，推理输出按相反方向回贴。模型专用仿射、插值和舍入留在算子中。

例如，手指贴脸时，瘦脸要保持下颌曲线连续，允许邻近手指随轮廓移动。去油光、肤色处理等像素编辑则要避免修改手指和镜框。验收时前者检查折角、反向折线和背景直线，后者检查目标区响应与保护区残差。两者使用各自的判定标准。

**缓存与复验**。同一配方至少比较冷启动、连续微调后和切图返回后的结果。去皱区域可以共享主干推理，但各自的原始裁片和保护范围必须和当前输入对应。模型或模板变化时，预览、局部、跨工作线程和磁盘缓存都要按依赖失效。被取消的处理不能作为完整结果复用。

通过[统一自动验收](automated-acceptance.md)选择对应产品组。保留独立标注、原始像素测量、效果图和差图。UI 可拖动、数值发生变化、画面符合要求、模型通过专项验收分别记录。

## 2. 像素级微瑕祛除与高低频肤质/水润光影引擎

### 2.1 多头解耦祛斑祛痘、紧致解剖护栏祛痣去油与统一 8 分区去皱

像素级微瑕修复依托全分辨率 `in_RGB` 浅层跳跃连接与掩码零区精确直通（`mask == 0` 处逐比特恒等），并在推理后叠加头部滚转感知的解剖硬护栏：

- **6 通道多头解耦祛斑祛痘（`face_blemish`）**：`rust/pm-ai/src/retouch_endpoint/inference.rs` 的 `prepare_multihead_6ch` 输入 `rgb_mask [1,4,512,512]`，单次推理输出 `[1,6,512,512]`（3 通道修复 RGB + 综合瑕疵 $b_m$、痘印 $a_m$、色斑 $f_m$ 三通道概率图）。在 `retouch_composite.wgsl` 的 `MODE_BLEMISH_MULTIHEAD` 中，按痘印强度 $a_{\text{val}}$、色斑强度 $f_{\text{val}}$ 与肌理回注强度 $t_{\text{val}}$ 动态解耦合成：

$$p_{\text{raw}} = \operatorname{clamp}\!\big(\max(a_m a_{\text{val}},\, f_m f_{\text{val}}) + \max(b_m - \max(a_m, f_m),\, 0)\cdot a_{\text{val}} f_{\text{val}},\, 0,\, 1\big)$$

  合成器对 $p_{\text{raw}}$ 施加 `0.12..0.26` 三次 `smoothstep` 死区门控消除平坦皮肤微噪，并以 `0.45 * t_val * alpha` 注入原生高频毛孔层 `high_freq_tex`；全局 `keep_texture` 核进一步按画布长边自适应缩放 `5×5` 采样步长 `max(round(max_dim / 2048), 1)`，确保 4K/45MP 导出与预览尺度的毛孔颗粒度 1:1 对齐。同时，`guards/anatomy.rs` 的 `rasterize_eyelash_rim_protection` 随眼轴滚转角构建上下睫毛保护椭圆，防止浓密下睫毛根部被误判为斑点，同时留出眼下泪痣编辑空间。
- **原生高清祛痣（`face_mole`）与自适应超采样去油光（`face_deoil`）**：
  - `face_mole` 启用 `768²` 原生高清 ROI，叠加 `rasterize_strict_mole_landmark_protection` 对两侧鼻孔、鼻中隔、鼻根、眼核及唇内施加紧致软椭圆排除，实现深色解剖暗腔零误擦与唇角痣/泪痣满幅消除；
  - `rust/pm-ai/src/qyg_v21.rs` 与 `features/qyg_v21.rs` 基于 142 点 `face_deoil.template.bin`（`1024×1280` 宽×高网格）配准至 `512×640` 宽×高（即 NCHW `rgb_skin [1,4,640,512]`；当人脸关键点跨度 `> 512 px` 时自动升采样至 `1024×1280` 宽×高投影再 `2×2` 均值下采样防混叠），直接预测有符号高光残差 `signed_residual [1,3,640,512]`，配合 `attenuate_qyg_v21_paint_gap_residual` 与 `DeoilSpecularGuardRefiner` 避免水光妆与鼻尖高光出现灰暗断层。
- **统一 8 分区面部去皱（`face_wrinkles`）**：`rust/pm-ai/src/wrinkles_323.rs` 与 `features/wrinkles_323.rs` 通过 194 点 Umeyama 变换将人脸映射至 `1536²` 规范空间，构造双侧鼻孔打孔的 `t126 [1,4,1024,1024]`（`[-1, 1]`），单次前向推理缓存至 4 槽位 LRU `SharedFaceRun`，同时产出全局皱纹门控 `t33 [1,1,1024,1024]`、9 通道区域概率平面 `t67 [1,9,1024,1024]` 与无皱 RGB `t427 [1,3,1024,1024]`：

| 分区阶段（`StageId`） | 内部选择器 | `t67` 概率平面与 194 点几何围栏 | `wrinkle_gain` 响应与分侧能力 |
|---|---|---|---|
| `ForeheadWrinkles`（抬头纹） | `select_ttw` | `c2 - c1`（眉心上方至发际线 `p[190]`，扣除眉间带，`21×21` 反射盒式羽化） | 线性增益（`linear = true`） |
| `FrownWrinkles`（川字纹） | `select_czw` | `c1`（双眉内侧 `p[2]..p[11]` 与印堂至鼻根 `p[193]..p[55]` 矩形平滑窗） | 线性增益（`linear = true`） |
| `CrowFeet`（鱼尾纹） | `select_yzw` | `max(c5 - dilate31(c4), c7)`（眼尾外侧双翼，经 `51×51` 膨胀与 `21×21` 柔化） | 平方平滑曲线（低档保笑意） |
| `NasalWrinkles`（鼻背纹） | `select_bbw` | 鼻梁中上段横纹平面 + 内眼角与鼻翼边界裁剪 | 平方平滑曲线 |
| `CheekWrinkles`（脸颊纹） | `select_ljw` | 双侧颧颊中频细纹平面 + 眼眶下缘与法令纹外侧解剖隔离 | 平方平滑曲线 |
| `MarionetteLines`（木偶纹） | `select_mow` | 口角外下方至下颌缘双最大 8-连通域提取 | 线性增益（`linear = true`） |
| `PerioralWrinkles`（嘴周纹） | `select_zzw` | 环唇皮肤细纹带（硬排除红唇 `Lips` 与口腔核心） | 平方平滑曲线 |
| `NasolabialFolds`（法令纹） | `select_flw` | 鼻翼基底至嘴角沟壑双连通域；沿鼻梁—人中—颏尖 10 点中轴线划分左右权重 | 平方平滑曲线 + `flw_left` / `flw_right` 左右分调 |

### 2.2 双通道 `768²` 中性灰磨皮、质感磨皮与 `3×3` 色彩仿射肤色统一

针对匀净光影与保留骨相立体感之间的冲突，系统将肤质平滑与色彩统一拆分为互补专网：

- **双通道 `768²` 中性灰磨皮（`face_neutral_gray_flat` + `stereo`）**：`rust/pm-ai/src/skin_db.rs` 与 `features/skin_db.rs` 在 194 点配准的 `768×768` 空间运行两张纯 FP32 模型。为彻底杜绝磨皮或加深减淡（Dodge & Burn）引发肤色青灰或偏红，两路均通过保色相正交分解将有符号 RGB 残差 $\mathbf{d}$ 拆解为与源像素 $\mathbf{s}$ 等色度比的 BT.601 亮度主分量 $\mathbf{d}_{\text{prop}}$ 及受限零亮度色度残差：

$$\Delta Y = \langle \mathbf{w}_{601},\, \mathbf{d} \rangle, \qquad \mathbf{r} = \operatorname{clamp}\!\left(\frac{\mathbf{s}}{\max(Y_0, 8)},\, r_{\min},\, r_{\max}\right), \qquad \mathbf{d}_{\text{prop}} = \Delta Y \cdot \frac{\mathbf{r}}{\langle \mathbf{w}_{601},\, \mathbf{r} \rangle}$$

  - **平光柔化网（`Flat768`，`t364 [1,3,768,768] -> t277 [1,4,768,768]`）**：对 `0..+3 u8` 微幅提亮分量施加三次 `smoothstep` 软趾部（及 `>= +6 u8` 柔滚降）以根除整脸泛白雾感，并由 `guard_neutral_gray_chroma`（$[r_{\min}, r_{\max}] = [0.75, 1.30]$）强压制红通道跌落引发的青冷偏色，同时保留温和红斑匀色能力；
  - **立体塑光网（`Stereo768`，`t111 [1,3,768,768] -> t459 [1,5,768,768]`）**：同步输出 RGB 残差、**五官立体权重（`wg`）**与**轮廓立体权重（`lk`）**，按鼻尖 `p[54]` 至左右颌角 `p[109]/p[141]` 距离比动态切换正侧脸塑光增益，经 `guard_stereo_chroma`（$[r_{\min}, r_{\max}] = [0.78, 1.26]$，色度残差衰减与幅值上限 `0.15`）严格锁定原生肤色色相，再执行 `neutralize_stereo_dc` 消除全脸加权平均亮度直流偏移，使鼻梁提亮与下颌收影保持总曝光恒定。
- **质感磨皮与身体/手部中性灰**：
  - `face_textured_smooth`（`features/textured.rs`）通过 142 点 JSON 模板配准至 `288×384`（左右各补 16 列黑边构成固定 `[1,4,384,320]` NCHW 张量），按缩放比自动执行 $2^k$ 金字塔盒式抗混叠下采样，在 `127` 中性字节域重放残差并严格限定于纯 `FaceSkin`（严禁溢入 `NeckSkin`）；
  - `body_neutral_gray`（`768²` 双头 `alpha + pred_rgb` 经 `3×3` 反射均值池化）遵循 `neutral_gray.rs` 的单次软掩码条件化合同——软边缘已由网络内部吸收，外部仅在 `mask <= 0` 处硬门控（`degree_ratio`），配合 `hand_neutral` 实现躯干、四肢与手部过渡带零衰减衔接。
- **参考条件化局部 `3×3` 色彩仿射身体肤色统一（`body_skin_unify`）**：`inference.rs` 的 `prepare_masked_with_ref` 与 `tensor.rs` 的 `decode_body_skin_unify_affine9` 同时喂入同槽位人物的 `(body_rgb, body_mask, ref_rgb, ref_mask)` 四路张量（以面部皮肤作为参考色锚点；无脸画面自动透明回退至 GPU 着色器），预测逐像素 `3×3` 色彩矩阵 `affine9 [1,9,H,W]` 与软门控 `alpha_raw [1,1,H,W]`：

$$\alpha(x,y) = \operatorname{clamp}\!\left(\frac{\alpha_{\text{raw}}(x,y) + 1}{2},\, 0,\, 1\right), \qquad \mathbf{c}_{\text{out}}(x,y) = \operatorname{clamp}\!\big(\mathbf{c}_{\text{src}}(x,y) + \alpha(x,y)\cdot \mathbf{A}_{3\times 3}(x,y)\,\mathbf{c}_{\text{src}}(x,y),\, 0,\, 1\big)$$

  该参数化仿射场仅对局部色彩空间施以平滑线性旋转与缩放，在消除颈胸与手臂晒痕色差的同时对高频毛孔纹理实现绝对零涂抹。

### 2.3 GPU 高低频肤质、5 层定点水润金字塔与 Oklab 肤色着色器（S3 / S4）

当无须重跑神经网络或需叠加物理光学肤感时，`rust/pm-gpu-engine/src/shaders/` 中的 S3/S4 计算着色器直接在线性/定点工作域执行高吞吐渲染：

| 着色器模块 | 核心 Compute Entry | 关键算法与跨尺度数值一致性设计 |
|---|---|---|
| `s3_hlfreq.wgsl` | `surface_joint_rgb_1d` / `mean_rows` / `mean_finish` / `reconstruct_face_roi` | 双趟可分离联合 RGB 均方根保边滤波（`O(r)` 零彩边）；`mean64` 64 位无损整数行均值归约保留精确小数亮度差（消除 45MP 导出 `±1 u8` 直流跳变）；大梯度高频自适应阻尼防振铃光晕，脸体交界单次归一化融合 |
| `s3_skin_texture.wgsl` | `skin_sharp` / `gray_curve` / `project_overlay` | 面部 ROI 非锐化微肌理增强、灰度质感曲线映射，以及基于双三角形重心坐标投影（`projected_uv`）的柔光肤质材质贴合 |
| `s3_moisture_pyramid.wgsl` + `masks` / `filter` / `up` | `build` / `down` / `init` / `direction` / `majority` / `directed` / `up` / `finish` | 构建 5 层 16 位有符号定点 YCC 金字塔；按亮度/色度纹理阈值生成多尺度掩码，经 8 方向最小代价梯度估计与 `5×5` 多数投票执行沿肤纹走向的定向平滑；重建后按源 RGB 等色度比（`[0.78, 1.26]`）回注亮度增量 `dy` 并保留 `> 1.0` HDR 线性高光余量 |
| `s3_unification.wgsl` | `dominant_rows` / `dominant_finish` / `unify` | 在 CIE Lab 空间对 `12×12` 网格统计排除高光/红斑干扰的鲁棒主肤色，平滑对齐脸颈体低频色调后精确加回原生高频毛孔层 |
| `s4_skin_tone.wgsl` | `main` / `curves_only` | 串联美白、红润、色温、色调四组 3D LUT（牙齿与保护区自动豁免）、ProPhoto RGB 宽色域透亮感曲线，以及带 6–7 步二分法色域防溢出的 Oklab 双向肤色明度调节（高光软上限 `<= 251.7/255`） |

---

## 3. 五组高难部位双阶段 / 多视角协同神经网络

针对大视野结构理解与高频纹理保真矛盾突出的五类高难部位，引擎采用多网串联与几何路由协同架构：

<p align="center">
  <img src="assets/ch05-dual-stage-coop.svg" alt="五组高难部位双阶段与多视角协同神经网络管线蓝图" width="960" />
  <br />
  <sub><i>图 5.2：五组高难部位双阶段 / 多视角协同管线对比（服装去褶金字塔、AI 双眼皮、眼镜门控祛反光、祛眼袋保卧蚕、偏航角下颌与颈颌双网）</i></sub>
</p>

| 协同管线 | 阶段一（门控 / 引导 / 粗塑） | 阶段二（条件修复 / 保护 / 精修） | 核心解耦机制与安全护栏 |
|---|---|---|---|
| **服装去褶金字塔** | `clothes_wrinkle_guide.onnx`（256 对齐动态输入 `t12` → 三通道折痕引导 `t52/t78/t92`） | `clothes_wrinkle_repair.onnx`（512 对齐原图 `t26` + `1/8` 引导 `t98` → 修复图 `t109`） | 先面积滤波逆缩放再求 `i16` 字节差值；高斯金字塔低/高频分解独立控制粗折痕与细皱，支持上下装四滑杆分控，完整保留纽扣、织物纹与印花 |
| **AI 双眼皮生成** | `eyelid_remover.onnx`（`rgb [1,3,512,512]` → 抹除原生杂乱多层眼皮褶皱，缓存 `256²` 干净底图） | `eyelid_generator.onnx`（`rgb [1,3,256,256]` + `3 px` 四次多项式引导曲线 `guide [1,1,256,256]` → 褶皱残差） | 眼轴旋正与观察者右眼水平镜像规范化（原生双阶段按 `u_ml` 内外眦对称映射）；6 款式参数化弧线 + 上睑亮度自适应增益；切换款式免重跑第一阶段，巩膜/虹膜/眉毛硬归零 |
| **佩戴门控眼镜祛反光** | `glasses_gate.onnx`（`face [1,3,256,256]` → 5 维佩戴概率 `scores [1,5]`） | `glasses_glare.onnx`（NCHW `band [1,3,384,768]`，即 `768×384` 双眼横带 → `1ch` 掩码 + `3ch` 去炫光色） | 仅透明镜片（`CLEAR`）放行，裸脸与墨镜绝对零触发；`apply_yjfg_target_pupil_gate` 对亮度 `< 0.22` 的瞳孔核心强制禁止负向压暗 |
| **祛眼袋与保卧蚕** | `eye_bag.onnx`（`B=1/2` 批量 `t39 [B,3,384,512]` → 修复色 `t41` + 眼袋概率 `t15`） | `eye_aegyosal_seg.onnx`（`t126 [1,3,128,384]`，即 `384×128` 双眼中带 → 连续卧蚕概率图 `t28`） | 卧蚕概率经半径 25 平滑后按 $1 - \text{wocan\_keep} \cdot W$ 动态衰减眼袋混合权重，消除泪沟阴影而不削平笑眼卧蚕 |
| **多视角下颌线与颈颌双网** | 正脸 `jawline_front`（`[1,3,512,768]`）/ 侧脸 `jawline_side`（`[1,3,768,512]`）；前置 `double_chin_fold`（`[1,5,384,576]`）；`neck_wrinkles_coarse`（`[1,3,640,768]`） | 侧脸串联 `jawline_side_hd`（`[1,3,768,512]`）；后置 `double_chin_shadow`；`neck_wrinkles_detail`（稀疏 `[B,3,128,128]` 批推理） | 按 `|yaw| > 0.22` 自动分流正侧脸下颌网；双下巴折痕抹除与颌下阴影重塑前后夹持下颌线阶段；颈纹按 `12×10` 路由热图 `t18 > 0.01` 稀疏批调度 |

### 3.1 五组协同管线关键机制拆解

#### 3.1.1 双阶段服装去褶金字塔（`rust/pm-ai/src/clothes_wrinkle.rs` & `cascade.rs`、`features/clothes.rs`）

连通域扫描先定位衣物主体有效框（宽高比 `> 2:1` 时自动左右二分切块以维持引导分辨率），`guide` 网络提取结构折痕（其中中间通道 `t78` 恒零校验，`t52/t92` 编码主次折痕响应）并投影至全图 `1/8` 网格；`repair` 网络在 `1024` 尺度联合 `512` 对齐原图 `t26` 与 `64` 对齐的 `1/8` 条件图 `t98` 生成无褶图像 `t109`。为杜绝插值抹平织物纱线，`repair_roi` 先将网络输入与预测分别按面积滤波逆缩放回原图尺寸后再求 `i16` 字节差值 $\Delta_{\text{full}}$；最终在 `compose` 中利用高斯金字塔低频差 $\Delta_{\text{low}}$ 实施整数频段合成：

$$c_{\text{out}} = \operatorname{round\_even}\!\left(\frac{255\, c_{\text{src}} + w_{\text{coarse}}\,\Delta_{\text{low}} + w_{\text{detail}}\,(\Delta_{\text{full}} - \Delta_{\text{low}})}{255}\right)$$

当粗细权重相等时低频项在代数上精确抵消；结合 `FineSemantic::{UpperCloth, LowerCloth}` 实现上装与下装四滑杆独立分控，并对任何遮挡人物的皮肤、面部与头发像素执行跨槽位一票否决。

#### 3.1.2 双阶段 AI 双眼皮（`rust/pm-ai/src/eyelid_v2.rs`、`features/eyelid_v2.rs` & `rois/face_eye.rs`）

前置几何门控自动跳过极端侧脸（`|yaw| > 55°` 或鼻颌双侧不对称度 `> 0.72`）与遮挡闭眼（轮廓可见度 `< 0.50`）。在单眼 ROI 端点通路中，`rois/face_eye.rs` 由 `eye_axis_in_output` 旋正眼轴并对观察者右眼执行 `is_viewer_right_eye` 水平镜像规范化后再逆翻转残差；在 `1024²` LM194 配准原生双阶段通路（`features/eyelid_v2.rs`）中，第一阶段 `eyelid_remover` 在 `512²` 空间抹除原生杂乱多层褶皱并按人脸缓存干净 `256²` 上睑瓦片 `tile_clean`，第二阶段通过内外眦归一化参数 `u_ml` 对左右眼对称拟合带 Tikhonov 正则的四次多项式 `3 px` 引导线。用户在平扇、开扇、平行、欧式、新月、单眼皮 6 种款式及宽度/长度/内外眼角高度滑杆间切换时，免重跑第一阶段，仅在内存即时重算 `guide` 并运行轻量 `256²` `eyelid_generator`，依据上睑中位高光亮度 `v_luma` 自适应标定引导幅度与输出增益，并通过语义掩码与眼球轮廓多边形双重归零确保巩膜、虹膜与眉毛 `100%` 零侵入。

#### 3.1.3 佩戴门控眼镜祛反光（`retouch_endpoint/glasses.rs`、`features/glasses.rs`、`refiners/face_eyes.rs`）

`RetouchEndpointModel` 在同一模型池槽位内共管分类器 `glasses_gate.onnx`，对 `256²` 对齐人脸预测 5 维佩戴概率分布 `scores [1,5]`，仅当最高概率类别为透明镜片（`CLEAR`，索引 `0`）时才裁剪 `768×384` 宽×高双眼横带执行 `glasses_glare.onnx`（NCHW `[1,3,384,768]`），墨镜（`SUNGLASS`）与裸脸（`NONE`）直接短路退出，实现无眼镜裸脸绝对零误触发。为防止去炫光负残差在跨尺度重采样后压暗深色瞳孔，系统在 ROI 空间（`GlassesGlareRefiner`）与目标画布投影/回贴入口（`features/glasses.rs::protected` 与 `apply_yjfg_target_pupil_gate`）实施双重暗瞳硬护栏：凡位于虹膜掩码（`iris > 0.10` 或 LM194 虹膜凸包）或瞳孔核心圆（`0.62 * eye_radius`）且原图亮度 `< 0.22` 的非彩色暗部像素，一切负向变暗残差强制清零；同时保护高亮度天然白色眼神光（`max - min <= 24` 且 `min >= 180`），仅精准剥离绿/紫 AR 镀膜反射炫光。

#### 3.1.4 祛眼袋与卧蚕保护双模型（`retouch_endpoint/qyd.rs`、`features/qyd.rs`）

在 `1024²` 194 点配准画布上将左右眼下窗（各 `512×384` 宽×高）打包为单次 `infer_qyd` 批推理（`t39 [B,3,384,512]` → 概率掩码 `t15` + 修复色 `t41`，含 `4 px` 有效包围盒紧致裁剪与上下 `30 px` / 左右 `50 px` 斜坡羽化），同时在 `384×128` 宽×高双眼中带独立运行 `infer_wocan_seg`（`t126 [1,3,128,384] -> t28`）获取连续卧蚕概率图 $W$（经半径 25 盒式平滑）。合成时按 $\alpha = m \cdot g \cdot (1 - \text{wocan\_keep} \cdot W) \cdot q \cdot s_{\text{role}}$ 动态衰减卧蚕隆起带上的眼袋混合权重，彻底消除泪沟与眼袋阴影而不损失笑眼立体感。

#### 3.1.5 多视角下颌线与颈颌双网（`jawline.rs`、`sxb_v2.rs`、`jw_v6.rs`）

- **偏航角三路下颌线**：`features/jawline/geometry.rs` 在 `1536²` 配准空间计算鼻尖 `p[57]` 相对双眼外角 `p[18]..p[36]` 连线的归一化偏航比 `yaw`：正脸（`|yaw| <= 0.22`）裁剪下半脸运行 `768×512` 宽×高（NCHW `[1,3,512,768]`）`jawline_front`；侧脸（`|yaw| > 0.22`，`yaw > 0` 朝右时先水平镜像对齐）裁剪侧颌区至 `512×768` 宽×高（NCHW `[1,3,768,512]`），依次串联 `jawline_side` 粗塑与带鼻根半高 `k = trunc(0.5 * y_54)` 处 `30 px` 顶部渐隐的 `jawline_side_hd` 高清精修；
- **前后夹持双下巴双网**：拆分为 `JawlineEnhance` 前置的 `DoubleChin`（`double_chin_fold.onnx` 抹除皮下折痕）与后置的 `DoubleChinShadow`（`double_chin_shadow.onnx` 重塑紧致颌下阴影），其 `[1,5,384,576]` 输入的第 4 通道通过 Felzenszwalb 精确二维欧氏距离变换编码未编辑下巴核心距离场；
- **稀疏路由颈纹双网**：`jw_v6` 在下移 `+0.18 * fh` 的旋正 `1536×1280` 颈部画布上先以 `768×640` 宽×高（NCHW `[1,3,640,768]` + `[1,1,640,768]`）运行 `neck_wrinkles_coarse` 获取低频残差与 `12×10` 路由热图 `t18 [1,1,10,12]`，仅筛选 `t18 > 0.01` 的活跃 `128×128` 高清瓦片（连同 `64×64` 注意力子块 `t2`）打包为单次动态 Batch 调用 `neck_wrinkles_detail`（权重仅 `269,768 B` ≈ `269.8 KB`），兼顾深颈纹彻底抚平与低算力开销。

### 3.2 唇齿、发丝与手足躯干专项能力矩阵

| 部位域 | 专项阶段与模型标识 | 几何配准、链式协同与解剖保护护栏 |
|---|---|---|
| **唇部与牙齿** | `lip_wrinkles`（`cw_v6.rs`）、`teeth_repair`、`teeth_blemish`、`teeth_edge`（`teeth.rs`） | 去唇纹经 `1152×1536` 模板配准后按唇高自适应 `512×384` 或 `512×512` 宽×高画幅（NCHW `t6 [1,3,H,512]`）；AI 补牙设 `>= 12` 代理像素闭口守卫；去牙渍与牙齿齐整采用 64 倍数动态 `RGB8` 横带链式传递，源与目标双端校验 `Teeth + OralCavity >= 0.5` 且唇/皮肤 `< 0.5` 严防染唇 |
| **发丝八阶段精修** | `hair_smooth_{coarse,detail}`、`hair_flyaway`、`hair_strand`、`hair_gray`、`hair_part`、`hair_gloss`、`hair_col_{pos,neg}` | 发丝柔顺串联 `448²` 粗网与 `384²` 细节网（读取模型元数据自适应 `hair_smooth_detail_zero` 零点 `127.5` / `128`）；人物表面碎发 `HairStrandRefiner` 对头发掩码做 `2..4 px` 形态学腐蚀，仅清除横跨脸颈衣物的 `1–7 px` 游离碎发，确保 `>= 9 px` 实心刘海零模糊 |
| **手足与躯干** | `hand_veins`、`hand_neutral`、`foot_veins`、`stretch_marks`、`tattoo_remove`、`clavicle_enhance`、`armpit_fold`、`body_blemish{,_deep}`、`plump`、`makeup_removal` | `foot_veins` 与 `tattoo_remove` 显式禁用 `Gpu512` 以保留原生分辨率鞋履排除、人物归属门控与纹身边缘锐度；`clavicle_enhance` 优先锚定 COCO 肩部关键点 `kps[5..=6]` 且裸露胸颈皮肤 `< 2%` 自动跳过；`armpit_fold` 由 `FuruRefiner` 约束腋下副乳过渡 |

---

## 4. 全局妆容保护回滚与 GPU 程序化美妆/眼神光管线（S6）

### 4.1 组边界一次性 `MaskBlend` 妆容回滚与 L3 线性光调色传递

若在十余个面部祛瑕、去皱与磨皮阶段内部逐一乘算 `(1 - makeup_mask)`，不仅会导致半透明腮红与眼影下方的皮肤瑕疵无法被清理，更会在多阶段级联中对彩妆边缘造成重复乘法衰减。`rust/pm-sdk/src/retouch/makeup_protect.rs` 与 `gpu_compose/execute.rs` 采用**组边界单次回滚架构**：

```mermaid
flowchart LR
    SkinWindow["受保护面部肤质窗口 (#17..#18 祛痘祛痣 + #26..#46 去皱/磨皮/立体光/丰盈/FaceDeoil)"] --> Anchor["MAKEUP_PROTECT_ANCHOR 单次 MODE_LERP_ENDPOINT 回滚 L1 原生彩妆"]
    Anchor --> PostExempt["后置豁免组 (#47..#56 AI双眼皮 / 去红血丝 / 亮眼 / 去唇纹 / AI卸妆 / 牙齿 / 眼镜 / 锁骨)"]
```

- **语义与关键点混合保护场（`build_makeup_protect_proxy`）**：提取各人物槽位的 `FACE_PROTECTION` 语义通道（眼线、睫毛膏、眉毛、眼部、嘴唇与唇线）并执行 `3 px` 膨胀；随后在双眼正上方（`cy = ey - 0.58 * er`）叠加高斯衰减眼影光晕（**严格截断于眼部水平中线 `ey` 之上**，绝不下溢抑制眼下 `EyeDarkCircles` 与 `EyeBag`），并在眼轴下方 `0.68 * inter_eye` 外侧颧骨处叠加腮红椭圆（避开泪沟黑眼圈带）。
- **单次提交 11 模式 GPU 合成与锚点回滚**：`retouch_composite.wgsl` 的 `composite_patch` 内置 **11 种混合模式**（`MODE_STANDARD`、`MODE_BLEMISH_MULTIHEAD`、`MODE_BODY_MASK_080`、`MODE_BODY_NEUTRAL_GRAY_SAT`、`MODE_WOCAN_KEEP`、`MODE_SXB`、`MODE_FLW_LEFT_RIGHT`、`MODE_QHQ_PROTECT`、`MODE_CLOTHES_TOP_BOTTOM`、`MODE_LERP_ENDPOINT` 与 `MODE_MASK_SUPPORT_ONLY`）。仅当受保护窗口（`is_makeup_protected_stage`）存在活跃编辑且 `EXEC_ORDER` 抵达锚点 `#46 StageId::FaceDeoil` 时，`build_gpu_ops` 才插入**唯一一次** `lerp_endpoint_op` 将 L1 原始彩妆无损混合回精修画面；而纯眼部调整不误触发合成眼睑代理，后置主动美眼、去唇纹与 AI 卸妆阶段亦绝不被回滚擦除。

> [!TIP]
> **L1 / L2 / L3 零重推实时调色传递（`transfer_l3`）**：当精修（L2）与全局/局部调色（L3）同时开启时，`retouch_composite.wgsl` 的 `eval_transfer_l3` 在线性空间计算调色增益比 `(l3 + eps) / (l1 + eps)`，对大变动精修区（如祛深痣或碎发消除）启用双环 16 邻域干净像素加权平滑（`use_clean_nb`）防止伪影放大，并完整保留 `> 1.0` HDR 高光余量，使曝光、白平衡与曲线拖动全程免重跑任何 AI 阶段。

### 4.2 S6 实时 GPU 程序化美妆、双环去红血丝与三角网格眼神光

在 L2 AI 精修层之上，核心渲染计算图的 S6 阶段（`rust/pm-gpu-engine/src/shaders/{s6_eyes.wgsl, s6_eyelight.wgsl, s6_cosmetics.wgsl}`）以零推理延迟实时执行光学级美妆渲染：

- **分槽位亮眼与双环鲁棒去红血丝（`s6_eyes.wgsl`）**：`eye_roi` 采样每只眼睛专属的 `200×200` `RGBA8` 局部权重图（`R`=眼神光、`G`=眼裂羽化、`B`=瞳孔圆盘、`A`=门控），严格绑定人物槽位 `owner` 杜绝多人合影跨人串扰，并对窄小眼裂自动补偿边缘对比度；`brighten` 对巩膜与虹膜分别施加提亮曲线、自适应半径非锐化掩模（USM）与瞳孔 3D 饱和度 LUT；`remove_red` 在纯巩膜区（`iris < 0.35`）通过内外双环 16 采样点统计干净巩膜参考色 `ref_rgb`，精准压制突兀血丝（`vein_red`）并保留自然暖白底色。
- **72 三角形虹膜网格眼神光（`s6_eyelight.wgsl`）**：`eyelight` 核先通过 24 顶点眼裂多边形奇偶射线包含测试（`lid_mask`）实现眼裂外硬归零与上睑遮挡自然裁切，再遍历 49 顶点、72 三角形的 `IrisMesh` 计算重心坐标 UV，依据屏幕空间偏导自适应选择 Mipmap `lod`（`0..10`），在着色器内按需即时重建旋转、水平镜像与双线性采样（零全图变形中间纹理分配），将眼神光贴合于眼球曲面。
- **4 人物姿态投影修容与五官彩妆（`s6_cosmetics.wgsl`）**：利用每槽位 `2×3` 姿态仿射矩阵 `pose_at` 将画布坐标投射至 `128×128` 多层修容/眼影图集，以 `softlight` 柔光公式渲染高光阴影修容与眼窝立体感；按序串联眼妆、眉妆与唇妆 3D LUT（唇部掩码显式扣除 `PM_SEM_TEETH` 与 `PM_SEM_ORAL_CAVITY` 防口红染牙），以及带暗部口腔阴影守卫（`luma` `0.12..0.24`）与高光防过曝守卫（`0.90..0.99`）的实时牙齿美白提亮；零贡献像素精确原样写回源纹理，维持场景线性精度零损耗。

---

## 5. 工程权衡与安全护栏汇总

| 工程维度 | 架构选择 | 解决的核心隐患与安全护栏 |
|---|---|---|
| **滑杆交互 vs. 显存预算** | 缓存满强度（`degree = 100`）端点残差，剥离自身强度出缓存键 | 拖动 57 路强度、子滑杆或切换 `PersonRole` 筛选全程零 ORT 推理，由 `retouch_composite.wgsl` 微秒级混合 |
| **多阶段级联 vs. 局部塑形** | 6 位 `DomainMask` 拓扑波次 + 7 区 `WarpZoneMask` 解剖足迹 | 异域阶段并发折叠且失效隔离；局部五官微调不触发非交叠域模型重推；拖动液化走 `<= 20 ms` 相对网格变形快径 |
| **多人合影 vs. 分角色审美** | `person_role.onnx` 4 角色分类 + 8 类 `RoleBeautyProfile` 乘子 + `B <= 4` 批推理 | 儿童 `0.00×` 磨皮/去皱/瘦脸/美妆保留原生肌理；男士 `1.00×` 满幅去油与零妆感；长辈 `0.35×` 自然留纹；跨槽位器官一票否决防溢色 |
| **软掩码过渡带保真** | 网络输入端保留完整自然背景上下文，仅单次软掩码条件化 | 严禁网络内外二次乘算软掩码（`neutral_gray::degree_ratio` / `MODE_MASK_SUPPORT_ONLY`），仅在 `mask <= 0` 处逐比特直通 |
| **误触发与暗部解剖保护** | 前置分类门控 + 目标分辨率亮度/地标双重硬否决 | `glasses_gate` 保证裸脸与墨镜绝对零触发；`apply_yjfg_target_pupil_gate` 防 `< 0.22` 深色瞳孔压暗；祛痣/双眼皮硬排除鼻孔、巩膜与睫毛根 |
| **磨皮去瑕 vs. 彩妆留存** | `MAKEUP_PROTECT_ANCHOR`（`#46 FaceDeoil`）组边界一次性回滚 | 消除逐阶段乘算导致的彩妆重复衰减；眼影光晕严格截断于眼轴中线之上，保护腮红/眼影同时不削弱祛黑眼圈、祛眼袋与后置美眼 |
| **预览吞吐 vs. 原生配准精度** | 常规 `512²` 阶段走 `Gpu512` 图集直合；12 项 `disable_gpu512()` 与原生 `StageData` 走字节域 | 服装去褶、双下巴双网、下颌线、发丝柔顺、祛纹身、足部青筋、质感磨皮、双中性灰、双眼皮与眼镜祛反光禁用 `Gpu512`（连同 `JwV6`/`Qyd`/`Wrinkles323`/`CwV6`/`Teeth` 原生字节投影），确保 Umeyama 配准与鞋履/解剖门控零退化 |
| **无脸退化与着色器兜底** | `RetouchStageCapability::allow_gpu_fallback` + `prune_faceless_retouch` | 无脸背影照自动剪枝纯面部阶段；`BodySkinUnify`、`FaceDeoil`、`EyeWhiten`、`EyeDarkCircles` 与双中性灰共 6 个阶段支持透明切换至 S3/S6 原生 WGSL 通路 |

> [!NOTE]
> **确定性审计与可追溯追踪（`portrait_trace` & `StageExecutionRecord`）**：每次精修请求都会为全部 57 个阶段生成 `StageExecutionRecord`（记录实际执行提供者 `Cuda` / `CoreML` / `DirectML` / `Cpu` / `Cached` / `Identity`、拓扑波次号及局部/全局覆盖范围 `StageCoverage`），确保预览、分块导出与回归评估具备逐阶段可核验的执行合同。

---

## 6. 延伸阅读

- [工作区原生架构与多级缓存总览](architecture.md)
- [多人语义解析、角色路由与蒙版系统](multi-person-and-masking.md)
- [场景线性 GPU 渲染管线与受限显存分块导出](gpu-rendering-and-export.md)
- [面部与全身几何液化塑形引擎](geometric-sculpting-and-liquify.md)
- [跨进程缓存、显存分级治理与离线智能选片](caching-vram-and-culling.md)
- [模型训练算法、架构与工程方法论](model-training.md)
- [模型训练入口、公开数据指引与逐模型说明](../../ml/README.md)
