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
> 3. **毛孔级肌理保留的 `768²` 双中性灰与多头祛瑕**：6 通道多头解耦祛斑祛痘支持痘印、色斑与原生高频毛孔三路独立合成；`768²` 平光/立体双中性灰磨皮配合 GPU 5 层定点 YCC 定向水润金字塔，在匀净肤质的同时实现零色偏骨相塑光。
> 4. **五组高难部位双阶段 / 多视角协同神经网络**：通过“折痕引导 + 纹理修复”“原褶抹除 + 曲线生成”“5 维佩戴门控 + 炫光剥离”“眼袋双头修复 + 卧蚕概率保护”与“欧拉偏航角三路下颌线 + 颈颌双网”，攻克单模型难以兼顾的结构重塑与微纹理保真难题。
> 5. **零重复衰减的组边界妆容回滚与 S6 程序化美妆**：在面部肤质组锚点一次性执行 `MaskBlend` 原生彩妆回滚，避免多阶段串联反复削弱眼影与腮红，并衔接 `s6_*.wgsl` 实时渲染 72 三角形虹膜网格眼神光、双环去红血丝与多层姿态贴合美妆。

---

## 1. 需求反推的 57 阶段精修 DAG 与两级缓存边界

### 1.1 拓扑域隔离、六大解剖执行组与两级缓存流水线

`rust/pm-sdk/src/retouch/registry.rs` 以单一静态规格表 `STAGE_SPEC_LIST`（`COUNT = 57`）作为全局唯一真相源，将持久化的 `StageId` 枚举判别值与实际解剖执行拓扑 `EXEC_ORDER_IDS` 彻底解耦。每个 `StageSpec` 显式声明 6 位语义像素域掩码 `DomainMask`（`FACE_SKIN`、`BODY_SKIN`、`EYE`、`TEETH`、`HAIR`、`CLOTHES`）：共享任一像素域的活跃阶段严格沿 `EXEC_ORDER` 级联上游实时输出；像素域互不相交的阶段由 `consolidate_disjoint_domain_batches` 自动折叠进同一调度波次，并在缓存失效时保持跨域隔离。

```mermaid
flowchart LR
    subgraph PrepStage["准备边界 GeometryAndSemantics"]
        L1["L1 几何基准帧 + 194 关键点 / 4 人语义槽位"] --> Align["11 份 template.bin/.json Umeyama 相似配准"]
        Align --> Mask["ROI 裁剪 / 原生 HD 取样与解剖支持域掩码"]
    end

    subgraph ExecStage["处理边界 OrderedUpstreamPixels"]
        Pool["进程共享 RetouchModelPool (SHA-256 / VRAM 租约)"] --> Wave["57 阶段 DomainMask 波次级联 (B<=4 批推理)"]
        Mask --> Wave
        Wave --> Endpoint["满强度端点残差缓存 (Gpu512 / Sparse / 字节域增量)"]
    end

    subgraph GpuStage["单次提交 GPU 合成管线 retouch_composite.wgsl"]
        Endpoint --> Patch["composite_patch 11 模式多头混合"]
        Patch --> Makeup["MAKEUP_PROTECT_ANCHOR 妆容回滚"]
        Makeup --> Tex["keep_texture 自适应步长肌理回注 + transfer_l3"]
    end
```

57 个精修阶段在 `EXEC_ORDER_IDS` 中按人像空间遮挡与频段先后划分为六大有序功能组：

| 执行序区间 | 解剖功能组 | 阶段数 | 代表 `StageId` 与拓扑设计考量 |
|---|---|---|---|
| `0..12` | 全身衣物、颈颌轮廓与发丝组 | 12 | `ClothesWrinkle`、`ArmpitFold`、`DoubleChin` → `JawlineEnhance` → `DoubleChinShadow`、`HairCol{Pos,Neg}`、`HairFlyaway`、`HairStrand`、`HairSmooth`、`HairGloss`；先安定大面积边缘与轮廓 |
| `12..20` | 脸体肤色统一与深层祛瑕组 | 8 | `FaceSkinUnify`、`BodySkinUnify`、`HairPart`、`NeckWrinkles`、`StretchMarks`、`FaceBlemish`、`FaceMole`、`TattooRemove`；在磨皮前先剥离离散色斑、深痣与纹身 |
| `20..26` | 手足与躯干肤质组 | 6 | `HandVeins`、`HandNeutral`、`BodyBlemish`、`BodyBlemishDeep`、`BodyNeutralGray`、`FootVeins`；手部中性灰先于全身中性灰以消除腕部接缝 |
| `26..40` | 面部八分区去皱、眼周与胡须组 | 14 | 8 分区去皱（`CrowFeet..MarionetteLines`）、`EyeDarkCircles`、`EyeBag`、`EyeAegyosalRemove`、`EyelidTape`、`BeardStubble`、`BeardShadow`；先行抚平中频沟壑纹路 |
| `40..47` | 面部质感、双中性灰与去油光组 | 7 | `FaceTexturedSmooth`、`FaceNeutralGray{Flat,Stereo}`、`Face{Feature,Contour}Lighting`、`Plump`、`FaceDeoil`；以 `FaceDeoil` 作为 `MAKEUP_PROTECT_ANCHOR` 妆容回滚锚点 |
| `47..57` | 后置美眼美唇与齿镜锁骨组 | 10 | `EyelidEnhance`、`EyeRedness`、`EyeWhiten`、`LipWrinkles`、`MakeupRemoval`、`Teeth{Repair,Blemish,Edge}`、`GlassesGlare`、`ClavicleEnhance`；置于妆容回滚后防止主动美眼/卸妆被擦除 |

`rust/pm-sdk/src/retouch/render/stage_executor/mod.rs` 在执行器内划定两级缓存边界（`StageCacheBoundary`）：

- **准备态边界（`GeometryAndSemantics`）**：仅绑定源图几何与 `PhotoAnalysis` 版本，缓存各人物槽位 ROI 坐标、语义支持域与基于 142/194 关键点的二维闭合 Umeyama 相似变换矩阵。变换目标由 `scripts/fetch-release-models.py`（`COMPANION_PINS`）强校验的 **11 份配准模板**驱动：
  - **9 份 194 点二进制模板（`1552 B`）**：`face_neutral_gray.template.bin`（`768²`）、`face_wrinkles.template.bin`（`1536²`）、`eyelid_gen.template.bin`（`1024²`）、`eye_bag.template.bin`（`1024²`）、`eye_dark_circles.template.bin`、`lip_wrinkles.template.bin`、`jawline_enhance.template.bin`（`1536²`）、`double_chin.template.bin`（`1536²`）及 `face_fluency_flow.template.bin`；
  - **2 份 142 点专有模板**：`face_deoil.template.bin`（`1136 B`，`1024×1280` 规范网格）与 `face_textured_smooth.template.json`（`9000 B`，`288×384` 有效区居中嵌入 `320×384` 张量）。
  - **局部形变隔离与原生高清取样**：每个阶段声明 7 区 `WarpZoneMask`（`GLOBAL_FRAME`、`EYE`、`NOSE`、`MOUTH`、`LOWER_JAW_CHEEK`、`BODY`、`HAIR`），纯眼部微调绝不污染皮肤与发丝缓存；同时微瑕、眼血丝、碎发、牙齿与青筋等 17 个阶段启用 `supports_native_hd_roi`，在降采样预览画布上直接抓取原生 L1 高清裁片推理，杜绝 `1–3 px` 微细目标在预览缩略中丢失。
- **像素态边界（`OrderedUpstreamPixels`）**：以同域活跃上游强度签名 `upstream` 寻址，缓存满强度（`degree = 100`）保护后端点残差，**将当前阶段自身强度排除在端点缓存键之外**。调节滑杆仅更新 `CompositeParams` uniform，由 `retouch_composite.wgsl` 在微秒内完成重混合；针对 `> 20 MP` 超大图全分辨导出，`stages.rs` 的 `stage_input_ordered` 按扫描行流式回放同域上游增量，避免分配多份全图浮点缓冲；而在已精修预览帧上拖动液化滑杆时，`render.rs` 通过 `interactive_warp_base` 以相对变形网格 $W_{\text{live}} \circ W_{\text{base}}^{-1}$ 在 `≤ 20 ms` 内完成实时几何变形。

### 1.2 “功能滑杆 ≠ 权重文件 ≠ ORT 会话 ≠ 推理节点”的四层解耦

为避免 UI 控件数量膨胀导致显存失控，精修子系统在控制层、资产层、会话层与调度层实现四重正交解耦：

| 解耦层级 | 核心载体 | 架构映射关系与运行时收益 |
|---|---|---|
| **功能滑杆层** | `AdjustParams` / `SparseSubParams` | 多滑杆可扇入同一推理产物（如痘印/色斑/肌理三滑杆共用 `face_blemish`；8 去皱滑杆与左右法令纹共用单次 `face_wrinkles` 前向传播）；正负双向发色滑杆按符号单侧激活 `HairColPos` 或 `HairColNeg`，零值双侧零开销 |
| **权重资产层** | `RETOUCH_COMPANIONS` / `REPORTLESS_RETOUCH` | 单一功能可编排多张协同 `.onnx` 与模板（如服装去褶双网、下颌线三视角网）；原生 1:1 模型列入 `REPORTLESS_RETOUCH`，由 `COMPANION_PINS` 直接锁定字节大小与 SHA-256，免除冗余 `.onnx.export.json` 侧车文件 |
| **ORT 会话层** | `RetouchModelPool`（`model_pool.rs`） | 进程级单例池按 `(preset, graph_sha256, ext_sha256, provider, device_uuid, tiling)` 复用会话；`ForegroundLease` 原子递增代数，前台交互瞬间抢占后台 `pm-retouch-prewarm` 预热线程并联动 `GlobalGpuBudgetCoordinator` 回收显存 |
| **推理调度层** | `prepare_masked_batch` / `role_routing.rs` | 跨最多 4 人物槽位或双侧对称器官合并同尺寸 ROI 为 `B ≤ 4` 批张量推理（CUDA OOM 时同卡自动降级逐项执行，禁静默退化 CPU）；`RoleBeautyPolicy` 结合 `person_role.onnx`（女/男/童/老）计算逐人乘子 `face_stage_scale`，实现儿童原生肤质保护与分角色差异化美颜 |

---

## 2. 像素级微瑕祛除与高低频肤质/水润光影引擎

### 2.1 多头解耦祛斑祛痘、紧致解剖护栏祛痣去油与统一 8 分区去皱

像素级微瑕修复依托全分辨率 `in_RGB` 浅层跳跃连接与掩码零区精确直通（`mask == 0` 处逐比特恒等），并在推理后叠加头部滚转感知的解剖硬护栏：

- **6 通道多头解耦祛斑祛痘（`face_blemish`）**：`rust/pm-ai/src/retouch_endpoint/inference.rs` 的 `prepare_multihead_6ch` 输入 `rgb_mask [1,4,512,512]`，单次推理输出 `repair_and_masks [1,6,512,512]`（3 通道修复 RGB + 综合瑕疵 $b_m$、痘印 $a_m$、色斑 $f_m$ 三通道概率图）。在 `retouch_composite.wgsl` 的 `MODE_BLEMISH_MULTIHEAD` 中，按痘印强度 $a_{\text{val}}$、色斑强度 $f_{\text{val}}$ 与肌理回注强度 $t_{\text{val}}$ 动态解耦合成：

$$p_{\text{raw}} = \operatorname{clamp}\!\big(\max(a_m a_{\text{val}},\, f_m f_{\text{val}}) + \max(b_m - \max(a_m, f_m),\, 0)\cdot a_{\text{val}} f_{\text{val}},\, 0,\, 1\big)$$

  合成器对 $p_{\text{raw}}$ 施加 `0.12..0.26` 三次 `smoothstep` 死区门控消除平坦皮肤微噪，并以 `0.45 * t_val * alpha` 注入原生高频毛孔层 `high_freq_tex`；全局 `keep_texture` 核进一步按画布长边自适应缩放 `5×5` 采样步长 `max(round(max_dim / 2048), 1)`，确保 4K/45MP 导出与预览尺度的毛孔颗粒度 1:1 对齐。同时，`guards/anatomy.rs` 的 `rasterize_eyelash_rim_protection` 随眼轴滚转角构建上下睫毛保护椭圆，防止浓密下睫毛根部被误判为斑点，同时留出眼下泪痣编辑空间。
- **原生高清祛痣（`face_mole`）与自适应超采样去油光（`face_deoil`）**：
  - `face_mole` 启用 `768²` 原生高清 ROI，叠加 `rasterize_strict_mole_landmark_protection` 对两侧鼻孔、鼻中隔、鼻根、眼核及唇内施加紧致软椭圆排除，实现深色解剖暗腔零误擦与唇角痣/泪痣满幅消除；
  - `rust/pm-ai/src/qyg_v21.rs` 与 `features/qyg_v21.rs` 基于 142 点 `face_deoil.template.bin` 配准至 `rgb_skin [1,4,640,512]`（当人脸跨度 `> 512 px` 时自动升采样至 `1280×1024` 投影再 `2×2` 均值下采样防混叠），直接预测有符号高光残差 `signed_residual [1,3,640,512]`，配合 `DeoilSpecularGuardRefiner` 避免水光妆与鼻尖高光出现灰暗断层。
- **统一 8 分区面部去皱（`face_wrinkles`）**：`rust/pm-ai/src/wrinkles_323.rs` 与 `features/wrinkles_323.rs` 通过 194 点 Umeyama 变换将人脸映射至 `1536²` 规范空间，构造双侧鼻孔打孔的 `t126 [1,4,1024,1024]`（`[-1, 1]`），单次前向推理缓存至 4 槽位 `SharedFaceRun`，同时产出全局皱纹门控 `t33 [1,1,1024,1024]`、9 通道区域概率平面 `t67 [1,9,1024,1024]` 与无皱 RGB `t427 [1,3,1024,1024]`：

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

  - **平光柔化网（`Flat768`，`t364 [1,3,768,768] -> t277 [1,4,768,768]`）**：对 `0..+3 u8` 微幅提亮分量施加三次 `smoothstep` 软趾部以根除整脸泛白雾感，并由 `guard_neutral_gray_chroma`（$[r_{\min}, r_{\max}] = [0.75, 1.30]$）强压制红通道跌落引发的青冷偏色，同时保留温和红斑匀色能力；
  - **立体塑光网（`Stereo768`，`t111 [1,3,768,768] -> t459 [1,5,768,768]`）**：同步输出 RGB 残差、**五官立体权重（`wg`）**与**轮廓立体权重（`lk`）**，按鼻尖至左右颌角距离比动态切换正侧脸塑光增益，经 `guard_stereo_chroma`（色度保留上限 `0.15`）严格锁定原生肤色色相，再执行 `neutralize_stereo_dc` 消除全脸加权平均亮度直流偏移，使鼻梁提亮与下颌收影保持总曝光恒定。
- **质感磨皮与身体/手部中性灰**：
  - `face_textured_smooth`（`features/textured.rs`）通过 142 点 JSON 模板配准至 `288×384`（左右各补 16 列零边构成固定 `[1,4,384,320]` 张量），按缩放比自动执行 $2^k$ 金字塔盒式抗混叠下采样，在 `127` 中性字节域重放残差并严格限定于纯 `FaceSkin`（严禁溢入 `NeckSkin`）；
  - `body_neutral_gray`（`768²` 双头 `alpha + pred_rgb` 经 `3×3` 反射均值池化）遵循 `neutral_gray.rs` 的单次软掩码条件化合同——软边缘已由网络内部吸收，外部仅在 `mask == 0` 处硬门控（`degree_ratio`），配合 `hand_neutral` 实现躯干、四肢与手部过渡带零衰减衔接。
- **参考条件化局部 `3×3` 色彩仿射身体肤色统一（`body_skin_unify`）**：`inference.rs` 的 `prepare_masked_with_ref` 与 `tensor.rs` 的 `decode_body_skin_unify_affine9` 同时喂入同槽位人物的 `(body_rgb, body_mask, ref_rgb, ref_mask)` 四路张量（以面部皮肤作为参考色锚点；无脸画面自动透明回退至 GPU 着色器），预测逐像素 `3×3` 色彩矩阵 `affine9 [1,9,H,W]` 与软门控 `alpha_raw [1,1,H,W]`：

$$\alpha(x,y) = \operatorname{clamp}\!\left(\frac{\alpha_{\text{raw}}(x,y) + 1}{2},\, 0,\, 1\right), \qquad \mathbf{c}_{\text{out}}(x,y) = \operatorname{clamp}\!\big(\mathbf{c}_{\text{src}}(x,y) + \alpha(x,y)\cdot \mathbf{A}_{3\times 3}(x,y)\,\mathbf{c}_{\text{src}}(x,y),\, 0,\, 1\big)$$

  该参数化仿射场仅对局部色彩空间施以平滑线性旋转与缩放，在消除颈胸与手臂晒痕色差的同时对高频毛孔纹理实现绝对零涂抹。

### 2.3 GPU 高低频肤质、5 层定点水润金字塔与 Oklab 肤色着色器（S3 / S4）

当无须重跑神经网络或需叠加物理光学肤感时，`rust/pm-gpu-engine/src/shaders/` 中的 S3/S4 计算着色器直接在线性/定点工作域执行高吞吐渲染：

| 着色器模块 | 核心 Compute Entry | 关键算法与跨尺度数值一致性设计 |
|---|---|---|
| `s3_hlfreq.wgsl` | `surface_joint_rgb_1d` / `mean64` / `reconstruct_face_roi` | 双趟可分离联合 RGB 均方根保边滤波（`O(r)` 零彩边）；64 位无损整数行均值归约保留精确小数亮度差（消除 45MP 导出 `±1 u8` 直流跳变）；大梯度高频自适应阻尼防振铃光晕，脸体交界单次归一化融合 |
| `s3_skin_texture.wgsl` | `skin_sharp` / `gray_curve` / `project_overlay` | 面部 ROI 非锐化微肌理增强、灰度质感曲线映射，以及基于双三角形重心坐标投影（`projected_uv`）的柔光肤质材质贴合 |
| `s3_moisture_pyramid.wgsl` + `masks` / `filter` / `up` | `build` / `down` / `direction` / `majority` / `directed` / `finish` | 构建 5 层 16 位有符号定点 YCC 金字塔；按亮度/色度纹理阈值生成多尺度掩码，经 8 方向最小代价梯度估计与 `5×5` 多数投票执行沿肤纹走向的定向平滑；重建后按源 RGB 比例回注亮度增量 `dy` 并保留 `> 1.0` HDR 线性高光余量 |
| `s3_unification.wgsl` | `dominant_rows` / `dominant_finish` / `unify` | 在 CIE Lab 空间对 `12×12` 网格统计排除高光/红斑干扰的鲁棒主肤色，平滑对齐脸颈体低频色调后精确加回 `pore = deoiled - fine` 原生毛孔层 |
| `s4_skin_tone.wgsl` | `main` / `curves_only` | 串联美白、红润、色温、色调四组 3D LUT（牙齿与保护区自动豁免）、ProPhoto RGB 宽色域透亮感曲线，以及带 6–7 步二分法色域防溢出的 Oklab 双向肤色明度调节（高光软上限 `≤ 251.7/255`） |

---

## 3. 五组高难部位双阶段 / 多视角协同神经网络

针对大视野结构理解与高频纹理保真矛盾突出的五类高难部位，引擎采用多网串联与几何路由协同架构：

| 协同管线 | 阶段一（门控 / 引导 / 粗塑） | 阶段二（条件修复 / 保护 / 精修） | 核心解耦机制与安全护栏 |
|---|---|---|---|
| **服装去褶金字塔** | `clothes_wrinkle_guide.onnx`（256 对齐动态输入 `t12` → 三通道折痕引导 `t52/t78/t92`） | `clothes_wrinkle_repair.onnx`（512 对齐原图 `t26` + `1/8` 引导 `t98` → 修复图 `t109`） | 先逆缩放再求字节差值；高斯金字塔低/高频分解独立控制粗折痕与细皱，支持上下装四滑杆分控，完整保留纽扣、织物纹与印花 |
| **AI 双眼皮生成** | `eyelid_remover.onnx`（`[1,3,512,512]` → 抹除原生杂乱多层眼皮褶皱，缓存干净底图） | `eyelid_generator.onnx`（`[1,3,256,256]` + `3 px` 四次多项式引导曲线 `guide` → 褶皱残差） | 眼轴旋正与观察者右眼水平镜像规范化；6 款式参数化弧线 + 上睑亮度自适应增益；切换款式免重跑第一阶段，巩膜/虹膜/眉毛硬归零 |
| **佩戴门控眼镜祛反光** | `glasses_gate.onnx`（`[1,3,256,256]` → 5 维佩戴概率 `scores [1,5]`） | `glasses_glare.onnx`（`[1,3,384,768]` 双眼横带 → `1ch` 掩码 + `3ch` 去炫光色） | 仅透明镜片（`CLEAR`）放行，裸脸与墨镜绝对零触发；`apply_yjfg_target_pupil_gate` 对亮度 `< 0.22` 的瞳孔核心强制禁止负向压暗 |
| **祛眼袋与保卧蚕** | `eye_bag.onnx`（`B=1/2` 批量 `[B,3,384,512]` → 修复色 `t41` + 眼袋概率 `t15`） | `eye_aegyosal_seg.onnx`（`[1,3,128,384]` 双眼中带 → 连续卧蚕概率图 `t28`） | 卧蚕概率经半径 25 平滑后按 $1 - \text{wocan\_keep} \cdot W$ 动态衰减眼袋混合权重，消除泪沟阴影而不削平笑眼卧蚕 |
| **多视角下颌线与颈颌双网** | 正脸 `jawline_front`（`768×512`）/ 侧脸 `jawline_side`（`512×768`）；前置 `double_chin_fold`；`neck_wrinkles_coarse`（`768×640`） | 侧脸串联 `jawline_side_hd`（`512×768`）；后置 `double_chin_shadow`；`neck_wrinkles_detail`（稀疏 `128²` 批推理） | 按 `|yaw| > 0.22` 自动分流正侧脸下颌网；双下巴折痕抹除与颌下阴影重塑前后夹持下颌线阶段；颈纹按 `12×10` 路由热图 `t18 > 0.01` 稀疏批调度 |

### 3.1 五组协同管线关键机制拆解

#### 3.1.1 双阶段服装去褶金字塔（`rust/pm-ai/src/clothes_wrinkle.rs` & `cascade.rs`、`features/clothes.rs`）

连通域扫描先定位衣物主体有效框（宽高比 `> 2:1` 时自动左右二分切块以维持引导分辨率），`guide` 网络提取结构折痕并投影至全图 `1/8` 网格；`repair` 网络在 `1024` 尺度联合原图与 `1/8` 条件图生成无褶图像。为杜绝插值抹平织物纱线，`repair_roi` 先将网络输入与预测分别按面积滤波逆缩放回原图尺寸后再求 `i16` 字节差值 $\Delta_{\text{full}}$；最终在 `compose` 中利用高斯金字塔低频差 $\Delta_{\text{low}}$ 实施整数频段合成：

$$c_{\text{out}} = \operatorname{round\_even}\!\left(\frac{255\, c_{\text{src}} + w_{\text{coarse}}\,\Delta_{\text{low}} + w_{\text{detail}}\,(\Delta_{\text{full}} - \Delta_{\text{low}})}{255}\right)$$

当粗细权重相等时低频项在代数上精确抵消；结合 `FineSemantic::{UpperCloth, LowerCloth}` 实现上装与下装四滑杆独立分控，并对任何遮挡人物的皮肤、面部与头发像素执行跨槽位一票否决。

#### 3.1.2 双阶段 AI 双眼皮（`rust/pm-ai/src/eyelid_v2.rs`、`features/eyelid_v2.rs` & `rois/face_eye.rs`）

```text
单眼原图裁片 ──► Stage 1 eyelid_remover [1,3,512,512] ──► 按人脸缓存干净上睑底图 tile_clean (256x256)
                                                               │
6 款式 + 内外眼角滑杆 ──► 四次多项式拟合 3px guide [1,1,256,256] ──┴──► Stage 2 eyelid_generator ──► 亮度自适应增益 & 眼球硬排除
```

前置几何门控自动跳过极端侧脸（`|yaw| > 55°` 或鼻颌双侧不对称度 `> 0.72`）与遮挡闭眼（轮廓可见度 `< 0.50`），由 `eye_axis_in_output` 旋正眼轴方向（单眼 ROI 通路对观察者右眼执行 `is_viewer_right_eye` 水平镜像规范化后再逆翻转残差）。第一阶段 `eyelid_remover` 在 `512²` 空间抹除原生杂乱多层褶皱并按人脸缓存干净 `256²` 上睑瓦片 `tile_clean`；用户在平扇、开扇、平行、欧式、新月、单眼皮 6 种款式及宽度/长度/内外眼角高度滑杆间切换时，仅在内存即时拟合带 Tikhonov 正则的四次多项式 `3 px` 引导线并运行轻量 `256²` `eyelid_generator`，依据上睑中位高光亮度 `v_luma` 自适应标定引导幅度与输出增益，并通过语义掩码与眼球轮廓多边形双重归零确保巩膜、虹膜与眉毛 `100%` 零侵入。

#### 3.1.3 佩戴门控眼镜祛反光（`retouch_endpoint/glasses.rs`、`features/glasses.rs`、`refiners/face_eyes.rs`）

```text
256x256 对齐人脸 ──► glasses_gate [1,5] ─┬─ NONE / SUNGLASS ──► 绝对零触发短路退出 (0 ORT 修复开销)
                                         └─ CLEAR (透明镜片) ──► 768x384 眼带 glasses_glare [1ch aux + 3ch rgb]
                                                                       │
                                      GlassesGlareRefiner + apply_yjfg_target_pupil_gate (luma < 0.22 暗瞳负残差归零)
```

`RetouchEndpointModel` 在同一模型池槽位内共管分类器 `glasses_gate.onnx`，对 `256²` 对齐人脸预测 5 维佩戴分布，仅当最高概率类别为透明镜片（`CLEAR`）时才裁剪 `768×384` 双眼横带执行 `glasses_glare.onnx`，墨镜（`SUNGLASS`）与裸脸（`NONE`）直接短路退出，实现无眼镜裸脸绝对零误触发。为防止去炫光负残差在跨尺度重采样后压暗深色瞳孔，系统在 ROI 空间（`GlassesGlareRefiner`）与目标画布回贴入口（`apply_yjfg_target_pupil_gate`）实施双重暗瞳硬护栏：凡位于虹膜掩码（`iris > 0.10`）或瞳孔核心圆（`0.62 * eye_radius`）且原图亮度 `< 0.22` 的像素，一切负向变暗残差强制清零；同时保护非彩色高亮度天然白色眼神光（`max - min <= 24` 且 `min >= 180`），仅精准剥离绿/紫镀膜炫光。

#### 3.1.4 祛眼袋与卧蚕保护双模型（`retouch_endpoint/qyd.rs`、`features/qyd.rs`）

在 `1024²` 194 点配准画布上将左右眼下窗打包为单次 `infer_qyd` 批推理（含 `4 px` 有效包围盒紧致裁剪与边缘斜坡羽化），同时在 `384×128` 双眼中带独立运行 `infer_wocan_seg` 获取连续卧蚕概率图 $W$（经半径 25 盒式平滑）。合成时按 $\alpha = m \cdot g \cdot (1 - \text{wocan\_keep} \cdot W) \cdot q$ 动态保护卧蚕隆起带，彻底消除泪沟与眼袋阴影而不损失笑眼立体感。

#### 3.1.5 多视角下颌线与颈颌双网（`jawline.rs`、`sxb_v2.rs`、`jw_v6.rs`）

```text
DoubleChin (double_chin_fold [1,5,384,576] 2D-EDT 抹折痕)
   └──► JawlineEnhance ─┬─ |yaw| <= 0.22 : jawline_front (768x512)
                        └─ |yaw| >  0.22 : jawline_side (512x768) ──► jawline_side_hd (512x768 + 30px 鼻根渐隐)
           └──► DoubleChinShadow (double_chin_shadow [1,5,384,576] 重塑紧致颌下阴影)
```

- **偏航角三路下颌线**：`features/jawline/geometry.rs` 在 `1536²` 配准空间计算鼻尖相对双眼连线的归一化偏航比 `yaw`：正脸（`|yaw| <= 0.22`）裁剪下半脸运行 `768×512` `jawline_front`；侧脸（`|yaw| > 0.22`，朝右时水平镜像对齐）裁剪侧颌区至 `512×768`，依次串联 `jawline_side` 粗塑与带鼻根高度 `30 px` 顶部渐隐的 `jawline_side_hd` 高清精修；
- **前后夹持双下巴双网**：拆分为 `JawlineEnhance` 前置的 `DoubleChin`（`double_chin_fold.onnx` 抹除皮下折痕）与后置的 `DoubleChinShadow`（`double_chin_shadow.onnx` 重塑紧致颌下阴影），其 `[1,5,384,576]` 输入的第 4 通道通过 Felzenszwalb 精确二维欧氏距离变换编码未编辑下巴核心距离场；
- **稀疏路由颈纹双网**：`jw_v6` 在下移 `0.18 * fh` 的旋正 `1536×1280` 颈部画布上先以 `768×640` 运行 `neck_wrinkles_coarse` 获取低频残差与 `12×10` 路由热图 `t18`，仅筛选 `t18 > 0.01` 的活跃 `128×128` 高清瓦片打包为单次动态 Batch 调用 `neck_wrinkles_detail`（权重仅 `269 KB`），兼顾深颈纹彻底抚平与低算力开销。

### 3.2 唇齿、发丝与手足躯干专项能力矩阵

| 部位域 | 专项阶段与模型标识 | 几何配准、链式协同与解剖保护护栏 |
|---|---|---|
| **唇部与牙齿** | `lip_wrinkles`（`cw_v6.rs`）、`teeth_repair`、`teeth_blemish`、`teeth_edge`（`teeth.rs`） | 去唇纹按高宽比自适应 `512×384` / `512×512` 画幅；AI 补牙设 `≥ 12` 代理像素闭口守卫；去牙渍与牙齿齐整采用 64 倍数动态 `RGB8` 横带链式传递，源与目标双端校验 `Teeth + OralCavity >= 0.5` 且唇/皮肤 `< 0.5` 严防染唇 |
| **发丝七维精修** | `hair_smooth_{coarse,detail}`、`hair_flyaway`、`hair_strand`、`hair_gray`、`hair_part`、`hair_gloss`、`hair_col_{pos,neg}` | 发丝柔顺串联 `448²` 粗网与 `384²` 细节网（自适应 `hair_smooth_detail_zero` 零点）；人物表面碎发 `HairStrandRefiner` 对头发掩码做 `2..4 px` 形态学腐蚀，仅清除横跨脸颈衣物的 `1–7 px` 游离碎发，确保 `≥ 9 px` 实心刘海零模糊 |
| **手足与躯干** | `hand_veins`、`foot_veins`、`stretch_marks`、`tattoo_remove`、`clavicle_enhance`、`armpit_fold`、`body_blemish{,_deep}`、`plump`、`makeup_removal` | `foot_veins` 禁用 `Gpu512` 以保留原生分辨率鞋履排除与人物归属门控；`clavicle_enhance` 优先锚定 COCO 肩部关键点 `kps[5..=6]` 且裸露胸颈皮肤 `< 2%` 自动跳过；`armpit_fold` 由 `FuruRefiner` 约束腋下副乳过渡 |

---

## 4. 全局妆容保护回滚与 GPU 程序化美妆/眼神光管线（S6）

### 4.1 组边界一次性 `MaskBlend` 妆容回滚与 L3 线性光调色传递

若在十余个面部祛瑕、去皱与磨皮阶段内部逐一乘算 `(1 - makeup_mask)`，不仅会导致半透明腮红与眼影下方的皮肤瑕疵无法被清理，更会在多阶段级联中对彩妆边缘造成重复乘法衰减。`rust/pm-sdk/src/retouch/makeup_protect.rs` 与 `gpu_compose/execute.rs` 采用**组边界单次回滚架构**：

```text
[FaceBlemish .. FaceDeoil (MAKEUP_PROTECT_ANCHOR)]  ──► 单次 MODE_LERP_ENDPOINT (L1 原生彩妆回滚)
                                                               │
                                                               ▼
        [EyelidEnhance / EyeRedness / EyeWhiten / LipWrinkles / MakeupRemoval / Teeth*] (后置豁免执行)
```

- **语义与关键点混合保护场（`build_makeup_protect_proxy`）**：提取各人物槽位的 `FACE_PROTECTION` 语义通道（眼线、睫毛膏、眉毛、眼部、嘴唇与唇线）并执行 `3 px` 膨胀；随后在双眼正上方叠加高斯衰减眼影光晕（**严格截断于眼部水平中线 `ey` 之上**，绝不下溢抑制眼下 `EyeDarkCircles` 与 `EyeBag`），并在眼轴下方 `0.68 * inter_eye` 外侧颧骨处叠加腮红椭圆（避开泪沟黑眼圈带）。
- **单次提交 11 模式 GPU 合成与锚点回滚**：`retouch_composite.wgsl` 的 `composite_patch` 内置 11 种混合策略（涵盖 `MODE_BLEMISH_MULTIHEAD`、`MODE_BODY_NEUTRAL_GRAY_SAT`、`MODE_WOCAN_KEEP`、`MODE_SXB`、`MODE_FLW_LEFT_RIGHT`、`MODE_QHQ_PROTECT`、`MODE_CLOTHES_TOP_BOTTOM` 与 `MODE_LERP_ENDPOINT` 等）。当 `EXEC_ORDER` 抵达锚点 `StageId::FaceDeoil` 时，`build_gpu_ops` 仅插入**唯一一次** `lerp_endpoint_op` 将 L1 原始彩妆无损混合回精修画面；而主动美眼、去唇纹与 AI 卸妆阶段均排布在锚点之后，绝不被回滚擦除。

> [!TIP]
> **L1 / L2 / L3 零重推实时调色传递（`transfer_l3`）**：当精修（L2）与全局/局部调色（L3）同时开启时，`retouch_composite.wgsl` 的 `eval_transfer_l3` 在线性空间计算调色增益比 `(l3 + eps) / (l1 + eps)`，对大变动精修区（如祛深痣或碎发消除）启用双环 16 邻域干净像素加权平滑（`use_clean_nb`）防止伪影放大，并完整保留 `> 1.0` HDR 高光余量，使曝光、白平衡与曲线拖动全程免重跑任何 AI 阶段。

### 4.2 S6 实时 GPU 程序化美妆、双环去红血丝与三角网格眼神光

在 L2 AI 精修层之上，核心渲染计算图的 S6 阶段（`rust/pm-gpu-engine/src/shaders/{s6_eyes.wgsl, s6_eyelight.wgsl, s6_cosmetics.wgsl}`）以零推理延迟实时执行光学级美妆渲染：

- **分槽位亮眼与双环鲁棒去红血丝（`s6_eyes.wgsl`）**：`eye_roi` 采样每只眼睛专属的 `200×200` `RGBA8` 局部权重图（`R`=眼神光、`G`=眼裂羽化、`B`=瞳孔圆盘、`A`=门控），严格绑定人物槽位 `owner` 杜绝多人合影跨人串扰，并对窄小眼裂自动补偿边缘对比度；`brighten` 对巩膜与虹膜分别施加提亮曲线、自适应半径非锐化掩模（USM）与瞳孔 3D 饱和度 LUT；`remove_red` 在纯巩膜区（`iris < 0.35`）通过内外双环 16 采样点统计干净巩膜参考色 `ref_rgb`，精准压制突兀血丝（`vein_red`）并保留自然暖白底色。
- **72 三角形虹膜网格眼神光（`s6_eyelight.wgsl`）**：`eyelight` 核先通过 24 顶点眼裂多边形奇偶射线包含测试（`lid_mask`）实现眼裂外硬归零与上睑遮挡自然裁切，再遍历 49 顶点、72 三角形的 `IrisMesh` 计算重心坐标 UV，依据屏幕空间偏导自适应选择 Mipmap `lod`，在着色器内按需即时重建旋转、水平镜像与双线性采样（零全图变形中间纹理分配），将眼神光贴合于眼球曲面。
- **4 人物姿态投影修容与五官彩妆（`s6_cosmetics.wgsl`）**：利用每槽位 `2×3` 姿态仿射矩阵 `pose_at` 将画布坐标投射至 `128×128` 多层修容/眼影图集，以 `softlight` 柔光公式渲染高光阴影修容与眼窝立体感；按序串联眼妆、眉妆与唇妆 3D LUT（唇部掩码显式扣除 `PM_SEM_TEETH` 与 `PM_SEM_ORAL_CAVITY` 防口红染牙），以及带暗部口腔阴影守卫与高光防过曝守卫的实时牙齿美白提亮；零贡献像素精确原样写回源纹理，维持场景线性精度零损耗。

---

## 5. 工程权衡与安全护栏汇总

| 工程维度 | 架构选择 | 解决的核心隐患与安全护栏 |
|---|---|---|
| **滑杆交互 vs. 显存预算** | 缓存满强度（`degree = 100`）端点残差，剥离自身强度出缓存键 | 拖动 57 路强度或子滑杆全程零 ORT 推理，由 `retouch_composite.wgsl` 单次 GPU 提交微秒级混合 |
| **多阶段级联 vs. 局部塑形** | 6 位 `DomainMask` 拓扑波次 + 7 区 `WarpZoneMask` 解剖足迹 | 异域阶段并发且失效隔离；局部五官微调不触发非交叠域模型重推；拖动液化走 `≤ 20 ms` 相对网格变形快径 |
| **软掩码过渡带保真** | 网络输入端保留完整自然背景上下文，仅单次软掩码条件化 | 严禁网络内外二次乘算软掩码（`neutral_gray::degree_ratio` / `MODE_MASK_SUPPORT_ONLY`），仅在 `mask == 0` 处逐比特直通 |
| **误触发与暗部解剖保护** | 前置分类门控 + 目标分辨率亮度/地标双重硬否决 | `glasses_gate` 保证裸脸绝对零触发；`apply_yjfg_target_pupil_gate` 防深色瞳孔压暗；祛痣/双眼皮硬排除鼻孔、巩膜与睫毛根 |
| **磨皮去瑕 vs. 彩妆留存** | `MAKEUP_PROTECT_ANCHOR` 组边界一次性 `MaskBlend` 回滚 | 消除逐阶段乘算导致的彩妆重复衰减；眼影光晕截断于眼轴中线之上，保护腮红/眼影同时不削弱祛黑眼圈、祛眼袋与后置美眼 |
| **预览吞吐 vs. 原生精度** | 常规 `512²` 阶段走 `Gpu512` 图集直合；精密配准阶段走原生字节域 | 双眼皮、双中性灰、颈纹、服装去褶、下颌线与足部青筋显式 `disable_gpu512()`，确保 Umeyama 配准与鞋履/解剖门控零精度退化 |
| **无脸退化与着色器兜底** | `RetouchStageCapability::allow_gpu_fallback` + `prune_faceless_retouch` | 无脸背影照自动剪枝纯面部阶段；`BodySkinUnify`、`FaceDeoil`、`EyeWhiten`、`EyeDarkCircles` 与双中性灰支持透明切换至 S3/S6 原生 WGSL 通路 |

> [!NOTE]
> **确定性审计与可追溯追踪（`portrait_trace` & `StageExecutionRecord`）**：每次精修请求都会为全部 57 个阶段记录 `StageExecutionRecord`（记录实际执行提供者 `Cuda` / `CoreML` / `DirectML` / `Cpu` / `Cached` / `Identity`、拓扑波次号及局部/全局覆盖范围 `StageCoverage`），确保预览、分块导出与回归评估具备逐阶段可核验的执行合同。

---

## 6. 延伸阅读

- [工作区原生架构与多级缓存总览](architecture.md)
- [多人语义解析、角色路由与蒙版系统](multi-person-and-masking.md)
- [场景线性 GPU 渲染管线与受限显存分块导出](gpu-rendering-and-export.md)
- [面部与全身几何液化塑形引擎](geometric-sculpting-and-liquify.md)
- [跨进程缓存、显存分级治理与离线智能选片](caching-vram-and-culling.md)
- [模型训练算法、架构与工程方法论](model-training.md)
- [模型训练入口、公开数据指引与逐模型说明](../../ml/README.md)
