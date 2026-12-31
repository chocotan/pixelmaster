# 多模型推理管线架构

PixelMaster 的 AI 推理管线由 `pm-sdk` 负责依赖解析与资源编排、`pm-ai` 封装 ONNX Runtime（ORT）执行适配器、`pm-gpu-engine` 完成最终像素合成。整体遵循**按需依赖反推（demand-driven dependency resolution）**：前端与队列只提交当前编辑参数（`AdjustParams`）与工具请求，SDK 反推所需的分析范围和精修阶段，优先命中内容缓存，仅为未命中且就绪的节点申请显存预算与 ORT 会话。

模型相对路径、字节长度与 SHA-256 校验值均以仓库配置文件为唯一权威来源，正文不重复抄录摘要：

- 模型键与路径映射：[config/model-paths.json](../../config/model-paths.json)
- 基础模型与发布清单：[config/model-manifest.json](../../config/model-manifest.json)
- 本地精修引脚清单：[config/local-retouch.json](../../config/local-retouch.json)
- 发布包拉取、伴生文件安装与完整性审计：[scripts/fetch-release-models.py](../../scripts/fetch-release-models.py)

---

## 1. 核心架构原则与职责边界

### 1.1 四层正交抽象

管线将功能意图、权重契约、运行实例与推理缓存彻底分离，避免用单一“已加载”标记混淆显存驻留与结果复用：

| 抽象层 | 职责定义 | 典型机制与复用边界 |
|---|---|---|
| **功能意图** | 用户调节参数（`AdjustParams`）或工具命令，仅表达目标效果 | 单滑块可触发多阶段模型；多控件也可共用同一推理输出仅改混合权重 |
| **权重契约** | 模型路径、外置权重、张量形状/通道 ABI 与 SHA-256 校验和 | 由 `ModelCatalogSnapshot` 解析，在创建 ORT Session 前完成完整性验证 |
| **ORT 运行实例** | 进程级受托管的 `ort::Session`，绑定实际 EP、设备与优化选项 | `ModelManager<T>` 以 `ModelKey` 索引，在切图、前台预览与独立导出间共享 |
| **缓存推理节点** | 特定原图、区域、上游输入与权重组合下的不可变计算产物 | 如 `PhotoAnalysis`、`RetouchRuntime` 阶段输出、`Sam2Embeddings`；改混合强度不重跑 ORT |

```text
pm-desktop（视图交互 / 后台准备 / 导出队列）
  └─▶ pm-sdk（需求反推、ModelManager、GlobalGpuBudgetCoordinator 与缓存服务）
        ├─▶ 缓存命中 ──▶ 直接借用 PhotoAnalysis / 精修阶段产物 / Sam2Embeddings
        └─▶ 缓存未命中 ──▶ pm-ai（ORT 动态库、EP 降级、张量编解码与模型适配器）
                              └─▶ 产物校验并发布 ──▶ pm-gpu-engine（wgpu 实时合成）
```

### 1.2 实例身份与需求反推

- **`ModelKey` 九元组隔离（`pm-sdk/src/runtime/model_manager/key.rs`）**：
  - 每个托管会话由 `preset_key`、`actual_model_sha256`、`external_weights_sha256`、`runtime_digest`、`ep`、`device_uuid`、`tiling_mode`、`precision` 与 `session_options_hash` 唯一标识；
  - GPU 设备重置时递增设备代次（`device_generation`），由 `unload_stale_device_generation_analysis_models` 与 `retire_idle_analysis_models` 安全回收失效会话。
- **按参数反推分析范围（`pm-sdk/src/session/analysis.rs`）**：
  - `BodyShapingDemand::from_params` 检查美体几何参数：无美体滑块时仅请求 `AnalysisScope::Base`；
  - 启用全身美体（`body_slim` / `body_slim_inc`）或局部美体（`slim_arm` / `thigh` / `calf`）时升级至 `AnalysisScope::Full`，并由 `validate_explicit_body_shaping_demand` 强制校验对应权重与材料完备性。

### 1.3 坐标空间与对齐约定

所有分析与精修中间产物均携带显式坐标空间与仿射元数据，不以缓冲区宽高相等推定空间一致：

| 空间 | 坐标系定义与变换关系 |
|---|---|
| **源图空间（Source）** | 解码并应用方向后的全分辨率像素坐标；`PhotoAnalysis.context` 中人脸框、194 点关键点与 COCO-17 姿态均缩放并存储于此空间 |
| **分析代理（Proxy）** | 长边不超过 `2048px` 的等比缩放图；语义库（`local_tone_bank`）、`face_mask_rgba`、`hat_mask` 与 `fine_masks` 按代理坐标对齐 |
| **模型输入（ROI / Letterbox）** | 分析与精修按各自契约构造裁片（等比 letterbox、16 倍数填充或 142/194 点仿射模板框），推理输出先去填充再逆映射回代理或源图空间 |
| **流场与网格（Flow / Grid）** | `FaceFlowField` 与 `BodyShapingFlowField` 显式携带 `flow_from_source`（2×3）及 `source_from_flow`（2×2 线性逆变换），位移向量仅随基底旋转缩放 |

会话生命周期、视口预览与导出队列如何驱动本管线，见 [原生工作台：照片会话、预览与工具接入](ui-sessions.md)；RAW 管线时序基准见 [一期验收方法与 RAW 时序基准](phase-one.md)。

---

## 2. 四大运行时模型域

### 2.1 场景与人像分析池（`pm-ai` / `pm-sdk`）

分析池由 `pm-sdk/src/runtime/analysis_models.rs` 通过进程共享的 `SharedAnalysisModels`（`ModelManager`）托管。分析代理图长边上限为 `2048px`，按需执行 `Base` 或 `Full` 两个范围（`Full` 覆盖 `Base`），全部几何与掩码产物映射回统一的源图或代理坐标系：

| 配置键 | 范围 | 核心张量契约与产物 | 精度与加载策略 |
|---|---|---|---|
| `scrfd` | `Base` | 人脸框、置信度与 5 点定位，用于人脸裁切与人物关联 | 必选，默认 FP32 |
| `person_detector` | `Base` | D-FINE-S（`640×640` RGB，300 queries），人物边界框检测 | 必选，`strict_fp32`（禁 TF32） |
| `pose_topdown` | `Base` | RTMPose-M Top-Down SimCC（`256×192`，微批 1–4），COCO-17 关键点与可靠性分 | 必选，`strict_fp32`（禁 TF32） |
| `pm_landmark_142` | `Base` | Stage-1：`1.48×` 人脸框缩至 `192×192` → 142 点 + 逐点可见度 + 3D 欧拉姿态 | 必选 |
| `pm_landmark_ext52` | `Base` | Stage-2：33 点下颌轮廓 Umeyama 对齐至 `128×128` → 52 点额头/发际线/太阳穴/颅顶 | 必选，与 Stage-1 合并为 194 点 |
| `face_parser` | `Base` | `1.6×` 人脸方框 `512×512` → 26 通道（22 主语义类 + 4 独立辅助通道） | 必选，整理为 15 路软语义面 |
| `body_parser` | `Base` | DINOv2-Small/DPT（`1024×768` letterbox）→ 29 类语义 + 4 任务校准 logits | 必选，`strict_fp32`（禁 TF32） |
| `face_fluency_flow` | `Base` | `256×256` 对齐人脸 RGB + 皮肤掩码 → 2ch 反向位移场（配对齐模板） | 可选，脸部轮廓流畅度使用 |
| `body_condition` | `Full` | 逐脸 2 类美体路由预测（有脸且未开孕妇保护时供全身美体选路） | 可选，显式美体按需强制校验 |
| `body_shaping` | `Full` | `256×256` 全身 3 条件 F32 反向位移场（`body_slim` / `body_slim_inc` 依赖） | 可选，显式美体按需强制校验 |
| `body_shaping_local` | `Full` | 逐人矩形 11 类独立局部美体掩码（`slim_arm` / `thigh` / `calf` 依赖） | 可选，显式美体按需强制校验 |

#### 关键子管线机制

1. **194 点两阶段关键点（`pm-ai/src/landmark.rs`）**：Stage-1 对 SCRFD 框外扩 `1.48×` 回归 142 点面部坐标、遮挡可见度及 3D 头部欧拉姿态；Stage-2 基于 33 点下颌轮廓计算 Umeyama 相似变换对齐至 `128×128`，回归 52 个颅顶、发际线与太阳穴扩展点，逆映射后合并为 194 点坐标，统一服务精修模板对齐、脸型塑形与器官保护。
2. **26 通道面部解析（`pm-ai/src/parser.rs`）**：在 `512×512` 裁片上同时输出 22 个主语义类与 4 个独立叠加辅助头（睫毛、鼻孔、胡须、其他皮肤），合成 15 路软语义面——拆分独立眼白与虹膜，将帽子独立写入 `hat_mask` 并在颈部皮肤中排除项链，防止变形与磨皮拖拽饰品。
3. **DINOv2-Small 人体解析与多人实例切分（`body_parser.rs`、`garment.rs`、`instance_partition.rs`）**：
   - **双契约输入校验**：`BodyParser::from_session` 自动识别标准 29 类 + 4 任务 Platt 校准头（`rgb [1,3,1024,768]` → `semantic_logits [1,29,512,384]` + `task_logits [1,4,512,384]`，4 任务依次为 `BodySkin`/`Clothes`/`Hair`/`Person`）及 `Clean30` 框先验契约（`rgb_prior [1,4,512,384]` → `semantic_logits [1,30,512,384]` + `owner [1,1,512,384]`）。
   - **单人小主体自动缩放（`<35%` 面积阈值）**：单人照主体面积足够大时直接全图推理，零裁切损失；当单个 D-FINE 人物框及关联衣物框占全图面积均 `< 35%`（且边长 `>= 16px`）时，自动放大至 `parse_slot_crop`（外扩 `8%` 基础边距），让远景小人像的 29 类细粒度解剖结构获得完整输入分辨率。
   - **四边越界扩展重解析（`garment.rs`）**：检查首轮裁片 `clipped_edges`（上/左/右边缘人像前景或下边缘衣物是否持续贴边截断）；命中时通过 `expanded_rect` 按越界方向单次扩展 ROI 重新解析并融合，完整覆盖坐姿拖尾裙、宽大礼服、头饰与伸展四肢。
   - **测地线多人实例归属（`instance_partition.rs`）**：多人场景（`>= 2` 有效裁片）在最长边 `512px` 的工作网格上，以各人物槽的人脸内部与 COCO-17 骨骼连线为多源种子运行 Dijkstra 测地线划分；对背景间隙施加高势垒（`BG_BARRIER_COST = 2500.0`）阻断跨背景误连，并叠加 RGB 边界与皮/衣跃变权重切分相邻人物。
   - **密集/稀疏语义槽 ABI（`pm-render-contract/src/semantics.rs`）**：每槽固定 17 通道 `LocalToneSemantic`（`WholePerson`、`Clothes`、`AllSkin`、`FaceSkin`、`BodySkin`、`Hair`、`Brows`、`Eyes`、`Lips`、`Teeth`、`Mouth`、`Background`、`AllFace`、`NeckSkin`、`OralCavity`、`EyeWhite`、`Iris`）与 20 类 `FineSemantic` 细部位掩码（左右脚/手/小臂/小腿/鞋/袜/大臂/大腿、躯干、眼镜、上装、下装）。`<= 4` 人写入 68 通道密集页，超过 4 人自动切换 `ROI1` 稀疏目录，最高支持 `PERSON_SLOTS = 50` 逻辑槽。
4. **伴生语义与边界模型（`models/custom/`）**：随 `body_parser.onnx` 配套安装，按功能延迟加载：
   - `matting_refine.onnx`（`pm-ai/src/matting_refine.rs`）：`256×256` 分块边界抠图精修（`overlap = 32`，余弦羽化）；纯内部（`min_u8 > 245`）与纯外部（`max_u8 < 10`）瓦片 0 ms 跳过，仅对过渡边界瓦片合批推理；长边 `> 2048px` 时自动启用两阶段高分细化，供 AI 消除与局部蒙版复用。
   - `person_role.onnx`（`pm-ai/src/person_role.rs`）：`128×128` 对齐人脸分类 4 类角色（`Female` / `Male` / `Child` / `Elder`）与归一化年龄，驱动多人群像差异化保护与角色筛选。
   - `scene_pet_seg.onnx`（`pm-ai/src/scene_seg.rs`）：`512×512` letterbox → `256×256` 12 类场景与宠物分割（背景、天空、植被、建筑、水面、地面、道路、室内墙面、车辆、桌面食物、猫、狗），配合 Guided Filter 精修边缘，与人体语义正交。

---

### 2.2 本地人像精修池（`models/retouch/`）

本地精修池使用规范英文模型键，权重统一存放在 `models/retouch/`。通用端点由 `pm-sdk/src/retouch/model_pool.rs` 的进程级 `RetouchModelPool`（`ModelManager<RetouchEndpointModel>`）托管，多阶段专项模型在 `pm-ai` 内维护带文件摘要校验的独立会话槽。

#### 阶段编排、两级缓存边界与精确零掩码旁路

- **语义域 DAG 与变形隔离（`pm-sdk/src/retouch/registry.rs`）**：注册 57 个精修阶段（`StageId`），每个阶段声明 6 位像素语义域掩码（`DomainMask`：`FACE_SKIN`、`BODY_SKIN`、`EYE`、`TEETH`、`HAIR`、`CLOTHES`）与 7 位变形支撑区掩码（`WarpZoneMask`）。`RetouchSchedule` 据此分波：共享像素域的阶段严格按序级联实时像素，异域阶段彼此隔离缓存与失效；液化与美型仅使对应 `WarpZoneMask` 内的阶段重算。
- **两级缓存边界（`pm-sdk/src/retouch/render/stage_executor/mod.rs`）**：每个阶段拆分“几何与语义准备（`GeometryAndSemantics`）”与“上游像素推理（`OrderedUpstreamPixels`）”两层边界。调整下游混合强度或无关像素域时，ROI 与掩码准备及上游推理结果均直接复用。
- **4 通道 RGB+Mask 精确零掩码旁路（`pm-ai/src/retouch_endpoint/tensor.rs`）**：标准 4 通道 NCHW FP32 端点（16 倍数对齐填充）在解码校验路径强制执行**精确零掩码旁路**——凡 `mask == 0` 像素在裁剪与混合前必须与原始 `source` RGB 严格一致，杜绝非目标区域色偏或纹理漂移。

#### 单阶段常规端点分类速览（`pm-ai/src/retouch_endpoint/preset.rs`）

| 像素域 | 典型规范英文键 | 常见张量契约 |
|---|---|---|
| `FACE_SKIN` | `face_blemish`（6ch 多头）、`face_mole`、`face_wrinkles`、`lip_wrinkles`、`face_deoil`、`beard_shadow`、`beard_stubble`、`makeup_removal`、`plump`、`face_feature_lighting`、`face_contour_lighting`；`face_textured_smooth`（`384×320`, 4→4）；`face_skin_unify`（`768²`, 3→3） | 主力 `4→3`（`512²`）精确零掩码旁路；多头/无掩码端按预设 ABI 校验 |
| `BODY_SKIN` | `body_blemish`、`hand_veins`、`hand_neutral`、`foot_veins`、`stretch_marks`、`tattoo_remove`、`armpit_fold`（4→4）；`body_neutral_gray` / `clavicle_enhance`（`768²`, 4→4）；`body_skin_unify`（`512²`, 4→10 仿射头） | `4ch` RGB+Mask 局部 ROI 或分块推理，结合皮肤掩码精确隔离 |
| `EYE` | `eye_dark_circles`（`384²`, 4→3）、`eyelid_tape`（`512²`, 4→3）；`eye_redness` / `eye_whiten`（`256²`, 3→3） | 单眼无重叠 ROI 或对齐眼区裁片，兼顾卧蚕与虹膜保护 |
| `TEETH` | `teeth_blemish`、`teeth_edge`、`teeth_repair` | `4→3`（`512²`），配合牙齿与口腔内部软掩码边界保护 |
| `HAIR` | `hair_flyaway`、`hair_strand`、`hair_gloss`、`hair_gray`、`hair_part`、`hair_col_pos` / `hair_col_neg` | `4→3`（`512²`）；发色统一按滑块正负号分别路由正/负权重 |

#### 专项多阶段 / 多角色模型组

高复杂度人像与衣物精修由解耦的双阶段或多角色推理链协作完成：

| 功能组 | 模型文件 | 推理机制与阶段协作 |
|---|---|---|
| 中性灰磨皮（SkinDB V2） | `face_neutral_gray_flat.onnx`<br>`face_neutral_gray_stereo.onnx` | `768×768` 双模型：平面磨皮输出 4ch（RGB 残差 + alpha），立体磨皮输出 5ch（RGB 残差 + 五官/轮廓双权重），共用 `face_neutral_gray.template.bin` |
| 去颈纹 | `neck_wrinkles_coarse.onnx`<br>`neck_wrinkles_detail.onnx` | Coarse（`640×768`）输出 attention、clean RGB 与 `10×12` 稀疏路由热图，仅对超过阈值的 `128×128` 高清瓦片派发 Detail 模型 |
| 去双下巴 | `double_chin_fold.onnx`<br>`double_chin_shadow.onnx` | `384×576` 解耦两阶段：Pass 1（`Fold`）在下颌线增强前抹平褶皱，Pass 2（`Shadow`）在下颌线增强后重塑下颌阴影，配 `double_chin.template.bin` |
| 头发柔顺 | `hair_smooth_coarse.onnx`<br>`hair_smooth_detail.onnx` | `[-1, 1]` 归一化 4ch RGBG 输入：M0（`448×448`）预测基础色与透明度，M1（`384×384`）恢复发丝高频细节与辅助通道 |
| 下颌线增强 | `jawline_front.onnx`<br>`jawline_side.onnx`<br>`jawline_side_hd.onnx` | 按头部姿态路由三角色：正面单级（`512×768`），侧面两级（`768×512` 粗/高清）输出独立 mask 与 unclamped RGB 头，配 `jawline_enhance.template.bin` |
| 去眼袋与卧蚕保护 | `eye_bag.onnx`<br>`eye_aegyosal_seg.onnx` | `eye_bag`（`384×512`，动态批 1/2）输出独立 mask/RGB 双头；`eye_aegyosal_seg`（`128×384`）生成独立卧蚕概率条带用于保护合成，配 `eye_bag.template.bin` |
| 双眼皮增强 | `eyelid_remover.onnx`<br>`eyelid_generator.onnx` | Stage 1（`512×512`）清理原褶痕，Stage 2（`256×256`，RGB + guide）按引导线生成重睑，配 `eyelid_gen.template.bin` |
| 去眼镜反光 | `glasses_gate.onnx`<br>`glasses_glare.onnx` | `glasses_gate`（`256×256`）先做 5 类门控分类（归类为 `CLEAR` / `SUNGLASS` / `NONE`），仅命中透明镜片时触发 `glasses_glare` 修复 |
| 衣物去褶皱 | `clothes_wrinkle_guide.onnx`<br>`clothes_wrinkle_repair.onnx` | 动态尺寸 FP32 两阶段级联：`guide` 提取褶皱引导结构，`repair` 重建织物纹理，统一服务衣物粗/细褶滑块 |

#### 对齐模板与多人槽位隔离

- **规范对齐模板**：运行时利用 142/194 关键点将单人区域仿射投影至标准模板框，推理后再逆映射回源图，配套模板随主权重由 [scripts/fetch-release-models.py](../../scripts/fetch-release-models.py) 统一校验安装：
  - `models/retouch/*.template.bin`（9 份）：`double_chin`、`eye_bag`、`eye_dark_circles`、`eyelid_gen`、`face_deoil`、`face_neutral_gray`、`face_wrinkles`、`jawline_enhance`、`lip_wrinkles`；
  - `models/retouch/face_textured_smooth.template.json`（1 份）；
  - `models/custom/face_fluency_flow.template.bin`（分析域 1 份）。
- **多人槽位与角色路由**：
  - `pm-sdk/src/retouch/features/mod.rs` 按 `slot_faces[0..PERSON_SLOTS]` 严格隔离每位人物的 ROI、语义掩码与合成权重；
  - `pm-sdk/src/retouch/role_routing.rs` 结合 `PersonRole` 自动分类或手动覆盖（`Female` / `Male` / `Child` / `Elder`）与角色筛选器，为群体人像中不同主体分别施加保护与强度缩放，避免邻近人物串扰。

---

### 2.3 空间语义 AI 追色与线性 RAW AI 降噪

1. **离线空间语义 AI 追色（`ai_color_match` — `pm-ai/src/ai_color_match.rs`）**
   - **张量契约**：双路输入 `source` / `reference` 为 FP32 `[1, 3, 256, 256]` 显示域 sRGB `[0, 1]`（从引擎 RGBA-f16 经曝光肩部映射降采样）；输出 `delta_lut`（`[1, 17, 17, 17, 3]`，R-fastest `[b, g, r, 3]` 17³ 3D LUT 增量）与 `bilateral_grid`（`[1, 8, 16, 16, 12]` 局部双边仿射网格），封装为 `AiColorMatchData` 交由 GPU 管线全分辨率应用。
   - **恒等性与执行**：满足**自参照严格恒等**（`source == reference` 时输出零偏移）；模型轻量，固定在确定性多线程 CPU ORT（1–6 线程，Level 3 优化）运行，不抢占 GPU 显存。
2. **线性 Bayer RAW AI 降噪（`rawnind_bayer` — `pm-ai/src/denoise.rs`）**
   - **张量契约**：Session 私有执行器，经 `PreparedModelExecutor` / `OwnedModelExecutor` 接收 AOT 预处理的黑电平校准后未白平衡线性 Bayer RGGB 四平面瓦片 `[1, 4, 512, 512]` FP32，输出 `[1, 3, 1024, 1024]` FP32 相机空间线性 RGB，保留原始色域与采样相位，后续交由引擎执行白平衡与色彩处理。
   - **预检门禁（`pm-sdk/src/session/metadata.rs`）**：`raw_denoise_readiness` 在加载前校验 Linux wgpu 后端、RAW 源、有效 `cache_dir`、`rawnind_bayer` 权重及经物理 UUID 核实的 CUDA 设备（GPU 模式禁止静默退回 `PM_AI_CPU`）。
   - **其他清单条目**：[config/model-paths.json](../../config/model-paths.json) 与 [config/model-manifest.json](../../config/model-manifest.json) 另声明了可选的 `xtrans_fast` / `xtrans_best` 条目用于清单登记与完整性校验；当前 Rust RAW 降噪执行器仅接入 `rawnind_bayer`。

---

### 2.4 创意分割与智能消除工具（`pm-sdk/src/ai_remove.rs`）

AI 点选/框选分割、去杂物与一键去路人由独立于分析池的 `AiRemoveWorker`（持专属 `AiRemoveRuntime`）在 `pm-ai-remove` 后台线程无锁运行，完成后以短锁将修复补片（`AiInpaintPatch`）提交至会话历史，重放与导出直接消费已提交补片而不重复推理。

| 模型键 | 角色 | 输入/输出与协同逻辑 |
|---|---|---|
| `sam2_encoder` | SAM 2 Hiera-Tiny 视觉编码器 | 对当前工具输入图执行一次 `1024×1024` 编码，缓存 `Sam2Embeddings`（`high_res_feats_0/1` + `image_embeddings`）供同图反复提示复用 |
| `sam2_decoder` | SAM 2 Hiera-Tiny 提示解码器 | 复用已缓存 embedding，结合正/负点选或框选快速解码 `256×256` 二值掩码并投影回原图坐标 |
| `inpaint_lama` | Big-LaMa `512×512` 局部重建 | 用于 `Deep` 去杂物与去路人：配合反渗漏扩张（默认 `dilate_px = 14`）、向外羽化、主体保护掩码与可选 `MattingRefiner` 重建背景；`Fast` 模式走非神经网络自适应修补 |
| `depth_anything_v2` | Depth Anything V2 Small | `518×518` 单目相对景深（归一化 `[0, 1]`，近景趋近 `1.0`），结合共享分析池的 `person_detector`（消除模式检测多达 24 人）、面积比、拉普拉斯清晰度、居中度与人脸匹配区分主角与背景路人 |

---

## 3. 执行提供器（EP）选择、显存预算与回退

### 3.1 ORT 动态库加载与平台 EP 降级链（`pm-ai/src/session.rs`）

`pm-ai` 采用 `load-dynamic` 方式在首次建会话前解析并锁定唯一 ORT 动态库，优先级为：`configure_ort_library` 显式配置 → 环境变量 `ORT_DYLIB_PATH` → 可执行文件同级目录及 `models/onnxruntime-gpu/lib`、`onnxruntime-gpu/lib` → 系统默认库名（`libonnxruntime.so` / `libonnxruntime.dylib` / `onnxruntime.dll`）。Linux 下由 `ensure_ort_library_file` 校验 `/proc/self/maps` 映射 inode 指纹，保证缓存键与真实加载库一致。

**Auto 模式平台降级顺序**：

- **macOS**：`CoreML` → `CPU`
- **Windows**：与渲染器匹配的 `CUDA` → `DirectML` → `CPU`
- **Linux**：与 wgpu 渲染器物理 UUID 匹配的 `CUDA`（尊重 `CUDA_VISIBLE_DEVICES` 与 `PM_CUDA_DEVICE_ID`）→ 显式多卡备选（若开启）→ `CPU`

### 3.2 强制 CPU、显存预算与运行时环境变量

- **CUDA Arena 收缩与严格 FP32**：CUDA 会话注册共享 BFC Arena 分配器（`ArenaExtendStrategy::SameAsRequested`），每次推理经 `SessionRunExt::run_shrunk` 启用 `memory.enable_memory_arena_shrinkage` 归还闲置显存；标有 `strict_fp32` 的模型显式禁用 TF32（`with_tf32(false)`）。
- **显存准入与低显存保护（`pm-sdk/src/runtime/gpu_budget.rs`）**：分析池与精修池均向物理设备级 `GlobalGpuBudgetCoordinator` 登记 `ort_session_bytes` 驻留与工作区租约，高水位时触发空闲回收钩子卸载未借出模型；受限显存导出期间，`LowVramStandaloneCpuGuard` 将独立精修执行器临时切至 CPU，保障 wgpu 渲染显存。实际降级至 CPU 的会话绑定独立 `ModelKey`（追加 `actual-cpu-fallback`），不污染 CUDA 键槽。

| 环境变量 | 作用域与行为 |
|---|---|
| `ORT_DYLIB_PATH` | 覆盖 ONNX Runtime 动态库路径（优先级低于 `configure_ort_library`） |
| `PM_AI_CPU` | 设为 `1`（或非 `0`/`false`/`off`/`no`/空值）全局强制 CPU EP；CPU 线程数取逻辑核数一半并钳制在 `[4, 8]` |
| `PM_CUDA_DEVICE_ID` | 显式绑定可见 CUDA 设备序号；必须与渲染器物理 UUID 一致，不匹配时直接报错 |
| `CUDA_VISIBLE_DEVICES` | 控制可见 CUDA 设备列表；为空或 `-1` 时跳过 CUDA EP |
| `PM_DISABLE_CUDA_SHRINK` | 设为 `1` 关闭推理后自动 CUDA BFC Arena 收缩 |
| `PM_AI_CACHE_DIR` | 覆盖分析缓存与 `.ort` 图优化缓存根目录（不指定 `SdkConfig.cache_dir` 时生效） |

---

## 4. 缓存隔离与精确失效

缓存根目录依次按 `PM_AI_CACHE_DIR` → `XDG_CACHE_HOME` / `LOCALAPPDATA` → 用户 `.cache/pixelmaster/ai` 解析；SDK 会话也可通过 `SdkConfig.cache_dir` 指定隔离路径而不改动环境变量。

- **照片分析缓存（`pm-ai/src/analysis_cache/identity.rs`、`analyzer/node_cache.rs`）**：键融合 `MODEL_REVISION`、`AnalysisScope`、原图 SHA-256、当前生效分析权重集摘要（`modelset_key`）与 CUDA 启发式标记，并支持节点级 zstd 压缩与 SHA-256 校验落盘。
- **精修 `.ort` 图优化缓存（`pm-ai/src/retouch_endpoint.rs`）**：存放于 `<cache_dir>/optimized-retouch/<preset>-<hash24>.ort`，键绑定主图与外置权重摘要、实际 EP、CUDA 设备序号、渲染设备键与 ORT 动态库摘要；经 `.pending.ort` 临时文件与文件锁原子发布，受 **2 GiB LRU 配额**自动淘汰，损坏或不兼容 `.ort` 自动隔离并单次重建。
- **精修像素结果持久缓存（`pm-sdk/src/retouch/request_cache/identity.rs`）**：仅持久化 `ExactSettledPreview` 定稿结果，交互近似与导出私有分块不落盘。

| 变更事件 | 触发重算范围 | 保持复用的缓存 |
|---|---|---|
| 仅改调色、曝光、混合强度或蒙版显隐 | 仅对应渲染合成阶段（若强度进入网络或切换正负模型则重跑该端点） | 全部 `PhotoAnalysis` 与未受影响的精修推理输出 |
| 局部液化 / 脸型或美体几何调整 | 仅命中对应 `WarpZoneMask` 的精修阶段与受影响变形场 | 源域分析结果、无关 `WarpZoneMask` 阶段与手绘蒙版 |
| 变更某精修域参数（如眼部） | 仅同 `DomainMask` 下该阶段及有序后继 | 其余正交像素域（如头发、衣物、身体）的阶段产物 |
| SAM 2 新增点/框提示 | 仅重跑 `sam2_decoder` | 已缓存的 `Sam2Embeddings` 与已提交的修复补片历史 |
| 替换单个模型权重或切换 ORT / EP | 仅对应 `ModelKey` 会话、`.ort` 优化图及受影响分析节点后继 | 其余权重未变节点与源图解码缓存 |

---

## 5. 可选模型缺失时的优雅降级

管线明确区分必需依赖缺失与可选能力未安装，绝不将缺件伪装为零强度成功或静默替换语义不等价的算法：

- **必选 `Base` 分析模型缺失**：
  - `Session::capabilities()` 依据 `ModelCatalogSnapshot` 返回 `missing_models` 列表；
  - 曝光、调色、裁剪、几何校正与纯手绘蒙版保持可用，但依赖语义的人像/局部编辑与对应导出明确阻断并报告缺件。
- **伴生与增强模型缺失**：
  - `matting_refine.onnx` 缺失时自动回退至 RGB Guided Filter 边缘细化；
  - `person_role.onnx` 缺失时默认采用标准角色并保留手动角色覆盖；
  - `depth_anything_v2` 缺失时去路人继续运行并显式标记 `depth_used = false`，退回四维评分；
  - `glasses_gate.onnx` 缺失时按主去反光掩码路径兼容执行。
- **按需与独立域模型缺失**：
  - 美型模型（`face_fluency_flow`、`body_condition`、`body_shaping`、`body_shaping_local`）在未开启对应滑块时不加载、不报错，显式启用后强制校验；
  - `ai_color_match`、`rawnind_bayer`、SAM 2 / LaMa 或单个精修权重缺失时仅停用对应功能并给出明确提示，绝不将 `Deep` LaMa 修复静默降级为 `Fast` 修补。

模型训练源码、公开数据来源与单模型说明见 [ml/README.md](../../ml/README.md) 与 [公开文档索引](../README.md)。
