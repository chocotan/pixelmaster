# 模型训练算法、抗弱正例塌缩损失体系与双层闭环验收

PixelMaster Studio 的全本地 AI 推理体系覆盖**多人语义解析**、**像素级人像与服装精修**、**离线空间语义追色**以及**稠密几何位移场塑形**四大核心领域（整体运行时分层见[原生 Rust 架构设计](architecture.md)）。在消费级显卡乃至纯多核 CPU 环境下同时达成亚秒级交互延迟与商业影楼级成片画质，必须攻克三大工程难题：**实拍弱/小目标在稀疏背景梯度挤压下的幅值塌缩**、**高像素分块修图的统计量色偏与高频细节混叠**，以及 **CUDA / CoreML / DirectML / CPU 跨推理后端的浮点漂移与慢算子回退**。

为此，PixelMaster 摒弃“单一骨干套用全部任务”的粗放做法，建立起按物理本质分流的五类网络架构、防弱正例塌缩的分区复合损失、四桶分层配额采样、六表 SQLite 生命周期注册库以及双层实机上线门禁。

> [!IMPORTANT]
> **核心训练壁垒与现役生产指标速览**
> - **64 个现役自训生产模型全量算子卫生**：全部现役模型采用纯 FP32 张量 I/O 契约，导出计算图严格满足 `Erf = 0`、`BatchNormalization = 0`、`InstanceNormalization = 0`（像素级微瑕修图与位移场网络全程纯 FP32 权重且同时满足 `GroupNormalization = 0`），PyTorch 与 CPU ONNX Runtime 逐像素最大绝对误差 **`< 1e-4`**。
> - **肤色零偏色与掩码零区精确恒等**：5 档代表性肤色纯色平场逐通道全局均值漂移 **`DC <= 0.10 u8`**，掩码零区逐比特恒等直通（`zero_mask_max == 0.0`），彻底杜绝大面积磨皮、去油或肤色统一引发的发灰与色温偏移。
> - **架构分流与算子融合带来的数量级提速**：DINOv2-Small/DPT [`body_parser`](../../ml/models/body_parser/README.md) 消除 35 个 `Erf` 与 3 个残余 `BN` 后，6 线程 CPU 中位耗时由 `2887.57 ms` 降至 **`171.35 ms`**（提速 **16.8×**，主验收集 `mIoU 0.8517`）；26 通道 EfficientNet-B2 [`face_parser`](../../ml/models/face_parser/README.md) 6 线程 CPU 仅 **`22.0 ms`**（`mIoU 0.9183`）；48 基 `17³` LUT [`ai_color_match`](../../ml/models/ai_color_match/README.md) 仅 **`3.45 ms`**（代数结构级自参照误差 **`0.0`**）。
> - **抗实拍弱正例塌缩闭环**：通过“四桶分层配额采样（实拍弱/小正例固定占 **`20%–30%`**）+ **`0.5–3 u8`** 弱信号连续监督 + 静默区 **`>= 3 u8`** 越界铰链罚 + 每 4 轮 EMA 实拍幅值比早检”，从根源上杜绝“合成图高分但实拍轻微瑕疵漏修”。

---

## 1. 按物理本质分流的五类神经网络架构

不同视觉任务对空间感受野、高频相位保持与数值线性度的物理约束截然不同。训练体系依据任务物理本质将现役模型严格分流为五类架构范式，并统一收敛至零禁算子的确定性导出流水线：

```mermaid
flowchart TD
    Task["视觉任务物理本质分析"]

    Task -->|"区域语义 / 软蒙版 / 关键点"| P1["语义解析与精细抠图 (EfficientNet-B2 / DINOv2-DPT / FPN-DSNT)"]
    Task -->|"1-3 px 高频肤质 / 微瑕残差"| P2["全分辨率跳连残差网 (纯 FP32 PreAct ResUNet, 禁 GN/IN)"]
    Task -->|"大视野引导 + 纹理保护 / 门控"| P3["双阶段与多视角协同管线 (引导分频 / 佩戴门控 / 器官保护)"]
    Task -->|"双图色彩风格与局部影调迁移"| P4["离线空间语义追色 (共享 MobileNetV3 差分 + 17^3 LUT + 双边网格)"]
    Task -->|"解剖轮廓与肢体连续几何形变"| P5["稠密位移场与条件路由 (Umeyama-CoordConv / 14ch 骨架流 / 轴向注意力)"]

    P1 -->|"双头解耦 + Platt 概率校准"| Export["算子静态融合导出 (Conv+BN 折叠 / opset 17 单文件)"]
    P2 -->|"torch.where 零掩码逐比特直通"| Export
    P3 -->|"多模型级联与正交滑杆解耦"| Export
    P4 -->|"特征差分代数恒等 delta=0"| Export
    P5 -->|"正雅可比 det(I+grad u) 正定防折叠"| Export

    Export --> Verify["跨后端确定性校验 (Erf=0 / BN=0 / IN=0, PyTorch vs ORT 误差小于 1e-4)"]
```

| 架构范式 | 代表模型 | 核心结构特征 | 关键工程不变量 |
|---|---|---|---|
| **语义解析与精细抠图** | `face_parser`、`body_parser`、`matting_refine`、`person_role`、`scene_pet_seg`、`pm_landmark_{142,ext52}` | 轻量化预训练骨干 + 多尺度解码头（FPN / DPT / DSNT） | 互斥类与重叠细类分头、Platt 概率校准、小目标二次放大融合 |
| **像素级微瑕与高频残差** | `face_blemish`、`face_mole`、`face_wrinkles`、`face_deoil`、`face_textured_smooth`、`hair_flyaway`、`body_blemish` 等 | 纯 FP32 PreAct ResUNet / RegNet + SE + 空洞多尺度瓶颈 | 全分辨率 `in_RGB` 跳连、掩码零区精确直通、严禁 `GN`/`IN` |
| **双阶段 / 多视角协同** | `clothes_wrinkle_{guide,repair}`、`eyelid_{remover,generator}`、`glasses_{gate,glare}`、`face_neutral_gray_{flat,stereo}`、`eye_bag` + `eye_aegyosal_seg` | 引导分频 / 分类门控 / 器官保护双网级联 | 结构理解与高频纹理保真解耦、非目标区绝对零误触发 |
| **离线空间语义追色** | `ai_color_match` | 共享 MobileNetV3-Large 双流特征差分 + 48 基 `17³` 3D LUT + `8×16×16×12` 双边网格 | 代数结构级自参照严格恒等 `0.0`、CIE Lab 四维无级解耦 |
| **稠密位移场与条件美体** | `face_fluency_flow`、`body_condition`、`body_shaping`、`body_shaping_local` | Umeyama / `CoordConv` U-Net、骨架条件光流网、倒残差 + 行列轴向注意力分割网 | 正雅可比行列式防像素自交折叠、11 类局部肢体独立隔离 |

### 1.1 语义解析、精细抠图与 194 点几何基准

多人物身份归属与语义蒙版管线（详见[多人身份追踪与分层语义蒙版引擎](multi-person-and-masking.md)）由以下自训基座模型协同支撑：

- **26 通道面部语义解析（[`face_parser`](../../ml/models/face_parser/README.md)）**：基于纯 FP32 EfficientNet-B2 编码-解码架构（输入 `input [1,3,512,512]` ImageNet 归一化 RGB，输出 `output [1,26,512,512]`，体积 `33.38 MiB`，6 线程 CPU 中位延迟 `22.0 ms`，主验收集 `mIoU 0.9183`）。输出层采用 **22 + 4 双头解耦**：`0..22` 通道执行互斥 `softmax` 预测面部五官主类，`22..26` 通道执行独立 `sigmoid` 预测睫毛（`eyelash`）、鼻孔（`nostril`）、胡须（`beard`）与颈肩外延皮肤（`other_skin`），防止细碎重叠毛发或阴影结构在互斥归一化中被大面积皮肤淹没。仓库同时提供基于多尺度条状卷积注意力（MSCAN）与 FPN 的 22 类公开监督训练配方 [`train_face_parsing.py`](../../ml/train/train_face_parsing.py)。
- **29 类人体语义与四任务软蒙版（[`body_parser`](../../ml/models/body_parser/README.md)）**：采用 DINOv2-Small 视觉骨干与 DPT 多尺度解码头（纯 FP32 单文件 `93.29 MiB`），输入 `rgb [1,3,1024,768]` 等比 letterbox 归一化图像（补边色 RGB `[124, 116, 104]`），并行输出 29 类人体语义 `semantic_logits [1,29,512,384]`（见 [`goliath29_v1.json`](../../ml/config/body_parsing/goliath29_v1.json)）与 4 任务独立 `sigmoid` 蒙版 `task_logits [1,4,512,384]`（`BodySkin`、`Clothes`、`Hair`、`Person`，见 [`retouch_mask_v1.json`](../../ml/config/body_parsing/retouch_mask_v1.json)）。训练冻结后在独立验证集上拟合每任务的 **Platt 标定参数 `(a, b)`**（$p = \sigma(a \cdot z + b)$）并内嵌至 ONNX 元数据，由运行时逆回投至原图空间后统一校准。针对远景或多人合影，Rust 运行时（[`body_parser.rs`](../../rust/pm-ai/src/body_parser.rs)）对画面占比 `< 35%` 的人物自动按框放大二次解析，并经测地归属切分融回 4 人物语义槽位。
- **伴随细化与 194 点全头颅关键点**：[`matting_refine`](../../ml/models/matting_refine/README.md) 接收 `x [N,4,256,256]`（RGB + 粗前景概率引导）输出 `alpha [N,1,256,256]` 修补碎发与薄纱精细边界；[`person_role`](../../ml/models/person_role/README.md) 接收 `face_rgb [N,3,128,128]` 预测 4 类角色 `role_logits [N,4]`（女 / 男 / 儿童 / 老人）与连续年龄 `age_norm [N,1]`（6 线程 CPU `0.3 ms`）以驱动儿童保护策略；[`scene_pet_seg`](../../ml/models/scene_pet_seg/README.md) 接收等比补边 `rgb [1,3,512,512]` 并输出步长 2 的 `logits [1,12,256,256]`（天空、植被、建筑、水体、宠物猫/狗等 12 类，经逆补边与引导滤波边缘细化，6 线程 CPU `19.3 ms`）；[`pm_landmark_142`](../../ml/models/pm_landmark_142/README.md)（EfficientNet-B0 FPN + DSNT，`[1,3,192,192]` → `landmarks_142 [1,142,2]` + `visibility_142 [1,142]` + `pose_euler [1,3]`）与 `pm_landmark_ext52`（MobileNetV3-Large Umeyama 对齐 FPN + DSNT，`[1,3,128,128]` → `landmarks_ext52 [1,52,2]` 额头/发际线/颅顶扩展点）级联构成 194 点全头颅几何基准。

### 1.2 像素级微瑕与高频肤质残差网

面向祛斑祛痘、祛痣、去油光、质感磨皮、8 区统一去皱、眼部去红血丝与发丝清理等高频精修功能（运行时调度与合成详见[人像精修引擎](portrait-retouch-engine.md)），训练体系采用紧凑全卷积纯 FP32 **PreAct ResUNet / RegNet 残差编码-跳连架构**（见 [`train_retouch_v2.py`](../../ml/train/train_retouch_v2.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`masked_body_unet.py`](../../ml/train/masked_body_unet.py)）：

- **全局解剖上下文与全分辨率 `in_RGB` 跳连**：4/5 级下采样（1/32 瓶颈配 SE 通道注意力与 `dilation = 1 / 2 / 4` 多尺度空洞卷积）赋予网络覆盖全脸或躯干的解剖视野，避免将鼻孔、眼线或唇珠阴影误判为瑕疵；输出头采用无界线性残差（`residual_scale = 1.0`，零偏置极小方差初始化），兼顾初始恒等稳定与白发变黑、深折痕修复所需的大动态范围。四通道（`RGB + Mask`）网络输入端保留完整自然背景与五官上下文（严禁预先置黑），最浅层维持全分辨率 `in_RGB` 直连跳跃支路，并在输出端显式执行精确零掩码旁路：

```python
# 输入保留自然背景与五官上下文（不预置黑）；仅在掩码非零区叠加无界线性残差
# 掩码零区逐比特恒等直通 (zero_mask_max == 0.0)，避免软掩码内外重复相乘导致过渡带幅值衰减
rgb_in, mask = x[:, :3], x[:, 3:4]
feat_shallow = stem_fullres(x)              # 1x 全分辨率支路：保住 1–3 px 毛孔与发丝高频
residual = head(fuse(feat_shallow, unet_dilated_se(x)))  # residual_scale = 1.0, 零偏置小方差初始化
out = torch.where(mask > 0, rgb_in + residual, rgb_in)
```

> [!TIP]
> **单次掩码作用不变量**：训练与导出网络不在内部将预测残差乘以连续软掩码 $m \in (0, 1)$，而仅以 `mask > 0` 执行零掩码硬旁路；连续羽化混合统一交由下游 `wgpu` 合成阶段单次完成，彻底规避 $m^2$ 二次衰减造成的边缘漏修环带。

- **为何像素级分块修图严禁套用大步长分类骨干与 `GroupNorm` / `InstanceNorm`**：
  1. **首层下采样感受野混叠**：面向图像分类的激进下采样入口（如 `stride = 4` 大核卷积或 `Focus 2×2` 空间折叠）在特征提取首层即将奈奎斯特频率附近的 `1–3 px` 毛孔颗粒、微细纹与碎发相位混叠抹平，解码器无法凭空重建原生肤质微纹理，必然产生“塑料涂抹感”；
  2. **单图色度基准抹除（`InstanceNorm`）**：在单张裁片内强制将各通道均值拉零、方差归一，不仅拖慢 CPU 逐通道统计耗时，更直接抹除皮肤绝对明度与局部色温基准——当画面内深色头发或背景占比波动时，输出肤色随之发生系统性偏移；
  3. **分块推理统计量跳变（`GroupNorm`）**：在高像素全图瓦片分块拼接推理时，各瓦片内部激活均值与方差随局部内容独立浮动，归一化增益在相邻瓦片边界发生突变，导致拼接接缝处出现肉眼可见的亮度台阶。因此微瑕修图网络全程采用无归一化层的纯 FP32 残差块配合双线性平滑上采样。

### 1.3 五组双阶段与多视角协同管线

当单一前馈网络难以同时兼顾“大尺度结构定位、解剖禁区保护与高频织物/毛孔保真”时，系统将其拆解为职责正交的双阶段或多视角协同管线：

| 精修功能 | 第一阶段（结构引导 / 佩戴门控 / 平场基底） | 第二阶段（高频重建 / 立体塑光 / 器官保护） | 协同解耦收益 |
|---|---|---|---|
| **服装去褶** | [`clothes_wrinkle_guide`](../../ml/models/clothes_wrinkle_guide/README.md)（`[1,3,Hg,Wg] → 3×[1,1,Hg,Wg]` 预测三路低/中频折痕结构引导场） | [`clothes_wrinkle_repair`](../../ml/models/clothes_wrinkle_repair/README.md)（融合原图 `[1,3,H,W]` 与下采样引导 `[1,3,H/8,W/8]` 输出纹理修复 RGB） | 抚平大跨度衣物折痕的同时，完整保留编织肌理、印花与纽扣 |
| **AI 双眼皮** | `eyelid_remover`（`[1,3,512,512] → [1,3,512,512]` 消除杂乱原生多层浅褶） | [`eyelid_enhance`](../../ml/models/eyelid_enhance/README.md) `eyelid_generator`（`rgb [1,3,256,256] + guide [1,1,256,256] → [1,3,256,256]` 生成自然重睑） | 在统一左眼规范坐标系内稳定控制弧度，严格避开巩膜、虹膜与眉毛 |
| **眼镜去反光** | `glasses_gate`（`face [1,3,256,256] → scores [1,5]` 独立镜片佩戴置信度门控） | [`glasses_glare`](../../ml/models/glasses_glare/README.md)（`band [1,3,384,768] → aux + rgb` 主网 + 运行时深色瞳孔防压暗护栏） | 强力消除镀膜炫光与无框白雾，确保无眼镜裸脸与眼神光零误触发 |
| **中性灰磨皮** | [`face_neutral_gray`](../../ml/models/face_neutral_gray/README.md) `flat`（`[1,3,768,768] → [1,4,768,768]` 输出 RGB 残差与局部平坦度权重） | `face_neutral_gray` `stereo`（`[1,3,768,768] → [1,5,768,768]` 输出 RGB 残差及五官/轮廓双路立体权重） | 平光柔化与骨相重塑正交分离，平整度与立体度双滑杆互不串扰 |
| **祛眼袋保卧蚕** | [`eye_bag`](../../ml/models/eye_bag/README.md)（`[B,3,384,512] → 编辑概率 [B,1,384,512] + 线性修复 RGB [B,3,384,512]`） | [`eye_aegyosal_seg`](../../ml/models/eye_aegyosal_seg/README.md)（`[1,3,128,384]` 双眼中带预测连续卧蚕概率 $W$，按 $1 - \text{keep}\cdot W$ 衰减） | 干净抚平眼袋与泪沟，精准留存笑眼卧蚕立体弧度，不改变原生眼型 |

此外，针对头部大角度偏转导致的几何拓扑剧变（如 [`jawline_enhance`](../../ml/models/jawline_enhance/README.md) 下颌线增强），系统按 3D 欧拉姿态角路由至正脸 `jawline_front`（`512×768`）与侧脸前后级 `jawline_side` / `jawline_side_hd`（`768×512`）专属双头网络，避免单模型跨大视角平均化导致下颌缘发虚。

### 1.4 离线空间语义追色（`ai_color_match`）

[`ai_color_match`](../../ml/models/ai_color_match/README.md)（色彩管线融合详见[场景线性 RAW 与色彩科学](raw-and-color-science.md)）以共享权重的 MobileNetV3-Large 双分支编码源图 `source` 与参考图 `reference`（均为 `[1,3,256,256]` sRGB），通过**双流特征差分（`feat_ref - feat_src`）**同时驱动两路参数化输出（纯 FP32 `16.00 MiB`，6 线程 CPU 中位推理仅 `3.45 ms`）：
- **全局色彩映射头**：由 48 组正交色彩基线性组合生成 `17³` 残差三维查找表 `delta_lut [1,17,17,17,3]`；
- **空间-亮度局部仿射头**：预测 `8×16×16×12` 双边仿射网格 `bilateral_grid [1,8,16,16,12]`，捕捉天空压暗、暗部提亮与面部补光等空间相关影调规律。

由于两路预测头均由零偏置特征差分直接驱动，当 `source == reference` 时差分张量恒为零，**从代数结构上严格保证 `delta_lut == 0` 且 `bilateral_grid == 0`（自参照误差精确为 `0.0`）**：

$$\Delta F = \Phi_{\text{MBV3}}(I_{\text{ref}}) - \Phi_{\text{MBV3}}(I_{\text{src}}), \qquad \Delta\text{LUT} = \sum_{k=1}^{48} (\mathbf{w}_k^\top \Delta F)\, B_k, \qquad \mathcal{G}_{\text{bilat}} = W_g \Delta F$$

推理产物交由 `wgpu` 着色器先对 $\operatorname{clamp}(\text{LUT}_{\text{id}} + \Delta\text{LUT}, 0, 1)$ 执行 6-四面体三维插值得到 $c_{\text{lut}}$，再按空间坐标与源像素亮度 $(u, v, Y)$ 对双边网格三线性切片施加局部仿射变换 $(I_3 + \Delta W)\cdot c_{\text{lut}} + \mathbf{b}$，最终在 CIE Lab 空间正交解耦 `Strength`、`Tone`、`Color` 与 AI `SkinProtect` 四维实时滑杆。

### 1.5 稠密几何位移场与条件路由美体

几何形变与液化管线（详见[几何塑形、神经美体与实时液化引擎](geometric-sculpting-and-liquify.md)）直接回归连续二维后向采样位移场：

- **面部轮廓流畅（[`face_fluency_flow`](../../ml/models/face_fluency_flow/README.md)）**：现役部署权重基于 194 点 Umeyama 相似变换对齐至 `512×512` 规范空间，接收 `[1,4,512,512]`（`[-1, 1]` RGB + 45 点颊颌轮廓环带与前景交集掩码）并输出 `[1,2,512,512]` 半画幅归一化后向位移场（仓库同时保留 5 点对齐 `256×256` 拼接 `[-1, 1]` `(x, y)` `CoordConv` 坐标通道的通用训练配方）。Rust 运行时在反投影前依次施加 `3×3` 中值去尖峰、可分离高斯平滑（`R = 2, σ = 1.2`）、$C^1$ 连续 `tanh` 软限幅与双向无遮挡置信门控，确保托腮手指、碎发与背景直线零拉扯变形。
- **条件路由与全身位移场（[`body_condition`](../../ml/models/body_condition/README.md) + [`body_shaping`](../../ml/models/body_shaping/README.md)）**：[`body_condition.py`](../../ml/train/body_condition.py) 采用零 BN 静态折叠 ShuffleNetV2-1.5x（`image [B,3,96,96]` → `logits [B,2]`，6 线程 CPU `0.66 ms`）自动判定默认体型路由；[`body_shaping.py`](../../ml/train/body_shaping.py) 遵循 `pm_body_shaping_inputs_v1` 协议接收 `image [1,3,256,256]`、14 通道骨骼距离覆盖图 `skeleton [1,14,256,256]` 与离散三条件索引 `condition [1]`（图内经 `OneHot` 注入瓶颈，代表结构路由而非连续滑杆强度），输出后向位移场 `flow [1,2,256,256]`（`4.53 MiB`，6 线程 CPU `7.19 ms`）。
- **11 类局部美体分割（[`body_shaping_local`](../../ml/models/body_shaping_local/README.md)）**：[`body_shaping_local_hybrid.py`](../../ml/train/body_shaping_local_hybrid.py) 采用 9 级 Mobile 倒残差瓶颈与 6 级行列分解轴向注意力（Row/Column Axial Attention）混合架构，在 `[B,3,512,384]` 矩形单人框上预测 11 类精细肢体 `logits [B,11,512,384]`（较旧版多头注意力架构提速 **16.5×–33×**，6 线程 CPU `6.0 ms` / 4 线程 `15.18 ms`，主验收集 `mIoU 0.8568`），独立拆分上臂、前臂、手掌、大腿与小腿（`class 0` 聚合躯干、头部与背景），确保瘦手臂或瘦腿时不误推邻近躯干与背景。

### 1.6 代表性生产模型架构演进与性能基准

通过将分类/注意力重型旧网按物理本质重构为紧凑拓扑、全面执行 `Conv + BN` 静态代数折叠，并彻底清除触发 CPU 逐元素标量回退或逐通道动态统计的 `Erf` 与 `InstanceNormalization` 算子，现役模型在提升主验收集精度的同时实现了显著的推理加速：

| 生产模型 | 现役架构与张量契约 | 部署体积 | 算子卫生演进 | 6 线程 CPU 中位延迟演进 | 核心质量与数值对齐指标 |
|---|---|---|---|---|---|
| [`body_parser`](../../ml/models/body_parser/README.md) | DINOv2-Small + DPT (`[1,3,1024,768] → 29 + 4ch`) | `93.29 MiB` | `Erf: 35→0`, `BN: 3→0` | `2887.57 ms → 171.35 ms` (**16.8×**) | 主验收集 `mIoU 0.8517` (`+0.0233`), `ORT 7.36e-5` |
| [`face_parser`](../../ml/models/face_parser/README.md) | EfficientNet-B2 22+4 分头 (`[1,3,512,512] → 26ch`) | `33.38 MiB` | `Erf=BN=IN=GN=0` | **`22.0 ms`** (实时全脸 26 通道) | 主验收集 `mIoU 0.9183` (`p10 0.8803`), `ORT 1.80e-5` |
| [`ai_color_match`](../../ml/models/ai_color_match/README.md) | 双流 MBV3-Large + 48 基 `17³` LUT + 双边网格 | `16.00 MiB` | `Erf=BN=IN=GN=0` | **`3.45 ms`** (双 `256²` 输入) | 自参照恒等误差 **`0.0`**, `FP% 0.00%`, `ORT 1.07e-7` |
| [`clothes_wrinkle_guide`](../../ml/models/clothes_wrinkle_guide/README.md) | 纯 FP32 RegNet 结构引导 (`[1,3,Hg,Wg] → 3×1ch`) | `27.65 MiB` | `Erf=BN=IN=GN=0` | `164.85 ms → 19.20 ms` (**8.6×**) | 引导场 `cos +0.1311`, 双网级联 L1+L2 `7/7 PASS` |
| [`clothes_wrinkle_repair`](../../ml/models/clothes_wrinkle_repair/README.md) | 纯 FP32 引导融合修复 (`RGB + 1/8 Guide → RGB`) | `8.24 MiB` | 体积压缩 `5.6×`, `GN=0` | `20.01 ms → 2.01 ms` (**9.5×+**, `p95 2.05 ms`) | 主验收集 `cos 0.8972`, `r 0.827`, `ORT 4.59e-6` |
| [`clavicle_enhance`](../../ml/models/clavicle_enhance/README.md) | 纯 FP32 RegNet 锁骨立体光影 (`512×512`) | `23.94 MiB` | `Erf=BN=IN=GN=0` | `65.81 ms → 7.46 ms` (**8.8×**) | `cos +0.1309` (`0.7913`), Layer 2 SDK `7/7 PASS` |
| [`eye_redness`](../../ml/models/eye_redness/README.md) | 纯 FP32 单眼 `256×256` 残差网 (`EyeRednessNet`) | `7.34 MiB` | `IN: 29→0`, `Erf=BN=GN=0` | `1783.64 ms → 4.73 ms` (**377×**) | `cos 0.8936`, `r 0.8711`, `DC 0.041 u8`, `ORT 2.06e-7` |
| [`hair_flyaway`](../../ml/models/hair_flyaway/README.md) | 全分辨率跳连 `HairFlyawayNet` (`512×512`) | `11.69 MiB` | `Erf=BN=IN=GN=0` | `164.49 ms → 25.59 ms` (**6.4×**) | `cos 0.9358`, `r 0.8843`, `DC 0.0002 u8`, `ORT 5.96e-8` |
| [`body_shaping`](../../ml/models/body_shaping/README.md) | 14ch 骨架三条件光流网 (`[1,3+14,256,256] → 2ch`) | `4.53 MiB` | `IN: 16→0`, `Erf=BN=GN=0` | `28.30 ms → 7.19 ms` (**3.9×**) | `cos 0.9160`, `min_det_J = 0.512` (`0` 折叠), `ORT 2.41e-5` |
| [`body_shaping_local`](../../ml/models/body_shaping_local/README.md) | Mobile + 行列轴向注意力 (`[B,3,512,384] → 11ch`) | `13.78 MiB` | `Erf=BN=IN=GN=0` | **`6.00 ms`** (6T) / `15.18 ms` (4T, **16.5×–33×**) | 主验收集 `mIoU 0.8568` (`hand 0.8852`, `leg 0.8065`) |

---

## 2. 复合损失工程与防实拍弱正例塌缩机制

人像精修监督信号具有强烈的空间稀疏性——单张图像内有效像素改动往往不足 1%–5%。若采用常规全图均匀 L1/L2，95% 以上的静止像素梯度会严重稀释编辑响应，迫使网络输出趋零；反之，若为追求低误报而引入强负偏置硬门控或高权重全图静默惩罚，网络虽能在高对比合成强瑕疵上维持响应，却会将实拍照片中 `0.5–3 u8` 的浅痘印、暗光细纹与白皙肤色微瑕一刀切截断清零。

<p align="center"><img src="assets/ch09-loss-and-4buckets.svg" width="100%" alt="抗实拍弱正例塌缩复合损失曲线与四桶分层配额采样机制"><br><sub><i>图 9.1：左：PixelMaster 分区残差复合损失响应曲线与传统强负偏置硬门控死区塌缩对比；右：四桶分层配额采样与 SHA-256 零泄漏硬隔离防火墙。</i></sub></p>

### 2.1 分区残差复合损失与弱信号连续监督

记输入图像为 $I$、监督目标为 $T$、网络输出为 $\hat{Y}$，目标残差与预测残差分别为 $\Delta_t = T - I$、$\Delta_s = \hat{Y} - I$，逐像素跨通道最大目标幅值为 $\delta = \max_c |\Delta_t|$（实现见 [`retouch_objective.py`](../../ml/train/retouch_objective.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py)）。在活跃支撑域（$\delta \ge \tau_{\text{act}} = 3/255$）上，联合优化残差矢量方向余弦与整体能量幅值比：

$$\mathcal{L}_{\text{cos}} = 1 - \frac{\langle \Delta_s^{\text{act}}, \Delta_t^{\text{act}} \rangle}{\lVert\Delta_s^{\text{act}}\rVert_2 \lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}, \qquad \mathcal{L}_{\text{mag}} = \frac{\big|\lVert\Delta_s^{\text{act}}\rVert_2 - \lVert\Delta_t^{\text{act}}\rVert_2\big|}{\lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}$$

完整复合损失按信号强度将像素划分为正交监督区间，先锁定召回幅值、再精准拦截可见误伤：

| 损失分项 | 触发区域与样本条件 | 数学形式与关键阈值 | 消除的退化与塌缩模式 |
|---|---|---|---|
| **主正例幅值加权 + 峰值 L1** | $\delta \ge 3\text{ u8}$ 且 $m > 0$ | 逐像素权重 $w = 1 + 4 \cdot \min(\delta / 0.12, 2.5)$；核心区 $\delta \ge 0.45 \cdot \delta_{\max}$ 叠加峰值 L1 | 防止稀疏显著瑕疵被大面积平整皮肤梯度稀释欠修 |
| **方向余弦 + 幅值比锁** | 具备活跃支撑的正例样本 | 联合约束 $\mathcal{L}_{\text{cos}}$ 与 $\mathcal{L}_{\text{mag}}$，训练期锁定有效幅值比 $r \in [0.85, 1.15]$ | 严禁模型靠整体压低输出幅度来换取表面低误报率 |
| **弱信号段连续监督** | `0.5–3 u8` 弱残差或 `< 40 px` 小目标 | 禁用强负偏置硬门控，施加连续 L1 与平滑局部幅值比锁 | 根治浅色斑、冷白皮微瑕、暗光细纹在实拍域召回塌缩 |
| **静默区越界铰链罚** | 非活跃静默区（$\delta < 0.5\text{ u8}$） | $\max(0, |\Delta_s| - 3/255)$ 越界铰链惩罚（替代重权重全图静默 L1） | 允许亚量化级平滑过渡而不压死弱正例，精准拦截 `>= 3 u8` 可见误伤 |
| **5 肤色平场零偏色约束** | 5 档代表性肤色纯色平场块 | 约束逐通道全局均值漂移 $\text{DC} = |\mathbb{E}[\Delta_s]| \le 0.10\text{ u8}$ | 彻底消除大面积磨皮、去油或肤色统一带来的偏黄与发灰 |
| **空间梯度与单向去偏项** | 有效掩码支撑域 | 水平/垂直一阶有限差分对齐；去油任务叠加亮度单向非增约束 | 保持原生毛孔颗粒与边缘锐度，防止高光压制演变为异常提亮或灰斑 |
| **显式硬负例恒等项** | `is_positive == False` 独立样本 | 有效区内全像素 $|\Delta_s|$ 严格归零（标签上与弱正例物理隔离） | 确保干净原肤、眼神光、卧蚕与未戴眼镜人脸零误改 |

针对活跃面积低于 `0.05%` 的极端稀疏点状任务（如 [`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py) 祛痣），网络进一步解耦为检测头 `prob_head`（正例锚定连续 Focal BCE + 单图 Hard-Negative OHEM Top-K + 精度偏置 Soft Tversky）与重建头 `repair_head`（仅在目标核及局部环带回传皮肤重建梯度，并在合成损失中对 `repair_rgb` 做 `detach` 防 `1/prob` 过冲），导出前在独立验证集上标定非放大 $C^1$ smoothstep 死区阈值 `(gate_lo, gate_hi)`。

### 2.2 语义分割损失与验证集概率校准

面部与局部人体分割联合优化 **全像素交叉熵（CE）+ `0.5 ×` 类别平均 Dice 损失**（见 [`train_face_parsing.py`](../../ml/train/train_face_parsing.py) 与 [`train_body_shaping_local.py`](../../ml/train/train_body_shaping_local.py)）。其中 11 类局部美体分割在计算 Dice 项时显式剔除 `class 0` 背景与躯干聚合类（仅对 `ID 1..10` 求前景 Dice），避免大面积非目标像素淹没手掌、前臂等细小肢体梯度；选模以全类 `mIoU` 联动细小关键类 IoU（如 `hand_IoU`）为准，并在训练完成后于独立验证集拟合 Platt 校准系数 `(a, b)`，统一跨场景软蒙版响应阈值。

### 2.3 形变位移场平滑与正雅可比防折叠约束

神经形变网络在端点误差（EPE / L1）与活跃变形区 `active_EPE` 之外，叠加**一阶有限差分梯度一致性损失**（[`train_body_shaping.py`](../../ml/train/train_body_shaping.py) 中的 `gradient_error` 直接对齐 $\nabla_x \hat{u}, \nabla_y \hat{u}$ 与监督流场空间导数，而非对位移本身做盲目平滑惩罚，从而在保持形变过渡丝滑的同时不削弱合法的大幅度塑形）。为确保二维空间映射严格双射可逆、杜绝局部像素自交撕裂，训练与验收全程校验位移场**雅可比行列式正定性** $\det(I + \nabla u) > 0$（主验收集要求 `0` 折叠、最小雅可比行列式显著为正，如现役 `body_shaping` 达 `min_det_J = 0.512`），并与 Rust 运行时（[`jacobian/metrics.rs`](../../rust/pm-ai/src/warp/dense/jacobian/metrics.rs)）的中心差分下限 `CENTRAL_DET_MIN = 0.30`、调和松弛后内部下限 `INTERIOR_POST_DET_MIN = 0.25` 及双线性单元四角下限 `CORNER_DET_MIN = 0.20` 护栏无缝衔接。

---

## 3. 统一资产索引、四桶分层采样与 SHA-256 零泄漏防火墙

### 3.1 十大公开数据集组合与 5 表统一 SQLite 资产总库

训练实拍基座由 10 个核心公开数据集按任务域组合构成（官方获取指引与只读统计脚本见 [`ml/README.md`](../../ml/README.md#公开数据集与获取位置) 及 [`download_datasets.py`](../../ml/scripts/download_datasets.py)）：

| 业务与算法方向 | 核心公开数据源组合 |
|---|---|
| 面部语义解析、194 点关键点与五官微瑕精修 | FFHQ、CelebAMask-HQ、LaPa、Face Synthetics |
| 高分辨率商业实拍人像精修与服装去褶 | PPR10K、EasyPortrait |
| 全身 29 类 / 局部 11 类人体解析与神经美体 | ATR、CIHP、LIP、EasyPortrait、PPR10K |
| 场景线性影调映射与离线空间语义追色 | MIT-Adobe FiveK 及公开非商业调色三元组数据集 |

在数据基础设施层，PixelMaster 采用 **统一 SQLite 资产总库 `catalog.sqlite`（5 张核心表）+ 在线蒸馏** 架构：公开实拍原图原地单份存储（零软链冗余），与高分辨率（强制 `min(width, height) >= 1024`，主力原生 2K 如 `1344×2016`、`1536×1536`、`2016×1344`）单功能定向合成专库统一登记入库，彻底淘汰百 GB 级离线预计算图像大包：

| 核心资产表 | 主键与核心索引 | 数据治理职责与零泄漏硬约束 |
|---|---|---|
| **`assets`** | `asset_id` (`sha256` 唯一索引) | 登记公开实拍与 2K 合成原图的 SHA-256、宽高分辨率、色彩通道、来源数据集与 `group_id` 分组标识 |
| **`asset_features`** | `(asset_id, feature)` 复合主键 | 按业务功能标签维护样本可用状态、正负例标记与预扫有效目标评分；训练器经 `dataset_db.py` 仅按 `feature` 查询（与异步调度库 `queue.sqlite` 物理隔离） |
| **`synthetic_meta`** | `asset_id` 外键关联 | 记录 2K 合成样本的配方 ID、景别/焦段/光照多样性控制元数据（强制通过 `comfy_qc_sampler.py` 分辨率/人脸率抽检，儿童总占比 `<= 0.3%`，硬约束仅 `split='train'`） |
| **`blocked_shas`** | `sha256` 主键 | 永久封存全部每模型专属 50 图主验收集、191 图实拍参考集与历史留存集的原图 SHA-256，入库与采样双级硬拦截 |
| **`training_snapshots`** | `snapshot_id` 主键 | 冻结每次训练运行所消费的精确样本集合与四桶配额分布哈希，供 `model_runs.catalog_snapshot_id` 追溯复现 |

针对 Linux 下 Python 3.14 默认 `forkserver` 多进程启动机制，所有 PyTorch `Dataset` 严禁在主进程持有已打开的 SQLite 连接或 `np.memmap` 句柄——统一在 `__getitem__` 内懒初始化工作进程局部句柄并在 `__getstate__` 中显式剥离（强制断言序列化字节数 `< 20_000_000`，即 `< 20 MB`），同时所有 GPU 训练作业均包裹在 `systemd-run --user --scope -p MemoryMax=30G --`（由统一启动模板 `launch_fastlane_train.sh` 自动注入）内存硬限额内运行：

```python
class ForkserverSafeCatalogDataset(torch.utils.data.Dataset):
    def __init__(self, db_path: str, sample_rows: tuple[tuple[str, int], ...]):
        self.db_path = db_path
        self.sample_rows = sample_rows   # 仅保留紧凑不可变元组，严禁在 __init__ 打开连接
        self._conn = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_conn"] = None            # forkserver 序列化前剥离句柄，确保 len(pickle.dumps(ds)) < 20_000_000
        return state

    def __getitem__(self, idx: int):
        if self._conn is None:
            self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        rel_path, is_pos = self.sample_rows[idx]
        ...
```

### 3.2 四桶分层配额采样

为防止峰值显著的 2K 合成样本垄断批次梯度、造成真实相机照片上的轻微需求漏检，所有精修与位移场训练统一实施 **四桶分层配额采样**，并在训练日志中实时打印各桶实际命中占比：

| 分层采样桶 | 批次配额约束 | 数据构成与场景覆盖 | 核心训练职责 |
|---|---|---|---|
| **实拍强正例桶** | 主干动态配额 | 亚洲棚拍、冷白皙、暖光、暗光、逆光与全身高清实拍显著目标 | 锚定真实相机传感器噪点、自然景深与真实肤质基底 |
| **实拍弱 / 小正例桶** | **固定 `20%–30%`** | 低对比度（`0.5–3 u8`）、小面积（`< 40 px`）或轻微形变实拍样本 | 锁定轻微瑕疵召回率与滑杆低档位线性灵敏度，防弱正例塌缩 |
| **2K 合成专库正例桶** | 长尾补齐配额 | 原生 2K 单一目标定向生成（经抽样质检，数据库级硬约束仅 `split='train'`） | 补齐极端姿态、复杂光影、多元肤色与罕见高难长尾分布 |
| **显式硬负例桶** | **约 `~20%`**（门控任务 `>= 38%`） | 无瑕原肤、自然眼神光、卧蚕、浓密睫毛、清晰下颌线及 5 档肤色平场块 | 压制非目标区幻觉与色偏，且在标签上与弱正例严格区分 |

### 3.3 原图分组隔离、SHA-256 零泄漏防火墙与对称同步增强

- **`source_id` / `group_id` 原子划分与 SHA-256 全局屏蔽**：所有训练、验证与测试划分强制绑定独立原图 `source_id` 与人物/拍摄组 `group_id`（见 [`build_pair_manifest.py`](../../ml/scripts/build_pair_manifest.py) 与 [`train_body_shaping.py`](../../ml/train/train_body_shaping.py) 的跨集冲突硬阻断），严禁同图左右眼裁片或同场连拍跨集拆散。每个现役功能均使用独立随机种子现生**专属 50 图主验收集**（`<feature>_50`，约 40 张多肤色/多光照针对性正例 + 10 张高难硬负例，绝不从训练池拆图）；全部专属 50 图验收集与 191 张独立实拍参考集的原图 SHA-256 永久锁入 `blocked_shas` 表，在资产登记入库与 DataLoader 取样两级执行双重硬拦截。
- **实拍域弥合增强与翻转对称同步变换**：在线增强对输入与监督目标同步施加轻度线性光曝光漂移、白平衡色温微调与柔和成像退化（微离焦模糊与相机 ISO 颗粒噪声），弥合 2K 合成图与实拍外景的域落差，且严禁注入会与真实弱正例混淆的伪负例增强。涉及水平翻转时严格执行几何与语义同步：
  1. **语义解析**：翻转图像时同步互换全部左右对称器官/肢体类别 ID（眉、眼白、虹膜、耳、上下臂、手、大小腿等，如 [`prepare_face_parsing_22.py`](../../ml/scripts/prepare_face_parsing_22.py) 与 [`train_face_parsing.py`](../../ml/train/train_face_parsing.py) 中的 `FLIP_SWAPS`）；
  2. **稠密位移场与人体骨架**：空间水平翻转后**同步取反水平位移分量 `flow[0]` 符号**，并互换骨架覆盖图的左右关节通道；
  3. **单眼定向精修**：运行时与数据准备统一将观察者右眼水平镜像至左眼规范坐标系对齐推理后再逆镜像回贴，训练期禁止对单眼裁片做无条件随机水平翻转，以保护内外眼角解剖极性。

---

## 4. 纯 FP32 算子融合、六表生命周期库与双层闭环验收

<p align="center"><img src="assets/ch09-dual-layer-gate.svg" width="100%" alt="纯 FP32 算子融合 CPU 加速比与双层闭环上线门禁体系"><br><sub><i>图 9.2：上：纯 FP32 架构重构与消除 Erf/IN 慢算子后的 6 线程 CPU 中位延迟对数加速对比；下：从开训前 4 项硬自检、每 4 轮 EMA 早检止损、双层实机验收至 promote_model.py SHA-256 门禁上线的五阶确定性流水线。</i></sub></p>

### 4.1 纯 FP32 精度锁定与跨后端 ONNX 算子卫生

1. **纯 FP32 训练与导出**：微幅肤质残差、精细发丝 Alpha 与连续几何位移场默认全程采用纯 **FP32**（显式设置 `allow_tf32 = False`，禁止盲目开启 `bf16` 或对修图残差网络做 `FP16` 权重量化，防止 `1–2 u8` 弱尾信号截断及平滑肤色渐变区出现量化色阶断层）。
2. **静态 BN 折叠与零禁算子合同**：含 `BatchNorm2d` 的轻量化骨干在导出前强制将批归一化运行统计量 $(\mu, \sigma^2)$ 与仿射参数 $(\gamma, \beta)$ 静态代数折叠进前驱卷积核参数 $(W, b)$：

$$\widetilde{W}_{c} = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}\, W_{c}, \qquad \widetilde{b}_{c} = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}\,(b_c - \mu_c) + \beta_c$$

   折叠后导出单文件 opset 17 ONNX（无外置权重分片，全图权重与常量通过 `isfinite` 检验）。图级自动审计强制断言 **`Erf = 0`、`BatchNormalization = 0`、`InstanceNormalization = 0`**（修图与位移场网络同时断言 `GroupNormalization = 0`），从计算图源头消除近似激活算子与动态归一化在不同硬件 Execution Provider 上的数值分叉及标量慢路径回退。
3. **跨运行时逐像素对齐与 6 线程 CPU 测速**：每次导出均在 CPU ONNX Runtime 上与 PyTorch 原生 FP32 输出逐像素比对，硬性要求最大绝对误差 **`< 1e-4`**，并同步采集绑定模型 SHA-256 的标准 6 线程 CPU 推理延迟（`p50` / `p95`，常规精修门禁要求 `p95 < 40 ms`），保障无独显轻薄本的流畅交互体验。

### 4.2 开训前自检、每 4 轮 EMA 早检与双层实机验收

- **开训前独立预审与四项硬自检**：正式占卡训练前必须完成独立代码与算法合同审查（逐项核对色序/值域归一化、翻转标签同步、弱正例连续监督以及训练与 Rust 推理前后处理一致性），并实证通过四项硬自检：**输入色序（RGB / BGR）与范围探针**、**Oracle 恒等自检损失 `≈ 0`**、**Step-0 各损失分项梯度量级平衡**，以及 **`(原图 / 监督目标 / 支持掩码 / 保护禁区)` 四联靶点拼图目视确认**（防止掩码腐蚀或禁区裁切将核心目标清零）。
- **每 4 轮 EMA 不中断早检止损**：训练全程维护指数移动平均（EMA）权重，每逢 `epoch % 4 == 0`（Ep 4 / Ep 8 / Ep 12...）不中断训练落盘检查点，后台 1 分钟内离线导出 `epXX_ema.onnx` 并全量跑通「专属 50 图主验收集 + 191 图实拍参考集」（严禁抽样替代）。对实拍参考集有效正例 `N >= 20` 的通用人像功能，一旦早期轮次出现**“专属 50 图幅值比 `r ≈ 0.85+`，但 191 实拍集方向余弦 `cos >= 0.70` 且幅值比 `r < 0.50`”**的典型实拍弱正例塌缩信号，立即触发预警止损并回调弱正例配额或静默铰链阈值，绝不等到完训才暴露域退化。
- **Layer 1 + Layer 2 双层统一验收标准**：所有候选权重统一经 `unified_eval.py` 依序执行裸模型像素级定量验收与真实 Rust 引擎端到端渲染验收，产出 4 套不可覆盖的对比证据板（锚点效果三联长图 `compare.jpg`、标注放大倍数的像素差值长图 `diff.jpg`、最差 Top-5 离群板 `worst5_compare.jpg` / `worst5_diff.jpg` 以及 SDK 端到端实渲板）：

| 验收层级 | 评估范围与执行方式 | 核心硬性准入门槛 |
|---|---|---|
| **Layer 1：裸模型全量定量与双长图** | 每功能独立专属 50 图主验收集（50/50 核心判门）+ 191 张独立实拍参考集（191/191 泛化防偏色参考），剥离上游检测/分割覆盖率单独统计，所有误差均在原始未压缩像素上计算 | 有效正例 `N >= 15`（不足标 `PENDING_50` 禁判通过）；**`PASS`** 要求 `cos_med >= 0.85`（`p10 >= 0.70`）、有效幅值比 `r_med ∈ [0.80, 1.20]`、静默与硬负例误报率 `FP% <= 1.5%`、5 肤色平场 `DC <= 0.10 u8`、`zero_mask_max == 0.0`、`Erf=BN=IN=0`、PyTorch↔ORT `< 1e-4`，且 191 参考集无全局偏色或灾难性误伤 |
| **Layer 2：真实 Rust `pm-sdk` / `wgpu` 闭环** | 调用原生无头 [`pm-sdk`](../../rust/pm-sdk/src/lib.rs) 与 `wgpu` 渲染管线，携带真实上游语义蒙版、Refiner 与 GPU 混合策略，实渲实拍 RAW、专属 50 图锚点与 Layer 1 最差 Top-5 难例 | `sdk_errors == 0`；上游蒙版串联与 ROI 逆回投零错位；滑杆 `0 / 50 / 100` 呈单调平滑响应；虹膜瞳孔、自然眼神光、卧蚕、睫毛、配饰与背景直线保护区绝对零破坏（`0.0 u8`）；视口预览与有界显存分块全图导出像素一致 |

针对像素修图与光流位移场模型，`unified_eval.py` 将 Layer 1 主评结果严格划分为四档不可篡改的准入评级（分割、抠图与分类模型分别按同类 `mIoU`、`SAD / Sobel Grad` 与 `Accuracy` 门禁执行对等分级）：

| 准入评级 | 专属 50 图主验收集与算子卫生判定区间 | 准入处置动作 |
|---|---|---|
| **`PASS`** | 有效正例 `N >= 15`、`cos_med >= 0.85`（`p10 >= 0.70`）、`r_med ∈ [0.80, 1.20]`、`FP% <= 1.5%`、平场 `DC <= 0.10 u8`、`zero_mask_max == 0.0`、`Erf=BN=IN=0`、ORT `< 1e-4`，且 Layer 2 全绿 | 允许进入现役同图净领先复核，通过后由 `promote_model.py` 原子晋升 |
| **`WARN`** | `cos_med ∈ [0.75, 0.85)` 或 `r_med ∈ [0.65, 0.80) ∪ (1.20, 1.35]` 或 `FP% ∈ (1.5%, 3.0%]` 或遗留非标算子，目视无明显偏色/误伤 | 默认硬性阻断自动晋升；登记 `P1/P2` 改进项迭代调优 |
| **`FAIL`** | `cos_med < 0.75` 或 `r_med < 0.65` / `> 1.35` 或响应死零/反向，或静默/硬负例区出现可见黑斑、偏色、误擦五官配饰 | 强制拦截并自动开立 `model_issues` 根因缺陷单，启动血缘重训闭环 |
| **`PENDING_50`** | 专属 50 图主验收集尚未齐备或有效正例 `N < 15` | 严禁以通用测试集替代专项验收集，硬性锁死上线门禁 |

### 4.3 六表 SQLite 模型生命周期总库与闭环晋升工作流

为彻底根除手工拷贝覆盖权重、丢失失败实验记录或带病上线，全部自训模型的训练血缘、算子体检、双层评分、缺陷根因改进与版本发布统一由 WAL 模式六表 SQLite 模型生命周期总库 `model_registry.sqlite`（配套 `model_registry.py` 与本地可视化看板 `:8765/models`）闭环治理：

```mermaid
flowchart LR
    Fail["评估拦截 (FAIL / WARN)"] --> Issue["登记 model_issues (12 类根因定位 + 改进方案)"]
    Issue --> Retrain["关联 parent_run_id 重训 (model_runs + catalog 快照锁定)"]
    Retrain --> Art["导出算子体检与 6T 测速 (model_artifacts SHA-256)"]
    Art --> Eval["双层全量评估 + 现役同图对比 (eval_records 净领先复核)"]
    Eval -->|"未达标或无净优势"| Issue
    Eval -->|"PASS + 0 未关 P0 + 净领先"| Gate["promote_model.py 硬门禁 (自动备份 + 登记 deployments)"]
```

| 核心数据表 | 主键与外键关联 | 记录的核心工程元数据与闭环职责 |
|---|---|---|
| **`models`** | `feature_id` → `active_artifact_id` | 登记现役/禁用/退休功能档案、目标部署相对路径、绑定的专属 50 图主验收集名称及当前生效产物指针 |
| **`model_runs`** | `run_id` → `feature_id`, `parent_run_id` | 记录训练起止时间、网络拓扑、参数量、FP32 精度、输入形状、`catalog_snapshot_id` 数据快照、监督色序契约、Git Commit 与父代重训血缘 |
| **`model_artifacts`** | `artifact_id` (`sha256` 唯一约束) → `run_id` | 锁定导出 ONNX 的 64 位 SHA-256、字节体积、`erf_ops / bn_ops / in_ops / gn_ops` 计数、`ort_parity_max`、`zero_mask_max`、`flat_dc_max_u8`、6 线程 CPU `p50/p95` 及二进制算子卫生标志 `hygiene_pass` |
| **`eval_records`** | `eval_id` → `artifact_id`, `feature_id` | 不可覆盖地归档历次专属 50 图与 191 实拍集全量指标、上游有效覆盖率、Layer 2 SDK 保护区结果、4 套对比长图路径及综合判定（`PASS` / `WARN` / `FAIL` / `PENDING_50`） |
| **`model_issues`** | `issue_id` → `found_in_run_id`, `fixed_by_run_id` | 按 `P0 / P1 / P2` 严重度与 12 类标准化根因（色序/值域失配、掩码泄漏、上游分割误差、架构瓶颈、损失失衡、实拍域落差、后处理偏差、慢算子、精度漂移、导出异常等）追踪缺陷症状与修复验证闭环 |
| **`deployments`** | `deploy_id` → `artifact_id`, `prev_artifact_id`, `eval_id` | 永久审计每一次准入上线（`promote`）、紧急回滚（`rollback`）、冷启登记（`bootstrap`）或停用（`disable`）流水、旧权重备份路径及发布版本标签 |

当任一候选模型触发 `FAIL` 或存在回归隐患时，系统强制执行**「缺陷登记 → 血缘重训 → 同图净领先复核 → 原子门禁晋升」**四步闭环：
1. **缺陷根因入库**：将离群样本对比板证据与根因分类写入 `model_issues`（未修复前保持 `open` / `in_progress` 状态，硬性阻断该血缘分支的 `P0` 带病晋升）；
2. **血缘继承重训**：修复脚本以 `parent_run_id` 关联前代运行，通过开训前 4 项硬自检与每 4 轮 EMA 早检后产出新 `model_artifacts`；
3. **双集达标与现役同图对比**：新候选不仅须在 `unified_eval.py` 双层评估中取得 `PASS`，还必须与当前在线现役模型执行**同图定量与目视盲评对比**，确认取得明确净领先且无局部回退（无明显优势则保留现役模型，拒绝无效刷版），并回写 `fixed_by_run_id` 与 `verified_by_eval_id` 关闭对应缺陷单；
4. **零手工拷贝门禁晋升与一键回滚**：上线替换严禁手工 `cp`，必须通过唯一晋升门禁工具 `promote_model.py` 逐项核验五大硬条件——**磁盘文件实时 SHA-256 匹配**、**`hygiene_pass == 1`**、**最新 `eval_records.verdict == 'PASS'`**、**零未闭环 `P0` 缺陷**以及**绑定同一 SHA-256 的 6 线程 CPU `p50/p95` 延迟达标**。全部通过后，工具自动将旧版权重与导出报告归档至时间戳备份目录、以临时文件 + `os.replace` 原子替换目标文件、复核落盘 SHA-256（失配即刻自动恢复备份），并同步刷新 [`config/model-manifest.json`](../../config/model-manifest.json) 与 [`config/local-retouch.json`](../../config/local-retouch.json) 指纹清单；若生产环境需回退，`promote_model.py --rollback` 可直接依据 `deployments.prev_artifact_id` 与备份哈希实现秒级确定性回滚。Rust 运行时在创建 ONNX Session 前强制复核文件大小与 SHA-256 指纹一致性，构成从离线训练到客户端本地推理的完整确定性信任链。

---

## 5. 延伸阅读

- [公开文档索引](../README.md)
- [原生 Rust 架构设计（10-Crate 分层、单源 WGSL ABI 与无头会话引擎）](architecture.md)
- [场景线性 RAW 解码、DCP 色彩科学与空间语义追色管线](raw-and-color-science.md)
- [多人身份追踪、194 点全头颅定位与分层语义蒙版引擎](multi-person-and-masking.md)
- [57 阶段本地 AI 人像精修引擎（ROI 调度、分频合成与 L3 零回读传递）](portrait-retouch-engine.md)
- [几何塑形、神经位移场美体与正雅可比实时液化引擎](geometric-sculpting-and-liquify.md)
- [ML 训练工具链、公开数据集获取指引与逐模型合同索引](../../ml/README.md)
- [基础与精修模型完整性校验清单 `config/model-manifest.json`](../../config/model-manifest.json) · [`config/local-retouch.json`](../../config/local-retouch.json)
