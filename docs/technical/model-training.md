# 模型训练算法、抗弱正例塌缩损失体系与双层闭环验收

PixelMaster Studio 的全本地 AI 推理体系覆盖**多人语义解析**、**像素级人像与服装精修**、**离线空间语义追色**以及**稠密几何位移场塑形**四大核心领域（整体运行时分层见[原生 Rust 架构设计](architecture.md)）。在消费级显卡乃至纯多核 CPU 环境下同时达成亚秒级交互延迟与影楼级成片画质，必须攻克三大工程难题：**实拍弱/小目标在稀疏背景梯度挤压下的幅值塌缩**、**大分辨率分块修图的统计量色偏与高频细节混叠**，以及 **CUDA / CoreML / DirectML / CPU 跨推理后端的浮点漂移**。

为此，PixelMaster 摒弃“单一骨干套用全部任务”的粗放做法，建立起按物理本质分流的五类网络架构、防弱正例塌缩的分区复合损失、四桶分层配额采样与双层闭环上线门禁。

> [!IMPORTANT]
> **核心训练壁垒与现役生产指标速览**
> - **60+ 自训生产模型全量纯 FP32 算子卫生**：导出图严格满足 `Erf = 0`、`BatchNormalization = 0`、`InstanceNormalization = 0`（像素级修图网同时满足 `GroupNormalization = 0`），PyTorch 与 CPU ONNX Runtime 逐像素最大绝对误差 **`< 1e-4`**。
> - **肤色零偏色与掩码零区精确恒等**：5 档代表性肤色纯色平场逐通道均值偏移 **`DC <= 0.10 u8`**，掩码零区逐比特恒等直通（`zero_mask_max == 0.0`），彻底杜绝磨皮或去油引发的发灰与色温漂移。
> - **高吞吐语义解析基座**：DINOv2-Small/DPT [`body_parser`](../../ml/models/body_parser/README.md) 在 6 线程 CPU 上中位推理耗时 **`171 ms`**（较上代 `2888 ms` 提速 **16.8×**）、专属主验收集 `mIoU 0.8517`；26 通道 EfficientNet-B2 [`face_parser`](../../ml/models/face_parser/README.md) 6 线程 CPU 仅需 **`22 ms`**、`mIoU 0.9183`。
> - **抗实拍弱正例塌缩闭环**：通过“四桶分层配额采样（实拍弱/小正例固定占 **`20%–30%`**）+ **`0.5–3 u8`** 弱信号连续监督 + 静默区 **`>= 3 u8`** 越界铰链罚”，从根源上杜绝“合成图高分但实拍轻微瑕疵漏修”。

---

## 1. 按物理本质分流的五类神经网络架构

不同视觉任务对空间感受野、高频相位保持与数值线性度的物理约束截然不同。训练体系依据任务物理本质将现役模型严格分流为五类架构范式，并统一收敛至纯 FP32 确定性导出流水线：

```mermaid
flowchart TD
    Task["视觉任务物理本质分析"]

    Task -->|"区域语义 / 软蒙版 / 关键点"| P1["语义解析与精细抠图 (EfficientNet-B2 / DINOv2-DPT / FPN-DSNT)"]
    Task -->|"1-3 px 高频肤质 / 微瑕残差"| P2["全分辨率跳连残差网 (纯 FP32 PreAct ResUNet, 禁 GN/IN)"]
    Task -->|"大视野引导 + 纹理保护 / 门控"| P3["双阶段与多视角协同管线 (引导分频 / 佩戴门控 / 器官保护)"]
    Task -->|"双图色彩风格与局部影调迁移"| P4["离线空间语义追色 (共享 MobileNetV3 差分 + 17^3 LUT + 双边网格)"]
    Task -->|"解剖轮廓与肢体连续几何形变"| P5["稠密位移场与条件路由 (CoordConv / 14ch 骨架条件流 / 轴向注意力)"]

    P1 -->|"双头解耦 + Platt 概率校准"| Export["纯 FP32 算子融合导出 (Conv+BN 折叠 / opset 17 单文件)"]
    P2 -->|"torch.where 零掩码逐比特直通"| Export
    P3 -->|"多模型级联与正交滑杆解耦"| Export
    P4 -->|"特征差分代数恒等 delta=0"| Export
    P5 -->|"正雅可比 det(I+grad u)>0 防折叠"| Export

    Export --> Verify["跨后端确定性校验 (Erf=0 / BN=0 / IN=0, PyTorch vs ORT < 1e-4)"]
```

| 架构范式 | 代表模型 | 核心结构特征 | 关键工程不变量 |
|---|---|---|---|
| 语义解析与精细抠图 | `face_parser`、`body_parser`、`matting_refine`、`person_role`、`scene_pet_seg`、`pm_landmark_{142,ext52}` | 轻量化预训练骨干 + 多尺度解码头（FPN / DPT / DSNT） | 互斥类与重叠细类分头、Platt 概率校准、小目标二次放大融合 |
| 像素级微瑕与高频残差 | `face_blemish`、`face_mole`、`face_wrinkles`、`face_deoil`、`face_textured_smooth`、`hair_flyaway`、`body_blemish` 等 | 纯 FP32 PreAct ResUNet / RegNet + SE + 空洞多尺度瓶颈 | 全分辨率 `in_RGB` 跳连、掩码零区精确直通、严禁 `GN`/`IN` |
| 双阶段 / 多视角协同 | `clothes_wrinkle_{guide,repair}`、`eyelid_{remover,generator}`、`glasses_{gate,glare}`、`face_neutral_gray_{flat,stereo}`、`eye_bag` + `eye_aegyosal_seg` | 引导分频 / 分类门控 / 器官保护双网级联 | 结构理解与高频纹理保真解耦、非目标区绝对零误触发 |
| 离线空间语义追色 | `ai_color_match` | 共享 MobileNetV3-Large 双流特征差分 + `17³` 残差 3D LUT + `8×16×16×12` 双边网格 | 代数结构级自参照严格恒等 `0.0`、CIE Lab 四维无级解耦 |
| 稠密位移场与条件美体 | `face_fluency_flow`、`body_condition`、`body_shaping`、`body_shaping_local` | `CoordConv` U-Net / 骨架条件光流网 / 倒残差 + 行列轴向注意力分割网 | 正雅可比行列式防像素自交折叠、11 类局部肢体独立隔离 |

### 1.1 语义解析、精细抠图与 194 点几何基准

多人物身份归属与语义蒙版管线（详见[多人身份追踪与分层语义蒙版引擎](multi-person-and-masking.md)）由以下自训基座模型协同支撑：

- **26 通道面部语义解析（[`face_parser`](../../ml/models/face_parser/README.md)）**：基于纯 FP32 EfficientNet-B2 编码-解码架构（输入 `input [1,3,512,512]` ImageNet 归一化 RGB，输出 `output [1,26,512,512]`，6 线程 CPU 中位延迟 `22.0 ms`，主验收集 `mIoU 0.9183`）。输出层采用 **22 + 4 双头解耦**：`0..22` 通道执行互斥 `softmax` 预测面部五官主类，`22..26` 通道执行独立 `sigmoid` 预测睫毛、鼻孔、胡须与颈肩外延皮肤，防止细碎重叠毛发或阴影结构在互斥归一化中被大面积皮肤淹没。仓库同时提供基于多尺度条状卷积注意力（MSCAN）与 FPN 的 22 类公开监督训练配方 [`train_face_parsing.py`](../../ml/train/train_face_parsing.py)。
- **29 类人体语义与四任务软蒙版（[`body_parser`](../../ml/models/body_parser/README.md)）**：采用 DINOv2-Small 视觉骨干与 DPT 多尺度解码头，输入 `[1,3,768,576]` 等比 letterbox 归一化图像（补边色 RGB `[124, 116, 104]`），并行输出 29 类人体语义 `semantic_logits [1,29,384,288]`（见 [`goliath29_v1.json`](../../ml/config/body_parsing/goliath29_v1.json)）与 4 任务独立 `sigmoid` 蒙版 `task_logits [1,4,384,288]`（`BodySkin`、`Clothes`、`Hair`、`Person`，见 [`retouch_mask_v1.json`](../../ml/config/body_parsing/retouch_mask_v1.json)）。模型在 6 线程 CPU 上中位耗时仅 `171.35 ms`（较上代提速 **16.8×**，主验收集 `mIoU 0.8517`）。训练冻结后在独立验证集上拟合每任务的 **Platt 标定参数 `(a, b)`**（$p = \sigma(a \cdot z + b)$）并写入 ONNX 元数据，由运行时逆回投至原图空间后统一校准。针对远景或多人合影，Rust 运行时（[`body_parser.rs`](../../rust/pm-ai/src/body_parser.rs)）对画面占比 `< 35%` 的人物自动按框放大二次解析，并经测地归属切分融回 4 人物语义槽位。
- **伴随细化与 194 点全头颅关键点**：[`matting_refine`](../../ml/models/matting_refine/README.md) 接收 `[N,4,256,256]`（RGB + 粗前景概率引导）修补碎发与薄纱精细 Alpha；[`person_role`](../../ml/models/person_role/README.md) 接收 `[N,3,128,128]` 对齐人脸预测 4 类角色（女 / 男 / 儿童 / 老人）与连续年龄以驱动儿童保护策略；[`scene_pet_seg`](../../ml/models/scene_pet_seg/README.md) 输出 `[1,12,512,512]` 天空、植被、水面、建筑与宠物语义；[`pm_landmark_142`](../../ml/models/pm_landmark_142/README.md)（EfficientNet-B0 FPN + DSNT，`192×192` → 142 点 + 遮挡可见度 + 3D 欧拉姿态角）与 `pm_landmark_ext52`（MobileNetV3-Large Umeyama 对齐 FPN + DSNT，`128×128` → 52 额头/发际线/颅顶扩展点）级联构成 194 点全头颅几何基准。

### 1.2 像素级微瑕与高频肤质残差网

面向祛斑祛痘、祛痣、去油光、质感磨皮、8 区统一去皱与发丝清理等高频精修功能（运行时调度与合成详见[人像精修引擎](portrait-retouch-engine.md)），训练体系采用紧凑全卷积纯 FP32 **PreAct ResUNet / RegNet 残差编码-跳连架构**（见 [`train_retouch_v2.py`](../../ml/train/train_retouch_v2.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`masked_body_unet.py`](../../ml/train/masked_body_unet.py)）：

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
  2. **单图色度基准抹除（`InstanceNorm`）**：在单张裁片内强制将各通道均值拉零、方差归一，直接抹除皮肤绝对明度与局部色温基准；当画面内深色头发或背景占比波动时，输出肤色随之发生系统性偏移；
  3. **分块推理统计量跳变（`GroupNorm`）**：在高像素全图瓦片分块拼接推理时，各瓦片内部激活均值与方差随局部内容独立浮动，归一化增益在相邻瓦片边界发生突变，导致拼接接缝处出现肉眼可见的亮度台阶。因此微瑕修图网络全程采用无归一化层的 PreAct 残差块配合双线性平滑上采样。

### 1.3 五组双阶段与多视角协同管线

当单一前馈网络难以同时兼顾“大尺度结构定位、解剖禁区保护与高频织物/毛孔保真”时，系统将其拆解为职责正交的双阶段或多视角协同管线：

| 精修功能 | 第一阶段（结构引导 / 佩戴门控 / 平场基底） | 第二阶段（高频重建 / 立体塑光 / 器官保护） | 协同解耦收益 |
|---|---|---|---|
| **服装去褶** | [`clothes_wrinkle_guide`](../../ml/models/clothes_wrinkle_guide/README.md)（动态空间尺寸，预测三路低/中频折痕结构引导场） | [`clothes_wrinkle_repair`](../../ml/models/clothes_wrinkle_repair/README.md)（融合下采样引导与原图 RGB 执行纹理级修复） | 抚平大跨度衣物折痕的同时，完整保留编织肌理、印花与纽扣 |
| **AI 双眼皮** | `eyelid_remover`（`512×512` 消除杂乱原生多层浅褶） | [`eyelid_enhance`](../../ml/models/eyelid_enhance/README.md) `eyelid_generator`（`256×256` 单眼规范空间融合引导生成自然重睑） | 在统一单眼规范坐标系内稳定控制弧度，严格避开巩膜、虹膜与眉毛 |
| **眼镜去反光** | `glasses_gate`（独立镜片佩戴置信度分类门控） | [`glasses_glare`](../../ml/models/glasses_glare/README.md)（RGB 去反光主网 + 运行时瞳孔低亮度防压暗护栏） | 强力消除镀膜炫光与白雾，同时确保裸脸高光与自然眼神光零误触发 |
| **中性灰磨皮** | [`face_neutral_gray`](../../ml/models/face_neutral_gray/README.md) `flat`（`768×768` 4ch 消除局部光斑与凹凸不均） | `face_neutral_gray` `stereo`（`768×768` 5ch 输出五官与轮廓双路立体光影权重） | 平光柔化与骨相重塑正交分离，平整度与立体度双滑杆互不串扰 |
| **祛眼袋保卧蚕** | [`eye_bag`](../../ml/models/eye_bag/README.md)（眼周疲态膨出与泪沟阴影修复主网） | [`eye_aegyosal_seg`](../../ml/models/eye_aegyosal_seg/README.md)（`128×384` 双眼中带预测连续卧蚕概率 $W$，按 $1 - \text{keep}\cdot W$ 衰减） | 干净抚平眼袋与泪沟，精准留存笑眼卧蚕立体弧度，不改变原生眼型 |

此外，针对头部大角度偏转导致的几何拓扑剧变（如 [`jawline_enhance`](../../ml/models/jawline_enhance/README.md) 下颌线增强），系统按 3D 姿态角路由至正脸与侧脸前后级专属网络，避免单模型跨大视角平均化导致下颌缘发虚。

### 1.4 离线空间语义追色（`ai_color_match`）

[`ai_color_match`](../../ml/models/ai_color_match/README.md)（色彩管线融合详见[场景线性 RAW 与色彩科学](raw-and-color-science.md)）以共享权重的 MobileNetV3-Large 双分支编码源图 `source` 与参考图 `reference`（均为 `[1,3,256,256]` sRGB），通过**双流特征差分（`feat_ref - feat_src`）**同时驱动两路参数化输出（6 线程 CPU 中位推理仅 `3.45 ms`）：
- **全局色彩映射头**：由 48 组正交色彩基线性组合生成 `17³` 残差三维查找表 `delta_lut [1,17,17,17,3]`；
- **空间-亮度局部仿射头**：预测 `8×16×16×12` 双边仿射网格 `bilateral_grid [1,8,16,16,12]`，捕捉天空压暗、暗部提亮与面部补光等空间相关影调规律。

由于两路预测头均由零偏置特征差分直接驱动，当 `source == reference` 时差分张量恒为零，**从代数结构上严格保证 `delta_lut == 0` 且 `bilateral_grid == 0`（自参照误差精确为 `0.0`）**：

$$\Delta F = \Phi_{\text{MBV3}}(I_{\text{ref}}) - \Phi_{\text{MBV3}}(I_{\text{src}}), \qquad \Delta\text{LUT} = \sum_{k=1}^{48} (\mathbf{w}_k^\top \Delta F)\, B_k, \qquad \mathcal{G}_{\text{bilat}} = W_g \Delta F$$

推理产物交由 `wgpu` 着色器先对 $\operatorname{clamp}(\text{LUT}_{\text{id}} + \Delta\text{LUT}, 0, 1)$ 执行 6-四面体三维插值得到 $c_{\text{lut}}$，再按空间坐标与源像素亮度 $(u, v, Y)$ 对双边网格三线性切片施加局部仿射变换 $(I_3 + \Delta W)\cdot c_{\text{lut}} + \mathbf{b}$，最终在 CIE Lab 空间正交解耦 `Strength`、`Tone`、`Color` 与 AI `SkinProtect` 四维实时滑杆。

### 1.5 稠密几何位移场与条件路由美体

几何形变与液化管线（详见[几何塑形、神经美体与实时液化引擎](geometric-sculpting-and-liquify.md)）直接回归连续二维后向采样位移场：

- **面部轮廓流畅（[`face_fluency_flow`](../../ml/models/face_fluency_flow/README.md)）**：输入对齐人脸 RGB 与轮廓皮肤掩码，首层显式拼接 `[-1, 1]` 归一化 `(x, y)` `CoordConv` 坐标通道以锚定颧弓与下颌角解剖方位，预测 2 通道后向位移场；渲染前依次施加 `3×3` 中值去尖峰、可分离高斯平滑、$C^1$ 连续 `tanh` 软限幅与双向无遮挡置信门控，确保手指、碎发与背景线条零拉扯变形。
- **条件路由与全身位移场（[`body_condition`](../../ml/models/body_condition/README.md) + [`body_shaping`](../../ml/models/body_shaping/README.md)）**：[`body_condition.py`](../../ml/train/body_condition.py) 采用零 BN 折叠 ShuffleNetV2（`[B,3,96,96]` → 2 路路由 logits，6 线程 CPU `0.66 ms`）自动判定默认体型路由；[`body_shaping.py`](../../ml/train/body_shaping.py) 遵循 `pm_body_shaping_inputs_v1` 协议接收 `image [1,3,256,256]`、14 通道骨骼距离覆盖图 `skeleton [1,14,256,256]` 与离散三条件索引 `condition`（图内经 `OneHot` / 条件调制注入瓶颈，代表结构路由而非连续滑杆强度），输出后向位移场 `flow [1,2,256,256]`（6 线程 CPU `7.19 ms`）。
- **11 类局部美体分割（[`body_shaping_local`](../../ml/models/body_shaping_local/README.md)）**：[`body_shaping_local_hybrid.py`](../../ml/train/body_shaping_local_hybrid.py) 采用倒残差 Mobile 瓶颈与行列分解轴向注意力（Axial Attention）混合架构，在 `[B,3,512,384]` 矩形单人框上预测 11 类精细肢体 logits（较旧版多头注意力架构提速 **16.5×–33×**，主验收集 `mIoU 0.8568`），独立拆分上臂、前臂、手掌、大腿与小腿（`class 0` 聚合躯干、头部与背景），确保瘦手臂或瘦腿时不误推邻近躯干与背景。

---

## 2. 复合损失工程与防实拍弱正例塌缩机制

人像精修监督信号具有强烈的空间稀疏性——单张图像内有效像素改动往往不足 1%–5%。若采用常规全图均匀 L1/L2，95% 以上的静止像素梯度会严重稀释编辑响应，迫使网络输出趋零；反之，若为追求低误报而引入强负偏置硬门控或高权重全图静默惩罚，网络虽能在高对比合成强瑕疵上维持响应，却会将实拍照片中 `0.5–3 u8` 的浅痘印、暗光细纹与白皙肤色微瑕一刀切截断清零。

### 2.1 分区残差复合损失与弱信号连续监督

记输入图像为 $I$、监督目标为 $T$、网络输出为 $\hat{Y}$，目标残差与预测残差分别为 $\Delta_t = T - I$、$\Delta_s = \hat{Y} - I$，逐像素跨通道最大目标幅值为 $\delta = \max_c |\Delta_t|$（实现见 [`retouch_objective.py`](../../ml/train/retouch_objective.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py)）。在活跃支撑域（$\delta \ge \tau_{\text{act}} = 3/255$）上，联合优化残差矢量方向余弦与整体能量幅值比：

$$\mathcal{L}_{\text{cos}} = 1 - \frac{\langle \Delta_s^{\text{act}}, \Delta_t^{\text{act}} \rangle}{\lVert\Delta_s^{\text{act}}\rVert_2 \lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}, \qquad \mathcal{L}_{\text{mag}} = \frac{\big|\lVert\Delta_s^{\text{act}}\rVert_2 - \lVert\Delta_t^{\text{act}}\rVert_2\big|}{\lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}$$

完整复合损失按信号强度将像素划分为正交监督区间，先锁定召回幅值、再精准拦截可见误伤：

| 损失分项 | 触发区域与样本条件 | 数学形式与关键阈值 | 消除的退化与塌缩模式 |
|---|---|---|---|
| **主正例幅值加权 + 峰值 L1** | $\delta \ge 3\text{ u8}$ 且 $m > 0$ | 逐像素权重 $w = 1 + 4 \cdot \min(\delta / 0.12, 2.5)$；核心区 $\delta \ge 0.45 \cdot \delta_{\max}$ 叠加峰值 L1 | 防止稀疏显著瑕疵被大面积平整皮肤梯度稀释欠修 |
| **方向余弦 + 幅值比锁** | 具备活跃支撑的正例样本 | 联合约束 $\mathcal{L}_{\text{cos}}$ 与 $\mathcal{L}_{\text{mag}}$，锁定有效幅值比 $r \in [0.85, 1.15]$ | 严禁模型靠整体压低输出幅度来换取表面低误报率 |
| **弱信号段连续监督** | `0.5–3 u8` 弱残差或 `< 40 px` 小目标 | 禁用强负偏置硬门控，施加连续 L1 与平滑局部幅值比锁 | 根治浅色斑、冷白皮微瑕、暗光细纹在实拍域召回塌缩 |
| **静默区越界铰链罚** | 非活跃静默区（$\delta < 0.5\text{ u8}$） | $\max(0, |\Delta_s| - 3/255)$ 越界铰链惩罚（替代重权重全图静默 L1） | 允许亚量化级平滑过渡而不压死弱正例，精准拦截可见误伤 |
| **5 肤色平场零偏色约束** | 5 档代表性肤色纯色平场块 | 约束逐通道全局均值漂移 $\text{DC} = |\mathbb{E}[\Delta_s]| \le 0.10\text{ u8}$ | 彻底消除大面积磨皮、去油或肤色统一带来的偏黄与发灰 |
| **空间梯度与单向去偏项** | 有效掩码支撑域 | 水平/垂直一阶有限差分对齐；去油任务叠加亮度单向非增约束 | 保持原生毛孔颗粒与边缘锐度，防止高光压制演变为异常灰斑 |
| **显式硬负例恒等项** | `is_positive == False` 独立样本 | 有效区内全像素 $|\Delta_s|$ 严格归零（标签上与弱正例物理隔离） | 确保干净原肤、眼神光、卧蚕与未戴眼镜人脸零误改 |

针对活跃面积低于 `0.05%` 的极端稀疏点状任务（如 [`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py) 祛痣），网络进一步解耦为检测头 `prob_head`（连续 Focal BCE + 单图 Hard-Negative OHEM Top-K + 精度偏置 Soft Tversky）与重建头 `repair_head`（仅在目标核及局部环带回传重建梯度），并在独立验证集上标定 $C^1$ smoothstep 死区阈值 `(gate_lo, gate_hi)`。

### 2.2 语义分割损失与验证集概率校准

面部与局部人体分割联合优化 **全像素交叉熵（CE）+ 类别平均 Dice 损失**（见 [`train_face_parsing.py`](../../ml/train/train_face_parsing.py) 与 [`train_body_shaping_local.py`](../../ml/train/train_body_shaping_local.py)）。其中 11 类局部美体分割在计算 Dice 项时显式剔除 `class 0` 背景与躯干聚合类，避免大面积非目标像素淹没手掌、前臂等细小肢体梯度；选模以全类 `mIoU` 联动细小关键类 IoU 为准，并在训练完成后于独立验证集拟合 Platt 校准系数 `(a, b)`，统一跨场景软蒙版响应阈值。

### 2.3 形变位移场平滑与正雅可比防折叠约束

神经形变网络在端点误差（EPE / L1）与活跃变形区 `active_EPE` 之外，叠加**一阶有限差分梯度一致性损失**（[`train_body_shaping.py`](../../ml/train/train_body_shaping.py) 中的 `gradient_error` 直接对齐 $\nabla_x \hat{u}, \nabla_y \hat{u}$ 与监督流场空间导数，而非对位移本身做盲目平滑惩罚，从而在保持形变过渡丝滑的同时不削弱合法的大幅度塑形）。为确保二维空间映射严格双射可逆、杜绝局部像素自交撕裂，训练与验收全程校验位移场**雅可比行列式正定性** $\det(I + \nabla u) > 0$（主验收集要求 `0` 折叠、最小雅可比行列式显著为正，如现役 `body_shaping` 达 `min_det_J = 0.512`），并与 Rust 运行时（[`jacobian/metrics.rs`](../../rust/pm-ai/src/warp/dense/jacobian/metrics.rs)）的中心差分下限 `0.30`、内部松弛下限 `0.25` 及边角阻尼下限 `0.20` 护栏无缝衔接。

---

## 3. 统一资产索引、四桶分层采样与 SHA-256 零泄漏防火墙

### 3.1 十大公开数据集组合与统一 SQLite 资产总库

训练实拍基座由 10 个核心公开数据集按任务域组合构成（官方获取指引与校验工具见 [`ml/README.md`](../../ml/README.md#公开数据集与获取位置) 及只读脚本 [`download_datasets.py`](../../ml/scripts/download_datasets.py)）：

| 业务与算法方向 | 核心公开数据源组合 |
|---|---|
| 面部语义解析、194 点关键点与五官微瑕精修 | FFHQ、CelebAMask-HQ、LaPa、Face Synthetics |
| 高分辨率商业实拍人像精修与服装去褶 | PPR10K、EasyPortrait |
| 全身 29 类 / 局部 11 类人体解析与神经美体 | ATR、CIHP、LIP、EasyPortrait、PPR10K |
| 场景线性影调映射与离线空间语义追色 | MIT-Adobe FiveK 及公开非商业调色三元组数据集 |

在数据基础设施层，PixelMaster 采用 **统一 SQLite 资产总库（5 张核心表：`assets`、`asset_features`、`synthetic_meta`、`blocked_shas`、`training_snapshots`）+ 在线蒸馏** 架构：公开实拍原图原地单份存储，与高分辨率（`min(W, H) >= 1024`，主力原生 2K 级）单功能定向合成专库统一登记入库，彻底淘汰百 GB 级离线预渲染图像大包。训练脚本严格仅按**功能标签（`feature`）**检索样本（与异步合成调度队列物理隔离），仅缓存轻量级关键点与缩略图。针对 Linux Python `forkserver` 多进程机制，所有 PyTorch `Dataset` 均在 `__getitem__` 内懒初始化数据库与内存映射句柄，并在 `__getstate__` 中剥离打开句柄（强制断言序列化体积 `< 20 MB`），配合 `30 GiB` cgroup 内存硬限额彻底杜绝多 worker 内存膨胀。

### 3.2 四桶分层配额采样

为防止峰值显著的 2K 合成样本垄断批次梯度、造成真实相机照片上的轻微需求漏检，所有精修与位移场训练统一实施 **四桶分层配额采样**，并逐轮审计各桶实际命中率：

| 分层采样桶 | 批次配额约束 | 数据构成与场景覆盖 | 核心训练职责 |
|---|---|---|---|
| **实拍强正例桶** | 主干动态配额 | 亚洲棚拍、冷白皙、暖光、暗光、逆光与全身高清实拍显著目标 | 锚定真实相机传感器噪点、自然景深与真实肤质基底 |
| **实拍弱 / 小正例桶** | **固定 `20%–30%`** | 低对比度（`0.5–3 u8`）、小面积（`< 40 px`）或轻微形变实拍样本 | 锁定轻微瑕疵召回率与滑杆低档位线性灵敏度，防弱正例塌缩 |
| **2K 合成专库正例桶** | 长尾补齐配额 | 原生 2K 单一目标定向生成（经抽样质检，数据库级硬约束仅 `split='train'`） | 补齐极端姿态、复杂光影、多元肤色与罕见高难长尾分布 |
| **显式硬负例桶** | **约 `~20%`**（门控任务 `>= 38%`） | 无瑕原肤、自然眼神光、卧蚕、浓密睫毛、清晰下颌线及 5 档肤色平场块 | 压制非目标区幻觉与色偏，且与弱正例样本严格区分 |

### 3.3 原图分组隔离、SHA-256 零泄漏防火墙与对称同步增强

- **`source_id` / `group_id` 原子划分与 SHA-256 全局屏蔽**：所有训练、验证与测试划分强制绑定独立原图 `source_id` 与人物/拍摄组 `group_id`（见 [`build_pair_manifest.py`](../../ml/scripts/build_pair_manifest.py) 与 [`train_body_shaping.py`](../../ml/train/train_body_shaping.py) 的跨集冲突硬阻断），严禁同图左右眼裁片或同场连拍跨集拆散。每个现役功能均使用独立随机种子现生**专属 50 图主验收集**（约 40 张多肤色/多光照针对性正例 + 10 张高难硬负例，绝不从训练池拆图）；全部专属 50 图验收集与独立实拍参考集的原图 SHA-256 永久锁入 `blocked_shas` 表，在资产入库与 DataLoader 采样两级双重硬拦截。
- **实拍域弥合增强与翻转对称同步变换**：在线增强对输入与监督目标同步施加轻度曝光/对比度漂移、色温微调与柔和成像退化（微模糊与传感器噪声），弥合 2K 合成图与实拍外景的域落差，且严禁注入与真实正例混淆的伪负例噪声。涉及水平翻转时严格执行几何与语义同步：
  1. **语义解析**：翻转图像时同步互换全部左右对称器官/肢体类别 ID（眉、眼、耳、上下臂、手、大小腿、鞋等）；
  2. **稠密位移场与人体骨架**：空间水平翻转后**同步取反水平位移分量 `flow[0]` 符号**，并互换骨架热图的左右关节通道；
  3. **单眼定向精修**：统一将观察者右眼水平镜像至左眼规范坐标系对齐推理后再逆镜像回贴，训练期禁止对单眼裁片做无条件随机翻转以保护内外眼角解剖极性。

---

## 4. 纯 FP32 算子融合、生命周期门禁与双层闭环验收

### 4.1 纯 FP32 精度锁定与跨后端 ONNX 算子卫生

1. **纯 FP32 训练与导出**：微幅肤质残差、精细发丝 Alpha 与连续几何位移场默认全程采用纯 **FP32**（显式关闭 `allow_tf32`，禁止盲目开启 `bf16` 或对修图残差做 `FP16` 权重量化，防止 `1–2 u8` 弱尾信号截断及平滑肤色渐变区出现量化色阶断层）。
2. **静态 BN 折叠与零禁算子合同**：含 `BatchNorm2d` 的轻量化骨干在导出前强制执行 `Conv + BN` 静态代数融合与常量折叠，输出单文件 opset 17 ONNX（无外置分片，全图权重与常量通过 `isfinite` 检验）。图级自动审计强制断言 **`Erf = 0`、`BatchNormalization = 0`、`InstanceNormalization = 0`**（修图网络额外断言 `GroupNormalization = 0`），从计算图源头消除近似激活算子在不同硬件 Execution Provider 上的数值分叉与算子回退。
3. **跨运行时逐像素对齐与 6 线程 CPU 测速**：每次导出均在 CPU ONNX Runtime 上与 PyTorch 原生 FP32 输出逐像素比对，硬性要求最大绝对误差 **`< 1e-4`**，并同步采集标准 6 线程 CPU 推理延迟（p50 / p95）与字节体积，保障无独显轻薄本的可用性。

### 4.2 双层闭环验收与 SQLite 模型生命周期门禁

从代码预审、占卡开训、周期早检止损到正式准入部署，全流程由确定性门禁驱动并全程落库留痕：

```mermaid
flowchart LR
    S0["开训前算法与靶点自检 (色序探针 / Oracle 趋零 / Step-0 梯度 / 靶点拼图)"]
    S1["纯 FP32 训练与每 4 轮 EMA 早检 (监控实拍幅值比防弱正例塌缩)"]
    S2["ONNX 算子卫生与 6T CPU 测速 (BN 折叠 / Erf=BN=IN=0 / ORT < 1e-4)"]
    S3["Layer 1 裸模型全量定量对比 (专属 50 图主评 + 实拍参考集 + 双长图)"]
    S4["Layer 2 真实 pm-sdk 与 wgpu 闭环 (RAW 端到端渲染 / 保护区零误伤)"]
    S5["SQLite 模型注册库门禁上线 (PASS 校验 / SHA-256 锁定 / 审计留痕)"]

    S0 --> S1
    S1 --> S2
    S1 -.->|"早检发现实拍 r < 0.50 即刻止损调参"| S0
    S2 --> S3
    S3 --> S4
    S4 --> S5
```

- **开训前预审与四项硬自检**：上卡前必须完成独立代码与算法合同审查（核对前/后处理与 Rust 运行时一致性），并实证通过输入色序（RGB / BGR）与值域探针、Oracle 恒等自检损失 `≈ 0`、Step-0 各损失分项梯度量级平衡，以及 `(原图 / 监督目标 / 支持掩码 / 保护禁区)` 四联靶点拼图目视确认，杜绝掩码过度腐蚀裁零核心正例。
- **每 4 轮 EMA 不中断早检止损**：训练全程维护指数移动平均（EMA）权重，每逢 `epoch % 4 == 0` 在后台离线导出 ONNX 并全量跑通专属 50 图与实拍参考集（严禁抽样替代）。一旦早期轮次出现“专属 50 图幅值比 `r ≈ 0.85+`，但实拍参考集方向余弦 `cos >= 0.70` 且幅值比 `r < 0.50`”的典型实拍弱正例塌缩特征，立即触发预警止损并回调配额或静默阈值，避免无效算力消耗。
- **Layer 1 + Layer 2 双层统一验收标准**：候选模型必须依序通过裸模型像素级定量验收与真实 Rust 引擎端到端渲染验收：

| 验收层级 | 评估范围与执行方式 | 核心硬性准入门槛 |
|---|---|---|
| **Layer 1：裸模型全量定量与双长图** | 每功能独立专属 50 图主验收集 + 191 张独立实拍参考集全量推理（剥离上游检测/分割覆盖率单独统计），所有误差均在原始未压缩像素上计算 | 有效正例 `N >= 15`（不足标 `PENDING_50` 禁放行）、`cos_med >= 0.85`（`p10 >= 0.70`）、有效幅值比 `r_med ∈ [0.80, 1.20]`、误报率 `FP% <= 1.5%`、5 肤色平场 `DC <= 0.10 u8`、`zero_mask_max == 0.0`、`Erf=BN=IN=0`、PyTorch↔ORT `< 1e-4`；强制产出“原图 / 候选 / 基准”三联长图与标注放大倍数的像素差值长图 |
| **Layer 2：真实 Rust `pm-sdk` / `wgpu` 闭环** | 接入原生无头 [`pm-sdk`](../../rust/pm-sdk/src/lib.rs) 与 `wgpu` 着色管线，端到端渲染实拍 RAW、专属 50 图锚点与 Layer 1 最差 Top-5 难例 | 上游语义蒙版串联与 ROI 逆回投零错位；滑杆 `0 / 50 / 100` 呈单调平滑线性响应；虹膜瞳孔、自然眼神光、卧蚕、睫毛、发际线与背景保护区绝对零误伤；交互视口预览与受限显存分块全尺寸导出像素一致 |

- **SQLite 模型生命周期总库与原子部署门禁**：为杜绝散乱手工替换权重或覆盖历史失败记录，全部自训模型的演进闭环统一纳入 6 表 SQLite WAL 模型生命周期库治理：
  1. `models` 与 `model_runs`：登记功能契约、专属 50 图验收集绑定关系、训练数据快照哈希、架构与输入色序及父代检查点血缘；
  2. `model_artifacts` 与 `eval_records`：绑定导出 ONNX 的 SHA-256、算子卫生体检报告、6 线程 CPU 分位延迟（p50 / p95）及不可覆盖的历次 Layer 1 / Layer 2 定量评分与对比长图路径；
  3. `model_issues` 与 `deployments`：追踪失败样本的缺陷根因分类、修复方案闭环状态，以及每一次准入上线或版本回滚的审计流水。

> [!NOTE]
> **零手工拷贝上线准则**：任何候选权重均须由自动化晋升门禁统一校验 `算子卫生通过 (hygiene_pass == 1) + 双层验收评级 PASS + 零未闭环 P0 缺陷`，校验通过后自动备份旧版权重并同步更新 [`config/model-manifest.json`](../../config/model-manifest.json) 与 [`config/local-retouch.json`](../../config/local-retouch.json) 中的字节大小及 SHA-256 指纹；Rust 运行时在创建 ONNX Session 前强制复核指纹一致性，构成从离线训练到客户端本地推理的完整确定性信任链。

---

## 5. 延伸阅读

- [公开文档索引](../README.md)
- [原生 Rust 架构设计（8 Crate 分层、场景线性 GPU 管线与多级缓存）](architecture.md)
- [场景线性 RAW 解码、DCP 色彩科学与空间语义追色管线](raw-and-color-science.md)
- [多人身份追踪、194 点全头颅定位与分层语义蒙版引擎](multi-person-and-masking.md)
- [人像与服装 AI 精修引擎（ROI 调度、分频合成与 L3 零回读传递）](portrait-retouch-engine.md)
- [几何塑形、神经位移场美体与正雅可比实时液化引擎](geometric-sculpting-and-liquify.md)
- [ML 训练工具链、公开数据集获取指引与逐模型合同索引](../../ml/README.md)
- [生产与开发模型完整性校验清单 `config/model-manifest.json`](../../config/model-manifest.json)
