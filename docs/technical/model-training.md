# 模型训练算法、架构与工程方法论

PixelMaster Studio 的全本地 AI 能力覆盖语义解析、像素级人像与服装精修、空间语义追色和神经形变四大领域。为在消费级 GPU 与多核 CPU 上同时满足实时交互延迟与影楼级画质，训练体系按任务物理本质严格分流网络结构，以防幅值塌缩的复合损失和四桶分层采样弥合实拍域落差，并在导出与上线前通过纯 FP32 算子卫生和双层闭环验收锁定跨平台数值精度。

---

## 1. 任务分流与网络架构设计

不同视觉任务对感受野、空间频率与数值灵敏度的物理要求截然不同。PixelMaster 拒绝用单一骨干套用所有功能，而是按五类任务范式进行架构分流：

| 任务范式 | 代表模型 | 核心架构特征 | 关键工程约束 |
|---|---|---|---|
| 语义解析与精细抠图 | `face_parser`、`body_parser`、`matting_refine`、`person_role`、`scene_pet_seg`、`pm_landmark_{142,ext52}` | 轻量化预训练骨干 + 多尺度解码器（FPN / DPT / DSNT） | 多头解耦、Platt 概率校准、小目标二次放大融合 |
| 像素级微瑕疵与高频修图 | `face_blemish`、`face_mole`、`face_wrinkles`、`face_deoil`、`hair_flyaway`、`body_blemish` 等 | 纯 FP32 PreAct ResUNet / RegNet 残差编码-跳连结构 | 全分辨率 RGB 跳连、掩码零区精确直通、禁 `GN`/`IN` |
| 多阶段协同精修 | `clothes_wrinkle_{guide,repair}`、`eyelid_{generator,remover}`、`glasses_{gate,glare}`、`face_neutral_gray_{flat,stereo}`、`eye_bag` + `eye_aegyosal_seg` | 门控 / 引导 / 分频解耦双网串联 | 频段与语义保护解耦、杜绝跨区误触发 |
| 空间语义追色 | `ai_color_match` | 双图共享 MobileNetV3-Large + `17³` 残差 3D LUT + `8×16×16×12` 双边仿射网格 | 结构级自参照严格恒等 `0.0` |
| 几何位移场与条件塑形 | `face_fluency_flow`、`body_shaping`、`body_condition`、`body_shaping_local` | 坐标感知 U-Net / 条件光流网 / 轴向注意力分割网 | 正雅可比防折叠约束、局部器官独立切分 |

### 1.1 语义解析、关键点与精细抠图

- **26 通道面部语义解析（[`face_parser`](../../ml/models/face_parser/README.md)）**：采用纯 FP32 EfficientNet-B2 编码-解码网络（输入 `input [1,3,512,512]` ImageNet 归一化 RGB，输出 `output [1,26,512,512]`）。输出采用 **22 + 4 双头解耦**：`0..22` 通道执行互斥 `softmax` 预测面部器官主类，`22..26` 通道执行独立 `sigmoid` 预测睫毛、鼻孔、胡须与颈肩外延皮肤，避免细碎重叠结构在互斥归一化中被大面积皮肤类淹没。仓库同时提供基于多尺度条状卷积注意力（MSCAN）与 FPN 的公开 22 类基础训练配方 [`ml/train/train_face_parsing.py`](../../ml/train/train_face_parsing.py)。
- **29 类人体语义与四任务软蒙版（[`body_parser`](../../ml/models/body_parser/README.md)）**：以 DINOv2-Small 为视觉骨干、DPT 为多尺度解码头，输入等比 letterbox 归一化图像（补边色 RGB `[124, 116, 104]`），并行输出 29 类人体语义 `semantic_logits`（类别定义见 [`goliath29_v1.json`](../../ml/config/body_parsing/goliath29_v1.json)）与 4 任务独立 `sigmoid` 通道 `task_logits`（`BodySkin`、`Clothes`、`Hair`、`Person`，定义见 [`retouch_mask_v1.json`](../../ml/config/body_parsing/retouch_mask_v1.json)）。训练后在独立验证集上拟合每任务的 **Platt 标定参数 `(a, b)`**（$p = \sigma(a \cdot z + b)$）并写入 ONNX 元数据，由运行时在逆回投原图坐标后统一校准，而非烘焙进 logits。针对远景单人或多人合影，Rust 运行时（[`body_parser.rs`](../../rust/pm-ai/src/body_parser.rs)）对画面面积占比低于 `35%` 的人物自动按检测框裁切放大执行二次解析，并通过测地归属切分（最多支持 4 个人物槽位）融回全图，消除小占比人物边缘锯齿。
- **伴随细化与 194 点几何基准**：
  - [`matting_refine`](../../ml/models/matting_refine/README.md)：接收 `[N,4,256,256]`（RGB + 粗前景概率引导），输出精细前景软 Alpha，修补碎发、薄纱与复杂背景交界。
  - [`person_role`](../../ml/models/person_role/README.md)：接收 `[N,3,128,128]` 对齐人脸，输出 4 类角色 logits（女性 / 男性 / 儿童 / 老人）与归一化年龄，支持儿童保护与多人分角色调节。
  - [`scene_pet_seg`](../../ml/models/scene_pet_seg/README.md)：接收 `[1,3,512,512]` 全图 RGB，输出 12 类天空、植被、建筑、水面、地面与宠物语义 logits。
  - [`pm_landmark_142`](../../ml/models/pm_landmark_142/README.md) 与 `pm_landmark_ext52`：分别采用 EfficientNet-B0 FPN + DSNT（`192×192` → 142 基础点 + 逐点遮挡可见度 + 3D 欧拉姿态角）与 MobileNetV3-Large Umeyama 对齐 FPN + DSNT（`128×128` → 52 额头/发际线/颅顶扩展点），合并构成 194 点全头颅几何基准。

### 1.2 像素级微瑕疵与高频修图

- **残差跳连骨干**：微瑕疵、细纹与高频肤质修图采用紧凑全卷积纯 FP32 **PreAct ResUNet / RegNet 风格编码-解码残差网络**，以及配备 SE 通道注意力与多尺度空洞瓶颈（`dilation = 1 / 2 / 4`）的 4/5 级 U-Net（见 [`train_retouch_v2.py`](../../ml/train/train_retouch_v2.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`masked_body_unet.py`](../../ml/train/masked_body_unet.py)）。5 级结构（1/32 瓶颈）提供覆盖全头或躯干的全局解剖上下文，避免将鼻孔、眼线或颈影误判为瑕疵；输出头使用无界线性残差（`residual_scale = 1.0`、零偏置极小方差初始化），既保证初始状态近似恒等映射，又避免小缩放上限截断白发变黑或深折痕等大动态修复。
- **全分辨率 RGB 跳连与掩码外严格零误差直通**：四通道（RGB + Mask）网络在输入端始终保留完整自然背景与五官 RGB 上下文（不预先将掩码外像素置黑），在最浅层保留全分辨率 `in_RGB` 跳跃通路，并在输出端显式执行：

```python
out = torch.where(mask > 0, rgb + residual, rgb)
```

该结构从计算图层面保证所有 `mask == 0` 区域与输入逐比特恒等（`zero_mask_max == 0.0`），同时避免将软掩码在网络内外重复相乘导致过渡带幅值衰减：

```text
rgb [B,3,H,W] + mask [B,1,H,W] (保留自然背景上下文，不预置黑)
   │
   ├──► 全分辨率浅层跳跃通路 (in_RGB skip，保留 1–3 px 毛孔/细纹高频)
   └──► 4/5 级 PreAct ResUNet / SE + 多尺度空洞瓶颈 (dilation=1/2/4)
           │
           ▼
      residual [B,3,H,W] (residual_scale=1.0 无界线性输出，零偏置小方差初始化)
           │
           ▼
      out = torch.where(mask > 0, rgb + residual, rgb)  ──► 掩码零区精确 0.0 漂移
```

- **为何禁用 `GroupNorm` / `InstanceNorm` 与大步长分类下采样**：
  1. `InstanceNorm` 在单张图内强制归一化通道均值与方差，会抹除皮肤绝对亮度与局部色度基准，在不同背景占比与光线条件下引发整体色偏；
  2. `GroupNorm` 在动态分辨率或瓦片分块拼接推理时，各分块统计量相互独立，容易在拼接接缝处引入肉眼可见的亮度台阶；
  3. 面向图像分类的激进首层下采样（如 `stride = 4` stem 或 `Focus 2×2` 空间折叠）在进入深层前就将 `1–3 px` 的毛孔、斑点、细纹与碎发高频细节混叠抹平，因此像素级修图网络始终维持全分辨率浅层特征支路与双线性平滑上采样。

### 1.3 多阶段协同架构

当单一端到端网络面临大视野结构理解与高频纹理保真冲突，或需要显式区域门控与解剖保护时，拆分为轻量多阶段协同管线：

| 功能 | 第一阶段（引导 / 门控 / 分频） | 第二阶段（细节修复 / 保护融合） | 解耦收益 |
|---|---|---|---|
| 服装去褶 | [`clothes_wrinkle_guide`](../../ml/models/clothes_wrinkle_guide/README.md)（动态空间尺寸，输出三路低/中频褶皱引导场） | [`clothes_wrinkle_repair`](../../ml/models/clothes_wrinkle_repair/README.md)（拼接下采样引导与原图 RGB 执行细节修复） | 抚平大面积衣物折痕的同时完整保留织物纹理、印花与纽扣 |
| AI 双眼皮 | `eyelid_remover`（`512×512` 预处理杂乱原褶皱） | [`eyelid_enhance`](../../ml/models/eyelid_enhance/README.md) 的 `eyelid_generator`（`256×256` 接收 `rgb + guide` 生成自然上眼睑褶皱） | 在统一单眼规范坐标系中稳定控制褶皱弧度，排除巩膜、虹膜与眉毛 |
| 眼镜去反光 | `glasses_gate`（独立镜片佩戴置信度分类门控） | [`glasses_glare`](../../ml/models/glasses_glare/README.md)（RGB 编码主干去反光 + 运行时瞳孔低亮度防压暗护栏） | 强抑制白雾/镀膜/无框炫光，且裸脸高光与自然眼神光绝对零误触发 |
| 中性灰磨皮 | [`face_neutral_gray`](../../ml/models/face_neutral_gray/README.md) 的 `flat`（`768×768` 4ch 输出平整肤质） | `stereo`（`768×768` 5ch 输出五官与轮廓双路立体光影权重） | 平光柔化与骨相立体塑光独立解耦，双滑杆互不串扰 |
| 祛眼袋与保卧蚕 | [`eye_bag`](../../ml/models/eye_bag/README.md)（眼袋修复主网） | [`eye_aegyosal_seg`](../../ml/models/eye_aegyosal_seg/README.md)（`128×384` 双眼中带预测连续卧蚕概率 $W$，平滑后以 $1 - \text{keep} \cdot W$ 衰减眼袋权重） | 消除疲态眼袋的同时精准保住笑眼卧蚕，不改变原生眼形 |

### 1.4 空间语义追色（`ai_color_match`）

[`ai_color_match`](../../ml/models/ai_color_match/README.md) 以轻量化双流视觉编码结合参数化色彩网格，兼顾全局色调迁移与空间局部影调控制：

```text
source    [1,3,256,256] ─┐
                         ├─► 共享 MobileNetV3-Large ──► 特征差分 (ref - src)
reference [1,3,256,256] ─┘          │
                                    ├──► 48 基线性组合 ──► delta_lut      [1,17,17,17,3]
                                    └──► 空间仿射头   ──► bilateral_grid [1,8,16,16,12]
                                                                │
              wgpu 6-四面体 LUT 插值 + 三线性切片 (I + ΔW)·c_lut + b ──► CIE Lab 解耦调节
```

- **结构级自参照严格恒等**：两路预测均由参考图与源图的特征差分条件驱动。当 `source == reference` 时，差分张量恒零，从代数结构上严格保证 `delta_lut = 0` 且 `bilateral_grid = 0`（自参照误差 `0.0`），无须后处理特判即可杜绝零漂移失真。
- **渲染端解耦控制**：推理产物送入 `wgpu` 着色管线，在 CIE Lab 空间分离提供 `Strength`、`Tone`、`Color` 与 AI `SkinProtect` 四维无级调节。

### 1.5 几何位移场塑形与条件路由

- **面部轮廓流畅（[`face_fluency_flow`](../../ml/models/face_fluency_flow/README.md)）**：输入对齐人脸 RGB 与皮肤/轮廓掩码，编码器首层显式拼接 `[-1, 1]` 归一化 `(x, y)` `CoordConv` 坐标通道以感知颧颊与下颌解剖方位，输出 2 通道归一化后向位移场；渲染前经 `3×3` 中值去尖峰、可分离高斯平滑与 $C^1$ `tanh` 软限幅约束最大位移，并结合双向遮挡置信门控防止手指、发丝与背景被误拉扯。
- **全身美体条件路由与位移场（[`body_condition`](../../ml/train/body_condition.py) + [`body_shaping`](../../ml/train/body_shaping.py)）**：`body_condition` 采用零 BN 折叠的 ShuffleNetV2 空间编码网络（`[B,3,96,96]` → 2 路路由 logits）选择默认体型分支；`body_shaping` 接收 `image [B,3,256,256]`、14 通道骨架热图 `skeleton [B,14,256,256]` 与离散 `condition` 整数索引（图内经 `OneHot` 展开拼接，表示结构路由而非滑杆强度），预测 2 通道后向位移场 `flow [B,2,256,256]`。
- **11 类局部美体分割（[`body_shaping_local`](../../ml/train/body_shaping_local_hybrid.py)）**：采用倒残差 Mobile 块与行列分解轴向注意力（Axial Attention）混合架构，输入 `[B,3,512,384]` 矩形单人框，输出 11 类精细局部分割 logits，独立区分手臂、手掌、大腿与小腿等部位（`class 0` 聚合背景与非目标躯干），确保局部塑形不误推背景或邻近肢体。

---

## 2. 损失函数设计与防弱正例塌缩机制

像素级修图目标在空间上高度稀疏（单张图有效改动常不足 1%–5%）。若直接使用全图 L1/L2，梯度会被 95%+ 的静止背景淹没，导致预测幅值系统性萎缩；反之，若盲目堆叠重权重背景惩罚或强负偏置硬门控，则会出现“合成强正例召回正常，但实拍弱/小正例全面塌缩”的典型失衡。PixelMaster 通过分区复合损失解决这一矛盾。

### 2.1 损失分项与物理目标汇总

记输入为 $I$、监督目标为 $T$、模型输出为 $\hat{Y}$，目标与预测残差分别为 $\Delta_t = T - I$、$\Delta_s = \hat{Y} - I$，像素最大通道改动量 $\delta = \max_c |\Delta_t|$（实现参考 [`retouch_objective.py`](../../ml/train/retouch_objective.py)、[`qyg_residual.py`](../../ml/train/qyg_residual.py) 与 [`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py)）。对具备有效活跃支撑（$\delta \ge \tau_{\text{act}} = 3/255$）的正例样本，方向与幅值联合约束定义为：

$$\mathcal{L}_{\text{cos}} = 1 - \frac{\langle \Delta_s^{\text{act}}, \Delta_t^{\text{act}} \rangle}{\lVert\Delta_s^{\text{act}}\rVert_2 \lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}, \qquad \mathcal{L}_{\text{mag}} = \frac{\big|\lVert\Delta_s^{\text{act}}\rVert_2 - \lVert\Delta_t^{\text{act}}\rVert_2\big|}{\lVert\Delta_t^{\text{act}}\rVert_2 + \epsilon}$$

各分区损失项的触发条件与物理分工如下：

| 损失项 | 作用区域 | 形式 / 关键阈值 | 防范的退化模式 |
|---|---|---|---|
| 活跃区加权 L1 + 峰值 L1 | $\delta \ge 3\text{ u8}$ 且 $m > 0$ | 权重 $w = 1 + 4 \cdot \min(\delta / 0.12, 2.5)$；峰值 $\delta \ge 0.45 \cdot \delta_{\max}$ 叠加项 | 防止稀疏强瑕疵被大面积静止皮肤梯度稀释 |
| 方向余弦 + 幅值比锁 | 具备有效活跃支撑的正例 | 联合优化 $\mathcal{L}_{\text{cos}}$ 与 $\mathcal{L}_{\text{mag}}$，约束有效幅值比 $r \in [0.85, 1.15]$ | 杜绝靠整体缩小编辑强度换取表面低误报 |
| 弱信号连续监督 | `0.5–3 u8` 弱正例与 `< 40 px` 小目标 | 无强负偏置硬门控，保留连续 L1 与平滑幅值比监督 | 防止浅痘印、暗光细纹与白皙低对比正例塌缩清零 |
| 静默区越界铰链罚 | 非活跃静默区 | 仅对越界 $\ge 3\text{ u8}$ 的误修施加铰链惩罚 | 避免重权重全图静默 L1 压死合法弱正例，同时拦截可见误伤 |
| 5 肤色平场零偏色 DC 约束 | 5 档代表性肤色纯色平场块 | 约束逐通道均值偏移 $\text{DC} \le 0.10\text{ u8}$ | 彻底消除磨皮 / 去油导致的整体偏黄、发灰或色温漂移 |
| 空间梯度 + 单向 / 去偏正则 | 有效支持域 | 水平/垂直一阶差分对齐；去油任务叠加亮度单向罚与强/普肤均值对比去偏 | 保护毛孔与边界锐度，杜绝局部异常提亮 |
| 显式负例恒等项 | `is_positive == False` 样本 | 全有效区预测残差 L1 归零（与弱正例严格分离） | 约束干净皮肤、原生痣、眼神光与裸脸严格零误改 |

- **极稀疏点状任务解耦门控**：对祛痣这类活跃面积不足 0.05% 的点状目标（[`train_quzhi_gated.py`](../../ml/train/train_quzhi_gated.py)），拆分为检测头 `prob_head`（连续 Focal BCE + 单图 Hard-Negative OHEM Top-K BCE + 精度偏置 Soft Tversky）与皮肤重建头 `repair_head`（仅在目标核 + 环带监督，不被 99.98% 背景稀释），并在验证集上标定 $C^1$ smoothstep 死区门控 `(gate_lo, gate_hi)`。

### 2.2 语义分割损失与概率校准

- 面部与局部人体分割联合优化 **像素交叉熵（CE）+ 类别 Dice 损失**（[`train_face_parsing.py`](../../ml/train/train_face_parsing.py)、[`train_body_shaping_local.py`](../../ml/train/train_body_shaping_local.py)）。局部美体分割在计算 Dice 时显式排除 `class 0` 背景通道，防止背景像素压倒手掌、脚踝等小部位梯度。
- 选模以全类别 `mIoU` 为主并联动关键细小类别 IoU；多任务软蒙版在模型参数冻结后通过独立验证集拟合 Platt 校准系数 `(a, b)`，确保跨光照与不同人物占比下的概率输出具备一致语义阈值。

### 2.3 形变位移场平滑与正雅可比正则

- 神经形变训练在逐像素端点 L1 / EPE 误差之外，叠加**一阶有限差分梯度一致性损失**（[`gradient_error`](../../ml/train/train_body_shaping.py) 直接对齐 $\nabla_x \hat{u}$、$\nabla_y \hat{u}$ 与目标梯度，在平滑形变过渡的同时不错误抑制合法的大幅度塑形）。
- 为保证双射平滑变形且不发生像素自交撕裂，训练与评估全程监控位移场的**雅可比行列式** $\det(I + \nabla u) > 0$（验证门禁要求 0 折叠、最小雅可比行列式显著大于 0）；Rust 运行时（[`jacobian/metrics.rs`](../../rust/pm-ai/src/warp/dense/jacobian/metrics.rs)）进一步以中心差分下限 `0.30`、内部松弛下限 `0.25` 与边角下限 `0.20` 执行调和松弛与边角阻尼护栏。

---

## 3. 数据构建、分层采样与在线增强

### 3.1 公开数据集组合与统一资产索引

PixelMaster 的训练素材以 10 个核心公开数据集为实拍基座（官方获取方式见 [`ml/README.md`](../../ml/README.md#公开数据集与获取位置) 与 [`ml/scripts/download_datasets.py`](../../ml/scripts/download_datasets.py)）：

| 应用方向 | 公开数据源 |
|---|---|
| 面部解析、关键点与五官精修 | FFHQ、CelebAMask-HQ、LaPa、Face Synthetics |
| 高清实拍人像精修与服装去褶 | PPR10K、EasyPortrait |
| 全身 / 局部人体解析与神经美体 | ATR、CIHP、LIP、EasyPortrait、PPR10K |
| 影调映射与空间语义追色 | MIT-Adobe FiveK 与公开调色三元组数据集 |

在数据工程侧，训练体系采用 **单一统一资产索引 + 在线蒸馏** 架构：公开实拍原图原地单份存储，配合原生高分辨率（`min(W, H) >= 1024`，主力 2K 级）单目标合成专库统一登记至 SQLite 资产总库。训练脚本仅按**功能维度（`feature`）**检索样本并在线计算监督目标，只保留轻量级关键点与缩略图缓存，不再铺设百 GB 级离线预计算图像大包。PyTorch `Dataset` 在 `__getitem__` 内懒加载数据库与内存映射句柄并在 `__getstate__` 中剔除打开句柄，确保 Linux `forkserver` 多 worker 下内存占用稳定可控。

### 3.2 四桶分层配额采样

为防止高幅值合成图垄断梯度、导致实拍轻微需求漏检，精修与光流训练统一执行 **四桶分层配额采样** 并实时记录每个 epoch 的真实命中占比：

| 分层采样桶 | 目标配额 | 样本来源与分布特征 | 核心作用 |
|---|---|---|---|
| 实拍强正例桶 | 主干配额 | 亚洲棚拍、冷白皙、暖光、暗光、逆光与全身等真实业务域显著目标 | 锚定真实相机成像、肤质噪点与自然光照分布 |
| 实拍弱 / 小正例桶 | **固定 `20%–30%`** | 低峰值、小面积或低对比度实拍样本 | 稳住轻微需求召回与线性滑杆响应，防止实拍弱正例塌缩 |
| 2K 合成专库正例桶 | 补齐长尾配额 | 原生 2K 单功能定向生成（严格仅允许 `split = 'train'`） | 补齐罕见姿态、极端光照、多肤色与长尾高难案例 |
| 显式硬负例桶 | **约 `~20%`**（门控任务 `≥ 38%`） | 天然干净皮肤、眼神光、原生痣、浓密睫毛、清晰下颌线与 5 档纯色平场块 | 压制非目标区误报，同时与弱正例标签严格隔离 |

### 3.3 原图 / 人物分组零泄漏防火墙

- **分组原子划分**：所有训练、验证与测试切分严格按 **原图 `source_id` 与人物/拍摄组 `group_id`** 绑定（见 [`build_pair_manifest.py`](../../ml/scripts/build_pair_manifest.py) 与 [`train_body_shaping.py`](../../ml/train/train_body_shaping.py) 的跨 split 冲突硬拦截），严禁同一原图的左右眼裁片、多人同框裁片或派生版本跨集泄漏。
- **SHA-256 防火墙隔离**：每个功能均维护独立生成的专属 50 图主验收集（约 40 张覆盖多肤色/光照/角度的针对性正例 + 10 张高难硬负例，使用独立种子生成并经拼图板目视核验，绝不从训练合成池拆图）；全部专属验收集与独立实拍参考集的原图 SHA-256 永久写入全局屏蔽表，在数据入库与训练采样两级硬阻断。

### 3.4 在线增强与左右翻转同步变换

- **域弥合增强**：训练期对输入与目标同步施加温和的曝光/对比度漂移、色温微调及轻度成像退化（柔和模糊/传感器微噪），弥合高锐度 2K 合成图与实拍外景的画质落差；严禁构造与真实正例视觉混淆的伪负例扰动。
- **左右对称翻转同步约束**：
  - **语义分割**：水平翻转图像与标签时，必须同步互换所有左右成对类别索引（如左/右眉、左/右眼、左/右耳、左/右臂、左/右手、左/右腿、左/右鞋）；
  - **几何位移场与骨架**：水平翻转图像与位移场空间维后，必须**同步取反水平分量 `flow[0]` 的符号**，并互换骨架热图中左右关节点通道；
  - **单眼定向任务**：推理与训练统一采用规范朝向对齐（将观察者右眼水平镜像至左眼规范坐标系推理后再逆翻转回贴），训练阶段禁止对单眼裁片执行无条件随机翻转以免破坏内外眼角解剖结构。

---

## 4. 数值精度、ONNX 导出规范与双层验收闭环

### 4.1 纯 FP32 精度与跨后端算子卫生

1. **纯 FP32 训练与导出**：微幅肤质修图、高精发丝细化与连续位移场回归默认采用纯 **FP32**（显式关闭 TF32，禁止盲目启用 `bf16` 或 `FP16` 量化导致 `1–2 u8` 弱尾信号断层与平滑肤色出现色阶台阶）。
2. **BN 融合与零禁算子**：若轻量化分类或语义骨干在训练期包含 `BatchNorm2d`，导出前强制执行 `Conv + BN` 静态折叠与常量折叠；导出后的单文件 ONNX（opset 17，无外置 `.data` 分片，全量权重与常量经 `isfinite` 校验）必须通过图级算子体检：**`Erf = 0`、`BatchNormalization = 0`、`InstanceNormalization = 0`**（修图网络同时满足 `GroupNormalization = 0`），彻底规避 CUDA / CoreML / CPU 跨执行后端的近似实现差异与性能回退。
3. **数值一致性与实机测速**：所有导出模型在 CPU ONNX Runtime 上与 PyTorch 浮点输出逐像素比对，要求最大绝对误差 **`< 1e-4`**；同步记录标准 6 线程 CPU 推理延迟（p50 / p95）与模型体积，确保无独显环境亦可流畅运行。

### 4.2 开训前自检、EMA 周期检视与双层闭环验收

- **开训前四项自检**：启动正式 GPU 训练前依次核实：输入色序（RGB/BGR）与值域实证探针、Oracle 恒等自检损失趋零、Step-0 各损失分项梯度量级平衡，以及小样本 `(原图 / 目标 / 支持掩码 / 保护区)` 拼图目视确认，防止掩码腐蚀或坐标对齐误差造成无效训练。
- **EMA 周期不中断检视**：训练全程维护参数指数移动平均（EMA），并在每 4 轮（`epoch % 4 == 0`）不中断训练落盘 EMA 权重、离线导出 ONNX 并执行全量验收集对照。若早期轮次出现“合成验收集幅值比正常，但实拍参考集方向余弦较高（`>= 0.70`）而幅值比骤降（`< 0.50`）”，即刻触发实拍弱正例塌缩预警并及时止损调参。
- **双层统一闭环验收**：任何新训或重训模型均须按序通过两层独立闭环后方可更新部署清单：

| 验收层级 | 评估范围与执行方式 | 核心通过门槛 |
|---|---|---|
| **Layer 1（裸模型全量定量 + 双长图）** | 每模型专属 50 图主验收集 + 独立实拍参考集全量推理（剥离上游分割/检测漏检），指标一律基于原始未压缩像素计算 | 有效正例 `N >= 15`、`cos_med >= 0.85`（`p10 >= 0.70`）、`r_med ∈ [0.80, 1.20]`、`FP% <= 1.5%`、纯色 `DC <= 0.10 u8`、`zero_mask_max == 0.0`、`Erf=BN=IN=0`、PyTorch↔ORT `< 1e-4`；产出原图/候选/基准三联长图 + 标注放大倍数的差值长图 |
| **Layer 2（真实 Rust `pm-sdk` / `wgpu` 闭环）** | 直接接入原生 [`pm-sdk`](../../rust/pm-sdk/src/lib.rs) 与 `wgpu` 渲染管线，覆盖实拍 RAW、专属验收集锚点与 Layer 1 最差 Top-5 难例 | 上游蒙版串联与 ROI 逆投影无错位、滑杆 `0 / 50 / 100` 单调线性响应、虹膜瞳孔 / 卧蚕 / 睫毛 / 发际线与背景保护区零误伤、视口预览与全尺寸分块导出像素一致、零未闭环 P0 缺陷 |

完整训练到上线闭环遵循确定性流水线，避免单点盲目替换：

```text
开训前自检 (色序探针 · Oracle≈0 · Step-0梯度 · 靶点拼图)
   │
   ▼
纯 FP32 训练 + EMA 维护 ──► 每 4 轮不中断导出 ONNX (BN折叠 · Erf=BN=IN=0 · ORT<1e-4)
   │                                │
   │                                ▼ (早检发现弱正例塌缩即刻止损调参)
   ▼
Layer 1 全量定量 + 双长图 (专属 50 图主评 + 独立实拍参考)
   │
   ▼
Layer 2 真实 Rust pm-sdk / wgpu 端到端渲染与保护区零误伤验收 ──► 准予登记上线
```

---

## 相关文档

- [公开文档索引](../README.md)
- [原生多模型推理管线设计记录](inference-pipeline.md)
- [模型训练源码、公开数据指引与接口规范](../../ml/README.md)
- [模型配置清单 `config/model-manifest.json`](../../config/model-manifest.json)
