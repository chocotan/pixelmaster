# `face_fluency_flow` — AI 面部轮廓流畅 模型训练指南

| 属性 | 说明 |
|---|---|
| 模型标识 | `face_fluency_flow` |
| 中文功能 | AI 面部轮廓流畅（`faceFluency`，颊颌缘平滑神经位移场） |
| 所属类别 | 神经变形与美型 |
| 通用训练架构 | `FaceSmoothFlowUNet`（4 级下采样 GroupNorm + SiLU 残差 U-Net + 内部 2 通道 `CoordConv`），定义于 [train_face_fluency_flow.py](../../train/train_face_fluency_flow.py) |
| 输入张量 | `rgb_mask`: `[B, 4, 256, 256]` `float32`，CHW，`[R, G, B, face_skin_mask]` 范围 `[0,1]` |
| 输出张量 | `flow`: `[B, 2, 256, 256]` `float32`，规范 256×256 空间归一化后向位移 `(dx, dy)`（推理端乘 `256.0` 转回像素位移） |
| ONNX 规格 | 动态空间轴（默认 256×256），opset 17，部署体积约 `7.5 MB` |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |
| **LaPa (22K)** | https://github.com/JDAI-CV/lapa-dataset | `ml/data/shared/lapa/` | 原始目录结构 |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不附带本任务所需的对齐轮廓位移场目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

## 2. 预处理：5 点规范对齐与 Rust C¹ `tanh` 标定

- **规范对齐协议（256×256）**：每张检测到的人脸由 5 点关键点（左眼、右眼、鼻尖、左嘴角、右嘴角）经二维相似变换对齐到规范 256×256 模板 `CANONICAL_5PT_SMOOTH`：`[(95.7, 119.0), (160.3, 119.0), (128.0, 157.9), (98.7, 185.7), (157.3, 185.7)]`。第 1–3 通道为双线性采样的 RGB `[0, 1]`，第 4 通道为同坐标系采样的面部皮肤掩码 `face_skin` `[0, 1]`（当语义分割缺失时退化为规范软椭圆先验）。
- **网络结构与坐标感知**：`FaceSmoothFlowUNet` 在编码器入口自动拼接 `[-1, 1]` 归一化 `(x, y)` 坐标图（共 6 通道输入至 `e1`），使卷积网络显式感知左右颧颊与下颌位置；编码器通道为 `32/64/128/192` + `256` 瓶颈 + 4 级双线性跳接解码器，末端输出 2 通道归一化后向位移场。
- **推理反投影与 Rust C¹ `tanh` 标定**：
  1. 推理输出乘以 `256.0` 得到规范空间像素位移，随后经 `smoothed_residual_field()` 执行 **3×3 中值去尖峰** + **可分离高斯平滑（`R = 2, σ = 1.2`）**，抑制局部孤立毛刺；
  2. `sample_smooth_displacement()` 使用线性强度 `strength`（无平方衰减）乘以边界 8 px 三次平滑衰减窗，并由 `source_from_flow_rot` 旋转缩放回源图坐标；
  3. 稠密变形合成阶段施加 **C¹ 连续 `tanh` 软限幅**：以 `max_res = max(0.060 × frame_bw, 2.5)`、`half_res = 0.50 × max_res` 为界，当位移幅值 `smag > half_res` 时按 `half_res + half_res × tanh((smag - half_res) / half_res)` 平滑收敛，避免大变形折叠；同时结合双向无遮挡脸颊置信区门控 `min(keep_dst, keep_src)`，保证手指、发丝与背景零泄漏。

## 3. 自备监督数据 schema

自备监督材料保存在本地 `ml/data/models/face_fluency_flow/<version>/`，不纳入源码提交。每个划分（`train` / `val`）按固定索引对齐以下三个 NumPy 数组：

```text
ml/data/models/face_fluency_flow/v1/
├── train_rgb.npy    # uint8   [N_tr, 256, 256, 3]，规范对齐 RGB
├── train_mask.npy   # uint8   [N_tr, 256, 256]，规范对齐面部皮肤掩码（0..255）
├── train_flow.npy   # float32 [N_tr, 2, 256, 256]，归一化后向位移场（px / 256.0）
├── val_rgb.npy      # uint8   [N_val, 256, 256, 3]
├── val_mask.npy     # uint8   [N_val, 256, 256]
└── val_flow.npy     # float32 [N_val, 2, 256, 256]
```

- 同一人物、同一原图或派生样本须严格划入同一 split，禁止跨训练/验证集泄漏。
- 水平翻转增强时必须同步翻转 RGB、mask 与 flow 空间维，并**同步取反 `flow[0]`（水平位移分量符号）**。
- 训练期混入约 5% 零掩码负样本（`mask = 0, flow = 0`），约束无掩码输入输出趋零。

## 4. 训练、导出与验收

从项目根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_face_fluency_flow.py \
  --data ml/data/models/face_fluency_flow/v1 \
  --out ml/runs/face_fluency_flow/my_run \
  --epochs 42 --batch 32 --base 32 --lr 4e-4
```

损失在 `256×` 像素量纲下组合活跃轮廓加权 L1/MSE、活跃区 EPE、一阶空间梯度误差与 4 px 边界零位移约束；验证报告全图 EPE（`epe_all_px`）、活跃轮廓 EPE（`epe_active_px`）、活跃方向余弦（`cos_active`）与零掩码最大位移（`zero_mask_max_px`）。导出 opset 17 ONNX 后需校验数值有限性、PyTorch/ONNX 一致性以及雅可比行列式最小正值（防局部折返），并按项目规范生成对照长图与放大像素差图，审核通过后再另行部署。

数据、权重、运行记录与评估产物均保留在本地，不属于公共源码提交。
