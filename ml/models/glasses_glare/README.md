# 眼镜祛反光 (glasses_glare)

| 属性 | 说明 |
|---|---|
| 模型标识 | `glasses_glare` |
| 中文功能 | 眼镜祛反光（消除镜片大面积强反光、彩色镀膜炫光、无框镜片反光与细小点状反光，保留镜框轮廓、眼部结构与无眼镜裸脸零误伤） |
| 所属类别 | 面部与皮肤 |
| 通用训练架构 | 5 级 4 通道门控残差 U-Net（`GatedRetouchUNetV2` / `RetouchUNetV2-SE-MSBot`，`in_ch=4, base=32, stages=5`，约 `8.73 M` 参数；现役部署版本采用 RGB 主干特征提取 `--rgb-backbone`、解耦残差/门控精修子头与 `C¹` 死区门控标定）；本页为自备成对数据的训练配方 |
| 输入张量 | `[N, 4, H, W]` `float32`，RGB + mask 范围 `[0,1]`；原生训练/推理尺寸 `native_size = 512`（`512×512`），动态空间轴须满足 `spatial_multiple = 16` |
| 输出张量 | `[N, 3, H, W]` `float32` 原始 RGB 端点；输出端 `mask == 0` 严格直通（`zero_mask_max = 0.0`），展示前裁到 `[0,1]` |
| ONNX 张量名与体积 | `rgb_mask` → `rgb`；INT8 常量折叠部署候选 `8,844,214` 字节（约 `8.84 MB`，SHA-256 `85ce5b7e9676…`，详见 `config/local-retouch.json`） |
| ROI / 掩码与合成语义 | 运行时 `&self.heads`（`1.40×` 人脸方形 ROI）+ `Sem::AllFace` + `MaskMode::Standard` + `StandardLinear`（`gain = 1.00`，刻意保留 `.disable_gpu512()` 以在高分辨率预览与导出路径完整执行 `apply_yjfg_target_pupil_gate` 深色瞳孔安全护栏），定义见 [公共训练说明](../../README.md#2-成对数据与掩码约定) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |
| **EasyPortrait (20K)** | https://github.com/hukenovs/easyportrait | `ml/data/shared/easyportrait/extracted/` | `images/train/<uuid>.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：`1.40×` 面部 ROI、全脸掩码、`--rgb-backbone` 与深色瞳孔护栏

- **ROI 约定 `&self.heads`（`1.40×` 面部方形 ROI）**：运行时通过 `derive_from_slice(&self.eye_face_heads, &self.heads, Sem::AllFace as usize, MaskMode::Standard)` 基于头部语义框生成 `1.40×` 扩展比例的方形面部 ROI，完整包含双眼、镜片、镜框、鼻梁及周边脸颊光照上下文。输入、目标与掩码使用同一裁剪变换同步缩放至 `512×512`（`crop = 512`）。
- **掩码语义 `Sem::AllFace` + `MaskMode::Standard`**：覆盖完整面部皮肤与眼部语义支持域，排除头发、衣物与背景，确保大框及无框镜片覆盖眼周与上颊时均有足够支持域，同时维持支持域外严格零泄漏。
- **刻意保留 `.disable_gpu512()` 与 `apply_yjfg_target_pupil_gate`**：`registry.rs` 中 `StageId::GlassesGlare` 刻意保留 `.disable_gpu512()`，确保高分辨率预览与渲染路径走目标分辨率稀疏残差投影并在合成前执行 `apply_yjfg_target_pupil_gate`（配合 512 阶段 `GlassesGlareRefiner`），对深色虹膜与瞳孔核心（低亮度区域）施加硬性防压暗保护，避免上采样或缓存残差回放导致黑瞳孔异常加深，同时完整保留镜片反光抑制效果。
- **RGB 主干（`--rgb-backbone`）与 `C¹` 死区门控标定**：模型保持统一 `[N, 4, H, W]` 输入契约并在输出端对 `mask == 0` 执行 `torch.where(mask > 0, pred, rgb)` 精确直通（`zero_mask_max = 0.0`）；现役部署版本编码主干仅读取 3 通道 RGB 视觉特征（`--rgb-backbone`），避免眼周与镜框语义分割边界引入梯度伪影，末端结合解耦残差/门控精修子头与 `C¹` 死区门控标定，在强去反光与无眼镜裸脸绝对零误伤之间取得稳定平衡。
- **样本构建（眼镜门控反光目标 + `≥ 38%` 验证无眼镜裸脸恒等负样本）**：
  - **正样本**：采用按眼镜区域门控监督的去反光无损 PNG 配对，覆盖全框/半框白雾强反光、蓝绿紫彩色镀膜炫光、**无框镜片（rimless）反光**以及**细小点状反光（pinpoint glare）**，同时保持眼部细节、镜框线条与周边皮肤自然清晰。
  - **负样本（`≥ 38%`）**：按人物/原图分组混入 **不少于 38%** 经过核验的**无眼镜裸脸恒等负样本**（`target == input`，覆盖自然眼神光、高光眼妆与多色温皮肤），确保未佩戴眼镜人像严格零误改。目标在掩码等于 `0` 的像素必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、左右方向、色彩空间、镜片覆盖与裸脸负样本后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/glasses_glare/pairs/v1-custom/
├── input/<id>.png   # 512×512，8-bit RGB，无损 PNG（1.40× 面部对齐裁片）
├── target/<id>.png  # 同名同尺寸的用户自备无损 PNG 目标，表示眼镜区域门控去反光结果
├── masks/<id>.png   # 512×512，8-bit 灰度，0=保护，255=全脸支持区（Sem::AllFace）
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留不少于 `38%` 经过核验的无眼镜裸脸恒等负样本（`target == input`），以验收裸脸零误伤与纯色皮肤零偏置。掩码范围与目标强度必须一致，软掩码不应在输出后重复乘到残差上。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/glasses_glare/pairs/v1-custom \
  --feature glasses_glare --mask-kind all_face --val-ratio 0.08 --check-pixels
```

该脚本检查所有图像、尺寸、ID 对齐和掩码零区，错误时停止；默认按 ID 随机划分，**不会自动识别人物或原图分组**。存在关联样本时，须在本地清单中按分组同步设置 `train` / `val` 与兼容的 `train_ids` / `val_ids`，并同步校正 `val_pos_ids` / `val_neg_ids`。

## 4. 训练目录、导出与验证摘要

从项目根目录切入 `ml/` 后可使用公开通用训练器运行（要求支持 BF16 的 CUDA 环境）：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature glasses_glare --run-name glasses_glare-v5-custom \
  --sources data/models/glasses_glare/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 5 --native-size 512 --crop 512 --mask-kind all_face \
  --epochs 28 --steps-per-epoch 300 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

网络使用 SE 注意力、多尺度瓶颈与 EMA；损失联合活跃区加权 L1、残差方向/幅值、高频边缘、色度保真与未修改区零偏置约束。预处理与超参数应针对自己的数据验证，本配方不声明可复现任何既有权重。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`（包含 `ckpt/best.pt`、导出 ONNX 与 `.onnx.export.json`、`evaluation.json`、`eval_contact.jpg`）。导出须校验 ONNX 结构、多组动态尺寸（`256/512/528`）、与 PyTorch 最大绝对误差 `≤ 1e-4` 以及全零掩码严格 `0.0` 直通；量化一致性检验参见 [quantize_models.py](../../scripts/quantize_models.py)。完整人工验收须另生成两张长图（原图 / 新模型 / 自备目标对照，以及注明放大倍数的逐像素差图），核验通过后再复制到本地 `ml/exports/retouch/glasses_glare.onnx`。

### 现役部署候选实测指标与延迟（INT8 常量折叠，原始像素 u8 量纲）

| 检查项 | 实测结果 | 说明 |
|---|---|---|
| 导出与量化一致性 | PyTorch/ONNX 最大误差 `5.96e-8`；INT8 vs FP32 `PSNR = 120.0 dB`、`max_diff = 0.0257 u8` | INT8 常量折叠 `8,844,214` 字节（`8.84 MB`），全零掩码误差 `zero_mask_max = 0.0` |
| 5 色调纯色皮肤探针 | 最大直流偏置 `0.0 u8`；最大伪影 `0.0111 u8` | 纯色皮肤严格零直流漂移 |
| 内部验证集（`120` 正 / `80` 负，按组零泄漏） | `act_drop = 45.17%`、`whole_drop = 39.89%`、`mag_ratio = 0.735`、`cos = 0.8122`、`hf_ratio = 0.848`、`neg_med = 0.0 u8` | 涵盖常规、无框与点状镜片反光；非活跃区误改 `inact3 = 0.5227%`，负例误改 `neg_px3 = 0.0273%` |
| 真实无眼镜裸脸负例复核 | `px3 = 0.0%`、`med = 0.0 u8` | 实拍无眼镜裸脸严格零误伤 |
| 推理延迟（CUDA） | `4.69 ms`（较旧版 `49.6 ms` 提速 `10.6×`） | ONNX Runtime CUDA（NVIDIA GeForce RTX 5090），INT8 常量折叠 / FP32 I/O，输入 `[1, 4, 512, 512]` |

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
