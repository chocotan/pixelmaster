# `eyelid_enhance` — AI 双眼皮（双阶段现役合同与通用训练指南）

| 属性 | 说明 |
|---|---|
| 模型标识 | `eyelid_enhance`（现役由 `eyelid_generator.onnx` + `eyelid_remover.onnx` + `eyelid_gen.template.bin` 协同完成） |
| 中文功能 | AI 双眼皮（上眼睑自然褶皱生成与原褶皱预处理） |
| 所属类别 | 眼睛增强 |
| 现役张量合同 | `eyelid_generator.onnx`：输入 `rgb` `[1,3,256,256]` + `guide` `[1,1,256,256]` → 输出 `delta` / `y` `[1,3,256,256]`；`eyelid_remover.onnx`：输入 `rgb` `[1,3,512,512]` → 输出 `delta` / `y` `[1,3,512,512]` |
| 公开通用配方 | `RetouchUNetV2` 4 通道 `[N,4,256,256]` → `[N,3,256,256]`（供自备成对数据参考） |
| 校验清单 | 现役字节数与 SHA-256 见 [`config/local-retouch.json`](../../../config/local-retouch.json) 与 [`scripts/fetch-release-models.py`](../../../scripts/fetch-release-models.py) |

## 1. 公共数据、官方获取方式与存放位置

| 数据集 | 官方入口 | 本地目录 | 原始命名 |
|---|---|---|---|
| **FFHQ (1024×1024)** | https://github.com/NVlabs/ffhq-dataset | `ml/data/shared/ffhq/images1024x1024/` | `00000.png ~ 69999.png` |
| **CelebAMask-HQ (30K)** | https://github.com/switchablenorms/CelebAMask-HQ | `ml/data/shared/celebamask-hq/CelebAMask-HQ/` | `CelebA-HQ-img/{0..29999}.jpg` |

按官方入口申请访问并核对当前授权条款；公开可访问不代表允许重新分发或商业使用。上述数据提供原图或基础标注，不保证带有本任务的成对精修目标。

在项目根目录查看获取指引（只打印说明，不联网下载）：

```bash
python3 ml/scripts/download_datasets.py --list
```

`--verify` 仅统计本地图片数量，不能证明标签或压缩包完整性。

## 2. 预处理：单眼 ROI、右眼镜像对齐与掩码约定

- **ROI 约定（单眼 `2.0 * rad` + `.native_hd_roi()`）**：左右眼分别以检测/106 关键点导出的眼部中心 `[cx, cy]` 与半径 `rad` 为基准，按半径 **`2.0 * rad`**（边长 `4.0 * rad`）作方形裁剪并同步缩放至 `256×256`（与 `eye_whiten`、`eye_redness` 一致）。运行时启用 **`.native_hd_roi()`**，直接从原生高清源图裁切输入并将残差回贴高清图层，保持睫毛与褶皱线条清晰锐利。同一原图的两眼必须划入同一数据分区。
- **规范朝向与观察者右眼翻转（Viewer-Right Flip）**：模型在统一的水平正向左眼坐标系下建模双眼皮内窄外宽的解剖形态。运行时若人脸存在歪头或倒置（眼轴 `|sin| > 0.087` 或 `cos < 0`），先按眼轴双线性旋正 RGB 与掩码；对**观察者右侧眼（`is_viewer_right_eye`）**在推理前将 RGB 与掩码同步水平翻转进入左眼规范朝向，推理后再将预测残差反向水平翻转并逆旋回原画布方向。准备训练数据时，右眼样本须采用同一水平翻转约定对齐，且训练期不得对单眼样本随机无条件水平翻转破坏内外眼角语义。
- **掩码语义 `EyelidCrease`**：在 `256×256` 规范单眼空间内构造上眼睑褶皱软椭圆弧带（中心 `(128, 135)`、半轴 `(56, 25)`、弧段 `202°..338°`，经膨胀与平滑），并与语义分割联合硬排除 `EyeWhite`、`Iris` 与 `Brows`，仅保留有效上眼睑 `FaceSkin`。
- **合成策略 `MaskSupportOnly`**：四通道网络读取完整 RGB 上下文，输出端对 `mask == 0` 严格硬直通；运行时合成采用 `MaskSupportOnly`（不叠加冗余二次皮肤门控），既保留褶皱光影完整幅值，又确保眉毛、睫毛与眼球零泄漏。
- **样本选择**：涵盖单眼皮、内双、肿眼泡等多样眼型及不同光照肤色，保持完整 `256×256` 视野（`--crop 256`）；目标在掩码为 0 的区域必须与输入逐像素一致。

公开配方从已经对齐的用户自备 PNG 开始。人工检查 ROI、眼轴朝向、右眼翻转一致性与掩码边界后再训练；同一原图、同一人物或其派生裁剪应按来源分组划分，不能跨训练/验证集。

## 3. 自备目标数据 schema 与清单校验

```text
ml/data/models/eyelid_enhance/pairs/v1-custom/
├── input/<id>.png   # 256×256，8-bit RGB，无损 PNG（统一左眼规范朝向）
├── target/<id>.png  # 同名同尺寸的用户自备目标，表示完整褶皱生成强度
├── masks/<id>.png   # 256×256，8-bit 灰度，0=保护，255=上眼睑褶皱弧带
└── manifest.json    # 仅在本地生成，train/val + items + 兼容划分字段
```

保留无需修改的样本（`target == input`），以检查误修与保护区零泄漏。

```bash
python3 ml/scripts/build_pair_manifest.py \
  --pair-dir ml/data/models/eyelid_enhance/pairs/v1-custom \
  --feature eyelid_enhance --mask-kind skin_face_seg --val-ratio 0.08 --check-pixels
```

该脚本检查全部 PNG 的尺寸、ID 对齐和掩码零区；存在同原图左右眼或同人物关联样本时，须按来源分组维护 `train` / `val` 划分避免验证泄漏。

## 4. 训练目录、导出与验收

从项目根目录切入 `ml/` 后训练；通用训练器要求支持 BF16 的 CUDA 环境：

```bash
cd ml
CUDA_VISIBLE_DEVICES=0 python3 train/train_retouch_v2.py \
  --feature eyelid_enhance --run-name eyelid_enhance-v1 \
  --sources data/models/eyelid_enhance/pairs/v1-custom:1.0 \
  --in-ch 4 --base 32 --stages 4 --native-size 256 --crop 256 --mask-kind skin_face_seg \
  --epochs 32 --steps-per-epoch 200 --batch 16 --lr 3e-4 --act-thr-u8 2.5
```

> 注：由于单眼具有明确的内/外眼角朝向，若使用通用训练器，应关闭随机水平翻转或仅在左右眼镜像对上同步翻转。

本地输出位于 `ml/runs/retouch_v2/<run_name>/`，包含 `ckpt/best.pt`、`eyelid_enhance.onnx`、`.onnx.export.json`、`evaluation.json` 与 `eval_contact.jpg`。导出校验 ONNX 结构、动态尺寸、与 PyTorch 最大误差 `≤ 1e-4` 及全零掩码严格直通；完整人工验收另须生成原图/模型/目标长图与放大像素差图，重点核查左右眼镜像对称性及眉睫/眼球零误改，审核通过后再另行部署。

数据、权重、清单、图像及运行报告均保留在本地，不属于公共源码提交。
