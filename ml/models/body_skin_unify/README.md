# `body_skin_unify` — 身体肤色统一

| 属性 | 说明 |
|---|---|
| 模型标识 | `body_skin_unify` |
| 中文功能 | 身体肤色统一（以面部肤色为参考对齐颈部、手臂与身体皮肤色温与明度） |
| 所属类别 | 皮肤质感与肤色 |
| 部署路径 | `models/retouch/body_skin_unify.onnx`（与 `.onnx.export.json` 配套） |
| 输入张量 | `body_rgb` `[1,3,512,512]`、`body_mask` `[1,1,512,512]`、`ref_rgb` `[1,3,512,512]`、`ref_mask` `[1,1,512,512]`（`float32`） |
| 输出张量 | `affine9` `[1,9,512,512]`（逐像素 3×3 局部色彩仿射矩阵）、`alpha_raw` `[1,1,512,512]`（融合权重） |
| 运行特性 | 纯 FP32，无 `Erf` / `BatchNormalization` / `InstanceNormalization` |

## 合同与数据说明

- 通过双分支编码将目标身体皮肤与参考面部皮肤特征对齐，输出局部仿射色彩映射与软融合权重，在统一整体肤色的同时完整保留高分辨率皮肤纹理与衣物边界。
- 公开人像数据来源（PPR10K、EasyPortrait、ATR/CIHP）与本地目录规范见 [ML README](../../README.md#公开数据集与获取位置)。
- 字节数与 SHA-256 校验值以 [`config/local-retouch.json`](../../../config/local-retouch.json) 为准。
