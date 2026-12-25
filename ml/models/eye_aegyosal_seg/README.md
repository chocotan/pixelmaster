# `eye_aegyosal_seg` — EyeBag 卧蚕保留概率图

此模型是 [EyeBag](../eye_bag/README.md) 的独立配套分割网。它不执行祛卧蚕，不具有独立公开强度，也不能用于调节祛黑眼圈。

| 属性 | 合同 |
|---|---|
| 结构 | `ml/train/qyd_1to1_arch.py::WocanSeg403Net`，5,426,561 参数 |
| 输入 | `t126`，FP32 NCHW `[1,3,128,384]`，RGB8 归一化 `(x−127.5)×float32(2/255)` |
| 输出 | `t28`，FP32 `[1,1,128,384]`，连续保留概率 `[0,1]` |
| 输入几何 | 从 EyeBag 同一张 1024 对齐图取双眼中带，直接缩放到 384×128，不补方、不翻转 |
| 后处理 | 输出缩放贴回 1024 零画布后，25×25 `BORDER_REFLECT_101` 方框模糊；以 `1−keep×W` 衰减 EyeBag alpha |
| 依赖和默认值 | EyeBag 主网与卧蚕网共同验证/缓存；`retouch_aegyosal_keep=100`，EyeBag 关闭时不产生效果 |

训练数据只用已授权来源，并通过 MVUD 外键记录原图、脸、对齐窗口和连续概率监督的关系。监督不得由几何椭圆或文件同名推测。沿用 EyeBag 的数据拆分和无压缩 FP32 规则；原图放 `ml/data/shared/`，教师输出放 `ml/data/retouch_data/eye_bag/`，净包放 `ml/data/task_packs/eye_bag/`。

结构与训练实现在 `ml/train/qyd_1to1_arch.py` 和 `ml/train/train_qyd_v4_1to1.py`。导出须核对命名、静态 B=1、FP32、有限值及概率范围；与训练模型一致性、卧蚕正例/空带误报、真实 SDK 两端保护效果分别验收。权重和评估材料不随公共源码分发，许可及质量审批以实际记录为准。
