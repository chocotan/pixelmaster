# 去黑眼圈（EyeDarkCircles）

配置的模型目录下存在 `retouch/eye_dark_circles.template.bin` 时，[Rust SDK](../../../rust/pm-sdk/src/retouch/features/eye_dark_circles.rs) 启用单眼双头路径，推理前校验模型同目录的 LM194 模板。缺少模板时使用旧版路径。两者的张量、裁剪和合成约定不同，不能直接互换权重。当前双头候选未通过实拍验收，禁止按成品发布。

| 项目 | 旧版 v4 | 单眼双头模型 |
|---|---|---|
| 网络 | GatedRetouchUNetV2，RGB 骨干和解耦头 | 研究网络为双头编码器和解码器，含 2,599,412 个可训练参数 |
| 输入 | `rgb_mask`，FP32 NCHW，RGB 和人脸皮肤掩码，范围 [0,1] | `t57`，FP32 [1,3,384,384]，单眼 RGB |
| 输出 | `rgb`，FP32 NCHW 三通道端点，掩码为零处直通 | `t9`，FP32 [1,3,384,384] 无界像素值，另有 `t69`，FP32 [1,1,384,384] 连续不透明度 [0,1] |
| 空间约定 | 双眼互不重叠的方形单眼区域，常用 384²，网络边长为 16 的整数倍 | 有序 194 点拟合到 1536²，按眼取框，零填充至正方形，每眼单独推理 |
| Rust 入口 | `RetouchPreset::EyeDarkCircles` | SDK 调用 `infer_hyq_eye`，独立示例使用 `HyqEyeModel::new_research` |

## 研究模型的数据准备

[FFHQ](https://github.com/NVlabs/ffhq-dataset)、[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)、[PPR10K](https://github.com/csjliang/PPR10K) 可提供人像原图或基础标注。请核对各自授权并自行准备有使用权限的同图监督。通用人脸分割标签无法代替单眼的两项浮点监督。原图只在 `ml/data/shared/<dataset_id>/` 保留一份。使用 `python3 ml/scripts/download_datasets.py --list` 查看来源。

1. 对上游 RGB8 图像的有序 194 点作单精度、全点、无反射相似拟合。按原生脸框重算 1536² 对齐矩阵，保留原生框、矩阵、点序、求解器和模板版本。将六个系数升至双精度求逆，按 10 位定点坐标、5 位插值相位进行线性采样，画外补零。依据原图眼位和偏航决定可用眼侧。左右均保留图像方向。按鼻梁分界取半开眼框，短边均分补黑，奇数余量放右侧或下侧，线性缩放至 384²。
2. 为同一原图、脸、眼侧和对齐版本记录以下四个 CHW 张量。X 是 3 通道 uint8 RGB。Y 是 3 通道 float32 无界像素值。M 是 1 通道 float32 连续不透明度。valid 是 1 通道布尔几何有效区，将原生框内的全 255 平面经过相同采样、补边和缩放后以大于等于 250 判定。覆盖率只能说明采样范围，眼位和遮挡要另行检查。原始输入归一化为 `(float32(X) - 127.5) * (2 / 255)`。
3. 仅以 `ml/data/mvud/catalog.sqlite` 的外键链配对。按人物、原图和拍摄组锁定划分，排除保留测试集及相近来源。监督放在 `ml/data/retouch_data/eye_dark_circles/<dataset>/`，任务包放在 `ml/data/task_packs/eye_dark_circles/<release-id>/`。张量使用无压缩的连续数组或原始 pack 成员。检查每项来源、形状、类型、有限性、掩码范围、切框和有效区，并将多张实拍图的目标与独立基准逐像素核对。数据审核通过后才能开训。

## 训练与验收

研究网络先以四种奇偶空间偏移按偏移优先顺序排列 RGB，再经过残差编码器和跳接解码器。两个输出分支分别预测校正后的浮点 RGB 和连续不透明度。训练目标包含有效支撑区内的 Y 误差、M 的 L1 和平方分母 Dice，以及合成残差 `D = (Y - X) * M` 的误差和正向亮度能量误差。不要在计算残差前裁剪 Y，也不要二次激活 M。单眼网络不接收皮肤、闭眼保护或滑块强度。

从零训练可参考 AdamW、学习率 0.0002、批量 16、60 轮、种子 194。训练入口及审核材料按本地任务包准备，旧四通道通用训练参数不适用。每次试验在 `ml/runs/eye_dark_circles/<run-id>/` 独立保存配置和检查点。逐眼检查正向峰值和能量比、方向、弱响应及自然阴性误伤。需要另行核验原生回贴、睫毛和妆容保护、预览与导出一致性。通过全部实拍门槛后才能将候选放入 `ml/exports/eye_dark_circles/`。

## 读取双头原始值

在项目根运行示例。预先设置指向兼容运行库的 `ORT_DYLIB_PATH`。输入文件为无头、行优先的 384×384 交错 RGB8，输出目录须尚未创建。示例显式加载自备 ONNX，先预热，再推理一眼。

```bash
CARGO_TARGET_DIR="$PWD/ml/build/eye_dark_circles-runtime" cargo run --locked -p pm-ai --example hyq_eye -- \
  "$MODEL" "$EYE_RGB8" "$OUT_DIR" cpu
```

可将设备参数指定为 `cuda:0` 并在末尾追加可选缓存目录。结果包含 `rgb.hwc.f32le`、`mask.hw.f32le` 与记录模型摘要和执行提供器的 `inference.json`。示例只输出浮点头。原生逆变换、偏移 80 的量化与死区、皮肤和闭眼保护、强度控制及回贴由调用方负责。独立示例显式指定模型路径，不走 SDK 的模板选择逻辑。
