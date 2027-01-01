# 面部轮廓流畅

`faceFluency` 控制沿太阳穴、颧弓、面颊和下颌缘的局部形变。应用通过同一套 [推理适配器](../../../rust/pm-ai/src/face_flow.rs) 和 [几何合成管线](../../../docs/technical/geometric-sculpting-and-liquify.md) 使用下面两份权重。模型版本独立于[工程和配方版本](../../../docs/technical/processing-versions.md)。

| 选择 | 文件 | 清单中的版本 | 文件大小 |
|---|---|---|---:|
| 默认 W1 | [face_fluency_flow.onnx](https://huggingface.co/chocotan2026/pixelmaster/resolve/main/models/custom/face_fluency_flow.onnx) | `v3_512_1to1_w1_r1_ep04` | 10,484,099 字节 |
| 独立训练 V5 | [face_fluency_flow_20270102.onnx](https://huggingface.co/chocotan2026/pixelmaster/resolve/main/models/custom/face_fluency_flow_20270102.onnx) | `ff_indep_v5_r1_ep12` | 10,275,247 字节 |

两版共用 [face_fluency_flow.template.bin](https://huggingface.co/chocotan2026/pixelmaster/resolve/main/models/custom/face_fluency_flow.template.bin)，含 194 对小端 FP32 坐标，共 1,552 字节。权重和模板均放在 `models/custom/` 下。文件名、版本、SHA-256 和许可见[模型清单](../../../config/model-manifest.json)。V5 按该清单限非商业用途，默认发行包只包含 W1 和共享模板。

## 选择与核对

默认配置见[模型路径](../../../config/model-paths.json)。在仓库根目录执行以下命令可以核对当前图和共享模板。

```sh
cargo run --locked -p pm-ai --bin modelctl -- verify --dir models face-fluency-flow
```

在本地比较 V5 时，复制完整的模型路径配置，保留 `custom.face_fluency_flow` 的其余设置，替换下列三个值。

```json
{
  "filename": "face_fluency_flow_20270102.onnx",
  "path": "custom/face_fluency_flow_20270102.onnx",
  "version": "ff_indep_v5_r1_ep12"
}
```

将 `PM_MODEL_PATHS_CONFIG` 指向这份完整配置，再运行校验和应用。移除这个环境变量即可恢复默认选择。保留两版原文件名。指定版本与图文件不一致或缺少模板时，安装检查会失败。只有图可用且输入人脸缺少完整关键点时，才会使用五点对齐。

## 输入与位移

- 按脸部姿态使用 142 或 194 个对应点拟合相似变换，将人脸对齐到 512 × 512 像素。图像边界沿用最近颜色，越界的前景蒙版为零。
- 输入 `input` 为 FP32 `[1, 4, 512, 512]`。前三个平面按 RGB 排列，使用 `(v − 127.5) / 127.5` 归一化。第四平面为 0 至 1 的轮廓条件图。完整关键点可用时，将 45 点轮廓带与前景相乘后平滑。缺少语义前景时使用软椭圆。
- 输出 `flow` 为 FP32 `[1, 2, 512, 512]`。两个平面依次为反向采样的横向和纵向位移。乘半幅宽度 256 得到对齐图像素，再经逆变换映射到原片。
- 前景、邻人和五官保护还会影响最终位移。比较不同版本时，应固定原片、关键点、人物选择、强度及预览尺寸，分别查看自然轮廓、手脸交界和多人遮挡。

## 数据与许可

自备训练样本需要有使用授权的人像、与原图对应的关键点、前景蒙版和坐标一致的反向位移。翻转或缩放时应同步变换点、蒙版与位移向量。同一人物或原图的不同裁片应留在同一数据划分中。

[数据准备说明](../../README.md)列出 FFHQ、PPR10K、CelebAMask-HQ 和 EasyPortrait 等获取入口。各数据集和权重分别适用其发布条款。本仓库不附带训练照片、监督目标或权重。独立模型的方法另见 [PM-Retouch](https://github.com/chocotan/pm-retouch)。
