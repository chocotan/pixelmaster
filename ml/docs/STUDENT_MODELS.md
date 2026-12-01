# 程度100学生模型：已完成制品与调用

这批模型学习SDK恢复公式的**满强度成品端点**。程度不进入网络、不额外训练：先获得程度100的端点，滑杆阶段只执行 `source+(endpoint-source)*(degree/100)`。教师区域蒙版已烘焙，不可重复乘蒙版或再次做LinearLight。

## 已完成

| 模型 | 训练/验证图数 | 40epoch训练日志PSNR（384裁剪，祛斑128） | 完整512验证PSNR / 恒等基线 | 完整512平均绝对误差 |
|---|---|---:|---:|---:|
| 质感磨皮3k源图版 | 2660 / 300 | 53.81 dB | 55.38 / 46.47 dB | 0.211/255 |
| 面部中性灰3k源图版 | 2660 / 300 | 53.39 dB | 54.96 / 45.21 dB | 0.222/255 |
| 面部中性灰10k源图版（5090） | 9389 / 500 | 最佳55.32 dB | 56.83 / 45.13 dB | 0.177/255 |
| 质感磨皮10k源图版（5090） | 9389 / 500 | 最佳56.07 dB | 57.64 / 46.45 dB | 0.161/255 |
| 祛斑v6变化点采样（3080） | 9382 / 500 | 按effect MAE选优（2.77/255） | 50.45 / 53.42 dB | 0.157/255 |

祛斑整图PSNR低于恒等，不能隐藏：它在真实教师变化区域的pooled MAE为2.515/255，identity4.814/255，改善47.75%，但未改区域存在额外小变化，背景MAE0.0384/255。通过的是预先限定的研发门槛，不是全图逐像素不变或真实人工GT质量认证。16例已知合成暗点平均改善72.24%，只是有限诊断。失败的v5近恒等模型不作为推荐制品，详见 [祛斑v6评审](evaluations/v6-blemish100-effectcrop128-3080/REVIEW.md)。

完整图与中心裁剪指标是不同口径，不能混算；500图与300图验证集不同，不能仅凭表中差值认定增加数据的因果收益。每份ONNX约19.6 MB、4.90M参数，导出记录包含checkpoint、split与teacher身份。PyTorch/CPU ORT两种导出探针最大绝对误差≤1.20e-7。

文件：

- [质感磨皮ONNX](exports/textured-v4-strength100.onnx) 与 [导出报告](exports/textured-v4-strength100.onnx.export.json)
- [面部中性灰3k版ONNX](exports/neutral_gray-v4-strength100.onnx) 与 [导出报告](exports/neutral_gray-v4-strength100.onnx.export.json)
- [面部中性灰10k版ONNX](exports/neutral_gray-v4-strength100-10k-5090.onnx) 与 [导出报告](exports/neutral_gray-v4-strength100-10k-5090.onnx.export.json)

三项学生均已完成本轮训练、ONNX导出和完整留出评估。当前推荐研发制品是10k磨皮、10k中性灰和3080祛斑v6：

- [质感磨皮10k ONNX](exports/textured-v4-strength100-10k-5090.onnx) 与 [导出报告](exports/textured-v4-strength100-10k-5090.onnx.export.json)
- [祛斑v6 ONNX](exports/blemish-v6-strength100-effectcrop128-3080.onnx) 与 [导出报告](exports/blemish-v6-strength100-effectcrop128-3080.onnx.export.json)

[最终三模型身份清单](exports/student-models-strength100.json)已绑定各自SHA、教师、数据划分、完整评估与有限资格范围。复验命令`python3 tools/build_student_manifest.py`。旧v2亮斑或v5祛斑恒等制品保留诊断、不混入推荐。

## Python调用与滑杆复用

输入是HWC RGB、float32/float64、数值0..1。默认CPU，不会隐式占用GPU。

```python
import numpy as np
from turing_sdk.runtime import imread_rgb, imwrite_rgb
from turing_sdk.student import StudentEndpointModel

model = StudentEndpointModel(
    'exports/textured-v4-strength100.onnx', preset='textured'
)
image = imread_rgb('portrait.png').astype(np.float32) / 255

# 程度0精确返回源图副本，不创建推理session。
original = model.process(image, degree=0)

# 只跑一次网络；随后拖滑杆不再推理。
cache = model.prepare(image)
half = cache.at(50)
full = cache.at(100)
imwrite_rgb('retouched.png', np.rint(half * 255).astype(np.uint8))
```

面部中性灰用 `preset='neutral_gray'` 和对应模型路径；祛斑用 `preset='blemish'` 和v6路径，额外核验冻结教师资格及证据文件SHA。接口会验证ONNX SHA/字节数、导出数值检查、冻结split、教师manifest SHA/signature及Params程度100；允许通过`teacher_manifest_path`传相同内容的搬迁清单。搬迁需携带ONNX、导出报告及哈希一致的教师manifest。未记录为程度100的旧制品会拒绝加载。

空间尺寸只pad到16倍数、推理后裁回，不缩放原图。模型训练与本轮质量评估主要针对512²对齐人像；支持动态尺寸不等于多人、身体或全分辨率RAW效果已合格。

## 留出图像、程度与性能

- [质感磨皮：原图/teacher100/student100/误差×16](evaluations/v4-strength100/textured/heldout.jpg)
- [中性灰：原图/teacher100/student100/误差×16](evaluations/v4-strength100/neutral_gray/heldout.jpg)
- [质感磨皮程度0/25/50/75/100](evaluations/v4-strength100/textured/degrees.jpg)
- [10k中性灰留出对照](evaluations/v4-strength100-10k-5090/neutral_gray/heldout.jpg)
- [完整3k版本评审](evaluations/v4-strength100/REVIEW.md)

在固定源图和mask下，teacher100端点插值与直接shader合成，0/25/50/75/100最大浮点差≤1.79e-7；degree0精确恒等。实际CPU4线程单张512²烟测：热推理中位数质感约128 ms，中性灰约126 ms；缓存端点的程度更新约0.14 ms。见 [SDK实测](evaluations/v4-strength100/sdk_smoke.json)。这不是跨硬件性能保证。

## 资格边界

已手工查看两份3k版各8例留出和10k中性灰前8例，未见旧v2点状亮斑；数值对照覆盖300/500验证图。本轮可供SDK和PixelMaster研发评审，尚未替换PixelMaster生产美颜路径。没有原图灵GUI逐像素对照；原纹理graphicsFormat/sRGB、chip ROI与全量mask producer仍是适配边界。提取教师和数据的来源限制也不因蒸馏自动消失，不能把自训练输出称为许可已闭合的可公开商用制品。

代码/数据/指标/导出/学生接口及稀疏祛斑评估合同整合测试：200项通过。测试证明接口与数值合同，不替代图像质量和生产资格评估。

## PixelMaster研发调用状态

已新增独立Rust学生执行器与单图CLI例子，保留现有Qt/CABI/analyzer/Halide生产美颜路径。使用用户指定真实示例的CPU输出与Python逐像素一致；degree0在无效ORT路径下不加载ORT且精确原图，9项Rust CPUfixture通过。详见 [RUST_REVIEW.md](evaluations/pixelmaster-example-strength100/RUST_REVIEW.md)。这只是研发CLI接入，不等于Qt滑杆、批导、人物选择或RAW颜色链已接好。

重启恢复确认：三项推荐模型、训练checkpoint与评估均持久保存，无需重训。FFHQ70k与CRHD3022对已完整校验；FiveK5000张DNG源图补齐。PPR10K下载受配额阻塞，不影响这一批FFHQ学生训练。
