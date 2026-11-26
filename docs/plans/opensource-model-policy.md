# 模型保留项目既有来源，完整移植原图像算法

当前约束：模型继续使用PixelMaster原有的开源项目或本地自训练模型；不接入PixCake原始模型、解密模型或由它们转换的ONNX。PixCake图像/几何算法仍按原源码逐段移植，不能用近似公式、同名效果或少量样本通过代替完整实现。

本次审计覆盖Qt的AI调用、GPUI模型目录与修复/降噪入口、`pm-ai`全部Session构造点、内嵌`config/model-manifest.json`以及打包脚本。未发现生产代码引用PixCake `.dunnite`、原parsing转换模型、原194点模型或`build/tmp/pixcake-models`实验目录。现有默认模型没有切换到PixCake模型，因此没有虚构模型替换操作。

| 用途 | 项目既有模型 |
|---|---|
| 人脸检测/五点 | InsightFace SCRFD |
| 稠密人脸点 | InsightFace 2D106 |
| 人体姿态 | Sapiens2 0.4B pose |
| 人体分割 | Sapiens2 1B segmentation |
| 面部语义 | 本地自训练FaceParsing-SegNeXt22 |
| 皮肤修复 | ModelScope detection/inpainting/ABPN三模型 |
| 手工修复 | LaMa |
| RAW降噪 | RawNIND |
| 其它已登记模型 | SegFace、BiSeNet、XSeg、Sapiens2 matting；登记不表示每条分析流程都会加载 |

`pm_session()`现在在初始化ONNX Runtime之前，通过内嵌项目清单检查文件名、文件大小和SHA-256。所有当前模型构造器共用该入口；直接调用模型库/调试入口也不能跳过登记文件验证。生产分析器原有的必需/可选模型选择、模型缺失行为和开源模型文件均保留。

本次实际核对14份已登记ONNX图文件，大小及SHA全部匹配。验证范围是这些图文件，不扩大声称已经验证全部外置权重旁文件。未运行模型推理、加载PixCake模型或执行重型HSL测试。算法素材中的GLSL、LUT、曲线和普通纹理不是神经模型，本次没有误删或改写它们。

新增回归覆盖：未登记的PixCake/任意模型名、登记名字但大小错误的文件、登记名字且大小相同但SHA错误的文件；三者必须在ORT加载前被拒绝。实际AI单元测试67通过/1原有忽略，新增3项入口回归全部通过。构建/测试使用单编译作业及3GiB进程树硬内存上限、零swap。

后续每个算法的两部分分别记录：

1. 原算法：完整核对运算顺序、分支、常量、通道、边界、舍入和混合规则，保留原反例；有原代码未实现或数值对照未通过就列未完成。
2. 本项目模型输入适配：用我们的检测/关键点/分割结果构造算法所需输入，明确语义和坐标转换，并在实际照片上验证位置、人物隔离、归零及预览/导出一致性。禁止把106点按相同下标当作原194点，也不把本项目语义槽当作原模型槽。

模型不同意味着整帧不能冒称与原产品模型输出一致；这不允许修改原算法内部数学规则来凑合输入。历史原模型研究资料和已封存交付包保持历史身份，不参与新生产模型链。

最新数值核见 [Whole batch130 glow blur, gamma, fisheye smear and motion blur consumers](pixcake-readable-beauty-ports.md#whole-batch130-glow-blur-gamma-fisheye-smear-and-motion-blur-consumers)：当前204＝历史198＋新注册6，fresh6；高斯柔光与ACR3正反LUT伽马／径向模糊／球差色散／镜头暗角／背景涂抹与运动模糊仅限定提供8x8纹理与256x256 LUT平面／单组UV／标量与向量uniform组件，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。
