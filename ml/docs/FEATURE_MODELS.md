# 新批次模型与调用方式

本页只记录已实际完成的有限研发候选；未通过的身体肤色统一不混入完成清单。前批祛斑、面部中性灰、质感磨皮保持不变，见 [STUDENT_MODELS.md](STUDENT_MODELS.md)。本批过程和DSH任务见 [NEXT_FEATURES.md](NEXT_FEATURES.md)。

## 已完成并验收的候选

| 功能 | 当前制品 | 模型输入 | 独立验证 | 变化区误差相对恒等 |
|---|---|---|---:|---:|
| 面部肤色统一 | [Face110 student](exports/face-skin-unify-v7-strength100-ffhq10k.onnx) | RGB3 | 500完整512² | 降低65.7% |
| 眼睛去红血丝 | [HXS115 student](exports/eye-hxs-v8-strength100-ffhq3k.onnx) | 单眼RGB3＋运行时显式允许/虹膜保护 | 399完整256² | 降低58.8% |
| 身体中性灰 | [RGBMask4 student](runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx) | RGB＋身体blend mask，4通道 | 40完整512² | 降低55.9% |
| 身体高低频磨皮 | [HLSmooth reference student](runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx) | RGB＋身体mask，4通道，编码器去区域外RGB | 40完整512² | 降低42.2% |
| 去法令纹 | [头部MaskedFace student](runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx) | 头部RGB＋face-skin mask，4通道，编码器去背景 | 500完整512² | 降低72.0% |

每个制品的SHA、教师、检查点、划分和数值探针在同名`.onnx.export.json`。三份4通道模型的schema3与普通3通道schema1不同，各自feature和程度合同也不同，不可互换。教师与mask均是经过明确适配的恢复实现，指标是教师忠实度/有限诊断，不是原GUI逐像素或人工皮肤GT资格。

## 普通脸部肤色统一与眼部

```python
from turing_sdk.student import StudentEndpointModel

face = StudentEndpointModel(
    'exports/face-skin-unify-v7-strength100-ffhq10k.onnx',
    preset='face_skin_unify',
)
face_cache = face.prepare(rgb512)
result50 = face_cache.at(50)

eye = StudentEndpointModel(
    'exports/eye-hxs-v8-strength100-ffhq3k.onnx', preset='eye_hxs'
)
# 单眼ROI、对应的眼白允许mask，以及虹膜保护mask；三者坐标必须一致。
# masks采用HxWx1浮点0..1，不是全图未裁剪蒙版。
eye_cache = eye.prepare_masked(eye_rgb256, eye_allow[..., None],
                               preserved_mask=iris_protect[..., None])
eye_result = eye_cache.at(100)
```

眼部实际SDK在399验证眼上已确认810862个虹膜像素和25686381个allow==0像素完全等于源图，变化区效果未被二次衰减。运行时只硬保护零区/显式iris，不再乘非零软mask，因为目标已经烘焙蒙版。工程眼白解析仍可能在高光/反射/边缘分类出错，精确零保护不能当作所有分割均正确。

## 身体中性灰：独立四通道模型

```python
from turing_sdk.masked_body_student import MaskedBodyStudent
body = MaskedBodyStudent(
    'runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx'
)
cache = body.prepare(rgb512, body_blend_mask)
result50 = cache.at(50)
```

body_blend_mask必须与当前源图对应，代表教师的combined m。当前模型保持原40张验证源，7029982个mask0像素最大改动0，整体MAE0.128/255。Body ZXH原业务参数先×2，因此缓存使用`sat(2*m*d/100)/sat(2*m)`比率；不能直接套普通degree lerp。保存PNG的m是原浮点mask量化近似。mask只作为网络条件和精确零保护，不重复乘软mask。

## 身体高低频磨皮：独立参考学生

```python
from turing_sdk.masked_hlsmooth_student import MaskedHLSmoothStudent
smooth = MaskedHLSmoothStudent(
    'runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx'
)
cache = smooth.prepare(rgb512, body_mask)
result50 = cache.at(50)
```

本项普通外部程度插值，不使用ZXH的×2比率。当前资格固定512²；原UI高频30、低频40随磨皮100保持默认，不是把三个参数全设100。恢复的原数值核和host主要图经过显式线性clamp/float32适配，未证明原纹理采样/中间精度/BodyMask producer完全一致。完整40图MAE0.0922/255、mask0像素精确保留。详细 [HLSmooth评审](runs-v13-body-hlsmooth-mask4-3080/REVIEW.md)。

## 去法令纹：头部局部四通道

```python
from turing_sdk.masked_face_student import MaskedFaceStudent
flw = MaskedFaceStudent('runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx')
cache = flw.prepare(head_rgb512, face_mask512)
result50 = cache.at(50)
```

用户要求只留头部并去除背景输入已实际落实。新head ROI数据9986有效、14skip；训练保留原pilot6500train/500val。MaskedFaceUNet在卷积前清mask0 RGB、原RGB旁路保留输出，40epoch完成。选中检查点完整500图MAE0.0555/255、变化区改善71.96%，82259885个mask0像素max0；schema3导出和真实SDK0..100检查均通过。调用者需先做对应头部ROI，不隐式把全景当头部或改变蒙版坐标。详见 [头部法令纹评审](runs-v12-flw100-head-roi-mask4-5090/REVIEW.md)。

## 仍在进行或不合格

- 身体肤色统一：3ch80epoch近恒等，5ch＋global色彩100epoch只改善19.1%且整图退步；两阶段60系数＋12空间attention latent学生自回归也只改善8.8%，均保留失败诊断，不列入合格清单。原229目标已全部闭合，native302全皮肤条件新增20源/33局部对照empty0，下一步改basis-aware监督，不重复改已完成模型。

## 模型索引

[五项完成候选身份索引](exports/feature-students-strength100-index.json)绑定ONNX、评审、教师和split SHA，并明确身体肤色统一失败状态。
- 小面积露肤输入：2956源/5503局部已整理并源图分组保存。按用户最新指示，已完成模型不再用这些素材或PPR10K重训；PPR的RAW/XMP只留作后续新任务。

以上API默认CPU、延迟加载；degree0精确返回输入且不推理。输入为HWC RGB浮点0..1，必须使用对应ROI/蒙版和各自模型接口；缓存后调整程度不再运行网络。它们尚未自动接入PixelMaster Qt生产链、RAW颜色链或批量导出。
