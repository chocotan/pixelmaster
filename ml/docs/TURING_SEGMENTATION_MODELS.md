# 图灵实际使用的面部／身体分割模型

本报告回答图灵包中模型和原宿主实际调用，不讨论PixelMaster已有SegNeXt／Sapiens训练。原始镜像、Sentis转换ONNX、native内嵌ONNX均沿用已恢复版本；本轮没有执行图灵GUI／DLL或新训练。

## 1. 直接结论

图灵有两条不同的分割模型系列：

1. **Unity／Sentis Matting系列**：MobileNetV3-Large兼容编码器＋修改过的MODNet式低分辨率语义／高分辨率细节／融合头，单RGB输入、单通道Sigmoid蒙版输出。整脸、面部皮肤、身体皮肤、全皮肤等使用同一结构、不同权重；不是一张19／22／39类softmax解析网络。
2. **原生SkinSegmenter**：RegSeg类grouped/dilated DBlock网络，固定608×608，单通道Sigmoid皮肤输出。它是独立模型，不应与Matting系列混称，也没有本轮证据说它替代了所有UI标准请求。

结构归因来自实际卷积拓扑、图连接和原生initializer名称。原训练源代码、准确upstream版本及训练数据未恢复，所以不能把“MODNet式”写成未经修改的官方MODNet。

## 2. Matting资源与任务

下表GUID均来自GetResourceKey真实选择器表，不是仅凭目录名推断。

| 图灵任务 | SDK类型 | 实际资源GUID | 已证推荐处理预算 |
|---|---|---|---|
| Face整脸 | 22／23 | 9bf617349c32467aa8d1b951ab1aec11／c55ac167b44c4284894d909153e73c8e | 512／384 |
| Skin_Face面部皮肤 | 24／25／26 | b75675e8362047dea1b1f0abff76da11／7abb4c3a336c4ed88c7160214e73bb19／817c708990de46649ebfcb9c9114ee8e | 512／384／256 |
| Skin_Neck颈部皮肤 | 27 | 55a715b90c3141e8b13e4153bed8c8ac | 512，另有独立ROI配置 |
| Skin_Body身体皮肤 | 30／31 | 0d36eb0244f14fa789ef0dec278dd528／755ef6d1549c4f3eab7cddfea52bc183 | 1024／512（真实配置switch；允许显式尺寸覆盖） |
| Skin_Full全皮肤 | 32／33 | a1d2c60c01b54dbbb0e8ed04652e6511／cbb051317b9c4d51ab047309db70daca | 1024／512（真实配置switch；允许显式尺寸覆盖） |

眼、瞳孔、眉、唇、嘴、牙、鼻孔、头发也有各自Matting选择值，不是把所有区域从一个多类网络中取类别。独立资源存在不代表每次修图全都执行。

整脸Face与面部皮肤Skin_Face语义不同；每个模型对耳朵、五官、颈等具体像素边界仍应通过实际图像／mask评估，不能只从名称断言。整人抠图、单人精细Matting也有独立分支，不等于Skin_Body。

## 3. 实际模型图核验

已检查上述10个Sentis转换ONNX：

- 输入`input0=[1,3,H,W]`，空间维动态。
- 每个最终head为`Conv(16→1,k1)→Sigmoid`。声明output shape为空占位，因此额外做了提取模型CPU推理，确认Face22、SkinFace24、SkinBody30、SkinFull32输出均为`[1,1,H,W]`；不能将空metadata说成标量。
- 每份转换ONNX为**14,856,857字节**，约14.9MB十进制；浮点initializer元素**3,704,738**。这个数字包括图常量／折叠参数，不能严格等同原训练可学习参数总数。
- 69个Conv，编码器有depthwise3×3／5×5、SE、HardSwish类分解。瓶颈通道及扩展宽度与MobileNetV3-Large逐项吻合：16→24→40→80→112→160，扩展64／72／120／240／200／184／480／672／960等。
- 头部是低分辨率语义、高分辨率细节、融合输出的MODNet式布局。低分支160→112→40、高分支32／64，融合40→32、concat后64→32，原RGB与32特征拼35→16→1。
- 与官方MODNet存在明确修改：部分辅助head卷积不同，HR融合拼接107通道而非典型99。故归类为**MobileNetV3-Large＋修改MODNet式Matting头**，不能断言源repo／权重来源相同。
- 10个网络拓扑／常量量级一样，但initializer SHA和文件SHA不同，**不是同一权重文件改名**。

直接证据：[ONNX图清单]( _re/tl/investigation/mapping/segmentation_model_contract/onnx_graph_inventory.json)、[架构归因]( _re/tl/investigation/mapping/segmentation_model_contract/architecture_attribution.json)、[实际输出shape探针]( _re/tl/investigation/mapping/segmentation_model_contract/output_shape_probes.json)。探针使用工程RGB01样本，不是原GUI预处理或效果一致性验证。

参考对照：[torchvision MobileNetV3源码](https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/mobilenetv3.py)、[官方MODNet结构源码](https://raw.githubusercontent.com/ZHKKKe/MODNet/master/src/models/modnet.py)。这些外部源码仅用作结构比对，不证明图灵使用该repo或相同训练配方。

## 4. 原生SkinSegmenter

原DLL实际SkinSegmenter loader在VA`0x18025d430`，`0x18025d5ff`读取内嵌模型源偏移`0x1ba6e60`，依据见 [原生角色映射]( _re/tl/investigation/mapping/findings.md)。提取产物为 [emb_0x1ba6e60.onnx](models/native/emb_0x1ba6e60.onnx)。

- 文件12,333,608字节，主要FP16常量；浮点initializer元素6,123,097，约610万量级。
- 输入`x.1=[1,3,608,608]`，输出`939=[1,1,608,608]`，CPU实际推理形状通过。
- 133个Conv，有grouped convolution、SE和混合dilation1／2／4／14；initializer真实保留`DBlock_in32_out48_d[1]_gw24_s2_se4`等名字。
- 编码stage为48、120、336／384，group width24、不同膨胀率split分支，与RegSeg类DBlock结构相符。精确官方recipe／版本未闭合，不能叫MODNet或Sapiens。

详细 [native图结构]( _re/tl/investigation/mapping/segmentation_model_contract/native_skin_graph.json)。标准身体／全皮肤请求可实际追到SDK30／32，不能因native608效果更稳就改写原UI所有分支默认选择为608。

## 5. 实际原宿主调用与边界

- Face请求返回SkinSegmentType.FACE=2，SkinFace请求返回SKIN_FACE=10，各有Fast／Full／Merge等处理器。
- 推荐配置`Uni_SDK_Matting_Wrapper.GetSDKRecommendConfig`真实switch已证Face512/384、SkinFace512/384/256；包装器实际使用该配置构造和运行Matting。并不意味着每个按钮质量档位固定同一尺寸，具体选择还受请求参数和producer影响。
- StandardMattingExecutor会调用`PortraitMaskUtility.ToUniSDKSegmentType`，标准SKIN_BODY11→SDK30，SKIN_FULL12→SDK32，再运行Run_Matting。单人精细执行器与多人体关联/融合是另外流程，原始网络概率不能直接等同UI最终保护蒙版。
- Matting专用Texture→Tensor的完整归一、硬件sRGB、输入crop、回贴resize、feather/expand及多人关联仍未全部闭合；前DeepRetouch的RGB变换证据不能无条件外推Matting。
- 因此当前能准确回答“图灵装了哪些分割模型、什么结构、哪些标准请求选它”，不把它夸成已经原厂端到端逐像素复现。

面部调用和推荐尺寸的地址／哈希详见 [面部分割证据](_re/tl/investigation/mapping/segmentation_model_contract/face_findings.md)；标准SKIN_BODY11→SDK30、SKIN_FULL12→SDK32、1024／512推荐、单人精细执行器及native分路见 [身体分割证据](_re/tl/investigation/mapping/segmentation_model_contract/body_findings.md)。原始文件及已完成模型均未修改，本轮没有启动分割训练。
