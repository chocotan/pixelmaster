# 美颜关键点与作用区域定位修复

用户实测指出瘦脸和其它美颜位置都不正确。v37只修复了位移场的全图扩散与归零残留，没有验证推理出的点是否位于实际五官上，因此不能作为定位已经正确的证明。本轮在同一张原图上直接叠加5点、106点和语义蒙版，并把位置断言加入真实模型/产品渲染验收。

## 已确认根因

- SCRFD网格原点写成 `(grid + 0.5) * stride`。当前原模型按 `grid * stride` 回归框和5点；多加的半步长经缩放回原图可达几十到百余像素。它同时影响人脸框、眼鼻嘴5点、依赖框的分割/修复ROI和后续塑形。
- `landmark_2d106.onnx` 需要1.5倍bbox的192方形裁剪，原代码却使用ArcFace识别模型的5点对齐。两种输入不是同一模型契约。
- 当前106模型图开头明确为 `Sub(data,127.5)`、`Mul(...,0.0078125)`，要求原始RGB0..255。Rust与Halide两条准备入口都再次做了归一化，导致模型输入近乎常量。修正两条入口，裁剪外使用黑边；保留XSeg所需的ArcFace工具，不把其调用一起改坏。
- Qt `PortraitMask` 将A通道固定255，渲染器却把它解释为眼下阴影覆盖。因此祛黑眼圈在整脸皮肤生效。A改为基于实际眼语义位置的眼下软椭圆，并排除眼核心和非皮肤；它是当前产品的区域适配，不是原PixCake黑眼圈算法。
- 同一Qt helper从未写入B通道，而渲染器用B读取身体皮肤。现在按各人物slot的BodySkin语义写入，保留人物选择；空/未选人物四通道全0。

人像RGBA契约是R=面部皮肤、G=五官保护、B=身体皮肤、A=眼下区域；A不是显示图透明度。Qt此前的“opaque alpha”测试固化了错误语义，本轮用眼下/眼核心/额头/嘴部/身体的独立位置检查替换。

## 真实点位证据

固定输入 `example-arw/DSC08947.ARW` SHA256 `f9540f40f384425ac4d8e983c21803c8210aa595ed2dc9b00792c7ac5cac1088`，正常解码4688×7028，分析代理1366×2048。原中性渲染、原图与分析数据使用同一方向和内容裁剪；未根据模型结果移动底图。

可见五官的宽松人工参考窗保存在 `pm-ai/tests/fixtures/face-coordinate-reference.json`。旧缓存5点全部位于对应窗外，修正后5点全部进入窗内。以独立SegNeXt虹膜语义中心核对，两眼5点误差从126.15/115.20个原图像素降至24.05/11.15；106点与虹膜中心的最近点误差从61.95/36.86降至10.26/4.54像素。此指标是一个真实样本的位置核验，不是任意姿态下的精确人工标注精度认证。

同一裁剪、同一底图的点位前后图：`build/runtime/beauty-coordinate-fix/points-before-after.png`；八类皮肤/眉/眼/唇/牙/整脸/眼白/虹膜叠加：`semantic-positions.png`。直接观察该样本旧眼部语义蒙版已经贴合眼睛，因此没有将所有问题都归因于一种全局位移，也没有对全部蒙版硬加一个偏移量。

检测器参考：https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py 。106点参考：https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/landmark.py 。实际模型SHA分别为 `bc24bb349491481c3ca793cf89306723162c280cb284c5a5e49df3760bf5c2ce` 和 `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf`，仍沿用项目现有权重，没有新增/恢复模型。

## 调用者与缓存

`NativePhotoAnalyzer` 与调试入口改用bbox推理；Qt通过C ABI、GPUI通过共享分析器获得相同修复。共享SCRFD decoder同时覆盖普通图像和Halide tensor输出。Halide直通/仿射准备均送入原始RGB；生成器合同与worker decoder夹具同步。

AI模型修订增加 `scrfd-grid0+lm106-bbox-rgb`、pipeline-v29→v30，磁盘缓存自动拒绝旧修订；新增负例验证旧错位版本不会命中。用户工程参数和`.pmp` v2不变；原图不改写，旧发布包与已运行旧窗口保留。AOT31、独立worker v38用于区分错误旧tensor准备；参数布局及C ABI未新增字段。

## 验收

单元合同验证三个stride零原点和源坐标映射、1.5倍裁剪的中心/角点、原始RGB通道与边界黑色、输入校验、旧缓存失效。`face_coordinates.rs` 实际运行安装模型，对照可见五官窗、106点与独立虹膜，并检查八个面部语义在四组裁剪/旋转/翻转/拉直条件下，所有超过1字节的变化都落在原图对应蒙版位置。局部曝光前后对照在边界外偶见单字节量化差，未将其计为可见空间错位；首次严格相等失败日志保留，最终合同逐项记录这些像素数且继续拒绝任何大于1字节的区域外变化。

Qt额外诊断逐项保存11种实际4096预览的美颜效果、真实上传RGBA/68通道bank和塑形锚点；验证各效应范围与相应源图蒙版/局部形变支持区一致、归零精确恢复，并实际导出原尺寸JPEG。身体B与眼下A有独立语义检查，不能用“效果有变化”代替“位置正确”。最终构建、CPU/CUDA、Qt及包状态记录在 `build/evidence/v38-ai-coordinate-contract/` 的status、日志和report。

正式v38已签发：三后端与canonical各9/9 Halide合同、原数值资源预算、43项来源和23项tonecheck通过；CPU/CUDA各5组既有像素合同通过。AI库73项通过、1项忽略；GPUI cargo check通过。两后端的真实位置合同均通过五官人工窗、独立虹膜与106点，以及8语义×4裁剪/旋转/翻转/拉直条件。6/6 Qt编辑回归通过，27控件实际RAW工作流与10项塑形逐项归零/撤销重做通过。

两后端实际2732×4096 Qt预览的11项独立美颜检查通过，各项范围外像素与alpha逐字节不变，每项归零精确恢复。眼下A通道仅2393个分析代理像素有覆盖，祛黑眼圈实际只改变9518个预览像素，包围框x∈[1017,1337)、y∈[1230,1295)；身体B逐字节等于真实BodySkin语义。原尺寸JPEG为4688×7028。实际作用位置图与逐项统计位于 `build/runtime/beauty-coordinate-fix/after-v38-{cpu,cuda}/{beauty-positions.png,position-report.json}`。

独立目录 `build/pixelmaster-qt-release-beauty-coordinates-v38/` 的staging、tar和deb实际解包启动、JPEG/PNG、运行库/ORT/worker身份均验证通过。tar SHA256 `4d6a134c93943da998a49a41ac5512f37e56bb219eb1d48a08db5a366d6ad793`，deb `2ac9cf99a6397b76413b2ad3f796cb9df4b5b5bad12056efb4a92cf378ef62b5`；deb仍是本机Arch构造，未经Debian系统安装认证。275份旧v37受保护文件未变。

新桌面PID2380481、窗口0x05400008已命名并激活为“PixelMaster — 定位修复 v38”，使用独立试看工程，瘦脸40；实际sealed CUDA worker SHA256 `5282f39f3119ac17fbda602eb5556b07f80189d143aea8ef56c3bf710f6d3fd2` 与发布文件相同，模型版本重算后命中新的有效缓存。用户旧窗口和工程保留。

本轮修复现有模型契约与区域接线，不表示PixCake全部美颜原算法已完成。轮廓、遮挡、侧脸的模型精度仍受当前安装模型限制；未更换原194点模型或恢复此前受阻的原生路径。OpenCL没有可用runtime时只报告构建，不报告真实像素通过。
