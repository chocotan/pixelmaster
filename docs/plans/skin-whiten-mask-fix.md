# 肤色美白的矩形保护区修复

用户截图显示美白在眼睛下方、鼻梁与嘴周出现大块直角边界。使用同一`example-arw/DSC08947.ARW`、美白100和4096预览复现一致。

## 原因

SegNeXt原皮肤语义轮廓正确。Qt把眉、眼、唇、牙齿和口腔保护合并后，以固定24个分析proxy像素做水平/垂直最大滤波，等价49×49方形膨胀；对于这张proxy1366×2048、脸框约202×269的照片，保护区远超实际五官。原上传蒙版中28227个强皮肤像素有16166个被大保护区覆盖，约57.27%。

Halide还在输出画布坐标上对保护图采中心/轴向/对角9点、半径8像素，进一步放大保护图，并使相同源图的保护余量随预览尺寸变化。不是人脸类别号把鼻子误当眼睛，也不是简单的画布平移。

原始语义/上传保护/有效覆盖及美白结果留在忽略的`build/runtime/skin-whiten-before/`；`mask-contact.png`明确显示眼睛与嘴的圆滑语义被扩成矩形。同一批语义平面直接回放新helper后，原28227个强皮肤像素中被额外保护覆盖554个，约1.96%，原始皮肤概率不变；对照图和机器数据在`build/runtime/skin-whiten-mask-after/`。此回放验证的是保护图修复，不将它等同于最终像素输出验收。原生产worker对新回归测试在CPU、CUDA均失败，证据位于`build/evidence/v33-skin-mask-fix/v32-regression-*-expected-failure.log`。

## 修复

- Qt保留FaceSkin原始概率与所有五官原始保护概率，删除固定24像素方形膨胀。
- 只给每张脸的眼部语义增加小范围圆形软保护，再合并人物。半径按脸框在proxy里的最长边2.5%计算，对应现parser512输入与1.6倍脸框的8个parser像素余量，并有源尺寸上限。没有可靠脸框时保留原保护语义，不猜固定大半径。嘴唇/眉毛/牙齿不另做整体外扩。
- 软保护使用圆形抛物线最大包络，保留原概率核心，距离增加时衰减，没有直角方块或九点复制出的孤岛。线性复杂度，不对每像素扫描大圆盘。
- 元数据先更新faceBoxes与slotFaces，再生成保护图，避免首次分析和重新识别使用上一张脸的尺度。
- Halide直接采样完成后的源空间保护图，皮肤覆盖为`R*(1-G)`，删除输出像素半径8的重复扩张。预览、导出和分块共用同一保护范围。

这是现有美白/皮肤保护管线的产品bug修复，不代表原版全部美颜算法已完成。

## 验证

`qt/tests/portrait_mask.cpp`检查实际helper输出：原RGBA布局、原皮肤和五官概率保持、多人及单人选择、无人匹配、异常/非有限脸框、坏尺寸/长度、图像边缘、与直接圆盘参考逐值一致、嘴眉不扩大、鼻梁脸颊不被眼部矩形遮挡，以及400/800/1600三种尺寸的归一化覆盖一致。严格编译和ASan/UBSan检查通过。

`src-tauri/engine/tests/halide_portrait_contract.rs`新增真实worker合同：皮肤紧邻眼睛/鼻梁/脸颊必须仍美白；眼睛/嘴核心和背景不变；零强度和空蒙版不改变图像；96/48两种预览的同源皮肤覆盖一致；预览、整图导出、带非零tile origin的24px分块逐像素一致。旧v32在`48,40`皮肤点失败，不是只检查源码字符串。

`qt/tests/workflow.cpp`增加同RAW实际上传保护图的面积检查、美白100像素变化/背景不变/归零恢复，并保存实际mask与输出。`qt/tests/boundaries.cpp`用前一张脸的错误框/slot作初态，确认实际`applyAnalysis()`回调上传的保护图与最新人脸元数据生成的结果完全一致；Qt保护/边界/编辑/预设/批导共5项CTest先行通过。

已通过9项像素合同的v33 CPU早期副本实际渲染同一RAW、2732×4096预览和美白100。机器验证在 `build/runtime/skin-whiten-after-cpu/pixel-verification.json`：原先被大保护矩形挡住、现在应覆盖的52394个预览皮肤像素中，99.996%产生正确美白；原皮肤概率完全不变，原五官核心概率不降低；五官核心与背景RGB严格不变。

零强度与同CPU后端的旧v32对照逐像素一致。最初拿旧GPU图与新CPU图要求逐字节相等会触发后端量化差异，因此保留该失败记录，并补做同后端基线；没有放宽零强度断言。GPU最终对照仍用旧GPU作为基线。CPU实际美白前后图为 `build/runtime/skin-whiten-after-cpu/before-after.png`，检查脚本 `build/runtime/verify-skin-whiten-real.py`。

v33正式worker已签发到 `build/backend-workers-v33/`，canonical 6/6 CTest通过，CPU/CUDA各9项人像像素合同全部通过。数值资源上限未放宽；确切local depot期望从3480降至1048字节。OpenCL构建/来源验证通过，本机运行时不可用，未宣称实际像素通过。来源及回归结果见 `build/evidence/v33-skin-mask-fix/validation.log`，首轮旧metadata不匹配的失败日志也保留，最终重新构建使用正确签发摘要；488份旧v32文件和原用户窗口均未改变。

最终CUDA同RAW验证通过，`build/runtime/skin-whiten-after-cuda/pixel-verification.json`记录与CPU相同的覆盖结果：52394个原错误屏蔽的皮肤预览像素，99.996%恢复美白作用；零强度与旧CUDA原图逐字节相同，五官核心和背景逐字节不变。最终对照图为 `build/runtime/skin-whiten-after-cuda/before-after.png`。实际RAW的25控件/肤色美白/归零/切图/裁剪导出/退出工作流通过。

Qt保护图、边界、编辑、裁剪、预设与真实批量导出6/6 CTest在v33上通过。

修复源码提交为 `6bca1f26`。独立应用位于 `build/pixelmaster-qt-release-skin-mask-v33/pixelmaster-qt/bin/pixelmaster-qt`；同目录生成tar与本地deb，模型仍外置。`verification/result.json`通过实际JPEG导出、PNG截图、相对RPATH、原生库/ORT/worker来源及无私有模型/源码检查。deb保留本机Arch构造与GLIBC_2.43等依赖限制，不宣称Debian系统安装认证。

修复版实际桌面PID1824943打开同一RAW，人像面板美白100，并已置于前台。实际子进程memfd SHA256为 `71024134bc72cdb499acd15739d20dc507684d6bbd0c32caf70c2a13131bc51b`，与已验收v33 CUDA worker逐字节一致。原窗口PID1735260保留，未覆盖其中未保存的用户调整。
