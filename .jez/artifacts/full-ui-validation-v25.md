# PixelMaster v25 修复与全功能自测

日期：2026-09-08（本轮跨日执行）。全部由主会话直接实现与验证，未启动 AI subagent。

## 结论

已修复用户报告的默认启动渲染失败、照片比例错误、曲线控制点不可正确拖动、HSL 拖动阻塞与跨色区写入，并补齐用户确认要求实现的 12 项人像效果。

验证覆盖当前界面的主要功能流程，不等同于“所有平台、所有输入和所有模型都已通过”。OpenCL 运行时、本轮缺少样本的多人选择、Windows/macOS 和完整无障碍仍有明确验证边界。

## 修复清单

### 界面与工作区

- 工程列表独立滚动、胶片带横向滚动，末项可达；切换照片会恢复适配视图。
- 暗色主题及默认前景色，数值和输入态明确着色；HSL/曲线/局部页签对齐。
- 长工程名省略并显示完整 tooltip，封面高度固定；参数标签单行、数值等宽，人像参数按组排列。
- 工作区切换校正合法页签，空工程清空旧照片，未加载完成时不显示可操作参数。
- 文件选择器错误可见；添加照片绑定被点击的工程，而非上一个打开的工程。
- 多工程防抖保存按路径保留，切换/删除前和正常关闭时刷新待保存记录。修复前新增测试可复现 A 工程待保存被 B 覆盖，修复后通过。

### 默认启动与渲染

- 默认 worker 搜索覆盖打包目录 `halide-workers/`，不再依赖 PM_HALIDE_WORKER。
- 保留第一次加载失败的错误链；重试重新加载原照片及其曲线，而不是向无源 renderer 重复发请求。
- 预览按解码后的源比例计算短边：测试 RAW 4688×7028，交互 1025×1536，终帧 2732×4096。
- 曲线使用真实 canvas 绘制 bounds 做命中，10px 点击容差；拖动更新源点、实时渲染，右键删除。
- 渲染 request 使用单调序号，并校验已加载源的 epoch；避免新源请求被旧队列唤醒吞掉、旧源帧被贴上新 epoch。
- 修复持有 latest mutex 期间执行 render 的锁阻塞、过期 wakeup 重复渲染、geometry/analysis 插队后低分辨率帧覆盖终帧。
- 状态订阅覆盖 canvas、直方图、参数页签、图库、胶片带和导出；旧帧释放 gpui atlas，错误日志可见。
- ONNX CUDA 内存按实际申请大小扩张，关闭最大卷积 workspace，避免推理耗尽显存后 gpui atlas 纹理失效。最新完整流程无此类 GPU/ORT 内存错误。

### HSL

- 以独立的八色区滑杆替代按鼠标当前 Y 坐标决定色区的旧网格，拖动保持所选颜色。
- Hue/Saturation/Luminance 均显示 -100..100 的控制值，可以输入和复位。
- 参考 Adobe Lightroom Classic Color Mixer 的公开控制语义：色相、饱和度、明亮度分离，对所选颜色范围操作。
- 未获得 Adobe 专有选择器/响应曲线，因此不声称像素级复刻 Lightroom。当前引擎的 Hue ±100 对应峰值约 ±35°，不是 ±100°；未虚构 Lightroom 的精确角度映射。
- 官方参考：https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/color-mixer.html

### 人像、局部与导出

- 接入 keepTexture、deoil、skinTexture、skinWhiten、skinRuddy、faceBright、faceSkinUniform、bodySkinUniform、darkCircle、teethWhite、eyeBright、eyeRed。
- 语义输入沿用已解析的人像 mask；补 body/under-eye 通道，眼白去红保护虹膜；所有新增效果保持默认值中性。
- 形体 anchors 从源像素坐标转为目标到源的归一化采样坐标，修复几何参数零效果；数值输入/复位也触发 geometry 更新。
- 大修复 patch 分块上传，不改变像素或放宽单 patch 契约，避免超过 1024 限制造成祛斑补丁失效。
- 局部中文标签对齐模型实际语义通道，蒙版叠加跟随当前对象/区域，未选区域透明。
- 局部曲线不依赖其它局部参数，也能显式激活并保存。
- 导出携带 local_curves，并按每张照片恢复 AI sidecars；不能只依赖当前画布的蒙版。
- 有语义效果的导出采用 2048 分块，仍输出源分辨率且不放宽 worker 的 5 秒单块 deadline。
- 导出百分比填充轨道，失败使用错误色，空照片按钮禁用；导出期间切源不会强制恢复旧源。

## 量化结果

| 类别 | 方法 | 结果 |
|---|---|---|
| 单元测试 | gpui 当前 binary tests | 22 passed |
| 引擎测试 | pm-engine lib tests | 47 passed，1 ignored（既有跳过项） |
| GPU generator | CUDA/CPU/OpenCL 三次干净构建 + ctest | 均通过 |
| 包内发现 | 子目录夹具，修复前失败/修复后通过 | 不再依赖 override |
| 默认启动 | 新 HOME、临时 cwd、无 override、无预热、2× DPI | 工程60末项、照片24末项、输入、返回修图通过 |
| 加载失败恢复 | 源文件先不存在，恢复后点击重试 | 获取新 epoch 的4096终帧 |
| 系统文件选择器 | 真实桌面，打开 A 后点击 B 的添加照片 | 只写 B；立即关闭保留 B 曝光0.75 |
| 横竖图 | 生成图 + 真实 RAW 的源/帧尺寸 | 比例误差小于0.001 |
| 曲线拖动 | 保存点位 + 图像差异 | 点(0.4801,0.5045)→(0.5892,0.7318)，MAE18.6102；删除复位MAE0 |
| 曲线通道 | RGB/R/G/B 单独拖动 | 四通道通过，非目标通道最大差≤2 |
| HSL拖动 | 连续20次移动 + 保存矩阵 | 只改红色色相；动作开始至4096终帧约2.3–2.6s（包含动作时间） |
| HSL48端点 | 8色区×3分量×正负端点 | 参数位置/方向与远端色区隔离通过；Hue约±35°；归零MAE0 |
| 全局14参数 | 色卡/灰阶/棋盘，各操作与复位 | 参数值正确，目标变化可测，复位MAE<0.5 |
| 校准6参数 | 原色校准各操作与复位 | MAE4.09–12.18，复位通过 |
| 人像25控件 | 真实RAW逐项操作、写回、复位 | 均测试；去红在全图阈值下偏小，见眼白ROI说明 |
| 新增12项 | 生成纹理、皮肤/眼牙语义mask | CUDA/CPU目标变化、方向、局部性、复位均通过；两后端图像逐像素一致 |
| 局部12参数 | 面部mask，区域内外变化对照 | 目标变化>0；区域外MAE最大约0.0000037；复位通过 |
| 局部曲线 | 所有其它局部控制为0 | MAE0.0892，删除复位通过 |
| 对比/输入 | 按住原图、松开恢复、Esc取消 | 曲线不进入原图对比，松开恢复；输入反斜杠不触发对比 |
| 缩放/平移 | 生成圆形包围盒 | 圆保持1:1；水平平移40px实际误差≤2px |
| AI批量导出 | 编辑RAW但选中另一照片后导出 | 输出4688×7028；美白前后JPEG MAE1.5589，效果未丢失 |
| 旧/新对照 | v24与v25分别渲染同RAW | neutral和orange-lightness+100均逐像素一致，MAE=0/max=0 |

完整参数轮次记录99项，其中 `eyeRed` 在全图均值阈值0.001下标记 NO_VISIBLE_CHANGE；进一步区域核验发现眼白107像素变化，最大通道差15，眼白ROI MAE0.369。人工生成眼白专项同时确认去红方向和虹膜保护，不能把全图平均变化小直接当作失败或直接改阈值放行。

新增12项专项的目标区域 MAE 分别为：keepTexture 1.658、deoil 3.154、skinTexture 1.361、skinWhiten 20.676、skinRuddy 1.548、faceBright 13.409、faceSkinUniform/bodySkinUniform 9.952、darkCircle 8.910、teethWhite 20.570、eyeBright 11.615、eyeRed 11.162。全部区域外 max=0、复位逐字节一致；去红虹膜 max=0。

## 证据与复跑

- `scripts/verify-ui-layout.sh`：默认包启动和60/24长列表。
- `scripts/verify-ui-load-retry.sh`：加载失败恢复。
- `scripts/verify-ui-image-controls.py`：99项参数操作/源比例/像素比较，生成图来自 Pillow，不依赖外部图像服务。
- `scripts/verify-ui-workflows.py`：25项工作流，包括缩放、通道曲线、蒙版、局部调整、导出、新建删除。
- `scripts/verify-ui-project-io.py`：真实桌面的系统文件选择器及立即关闭持久化，需显示器和 portal。
- `src-tauri/engine/src/bin/portraitcheck.rs`：独立mask+图像的12项数学行为检查。

结果与截图：

- [99项参数结果](../../build/runtime/ui-image-controls/results.json)
- [25项流程结果](../../build/runtime/ui-workflows/results.json)
- [文件选择器结果](../../build/runtime/ui-project-io/result.json)
- [CUDA人像专项](../../build/runtime/portrait-contract-cuda/results.json)
- [CPU人像专项](../../build/runtime/portrait-contract-cpu/results.json)
- [默认2×启动截图](../../build/runtime/ui-cold-final-2x/08-return-develop.png)
- [曲线拖动](../../build/runtime/ui-image-controls/04-curve-dragged.png)
- [脸部蒙版](../../build/runtime/ui-workflows/13-face-mask.png)
- [衣服蒙版](../../build/runtime/ui-workflows/12-clothes-mask.png)
- [导出完成](../../build/runtime/ui-workflows/18-export-complete.png)
- [最终真实桌面](../../build/runtime/final-live-verified.png)

包已重建到 `build/pixelmaster-gpui/`，worker 为 v25。release 与包内主程序 SHA-256 相同：`03a46ae6e20f5884e8b44bf791b5976a1b2a95e7f04c7d96182264d2d905880b`。

最终真实桌面从默认路径启动、打开用户工程，得到2732×4096终帧；face/local/inpaint sidecars上传成功，无渲染错误。打开前后用户工程SHA-256均为`1716c7bd64d0c2ff14ea536baae4e3c22dac4e944be4af3807d53ecbb08749b1`，未清空用户曲线/HSL。其已有曲线包含多个 y=1 的高位节点，所以显示偏亮并不代表默认基线变亮。

## 明确限制

- OpenCL worker 编译与 generator 测试通过，但本机直接执行 probe 失败：`CL_BUILD_PROGRAM_FAILURE / ptxas Unresolved extern function 'as_half'`。未签收本机OpenCL运行，也未跳过原有安全契约。
- Lightroom仅对照公开交互与色区语义，未使用 Lightroom 同源导出参考图，不能宣称像素级同效果；v24/v25精确对照是本项目的版本回归，不是Adobe对照。
- 真实人像使用现有单人RAW，未覆盖多人遮挡、所有肤色/光照/相机。生成语义mask检查算法边界，但不能替代更大模型质量数据集。
- 拖放导入、文件选择器多选、所有窗口大小、键盘完整可达性、Windows/macOS 未完成端到端签收。
- 当前gpui没有接线撤销/重做；README旧描述不能作为已实现证据，此轮不虚报通过。
- 现有导出仅JPEG，没有声称完成PNG/TIFF/自定义路径选项。
- 超过16个修复tile的输入会明确失败，不静默截断；缩略图失败缓存仍在进程重启后重试。
- 用户真实工程只用于最后打开验证；其余测试全部使用隔离HOME。测试程序均退出，仅保留恢复后的用户窗口。
