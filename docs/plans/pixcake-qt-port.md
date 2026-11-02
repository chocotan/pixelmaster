# PixCake Qt 界面移植

## 来源与边界

原版主界面使用 Qt Widgets。可执行文件携带 RCC 资源，未找到可以直接复用的 `.ui`、QML 或 C++ 窗口源码；不能把恢复资源等同于恢复了原程序全部窗口源码。

本项目恢复此前退役的 `qt/` 原生入口，并接入原版 QSS、SVG、PNG。资源清单 `qt/assets/source-manifest.json` 包含原程序/RCC 哈希、每文件来源、长度、SHA-256。当前提取 **221 / 1876** 份可复用资源，共 **2,933,416 bytes**：4 份原 QSS、142 个 QSS 引用资源、72 个导航素材、3 个画布工具图标。原 QSS 的 144 次 URL 引用全部有对应资源。`qt/assets/pixcake/legacy-widgets.qss` 是本项目编写的 QWidget 对象名适配层；`Theme::monochromeIcon` 保留原 SVG 字节，只在渲染时使用界面文字色，避免无 `fill` 的黑色图标消失。

布局由本项目现有 Qt 控件重建：40px 标题栏、图库/精修入口、黑色画布、工具导航、四组人像参数、黄色选中线和导出按钮、照片胶片带。人像保留25个已接线控件；新增裁剪、历史、预设工具与批量导出，均使用实际引擎和工程数据。

界面完成与原版算法完成分别记录。新恢复的效果配置已证明此前 `skinSmooth` / `neutralGrayStereoscopic` 绑定 `PortraitureCPU` 的原版功能归属错误：该CPU核心实际属于水润路径，中性灰走其它pipeline。现有控件实现不能计作对应原版功能完成，完整纠正及剩余输入见 `pixcake-full-beauty-port.md`。

## 引擎与工程

- GPUI 入口保留；Qt 通过 `pm-engine` / `pm-ai` 的 `native-capi` 按需链接 Rust 动态库。
- Halide workers 是唯一产品像素执行路径；Qt 不引入另一个渲染器或逐像素 Rust 处理。
- `PmAdjustments` 与 C 头文件通过大小/偏移断言检查，25 个人像字段与当前项目键一一对应。
- 完整 JSON 文档先经 `pm_engine_set_params_json` 解析，再叠加 Qt 当前调整。裁剪、HDR、降噪及未知嵌套元数据保留在文档内；保存不把工程降级成早期 Qt 的参数子集。
- 裁剪输出尺寸使用引擎 `pm_engine_output_size`，与全分辨率导出一致。
- native C ABI 返回的字节与浮点缓冲区使用 boxed slice 配对释放，Qt 图像在释放帧前复制。异步分析结果使用带原生释放函数的 `shared_ptr`；窗口关闭时先排空分析队列并删除持有结果的 watcher。
- Qt 使用 `AiRuntime` / `QLibrary` 管理同一 `libpm_ai.so`，在所有分析器和结果释放后显式卸载。这样 ORT 环境的 finalizer 在 CUDA 的进程退出回调之前运行。直接把 AI 库作为启动期动态依赖会导致 ORT 环境释放过晚；Valgrind 已复现 CUDA provider 读取已释放对象，不能靠碰巧退出 0 判定修复。
- ONNX Runtime 缺失/加载失败返回错误，禁止 Rust panic 越过 `extern "C"` 边界终止整个程序。

## 构建与运行

需要 Rust、LibRaw、Qt6 Core/Gui/Widgets/Concurrent/Svg、CMake、Ninja，以及现有已签发的 Halide workers。QtTest 仅开发验收需要。

```bash
./scripts/build-qt.sh
PM_MODELS="$PWD/models" ./build/qt-build/pixelmaster-qt

PM_MODELS="$PWD/models" ./build/qt-build/pixelmaster-qt \
  example-arw/DSC08947.ARW --tab 2
```

`PM_QT_BUILD_DIR` 可指定独立 Qt 构建目录；`PM_WORKER_DIR` 可指定当前 worker 集。应用在 `<exe>/onnxruntime-gpu/lib` 查找现有 ORT，`PM_MODELS` 指向本项目已配置模型目录。PixCake 解密模型和密钥仅位于忽略的 `build/`，不属于 Qt 资源提交内容。

## 原生验收

```bash
PM_WORKER_DIR="$PWD/build/backend-workers-v31" \
cmake -S qt -B build/qt-pixcake -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPM_ENGINE_DIR="$PWD/src-tauri/target/release" \
  -DPM_BUILD_QT_TESTS=ON
cmake --build build/qt-pixcake --target pixelmaster-qt pm_qt_workflow pm_qt_boundaries
PM_HALIDE_WORKER="$PWD/build/backend-workers-v31/pm-halide-worker-cuda" \
xvfb-run -a build/qt-pixcake/pm_qt_boundaries

PM_HALIDE_WORKER="$PWD/build/backend-workers-v31/pm-halide-worker-cuda" \
PM_MODELS="$PWD/models" \
xvfb-run -a -s '-screen 0 1600x1050x24 -dpi 96' \
  build/qt-pixcake/pm_qt_workflow example-arw/DSC08947.ARW \
  build/runtime/pixcake-qt-workflow
```

验收直接实例化实际 MainWindow，打开真实 RAW、等待 AI/渲染、键盘修改真实输入框，检查中性灰画布像素变化和归零复现；逐个检查 25 控件范围、参数状态及保存的 JSON，再点击实际胶片带切换到彩色测试图，验证带裁剪与旋转的全分辨率 JPEG 尺寸和未知工程字段保留。截图和导出写入 `build/runtime/pixcake-qt-workflow/`。这套测试验证 UI 接线，不替代每项原版算法的像素等价性测试。

退出状态也属于验收：早期运行虽打印工作流 PASS，ORT 环境析构仍曾触发堆损坏。修复后的工作流额外断言窗口销毁后 `libpm_ai.so` 已从进程映射移除，随后正常退出；不能只匹配 PASS 字符串。完整 Qt 工作流和独立最小 CUDA 推理的 Valgrind 复查均未出现原 ORT 释放后读取；完整工作流仍有 Qt/QSS 解析的向量读取和 XCB padding 报告，未宣称全部系统库零告警。

`pm_qt_boundaries` 已通过保存失败保留、阻止失败时关闭、空/缺失照片禁导出、连续导入、负向瘦脸归零、锐化细节 0、删除当前工程不重建、关闭时排队引擎任务保持串行，以及未消费 AI 结果在库卸载前只释放一次的回归。`clearPhoto()` 为保护引擎队列和 source 生命周期，会同步等待当前任务，忙碌时可能短暂阻塞界面。

两个 `native-capi` 库的 Rust 单元回归共 131 项通过、2 项原有忽略。原资源 SHA-256 逐项匹配，QSS 引用闭包通过。实际 CLI 的 `--project --import --adjust --export` 回归也通过：只修改新增照片并导出其 320×240 图像，原照片参数和未知字段保留。

`build-qt.sh` 实际执行通过。`cmake --install` 到独立 `build/qt-pixcake-stage/` 后，应用从安装目录的 `lib/` 加载原生 AI 库，并使用随附 workers 打开真实 RAW、生成截图和正常退出；运行时目录随安装复制，模型仍外置通过 `PM_MODELS` 提供。未安装系统软件包或改动系统桌面入口，未签发 Debian 包。
