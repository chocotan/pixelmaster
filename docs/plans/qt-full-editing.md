# Qt 编辑流程补齐

本次补齐 Qt 日常编辑流程；不表示 PixCake 全部原版美颜算法完成。原配置纠正及算法阻塞见 `pixcake-full-beauty-port.md`。

## 使用入口

右侧工具栏保留调色、局部、人像，新增裁剪、历史和预设。

- 裁剪：自由、原始、预设与自定义比例；八个控制点和移动；顺逆时针90°、翻转、拉直、重置。应用产生一次历史记录，取消恢复原状态。Enter/Escape作用于画布，数字编辑器的Enter先确认输入。
- 历史：Ctrl+Z撤销，Ctrl+Shift+Z重做，历史列表可跳转或清空。每张照片独立，保存并重开仍可继续撤销；一次滑杆/曲线/蒙版手势合为一步，撤销后新修改会截断重做分支。上限沿用原实现200个状态（含基线）。
- 预设：保存、载入、应用、删除 `.pmpreset` v1。只应用全局调色和四条曲线；保留目标照片的裁剪、人像、局部蒙版和未知元数据。
- 批量导出：顶部更多菜单或Ctrl+Alt+E，选择目录后开始；显示逐图进度、错误并支持取消。已存在文件使用新名字，原照片和源工程不被批量任务覆盖。打开后关闭尚未开始的对话框不提交裁剪草稿。
- JPEG导出需要 `.jpg` / `.jpeg`。界面未填写扩展名时补全 `.jpg`；CLI将 `.png` 用作JPEG输出路径会失败，防止文件扩展名与编码不符。`--grab`仍生成PNG界面截图。

## 复用与接线

GPUI原有纯数据工程、历史和预设实现移动到 `pm-engine` 的 `project.rs` / `history.rs` / `presets.rs`，GPUI原入口通过导出继续使用同一实现。Qt经 `pm_edit_history_json` / `pm_edit_preset_json` 调用，`.pmp`仍为v2，不另造历史格式或重复参数校验器。

`parameter_document.rs`复用完整参数文档处理；严格解析引擎已知裁剪字段，同时在原文档和历史快照中保留嵌套扩展。`crop_capi.rs`只提供现有 `crop.rs` 的几何/约束计算，不处理产品RGB。

裁剪编辑时，同一Halide引擎临时输出未裁剪图，覆盖层只绘制框、控制点和辅助线。蒙版鼠标、覆盖图和矢量控制点使用与实际帧配套的裁剪仿射，避免裁剪/旋转后将源蒙版拉伸到整个输出。旧的在途预览不能更新新几何。

撤销/预设恢复完整参数、全局和局部曲线、自定义蒙版、人物几何。导出就绪判断包含待完成的AI、保护图、自定义蒙版与几何任务，防止“撤销后立即导出”使用旧蒙版。

批量导出使用每张照片的私有工程快照，启动同一个Qt应用的现有CLI路径；所有解码、AI侧输入、曲线、蒙版、裁剪和JPEG仍走现有引擎。以参数数组启动子进程，不经过shell。每张重新初始化引擎有额外开销，尚未用持久批处理会话优化。

AI分析缓存新增实际模型集合身份：canonical模型目录、8个会用到的模型文件名、存在状态、大小、纳秒mtime。不同模型目录或补装可选模型不会复用旧的缺蒙版缓存。只读取metadata，不扫描约18GB权重；同时保留大小和mtime的内容替换仍不能据此检测。

## 验证

```bash
cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --features native-capi --lib
cargo test --manifest-path src-tauri/Cargo.toml -p pm-ai --features native-capi --lib
cargo check --manifest-path gpui/Cargo.toml

cmake -S qt -B build/qt-pixcake -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPM_BUILD_QT_TESTS=ON \
  -DPM_ENGINE_DIR="$PWD/src-tauri/target/release"
cmake --build build/qt-pixcake --target pixelmaster-qt \
  pm_qt_workflow pm_qt_boundaries pm_qt_crop pm_qt_presets \
  pm_qt_batch_export pm_qt_editing pm_qt_stability
PM_HALIDE_WORKER="$PWD/build/backend-workers-v31/pm-halide-worker-cuda" \
xvfb-run -a ctest --test-dir build/qt-pixcake --output-on-failure
```

验证材料位于忽略的 `build/runtime/`：

- `qt-shared-edit-tests.log`：共享工程/历史/预设与C ABI、裁剪数学、扩展字段回归。
- `qt-editing-shortcuts.log`、`qt-canvas-crop-drag.log`、`qt-gallery-return-editing.log`：真实Qt滑杆手势、Ctrl+Z／Ctrl+Shift+Z、像素撤销/重做、分支、实际画布控制点拖动、裁剪应用/取消、JPEG尺寸、未知字段、照片隔离及重开恢复；另含裁剪后的蒙版同位及10像素命中容差、立即导出、恢复拖动hook、取消批量对话框，以及图库往返和取消在途切图回归。
- `qt-editing-cpu.log`：CPU worker的编辑像素流程。
- `qt-full-batch-export.log`：实际应用/worker导出，与直接全管线导出逐像素比较，包含曲线和径向蒙版；坏图/缺图、取消、重名、私有目录清理、原文件不变。
- `qt-stability.log`：120次切图、修改/撤销/重做和1100×700／1520×960布局切换通过；进程RSS由预热后约148MB至约238MB，增长约90MB，每张历史不超过200个状态。此测试不等于多日运行或GPU显存稳定性签发。
- `qt-full-edit-raw.log`：实际RAW、AI、25人像控件、画布变化/归零、胶片带切图、裁剪导出及AI库退出顺序。

独立审查发现并复现的3项P2已修复：旧蒙版立即导出、裁剪退出丢失拖动hook、打开批导意外提交裁剪草稿。JPEG误扩展名也已在共享导出入口拒绝。

发布脚本、解包运行、宿主ABI和Debian安装限制见 `qt-release-packaging.md`。本次不把候选GPU调度基准等同于发布版端到端性能，也不把实验模型推理等同于原版算法等价。
