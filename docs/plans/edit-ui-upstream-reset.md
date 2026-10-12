# 编辑界面收敛与上游控件还原

按用户确认，先下架本轮新接入的编辑入口；保留既有基础编辑和明确要求的混色器、色彩分级、裁剪。

基础控件以初始 GPUI 调整面板（`15c6c271`）的字段列表为依据：曝光、对比度、亮度、高光、阴影、白色、黑色、纹理、清晰度、去雾、自然饱和度、饱和度、色温、色调，以及原有点曲线和 HSL。

本轮下架入口：

- HDR 编辑与新增 OpenEXR/HDR 导出选择。
- 配置文件选择、用户预设保存/导入/应用。
- 参数曲线的四区域与三分割点。
- 点颜色采样与范围调整。
- AI 降噪开关、模型说明与 Amount。
- 新接入的锐化/降噪细节、颗粒/暗角扩展、黑白开关。
- 新增几何/光学编辑分组。
- 校准：初始版本已有，按用户明确要求一并移除。

上述是界面入口下架。已有工程的字段、History 和底层读取兼容继续保留；不会自动清空照片的旧调整，也不将点颜色/AI 降噪下架计为修复其运行问题。

混色器的八色调色板、色相五段渐变、饱和度三段渐变、亮度四段渐变来自固定上游 `b70ae1741e8236757377ca85eecaafb8788a82ab` 的 `crates/ui-egui/src/widgets.rs::track_stops`。

色彩分级以该提交 `crates/ui-egui/src/panels/edit.rs::grading/paint_wheel` 为依据：三轮三角布局、中间调在上；阴影/中间调/高光亮度、混合和平衡共五个滑杆；逆时针色相、整数色相/饱和度、双击清除轮盘色相/饱和度。像素算法仍是已移植并与上游 golden 对照的 OkLab Halide 实现，没有增加另一条像素路径。

裁剪控件依据 `crates/ui-egui/src/panels/right.rs::crop`：比例下拉及锁定、旋转、翻转、交换比例、重置、拉直滑杆、带度数的角度输入、可切换的拉直工具和自动、四列参考线及条件方向按钮。自定义宽高在菜单内整体 Apply/Enter，支持小数逗号。去除自行增加的底部 Apply/Cancel；Enter 或 Esc 退出并保留当前调整。

这是 GPUI 控件适配，不能把 egui 控件代码直接挂到 GPUI。上游裁剪面板下方的 Geometry/Upright 尚未移植，本次按新增入口下架范围不提供占位按钮，不能声称整个上游裁剪模块已经完整移植。

上述上游衍生控件遵循 LightCraft 的 MIT 许可，归属 ArtCraft Team 与贡献者；许可及固定来源见 `docs/third-party/lightcraft-adaptation.md`。

已通过裁剪组件 2 项、色轮方向 1 项和颜色参数契约 6 项检查；生产 Halide
16 项独立上游色彩 golden 的最大误差为 `0.000000387`。
首轮实际 Sony RAW 界面检查确认六个保留分组、三种混色器色条、三轮布局、
中间调着色实际生效、双击清零保存，以及比例下拉与十字手柄。截图只保留在
`build/runtime/edit-reset-ui/`。最终打包版本的裁剪 Enter/Esc 和框外旋转交互
与显存验收一起执行，最终 `build/runtime/lightcraft-memory-ui-accepted.log`
exit 0：色轮照片区域平均通道差 `9.0042`，双击复位 exact；比例 Enter 保存、
框外旋转与 Esc 保留当前调整通过。新包为 `build/pixelmaster-gpui-lightcraft-memory`。
