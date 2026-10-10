# Classic 原生布局验收

状态：已实现并启动。依据用户批准的 `design/prototypes/classic/index.html`，未启动 subagent。

## 原生改动

- 58px 顶部品牌与四个工作区：图库 / 修改照片 / 人像精修 / 导出。
- 左侧238px：当前帧导航器、真实工程列表及数量、照片信息；各组可折叠，长列表可滚动。
- 中央中性灰画布，原始比例和20px留边；上下工具条保留文件位置、双侧栏开关、对比、上一张/下一张、适合/100%。
- 右侧312px：共享直方图与全局/人像/局部工具入口。基本、色调曲线、颜色混合器、校准改为独立折叠组；人像按皮肤、肤色、眼牙、形体分组。
- 全宽130px胶片带，含30px状态行；选中项可见，支持横向滚动与收起。
- 参数行42px，标签和等宽数值位于上方，滑轨占满下方；保留数值输入、Enter/Esc、双击复位和参数写回。
- 原生图标资产随应用加载；标题左对齐，数量和元数据来自实际工程，未添加历史/预设等假入口。
- F6/F7/F8切换胶片带/左右面板。修复数值提交后隐藏输入仍占焦点、导致快捷键失效的问题。
- 新“复位照片”命令重置当前照片参数/曲线，不触碰其它照片；此按钮仅在当前照片就绪时可用。

本轮不修改 Halide 算法、模型、参数协议或工程格式。之前会话已有的相关修改仍保留。

## 回归结果

入口：`bash scripts/verify-ui-layout.sh`，现委托 `scripts/verify-classic-layout.py`。测试使用隔离 HOME 和独立 Xvfb。

1. Classic布局及竖图终帧2732×4096。
2. 曝光0.75数值输入和持久化。
3. 复位照片恢复默认值。
4. 折叠曲线组内新增/拖动控制点：目标点约(0.6029,0.6818)，图像MAE约9.114。
5. 工具条按住对比显示原图，松开恢复。
6. HSL折叠组中输入红色色相60，保存矩阵正确。
7. F7/F8确实隐藏左右面板，参数仍保留。
8. 人像数值编辑和局部工具切换。
9. 胶片带滚动到并选中第24张。
10. 胶片带收起，100%放大与适合恢复灰色留边。
11. 图库滚动到底部并打开第60个工程。
12. Classic界面导出两张PNG源图为原始320×240的JPEG，队列无错误。

- 1× DPI：完整12项回归通过；最终截图按连续稳定画面采样，避免把交互帧当成终帧。
- 2× DPI：完整回归通过，**默认包启动、无worker override、无预热**。这是可用性检查，不宣称冷启动必然选择CUDA或达到CUDA性能。
- 加载失败后恢复源文件并点击重试：通过，脚本坐标已更新至Classic。
- 单元测试：22 passed。
- `git diff --check`：通过。
- release与包内二进制SHA-256一致：`497b321e944226e5515eb1512f9a3fb614d1f015fe420e6fd6a6a3560ec5ab74`。

## 最终桌面

已启动 `build/pixelmaster-gpui/pixelmaster-gpui`，从真实工程列表打开用户工程，获取2732×4096最终帧；face/local/inpaint sidecars均上传成功，没有渲染错误。

打开前后的用户工程SHA-256均为 `1716c7bd64d0c2ff14ea536baae4e3c22dac4e944be4af3807d53ecbb08749b1`。用户已有的高位曲线造成画面偏亮，没有擅自清空。

截图：
- [真实桌面](../../build/runtime/classic-live-verified.png)
- [默认修图布局](../../build/runtime/classic-1x/02-develop.png)
- [曲线展开](../../build/runtime/classic-1x/04-curve-open.png)
- [HSL展开](../../build/runtime/classic-1x/07-hsl-open.png)
- [人像精修](../../build/runtime/classic-1x/11-portrait.png)
- [局部蒙版](../../build/runtime/classic-1x/13-local.png)
- [图库末项](../../build/runtime/classic-1x/18-gallery-bottom.png)
- [导出完成](../../build/runtime/classic-1x/20-export-done.png)

## 验证边界

- 本轮针对新布局复测上述操作，没有重新运行上轮全部99项参数和12项人像数学矩阵；像素算法未变，相关证据见 `full-ui-validation-v25.md`。
- 新布局以当前gpui桌面最小1440×900逻辑像素为约束，未新增手机布局。
- 旧版 `verify-ui-image-controls.py`、`verify-ui-workflows.py`、`verify-ui-project-io.py` 和 `ui-smoke.sh` 的固定坐标属于pre-Classic，不应直接用于新布局。当前布局门禁使用上述新脚本，不能把旧坐标脚本失配当作新功能验收。
- 生产未实现预览中的示例工程搜索与示例数据，只显示真实功能和实际状态；未加入Lightroom专有模块或Adobe标识。
- OpenCL驱动限制与其它平台验证边界沿用前轮报告。
