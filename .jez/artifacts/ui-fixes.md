# UI 修复验证

> 此文为第一轮记录，后续用户复测暴露了默认启动、比例、曲线和HSL问题。最终修复与量化验收以 [v25 全功能自测报告](full-ui-validation-v25.md) 为准，不以本文件的早期“通过”记录替代最终验收。

日期：2026-09-07。直接在主会话完成，未启动 subagent。

## 已修复

- 工程列表独立纵向滚动，工具栏固定；胶片带横向滚动，当前项可见。
- 全局暗色主题、默认前景色、滑块数值和输入态颜色；强调底色采用可读的深色文字。
- 工作区切换统一校正页签，鼠标与数字快捷键走相同逻辑。
- 参数标签固定单行、数值等宽排版、人像分组；工程标题截断并提供 tooltip，封面高度稳定。
- 新建与导出按钮正常流对齐，修图页签居中。
- 空工程显示无封面；缩略图失败有终态；无照片导出禁用，未就绪时不展示可操作参数。
- 导出进度按相对宽度显示，失败使用错误色；移除点击整个导出标题区即可触发导出的行为。
- 输入焦点内的反斜杠不会启动画布对比。

## 验证结果

- `cargo test --manifest-path gpui/Cargo.toml --bin pixelmaster-gpui --offline`：10 passed。
- `bash scripts/verify-ui-layout.sh`：debug、1440×900、1× DPI 通过。
- `PM_UI_SCALE=2 PM_UI_BIN="$PWD/build/pixelmaster-gpui/pixelmaster-gpui" PM_UI_OUT="$PWD/build/runtime/ui-layout-2x" bash scripts/verify-ui-layout.sh`：已打包 release、2880×1800、2× DPI 通过。
- 两轮界面验证均实际打开第 60 个工程、输入并提交曝光值、从精修返回修图再次输入、滚动到并选中第 24 张照片。
- 真实 RAW 已得到 1536 交互帧和 4096 最终帧。隔离 HOME 先预热 CUDA，解决前一轮评审的冷启动 probe 阻断。
- `bash scripts/build-gpui.sh` 成功；打包二进制与 release 二进制 SHA-256 一致。
- `git diff --check`、`bash -n scripts/verify-ui-layout.sh` 通过。

截图：[工程末项](../../build/runtime/ui-layout-2x/03-library-bottom.png)、[数值输入](../../build/runtime/ui-layout-2x/05-value-edit.png)、[人像参数](../../build/runtime/ui-layout-2x/06-portrait.png)、[返回修图](../../build/runtime/ui-layout-2x/08-return-develop.png)、[胶片带末端](../../build/runtime/ui-layout-2x/09-filmstrip-end.png)。

## 边界

- 不修改真实工程，测试只写临时 HOME；本次测试进程均已退出，用户正在运行的旧进程未强制关闭。
- 最新程序：`build/pixelmaster-gpui/pixelmaster-gpui`。需要退出旧进程后重新启动。
- 缩略图失败缓存到本次进程结束；文件恢复后需重启重新加载，目前不增加重试按钮。
- 未执行完整真实批量导出、Windows/macOS 验证或完整键盘无障碍审计；本次不改图像引擎和 RAW 处理。
