# 原生工作台：照片会话与工具接入

下文源码路径相对 `rust/pm-desktop/src/`。一次编辑只改变当前照片。切换照片可以保留选中的调色页签，但不能把前一张照片的草稿、取色结果、笔触或画布带到下一张。

## 从旧 UI 到原生版

| Electron 中的概念 | 原生入口 | 生命周期与职责 |
|---|---|---|
| `usePhotoSession`、`photoEpoch` | [PhotoSession](../../rust/pm-desktop/src/app/session.rs) | 选择照片时递增 `source`，重建画布、手势和待处理请求。`edit` 标识当前照片内的预览版本。 |
| `editorStore`、`WorkspaceDialogs` | [工作区](../../rust/pm-desktop/src/app/workspace.rs)、[弹窗](../../rust/pm-desktop/src/app/dialogs.rs) | 侧栏折叠、图库、同步和弹窗属于工作区。`Adjustment` 只存一份，页签、画布和蒙版叠加都读取它。 |
| `useLiquifySession`、画布工具手势 | [手工工具](../../rust/pm-desktop/src/app/manual.rs)、`tools/canvas.rs` | `Activity::Manual` 把活动工具和进入时的 `tool_state` 绑定。切换或退出清理临时交互，取消只还原手工状态。 |
| `useComposition`、`useCropGestures` | [构图事务](../../rust/pm-desktop/src/app/framing.rs)、`composition/overlay.rs` | `Activity::Compose` 独占画布。裁剪、旋转与透视先在草稿中修改，确认才写入照片；取消丢弃草稿和校正接收端。 |
| `photoEditSnapshot` | `PhotoEntry::editor_snapshot`、`app/session.rs` | `PhotoEntry` 是工程中的持久数据。历史记录编辑内容，不记录面板开关。原生历史也保存手工工具状态，支持 `.pmn` 跨进程恢复。 |
| `useRenderPipeline` | [预览调度](../../rust/pm-desktop/src/app/preview.rs)、`render.rs`、`display.rs` | SDK 会话持有解码与渲染资源，不是 UI 照片会话。`Target` 还区分区域、对比、叠加和交互质量。导出使用独立会话和入队快照。 |

## 一次操作如何结束

1. `app/ui.rs` 先接收文件和预览事件、轮询构图校正，再处理快捷键和界面。校正完成与右栏是否展开无关。取消后重进构图，旧任务的发送端不能写入新草稿。
2. `Activity` 只允许常规调整、手工工具、构图之一占用画布。局部调色是 `Adjustment::Local`，并非第四种互斥活动。手工工具暂时接管画布，切图后回到原先的调色页签。浮层控件和画布命中排除共用 `layout::CanvasControls`。
3. 调参时更新 `edit`，一次手势结束由 `commit` 记录历史。`edit` 也可因预览失效而变化，不等于历史条数。手工工具按笔提交；取消已落笔的工具修改会记录一次恢复操作。构图的多次修改一起确认，未修改时不增加历史。
4. `select` 在笔触待提交或构图无法确认时拒绝切图，不会自动排队重放。可切换时先完成当前手势，再创建新照片会话。预览按请求匹配，工具结果核对 `source`，取色结果还核对 `edit`。切换照片不等于工程落盘，保存由 `app/files.rs` 管理。

## 增加手工工具

1. 在 [tools.rs](../../rust/pm-desktop/src/tools.rs) 为 `Tool` 增加枚举值，在 `register_tools!` 中按显示顺序登记图标、名称、属性面板函数和 `needs_sync`。后者表示笔触提交成功后是否需要从快照刷新工具显示状态。顶部入口和属性栏都遍历 `Tool::ALL`。
2. 在 `tools/panel/` 实现属性控件，在 `tools/canvas.rs` 接入手势并生成 `Action`。可复用笔刷时核对 `radius`、`sample`、`finish` 和 `reset_interaction`。单独注册一行不会自动实现新笔刷算法。
3. 需要改变图像时，在 `tools/sdk.rs` 接入执行和恢复；核对撤销、工程重开、导出都能还原同一份工具状态。保留失败反馈，不能让未提交的笔触被切图覆盖。注册是编译期的，不加载第三方动态库。
4. 需要独立确认、取消和整幅预览的工具参考构图，明确 `Activity` 生命周期及保存、导出、离开、快捷键行为。普通滑杆用 `adjust/`，局部几何用 `masks/`，不额外创建会话或全局状态。

## 性能边界

`workspace()` 在调参后、画布绘制前调用 `direct_preview()`。满足条件时在共享 GPU 设备上直写窗口纹理；不能直出时保留后台合成。不要在这里等待 GPU、复制工程历史或扫描全项目。直方图网格在新统计数据或矩形变化时重建。更改评分或标记必须经 `filmstrip/` 的失效入口同步图库和胶片条，不能依赖下一帧全量哈希纠错。

功能与测量步骤见 [一期验收方法](phase-one.md)。
