# 原生工作台：照片会话与工具接入

下文源码路径相对 `rust/pm-desktop/src/`。单片编辑只改变当前照片，批量同步按确认的目标逐图写入。切换照片可以保留选中的调色页签，但不能把前一张照片的草稿、取色结果、笔触或画布带到下一张。

## 工作台界面

首次打开使用亮色。项目库和项目顶栏共用明暗切换按钮，按钮文字指向切换后的主题。`style.rs` 将选择保存在本机用户配置目录的 `pixelmaster/theme`，值为 `light` 或 `dark`。缺失或无效时使用亮色。界面偏好独立于 `.pmn` 和编辑历史。

[页面调度](../../rust/pm-desktop/src/app/ui.rs) 在打开项目前展示项目库，打开后共用项目顶栏。图库以固定筛选栏和可滚动网格展示照片，胶片与图库读取同一份筛选结果。若当前照片被筛掉，点击「精修」优先打开仍可见的已选照片，其次打开首张可见照片。空结果会提示修改筛选条件。

[精修页](../../rust/pm-desktop/src/app/workspace.rs) 使用单行顶栏，显示当前文件与保存状态。先分配全宽底部胶片条，再划分右侧属性区和画布。以 1920×1080、缩放 1 为基准，顶栏高 48，展开的胶片条高 118，中间区域高 914。图库仍使用高 60 的顶栏。[右侧图文导航](../../rust/pm-desktop/src/app/rail.rs) 依次为调色、人像、构图、AI 工具、蒙版、预设、历史。点击已选项可重新展开属性栏。构图（快捷键 `C`）和 AI 工具（智能去杂物、AI 祛路人）与液化、修复、图章共用单一属性区。画布左上是指针、液化、修复、图章，右上打开预设，左下选择缩放或适应窗口，右下切换分屏或按住查看原图。组件从 `Palette` 取界面颜色，照片通道、蒙版和笔刷的含义独立于主题。

胶片和侧栏可独立折叠。精修已取消专注模式，窗口将 `Tab` 交给 egui 处理控件、文本输入和弹窗的焦点导航。共享滑杆支持点击轨道、点击数值输入、方向键步进、双击复位和按住 `Shift` 以十分之一速度精调。按钮、开关和分组使用短过渡，参数和照片实时更新。

[影调面板](../../rust/pm-desktop/src/adjust.rs) 隐藏 HDR 开关与最大曝光范围，重置该分组保留原有 HDR 值。[EXR 导出](../../rust/pm-desktop/src/export/dialog.rs) 仍要求每张目标照片已启用 HDR，最大曝光范围在 0–5 EV 内。条件不满足时可改用 JPEG、PNG 或 TIFF。

## 批量范围与结果

[BatchView](../../rust/pm-desktop/src/filmstrip/batch.rs) 统一计算同步和导出的范围。跨筛选保留多选，显示已选、隐藏和最终目标数。同步默认「仅可见已选」，始终排除源片。导出默认「当前照片」。「当前照片之后」按可见排序取后续照片，当前片隐藏或排在末尾时没有后续目标。「全工程」需主动选择，处理隐藏目标需明确勾选。切换范围会清除勾选，取消后重开恢复默认，空范围禁用提交。

[同步](../../rust/pm-desktop/src/app/dialogs.rs) 预览最多两个目标文件名和余量。先在各目标副本上应用勾选的参数组并记录历史，全部成功后统一写回。可在目标片单独撤销。项目保存、预设操作、同步和导出通过[共用提示](../../rust/pm-desktop/src/app/feedback.rs) 反馈结果，进度窗口保留详情。[导出](../../rust/pm-desktop/src/export.rs) 按成功回执中的实际文件路径提供目录按钮或多目录菜单。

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

1. `app/ui.rs` 先接收文件和预览事件、轮询 AI 选区重放与构图校正，再处理快捷键和界面。折叠面板后两项轮询继续。取消后重进构图，旧任务的发送端不能写入新草稿。
2. `Activity` 在 `Adjust`、`Manual`、`Compose` 和 `AiRemove` 之间互斥切换。蒙版对应 `Adjustment::Local`。手工工具暂时接管画布，切图后回到原先的调色页签。四角浮层先于画布接收指针事件，防止点击、双击和滚轮穿透。颜色取样和笔刷按照片矩形与实际绘制区域的交集判断命中，拖出视口后仍处理已捕获笔触的释放。
3. 调参时更新 `edit`，一次手势结束由 `commit` 记录历史。`edit` 也可因预览失效而变化，不等于历史条数。手工工具按笔提交；取消已落笔的工具修改会记录一次恢复操作。撤销「取消工具修改」会恢复笔迹，重做会再次移除。构图草稿有独立撤销和重做，应用时合为一条照片历史，未修改时不增加历史。
4. [工具退出](../../rust/pm-desktop/src/app/ai_remove/exit.rs) 共用固定底栏。`Esc` 优先中止笔触、取样、构图拖动或在途任务。已有修改时，退出、切工具或切图会展开右栏，允许继续编辑、应用或二次确认放弃。`Enter` 执行当前主操作。有未处理 AI 选区时先执行消除或恢复选区，放弃选区保留已完成的结果。
5. [AI 消除](../../rust/pm-desktop/src/app/ai_remove.rs) 只合并 `manualRepair`，保留液化等其他工具状态。取消任务后按序恢复选区，重放暂停时仍保护选区。「重新处理」仅适用于当前会话最近一次可撤销的消除，后续擦回等操作会使其失效。
6. `select` 拒绝的切图请求不会自动排队重放。可切换时先完成当前手势，再创建新照片会话。预览按请求匹配，工具结果核对 `source`，取色结果还核对 `edit`。切换照片不等于工程落盘，保存由 `app/files.rs` 管理。

## 增加手工工具

1. 在 [tools.rs](../../rust/pm-desktop/src/tools.rs) 为 `Tool` 增加枚举值，在 `register_tools!` 中按显示顺序登记图标、名称、属性面板函数和 `needs_sync`。后者表示笔触提交成功后是否需要从快照刷新工具显示状态。`app/rail.rs` 在画布左上浮层按 `Tool::ALL` 绘制工具，`app/properties.rs` 负责在右栏展示当前手动工具参数和底部操作。
2. 在 `tools/panel/` 实现属性控件，在 `tools/canvas.rs` 接入手势并生成 `Action`。可复用笔刷时核对 `radius`、`sample`、`finish` 和 `reset_interaction`。单独注册一行不会自动实现新笔刷算法。
3. 需要改变图像时，在 `tools/sdk.rs` 接入执行和恢复；核对撤销、工程重开、导出都能还原同一份工具状态。保留失败反馈，不能让未提交的笔触被切图覆盖。注册是编译期的，不加载第三方动态库。
4. 需要独立确认、取消和整幅预览的工具参考构图，明确 `Activity` 生命周期及保存、导出、离开、快捷键行为。普通滑杆用 `adjust/`，局部几何用 `masks/`，不额外创建会话或全局状态。

## 性能边界

`workspace()` 在调参后、画布绘制前调用 `direct_preview()`。满足条件时在共享 GPU 设备上直写窗口纹理；不能直出时保留后台合成。不要在这里等待 GPU、复制工程历史或扫描全项目。直方图网格在新统计数据或矩形变化时重建。更改评分或标记必须经 `filmstrip/` 的失效入口同步图库和胶片条，不能依赖下一帧全量哈希纠错。

功能与测量步骤见 [一期验收方法](phase-one.md)。
