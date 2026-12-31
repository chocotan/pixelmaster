# 原生工作台：照片会话、预览架构与工具接入

下文源码路径在未特别说明时相对 `rust/pm-desktop/src/`。单片编辑仅作用于当前照片，批量同步与导出按确认的目标范围逐图执行。切换照片可保留调色页签选择，但不会将前一张照片的草稿、取色结果、笔触或画布状态带入下一张。

## 核心会话模型

原生工作台以 Rust 所有权明确拆分“持久工程数据”“单图界面会话”“工作区布局状态”与“后台渲染/导出执行体”：

| 核心类型 / 模块 | 源码入口 | 生命周期与职责 |
|---|---|---|
| `PhotoEntry` / `Document` | `pm_engine::project::PhotoEntry`、[library/document.rs](../../rust/pm-desktop/src/library/document.rs) | 工程持久化数据。`.pmn` 保存原片路径、调色与局部参数（含 `local_masks`、`local_pro_grading`）、手工工具状态（`tool_state`）、编辑历史与选片元数据，并维护 `.autosave` 侧车恢复。 |
| `PhotoSession` | [app/session.rs](../../rust/pm-desktop/src/app/session.rs) | 当前照片的界面会话。切图时递增 `source`，重建画布、手势、遮罩缓存与在途请求；`edit` 标识当前照片内的预览版本。同时持有 `Adjustment`（`Global`/`Local`）、`cached_mask_doc`、`OverlayFingerprint`、人像面板与工具状态。 |
| `Workspace` | [app/workspace.rs](../../rust/pm-desktop/src/app/workspace.rs)、[app/dialogs.rs](../../rust/pm-desktop/src/app/dialogs.rs) | 跨照片的工作区状态，包括图库/精修视图切换、`InspectorTab`（调色/人像/预设/历史）、右侧栏折叠、任务中心（`TaskCenter`）、参数同步选项（`SyncGroups`、`sync_mask_mode`、`BatchUndo`）与各类弹窗。 |
| `Activity` | [app/session.rs](../../rust/pm-desktop/src/app/session.rs) | 画布交互所有权状态机，在 `Adjust`、`Manual { tool, before }`、`Compose(Box<Composition>)` 与 `AiRemove { before }` 之间互斥切换，确保同一时刻仅一个交互模式接管画布手势。 |
| 预览直出与后台调度 | [app/preview.rs](../../rust/pm-desktop/src/app/preview.rs)、[display.rs](../../rust/pm-desktop/src/display.rs)、[render.rs](../../rust/pm-desktop/src/render.rs) | `Display` 与 `Desktop::direct_preview()` 负责在共享 GPU 设备上直写窗口纹理；`Worker`（`pm-preview`、`pm-fast-preview`、分析与 AI 消除线程）负责解码、复杂管线合成与异步回传，`Target` 区分视口区域、对比、叠加与交互质量。 |
| 导出队列（`Export` / `Run`） | [export.rs](../../rust/pm-desktop/src/export.rs)、[export/queue.rs](../../rust/pm-desktop/src/export/queue.rs) | 独立后台导出执行体。入队时捕获每张照片的快照、源文件印记与模型目录快照（`ModelCatalogSnapshot`），独立会话渲染落盘，支持取消、进度追踪与失败项一键重试。 |

## 工作台界面与导航布局

[style.rs](../../rust/pm-desktop/src/style.rs) 将主题偏好保存在系统用户配置目录的 `pixelmaster/theme`（`dark` 或 `light`，缺失时默认暗色），独立于 `.pmn` 工程与编辑历史。界面颜色统一取自 `Palette`，照片色彩、蒙版红膜与笔刷语义独立于明暗主题。

[页面调度](../../rust/pm-desktop/src/app/ui.rs) 在未打开工程时展示项目库，打开工程后在图库与精修页之间共用 44 pt 单行顶栏（含视图切换、保存状态、任务中心、主题切换与导出按钮）。图库与底部胶片条读取同一份筛选结果；若当前照片被筛出，进入精修优先定位仍可见的已选照片，其次首张可见照片。

[布局尺寸](../../rust/pm-desktop/src/layout.rs) 与 [精修工作区](../../rust/pm-desktop/src/app/workspace.rs) 采用固定逻辑像素划分（默认窗口 `1560×951`，最小 `1120×691`）：顶栏高 44 pt，底部胶片条展开高 108 pt（折叠 34 pt），右侧工具栏宽 44 pt，属性区宽 304 pt（底部工具操作栏高 58 pt）。

- **右侧图文导航栏**（[app/rail.rs](../../rust/pm-desktop/src/app/rail.rs)）自上而下依次为：**调色**、**人像**、**构图**（`C`）、**AI 工具**（AI 消除 · 去杂物 / 祛路人）、**蒙版**（`Adjustment::Local`）、**预设**、**历史**；底部提供快捷键速查（`?`/`F1`）与属性栏折叠/展开（`Tab`）。构图、AI 工具与手工工具共用右侧单一属性区。
- **画布四角浮层**（[app/rail.rs](../../rust/pm-desktop/src/app/rail.rs)）：左上提供指针与手工工具（液化、修复、图章），右上快速展开或返回预设面板，左下控制缩放与适应窗口，右下切换分屏（`Y`）与按住查看原图。四角浮层优先于画布接收指针事件，避免点击与滚轮穿透。
- **交互控件与 HDR 出口**：共享滑杆支持轨道点击、数值输入、方向键步进、双击复位及按住 `Shift` 以十分之一速度精调。[影调面板](../../rust/pm-desktop/src/adjust.rs) 提供「HDR 高动态范围」折叠开关、0–5 EV 高光余量与 SDR 预览映射微调；[导出弹窗](../../rust/pm-desktop/src/export/dialog.rs) 支持 JPEG、PNG 8-bit、TIFF 与 OpenEXR HDR（`.exr`），选择 `.exr` 时校验全部目标照片均已启用 HDR。

## Direct-GPU L3 局部调色与动态蒙版同步

[局部蒙版系统](../../rust/pm-desktop/src/masks.rs) 支持三类选区来源：多人物与背景语义（[masks/targets.rs](../../rust/pm-desktop/src/masks/targets.rs)：所有人、背景及人物 1..N 的皮肤、面部、五官、头发、衣服等）、AI 一键选区（主体、背景、天空、10 类场景与宠物、SAM 2 智能选区）以及自定义几何/范围蒙版（画笔、线性/径向渐变、亮度与颜色范围，支持加/减/交集与反相）。每个蒙版层除 14 项基础参数、局部 HSL 与局部曲线外，还可在 [masks/pro_grading.rs](../../rust/pm-desktop/src/masks/pro_grading.rs) 配置 `LocalProGradingBank`（最多 4 组局部点颜色、局部 3D LUT 与局部细节）。

- **Direct-GPU L3 直出路径**（[app/preview.rs](../../rust/pm-desktop/src/app/preview.rs)、[display.rs](../../rust/pm-desktop/src/display.rs)、[render.rs](../../rust/pm-desktop/src/render.rs)、[pm-sdk/src/session/render.rs](../../rust/pm-sdk/src/session/render.rs)）：在渲染画布前，`Desktop::direct_preview()` 调用 `Display::grade()` 与 `Worker::grade()`，在不阻塞 UI 线程的前提下尝试获取 `Session` 锁，直接将当前配方编码写入共享 `wgpu::Texture`（零 CPU 回读）：
  1. `PhotoSession::cached_mask_doc` 按 `edit` 缓存已解析的 `CustomMaskDocument`。当蒙版发生变化且所需语义快照与栅格平面均已驻留时，`Worker::grade()` 在当帧直接执行 `masks::apply()`，使所有局部 L3 调色保持在 Direct-GPU 路径内。
  2. 当 AI 人像精修激活且全图 L2 预览已物化时，`try_render_display_with_fidelity()` 自动转入 `try_render_beauty_l3_display()`，在 GPU 上实时计算 L3 并完成 16-tap 线性传输，拖动全局或局部调色滑杆无需重跑精修模型。
  3. 缩放状态下可由 `try_render_zoom_display()` 投影常驻瓦片；液化位移场激活且交互拖动时叠加 GPU `Warp` 计算通道；当遇到独立显示 GPU（`PM_DISPLAY_GPU_INDEX`）、强制 RGBA 回退（`PM_DESKTOP_RGBA`）、HDR、AI 降噪、未物化语义/栅格平面或后台会话忙碌时，自动回落至 `Worker` 后台合成。
- **动态蒙版同步**（[app/dialogs.rs](../../rust/pm-desktop/src/app/dialogs.rs)、[pm-sdk/src/masks/ai_local.rs](../../rust/pm-sdk/src/masks/ai_local.rs)）：批量同步勾选「局部蒙版」时，支持 `MaskSyncMode::Replace`（替换目标现有蒙版）与 `MaskSyncMode::Append`（叠加保留目标现有蒙版）。同步仅复制可跨图复用的 AI 主体、背景、天空、场景与宠物、渐变及范围蒙版，自动跳过依赖原图坐标的手绘笔触与单人蒙版；目标照片加载或渲染时，`masks::apply()` 触发 `Session::recompute_synced_custom_masks()` 按目标画面动态重算 AI 栅格平面并更新 `plane_id`。

## 5k 级胶片条选片、AI 智能选片与批量范围

- **5k 级虚拟化与缩略图管线**：[filmstrip/index.rs](../../rust/pm-desktop/src/filmstrip/index.rs) 的 `View` 按 `(Filter, Sort, culling.revision, search)` 增量缓存可见索引与 `O(1)` 位置反查表，由 [图库](../../rust/pm-desktop/src/filmstrip/gallery.rs) 与 [底部胶片条](../../rust/pm-desktop/src/filmstrip.rs) 共享，并通过 `ScrollArea::show_viewport` 仅渲染可视行/列。[filmstrip/tiles.rs](../../rust/pm-desktop/src/filmstrip/tiles.rs) 使用全局 4 线程 `ThumbPool`（队列上限 64、LRU 纹理缓存上限 1024 / 回收阈值 896）结合 SDK 缓存异步解码 384 px 缩略图，保障数千张照片工程的流畅滚动与筛选。
- **离线 AI 智能选片**（[filmstrip/culling.rs](../../rust/pm-desktop/src/filmstrip/culling.rs)、[pm-sdk/src/culling.rs](../../rust/pm-sdk/src/culling.rs)）：后台任务按 1280 px 代理边长并行分析并持久化磁盘缓存（`pm-culling-v1`），计算眼部/主体对焦清晰度、闭眼（EAR）、综合评分与连拍分组排名（`G1 · 1/4`），提供「全部 / 最佳精选 / 闭眼 / 模糊 / 瑕疵图」筛选并将摘要写入 `.pmn` 元数据。
- **统一批量范围 (`BatchView`)**（[filmstrip/batch.rs](../../rust/pm-desktop/src/filmstrip/batch.rs)）：统一计算参数同步与导出的目标集合，覆盖 `Current`（当前照片）、`VisibleSelected`（仅可见已选）、`Selected`（已选照片）、`Picked`（全部留用）、`Filtered`（当前筛选结果）、`Following`（当前照片之后）与 `All`（全工程）7 种范围。跨筛选保留多选，通过 `smart_sync_scope()` 与 `smart_export_scope()` 选取非空默认项；同步始终排除源片，按 9 组 `SyncGroups`（白平衡、颜色、影调、曲线、细节与特效、局部蒙版、人像美肤、妆容与发色、面部与美体塑形）事务性写入并在 [app/feedback.rs](../../rust/pm-desktop/src/app/feedback.rs) 提供整批撤销（`BatchUndo`）；导出结果按实际输出路径提供目录定位入口。

## 多人物人像精修面板 (`beauty/`)

[beauty/panel.rs](../../rust/pm-desktop/src/beauty/panel.rs) 组织 12 大精修分区（祛除瑕疵、皮肤调整、面部重塑、表情管理、牙齿美化、眼睛增强、妆容调整、头发调整、手部美化、脚部美化、全身美型、服装调整），顶部固定工具栏独立于滚动区域，确保滑动参数时人物切换与搜索栏始终可见：

- **多人物与角色路由**（[beauty/status.rs](../../rust/pm-desktop/src/beauty/status.rs)、[beauty/filter.rs](../../rust/pm-desktop/src/beauty/filter.rs)）：根据人像分析结果生成可选人物圆形头像（`全部人物` / `人物 1..N`，绑定 `active_face`）及角色分组标签（`role_beauty_enabled`、`active_role_filter`），支持右键覆写单个人脸角色（`face_role_overrides`）与独立皮肤质感策略（`skin_texture_overrides`）。
- **拓扑感知调度与模型校验**（[app/preview.rs](../../rust/pm-desktop/src/app/preview.rs)、[beauty/availability.rs](../../rust/pm-desktop/src/beauty/availability.rs)、[models.rs](../../rust/pm-desktop/src/models.rs)）：`active_stage_topology()` 仅对激活阶段集合、目标人脸与保护开关做哈希，忽略连续强度滑杆数值变化，拖动强度时不会中止或重启上游检测。面板异步检查精修模型可用性，仅在加载中、未检测到人脸或模型异常时渲染顶部紧凑提示条与重试入口。

## 空间 AI 追色 (Spatial AI Color Match)

[adjust/film.rs](../../rust/pm-desktop/src/adjust/film.rs) 的 `color_match()` 在独立线程中选取任意常规图片或相机 RAW 作为参考图，提取 200B Lab 分布统计（`ColorMatchStats`）并记录 `color_match_ref_path`。

渲染阶段由 [pm-sdk/src/pipeline.rs](../../rust/pm-sdk/src/pipeline.rs) 的 `apply_ai_color_match_if_changed()` 按 `(source, reference)` 内容哈希查缓存并按需调用 [pm-ai/src/ai_color_match.rs](../../rust/pm-ai/src/ai_color_match.rs)（`ai_color_match.onnx`，双输入 `256×256` sRGB），预测 3D `delta_lut`（`17×17×17×3`）与空间双边网格 `bilateral_grid`（`8×16×16×12`），在 GPU 终结着色器中结合**追色强度**、**影调迁移**、**色彩迁移**与**肤色保护**四个滑杆实时混合。仅存在 Lab 统计或未部署 AI 模型时自动使用 Lab 分布迁移路径。

## AI 消除 (SAM 2 + LaMa + Depth)

[ai_remove/mod.rs](../../rust/pm-desktop/src/ai_remove/mod.rs) 与 [app/ai_remove.rs](../../rust/pm-desktop/src/app/ai_remove.rs) 在 `Activity::AiRemove` 下提供「去杂物 (`SubMode::Object`)」与「祛路人 (`SubMode::Passerby`)」双模式，对应运行时由 [pm-sdk/src/ai_remove.rs](../../rust/pm-sdk/src/ai_remove.rs) 按需懒加载四个 ONNX 模型：

- **SAM 2 Hiera-Tiny**（编码器 + 解码器）：负责点选/框选交互式分割与候选人精准抠像；
- **Big-LaMa 512**（`AiRemoveEngine::Deep`）：负责深度内容补全，同时支持切换轻量 `AiRemoveEngine::Fast` 引擎；
- **D-FINE-S**：与分析管线共享池化实例，执行多行人检测（最多 24 人）；
- **Depth Anything V2 Small**：提供景深主次评分以区分主体与背景路人；若景深权重缺失，[models.rs](../../rust/pm-desktop/src/models.rs) 会提示并自动降级为位置与尺寸评分。

AI 消除支持主体保护（`SubjectProtectMode::Subject` / `SubjectRelated`）、选区膨胀/羽化、选区撤销/重做、擦回画笔（`EraseBackStroke`）以及会话内最近一次可撤销结果的「重新处理」。结果仅合并写入 `tool_state["manualRepair"]`，不影响液化等其他工具状态。取消在途任务后按序恢复选区；退出、切换工具或切图由 [app/ai_remove/exit.rs](../../rust/pm-desktop/src/app/ai_remove/exit.rs) 统一管理固定底栏、`Esc`/`Enter` 语义与未提交选区二次确认。

## 操作闭环与手工工具接入

### 帧循环与提交规则

1. [app/ui.rs](../../rust/pm-desktop/src/app/ui.rs) 每帧优先处理文件事件、渲染回执、AI 选区重放与自动构图轮询，再响应快捷键与界面绘制；折叠属性栏后后台轮询仍继续。
2. 调参立即递增 `edit` 驱动预览，手势结束后经 `commit` 记录一条历史（`edit` 亦随预览失效递增，不等于历史步数）。手工工具按笔提交并在切换时自动收口，取消当次手工修改记为一次可撤销的恢复记录；[构图事务](../../rust/pm-desktop/src/app/framing.rs) 维护独立草稿撤销栈，确认时合并为一条照片历史。
3. 切图被拒绝时不自动排队；允许切换时先完成当前手势再重建 `PhotoSession`。预览回执按 `Target` 匹配，工具结果核对 `source`，颜色取样同时核对 `source` 与 `edit`；切图不触发磁盘保存，工程落盘与定时自动备份由 [app/files.rs](../../rust/pm-desktop/src/app/files.rs) 管理。

### 新增手工工具 (`tools.rs`)

1. 在 [tools.rs](../../rust/pm-desktop/src/tools.rs) 为 `Tool` 增加枚举值，并在 `register_tools!` 中按工具栏显示顺序注册图标、名称、面板绘制函数与 `needs_sync`（指示笔触提交后是否需从快照同步显示状态）。左上浮层自动遍历 `Tool::ALL`，[app/properties.rs](../../rust/pm-desktop/src/app/properties.rs) 自动展示对应属性区。
2. 在 `tools/panel/` 实现参数面板，在 [tools/canvas.rs](../../rust/pm-desktop/src/tools/canvas.rs) 处理画布手势并产出 `Action`；复用笔刷时核对 `radius`、`sample`、`finish` 与 `reset_interaction`。
3. 在 [tools/sdk.rs](../../rust/pm-desktop/src/tools/sdk.rs) 接入执行、快照持久化与恢复，确保撤销、重开 `.pmn` 与后台导出完全还原同一份 `tool_state`，并保留失败提示以防未提交笔触被切图覆盖。
4. 若新工具需要独立的确认/取消草稿与整幅预览，参考 [app/framing.rs](../../rust/pm-desktop/src/app/framing.rs) 扩展 `Activity` 生命周期；普通调色滑杆接入 `adjust/`，局部几何/范围选区接入 `masks/`，不额外引入全局状态。

## 性能边界

- `draw_canvas()` 在画布交互后、绘制前调用 `direct_preview()`。热路径禁止同步等待 GPU、复制整份工程历史或扫描全项目。
- 直方图通过 [display.rs](../../rust/pm-desktop/src/display.rs) 的计算着色器异步回读，交互拖动期间做节流与延迟调度，避免阻塞当前帧。
- 液化拖动期间在支持计算着色器的设备上启用 `LiveLiquify`（[display.rs](../../rust/pm-desktop/src/display.rs)），基于缓存的液化前底图实时计算位移；界面空闲 30 秒后由 [window.rs](../../rust/pm-desktop/src/window.rs) 触发 `trim_idle()` 回收重型模型与临时缓存。
- 修改评分、标记或 AI 选片状态必须经 `filmstrip/` 的视图失效入口同步图库与胶片条，避免每帧全量扫描。

功能验收步骤与 RAW 时序基准见 [原生桌面端功能验收与 RAW 时序基准方法](phase-one.md)。
