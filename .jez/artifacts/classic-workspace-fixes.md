# Classic 工作区修复验收

依据 `classic-workspace-review.md` 的 14 项 findings。主会话直接实现，无 subagent；所有回归使用隔离 HOME，未写入用户真实工程。

## 修复对照

| # | 问题 | 修复 | 验证 |
|---|---|---|---|
| R01 | 复位后旧局部调整重新出现 | `merge_local_snapshot` 现在对归零记录删除 `lt*`/`hsl`/`curves` 字段，空槽整体移除；保留未知兼容字段 | 单测 `zeroed_local_records_do_not_resurrect_after_reload`（保存→重载全为 0，`vendorNote` 保留） |
| R02 | 图库沿用编辑器外壳 | `main.rs` 按工作区组合：`library_workspace`（工程侧栏+卡片）、`editor_workspace`（预览/工程/照片信息+画布+工具条+胶片带+参数）、`export_workspace`（目标工程列表+批次） | 截图 `01-library.png`、`19-export.png`；负向断言：图库/导出无胶片带、无图像工具条 |
| R03 | 隐藏画布仍可被操作 | 图像工具条、F6/F8/反斜线仅在编辑工作区存在/生效；F7 在图库切换工程侧栏 | `library-selection-does-not-edit`：图库内按 F8、`\`、点原“100%”位置后 render request 计数不变，无 `load source` |
| R04 | 导出批次与当前工程混淆 | `ExportState.batch{project,name,output_root}`；导出页有“待导出”卡（工程/数量/格式/真实输出目录）与独立“批次”记录；侧栏选目标不影响已完成批次 | `export-through-classic-layout`：目标切到 003 后批次仍显示 002 两项完成；编辑中的 060 未被改写 |
| R05 | 选择=进入编辑 | `GalleryPanel::select/load/open` 分离：卡片和侧栏单击=选择，双击/“打开”/底部“打开编辑”=进入修图；编辑页侧栏切工程原地加载不跳工作区；导出页侧栏只改批次目标 | `gallery-select-then-open`：单击高亮不加载，双击加载第 60 工程 |
| R06 | 导入目标不明确 | 图库底部按钮随选择变为“添加照片（到所选）/新建并导入”；拖入图库走 `import_dropped`（所选工程或新建）；编辑页导入/拖入只进当前工程且无工程时禁用；导入后打开首张新增照片 | 源码路径；文件选择器对话框不在自动化范围 |
| R07 | 蒙版叠加泄漏 | `set_mode/set_tool` 离开局部工具即清 `mask_overlay_enabled`；画布仅在局部工具下绘制叠加，并提供画布内“关闭”入口 | 单测 `mask_overlay_only_survives_inside_the_local_tool` |
| R08 | 面板状态跨页共享 | `editor_panels[3]` 只属于编辑工作区，`library_sidebar` 只属于图库；导出页固定布局 | `panel-collapse-keeps-parameters` 仍通过；图库 F7 独立 |
| R09 | 不存在的人物可选 | 人像“目标”改为按识别结果生成的选项行，保存值越界时给出提示；局部工具人物槽超过识别数则禁用并提示“调整不会生效” | 截图 `11-portrait.png`/`13-local.png`（单人：仅“所有人/人脸 1”，人物 2–4 灰显） |
| R10 | “原始分辨率/100%”失实 | 右下状态改为 `预览 2732×4096 · 原图 4688×7028`（帧≥原图才显示“原图分辨率”）；100% 按钮 tooltip 说明其为放大预览帧；适合/100% 有当前态高亮 | 真实桌面截图 |
| R12 | 队列全部“导出中” | `ExportJob.started`：等待/导出中/完成/失败四态，进度条按态着色；批次行显示 n/总 完成 | 截图 `20-export-done.png` |
| R13 | 错误不可见/工程消失 | `GalleryPanel::error()` 由工作区顶部条显示（图库与编辑页都显示）；load 失败、目标工程打不开、目录读取失败、导入无新增均给出信息 | 源码路径 |
| R14 | 回归缺负向断言 | `verify-classic-layout.py` 新增：图库/导出无编辑 chrome 像素断言、隐藏画布无渲染请求、选择≠打开、批次独立于编辑工程 | 1×/2× 13 项全过 |

R11（导航器无视区）未实现：改名为“预览”以免误导，视区/拖动导航留待后续。启动默认进入图库（无源时不再落在空编辑器）；命令行传源文件仍直接进入修图。

## 结果

- `cargo test --bin pixelmaster-gpui`：24 passed。
- `bash scripts/verify-ui-layout.sh`（1×，CUDA worker）：13/13。
- `PM_UI_SCALE=2 bash scripts/verify-ui-layout.sh`（默认包、无 override）：13/13。
- `bash scripts/verify-ui-load-retry.sh`：PASS。
- `git diff --check`：通过。包 SHA-256 见 `build/pixelmaster-gpui/pixelmaster-gpui`。
- 一次失败为并发实例造成 GPU 内存不足（worker load 超时），关闭旧实例后复现消失，非代码问题。

## 真实桌面

新版已启动并从图库打开 `未命名工程`，2732×4096 终帧、sidecars 上传成功：`build/runtime/classic-live-verified.png`。
工程文件哈希 `a7e758db…`，mtime 2026-09-08 21:40（本轮开始之前，用户自行操作所致）；本轮启动前后未变化。

## 未覆盖

文件选择器/拖放、多人物照片下的目标选择、键盘可达性仍需手工验证；导航器视区导航（R11）未实现。
