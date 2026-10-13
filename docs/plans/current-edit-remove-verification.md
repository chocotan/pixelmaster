# 当前 Edit、Remove 与 LaMa 验收记录

本记录只列实际执行的证据。全部生产功能已接通；最终提交、推送、release
打包与启动的交付证据在末尾记录。

当前编辑入口按用户要求收敛，HDR、用户预设、参数曲线、点颜色、AI 降噪等
新增入口已下架，校准一并移除。下表保留此前的底层验证历史，不能作为当前
UI 仍提供这些入口的证明。当前范围见 [编辑界面收敛与上游控件还原](edit-ui-upstream-reset.md)。

最新 v29 同时移植固定 LightCraft 内存预算及三秒空闲设备回收。实际 GPU
验收通过，主进程三次分析后为 655/655/677 MiB，CUDA worker 空闲为
572 MiB；推理瞬时峰值仍为 12929 MiB，不能宣称该预算是总显存硬上限。
详见 [GPU 模型会话与缓存生命周期](gpu-memory-lifetime.md)。

最新蒙版版本为 v30 / wire contract 8：已有列表及 AI/普通区域编辑的实际 GPU
验收 exit 0，范围、增减、复制/复制反转、反转、删除/Undo 通过。详见
[已有蒙版列表与区域编辑](mask-list-editing.md)。

## 已通过的生产验证

| 项目 | 执行路径与结果 | 证据日志 |
| --- | --- | --- |
| LaMa 真实模型与恢复 | 正式 CPU / CUDA worker → prepare → ONNX → postprocess → repair 发布；`.pmp`、照片切换、新 worker 重放和预览/导出一致；exit 0 | `build/runtime/lama-project-replay-check.log`；后台 `b730d53d2` |
| Remove 模式与诊断 | 正式 CPU product smoke：7 passed，exit 0；眼睛压暗/高光、灰尘/阈值、LaMa 默认 blemish=0 及混合修复像素验证 | 后台 `b294cd974` |
| Find Dust → Heal | 真实 worker 生成候选、源点评分并保存 donor；像素修复、幂等和删除恢复；1 passed，exit 0 | `build/runtime/dust-heal-replay.log` |
| Remove 事务/恢复 | 容量失败 ack 保留已接受文档；完整自动基础保留，覆盖手工 ROI 后删除可恢复；取消/替换 source 拒收 | 后台 `bf1cf66ca`，1 passed，exit 0 |
| 跨照片导出 | 导出 B 后恢复查看中的修复 A；再导出 B 内容/文件一致、source  bookkeeping 正确 | 后台 `b71704956`，1 passed，exit 0 |
| Crop / Remove 坐标 | 裁剪、旋转、翻转 source/output round-trip；右半图中心映射 source x=.75 | 后台 `b1a35634e`，1 passed，exit 0 |
| 实际 Remove UI | 独立 Xvfb 的当前 release：可视化阈值/关闭、Find Dust/persistence、Undo/Redo、红眼、宠物眼/高光、照片重放、真实 LaMa | 后台 `b2146a313` PASS；截图 `build/runtime/remove-ui-acceptance/` |
| 用户预设 | 实际 GPUI 面板编译；版本化保存/导入校验与目的照片状态保留；真实 CUDA AOT 参数和曲线应用后预览/导出一致 | 后台 `b294cd974`，3 passed，exit 0；交互保存/导入 UI 验收待完成 |
| 参数曲线/NR细项 | 四区、三分割点、默认 identity、主/RGB组合、compare bypass；五 NR 控件真实像素变化，颜色噪声降低，预览/导出一致 | 后台 `b84dceeff`，2 个定向测试各 1 passed，exit 0 |
| 参数曲线端点 | 与 AOT 复用的 Halide graph，1024 LUT 单调和 encoded 0/1 固定；不将 scene=1 当显示白 | 新 `pm_lightcraft_color_contract`，后台 `ba0b40b56` exit 0 |
| Bayer 原始入口 | 实际 Sony ARW 与独立 LibRaw active window 逐样本一致；CFA、黑电平/白电平、边界及 RAII | `build/runtime/bayer-acquisition-verification.log`，10 passed，exit 0 |
| RawNIND 模型 | 上游 LightCraft 固定归档/ONNX 大小和 SHA-256 校验；现有 ONNX executor 四 plane 输入、形状/有限值/百万倍 gain/重复性 | 后台 `b0b3438d0` 与 `bd15742b7` exit 0；这不表示 AOT 降噪生产接线完成 |
| 完整 engine lib/bin | 当前 main 58 passed / 1 ignored，tonecheck 22 passed；无失败 | 后台 `b38f0af99` exit 0；完整 integration tests 另跑 |
| HDR 生产像素 | 真实 CUDA 浮点输出大于 1 且遵守 headroom；SDR offsets 不进入 HDR；裁剪、EXR 逐值回读一致 | `bbae35558` exit 0，1 passed；EXR 单元测试 `b6fb43ff4` exit 0，2 passed |
| HDR 实际 UI/导出 | headroom/SDR 亮度保存、实际预览变化、三张原始分辨率 OpenEXR 导出 | `bf06aa329` PASS，exit 0；`build/runtime/hdr-ui-acceptance/` |
| 基础蒙版生产 | AOT 八槽 raster/overlay；局部曝光/Amount/组合/显隐/清空与导出一致，裁剪叠加映射 | `b3740f687` exit 0，1 passed；crop 后重验 `b700e8f83` |
| 基础蒙版 UI | 创建/命名/五组件/Subtract/Intersect/叠加/显隐/反转/Amount/复制/删除/UndoRedo 实际操作与工程保存 | `b32ed4836` PASS，exit 0；焦点和自然高度修复已复验；照片叠加恢复继续检查 |
| 最终完整回归 | engine 146 passed / 2 ignored；GPUI 78 passed / 2 ignored；零失败。硬件探测串行执行，保持生产 2 秒 deadline | `build/runtime/final-v28-engine-tests.log`、`final-v28-gpui-tests.log`，`bd0244364` exit 0 |
| 合并后的 RawNIND | 实际 ONNX 两项分片/取消/atomic/oriented-crop 回归通过；Sony 4688×7028 原图完整推理，裁剪 preview/export、`.pmp` 与新 worker 重建逐字节一致，预览平均值 63.170→63.281 | `b0490638b` 模型 2 passed；`b455b5d59` Sony 1 passed，exit 0 |
| AI Denoise 实际 UI | Sony 模型接受后 Amount=50；数量=100、Off 恢复原图、Undo、照片切换重建；工程参数与实际像素对照 | `b6288a2a0` PASS，exit 0；`build/runtime/denoise-ui-full-v28/` |
| Remove 最后编辑/删除 | 正式 CUDA release worker 的完整 UI 序列，包括选中不透明度、蒙版显示、删除、LaMa Undo 重算和清空恢复原图 | `b0902c1fe` PASS，exit 0；`build/runtime/remove-ui-release-v28/` |
| 最终 CPU 实测 | 正式 release CPU：11 项全部生产像素测试；真实 RawNIND 两项分片/模型回归 | `final-v28-cpu-pixels.log`、`final-v28-cpu-rawnind.log`，`b0e5235a2` exit 0 |
| 最新蒙版恢复 | 语义 AI overlay 不再覆盖 custom overlay；照片返回局部效果与叠加恢复一致，HDR UI 与 EXR 再验 | `b0b91d0d6` PASS，exit 0 |

## 后端门禁

Remove 当前图的正式 CUDA authority 在 bounded cgroup 中生成，generator/color
contracts 和 artifact/source pin 校验通过（`b5f858079` exit 0）。正式三后端
workers（`bfdcb01c1`）完成 build/authority/link/probe：CUDA、CPU runtime
available=true；OpenCL available=false。OpenCL 的 build/contracts 通过，
未进行设备效果实测。新的 Edit graph 尚待最终 CPU/OpenCL/CUDA artifact pin
刷新与完整正式 gate，不能复用 Remove 旧图的摘要冒充。

## 已修复的集成缺陷

- 查看器和蒙版布局的后续调整：按用户明确要求，最大缩放改为原图像素
  比例的 500%，不再以适合窗口倍率 8 倍作为上限。工具栏持续显示实际
  百分比，100% 按钮只在真实 100% 时高亮；倍率包含窗口 scale factor，
  视口变化后也遵守上限。浮动蒙版面板现在只包含统一列表、创建与选择，
  选中的 AI/普通蒙版配置及局部调整回右侧原面板，仅挂载一次；列表避开
  右侧工具栏和配置区。此前可编辑浮动面板的证据属于历史布局，不作为
  当前配置位置的依据。500% 数学边界、实际大图达到上限/缩小/100%/fit
  与普通画笔选择后的右侧配置及绘制有定向回归（`b5ada16a9` exit 0，
  截图 `build/runtime/zoom-mask-final-layout/`），查看器几何/缩放边界 3 项、
  普通蒙版管理 7 项测试通过。滚轮在大图达到 500% 后继续放大仍保持上限，
  缩小降至 380%；当前值直接可见，100% 与适合按钮分别复验。未重新跑
  全引擎或模型套件，因本次没有修改像素算法和协议。
  右侧 AI 配置独立复验 `b58d0d871` exit 0：实际 Sony 面部语义 3、叠加、
  曝光保存和完成帧像素变化、背景区域及共用列表创建/返回均通过正式 CPU
  Halide worker（`build/runtime/zoom-mask-docked-ai-cpu-final/`）。一次附加
  CUDA AI 曝光检查 `b3c09332c` 在 warmed preview 响应失败，未计为通过；
  500% 缩放/普通蒙版绘制的 CUDA UI 检查已通过，未改变生产响应期限。
  最终包在 `build/pixelmaster-gpui-zoom500-docked-masks`，构建
  `b996b4503` exit 0，使用原已验证三后端 worker。
- 后续蒙版交互整合：按用户要求将 AI 区域与画笔/渐变/范围蒙版合并为
  一个工具栏入口和一个可编辑弹出面板。弹框共有创建栏与已创建列表，
  选中后直接编辑区域、组件及局部调整，右侧只提供打开面板入口，避免
  同一编辑实体同时挂载造成焦点不稳定。复用原语义 bank、custom slot、
  生产 worker 与 `.pmp` 保存路径，不改模型或像素算法。按钮保留键盘
  焦点圈，浅色选中底/深色文字与亮色焦点圈分别约为 10.4:1 / 9.2:1。
  `scripts/verify-ui-unified-masks.py` 实际 Sony UI 验证弹框内 AI 面部
  曝光保存与像素变化、同栏创建画笔且保持弹框打开绘制、AI/普通蒙版同列表。
  打开面板时焦点进入其中，Tab/Shift+Tab 使用组件库焦点范围；聚焦前后
  对照检出 180 个新增的实际主题焦点色像素，截图清晰呈现金色边框
  （`b005ea9f5` exit 0；`build/runtime/unified-mask-focus-trap-verified/`）。
  相关状态 4 项、语义 2 项与普通蒙版管理 7 项测试通过。该改动合并用户
  暂停的另一个写者已有共享列表/控件事件，接线统一后再编译验收，没有
  以分开的两个工具栏入口作为交付。内部仍复用各自已验证的 AI/custom
  记录格式；这项 UI 整合不增加跨 AI/几何组件的像素组合协议。
- 后续入口回归修复：`669d1087` 将原 AI 蒙版按钮改接自定义蒙版，
  使 `LocalTone` 面板不可达。恢复 `tool-local` → AI 蒙版，另设独立
  `tool-custom-masks`；切回 AI 面板立即刷新其语义叠加，并拒收已经离开
  自定义工具后的异步 custom overlay。实际 Sony UI 验证所有人覆盖、
  原 AI bank 的曝光效果、背景覆盖及两个入口往返通过（`ba040d64f`
  exit 0；截图 `build/runtime/ai-mask-coverage-check/`）。此修复不改模型、
  分析算法、工程格式或像素引擎。此前面部窗口检查受 GPU 资源错误、
  背景模式下错误点击面部按钮、悬停污染基线，以及整个人/面部相同曝光
  的重叠归一化影响；这些失败均未作为通过证据。
  独立真实模型诊断确认面部皮肤、眉眼、嘴唇、牙齿、眼白和虹膜均非空；
  定向生产回归 `pm-ai/tests/ai_mask_semantics.rs` 使用实际 Sony RAW、原模型
  和正式 CPU Halide worker，面部曝光改变 2969 个像素且局限于面部范围，
  清零逐字节恢复原图（`b1b933bef` exit 0，1 passed；日志
  `build/runtime/ai-mask-face-production-regression.log`）。模型或分析数学未改。
  最终独立 UI 脚本 `scripts/verify-ui-ai-masks.py` 从无整个人曝光的基线
  选择面部语义 3，移出悬停区域再对照叠加，等待请求对应的完成帧，核对
  工程记录 3 和实际面部曝光；同时检查背景与自定义入口往返。正式 CUDA
  worker / 原模型 / 实际 Sony 照片通过，且没有 GPUI GPU 或 render error
  （`b699fbc31` exit 0；截图 `build/runtime/ai-face-independent-baseline/`）。
  这证明面部皮肤、人物/背景入口及局部效果可用，不声称逐项点击过全部
  17 类语义控件。插件 `pi-goal-x` 已按用户要求用 `pi remove npm:pi-goal-x`
  卸载，配置、npm 依赖及插件目录均已确认移除，历史证据保留。
- Edit 照片加载后的 10 个组/9 个开关数组越界；实际 UI 已复验。
- Remove 先提交 worker，接受后再写 History/工程；失败恢复已接受文档。
- Remove 坐标应用 CropFrame source/output 映射；标记计入画布内边距。
- 自动 repair 原始基础独立保存；累计手工 ROI 不会永久裁掉基础。
- 导出 capture 查看中的 Remove 文档，恢复后同步 last_loaded。
- Remove 控件可滚动；阈值/未选中的笔刷参数不会伪记一次图像编辑。
- HDR alpha 分支限制 RGB 索引至 0..2，修正 float 输出 GPU kernel trap；
  原生直接 HDR AOT/读回契约以及生产像素均通过。
- 基础蒙版输入回车释放焦点；保留未提交文字；管理区与局部调整共用滚动。
- 基础蒙版提交串行，History 使旧回调失效，响应保留最新有效选择。
- 导出查看恢复保存 global/local curve、基础蒙版与 Remove；跨照片重复
  导出完整快照回归 `bd60b54a6` exit 0。

## 尚待完成

最终交付：仅验证源码 commit/push/build/launch；正式三后端 worker 已构建，
CUDA/CPU 可运行，OpenCL 无设备。完整 v28 CUDA authority、CPU/OpenCL
portable artifact pins 均通过。正式 worker 构建 `bdc427be5` exit 0；
CPU `bd482809b`、OpenCL `bca928038`、CUDA `ba9a45699` exit 0。
release 包位于 `build/pixelmaster-gpui-v28`（`beb14a1fd` exit 0）。
模型、照片、测试截图和构建产物不提交。RawNIND 当前为 development_only，
正式权重发布按 manifest 独立审核。
