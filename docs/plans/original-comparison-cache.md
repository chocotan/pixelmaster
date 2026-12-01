# 原图/分屏即时切换修复

日期：2026-12-01。状态：前端构建、真实RAW隔离IPC统计及当前桌面验证完成。没有修改模型、权重或用户工程参数。

## 根因

旧TopBar原图/分屏回调及反斜杠快捷键都调用`scheduleRender`。该通用流程先请求`neutralCompare=false`的after（可能重新运行学生模型或等待高清任务），随后才请求`neutralCompare=true`的before。前端没有独立原图帧预取/命中路径，虽然SDK有Comparison槽，点击仍会进入效果渲染队列。

## 改动

- 新`electron/src/state/comparisonFrame.ts`：一张当前原图帧及同key请求去重，旧回包/旧失败不能覆盖新key，clear后旧请求不能重新发布。
- `App.tsx`：native照片与DCP恢复就绪后预取一次原图；缓存key包含photoEpoch、crop（rect/quarterTurns/straighten/flip/aspect）、recipe rotate/zoom、DCP path及amount、固定2048预览上限。普通影调、模型强度、曲线、视口zoom/pan和compareMode不改变原图key。
- 原图/分屏按钮和反斜杠快捷键只切换显示；命中时不请求原图、不请求效果、不排队等待正在进行的效果任务。未命中仅补原图，且不会为此先跑after。
- 查看原图时，后续参数修改只更新需要的原图；效果标记为待更新，返回效果/分屏后按最新参数再生成。已在执行的after可完成，但不得改变compareMode或覆盖原图显示。
- 原图切换保留已完成的高清region，返回效果不主动触发相同region计算。
- 固定before缓存与draft after尺寸可能不同，Canvas软件2D分屏改为按归一化位置缩放原图左侧，与WebGL的UV语义一致。
- 批导期间native源图就绪标志关闭，防止批导临时换图写入当前原图缓存；恢复源图/DCP后再允许预取。
- 不改变SDK对“原图”的既有定义：保留crop/rotate/zoom及所选DCP的中性调整结果，不是直接显示未显影RAW数据。RAW仍需打开时显影一次，但无需每次点击重算。

## 验证

`build/runtime/comparison-cache/`保存本机证据（不提交）。

1. 类型检查、24项vitest、production build和diffcheck通过；新增7项缓存测试覆盖依赖key、强度不失效、慢效果时同步peek、同key去重、反序回包、切图clear和失败重试。
2. 隔离HOME工程使用真实`DSC08947.ARW`、三个学生强度100。专用测试main包裹真实IPC handler计数，测试preload与产品preload独立，没有把审计API加到产品中。
3. 打开照片顺序为原图请求1次→after请求1次。连续6轮原图/效果切换、分屏开关和反斜杠开关后，preview请求数仍为2，neutral仍为1，after仍为1；region请求数无增长。原图与效果画布签名不同，回效果正确恢复。
4. 两次requestAnimationFrame并读取画布后的切换测量约30–48ms；包含测试绘制等待和画布序列化，非纯setter耗时。
5. 将一个实际UI效果请求人为挂起，点击原图约52ms显示，效果仍处于holding状态，新增原图/效果请求均为0；放开旧效果回包后仍保持原图显示。见`slow-effect-audit.json`。
6. 隔离环境实际使用Canvas2D回退，分屏在该路径也产生正确不同画布签名，没有只验证WebGL。
7. 修复版桌面实际点击原图约90ms（同样含双RAF与画布读取），切回效果恢复相同画布；原用户工程photos/params与重启前副本一致。见`desktop-toggle.json`。桌面PID/端口记录`desktop-process.json`，保持运行。

测试启动器最初错误require绝对路径electron包，修正为内置模块后运行；该失败不计为通过。隔离测试结束工具报告进程组清理失败，但随后/proc进程核对已无该测试profile/audit-main进程，用户桌面实例保留。

## 当前边界

首次打开照片或crop/DCP等依赖变化后仍需生成新原图帧；热缓存按钮切换不做像素计算。原图比较使用预览缓存，不在点击时额外跑原尺寸高清区域。跨照片/裁剪/DCP陈旧回包通过key和nativeReadyEpoch保护；本轮没有真实导入新DCP或跑批导全流程，相关边界由源码与缓存合同测试覆盖。
