# GPU 模型会话生命周期

用户报告显存占用过高后，现场 `nvidia-smi` 测得：旧 PixelMaster 主进程
`17888 MiB`，对应 CUDA worker `2512 MiB`；仅打开一张 Sony RAW 的本轮 UI
测试主进程为 `8309 MiB`，即使该测试使用 CPU Halide worker。结束测试窗口后
它的显存释放，用户窗口保留。

主要确认的长期占用机制在 `gpui/src/bridge.rs::analysis_loop`：原先在接收
请求循环外构造并保留 `NativePhotoAnalyzer`。该对象持有 SCRFD、姿态、人体
分割、面部分割、关键点和三个修图模型的 ONNX 会话。CUDA arena 和模型权重
随会话在分析线程空闲时继续驻留。CPU Halide worker 不改变 AI 执行提供器。

现在分析请求内创建 analyzer，退出请求时释放所有会话，包括错误和旧 epoch
结果路径。分析过程中也按阶段释放已无后续用途的模型：检测后释放 SCRFD，
关联后释放姿态，得到人物实例后释放人体分割，合成面部语义后释放面部分割，
生成修图 patch 后释放修图模型，生成关键点后释放关键点模型。

按用户进一步明确要求，预算计算与回收间隔直接移植固定上游代码，放在
`pm-render-contract/src/memory.rs`，由 GPUI、解码和 worker 共享：

- 默认 RAM/4，256 MiB..1.5 GiB；保留 `LIGHTCRAFT_MEMORY_MB`，另支持
  `PIXELMASTER_MEMORY_MB`（至少 64 MiB）。
- 缓存预算/2，解码工作预算/4，GPU 空闲池预算/8，显示 stage 预算/4。
- 渲染缩略图 LRU 为 `min(128 MiB, cache_share/4)`；后台解码等待工作门控，
  前台解码使用上游 urgent 计数语义。
- 显示缓存采用上游 `stage_trim_order` 对当前 view 的规则：Main 保留，超过
  stage 预算四倍时按 RegionBefore → Before → Region 顺序淘汰。PixelMaster
  没有上游 Hover/Second stage，因此不引入这类缓存。原生 RAW 尺寸需解码才能
  得知，解码门控保守预留整个解码份额，避免仅凭压缩文件大小低估工作集。
- worker 没有待处理请求满三秒后只回收一次，下次请求重新计时。它先将设备
  最新数据读回保留的 CPU 缓冲，再释放设备分配；相同 source/AI revision、
  sidecar、曲线和编辑状态继续保留，下一次渲染重新上传。

Halide 的未使用设备池采用即时释放（0 字节，始终不超过上游预算/8），未
引入第二套 GPU 分配器。三秒回收还覆盖当前 source/sidecar 的设备副本，对应
上游 `trim_pool(0)` 同时清空 shared-source 的行为。GPU context、当前显示
纹理和正在执行的推理/渲染工作集不属于这个空闲池，预算不是应用总显存硬限制。

保留的 `PhotoAnalysis` 是已完成的 CPU 元数据和蒙版/修图结果，后续编辑不必
重新分析。照片切换的新分析会重新加载模型，代价是每次分析的模型加载时间；
不会通过改为 CPU 推理或禁用语义功能来降低显存。GPUI 替换图像时已有显式
`drop_image`，WGPU atlas 在最后引用删除时释放纹理；本次没有改动该依赖。

上游固定提交 `b70ae1741e8236757377ca85eecaafb8788a82ab` 的区别：

- LightCraft GPU 空闲 buffer pool 预算为 engine 内存预算的 1/8，默认上限
  `192 MiB`，3 秒无待处理渲染即回收空闲 pool。
- LightCraft 普通整图预览上限为 2560，原生细节走可见区域；PixelMaster
  保留现有 4096 清晰预览和可见区域细节，不在本次显存修复中降低画质。
- LightCraft Linux SAM 默认使用 CPU，模型类型和执行路径也不同。因此这次
  对照借鉴资源生命周期，不能把它的单一 pool 预算当作应用总显存上限。

定向验收入口：`scripts/verify-ui-edit-memory.py`。它使用真实 Sony RAW、GPU
AI 和正式 worker，记录推理期间峰值、分析后空闲显存，再换照片并返回检查
驻留不增长，同时验证混色器色条、色轮实际像素及复位、裁剪提交/旋转。
采样只统计该测试主进程，不关闭其他 GPU 进程。结果见运行生成的
`build/runtime/lightcraft-memory-ui-v29-accepted/memory-report.json`；在文件实际生成并通过前，
不能将机制修正报告为显存下降实测通过。

首轮候选版本（仅会话生命周期修复）的采样显示主进程从分析峰值
`9347 MiB` 回落至 `655 MiB`（compute-apps 口径）；该轮因截图在最新帧显示
前读取了旧帧而在色轮像素断言处失败，未计为联合验收通过。最终回归改为核对
画布显示帧并采集包含 graphics context 的进程表，同时记录 worker 的占用。

已执行的定向检查：

- 上游预算工作门控与缩略图 LRU：1 + 4 项通过。
- 真实 CUDA AOT：两次释放设备缓存后，非零 custom mask 调整、预览、AI 输入
  帧、导出和统计逐字节保持一致，1 项通过。
- worker 三秒空闲只回收一次、请求后重新计时及错误传播：2 项通过。
- 真实模型面部语义仍非空，2968 个像素发生限定区域变化，清零后 exact 恢复。
- 正式 v29 CUDA/CPU workers 构建、来源固定与运行 probe 通过；OpenCL 构建与
  来源固定通过，但运行设备不可用。

日志分别位于 `build/runtime/lightcraft-memory-policy-tests.log`、
`lightcraft-memory-thumbnail-tests.log`、`lightcraft-native-idle-cuda-tests.log`、
`lightcraft-service-idle-tests.log`、`memory-ai-mask-regression.log` 以及
`lightcraft-memory-workers-v29.log`。此前中间失败分别为旧开发 manifest
未同步、旧 smoke fixture 缺 metadata 字段、合成 FaceMask 未按 RGBA 四通道
构造，均已修正；未把这些失败计为成功。

最终正式包实际 GPU 联合验收 exit 0，日志
`build/runtime/lightcraft-memory-ui-accepted.log`：

| 测量 | MiB |
| --- | ---: |
| 第一张照片分析完成后的主进程 | 655 |
| 第二张照片分析完成后的主进程 | 655 |
| 返回第一张照片后的主进程 | 677 |
| 第一张照片完成帧后三秒回收的 CUDA worker | 572 |
| 本轮 worker 工作峰值 | 1564 |
| 本轮主进程推理瞬时峰值（含显示 context） | 12929 |

最终空闲主进程与回收后的 worker 合计约 1.2 GiB。主进程推理瞬时峰值约
12.6 GiB，仍属于正在执行的模型/工作空间，本次预算没有变成推理总显存硬
上限；不能据此承诺始终低于 1.5 GiB。实际像素验证：中间调色轮改变照片
区域平均通道值 `9.0042`，双击复位 exact 恢复；裁剪比例 Enter 保存、框外
旋转以及 Esc 保留操作通过；GPU 分析完成切换/返回两张照片通过。

先前联合检查的两项时序问题已独立修正：分析发布复用 request id，须等待
发布后的完成显示帧；重新进入裁剪须等待完整原图显示，才确定框外拖动。
worker 诊断输出只在验收环境中开启，不影响生产响应期限。
