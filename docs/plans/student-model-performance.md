# 自训练三模型交互卡顿修复

原图按钮后续已单独修复为前端帧缓存即时切换，不再先请求after；真实IPC计数与慢效果测试见 [原图缓存记录](original-comparison-cache.md)。

日期：2026-11-30。SDK、原生桥接和Electron已构建并在当前桌面重新启动；原用户工程及43/57/37学生强度已恢复。训练权重和训练原件未改变。

后续更新：三模型已按用户要求改为祛斑→质感→中性灰串联，替代下面历史记录的并行差值组合。最后一级调强度仍复用端点，前级变化需重算下游；实际响应与白点对照见 [串联修复](student-model-cascade.md)。

## 根因

首次接入为保持预览/导出逐像素一致，所有学生请求都先导出完整原图，再用强制CPU四线程做带HALO的大量小块推理。UI即使只要1024预览，也承担全尺寸计算。用户的DSC08947.ARW为大图，旧Electron主进程曾持续CPU约318%、RSS约3GB。

另外：

- 原图对比和after共用cache槽，调色不同会反复驱逐端点。
- 直接序列化HashMap本地曲线导致同一实际配方可能出现不同缓存键。
- 高清region只用seq丢弃结果，仍会向NAPI串行Session锁积压计算。
- 旧调度在切图后可能留下新版pending或让旧settle参数进入新照片。

以上是接入实现和调度问题，不是需要重新训练。

## 修复

1. 正常交互使用固定长边最多1024的sRGB预览底图，直接跑模型一次。固定模型输入尺寸让draft960、settled2048以及滑杆更新共享同一端点；小于该尺寸的请求从缓存结果缩图，避免反复因视口改变重推理。
2. Preview、Full、Region和Comparison各自缓存；before不会驱逐after，高清ROI也不会驱逐预览。
3. 原尺寸导出仍沿用有上下文的分块；放大检查只处理含HALO160且按16倍网格对齐的可见ROI，region输出最多1536边。预览不再等待完整原图。
4. `StudentEndpointModel::new_research`保留CPU数值基线；SDK使用`new_accelerated`，优先CUDA，初始化失败明确回退CPU并记录原因。PM_AI_CPU仍可强制CPU。
5. CUDA配置限制arena、使用heuristic卷积选择、禁TF32，显式隔离全局EP。默认device0；已真实验证RTX5090与RTX3080。
6. 本地曲线用BTreeMap排序生成学生key与引擎曲线签名。
7. Electron启动预览、普通预览、对比和region共用调度器，最多1个正在执行＋1个最新pending，preview优先于region。切图清理pending/timer，请求按创建epoch检查，旧结果不覆盖新图。
8. 满强度端点、mask已经烘焙、clip后强度混合、三项并行差值组合、默认零值和工程字段保持。>32MiB每项差值仍用临时文件；预览通常只有几MiB。

## 实测

证据：`build/runtime/student-performance/`。

| 场景 | 结果 | 证据 |
|---|---|---|
| 相同2048×1740图片、三项89/57/100、1024预览，旧版CPU全图 | 38,576.53ms | `before-preview.json`、保存的`pixelmaster-before`二进制 |
| 相同输入/强度/输出尺寸，修复版GPU小预览首次请求 | 829.21ms，约46.5倍提速 | `after-preview.json` |
| 独立SDK三项首次预览 | 706.12ms | `preview-gpu/preview-performance.json` |
| 同SDK缓存后滑杆中位 | 19.69ms | 同上 |
| 8轮滑杆＋原图对比合计 | 402.86ms，仍只有最初3次模型预测 | 同上 |
| 256×272高清region含上下文 | 309.77ms；之后回预览6.45ms，无预览重推理 | 同上 |
| 用户当前DSC08947.ARW、43/57/37、实际Electron IPC | 6次wall9.2–10.4ms，内部render5.16–5.57ms；预览683×1024 | `actual-raw-ui.json` |

最后一项只改变请求中的临时参数做测量，随后回到原参数，不提交工程修改。原工程在旧实例停止前有备份`user-project-before-restart.json`，重开后再次验证三个强度未变。

GPU算子验证使用ORT实际profile，不把CPU静默回退算成功：每模型58个CUDA节点、19个CUDA卷积，另有辅助CPU节点。577×530实图：

- RTX5090三模型完整prepare暖中位9.38/8.63/8.50ms，相应CPU189.42/180.31/180.07ms；f32最大差≤2.69e-7，测试图U8最大差0。
- RTX3080三模型prepare约14ms，对CPU约13.6倍；测试图U8最大差0。
- `PM_AI_CPU=1`和隐藏GPU两种模式实际仅CPU节点，输出符合CPU基线，回退原因明确。
- 5090首个CUDA冷调用曾测到8.08s，隐藏GPU首次失败回退曾测到16.04s；暖调用指标不代表首次driver/session初始化。后续CLI0.83s也不代表所有冷缓存机器。

相关文件：`gpu0-577/results.json`、`gpu1-577/results.json`、`override-577/results.json`、`hidden-577/results.json`、`followup-summary.json`。GPU资源成本不为零；当前应用三模型及高清ROI可能占数GiB显存。

## 回归

- pm-ai库91通过、0失败、2忽略；学生CPU与实际GPU验证通过。
- SDK8项模块＋6项contracts通过（预览预算、比较槽隔离、HashMap顺序稳定、端点混合/磁盘缓存等）。
- 原真实学生回归在PM_AI_CPU=1下通过：577×529分块/整图、degree0/50/100、高清ROI与PNG导出、配方重放、曝光/旋转、缺模型和非线性零点连续。该小图低于1024，不据此宣称大图快速预览与全尺寸导出逐像素一致。
- 新release真实性能回归通过：大图预览限1024、连续JSON重新解析/本地曲线不失效、滑杆不重推理、before/region不驱逐预览、零值恢复。
- Electron typecheck和17项vitest通过，其中8项调度回归覆盖100次region合并、preview优先、跨照片、错误恢复及settle过期保护。
- 新NAPI与SDK release构建、Electron生产构建及`git diff --check`通过。

## 启动

项目根运行：

```bash
./scripts/start-student-electron.sh
```

启动器配置现有GPU ORT、CUDA/cuDNN动态库路径和相邻学生exports，不安装或下载任何依赖。显式环境配置优先；PM_AI_CPU=1可复验CPU。用户当前桌面已由该脚本启动修复版。

## 当前边界

大图快速预览按缩小图预测，原尺寸导出按原图预测，二者不再承诺逐像素相同。需要查看原始细节时使用放大高清区域；导出保留原尺寸。原尺寸分块与带对齐上下文的ROI保留同一网络数值处理方式。

本次解决交互性能，没有重新训练、重做全部500图质量评审或扩大多人/身体/商业资格。祛斑v6的非目标区微小改动仍保留原训练边界。
