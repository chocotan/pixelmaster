# 冷启动与PTX编译实测

前两节保留冻结v38的隔离实验与v41 OpenCL首次probe历史；v42已正式签发五模块CUDA原生加载，当前结果见末节及 `cuda-native-loading.md`。没有清空用户驱动缓存、降低预览尺寸或使用预热伪装冷启动。这里的冷是自有全新 `CUDA_CACHE_PATH`，不是OS启动或磁盘page-cache冷。

## CUDA瓶颈与离线代码实验

RTX4080SUPER、驱动615.71.09、同一2732×4096确定输入和非零覆盖图。冻结worker单独probe冷约1.07–1.09秒，同缓存新进程约142–144ms。完整source-cache探针包含源缓存创建及普通/Portraiture preview/export共12帧、回读和验证，冷约15.26秒、热约1.56秒；不能当作Qt单帧或完整RAW启动时间。

逐模块初始化证明，现有常驻worker每个模块仅首次初始化，同进程后续帧没有每帧重编。普通preview/export PTX不同，Portraiture两个大模块冷初始化各约5.7/6.1秒，热驱动缓存下小于5ms。仅改runtime惰性初始化会把工作移至首帧，未找到可安全发布且实际减少成本的小改。

进一步用两个独立Halide模块state加载同一份原PTX并实际运行原AOT内核：空私有缓存首个5805ms、第二个3.8ms；禁用驱动缓存时分别6027/5997ms。Halide按state缓存，第二次快来自驱动磁盘缓存，不足以推断统一调度必然减半。

本机CUDA13.4的ptxas/fatbinary离线实验包含sm86、sm89、sm120和原compute86 PTX fallback。通过公开Halide Module API替换新生成模块的设备缓冲可行，无SDK补丁或旧object改写。完整同输入探针及22项RGBA比较保持0byte差异：

| 实验方案 | 冷进程 | 热进程 |
| --- | ---: | ---: |
| 原PTX | 13.97s | 1.58s |
| 全模块离线fatbin | 1.84s | 1.83s |
| 仅两份Portraiture离线 | 3.37s | 1.66s |

全离线方案虽在禁PTX JIT时通过，普通export热帧却从155ms退化到228ms；只替换两份Portraiture约158ms。原始payload增加约7.1–8.5MB，fatbin格式及旧驱动兼容、sm86/sm120真实执行、HDR/tile/alpha和生产内存资格仍缺。默认ptxas资源配置还曾导致26×26 halo线程块启动资源不足，需实际launch约束校准，不能把输出tile尺寸当实际线程块。以上候选均未放入产品构建或运行时wrapper，也未放宽现有8MiB PTX/16MiB对象预算。证据在 `build/runtime/cold-start-performance/` 和 `build/runtime/cold-ptx-offline-experiment/`。

## OpenCL应用首次probe

v41无原生half目标已通过真实worker合同，但干净HOME下首次OpenCL设备编译实测8.125秒，热缓存新进程0.239秒。旧统一2秒probe会误判正常设备不可用。该问题通过有界冷启动预算处理：已知CPU/CUDA仍2秒，OpenCL和身份未知的显式override20秒；身份验证在完成后仍严格检查，不从文件名或提前输出放宽身份。pipe输出大小、非阻塞读取、进程组终止和回收保留。它提高首次编译的等待容忍度，不是编译速度优化。

后续真实效果还有单独编译阶段：标准preview冷6.707秒、非零Portraiture preview32.439秒、首tile准备35.066秒，均使用全新独立缓存。仅已认证OpenCL、canvas大于49×49且Portraiture非零的调整请求现在有120秒总预算，包含重试和replay；其他后端/普通操作维持原期限。预算传递依赖resolver认证的backend enum，不依赖文件名。没有维护首次模块状态表，因此此类OpenCL热请求挂起时也可能等待到120秒，这是明确的有界取舍。实际Qt冷目录重跑另以最终report认证。

上述OpenCL应用与冷目录回归结果以 `build/evidence/v41-export-platform/` 为准。v41没有发布CUDA离线加速；下面的v42是独立的新实现和资格，不能将历史失败原型当作已通过。

## v42五模块正式实现

最终模块为Portraiture preview、完整canvas prepare、prepared SDR/HDR、旧SDR export；原PTX仍在原AOT对象内，完整字节身份相符后才加载离线native。真实拒绝时恢复state并回退原PTX，系统zlib用于身份流式比对。51项来源、固定官方工具SHA、五份原PTX和实际payload/section、57成员sealed archive及原3GiB/8MiB/16MiB门禁均已执行；正式canonical14/14、CPU12/12、OpenCL13/13，三release worker实际probe、25套实际像素、18项Qt工作流、三后端真实RAW区域/归零/完整JPEG通过。新增Rust实际二进制probe回归覆盖静态归档弱引用的强制提取修复。最终五模块也已在5090执行prepared合同和完整新旧RGBA/HDR逐位对照。

4080的1023×769 SourceCache探针，私有空缓存首预览4728.29→16.25ms、全canvas准备加首SDR tile5730.66→19.20ms、prepare加首HDR tile4386.14→11.64ms。持续热调用在约2.6–3.05ms范围；热缓存新进程首初始化增加约5–10ms。数字不含RAW解码、AI、IPC/Qt或编码，也不是p95/p99。

真实4688×7028、35tile读回与原链逐byte一致；新CUDA首prepared SDR约194–201ms、HDR约261–293ms。相同机器旧SDR程序复测169.55ms，所以不能把这个包含首次模块初始化的结果描述为无回退。同一进程暖机后、每轮使prepare失效的完整导出也复现退化：SDR中位数122.602→150.740ms（+22.95%），HDR187.668→216.304ms（+15.26%），每版本/格式21轮、三次独立进程配对均一致，完整读回SHA不变。它不是仅初始化成本；v42CUDA包停止性能签发，按功能候选保留。官方Halide21驱动JIT默认64寄存器，offline命令遗漏对应限制，下一候选针对该具体差异验证。详细结果保存于 `build/evidence/v42-platform/raw-native/steady-final/`，不得只引用较快的小图掩盖大图退化。

单tile旧Portraiture HDR仍由原PTX加载，冷调用约5.66秒；它与准备失败后的HDR回退均保持原行为。原预算中五模块新增负载7,856,394B，已接近8MiB，未通过扩大限额加入第六模块。无物理旧驱动/sm86资格，实际拒绝恢复不等于旧硬件认证。完整行为、原型与正式实现的区别、依赖和测量入口见 `cuda-native-loading.md`。
