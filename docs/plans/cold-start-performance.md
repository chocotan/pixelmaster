# 冷启动与PTX编译实测

本轮先在冻结v38代码上隔离测量，再处理v41实际OpenCL首次probe问题。没有清空用户驱动缓存、降低预览尺寸或使用预热伪装冷启动。这里的冷是自有全新 `CUDA_CACHE_PATH`，不是OS启动或磁盘page-cache冷。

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

最终应用与冷目录回归结果以 `build/evidence/v41-export-platform/` 为准。冷CUDA本身仍无已发布加速，不能因有离线原型或OpenCL预算修复就将冷启动性能目标标成全部完成。
