# CUDA原生模块加载与原PTX回退

本文保留v42加载实现与持续性能失败记录；v43默认64寄存器修复、逐内核实证和正式资格见 `v43-release.md`。v42候选保留全部原Halide AOT图、PTX、像素公式和launch调度，只在初始化选定CUDA模块时使用同一PTX的离线原生代码。正式构建/worker/Qt/包的功能资格已通过 `build/evidence/v42-platform/` 核验，完整RAW持续热性能另测发现退化，当前三后端包仅作功能候选保留；本文独立小图探针不能代替大图性能门禁。

## 最终模块集合

固定顺序是 `pixcake_preview`、`prepare_portraiture`、`prepared_export`、`prepared_hdr`、`pixcake_export`。它覆盖非零Portraiture预览、完整canvas准备、SDR/HDR分块合成及旧SDR导出。普通小模块继续由Halide加载原PTX。未改变renderer选择、参数ABI、AOT修订32或缓存失效规则。

单tile的旧Portraiture HDR入口仍是原PTX；准备失败或大于现有100MP准备限制时的对应HDR回退也保留原路径。当前五模块外再加旧HDR会超过原8MiB新增负载预算，没有提高预算。独立caller的旧whole-HDR冷调用仍约5.66秒，不能将本次优化描述为全部模块或全部HDR都没有JIT。待可证明的压缩节省允许时再扩展该模块。

`build-halide-cuda-native.py`使用SHA已钉住的官方ptxas/fatbinary，为sm86、sm89、sm120生成压缩native容器。每个缓存键包括完整原PTX的SHA、工具的SHA和版本、架构、最大线程尺寸16×16×1、所有显式编译/容器参数及末尾NUL规则。Halide导出的 `.device_code` 将最后NUL写成LF；构建器只还原该末字节，并核对完整原始输入。

## 加载、失败与错误处理

原始AOT PTX字符串继续直接存在于原对象内。新对象只追加压缩身份与native数据，使用固定符号 `.S .incbin` 嵌入，运行时不读取build目录。每次首次初始化候选模块前，用4KiB缓冲流式展开身份，memcmp核对每个PTX字节、完整长度、末尾NUL、zlib校验和及压缩输入恰好耗尽；未知或不匹配输入直接走原PTX。

native容器损坏、不包含当前设备架构、旧驱动拒绝或初始化失败时，恢复调用者原state，再调用原Halide初始化函数加载原PTX。Halide21在失败前会分配非空state ID，因此省略这一步会破坏后续缓存。实际坏fatbin和不兼容cubin的拒绝、state恢复、原内核执行和完整读回均有证据。没有物理旧驱动环境，不把拒绝恢复测试写成旧驱动物理认证。

仅当前线程尝试native初始化期间压制预期load错误，其他线程及普通错误仍发送给应用原handler。handler使用原子指针保存，后续setter更换返回上一个应用handler并继续转发。同步双线程/模块错误隔离、后续handler更换和再次真实拒绝恢复已测试。

最终链接必须同时使用两个 `--wrap` 和两个 `--undefined`，并链接系统 `libz.so.1`。Halide入口是弱引用；仅使用wrap时，静态归档成员不会被提取，真实Rust worker probe会调用空地址并SIGSEGV。这个失败已实际捕获，随后在CMake和Rust加入强制提取，新增 `cuda_binary_probe_links_and_initializes_the_wrapped_runtime` 执行真正worker二进制。签发前还需实际probe与像素验收；链接成功不是运行成功。

## 原资源上限

| 项目 | 五模块实测 | 原上限 |
| --- | ---: | ---: |
| 全部新增identity＋native负载 | 7,856,394 B | 8,388,608 B |
| 合并数据/table对象 | 7,859,248 B | 16,777,216 B |
| prepared SDR原PTX＋identity＋native | 3,690,180 B | 8,388,608 B |
| prepared HDR原PTX＋identity＋native | 3,836,826 B | 8,388,608 B |
| 最大其他选定模块合计 | 7,505,303 B | 8,388,608 B |

资源按原PTX、identity与native一起计入单模块上限，并额外限制聚合新增负载和合并对象，不按新文件名排除。所有cache中的cubin/native/source文件、当前输入、规范化报告及实际对象section均重新测量。canonical与Rust sealed-link还验证57成员精确集合、逐对象及报告SHA；原55成员archive单独钉住且未改像素对象。CPU/OpenCL发布清单明确 `cuda_native_enabled=false`、native报告和运行库为none；这些后端不链接CUDA桥。

最终五模块数据对象SHA为 `6f36af2ae53e5f2529a0bcedeed4ed7cee87678b5084e76fc340fe0edc5c05e3`，最终57成员archive SHA为 `a2ebb3c32222e740e74f5a5f35682e8c8e3f732a553e552ab36e0f5aadf2324e`。实际签发仍须严格重生成并与这些已测值相符，不能将预填expected本身当通过。

## 实际冷与热测量

以下是GPU1 RTX4080 SUPER、驱动615.71.09/CUDA13.4、1023×769实际SourceCache caller的共享机器单次观测。冷运行使用全新私有CUDA缓存；热缓存是新进程复用该私有缓存，持续热调用保持同一进程。没有清空用户缓存或使用预热隐藏首帧，也不将单次观测当p95/p99统计。

| 首次调用 | 原PTX冷缓存 | 五模块冷缓存 | 原PTX热缓存新进程 | 五模块热缓存新进程 |
| --- | ---: | ---: | ---: | ---: |
| Portraiture预览 | 4728.29 ms | 16.25 ms | 7.44 ms | 16.19 ms |
| 全图prepare＋首SDR tile | 5730.66 ms | 19.20 ms | 9.26 ms | 19.35 ms |
| 全图prepare＋首HDR tile | 4386.14 ms | 11.64 ms | 6.84 ms | 11.67 ms |

同进程持续热调用：预览2.60–2.63ms、prepare加首SDR tile2.66–2.71ms、prepare加首HDR tile2.95–3.05ms。热缓存新进程的首次native初始化分别增加约8.75、10.10、4.82ms；该成本明确保留。数值不含RAW解码、AI、Qt、IPC或JPEG编码；完整应用首帧另验收。

完整4688×7028/35tile在同进程暖机后、每轮失效prepare缓存仍复现持续退化：SDR122.602→150.740ms（+22.95%），HDR187.668→216.304ms（+15.26%），每版本每格式21轮、三个进程配对均一致。每次完整SHA和实际一次prepare/34次复用通过；这属于性能失败，不能用小图数据或初始化开销解释掉。官方Halide21的 `compile_kernel` 明确传 `CU_JIT_MAX_REGISTERS=64`，而当前offline ptxas只带maxntid，后续独立候选正验证这个具体差异。证据在 `raw-native/steady-final/`，未得出修复结论前不签发无退化。

五模块完整原SourceCache合同5,614,096B、分阶段caller54,942,060B的冷/热及坏native回退输出逐byte一致。新增prepared SDR/HDR在禁用PTX JIT且禁用cache时实际加载成功，同一原PTX负向控制失败，私有cache目录为空。两模块各15个generated-stub入口的实际线程尺寸全部受16×16×1覆盖；prepare92个入口和原HDR96个入口的独立trace另存。当前五模块整体只在4080完成上述测量；早期双模块方案另在5090验证，最终新worker需要自己的两卡产品像素核验，不能合并版本资格。

## 可复核入口与范围

- `build/runtime/cuda-native-v42/REPORT.md`：早期两个大模块、两卡初始化、完整RGBA和并发错误处理。
- `build/runtime/cuda-native-v42-prepared/FINAL-REPORT.md`、`FINAL-PASS.json`、`final5/`：最终五模块预算、实际SourceCache caller、禁JIT正负控、坏native回退和冷热读回。
- `build/evidence/v42-platform/cuda-final5-preflight-*.log`：最终主源码五模块及强制链接参数，14项CUDA CTest通过。
- `build/evidence/v42-platform/cuda-candidate-before-after-pixels.log`、`native-worker-probe-gdb.log`：未修复强制提取前的真实probe失败。
- `build/evidence/v42-platform/`：正式canonical、三worker、实际新旧RGBA/HDR、Qt/RAW与包验收继续写入；未执行或失败的项目不算PASS。

尚无物理sm86、旧驱动或AMD认证。48h持续worker资格单独运行，v41累计时间不转给v42。模型、密钥、原程序及原美颜输入恢复均未在此变更中启用。
