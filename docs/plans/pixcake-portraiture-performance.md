# Portraiture GPU 调度性能复核

本次只修改 `generator/tone_color.cpp` 的 GPU schedule；`graph/portraiture_cpu.h` 的固定点公式、五层结构、4096 预览尺寸、CPU schedule 和未启用Portraiture的变体均未修改。v32权威AOT和三后端worker已按既有门禁构建；旧v31 authority保持不变。

**功能归属纠正：** 后续原配置证据证明该CPU核心属于水润路径，此处仍测量旧中性灰参数绑定下的计算。以下逐字节一致性可用于保留调度优化，不能作为正确水润或中性灰功能接线的验收。

## 实测结论

RTX 5090、Halide 21、`host-cuda-cuda_capability_86`，2732×4096 输入和输出。直接调用生产 AOT，不含 RAW 解码、AI 推理、Qt 和 IPC。每组 5 次调用，首帧单列，以下为后 4 次中位数；第二轮重新启动相同基准程序复测。

| 样本 | v31 第一轮 | 优化第一轮 | v31 第二轮 | 优化第二轮 |
|---|---:|---:|---:|---:|
| 非均匀 RGB、面部覆盖 | 109.21 ms | 14.40 ms | 111.65 ms | 14.61 ms |
| 非零五官保护／身体／眼周图、多个美颜参数 | 109.83 ms | 14.45 ms | 111.48 ms | 14.53 ms |
| 127×95 奇数尺寸 | 0.969 ms | 0.293 ms | — | — |

全尺寸稳态改善约 **7.6 倍**。原记录的约 5.8 秒／帧包含不同的运行条件，不能作为本表的对照。优化 AOT 首次遇到未缓存 PTX 的驱动编译仍耗时约 4.3 秒；这次没有解决驱动冷编译或应用端总延迟。

## 根因与最小修复

原 schedule 在最终 frame kernel 内反复计算五官保护的邻域和皮肤覆盖。CUDA PTX 的该 kernel 含 **10,228 字节／线程的 local depot**；同步计时的最终 kernel 约 100 ms，五层整数金字塔不是主要热点。

把 `feature_protection`、`skin_coverage` 和 `pixcake_linear` 作为 root/global 的 16×16 GPU 阶段，复用覆盖图与转换后的 RGB。只物化前两张图的中间实验虽然已加速，但最终 kernel 有 25 个 buffer 参数，超过原预算，已舍弃；加入 RGB 边界后最大降为 18。

| 观测量 | v31 | 最终方案 |
|---|---:|---:|
| 实际 launch 数 | 103 | 108 |
| 最终 frame kernel | 约 100 ms | 约 3.5 ms |
| PTX 最大 local depot | 10,228 bytes | 28 bytes |
| 单 kernel 最大 buffer 参数数 | 24 | 18 |
| 实测最大 block threads | 256 | 256 |
| 实测 shared memory | 0 | 0 |

没有使用 GPUShared，没有扩大 block、内存或 buffer 数量预算；launch 数增加由复用阶段产生。

## 像素与参数证据

两个全尺寸样本均比较完整 44,761,088 字节 RGBA，修改前后逐字节一致；奇数尺寸也一致。

| 样本 | 输出 SHA-256（前后相同） |
|---|---|
| 普通全尺寸 | `47ccb40997cd739748177311d7f02f37a5d11d73e899ff7a1979934fb70dfd33` |
| 非零保护全尺寸 | `8fa3288007bfb2f1eb13805aa9d713e9ee67dbc4c16161486700d1632618dcc7` |
| 127×95 | `852717a1417eb65a3184924d43b78c607229b72c897dfe125d3679920dc4c6dc` |

复测时程序实际打印的输入 FNV-1a64：

- 两组 RGB 输入相同：`aca204d7e86c73be`。
- 普通参数：`7a7bf3fd757ed9f1`；普通面部图：`30e1b378dabf63da`。
- 非零保护参数：`f89640184cecf695`；非零保护面部图：`f5b0a7292d884c3a`。

重新编译并运行 `pm_portraiture_cpu_contract`，固定点标量参考、奇数边界、五层运行和零覆盖检查通过。127×95、128×96 的真实 CUDA preview／whole export／37×31 非对称分块 export 逐像素相同，覆盖非零保护与美颜参数。

## 复现与证据目录

独立候选目录：`build/portable-pixcake-perf-split/cmake`。详细文件在 `build/portable-pixcake-perf-profile/`：

- `benchmark.cpp`：直接调用 AOT 的确定性测试图、参数、输入／输出校验和；定义 `PM_SCHEDULE_CONTRACT` 时附加真实 export／tile 断言。
- `before*.log`、`after*.log`、`results.json`：两轮逐帧耗时和输入／输出校验和。
- `kernels-before.csv`、`kernels-after.csv`：对 `halide_cuda_run` 使用链接器 wrap，并以 Halide 自己的 `halide_cuda_device_sync` 同步得到每次 launch 耗时。基准普通帧不做逐 kernel 同步，计时包含最终 readback。
- `before*.rgba`、`after*.rgba`：完整回读像素。
- `contract-odd.log`、`contract-stress.log`、`rebuilt-cpu-contract.log`：合同结果。
- `fingerprints.json`：源码、权威 AOT、候选 AOT 的摘要。

```sh
cmake -S src-tauri/pm-halide-worker/halide \
  -B build/portable-pixcake-perf-split/cmake -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPM_HALIDE_BACKEND=cuda \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/portable-pixcake-perf-split/cmake \
  --target pm_u5_render_pixcake_preview pm_u5_render_pixcake_export \
  pm_u5_render_pixcake_hdr pm_portraiture_cpu_contract -j1
build/portable-pixcake-perf-split/cmake/pm_portraiture_cpu_contract
```

编译基准时，使用对应目录的 header、`libpm_u5_render_pixcake_preview.a` 和 `libpm_runtime.a`，添加 `-Wl,--wrap=halide_cuda_run -ldl -lpthread`。开启分块断言时同时链接 export AOT。`PM_PROFILE=1` 开启首帧的逐 kernel 同步；`PM_STRESS=1` 使用非零保护样本。

## v32 发布与真实 Qt 测量

`build/authorities/halide-u1-v32` canonical合同6/6通过；`build/backend-workers-v32` CUDA/CPU各8/8旧绑定像素合同通过（包含preview/whole export/tile）。生成资源预算不变，最大108launch、256线程、0shared、18buffer；canonical archive与sealed CUDA worker一致。OpenCL只构建/来源验证，当前runtime不可用。完整报告：`build/evidence/v32-source-release/report.json`；461份受保护v31文件和原用户进程均未改变。

同一Qt窗口代码、真实`DSC08947.ARW`、相同模型集合及实际皮肤保护图，预览最大边4096；每个进程先加载RAW/AI和预热两次，再测五次滑杆变化：

| 指标中位数 | v31 | v32 |
|---|---:|---:|
| 首张变化帧（实际 `frameReady`） | 152ms | 52ms |
| 该帧GPU耗时 | 127.712ms | 27.532ms |
| 包含直方图与稳定等待的 `waitForReady` | 499ms | 499ms |

探针直接链接真实Qt应用对象，数据为 `build/runtime/qt-interactive-{before-v31,after-v32}.json`，源码 `qt-interactive-performance.cpp`。这些结果仍测量既有旧功能绑定，不表示正确原版中性灰/水润功能已经完成。

整进程另测三次：相同RAW、缓存AI、`--portrait 0 50 --zoom 6 --grab`，包含解码、侧输入、截图与退出。v31中位数6.426秒，v32中位数6.424秒，**没有显著整体启动改善**；不将核心7.6倍加速扩大到应用整体。结果在 `build/runtime/qt-render-end-to-end/{before-v31,after-v32}/result.json`。

## 仍有边界

- OpenCL真机未执行，运行时不可用。v32已签发并通过Qt CUDA/CPU集成测试；原用户运行中的旧Qt进程保持原样，最终分发包独立冻结。
- 没有修改 tile 之间的 worker 缓存契约，分块导出仍可能每块重建全画布金字塔。此项不能凭本次 schedule 改动宣称已经解决。
- 不包含原程序 Windows 动态差分，也不改变完整美颜移植尚有的模型／拓扑契约缺口。
