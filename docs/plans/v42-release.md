# v42 CUDA冷加载与SSE4.1发布记录

v42功能及安装包验收通过。新版本包含五模块CUDA原生加载、失败回退完整原PTX，以及明确SSE4.1 CPU后端；所有产品像素仍由同一Halide21 AOT图产生。CPU/OpenCL/CUDA release worker和Qt/RAW结果均已核对实际执行字节。完整RAW持续热导出已复现SDR约23%/HDR约15%退化，因此三后端CUDA包仅作功能候选保留、性能签发暂停；Debian13 CPU目标包不受这个CUDA问题影响。真实48小时长期验收仍在进行；不能据此标记用户全部原版美颜功能完成。

## 可运行交付

| 用途 | 文件 | SHA-256 |
| --- | --- | --- |
| 当前Linux主机三后端运行包 | `build/pixelmaster-qt-release-cold-cpu-v42-final/pixelmaster-qt-linux-x86_64.tar.gz` | `975bb954f5641678d9415e893e278fb48c6f0ebf59014abb19f5f7eb47ba35bc` |
| 当前主机local deb，未认证Debian安装 | 同目录 `pixelmaster_0.1.0_amd64.deb` | `958059615c53ca55cc512fcf335e8af41f2ca0a94e0581df146beb4608de356b` |
| Debian13原生CPU目标应用 | `build/debian-native/v42-trixie-final/release/pixelmaster_0.1.0_amd64.deb` | `427372e827c529835de6b7ec7ed71ab3a77ce9ed7e30dcd4721d8b97aeeb50c2` |
| Debian13原生CPU运行包 | 同目录 `pixelmaster-qt-linux-x86_64.tar.gz` | `d5d472b5337d0d8f781de069ee550514806dd48ce0e0fc2c72401aabde0eb51e` |
| Debian13真实解码依赖 | 同目录 `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |

Linux包解压后运行：

```sh
PM_MODELS=/absolute/path/to/models ./pixelmaster-qt/bin/pixelmaster-qt /path/to/photo
```

Qt/LibRaw/系统运行库需求见包内 `NATIVE-DEPENDENCIES.txt`；该主机包仍有宿主GLIBC等ABI要求。local deb明确 `LOCAL_NOT_DEBIAN_QUALIFIED`，不能在Debian13上用降低Depends的办法替代真正目标包。CUDA新增真实 `libz.so.1` 依赖，ELF、宿主库SHA和zlib包版本已留证。

Debian13使用同目录两个实际deb按顺序安装：

```sh
sudo apt-get install ./libraw25_0.22.2-1pm1_amd64.deb
sudo apt-get install ./pixelmaster_0.1.0_amd64.deb
sudo apt-get check
PM_MODELS=/absolute/path/to/models pixelmaster-qt /path/to/photo
```

模型保持外置；没有打包原程序、私有模型、密钥或build分析资源。原v41及更早版本没有被替换，62项旧发布身份文件重算保持一致。

## 实现与兼容边界

CUDA固定选择preview、完整canvas prepare、prepared SDR、prepared HDR、旧SDR export五模块，使用同份原PTX离线生成sm86/89/120代码。完整字节身份一致才使用native，加载拒绝恢复state再加载原PTX。运行时不读build路径，不新增像素实现/渲染器/用户配置或预热。单tile旧Portraiture HDR仍走原PTX，独立caller冷调用约5.66秒；不能称所有模块零JIT。

静态归档原先只有wrap会因Halide弱引用未提取桥而导致真实worker探针SIGSEGV。v42在CMake和Rust同时强制提取两个wrapper，并增加实际二进制probe回归。正式release probe与新增回归均已通过。其他线程普通错误、后续handler更换、真实坏容器/不兼容架构拒绝及同state位置回退均有实际测试。

新增native负载7,856,394B，合并对象7,859,248B，原8MiB/16MiB预算保持；51项精确来源、工具SHA、五份PTX、cubin/native与对象section、57成员sealed归档都通过正式门禁。实际canonical cgroup峰值2.8GiB、swap0、串行生成12分30.621秒。canonical与worker使用同一archive和确定性manifest，来源树按固定Halide21 commit核验。参数16、render17、AOT32保持原版本。

CPU目标为 `x86-64-linux-sse41`，不再按构建主机启用AVX/F16C/FMA。无AVX的QEMU Penryn/Nehalem各176份source/普通render/prepare/tile/HDR输出与新基线逐byte相等，四个公开模型在Penryn上实际CPU推理完成；模型浮点输出与原生有已量化差异，默认Sapiens2/SegNeXt22和其余模型未认证。与旧host代码相比，SDR最大1byte、HDR最大7.7486e-7；同宿主小图合同耗时增加约33%–37%。真实完整CPU RAW SDR prepared导出约10.619秒，Debian Qt全流程约66.73秒；两者工作量不同，不能直接比较。

## 实际验证

| 验证层 | 结果 |
| --- | --- |
| 当前源Halide合同 | CPU12/12、OpenCL13/13、CUDA14/14、正式canonical14/14 |
| 实际release worker像素套件 | CPU8、OpenCL8、CUDA9；明确无SKIP |
| CUDA新增新旧对照 | 非恒定alpha、Gamma/Linear源、HDR浮点位、有效warp/repair、旋转/翻转、奇数tile、归零完整回读一致 |
| CUDA两卡最终五模块 | 4080完整产品套件；5090实际probe、prepared SDR/HDR合同与完整新旧RGBA/HDR对照通过 |
| Qt工作流 | 三后端各6/6：边界、裁剪、预设、批导、编辑、人像蒙版 |
| Qt真实RAW | 三后端4096预览11效果区域外变化0、每项归零精确、alpha保留、完整4688×7028 JPEG并记录prepare cache成功 |
| 全图原生RAW | 4688×7028、35tile SDR/HDR完整读回逐byte相等；不是只检查像素变了 |
| Rust | 引擎80通过/2原有忽略、tonecheck23通过、实际worker probe新增回归1通过 |
| Linux交付 | staging、真实tar解包、真实deb解包均运行Qt96×64 JPEG/PNG、相对库/ORT与sealed worker SHA；错误PNG扩展名均exit3且无文件 |
| Debian13 | 干净apt安装/依赖检查、已安装Qt像素/RAW4688×7028及单次prepare、AOT32接受/31拒绝 |
| 安装后的旧ISA模拟 | QEMU Penryn直接执行Debian新worker probe与真实source RPC，RGBA8与native一致 |
| 独立只读审阅 | CUDA state/错误转发、来源/负载/成员/launch上限、CPU目标范围内无已证P1/P2 |

物理旧CPU、物理sm86、旧GPU驱动和AMD真机没有可用资格，不将模拟或真实拒绝恢复外推成这些硬件通过。5090功能测试与长期任务共享设备，未给它签发本轮独立性能承诺。

## 冷热数据

4080的1023×769实际SourceCache单次测量，空私有缓存首预览4728.29→16.25ms、prepare加首SDR tile5730.66→19.20ms、prepare加首HDR tile4386.14→11.64ms。持续小图热调用约2.6–3.05ms；热缓存新进程首次初始化增加约5–10ms。这些不含RAW解码、AI、Qt、IPC或编码，也不是统计p95/p99。

完整RAW首prepared SDR约194–201ms，同机旧可执行文件169.55ms，不能隐去该初始化成本或声称大图所有指标无回退。同进程暖机后、每轮强制准备缓存失效的持续热导出在每版本三个独立进程、每格式21轮中复现：SDR122.602→150.740ms（+22.95%），HDR187.668→216.304ms（+15.26%）；三组相邻配对均复现。每轮实际一次prepare加34次复用，完整读回SHA始终相同。证据在 `build/evidence/v42-platform/raw-native/steady-final/steady-report.json`。官方Halide21 runtime的驱动JIT明确默认max registers64，而当前offline ptxas只限制线程维度，未带64上限；下一独立候选正在测这个具体差异，未完成前不声称修复。全部历史测量和旧包保持，包目录增加 `PERFORMANCE-NOT-QUALIFIED.txt`。

## 真实48小时与剩余功能

v41任务 `b3355c855581c43d284d3e57f028fd615` 和最终v42任务 `bd07e8258b8a74f3baf28ec226f2d2a10` 分别执行真实连续48小时，路径在 `build/evidence/soak-v41/elapsed48h-v41-01/`、`elapsed48h-v42-01/`。v41时间不累计给v42。固定worker、内嵌AOT清单、实际测试器SHA；每轮检查全回读、同一PID、资源，空闲恢复后重验，每小时独立fresh oracle。尚未elapsed172800秒，不标PASS。工具会话关闭/重载会停止任务，遗留running报告不能算完成，详见 `long-session-soak.md`。

完整原美颜仍未完成。原亮眼grid/ROI/extra资源及完整host输入缺口仍保留；194点、SkinUnify/SkinDB、backend layout与生产parsing后续恢复因此前自动安全审查拒绝保持停止，其余原美颜族没有以近似算法冒充移植完成。

## 源码与证据

统一聚合：`build/evidence/v42-platform/report.json`。Linux包：`build/evidence/v42-linux-package/newreport.json`。Debian：`build/evidence/debian-qualification/v42-final/qualification-summary.json`。构建时源码为HEAD210fc166加准确diff与新增文件，报告没有伪称纯提交构建；最终提交后另按包记录的465项Qt/Rust及全部56冻结输入逐文件对照，写入聚合报告的source commit。Debian快照的后续文档差异单独记录，已编译源码字节保持一致。

详细算法与资格说明：`cuda-native-loading.md`、`cpu-baseline-qualification.md`、`debian-target-qualification.md`、`full-completion-status.md`。独立完整RAW测量和来源/内存/逐位证据在 `build/evidence/v42-platform/raw-native/`。
