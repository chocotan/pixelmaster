# v43默认64寄存器与原PTX回退

当前状态：源码修复、独立运行时/完整RAW稳态、正式canonical、三release worker、三后端Qt/RAW、两卡功能及Linux包实际解包资格全部通过；Debian13 CPU目标安装也通过。用户后续将持续验收标准指定为10分钟；v43已有连续2588秒、106轮有效记录满足该标准，48小时任务全部停止，不签发多日资格。v42文件保持不变，并明确标记其CUDA持续性能未通过；不能将v42的功能通过写成性能通过。

## 触发问题与修复

v42通过全部像素与包运行验收后，完整4688×7028 RAW、35tile持续导出仍复现性能退化。每版本三个独立进程、每格式21轮、每轮明确一次prepare与34次复用：SDR122.602→150.740ms（+22.95%），HDR187.668→216.304ms（+15.26%）。所有完整回读SHA相同，所以这是实际吞吐问题。

固定官方Halide21 runtime的 `compile_kernel` 传入 `CU_JIT_MAX_REGISTERS=64`，而v42离线ptxas只传maxntid。实际prepared SDR/HDR native内核最多使用182/185寄存器，原驱动JIT最多64。v43离线编译仅传 `--maxrregcount=64`，匹配原SDK默认；不改变像素图、调度、参数、线程调用或缓存算法。

SDK原本允许 `HL_CUDA_JIT_MAX_REGISTERS` 覆盖默认值。v43发现该变量存在时直接交回原PTX路径，保留SDK的解析、错误与编译行为；没有添加新的用户选项，也不通过native忽略原配置。未设置变量时才使用默认64寄存器原生模块。单元合同覆盖32、64、128、空字符串及移除后恢复native；实际GPU32/128覆盖另验证。

改动只到三个实现/合同文件及相应来源身份：`build-halide-cuda-native.py`、`runtime/cuda_native.cpp`、`tests/runtime_native_contract.cpp`。51项来源和全部50个原像素AOT对象仍受原门禁约束；参数16、render17、AOT32不变。CPU目标仍为明确SSE4.1，OpenCL无新像素变更。

## 寄存器、预算与稳态证据

prepare92个、prepared SDR15个、prepared HDR15个，共122个代表内核的新native寄存器数逐个等于原驱动JIT。原caller的所有实际线程尺寸不超过16×16×1。ptxas不允许maxntid与maxrregcount同时生效，因此最终命令只传64寄存器限制；manifest中的16×16×1保留为实际调用范围元数据，不冒充assembler同时施加的限制。

私有同图稳态结果如下，条件为GPU1 RTX4080 SUPER、HL_NUM_THREADS8、默认SDK覆盖未设置，ABBAAB三个进程/版本、每格式21次，时间包含完整prepare、35tile与读回，不含RAW解码、AI、Qt、SHA和比较：

| 格式 | 原v41中位数 | 64寄存器native中位数 | 变化 |
| --- | ---: | ---: | ---: |
| SDR | 122.757304ms | 123.093712ms | +0.274% |
| HDR | 188.663247ms | 188.971563ms | +0.163% |

每轮完整字节、跨版本/进程SHA、一次prepare和34次复用均相同。它消除了先前可复现的23%/15%退化，但共享机器未锁频，不将0.27%/0.16%当统计性能承诺或p95/p99。

该21次统计归属私有both-flags候选；随后只传maxrregcount的15份cubin与5份fatbin重新生成，除记录编译参数的 `.note.nv.tkinfo` 外，全部section内容及语义header，包括执行指令、常量和资源元数据，均相同。不能把它描述成完整cubin/object字节相同。正式单flag构建还需以实际产物身份通过主门禁，独立预构建的实际全回读已经通过。

五模块集合不变：Portraiture preview、prepare、prepared SDR/HDR、旧SDR export。最终单flag新增payload7,781,442B、数据对象7,784,336B，均在原8MiB/16MiB预算内。完整原PTX继续直接存在、完整字节身份匹配才使用native、真实拒绝恢复state再加载原PTX。单tile旧Portraiture HDR仍原PTX；不声称全部CUDA模块零JIT。

## 新源码运行时资格

GPU1对实际新桥/descriptor进行验证，未修改release对象或用户缓存：

- 五模块全部通过禁PTX JIT且禁cache的native初始化，原PTX负向控制全部失败；十个私有cache均为0B。
- 实际映像表的五组指针/大小/native/identity/PTX SHA相符，两个wrapper在真实二进制均为强定义。
- preview、prepare、prepared SDR/HDR坏fatbinary均被真实driver拒绝；caller state恢复为null后原PTX成功，完整读回一致。
- 并发错误合同通过：四次native拒绝、四次raw恢复，普通线程/后续handler更换正确转发。
- SDK32覆盖没有任何native尝试；1,574次真实函数查询、326个唯一内核的寄存器数与原SDK32逐次相同、最大32；SDR/HDR完整读回一致。SDK128五模块也全部走raw；空字符串仅单元合同覆盖，不冒充GPU实测。
- 原样SourceCache合同5,614,096B和实际1023×769 caller54,942,060B的九组新旧冷/热/回退回读及SHA一致。

新源码小图实测首调用：冷私有cache preview16.560ms、prepare加首SDR19.124ms、prepared HDR12.187ms；热cache新进程分别16.988、19.467、11.747ms。保留旧whole-HDR冷调用4417.870ms，热9.678ms。初始化增量和未覆盖旧HDR路径仍明确保留，不外推为Qt完整启动或RAW端到端数据。

以上是预构建运行时资格，原50图对象按旧正式产物逐字节复用。完整v43来源生成随后通过：串行12分10.266秒、峰值2.9GiB、swap0，14项CTest通过；正式57成员archive为 `0f77112cbb375cc7a4704dadf6a4a15e1d8a883512dddf5a5576fbcdcf012c3d`，CUDA清单为 `7a3502c3749c009d320c1aa5f43c6a17d6229a942f16df92377bf81e799befcd`，与预构建实测值严格匹配。三个release worker的实际probe均通过，CUDA9套产品像素已通过；随后三后端各6项Qt、实际RAW11支持区/alpha/精确归零/完整JPEG均通过；最终5090产品对照与五模块禁JIT正负控通过，Linux staging/tar/deb真实解包运行也通过。

## 证据与交付状态

- 根因与私有21次稳态：`build/evidence/v42-platform/raw-native/register64/REPORT.md`、`steady-report.json`、`registers-original.json`、`registers-new.json`。
- 单flag精确section比较：同目录 `singleflag-result.json`。
- 最终新源码运行时：`build/evidence/v43-register-limit/runtime-qualification/REPORT.md`、`PASS.json`、`SDK32-ACTUAL-PASS.json`。
- 实际新native预构建与override单元合同：`build/evidence/v43-register-limit/native-prequalification.json`。
- 冻结来源：`build/evidence/v43-register-limit/final-frozen-build-inputs.json`；旧发布保护共73项，含v42失败候选的原包与身份。
- 正式构建：`build/authorities/halide-u1-v43/`、`build/backend-workers-v43/`，完整canonical与三worker门禁已通过，产品与包聚合状态另列。
- Linux包：`build/pixelmaster-qt-release-cold-cpu-v43-final/`；Debian13目标：`build/debian-native/v43-trixie-final/release/`。

| 交付 | SHA-256 |
| --- | --- |
| Linux三后端 `pixelmaster-qt-linux-x86_64.tar.gz` | `359d90de2468a6d20298c2fb3d29438528e7da3a2997e55478d807afc5b6aa83` |
| Linux本机 `pixelmaster_0.1.0_amd64.deb`，LOCAL_NOT_DEBIAN_QUALIFIED | `8983651b9c5df0bc0ac74ff04afd8e64ad724925edbf426ba7cfb4a966f947ad` |
| Debian13 CPU `pixelmaster_0.1.0_amd64.deb` | `b0d1512b1f40cb30f26e20864df392ecf736d6444dc4434bc4d9e3f2d9cf67a1` |
| Debian13 CPU `pixelmaster-qt-linux-x86_64.tar.gz` | `321c53a7e63f9194a6a4f0fc06af67d4a9958767f049fbc117610d41eadd0578` |
| 配套 `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |

Linux三处staging/tar/deb实际运行96×64 JPEG/PNG、相对库/ORT/执行sealed worker SHA通过，错误PNG扩展名均exit3无文件，运行文件字节一致。Linux本机deb受当前宿主ABI限制，不冒充Debian目标认证包。

Debian13真包以apt安装配套LibRaw后安装应用，再 `apt-get check`；自然Depends记录LibRaw≥0.22.2，没有覆盖或伪造依赖。实际RAW完整JPEG4688×7028，用时64.76秒、恰好一次prepare缓存成功，AOT32接受/31拒绝、已安装worker Penryn probe和真实source RPC均通过。JPEG跨v42/v43单次fresh分析有微小差异，后续五次实际全尺寸复测定位到新鲜AI分析payload变化：两个版本的Qt/engine/AI/LibRaw/ORT及模型字节相同，同一版本fresh分析也变化，命中相同缓存则精确重现；将原v42分析缓存私有复制给两版本后，完整JPEG及解码RGB均逐byte相同。因此没有观察到相同分析输入下的跨版本CPU渲染/JPEG回归；具体推理算子、浮点或调度原因仍未知。证据在 `build/evidence/debian-qualification/v43-final/raw-difference-investigation/investigation-summary.json`，不宣称不同fresh-analysis整流程字节一致。

最终CUDA worker SHA为 `35b4199f4c3ff2ce21f8e0d86e90e13f30b66c44abd0b4d6d86a36d4c9cf7f64`；CPU为 `32e9778c24f94f44fe56a9eeea01cdc0812fa8ecff0972d6b407eec8ffab2f49`；OpenCL为 `e31d69d25c070f6bfcb4dfae719c95f8ca357ffe96ae3232c1b8e502100c83b0`。逐套实际像素与包内执行字节都与这些值相符。

物理旧CPU、旧GPU驱动、sm86及AMD没有新增资格。连续10分钟验收已按v43现有43分钟实测重新核验，默认脚本改600秒，30秒自查仍不能签发。原48小时报告保留并以STOPPED记录主动停止，不称48小时通过。原194点/中性灰/layout/生产parsing被拒绝的恢复不继续，其余原美颜与亮眼输入缺口见 `full-completion-status.md`，本次加载优化不增加这些算法完成度。
