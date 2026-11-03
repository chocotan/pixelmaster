# 产品 worker 48 小时 wallclock soak

此门禁只验证本项目公开 `ProductHalideEngine` 的持续运行稳定性。未 elapsed 172800 秒不能 PASS。它不读取用户照片、工程、AI 模型或私有 PixCake 资源，不涉及原 194 点、中性灰或 parsing/layout 恢复。基线提交为 `210fc166`。不更改生产代码、已有 long-session test 或已有发布 worker。

## 运行与短自查

普通 cargo suite 运行 `product_halide_soak` 时明确输出 `SKIP real 48h Halide soak`，只运行无 worker 的统计/hash/时长 selfcheck；不会卡住多日。

```sh
cargo test --manifest-path src-tauri/Cargo.toml -p pm-engine --release \
  --test product_halide_soak -- --nocapture
```

短自查先在两个 fresh engine 上建立两份合成源图 × 八类状态的参考 hash，再在同一个持久 engine/worker 上覆盖全部 16 种状态，最后运行 3 轮真实休息、自动 idle trim 和恢复逐字节 hash 对照。小于 48h 的 duration 明确选择这个 3 轮短模式，不表示请求时长内完成了长期验收；即使请求 5 分钟也只执行短自查。另有四次每次 4 秒的暖机 idle 恢复。默认休息 24 秒时短自查约 95 秒；明确选 10 秒时约 52 秒。

```sh
scripts/verify-halide-soak.sh \
  build/backend-workers-v41/pm-halide-worker-cuda \
  build/backend-workers-v41/aot-cuda/aot-build-manifest.txt \
  build/evidence/soak-v41/short-unique-name 30 10
```

已完成的第一轮真实 CUDA 短自查证据在 `build/evidence/soak-v41/selfcheck-02/report.json`：`SHORT_CHECK_ONLY`、35.757 秒、16 warmup cases、3 rounds、3 idle resume checks、16 个参考 hash、2 个独立参考 worker、主 worker 零重启。worker SHA256 为 `32127f706d36616af03f3c9e2852d6d9fe494cd1f2d0fa3c261d48049423c6aa`，最终 AOT manifest SHA256 为 `c9d0c996b6ecdd3987c407dace72e442415161acb14439fcb438858dbc5a56de`。主 worker RSS 基线 420253696、末/峰 477790208 字节（+57536512），FD 47→47；该 PID GPU 基线/峰 850 MiB、末 736 MiB。parent RSS 109469696→82001920、FD 11→11。这些是短自查结果，**不是 48h 稳定性结论**。

最终源码又通过 `build/evidence/soak-v41/selfcheck-final-03/report.json`：总 elapsed 35.809 秒，warmup 后 qualification elapsed 30.858 秒，16 warmup cases、3 rounds、3 idle resume checks、主 worker PID 3160074、零重启。增加操作前/idle 后的资源检查点后，worker RSS 420458496→481079296 字节（增长 60620800，约 57.8 MiB），FD 47→47，GPU 峰 850 MiB/末 736 MiB；parent RSS 109441024→81965056、FD 11→11。累计/预计 incoming mapping 保守上界均为 282。最终 report 与 heartbeat 内容相同，输出文件权限 0600。普通 suite 的显式 SKIP 与 selfcheck、`bash -n`、格式化和 diff 空白检查均通过；这是早期测试器状态；后续正式v41、v42和最终v43任务已经分别启动，见下一段，不把这些短测计入48h。

加强后的测试器通过 `selfcheck-frozen-harness-06/report.json`：总 elapsed 52.123 秒，资格 elapsed 30.865 秒；16 warmup cases、4 次 warmup idle 恢复、3 轮持续操作。新增逐状态断言证明塑形与修复确实改变完整回读；最初单点锚点未产生位移，短测04正确失败，随后复用现有几何合同的六点锚点修正 fixture。worker 的暖机资源上界为 RSS 465956864 字节、FD43、GPU740 MiB，短测末值 RSS484818944、FD43、GPU734 MiB。固定资源增长上限没有改变。

已启动正式48h任务 `b3355c855581c43d284d3e57f028fd615`，外层PID3177962，`CUDA_VISIBLE_DEVICES=0`，证据目录 `build/evidence/soak-v41/elapsed48h-v41-01`。它使用v41原始worker，不覆盖或替换旧GUI。当前只有运行中状态，**没有48h通过结论**。v42功能候选已另启任务 `bd07e8258b8a74f3baf28ec226f2d2a10`（`elapsed48h-v42-01/`）；最终64寄存器修复v43另启 `b56bf131db2e14be785b2f1305a1898c9`（`elapsed48h-v43-01/`），worker SHA为 `35b4199f4c3ff2ce21f8e0d86e90e13f30b66c44abd0b4d6d86a36d4c9cf7f64`，AOT清单为 `7a3502c3749c009d320c1aa5f43c6a17d6229a942f16df92377bf81e799befcd`。三项都独立连续计时，不累计或转移另一个版本时间；当前均未达到48h，不能标PASS。使用唯一的新 evidence 目录，脚本拒绝覆盖旧证据：

```sh
scripts/verify-halide-soak.sh \
  /home/choco/Downloads/pixelmaster/build/backend-workers-v41/pm-halide-worker-cuda \
  /home/choco/Downloads/pixelmaster/build/backend-workers-v41/aot-cuda/aot-build-manifest.txt \
  /home/choco/Downloads/pixelmaster/build/evidence/soak-v41/elapsed48h-v41-01
```

脚本参数依次是明确 worker 路径、对应最终 manifest、evidence 目录、可选 duration 秒（默认 172800）、可选每轮纯休息秒（默认 24，合法 10–30）。任何后续版本都需传明确worker路径和对应最终manifest，以新evidence目录重开一项资格；不能中途替换worker/manifest，也不能在不同版本之间转移累计时间。duration、interval、report、worker/manifest 选择都仅在测试 driver，无生产 UI 开关。测试器调用worker的 `aot-build-identity`，严格核对其内嵌 `deterministic_manifest_sha256` 与传入清单内容SHA，并固定worker、manifest和实际运行测试器 `/proc/self/exe` 的SHA。每小时与结束重新校验；测试不会重新签发发布资格。

父代理应使用 `bg_run`，timeout 至少 172800，建议 **180000 秒**，为编译、warmup 和末次检查留出余量。**后台任务依附工具会话：session shutdown/reload 会停止任务；这里未安装 systemd 服务，也没有跨会话存续保证。** 子进程被终止、机器休眠、驱动故障、会话丢失或 heartbeat 停滞时，保留的 `running`/`initializing` 报告均不算 PASS；不能通过把报告 elapsed 加到另一次执行上来续算。每次只接受一次连续执行、最终原子报告 `status=PASS_48H && gate_passed=true && qualification_elapsed_seconds>=172800`。主动 duration 从 warmup 后开始用 Rust `Instant` 计时，报告另外记录含 warmup 的总 elapsed 和 Unix 开始时间。没有快循环或伪造 elapsed 的模式。每轮比较monotonic计时与系统墙钟的差，超过5秒即FAIL，避免机器休眠或明显时钟跳变被当作连续运行。

## 操作、参考与进程身份

固定两份 768×1024 的人工纹理源图，640×960 非零 Portraiture 预览。八种固定状态依次覆盖 Portraiture、参数修改、68-channel local bank、face coverage、非零几何 anchors、repair patch、HDR、精确归零；归零与只加载源图的独立 pristine engine 默认帧比较。每 8 轮切换 source，其间保持同一个 source identity；每次渲染后校验 active snapshot、source identity、renderer Ready 和主 worker PID。非对称 tile edge 511/383 导出与独立 whole-canvas 1024 edge 导出 hash 比较，包含 HDR float bit pattern。每轮休息 10–30 秒，worker 自有的 3 秒空闲回收完成后再次预览/导出，和休息前逐字节 hash 比较。测试只制造 fixture 和读取/比较输出，不在 Rust 中重写像素算法。

正常循环每轮完成真实预览、SDR 分块导出；HDR 状态另做 HDR 导出。默认 24 秒休息，加上真实渲染，要求 warmup 后每个完整的 60 秒桶至少完成两轮；不满足即 FAIL，不以更多快循环补记前一分钟。每小时复核 worker/manifest 文件 SHA、当前源内容 SHA 与 snapshot，并用新 engine 重新跑全部参考状态，重新比对 warmup 固定参考值。fresh oracle 的 worker 与主 worker 分开，主 worker 不会每轮重建。首次 oracle、warmup 和任何 hourly oracle 的错误都立即结束整项任务。

参考 key 是源 f16 内容 SHA、固定参数 case、完整参数、face/local 内容 SHA。几何和 repair 由固定 case 唯一确定。最多 16 项，每项只有 key 和 preview/SDR/可选 HDR SHA256，不缓存图片或无限收集历史。fixture 一次只保存当前源/face/local bank；旧 fixture 被替换。frames 一次只保存当前返回图像/HDR 暂存，随后丢弃；history/report 只保留当前、基线与最大值，不追加采样数组。

公有 Product facade 不提供 recovery reason；因此当前策略是**所有主 worker PID 变化均立即 FAIL**。`worker_restart_count` 是已观察到的重启次数下界，首次 PID 变化记 1 并退出，不把自动 recovery 伪装成原进程稳定。没有主动重启、显式重试、清空用户 CUDA cache 或 kill 旧 GUI/worker 的动作。

为避免正常 mapping-history maintenance，driver 有启动前的保守预算。`service.rs::receive_unique_mapping/receive_unique_tensor` 对接收的 source/sidecar/tensor 记 history，输出 frame 不记入 `used_mappings`；这里每轮四次 sidecar upload，按每次 **2** 个身份预留，source 每八轮按 **2** 个预留，再加 256 个 warmup/隐式侧车 reserve。主 worker 的预计上界：

```
R = floor(duration / interval) + 2
history_upper_bound = 256 + 8*R + 2*ceil(R/8)
```

48h/24 秒时 R=7202，上界 **59674 < 65536**；实际运行时间还含渲染，所以实际轮数更少。每轮报告并检查累计保守上界；超额配置在启动前拒绝，不等待 maintenance 再误判 leak。48h/10 秒会被拒绝。oracle 使用独立进程，每个只跑八种状态，不能给主进程重置 history。若后续 worker 的映射约定变化，应重新审计此预算；不得为了让测试通过而无条件忽略 PID 变化。

## 资源门槛、采样与证据

完整覆盖两个source所有状态与四次idle回收/恢复后，以全部暖机检查点各资源的最大值固定baseline。归零状态可能未触碰部分侧车页，因此不能单取暖机最后的归零状态RSS作为所有活动状态的基线。这个基线在整项运行中不会再抬高。沿用现有 `product_halide_long_session.rs` 的门槛：worker 每轮峰值增长不超过 256 MiB、FD +64；每小时与最后稳定点 RSS +64 MiB、FD +16。parent 峰值 RSS +128 MiB、FD +64；每小时/末 FD +16。这里 stable parent RSS 仍用 +128 MiB，不人为给出无限容忍。GPU 增加相同的 worker +256 MiB 峰值/+64 MiB 稳定点限制。阈值对固定 warmup baseline，不按每小时抬高基线。

采样 `/proc/<pid>/status` 的 RSS、`fd/` 数量和 `stat` 的进程 CPU ticks（utime+stime）。CUDA 身份来自实际 Product backend identity，GPU 使用 `nvidia-smi --query-compute-apps=pid,used_gpu_memory` 严格筛选主 worker PID，并将该 PID 在设备上的数值相加；找不到该 PID、N/A 或查询失败都 FAIL，绝不使用整 GPU 显存。CPU worker 的 gpu_mib 为 null。NVIDIA OpenCL 的此项 CUDA per-compute-PID 门禁未认证，不将 CPU/OpenCL 报告外推为 CUDA 稳定。

RSS/FD/GPU 不是每次 malloc/显存 allocation 的精确高水位，而是在每轮操作/空闲/恢复检查点采样；极短 GPU scratch 峰可能漏采。FD 不是全局资源数量，只记主 worker 与测试 parent。RSS 不等于 GPU 内存，进程 allocator/驱动缓存未必归还操作系统；早期只取暖机最后状态的短测增长约57.8 MiB；最终测试按全部暖机状态上界比较增长约18.0 MiB。48h仍不保证通过，后续更高值应调查而不是直接放宽门槛。无多日验证之前，这些仍是明确的 memory-bounds 不确定性。

所有 evidence 在 `build/evidence/soak-v41/<unique-run>/`，目录 0700、文件 0600。`heartbeat.json` 与 `report.json` 均同目录临时文件写入、sync、rename 原子发布；任何累计验证失败写 `status=FAIL`、error、gate_passed=false 并非零退出。系统硬杀无法发布最终 FAIL，但旧 running 永远不能算 PASS。初始化、每轮和结束写报告；hourly oracle 运行期间可能有数秒心跳间隙。steady-state 每完整分钟最多一行进度，worker stderr 关闭，不逐帧写日志；Cargo 构建和 test runner 的一次性诊断保留于 build.log/test.log。

报告 schema_version=1，heartbeat 和最终 report 同 schema：

| 字段 | 含义 |
| --- | --- |
| status / gate_passed / short_check_passed / error | initializing、running、FAIL、SHORT_CHECK_ONLY、PASS_48H；短测与多日资格分开 |
| started_unix_seconds / elapsed_seconds / qualification_elapsed_seconds | 启动 Unix 时间、含 warmup 总 elapsed、warmup 后资格 elapsed |
| requested_seconds / interval_seconds | driver duration 与真实休息秒数 |
| worker_path / manifest_path / worker_sha256 / manifest_sha256 / harness_sha256 | 明确输入、worker内嵌清单绑定及实际运行测试器SHA；启动、每小时、结束复核 |
| worker_pid / parent_pid / worker_restart_count / gpu_required / backend_identity | 主worker与parent身份、观测重启下界、实际GPU/UUID/驱动/目标及per-PID采样要求 |
| rounds / warmup_cases / warmup_idle_resume_checks / fresh_oracle_sessions / source_switches | 实际轮数、状态/空闲恢复暖机覆盖及独立参考计数 |
| source_identity / source_sha256 / last_case / hashes | 当前源、最后状态及 preview/export/HDR SHA |
| reference_count / reference_limit | 有界参考缓存，固定最多 16 项 |
| mapping_history_limit / mapping_history_upper_bound / projected_mapping_history_upper_bound | 65536 容量、运行累计保守预算、整个 duration 的预计上界 |
| state_case_counts / idle_resume_checks / hourly_checks | 八类状态实际循环计数、idle 恢复及小时检查次数；warmup_cases 另记全覆盖 |
| baseline_worker / latest_worker / peak_worker | 各含 rss_bytes、fd_count、cpu_ticks、gpu_mib；peak 是各指标独立最大值 |
| baseline_parent / latest_parent / peak_parent | 同上，parent gpu_mib 为 null |
| max_round_gap_seconds / completed_minutes / minute_rounds | 轮次间隔峰值及每分钟两轮检查的进度 |

无新依赖。已有 serde/serde_json、sha2、half、anyhow 与 std 足够；没有改生产接口。无 worker selfcheck 覆盖坏 hash、短 duration/短 elapsed 不能标 48h PASS、RSS/FD/GPU阈值正反例、墙钟连续/跳变判定，以及24秒预算接受/10秒预算拒绝。
