# 产品worker连续10分钟验收

用户明确要求10分钟即可，正式标准现在为连续600秒。先前48小时是实现者选用的保守长期观察时长，不是用户要求，也不是算法正确性的必要条件。全部三个旧48小时任务已主动停止；没有任何48小时PASS结论。

## 当前结果

**v43按10分钟标准通过。** 使用已完成的真实连续2588.482秒（43分08秒）、106轮有效检查点重新核验；没有为了新时长再等待一轮，也没有将多个版本的时间拼接。原48小时报告最后状态及原字节保留，单独 `STOPPED.json` 记录停止原因，新资格报告在 `build/evidence/soak-v43-ten-minute/report.json`，状态为 `PASS_10MIN_REASSESSED`。

这个结果是对已完成检查点的重新评估；被中止的48小时完成尾声没有执行，不冒充48小时正常完成。新评估另核对当前worker/manifest内容SHA、worker内嵌清单身份及采样资源边界。

| 项目 | 实测 |
| --- | ---: |
| 连续完成操作时间 | 2588.482秒 |
| 完成轮数/空闲恢复检查 | 106/106 |
| 暖机状态/暖机空闲恢复 | 16/4 |
| 八类状态完成次数 | 14、14、13、13、13、13、13、13 |
| worker重启 | 0 |
| worker FD基线/末次/峰值 | 43/43/43 |
| worker RSS基线/末次/峰值 | 466829312/490409984/503005184 bytes |
| worker PID显存基线/末次/峰值 | 740/734/740 MiB |
| parent FD基线/末次 | 11/11 |

worker SHA为 `35b4199f4c3ff2ce21f8e0d86e90e13f30b66c44abd0b4d6d86a36d4c9cf7f64`，内嵌AOT manifest SHA为 `7a3502c3749c009d320c1aa5f43c6a17d6229a942f16df92377bf81e799befcd`。原运行测试器版本为提交83780aa7，报告保留其实际二进制SHA。

旧v41/v42对照分别在约2.46/1.46小时停止，原因是已有最终版本且重复对照无必要；这些历史运行不计入v43资格，也不标为48小时通过。三个路径下 `STOPPED.json` 均保留实际终止原因。当前没有持续验收后台进程。

## 复现入口

```sh
scripts/verify-halide-soak.sh \
  build/backend-workers-v43/pm-halide-worker-cuda \
  build/backend-workers-v43/aot-cuda/aot-build-manifest.txt \
  build/evidence/soak-v41/ten-minute-unique-name
```

参数是明确worker、对应最终manifest、新证据目录、可选持续秒数（默认600）、可选休息秒数（默认24）。目录必须唯一，脚本拒绝覆盖旧证据。`soak-v41`是已有证据根名称，目录名不决定worker版本，报告严格记录实际worker身份。

默认真实执行至少600秒，以暖机后的 `Instant` 计时。每个完整分钟至少完成两轮操作，总计至少20轮。10–30秒实际休息后检查worker的空闲资源回收与恢复；每轮比较墙钟与monotonic计时，明显休眠/跳变失败。时长短于600秒只执行三轮测试器自查，状态为 `SHORT_CHECK_ONLY`，不签发正式持续通过。

普通Cargo suite只输出 `SKIP real 10-minute Halide soak`，运行判定/资源/hash自查，不自动等待10分钟。边界自查覆盖599秒不能通过、600秒但19轮不能通过、600秒20轮通过，以及坏hash、时钟跳变和资源阈值拒绝。

## 保留的实质检查

两份768×1024人工纹理源图，640×960预览；八类状态为Portraiture、参数、68通道局部mask、面部覆盖、实际六点warp、修复patch、HDR和精确归零。人工fixture不读取用户照片或私有原版模型。warp及修复的独立断言确认实际效果可观察。

启动时独立fresh engine建立最多16项参考hash，持久engine覆盖全部16种源/状态组合后固定暖机资源上界。每轮预览、SDR奇数tile导出和HDR状态的浮点位完整读回都与参考比对，休息后再渲染比对。归零与pristine独立引擎比较，不只判断像素有变化。每八轮换源，检查source identity、active snapshot、Ready状态及同一worker PID。

worker、内嵌manifest与测试器实际二进制SHA固定，开始/结束及显式超过一小时的运行每小时重验。参考与历史有界，不堆积完整图片；incoming mapping预算启动前核算，默认600秒/24秒远低于65536容量。PID变化立即失败，不忽略自动恢复后伪装持续稳定。

资源上限不随时长放宽：worker峰值RSS/GPU增长256MiB、FD64；结束稳定点增长64MiB、FD16。parent峰值RSS128MiB、FD64，稳定FD16。使用全部暖机状态采样上界作为固定基线，不按每小时抬高。显存只筛选实际worker PID，不使用整GPU占用。采样是操作/空闲检查点，可能漏掉极短分配峰值。

证据目录0700、文件0600，heartbeat/report临时写入、sync、rename原子发布。失败写FAIL并非零退出；被外部终止的旧running报告本身不能算通过。10分钟签发只代表这段持续操作与资源检查通过，不外推多日稳定性、全部硬件或原版算法等价。

## 为什么保留连续运行检查

它检查缓存多次失效、换图、HDR/SDR切换和空闲回收后的像素一致性，以及RSS、显存、FD是否持续增长。它补充短合同，不代替算法golden、实际位置验证、RAW或安装包验收。用户已选定10分钟，不再以48小时作为交付条件。
