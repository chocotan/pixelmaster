# 四核CPU导出分块修复

v44新增原肤色冷暖/色调的实际安装检查发现：Debian四核、HL_NUM_THREADS=4/RAYON_NUM_THREADS=4时，完整RAW的普通neutral导出失败；原Portraiture85导出能通过。初次功能对照改用16核完成，但这只能算该条件下通过，不能作为四核问题的修复。

## 实际根因与数值

诊断使用原Sony4688×7028 F16输入、实际已签CPU archive `4b6036d3c66ecd263290a659abcffddb6d2dfe084cd59b08ab076b61d6db3066`、Debian运行库和真正4 CPU quota。base、温度±100、色调+35均测试：

| 请求edge | 四种控制首块时间 | 最慢tile | 超原5秒次数 |
| --- | ---: | ---: | ---: |
| 4096 | 7422–7465ms | 7465ms | 8 |
| 1024 | 468–475ms | 508ms | 0 |
| 512 | 119–122ms | 146ms | 0 |

源创建221–245ms、sidecar约0.12–0.22ms、首次preview约357–362ms；诊断没有复现源/sidecar的2秒超时。该数据足以解释普通export的5秒失败。恢复路径复用绝对deadline，后续replay失败可能掩盖最初操作；历史Qt日志本身不足以逐一断定它当时第一个超时位置，不将日志推断写成已观测事实。

12份完整SDR读回在4096、1024、512分区之间逐字节一致，四种颜色控制互有实际区别。原source/cache/warp/statistics九份AOT对象与v43相同。详细原始测量、CPU quota、图/输入/库身份及输出在 `build/evidence/v44-skin-temperature-tint/cpu-four-core-export/`。

## 最小修复

共享 `choose_export_tile_size` 接收已有认证的 `HalideBackend`，CPU请求edge上限1024。实际导出和导出计划都使用这个函数，大画布预览走已有分块导出回退，因此也一致受限。请求更小块时仍保留该大小；零值/空画布保持拒绝。

GPU的4096请求不变，HDR原本1024不变。CPU Portraiture SDR也使用更多较小块，但仍用原全图准备缓存，一次prepare后各块复用。像素算法、AOT、mask、参数、全画布坐标、版本身份及产品deadline均不改；没有新增用户配置或第二导出器。

单元回归检查CPU1024上限、GPU原行为、HDR大小、小请求和小画布、零请求与空画布；完整引擎/C ABI95项和tonecheck23项通过。

## 交付范围

先前 `build/pixelmaster-qt-release-skin-temperature-tint-v44-final/` 的实际tar/deb保留不变，并加 `INTERMEDIATE-CPU-TILE-FIX.txt` 说明其在修复前。修正后的客户端、Qt和安装包使用独立输出目录：

- `build/target-v44-ui-final/`
- `build/qt-build-v44-final/`
- `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`
- `build/debian-native/v44-trixie-cpu-tiles-final/release/`

新Linux包已完成staging、实际tar和deb解包运行；新Debian包已在真实4CPU/HL4/Rayon4干净安装后完成Qt/RPC全RAW。Portraiture85为35.26秒、neutral28.95秒、temperature+100为27.94秒、−100为29.35秒、tint+35为26.71秒、temperature+100/tint+35组合26.45秒、重复neutral26.02秒，均exit0。重复neutral decoded RGB逐字节相同；新控件实际改变像素；普通肤色操作无Portraiture prepare，Portraiture恰好一次缓存prepare。当前客户端实际tile plan确认1024²、5×7=35块。

最终Linux tar `10cee5b56f80d2a2a0e57b3662651bac5a818659a24823b76cff9d1758f25f91`，本地deb `fff9bb1bbb5e3f77e30b698f266f9870f8292aec5632aa630e670369d9e0edf8`；Debian13 app deb `fa2b9b34368ce61cdd4f09af24f357fd4464e2937246e8f0b278329976f715ab`。实际target构建目录在 `newbuild/debian-native/v44-trixie-cpu-tiles-final/release/`，六份交付文件逐字节副本放在上述build路径；身份和原报告均保留实际构建位置。

修复后的当前客户端还独立重跑三后端各九套像素、各6项Qt以及CPU RAW15，全部通过，日志在 `build/evidence/v44-cpu-tiles-final/`。已有56项像素来源、61项AOT构建输入和v44 workers保持字节不变，因此无需为客户端分块修复再次生成相同Halide图；实际新库及包的源码身份另核。

持续检查仍只按用户要求600秒。新v44已完成610.396秒、25轮、零重启、FD43，首次初始化超时及随后短诊断通过记录均保留，不声称修复了未定位的首次暂态，也不提高期限。多日稳定和物理旧CPU没有据此认证。
