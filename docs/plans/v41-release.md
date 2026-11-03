# v41导出性能与OpenCL发布

本次交付优化现有渲染行为、修复局部蒙版与OpenCL兼容，并完成实际平台安装；不宣称PixCake原版全部美颜功能已完成。

## Linux现有宿主包

最终目录：`build/pixelmaster-qt-release-export-platform-v41-final/pixelmaster-qt`。

```sh
PM_MODELS="$PWD/models" build/pixelmaster-qt-release-export-platform-v41-final/pixelmaster-qt/bin/pixelmaster-qt
```

| 归档 | SHA256 |
| --- | --- |
| pixelmaster-qt-linux-x86_64.tar.gz | ab5024547a25b1438dbc248f9d5840590d0272dd83784f55d8184d834dff36d3 |
| pixelmaster_0.1.0_amd64.deb | d5b20b0ab7746d92fa346f9b24eb80e63039e471700a6bdd61a5cb558e6874d7 |

此目录的deb为Arch宿主显式依赖构造，仅解包启动认证；Debian用户应使用下方目标包。staging、实际tar解包及deb解包三处均完成原生库/ORT加载、相对路径、sealedworker身份、96×64 JPEG和截图验证。先前无最终冷图预算修复的 `...export-platform-v41` 目录已标记INTERMEDIATE并保留。

## Debian13 CPU目标包

最终目录：`build/debian-native/v41-trixie-final/release`，先安装同目录真实LibRaw依赖再安装应用：

```sh
sudo apt-get install ./libraw25_0.22.2-1pm1_amd64.deb
sudo apt-get install ./pixelmaster_0.1.0_amd64.deb
sudo apt-get check
```

| 文件 | SHA256 |
| --- | --- |
| pixelmaster_0.1.0_amd64.deb | 0bbd602623594285b76568f2cf2a1914dba5632c847fc7ead1cc9d790c416db7 |
| libraw25_0.22.2-1pm1_amd64.deb | 8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e |
| pixelmaster-qt-linux-x86_64.tar.gz | 311ad4b5d057d196288bf491b5e18d72eb6a11798310889da0e29dc274db8e18 |

干净Debian13容器已实际apt安装、检查依赖、导入/调整/导出/截图与sealedworker身份；真实RAW导出4688×7028 JPEG且只准备一次，AOT32接受而31拒绝。CPU目标保留当前宿主ISA边界，未认证旧CPU/GPU或全部模型推理。源码为15ba3b7c基线加记录的v41差异及最终客户端文件，混合快照SHA详见 `debian-target-qualification.md`；未将它误写成纯基线commit构建。

## 代码与验收

- 既有Portraiture分块导出一次准备全画布RGB8，再由同一Halide生成器的SDR/HDR链消费；参数、源、侧车和几何变化失效，异常回退/trim/分配池策略保留。
- 修复legacy LocalTone槽3输入未消费及Subject更新误清现代bank。
- OpenCL源half采用官方精确F16展开，不要求原生half算术；目标身份统一host-opencl。全部65,536编码、HDR边界与两张NVIDIA实际源/效果路径通过。
- probe预算：已知CPU/CUDA2秒，OpenCL或未分类显式override20秒。只有已认证OpenCL的非零Portraiture大canvas调整请求有120秒总预算，覆盖实际32.4/35.1秒的首次图编译；此类热请求挂起也可能等到120秒，未伪装成编译加速。
- AOT修订32、渲染参数schema16、render schema17；47项来源锁，原资源预算未放宽。CPU12/12、CUDA/OpenCL各13/13、canonical13/13通过。
- 三后端release worker各8组真实像素合同、Qt各6/6工作流和2732×4096实际RAW十一项作用区/精确归零及完整JPEG均通过。OpenCL最终RAW用全新驱动缓存；旧58个发布worker/身份文件不变。

完整4688×7028、35tile native对照中CPU SDR约103261→9171ms，CUDA SDR约2091→169ms；HDR也逐byte一致。CPU scratch加RGB约3.115→1.155GB，CUDA采样峰值4110→1954MiB。该计时不含RAW解码、AI、Qt和JPEG编码，详见 `export-portraiture-cache.md`。

当前原亮眼核已经入库，生产eyeBright仍缺原grid/ROI/extra与完整宿主；原194点/中性灰/布局/生产分割恢复保持此前审查停止状态，其余美颜族和原Windows整产品对照也未完成。冷CUDA离线原型因热性能/兼容缺口未发布。详见 `full-completion-status.md`，最终机器报告在 `build/evidence/v41-export-platform/report.json`。
