# 分块导出的Portraiture准备缓存

既有产品每个tile都重新构建全画布的固定点Portraiture金字塔。删除中间层bounds只能减少部分阶段的范围，原始亮度层仍反复处理整张图，因此没有将这个不完整候选用于生产。现在同一Halide生成器增加准备与消费variant：一次输出全画布RGB8，后续SDR/HDR tile继续沿原像素链消费它。

## 实现边界

`generator/tone_color.cpp` 仍只有一个 `pm_u5_render` 注册和一个frame GPU调度owner，原六个AOT入口及Rust调用C ABI保持不变。新增 `pm_u5_prepare_portraiture`、`pm_u5_render_prepared_export`、`pm_u5_render_prepared_hdr`；后两个仅在原输出前增加prepared RGB输入，原sRGB/linear转换、覆盖图选择和下游调色顺序保留。准备阶段没有另写像素算法。

C++ opaque SourceCache至多保留一份RGB8，key包含完整1792-float参数块、canvas/所选mip尺寸及64位原生mutation generation。source身份由缓存对象隔离；cleaned source、analysis、byte/float侧车、修复、warp、local/custom mask更新均使其失效。tile generation不作为key。只对非零Portraiture的多tile export准备，preview、单tile、零强度和trim释放缓存；准备失败或异常走原路径，成功后才提交key。设备分配池在准备期间临时禁用以释放scratch，并通过scope guard恢复原策略，不强制改变调用者的池状态。

缓存域保持既有100MP源图分配边界，包含用户4688×7028完整RAW，并未误用25MP预览边界。更大canvas保留原计算路径。RGB8保留3byte/pixel；原13-float全画布局部控制平面不在准备期物化，准备scratch在tile组合前释放。未提高PTX、对象、线程、buffer或shared预算。

## 客户端准备阶段预算

真实Qt完整RAW验收暴露旧5秒单tile期限会误杀约9秒的CPU全画布准备，随后restart/replay也已无剩余时间。客户端现仅对尺寸大于49×49、非零Portraiture且输出extent小于canvas的调整导出使用既有30秒完整调整计算预算。任何tile都可能在trim/replay后重新准备，因此不只判断origin0。普通tile仍5秒，预览仍250ms/调整预览30秒，AI/cache期限仍2秒。针对首次/后续tile、whole、零值与两个Portraiture主项的合同通过；原失败日志保留在v41验收目录，最终实际Qt重跑结果另计。

## 共同局部蒙版修复

旧1/20/48通道LocalTone载荷被存入槽3，渲染只查槽1，导致局部控制无效；任意SubjectMask载入还会清空已有68通道现代bank。现在只有槽3更新会替换或清除现代bank；无现代bank时优先用槽3，缺失才回退槽1。成功构建替代蒙版后才交换状态；两种槽的更新都推进失效generation。CPU/CUDA native合同验证legacy、modern与Subject加载顺序的真实像素变化。

## 完整RAW的实际native验收

原图 `DSC08947.ARW` 的完整源尺寸4688×7028（32,947,264像素），35个非对称tile。对照路径通过测试器注入准备失败，强制执行原渲染入口；候选使用相同输入、参数、tile区域和回读/比较开销。两条路径逐byte一致，包括HDR原float字节，不放宽容差。

| 后端/输出 | 原35-tile路径 | 准备缓存路径 |
| --- | ---: | ---: |
| CPU SDR | 103261 ms | 9170.63 ms |
| CPU HDR | 102826 ms | 8644.51 ms |
| CUDA SDR | 2091.41 ms | 168.55 ms |
| CUDA HDR | 2213.33 ms | 240.22 ms |

这些是热模块下的native源缓存/渲染与回读，不是RAW解码、AI、Qt启动、JPEG编码或完整产品导出计时。CPU通过自有allocator记录的scratch加保留RGB由3,115,204,858降至1,154,654,912字节。CUDA SDR的进程GPU采样峰值由4110降至1954MiB，HDR由4054降至1954MiB；采样峰值不等于连续硬件内存trace。完整日志与输入SHA保留于 `build/runtime/export-pyramid-performance/raw-full*.{log,json}`。

新AOT的实际hoststub资源探针结果：prepare/prepared SDR/prepared HDR均0 shared，最大256线程；header buffer数与各kernel buffer数低于既有24上限，PTX低于8MiB、对象低于16MiB。正式合同另覆盖奇偶尺寸、零覆盖、参数/侧车/几何/修复/降噪变化、失败/异常fallback、trim和设备池状态恢复。

原CPU小图HDR的whole/tile分区存在既有ULP差异，未将它冒充优化新增问题或放宽比较。prepared HDR在相同区域与原入口严格byte一致；完整RAW对照使用相同tile区域拼接，最终全部byte一致。

最终发布门禁已闭合：CPU12/12、CUDA/OpenCL各13/13及canonical13/13图合同通过；三后端release worker各8组实际像素套件通过；Qt各6/6工作流、真实4096 RAW十一项作用区/精确归零和完整4688×7028缓存JPEG通过，OpenCL重跑使用全新私有驱动缓存。最终Linux staging/tar/deb分别实际运行并核对库/worker身份；Debian13CPU包及真实LibRaw0.22.2依赖在干净容器安装、RAW尺寸和缓存导出通过。完整SHA与测量边界见 `build/evidence/v41-export-platform/report.json`、`debian-target-qualification.md`。优化沿用产品当前Portraiture旧UI绑定，不证明原中性灰或原水润输入已经移植。
