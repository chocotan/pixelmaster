# PixCake PortraitureCPU 移植与验证

## 新证据纠正

恢复原效果配置后已证明：`PortraitureCPU` 属于90002/90010水润磨皮路径，中性灰实际走 `SkinUnifyPipeline` / `SkinDBPipeline`。本文早期生产参数绑定的功能归属错误，**以下内核合同、预览/导出像素一致性仅证明旧绑定实现的内部一致，不能作为原版中性灰完成验收**。正确水润还需固定参数 `[0,0,0,20,3]`、七层强度、原ROI/194点保护图与独立degree整数混合，详见 `build/runtime/pixcake-water-cpu/FINDINGS.md` 和完整美颜清单。

## 范围

本记录描述 `pixcake_2.zip` 中 `pix-worker.exe` 的 `TSAI::PortraitureCPU` 已恢复内核及旧生产绑定。预览、导出和 HDR 使用同一个 AOT worker；没有 Rust RGB 渲染旁路、Wine 或第二套导出器。后来模型与效果配置已在授权范围内恢复，具体进展另见模型恢复与完整美颜记录。

分析对象 SHA-256：`509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`。

静态证据保存在未提交的 `build/runtime/pixcake-portraiture-*`：Kuna C/汇编、21 个 lambda、16 个核心、父级编排、真实调用者、常量表和恢复规格。

## 核心契约

`generator/graph/portraiture_cpu.h` 实现固定五层金字塔及以下原始顺序：

- 8-bit RGB 到三个 16-bit Y/C1/C2 平面，逐层 ceil-half 下采样。
- 第 4 层 GetInit/Refine/Remove、Top Luma/Chroma、BuildDirMask、Top ByDirMask。
- 第 3、2 层 GetInit/Refine/Remove、BuildDirMask、NonTop ByDirMask 和 UpSample。
- 第 1 层 GetInit/Refine/Remove 和 UpSample；第 0 层清空三张掩码并 UpSample。
- 原始/工作平面按下一层 Y 的 blend LUT 混合，再定点转换回 RGB。

实现保留整数除法向零截断、ASR/LSR、LOW16/LOW8、`R(q)`、逐次平均、提前停止顺序和 Top 无写入时保留第一次结果的目标旧值语义。

构造器恢复了三套不同邻址，不能互换：方向滤波表、GetInit 的 8 项表、色度辅助的完整 8 组 16-tap 表。`lutScale=1`、`classOverride=0`，blend LUT 为 `[64,80,96,112,128,128,128,128,128,128,128]`。

机器码复核纠正了反编译变量混叠：主流程 `F(d,q)` 为 q1 `d>>3`、q2 `d>>1`、q3 `d-(d>>2)`、q4 `d`；Cal 在 `level!=6` 时直接输出均值；UpSample 的 0/1 层使用亮度 bin 选择**移位量**，不是亮部强度归零。

## 生产接入

- `skin_smooth` 显示为“中性灰平整”，驱动 `u0`。
- 新增 `neutralGrayStereoscopic` / “中性灰立体”。集成上使用产品 JSON 中五官和轮廓各 0.8 的默认子比例生成 `u1/u2`；父子滑杆的原程序运行时换算未做动态验证。
- 原始/工作像素仍在线性浮点管线中；核心边界显式执行 linear→sRGB→8-bit 和 8-bit→sRGB→linear。
- 核心使用全画布坐标，源和蒙版包装全局/局部坐标，避免 tile 原点改变金字塔奇偶性或边界。
- 现有皮肤覆盖和五官保护只作为核心外混合边界；PortraitureCPU 自己的 M0/M1/M2、方向和活动掩码不被皮肤蒙版替代。
- 三个中性灰输入均为零或画布小于 50 时，native worker 选择同一 generator 的 `pm_u5_render_*` 无中性灰 AOT；只有启用时选择 `pm_u5_render_pixcake_*`。这不是第二套渲染器，也避免默认路径承担金字塔开销。祛斑祛痘和水润磨皮保留；旧自研中性灰频带不再调用。
- 新参数使用固定参数块中保留的 slot 1742，不改变现有工程版本或 wire 布局；旧工程字段继续反序列化。

## 明确边界

1. PixCake 的真实调用者按逐脸 RGB ROI 执行；PixelMaster 在统一 Halide 画布上执行并用现有蒙版限制覆盖。尺寸类别由画布决定，因此这里验证的是真实核心及生产集成，不宣称与整个 PixCake 产品逐像素相同。
2. 原版 DownSample 在奇数尺寸的分配末尾存在未证明 padding 的读取。实现保留分配内跨逻辑行读取，只对越过分配末尾的地址做安全钳制；该终点的原始值不能从静态证据恢复，不能声称该边界 byte-exact。
3. 尚未运行 Windows PixCake 做原图差分；静态恢复和 PixelMaster 自测不能替代这一证明。
4. 立体父项到两个子参数的运行时换算、原分配器 padding 仍是未动态验证项。

## 验证记录

已完成：

- 新参数打包、GPUI 读取/保存、静态生产接线和旧频带移除合同测试。
- 独立测试覆盖 R(q)、正负方向修正、Cal level 4/6（非 128 退化强度）、UpSample 亮度 bin、Top inactive 回退、无碰撞色度方向 1–8、五层确定性和零皮肤覆盖原图保持。独立复核发现并修复了 C1/C2 Refine 多写一圈的问题；Y/C1/C2 现在统一保留 2 像素边界。
- 最终 `pm_portraiture_cpu_contract` JIT 通过：81 个调度阶段，包含非均匀奇数下采样、两次结果一致和零覆盖原图保持。奇数终端断言只是当前安全偏差合同，不是原生 golden。
- 最终 CPU portable AOT 的 4/4 CTest、对象集、桥库、归档成员和 SHA-256 清单全部通过；无 PixCake 与启用的 preview/export/HDR 六个变体均已生成并链接。
- 最终 CPU worker 的 8/8 人像测试实际执行通过：中性灰平整、立体、水润、祛斑、背景不变、参数打包，以及原生 preview、单块 export、16 个 tile 的 export 逐像素一致。
- `pm-engine` 全量测试通过，包括 22 项 tonecheck provenance；30 项嵌入源、五个图模块和构建清单一致。
- GPUI 55 项单测、2 项真实 worker 桥接测试及 24 项其他集成测试通过。
- 五层最坏依赖 halo 按 11→23→47→95→191 递推，resource contract、Rust/Native 上限统一为 192；U1 warp halo 独立保持 32。无 PixCake 变体保留原 GPU 调度与共享内存预算。启用变体的全画布中间层使用 root/global 存储和 16×16 `gpu_tile`，真实非零参数探针覆盖 103 次 launch：最大 256 threads、shared memory 为 0；上限仍为 1,024 threads / 32,768 字节。
- 最终 CUDA 权威 AOT 的 4/4 CTest、PTX/launch/entry、共享内存、local depot、对象/设备码和 manifest/archive SHA-256 全部通过；debug 与 release CUDA worker 以及 release CPU worker 的 8/8 人像像素合同均实际执行通过。OpenCL 清单通过，但本机 runtime 不可用，未记为执行通过。

- 最终 CUDA/OpenCL/CPU release worker 与 GPUI v31 包已构建；CUDA/CPU 执行探针通过，OpenCL 本机 runtime 不可用。
- 真实 RAW UI 自动化的皮肤组六项全部 PASS：中性灰平整、中性灰立体、祛斑祛痘、祛油光、皮肤纹理、水润磨皮均能精确输入、产生非零像素变化并归零恢复；两种画幅检查通过。

发布启动前记录：

- v31 发布前曾记录 4688×7028 原图的 2732×4096 preview 约 5.8 秒／帧。后续独立调度实验已把相同受控全尺寸输入的 CUDA AOT 稳态从约 109 ms 降到约 14.4 ms，完整像素逐字节相同；首次驱动编译仍可能数秒。详见 [性能复核](pixcake-portraiture-performance.md)。新 schedule 尚待整合发布，分块导出重复全画布金字塔的问题仍未解决。
- 完整美颜其他算法仍按 `pixcake-full-beauty-port.md` 逐项移植，本磨皮里程碑不代表全部美颜完成。
