# HSL 色相实现核对与导出验证

## 结论

PixelMaster 的 8 扇区 HSL 是经典 display-sRGB HSL 调整；darktable 当前
`color zones` 是 Lab/LCh 调整。两者不能像素级相同，但应满足相同的控制契约：
色相环连续、低色度不产生伪色、饱和度按原色度成比例、未选扇区不受影响。

本次发现并修复两个问题：

1. `tone_color.cpp` 原先用对手色平面的 `atan2` 角度做 RGB->HSL，后面却用
   标准 HSL->RGB，非扇区中心颜色在 HSL 全零时也会偏色。现改为与
   `hsl_to_rgb_channel()` 严格互逆的标准分段 HSL hue。真实 RAW 中旧版与
   修正版的中性导出 MAE 为 `0.2691/255`，最大通道误差 5；修复不是理论问题。
2. 原先低色度门只作用于 hue。灰色 hue 默认是 0 度，会被红色扇区的
   lightness 错误选中。现 hue 和 lightness 共用色度门；灰轴保持不变。

## darktable 参考

仅参考公开数学行为，没有复制 GPL 代码：

- `/home/choco/Downloads/darktable/src/common/colorspaces.h` 的 `rgb2hsl` / `hsl2rgb`
  使用 max/min/chroma 的标准分段 HSL hue，并要求正反变换配对。
- `/home/choco/Downloads/darktable/src/iop/colorzones.c` 的 `process_v3` 使用环形
  hue，饱和度/色度乘法调整，并在低色度处将 hue 与 lightness 调整混回中性。
- darktable color zones 工作在 Lab/LCh；PixelMaster 工作在显示 sRGB HSL。
  PixelMaster 因而保留现有产品语义，不声称复刻 darktable 输出。

## 自动契约

`src-tauri/pm-halide-worker/halide/tests/generator_contract.cpp` 新增：

- 8 组非扇区中心颜色在 HSL 全零时，往返误差不超过 1 个 8-bit 码值；
- 红色 lightness +100 不得改变中性灰；
- 既有 8 扇区中心测试继续要求目标扇区影响严格大于其他中心；
- 对 0..360 度的 36001 个采样点，8 个 smoothstep 权重和的最大误差为
  `8.88e-16`，证明 hue 环没有空洞或重叠增益。

CUDA 开发 AOT（4 generator jobs）构建及合同测试通过，增量耗时 22.95 秒；
CUDA 正式 authority 清洁构建耗时 78.4 秒；CPU/OpenCL authority 并行耗时
46.0/32.7 秒；三套 release worker 并行构建耗时 89.8 秒。开发 worker 与
release worker 的中性/HSL JPEG 均逐字节一致。

## 全分辨率 Qt 导出对比

同一 Sony RAW 通过 Qt C ABI 导出 4688x7028 JPEG。基准图用于选择目标 hue
扇区（S>0.2、0.08<L<0.92、距离扇区中心 <=10 度）。详细证据位于
`build/validation/hsl-export/`。

| 调整 | 结果 | 目标契约 |
|---|---:|---|
| 红色色相 +100 | PASS | 目标 hue 中位移动 29.60 度；S/L 基本保持；远端 p95=0 度 |
| 蓝色饱和度 -50 | PASS | 目标 S 比率 0.561；L 中位误差 0.0020 |
| 蓝色饱和度 -100 | PASS | 目标 S 比率 0.126（JPEG 色度子采样残差）；远端 dS p95=0.0032 |
| 橙色明度 +100 | PASS | 目标 dL 中位 +0.1471；远端 dL p95=0 |

完整指标：`build/validation/hsl-export/report.md`；四图对比：
`build/validation/hsl-export/contact-sheet.jpg`。
