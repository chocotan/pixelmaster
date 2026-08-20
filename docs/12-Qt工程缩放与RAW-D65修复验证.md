# Qt 工程页、缩放与 RAW D65 修复验证

## 工程与画布

- 启动页现在只显示工程管理：工程卡片、新建、删除。
- 工程删除只允许 `~/PixelMaster/*.pmp`，原始照片不删除；越界路径被拒绝。
- 点击工程进入编辑器；编辑器只包含主画布、右侧调整和底部胶片条；工具栏可返回工程首页。
- 画布滚轮以鼠标位置为锚缩放 `20%..1600%`，左键拖动平移，双击回到 100%。
- Halide 请求尺寸按“适配显示尺寸 × zoom × DPR”计算，最长边限制 4096；200% 不再放大固定低分辨率帧。

证据：

- `build/runtime/qt-project-manager.png`
- `build/runtime/qt-project-editor.png`
- `build/runtime/qt-project-editor-zoom2.png`

## RAW 偏冷根因

旧解码在 `raw.rs::camera_illuminant_xy` 中把 D65 相机矩阵恢复的白点先转换到
D50，再用 Planckian 轨迹求得 `4576K/+7.1`；Halide CAT16 却在 D65 域解释
这个数值，因此过度抬蓝、压红。这不是 CAT source/destination 反接，也不是
LibRaw 与 Halide 双重白平衡。

修复后直接在 D65 xy 上求解：Sony 样片得到 `5769K/+5.63`。持久化
`kelvin=0` as-shot sentinel 不变；显式 Kelvin 和 raster 路径不变。decoder
revision 从 `pm-engine-source-decode-v4` 升到 `v5`。

| 输出 | 中性 R/B | 肤色 R/B |
|---|---:|---:|
| 修复前 | 0.921 | 1.245 |
| 修复后 | 1.171 | 1.504 |
| darktable | 1.180 | 1.560 |
| PixelCake | 1.312 | 1.702 |

修复后的默认导出与显式 `5769K/+5.63` 导出 MAE 为 `0.0074/255`。

## 清晰度核查

在相同 800×1200 输出上：PixelMaster 修复前/后 p99 边缘约 `104`，darktable
约 `93`，PixelCake 约 `117`。因此 Halide/RAW 导出本身没有比 darktable 软；
PixelCake 带更强 capture sharpening。实际“低清晰度”主要来自旧 Qt 画布没有
缩放，并持续缩放同一预览帧。本次不擅自增加默认锐化，避免夜景噪声和 halo。

## 门禁

- D65 Sony matrix + Kelvin/tint 单元测试：PASS
- decoder v5 manifested RAW corpus：PASS
- HSL 四组全分辨率导出：PASS
- 视觉回归：17 golden + 25 relational assertions PASS
- 工程创建/删除路径边界自检：PASS
