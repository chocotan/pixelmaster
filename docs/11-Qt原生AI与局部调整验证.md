# Qt 原生 AI 与局部调整验证

## 已接通

- `pm-ai::analyzer::NativePhotoAnalyzer`：显式模型目录、最长边 1024 的全幅端点对齐代理、SCRFD、Pose、Landmark106、FaceParser、BodyParser。
- `libpm_ai.so` 原生 ABI：后台分析、face/local mask、人物/人脸计数和 landmark warp geometry。
- Qt 单线程分析队列：快速切图结果按 generation/path 丢弃，模型 session 不并发复用。
- Halide sidecar：face RGBA、4 人×5 语义 local bank、最多 8 人×64 warp anchors；所有指针/长度在 Rust 边界校验。
- Qt 面板：12 个局部影调、10 个真实人像参数、10 个 landmark 重塑参数；无效的五个 Beauty 参数没有恢复。

## 真实 RAW 结果

Sony `DSC08947.ARW`：

- 检出 1 张脸、1 个人；代理尺寸 `683×1024`。
- face mask `2,797,568` bytes；local semantic bank `13,987,840` bytes。
- 包含二次 RAW 解码的分析耗时约 `2,008 ms`。
- Qt 预览和 `4688×7028` 全分辨率 JPEG 导出使用相同 sidecar。

导出与中性基准的目标/非目标区域差异：

| 功能 | 目标区域 MAE | 非目标 MAE | 选择性 | 结果 |
|---|---:|---:|---:|---:|
| 全部人物局部曝光 | 32.964 | 0.071 | 461.33× | PASS |
| 面部皮肤调整 | 0.055 | <0.001 | 1246.21× | PASS |
| landmark 瘦脸重塑 | 0.024 | 0.001 | 23.74× | PASS |

证据位于 `build/validation/qt-ai/`，其中 `report.md` 为自动指标，
`local-ui.png` 与 `portrait-ui.png` 为 Qt 截图。

## 剩余边界

- 当前分析器按路径重新解码 RAW。功能正确但约增加 2 秒选图成本；后续可用已经实现的 `PmSource` retain 将 1024px proxy 直接交给分析器。
- LaMa 笔刷修复、稳定人脸删除/身份 reconciliation 仍由旧 Rust 协调层持有，尚未接入 Qt；不得用 C++ 重写这些算法。
- 发布包包含 `libpm_ai.so`，模型仍由 `PM_MODELS` 或应用旁 `models/` 提供，以遵守现有模型许可/恢复策略。
