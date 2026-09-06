# 13 - gpui 全量迁移验证报告

日期：2026-09-07。范围：Qt6 Widgets → gpui-kit 0.6 一次性全量替换（计划：`docs/plans/2026-08-13-gpui-full-migration-plan.md`）。

## 1. 迁移结果总览

| 维度 | 结论 |
|---|---|
| UI 代码量 | ~2.9k 行 Rust（gpui/）替代 ~7.6k 行 C++（qt/，已删除） |
| 引擎改动 | 零行为改动；C ABI（capi.rs/cbindgen/PmAdjustments 16KB C 布局）随 Qt 整体退役 |
| 架构 | 3 Entity（Project/Editor/Render）+ 单渲染线程 latest-wins 桥 + 独立分析线程；`AdjustParams` 唯一参数事实来源 |
| .pmp 兼容 | v1/v2 读写、legacy 归一化、null 键剥离（Qt 存量工程实测可开，`qt_created_pmp_loads` 回归测试锁定） |
| 构建 | `scripts/build-gpui.sh`（秒级打包；18GB models 走符号链接/发布 tar 排除） |

## 2. UI 功能测试矩阵（`scripts/ui-smoke.sh`，Xvfb+xdotool 截图驱动，21 断言全 PASS）

| 功能 | 断言方式 | 结果 |
|---|---|---|
| 打开 RAW + 双级渲染 | 1536 交互帧 + 4096 settle 帧日志 | PASS |
| 曝光滑杆拖动 | 帧数递增 + 画面/直方图联动 | PASS |
| 双击重置 | 值精确回 +0.00（捕获阶段拦截 slider seek） | PASS |
| 数值文本编辑 | Enter 提交 +1.50 / Esc 取消无新帧 | PASS |
| 曲线编辑器 | 加点 2→3、拖动、右键删点 3→2（set_curve 日志） | PASS |
| HSL 8 扇区 | 参数写回 + 新帧 | PASS |
| 校准 6 滑杆 | 随调整面板矩阵覆盖 | PASS |
| AI 人像 25 控件 | 磨皮拖动新帧；质感保留默认 50 | PASS |
| 局部影调 | record 切换 + 局部滑杆写回 + 新帧 | PASS |
| 蒙版叠加 | 照片→蒙版→照片像素差断言（开 1.1M / 关 0） | PASS |
| 前后对比 | 按住提交默认帧、松开恢复当前参数 | PASS |
| 工程流 | 新建 .pmp version=2；打开 Qt 存量 test.pmp（3 张照片） | PASS |
| 胶片条换源 | 第 2 张选中渲染，epoch=3 无串扰 | PASS |
| 照片导入 | 文件选择器 + 拖拽 + 空态 CTA | PASS |
| 删除工程 | 二次确认状态机 | PASS |
| 导出 | 3 张 JPEG 落盘 + `file` 校验 + 尺寸正确 | PASS |
| 导出回归 | 队列完成后引擎恢复到**用户正在查看的照片**（修复了恢复到最后一张导出图的竞态） | PASS |
| 引擎错误 | WorkerDown 横幅 + 重试按钮 | PASS |
| AI 降级 | inpaint 契约超限逐 sidecar 容错，人像/局部功能不受累 | PASS |
| AI 重新识别 | Unavailable/Degraded 状态可重触发 | PASS |

## 3. 性能基准（`scripts/perf-bench.sh`，release + CUDA worker，46MP RAW）

### 单图调整延迟（5 次取样，e2e = 提交→帧返回）

| 指标 | 中位数 | P95 | 说明 |
|---|---:|---:|---|
| 1536 交互帧（标量项） | ~172 ms | ~173–183 ms | gpu_ms ≈94；host 传输 ≈79ms |
| 1536 交互帧（曲线） | 249 ms | 251 ms | 曲线 LUT sidecar 上传开销 |
| 4096 终渲 | ~753 ms | ~755 ms | gpu_ms ≈672 |
| 门禁 | — | 300 / 1000 ms | 基线+余量，全 PASS |

### 批量吞吐（100 张 decode→load→export→JPEG q95）

| 阶段 | 每张 ms | 占比 |
|---|---:|---:|
| decode | 1232 | 29% |
| load_source | 243 | 6% |
| export/render | 2753 | 64% |
| encode_jpeg（turbojpeg） | 71 | 2%（原 389，本轮优化 -82%） |
| **合计** | **4313** | 100 张 **431 s ≈ 7.2 分钟，13.9 张/分钟** |

结论：性能全部由引擎/传输构成，与 Qt 基线一致，UI 层增量 ≈0。进一步提速（sub-150ms 交互、批量并行多 worker）属引擎层立项，不在 UI 迁移 scope。

## 4. 评审与修复记录

四轮对抗性评审（正确性×2、简洁性、美学、UX），confirmed findings 全部修复，包括：

- settle 重写（`recv_timeout` 自管，删每 tick 线程）、换源 epoch 防串扰、画布按实际帧尺寸 fit
- 启动竞态：渲染线程清槽与 UI 写槽竞争导致首帧必丢（插桩定位）
- 导出恢复错位（恢复到队列中最后一张而非当前查看照片）
- 换照片曲线不恢复（UI 显示与引擎渲染静默不一致）→ `bridge.restore_editor`
- .pmp tmp 文件并发写撕裂 → pid+序号唯一名
- Qt 存量 .pmp 显式 null 解析失败（画廊静默空列表）→ 剥 null + 回归测试
- 蒙版叠加默认开启、滑杆 w_full 挤塌轨道、双击重置残余、发布链 deb→gpui tar.gz、18GB models 打包卡死

## 5. 已知限制

1. **inpaint 契约 1024px 上限**：高分辨率源大脸部 patch 超限被拒（Qt 同样失败，现为非致命降级）。需引擎/协议立项。
2. 直方图基于预览帧采样（非全分辨率 256-bin）。
3. 无撤销栈（Qt 版同样没有）。
4. AI 分析需 `models/` + `libonnxruntime.so`（ORT_DYLIB_PATH 或包内 onnxruntime-gpu/）。
5. 发布签发链 `verify-halide-release.sh`/`verify-halide-final.sh` 已移植为 gpui bundle 并通过端到端演练；deb 打包格式未保留。

## 6. 回归入口

```bash
cargo test --manifest-path gpui/Cargo.toml          # 逻辑 + 兼容性
scripts/ui-smoke.sh                                  # UI 全功能截图驱动（21 断言）
scripts/perf-bench.sh                                # 性能门禁（300/1000/450s）
scripts/verify-release.sh                            # 引擎测试 + gpui RAW 冒烟（PM_SMOKE_RAW=...）
scripts/build-gpui.sh                                # release 打包
```
