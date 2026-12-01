# 自训练三模型接入：SDK / Electron

日期：2026-11-30。状态：本地研发接入。后续用户实测发现大图交互卡顿，已继续修正预览路径、GPU执行和渲染调度；最新行为与性能见 [三模型交互性能修复](student-model-performance.md)。之后三模型进一步改为祛斑→质感→中性灰的按强度串联，替代并行差值组合，见 [串联与亮点修复](student-model-cascade.md)。以下首次接入的“完整底图预览/CPU/并行组合”描述和指标作为历史记录，不应当作最新实现。使用 `../pixelmaster2/exports` 的既有制品，没有重新训练或覆盖权重。

## 可用入口

Electron 人像面板新增“自训练皮肤精修（整图）”组：

| 控件 | 工程/配方字段 | 固定制品 |
|---|---|---|
| 质感磨皮 | `studentTextured` | `textured-v4-strength100-10k-5090.onnx` |
| 面部中性灰 | `studentNeutralGray` | `neutral_gray-v4-strength100-10k-5090.onnx` |
| 祛斑祛痘 | `studentBlemish` | `blemish-v6-strength100-effectcrop128-3080.onnx` |

均为0..100、默认0，与既有算法控件相互独立；工程、历史和预设沿用现有 AdjustParams 序列化。此组按整图工作，不随 `activeFace` 单人选择分配作用范围；不宣称身体/多人皮肤语义已资格化。

当前已构建 `electron/native/pm_napi.node`、`electron/dist`、`electron/dist-electron` 以及 `src-tauri/target/release/pixelmaster` CLI。Qt仍使用旧引擎C API，本轮没有新增Qt控件或改变C ABI。

在仓库根目录启动已构建界面：

```bash
./scripts/start-student-electron.sh
```

开发版也会在已知项目根的相邻 `pixelmaster2/exports` 存在最终学生清单时发现此目录；正式打包版本不做相邻目录发现。显式 `PM_STUDENT_MODELS` 优先。SDK路径配置为 `studentModelsDir`，可相对SDK JSON文件解析。示例：

```json
{
  "runtimeDir": "/home/choco/Downloads/pixelmaster/build/backend-workers-v50",
  "studentModelsDir": "/home/choco/Downloads/pixelmaster2/exports",
  "ortLibrary": "/home/choco/venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
  "backend": "cpu"
}
```

模型目录、sidecar及教师manifest/祛斑资格证据仍需保持。若搬迁文件，必须按执行器固定身份验证要求同步，不能仅复制ONNX就假设可用。未配置模型目录时零值继续走原有路径；非零强度明确报错。

## 数值与缓存合同

- 执行器复用训练仓库合同：RGB f32 NCHW0..1，仅右/下edge-pad16，裁回，`E=clip(model(S),0,1)`。
- 学生输入是Halide完整处理后的RGBA8 sRGB结果，使用RGB归一化并保留alpha，避免将线性RAW解码值直接喂给模型。模型工作在最终调色/几何之后，而非原始线性RAW域。
- 单项强度：`S+(E-S)*degree/100`，不再乘皮肤mask、不做第二次LinearLight。教师mask已经烘焙。
- 多项同时开启：各自从同一S推理，按强度加各自的`E-S`后最终clip；这是并行差值组合，不是先磨皮再中性灰的串联推理。
- 预览、高清region和导出使用同一个完整图像结果，预览最后缩放、region最后裁剪，避免独立region推理和缩放依赖。
- 已配置学生目录时，零值、非零和中性对比共享完整底图的采样/缩放语义；没有配置学生目录且全零时原有路径保持。
- CORE256、HALO160，块起点保持16倍池化网格对齐；只取块中心输出，保留全图外边界与pad语义。每项最多32MiB差值常驻内存，超出后无损f32临时文件按行写入、分段读回；临时文件随缓存释放自动删除。
- degree变化复用端点；完整配方/曲线、源图切换、DCP、分析安装、mask/remove修订使底图缓存失效。取消检查位于每块推理前后，未完成结果不提交为成功缓存。失效先释放旧缓存再渲染新底图。
- 缓存仍保留完整RGBA底图，并在输出时分配RGBA结果；大图差值占临时存储，不是全图零内存。CPU推理四线程，尚无本轮GPU学生推理资格。

## 固定模型身份

三份ONNX各19,616,960字节，SHA-256：

```text
textured     38bb20c2473301643372fc1db9db8410e0a10d4dc06357040becbf0396b48816
neutral_gray c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627
blemish      9553dc1b456cf794ab734609a8eb56b857b54ad0dac756962a34902a4c200668
```

`pm-ai::student_endpoint` 固定校验模型/sidecar/split/teacher签名；祛斑还核对degree100 attestation和资格记录哈希。它们是明确的本地研发产物，不写成已获商业许可的模型，不随SDK打包拷贝权重。

## 验证

证据目录：`build/runtime/student-model-integration/`（忽略的本机产物）。

- `python-contract-audit.json`：status=passed。独立检查三模型、sidecar、teacher、checkpoint、split、评估记录身份；真实1152×1740和1151×1739图片、0/50/100、缓存及导出数值合同。
- pm-ai 库回归91通过、1既有忽略；其中学生模块10项通过。SDK新增6项模块测试＋6项contracts通过；Electron typecheck和9项控件测试通过。
- `sdk-final/sdk-student-results.json`：实际CPU ONNX与worker。577×529奇数尺寸跨越分块边界，三个tile输出与整图ORT最终U8输出最大差**0**；强度50相对整图参考≤1U8；degree0精确恢复；preview/region/PNG export一致。
- 同一回归覆盖多项组合、recipe保存加载、曝光变化、旋转、重新open、缺目录错误、neutral_compare，以及非线性曲线下degree0/0.00001缩小预览≤1U8，避免采样路径跳变。
- 最终真实回归CPU耗时：单项首次约2208–2250ms，577×529缓存程度更新约21.6–24.9ms。包含本次机器/模型初始化和分块成本，不作为跨硬件保证。
- `disk-cache-performance.json`：2048×1740（3,563,520像素）、一项质感100真实CLI导出成功，单项delta42,762,240B超过32MiB因而走磁盘；端到端14.70s，SDK export10.01s。Linux RUSAGE_CHILDREN max RSS623,392KiB（约609MiB），是子进程最大值而非全部同时运行进程RSS之和。
- `ui-project-reopened.json`：最终Electron实际控件、工程自动保存后重开，三项100恢复。通过正常公开preload IPC执行PNG导出，Canvas RGBA与导出PNG解码RGBA SHA完全相同：`3bc1d8a96957c6d1c5038070845838b5158f983664d7f982ea69132ca8e82f5f`。
- 首次UI验证实际操作三项各自归零/100，画布签名不同；撤销恢复基线、重做恢复效果。截图`ui-textured.png`与`ui-project-reopened.png`。
- 新增只读复核指出的差值缓存预算、full请求尺寸、零点采样连续性均已修正并独立复核，无剩余已定位bug。

实际回归命令（可用其他同合同实图替换测试输入）：

```bash
PM_STUDENT_MODELS=/home/choco/Downloads/pixelmaster2/exports \
PM_HALIDE_WORKER=/home/choco/Downloads/pixelmaster/build/backend-workers-v50/pm-halide-worker-cpu \
ORT_DYLIB_PATH=/home/choco/venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0 \
PM_STUDENT_TEST_IMAGE=/home/choco/Downloads/pixelmaster/example-arw/example-small.png \
PM_STUDENT_TEST_OUTPUT=/tmp/pixelmaster-student-check \
cargo test --offline --manifest-path src-tauri/Cargo.toml -p pm-sdk --test student_runtime -- --ignored --nocapture
```

初次真实回归未传所需环境变量，明确失败在读取配置前；补显式路径后通过。大图计时最初缺`/usr/bin/time`，未安装依赖，改用已有Python resource/subprocess后成功。agent-browser在重启Electron后短暂绑定空会话，关闭旧连接重新选定真实目标后完成最终检查；这些失败不计为模型/产品通过。

## 剩余边界

这是SDK/Electron本地研发接入。没有Qt产品接线、GPU学生性能、多种RAW/相机颜色链、100MP峰值资格和多人/身体精修验收。模型训练主要FFHQ512，与本轮实际普通照片输入分布不同。

祛斑v6训练记录显示变化区误差改善，但完整图PSNR低于恒等，非瑕疵/背景有额外微小变化；本轮没有重新做全500图人工质量认证。新控件与旧美颜可同时开启，用户若同时调同类旧效果会有叠加。来源与商业许可状态沿用训练项目限制。
