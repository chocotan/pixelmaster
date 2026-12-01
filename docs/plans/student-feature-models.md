# 五项学生模型接入与验证记录

状态：已接入SDK/NAPI/Electron，完成固定身份核对、真实CPU/CUDA对照、SDK固定ROI/八阶段/区域/PNG导出回归、示例RAW及生产构建验证。新增项默认零，当前工程保持原有三项100与其余原参数。原有三项的历史记录见 [首次接入](student-model-integration.md)、[性能修复](student-model-performance.md) 和 [串联修复](student-model-cascade.md)。

## 来源及身份核对

来源根目录：`/home/choco/Downloads/pixelmaster2`。以下路径均相对此目录，不能仅把 `exports` 平铺复制作为完整五项模型包；三份四通道模型位于各自的 `runs-*` 目录，且仍需要配套来源文件。

- `FEATURE_MODELS.md` SHA-256：`f956849f4043ac3c8d258d628c55fefde0403a333b2bb2538306036d78740844`。
- `exports/feature-students-strength100-index.json` SHA-256：`11f3cbbc8546c4cae1b5e7d2d65a990e3b54594b4484968db26ca90fba3ba4fd`。
- 本次用 Python `hashlib.sha256` 读取实际文件：五项 ONNX、各自 export report、evaluation 和 REVIEW 共 20 份文件的 SHA 均与索引一致，五项 ONNX 字节数也与索引一致。此项哈希检查本身不执行模型；实际推理结果见文末。

| preset | 固定模型路径 | ONNX SHA-256 | 字节数 | schema / 通道 |
| --- | --- | --- | ---: | --- |
| `face_skin_unify` | `exports/face-skin-unify-v7-strength100-ffhq10k.onnx` | `9ab06e4b1bedad09cd61a29454ea5fa47d3ec71d3d30e75024301619249734f3` | 19616960 | 1 / RGB3 → RGB3 |
| `eye_hxs` | `exports/eye-hxs-v8-strength100-ffhq3k.onnx` | `acfef3b3369e1afcb2c4128911618945e6a34f721d06ead5f356e1f79e368d74` | 19616960 | 1 / RGB3 → RGB3 |
| `body_neutral_gray` | `runs-v10-body-neutral100-rgb-mask4-3080/masked-body.onnx` | `ce0e4b09108ca44aa239f5bcfde3f0cb77a0eb06e66ece214d5097ab11759790` | 19619258 | 3 / RGB＋body m → RGB3 |
| `body_hlsmooth` | `runs-v13-body-hlsmooth-mask4-3080/masked-hlsmooth.onnx` | `059f7977f9162338025a905adb28a6c5f3cca03b941c0f756b3ecdb03563d9e6` | 19620795 | 3 / RGB＋body mask → RGB3 |
| `flw` | `runs-v12-flw100-head-roi-mask4-5090/masked-flw.onnx` | `7fd8e339320b2e4a353babd2f44e3dd307977073a16bd36127ed4fa94d622623` | 19620795 | 3 / RGB＋face-skin mask → RGB3 |

上表以来源索引为准；模型、report、教师及 split 的绑定不能因“同名功能”而替换。来源中的旧三通道 FLW / BodyNG 导出不是本次选中制品。固定身份实现位于 `src-tauri/pm-ai/src/student_endpoint/features.rs`，运行前应维持其来源校验。

## 八阶段与配方合同

阶段 8 的固定顺序：

`blemish → textured → neutral_gray → flw → face_skin_unify → body_hlsmooth → body_neutral_gray → eye_hxs`

每项以当前上游阶段结果作为输入，按自身程度输出后再进入下一项。不能将八项改成同一底图的并行残差相加；上游结果变化必须使依赖该结果的下游缓存失效。

八个配方参数分别为 `studentBlemish`、`studentTextured`、`studentNeutralGray`、`studentFlw`、`studentFaceSkinUnify`、`studentBodyHLSmooth`、`studentBodyNeutralGray`、`studentEyeHxs`，与旧 Halide 美颜参数独立。缺省及旧 Recipe 缺字段时均为 0；仅接受有限浮点数闭区间 `[0,100]`，不得用钳制替代拒绝非法值。程度 0 精确返回输入，不初始化推理 provider、不执行网络；缓存可复用时调程度不重新运行网络。

`src-tauri/pm-sdk/tests/contracts.rs` 的合同测试覆盖：默认 Recipe、缺少 params 的旧 Recipe、仅有曝光的旧 Recipe 八项均为零；八项不同值同时序列化往返；每项独立保存 `0/0.5/50/100` 且其余项仍为零；逐项拒绝 `-1/101/NaN/+∞/-∞`。这6项SDK合同测试已在release构建下通过。

## 推理与 ROI / 蒙版适配

网络张量为 float32 NCHW，RGB 和 mask 均为有限的 `[0,1]`；Python 消费者入口是 HWC RGB，与 Rust 打包前布局不同。三通道导出输出为未钳制 raw endpoint，不应假定 ONNX 内部已经做外部程度混合。各接口、输入通道、程度规则不可互换。

| 功能 | 接入 ROI | 对应消费者与适配 |
| --- | --- | --- |
| Face 肤色统一 | 头部 ROI 512×512 | `StudentEndpointModel`，preset `face_skin_unify`；RGB3。用适配后的 face-skin 允许区限定写回，程度普通外部插值。 |
| FLW 去法令纹 | 头部 ROI 512×512 | `MaskedFaceStudent`；RGB＋同坐标 face-skin mask；编码器清零 mask==0 的背景 RGB，原 RGB 旁路保护输出。 |
| Body 高低频磨皮 | 身体 ROI 512×512 | `MaskedHLSmoothStudent`；RGB＋同坐标 body mask；编码器去区域外 RGB，普通外部程度插值。资格固定 512²。 |
| Body 中性灰 | 身体 ROI 512×512 | `MaskedBodyStudent`；RGB＋同坐标 combined body m；缓存必须保留推理时同一份 m，使用独立饱和比率。 |
| Eye 去红血丝 | 每只眼单独 ROI 256×256 | `StudentEndpointModel.prepare_masked`，preset `eye_hxs`；RGB3＋外部眼白 allow / iris protection，禁止把整脸当单眼输入。 |

ROI 尺寸是本次接入合同。Face / Eye 索引的动态轴数值探针列出 256²、320×384，来源正文另记录 Face 完整 512²评估；动态 shape 可运行不代表所有空间尺寸已经取得相同资格。本次已实际运行头部/身体512²及单眼256²；模型资格仍限于来源已声明的场景。

蒙版来源为 source 坐标的 `local_tone_bank`，必须映射到当前 crop，支持 crop 翻转和旋转；RGB、ROI、allow / body / face / iris mask 必须遵循同一坐标变换，再采样为网络需要的尺寸。眼睛左右 ROI 分别处理。这里使用工程语义蒙版适配，不宣称与教师原始 BodyMask producer 或原 GUI 分割逐像素等价。

当非线性 face/body 形变或 `longLegs` 启用，且五个新增项中任一程度大于 0 时，明确报不支持，防止源坐标 mask 错位。该拒绝范围仅限新增项，不扩展为旧三项或所有普通编辑的限制；新增五项全为 0 时不触发该拒绝。裁剪、翻转和旋转不属于此拒绝范围。

对于 FLW、BodyHLSmooth、BodyNG 及 masked Eye，`mask==0` 精确保留源像素；非零软 mask 已进入网络条件或目标烘焙，写回时不能再次乘软 mask，否则会二次衰减。Eye 的 `iris>0` 无条件硬保护，即便允许区非零或 iris 为很小正值也必须精确恢复源像素。只能声称对提供的保护区精确保留，不能把它解释成所有眼白分割正确。

普通项按 `source + (endpoint100-source) * d/100` 混合，输出钳制遵循各自 preset 合同。BodyNG 单独使用：

`ratio(m,d) = sat(2*m*d/100) / sat(2*m)`，其中 `sat(x)=clamp(x,0,1)`；`m==0` 直接保留 source，避免除零。

BodyNG 的 m 必须与缓存 endpoint100 使用的 m 相同，不可换成普通程度 lerp 或再乘一次 m。BodyHLSmooth 不使用该 ×2 比率；其教师原默认高频 30、低频 40 随磨皮程度 100，不能把三个业务参数都解释为 100。

## CPU / GPU 执行合同

已静态核对 `pm-ai::student_endpoint`：`new_research` 为四线程 CPU 基线；`new_accelerated` 优先 CUDA device 0，会话注册/加载失败时记录原因并回退 CPU。`PM_AI_CPU` 只要设置即强制此加速入口走 CPU；ORT 动态库由共享配置及 `ORT_DYLIB_PATH` 选择。实际推理错误向上传递，不以静默 CPU 重试掩盖 GPU 推理失败。

CUDA 使用 FP32、关闭 TF32、heuristic cuDNN、按需扩展且每 session 2 GiB arena 上限；该上限不涵盖 CUDA 自身全部分配，不作为总显存保证。provider 在首次非零推理前为空；会话标记 CUDA 也不等于所有算子均在 GPU，需实际 ORT profile 的卷积节点 placement 才能宣称 GPU 执行。五项需分别报告实际 provider、回退原因和 CPU/GPU 误差，不能沿用旧三项数据。

现有 `pm-ai` ignored 测试 `fixed_features_real_ort_python_reference` 对照真实 Python 消费者并遍历 0..100，可记录模型/report/teacher SHA、provider、逐程度误差及保护区结果。它的固定奇数尺寸探针显式允许不合资格的非512 HLSmooth 尺寸，只能作为张量/接口回归；不能替代本次头部/身体512及单眼256、真实 `local_tone_bank` 和 crop 映射的集成验收。实际CPU/CUDA和SDK运行结果见文末。

## 已知限制与不接入项

- 本批仍为有限研发候选，来源指标衡量恢复教师忠实度；不能声明原 GUI 像素等价、人工皮肤 GT 质量或通用生产资格。
- 训练数据与既有权重不变，不重训、不扩充完成模型素材。`body_skin_unify` 的 3ch、5ch 和 latent pilot 未达质量要求，不新增学生入口，不使用旧失败制品代替任何一项；该状态不否认既有传统参数的存在。
- BodyHLSmooth 的恢复核有线性 clamp / float32、采样和中间格式适配，原纹理采样、BodyMask producer 一致性尚未证明。
- 工程 mask 可能误分反光、边缘或眼白；crop 的软 mask 插值也不能被当作教师原浮点 m。保护应以最终供给的同坐标 mask 为准。
- 资源仍依赖本地模型与来源文件，索引不是可再分发模型包；蒸馏不消除教师、数据来源限制。
- 本次只做本地SDK/Electron集成；Qt、无缓存重新分析、多人遮挡全面评估、全尺寸RAW/批量导出及大图压力测试没有完成新一轮验收。完整ROI会扩大HD区域的处理范围，原尺寸导出和HD所需时间不等于缓存预览时间。
- 眼部采用现有106点ROI和量化软虹膜support，可能比训练硬标签保护更保守；本张RAW只改变32个眼部像素，不能据此宣称红血丝主观效果已充分验收。

## 实际验证证据

证据根目录：`build/runtime/student-features/`。运行使用RTX5090、CUDA/cuDNN、GPU ORT1.29；CPU参考使用已安装CPU ORT1.32。二者都与真实Python consumer对照，未修改权重或训练来源。

| 验证项 | 实际结果 | 证据 |
| --- | --- | --- |
| SDK模块 / Recipe | 13模块＋6合同测试通过；真实尺寸ignored集成测试另行执行通过 | `sdk-tests.log`、`sdk-runtime.log` |
| 端点CPU/Python | 5模型×101程度点全部通过，误差≤1e-5，零mask和保护区精确保持 | `cpu-reference/results.json` |
| 端点CUDA/Python | 5模型×101程度点通过，均为Cuda provider，最大误差5.96e-8，零mask与保护区精确保持 | `gpu-reference/results.json` |
| 固定ROI / 输出 | 512头部/身体、256单眼真实网络；五项区域与PNG导出精确等于完整SDK帧，保护区精确保持；合成语义蒙版用于确定坐标与保护合同 | `sdk-runtime/results.json`及PNG |
| 几何 | 4种旋转×水平翻转源mask采样通过；八项组合旋转后的region等于对应全帧裁片；新增形变拒绝测试通过 | 模块测试、`sdk-runtime/results.json` |
| 原三项回归 | 原三项真实ORT参考、float串联、ROI及PNG导出通过 | `legacy-regression.log` |
| 真实RAW / 实际分析 | `DSC08947.ARW`4688×7028，命中实际分析缓存，1脸1姿态；五项各100和八项各50通过，重复输出完全一致，原图精确等于zero基线 | `raw-smoke-2026-12-01T03-30-01-480Z/results.json`、`verification.json`及30张PNG |
| 前端 / 原生构建 | typecheck、25项测试、生产build、release NAPI构建及复制通过 | `ui-typecheck.log`、`ui-tests.log`、`ui-build.log`、`native-build.log` |
| 实际桌面 | Electron45.5/WebGL，原工程8项恢复100/100/100/0/0/0/0/0；身体高低频实际键盘100→0，原图6次往返像素SHA正确、效果恢复，9–91ms含双RAF与读取/哈希，无UI错误 | `desktop-audit.json`、`desktop-final.png` |
| 用户数据 | 原工程每个原有params字段逐项比较均未改变；新五项恢复零，桌面进程884312保持运行 | `user-project-before.json`、`desktop-process.json` |

示例RAW的683×1024单项预览首次/缓存NAPI调用耗时：FLW1088/40ms，肤色统一228/39ms，身体高低频157/35ms，身体中性灰146/35ms，眼部660/40ms。首次包含模型校验/初始化；缓存时间包含蒙版上下文和帧组合，不包含PNG编码。变更像素分别7159、7755、15238、36109、32。八项各50的341×512组合506/44ms，不能外推为原尺寸导出速度。

本次没有为五项重新采集逐节点CUDA profile；报告的Cuda是实际会话provider及正确性实测，不宣称所有算子都在GPU。完整ROI扩大超出产品单帧预览上限时，SDK按1024块渲染底图再拼接，保留全局坐标。实现位于`pm-sdk/src/student_features.rs`和`student.rs`。
