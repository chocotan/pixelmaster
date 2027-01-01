# 桌面端自动验收

在仓库根目录执行。运行器创建独立目录 `ml/qa/desktop_acceptance/runs/<run_id>/`，每组结束更新 `report.md`，最终生成可离线筛选的 `report.html`。优先检查失败、缺证据和待复核条目。展开每档可以看同图对照及放大差图。需要机器读取时使用 `report.json` 和 `coverage.json`。

## 常用操作

```bash
python3 scripts/qa.py fast
python3 scripts/qa.py daily
python3 scripts/qa.py full --app "dist/PixelMaster-版本-linux-x64.AppImage"
```

最后一行中的版本替换成实际文件名。只复现某一类问题时可直接选择对应组。

```bash
python3 scripts/qa.py sliders --fields face_slim face_slim_left face_slim_right
python3 scripts/qa.py shape --only face_slim cheeks dianxiaba shouxiaba facial_preset
python3 scripts/qa.py shape --only local_shape body_slim body_fluency long_legs
python3 scripts/qa.py beauty --only faceblemish wrinkle_regions
python3 scripts/qa.py products --only portrait makeupcolors delivery
python3 scripts/qa.py model-audit
```

局部命令只对所选项目出结论。第一条滑杆命令通过独立窗口操作鼠标。后四条图像命令调用工作区的真实 SDK，适合对准一个问题反复修改和复验。`model-audit` 只读核对现役模型已经留下的证据。

## 检查组

| 参数 | 检查范围 | 运行条件 |
|---|---|---|
| `inventory` | Rust 测试声明与忽略标记、已跟踪的 Python 测试、历史缺陷映射、视觉清单及产品分组 | 只盘点 |
| `fast` | 分层依赖、翻译、渲染合同、着色器、视觉指标、桌面端、多帧控件、SDK 及历史回归 | 无需私有实拍 |
| `workspace` | 所有 crate 的默认测试与 Python 组，分别记录跳过项 | 编译工具链、平台库、本机测试依赖 |
| `python` | 已跟踪的 Python unittest | 可通过 `PM_QA_PYTHON` 指定解释器 |
| `charts` | 采样、色彩、曲线、胶片、LUT、镜头、构图、蒙版、局部调色、液化、修复及交付 | 生成图卡、Vulkan |
| `window` | 两张图卡的导入、曝光、复位、撤销重做、缩放、切图、导出与回读 | Linux 独立显示 |
| `photos` | 实拍中的人像与背景、拖放一致性、分析复用、保存工程和重新打开 | 两张固定实拍、模型和独立显示 |
| `sliders` | 遍历已注册且可用的所有人像滑杆，实测依赖项、拖动、呈现、复位 | 实拍的 1536 像素预览副本、模型、独立显示、xclip |
| `portrait` | 由桌面注册表生成单开、子项、双侧、负档、开关及预设的实际配方，同图对照目标区与保护区 | 实拍与专项样本、模型 |
| `shape` | 脸颊和下颌连续性、五官方向、选人、头发轮廓、全身与局部形变、手持物和背景 | SDK 原片及独立标注 |
| `beauty` | 按功能验证肤质、祛瑕、眼牙、妆容、头发、手足、身体和衣物 | SDK 原片、独立标注和专项样本 |
| `products` | 全部产品组，包括图卡、人像、造型、美颜、追色、RAW、智能蒙版、冻结、消除、虚化、重打光和选片 | 上述素材和本机模型 |
| `runtime` | 2048 预览、1:1 局部、无损导出、曝光叠加、缓存失效顺序和时延 | 本机模型、ORT、Vulkan 和实拍 |
| `sweep` | 四张实拍逐项扫描独立滑杆，分方向和场景汇总，另查去皱分区重叠 | 本机模型与实拍 |
| `models --feature ID` | 调用 `ml/eval/unified_eval.py` 跑单模型两层验收，并核对本轮证据 | 本机模型评估环境，会写入新记录和模型库 |
| `model-audit [--feature ID]` | 只读检查本机登记的在用权重、验收集、数值、SDK 和未关闭 P0 | 已有本地模型库、资产库、统一评估记录和样本 |
| `daily` | 快速组、窗口、照片、滑杆、运行时、扫描及全部产品组 | 完整本机环境 |
| `release --app 路径` | 对同一 AppImage 做包内模型检查和真实图卡窗口回归 | Linux 完整包 |
| `full --app 路径` | 在指定包上做窗口、照片与滑杆回归，串联工作区 SDK 全组与现役模型证据核查 | 本机发布前验收 |
| `legacy-rgb` | 历史无掩码整图 ORT 对照 | 仅适用于当时的 RGB 合同 |

`cargo run --locked -p xtask -- baseline-run` 调用同一快速入口。`charts`、`shape`、`beauty`、`products` 支持 `--only`。独立运行 `window`、`photos` 或 `sliders` 可以传入 `--app`，未传时编译带 local-retouch 的 release。包内操作和源码 SDK 证据在报告中分别列出。

## 如何读结果

1. **控件清单和交互。** 桌面生成 `controls.json`，保留绑定字段、中文名、左右选项、依赖和禁用理由。`fast` 验证组件跨帧状态、数值读写、序列化和复原。`sliders` 通过只读布局与字段 ID 找到同名轨道，用系统输入操作。每项保留起始值、拖动值、恢复值和当前照片可见变化量。同一张照片难以呈现所有功能，只有在适用素材上测到效果才计入成像结果。
2. **实际画面。** 窗口在独立 Xvfb 和临时用户目录中运行。图卡窗口经尺寸对齐后，预览与 JPEG 回读的平均误差须小于 4、P95 不超过 8 色阶。实拍检查还覆盖松手、缩放、切图与工程重开。截图只覆盖采样帧，极短的闪烁仍可能漏检。
3. **效果与保护。** `portrait` 比对桌面生成的每个预期配方和实际执行记录，逐图核对 SHA。先设置必要的父级，再只改待验参数。区域响应通常要求至少 20 个像素变化达到 3 色阶。弱响应单列待复核。条件性混合可以另作数学验证，例如同一美瞳的变亮和变暗必须逐通道等于正常模式相对原图的正负两部分，且两边确有响应。原始弱响应数值仍保留。几何编辑中透明度随源坐标移动，另以同 RGB 的不透明输入检查破洞。非空间编辑逐像素核对透明度。
4. **几何专项。** 形变同时量测已知物理特征的方向和幅度、上下档连续性、网格翻折与人物隔离。瘦脸优先看两侧脸线、颌角和下巴弧度。贴脸手指允许随动，复查相对长度、剪切和位移补偿后的图像差。身体比例拉伸允许话筒和手卡平移，另测内部形状、前臂边缘、LED 屏接缝和新露出的背景。方向、数值与外观异常分别保留。
5. **专项结果。** `<组名>/checks.jsonl` 保存原始测量，`index.md` 将异常排在最前。关联组只对其测量过的对象负责。独立扫描的弱响应和零响应见 `sweep/review.md`，与已确认的必选区域失败分开。仅凭变化像素数量无法证明审美自然。
6. **模型证据。** 统一评估的模型层与 SDK 层均需通过。检查实际权重、独立 50 张样本清单及训练隔离、上游命中、有效正例、191 张实拍、静默区、硬负例、适用的直流与导出误差、成片记录和未关闭 P0。历史记录不足时列为缺证据。诊断结果不能替代现役模型记录，读取证据不会训练或部署模型。

命令失败、超时、必要资源缺失、测试名或实测项遗漏、实测硬门槛未过都会返回非零。全量 `full` 还会拦截待复核的产品项或未通过的模型证据。停用项不计入生效数。窗口指标和截图在各自子目录，缓存明细见 `performance/preview-performance.json`。报告中的秒数可能包含首次编译和设备排队时间，不能用来推断其他机器的交互帧率。

## 环境与维护

Python 3.11+、Git 和 Rust 工作区是基本要求。真实窗口另需 Linux、Xvfb、xauth、xdotool、支持 XCB 的 Pillow、NumPy、Vulkan。X11 运行时需安装 [Ubuntu / Debian 系统依赖](../../README.md#系统依赖)中的动态库，包括 `libxkbcommon-x11-0`。通过 `--images` 或 `PM_QA_IMAGES_DIR` 指定实拍目录，默认 `example-arw/test/jpg`。RAW 目录和专项验收集分别用 `PM_QA_RAW_DIR` 和 `PM_QA_EVAL_SUITES_DIR` 指定。版本化的标注只适用于对应的原图。更换样本必须复核标注和摘要。

大图需要足够的 GPU 存储缓冲区。按本机 Vulkan 枚举设置 `PM_GPU_INDEX` 和 `PM_DISPLAY_GPU_INDEX`。显示和计算设备分离时经 RGBA 回传。本机多任务可以设置相同的 `PM_QA_GPU_LOCK` 文件路径，串行运行相互竞争的渲染组。组超时默认 1800 秒，可用 `--timeout` 调整。跨目标构建可设 `PM_QA_TARGET`。历史双击问题可用 `PM_QA_LEGACY=1` 配合独立 `window --app` 复现，完整验收禁用旧布局诊断。

Linux CI 使用快速组、合成图卡窗口与 SDK 图卡。两个 GitHub Actions 工作流都通过 `--report-dir "$RUNNER_TEMP/desktop-acceptance"` 将检查输出写入运行器临时目录，只收集列明的公开图卡和报告文件。CI 的 `fast-acceptance` 保留 7 天，包含 SDK 合成图卡索引链接的 PNG。安装包单独从打包目录收集。Linux 完整包还需在上传前通过包内检查。公开 CI 不携带私有样本、模型评估集和个人缓存，Windows 与 macOS 分别执行其构建流程。

- [分组和历史回归](../../scripts/acceptance/suites.py)、[专项登记](../../scripts/acceptance/products.py)、[运行入口](../../scripts/qa.py) 与 [结果索引](../../scripts/acceptance/evidence.py) 共同定义验收流程。
- [实际窗口](../../scripts/acceptance/window.py) 与 [逐滑杆驱动](../../scripts/acceptance/sliders.py) 使用只读 `PM_QA_LAYOUT=1` 观察真实交互，不直接写参数。
- [产品验收程序](../../rust/pm-sdk/tests/products.rs) 只编译一次。运行器将编译产物、程序摘要和 libtest 清单绑定到本轮，逐组用精确用例名启动新进程。[公共助手](../../rust/pm-sdk/tests/acceptance/mod.rs) 负责真实预览和证据写入。
- 依赖模块私有接口的单测留在原 crate。新增产品用例应登记到对应分组，按同图、同强度、同阈值保存修前与修后证据。本机实拍与报告不加入仓库。
