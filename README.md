# PixelMaster Native

原生修图工作台采用 Rust、egui、winit 和 wgpu，直接在进程内调用图像引擎。仓库根目录是原生 Cargo 工作区。旧版桌面应用、N-API、命令行、SDK 绑定及原有脚本保存在 [electron-old](electron-old/README.md)，不参与原生构建。

## 启动

在仓库根目录运行下面的命令。Cargo 会先检查源文件和锁文件，代码有变化时自动重新构建。

```bash
cargo run --release --locked
```

也可以在命令行指定图片、文件夹或一个原生工程。相对路径按启动目录解释。

```bash
cargo run --release --locked -- /path/to/photos
cargo run --release --locked -- '/path/to/项目.pmn'
```

已有构建可直接执行 `./target/release/pm-desktop`。该文件只反映上一次成功构建的代码。若要验证刚修改的功能，请使用上面的 Cargo 入口。

当前开发环境为 Linux x64。需要稳定版 Rust、C/C++ 编译工具、CMake、pkg-config、LibRaw 开发文件、clang/libclang、libjpeg-turbo、Vulkan 驱动和可用图形会话。建议安装 fontconfig 与 Noto Sans CJK 中文字体。文件对话框优先使用系统门户，Linux 也可使用 Zenity。首次构建需要能获取锁文件中的 Rust 依赖。未进行其他桌面平台的交付认证。

### 人像美颜

“祛除瑕疵”按痘印与体表瑕疵、眼周与面部纹路、颈部下颌与胡须排列。点击名称右侧的箭头可展开细项。组复位恢复全部子项的默认值，包括祛痘、祛斑的 100；不改变其他分组。瘦脸及其左右微调在“面部重塑 → 脸型”。

普通构建只接受发布清单中已批准的模型。已具备本地精修权重和配套报告的开发者可运行：

```bash
cargo run --release --locked --features local-retouch
```

此选项额外启用 [本地开发清单](config/local-retouch.json) 中逐项锁定的模型与导出报告，默认从 `ml/exports/retouch/` 读取。`PM_RETOUCH_MODELS` 指向包含 `retouch/` 的父目录。不会自动下载；缺项、摘要或报告不符会显示为不可用。开发清单不是商用或再分发授权，不进入发布包。

“祛斑祛痘”使用多头模型 `blemish_multihead`，可分别调整祛痘、祛斑与质感保留。“祛斑祛痘（早期训练）”使用独立模型 `blemish`。两者可单独使用或叠加，各自保存强度，缺少其中一个时不会自动切换到另一个。

### 构建与发布

[CI](.github/workflows/ci.yml) 从根目录构建 `pm-desktop`。Linux 可用 `python3 scripts/package-linux.py dev-local` 生成原生候选包和校验和。发布流程见 [release.yml](.github/workflows/release.yml)，不打包本地模型、ONNX Runtime 或用户工程；需单独准备对应资源。网站仍由独立的 Pages 工作流发布。

## 工作流程

1. 从项目库新建项目，或拖入照片、目录。项目只记录原片路径，移动或删除原片会影响后续读取。顶部的房屋图标返回项目库，胶片条左端的加号可继续导入。
2. 在图库中筛选、评星、标记入选或淘汰。双击照片进入精修。用 Ctrl 或 Shift 选择多张照片。同步之前确认目标数量，只有一张照片时不能同步。
3. 右侧选择全图调色或局部调色。拖动滑杆，点击数值输入，双击名称或滑杆复位。曲线可加点和拖动，右键移除中间点。点颜色取样从当前渲染结果获取颜色。
4. 在局部调色中新建自定义蒙版，使用画笔、线性、径向、亮度或颜色范围。添加、减去、交集控制组件组合。`O` 切换红膜，`[` 和 `]` 改变画笔大小。每张照片至多保留 8 个自定义蒙版。
5. 左上切换液化、修复、图章。图章先在原片取样，再在目标区域涂抹。Alt 点击重新取样。修复支持污点与修补画笔。液化支持推挤、左推、平滑、旋转、收缩、膨胀、重建、冻结和解冻。笔触完成后提交，工具面板底部可确认或取消。单张图修复和图章累计达到 256 笔会提示上限。
6. 画布滚轮以指针为中心缩放，空格拖动画面，左下选择缩放比例。右下按住原图或启用分屏，拖动分界线查看同一位置。分屏对比时先退出对比再绘制。
7. 保存项目后可从项目库重开。导出范围包括当前、已选、全部，默认保存在每张原片旁的 `pixelmaster_export/` 文件夹。可指定其他目录。重名自动编号，导出过程中可取消，已完成的文件保留。JPEG、PNG、TIFF 和 HDR EXR 有不同的位深与编辑限制，EXR 需要启用 HDR 且满足引擎条件。

### 工程、同步和相机配置

顶栏工程下拉可直接切换项目。图库和精修共用底栏多选，方向键按当前视图的可见顺序导航。按 `Ctrl + Shift + S` 选择已选照片、当前照片之后或全部照片，勾选全局调色、曲线或两者。源照片不计入目标。单独选择“同步到选中照片”不会扩大为整个项目。

RAW 照片在“相机配置文件”中导入本机 DCP 或扫描目录。配置路径随照片编辑记录保存，项目不嵌入 DCP 文件。跨图同步不复制外部路径。预览无法恢复时可在错误提示中清除 DCP。保存预设会刷新打开的列表；删除预设需单独确认。

### 局部人物与背景

进入“局部调色 → 主体”后，程序在本机识别人物。选择所有人或某个人，再选整个人、皮肤、头发或衣物等区域。“其他”提供背景和明暗范围。按 `O` 核对红膜，尤其要检查人物交叠和衣摆。界面最多显示四个单人按钮，编号只适用于当前照片，不代表跨照片身份。

蒙版列表中可以返回全图，也可通过 AI 图层右侧菜单转为可编辑蒙版，再用画笔增减。转换占用一个自定义槽。液化保护支持人脸、五官、人物和背景；液化面板的按住对比只临时去掉液化变形。

本机基础识别使用 [模型清单](config/model-manifest.json) 中的五个文件，不启动美颜。默认优先取可执行文件旁的 `models/` 目录，否则取仓库根目录的 `models/`。Linux 目录结构如下：

```text
pretrained/face/scrfd_2.5g_bnkps.onnx
pretrained/face/landmark_2d106.onnx
pretrained/face/yolov8n_pose.onnx
custom/face_parsing_segnext22_det_v2.onnx
custom/body_parsing_v5_base.onnx
onnxruntime-gpu/lib/libonnxruntime.so 及其配套动态库
```

`PM_MODELS` 可单独指定权重根目录，`ORT_DYLIB_PATH` 指向运行库文件。`PM_AI_CACHE_DIR` 可覆盖默认的 `$XDG_CACHE_HOME/pixelmaster-native/ai/`（未设置 XDG 时使用 `~/.cache/pixelmaster-native/ai/`）。识别失败时悬停红字查看原因，补齐文件后重试。没有依赖识别的编辑时，仍可切到“自定义”手绘。已有语义调整的工程在重开和导出时需要恢复识别结果，不能用手绘回退替代原效果。

### 构图调整

点击右侧裁剪图标或按 `C`。在完整照片上拖动边框和四角改变尺寸，在框内拖动平移选区。框外旋转手柄可拉直画面，画线拉直按接近水平或垂直的方向校正。比例预设和自定义宽高只约束长宽比，不做固定 DPI 的冲印重采样。右栏显示确认后的原始像素尺寸。自动校正依据画面线条估计，线条不足时可手动调整。

按 `Enter`、再次按 `C`、双击框内或点击确认提交一步历史；`Esc` 或取消放弃本次修改。切换照片、离开构图页、保存和导出会先确认当前构图。自动校正期间可取消，不会把过期结果应用到下一张照片。

| 快捷键 | 作用 |
|---|---|
| Ctrl + O | 添加图片 |
| Ctrl + S | 保存工程 |
| Ctrl + Z / Ctrl + Shift + Z | 撤销 / 重做 |
| Ctrl + 0 | 适应窗口 |
| Ctrl + 1 / Ctrl + 加号 / Ctrl + 减号 | 原始尺寸 / 放大 / 缩小 |
| Ctrl + Shift + S | 同步配置 |
| E | 在全局影调区聚焦曝光滑杆，左右键每步 0.01 EV |
| Ctrl + E | 导出 |
| 按住 `\` | 查看原图 |

## 工程与隔离

开发入口：[照片会话与工具接入](docs/technical/ui-sessions.md)。文档说明切图时保留和丢弃的状态、手工工具与构图的确认和取消语义，以及工具注册、历史和预览路径。

- `Cargo.toml` 和 `Cargo.lock` 属于原生工作区，`target/` 存放其构建产物。所有本地库都在 `rust/` 下，默认构建目标为 `pm-desktop`。
- 默认工程库为 `~/PixelMaster Native/`，原生工程后缀为 `.pmn`，旧 `.pmp` 在本程序中不打开。预设归原生工程库，GPU 缓存默认位于 `$XDG_CACHE_HOME/pixelmaster-native/gpu/` 或 `~/.cache/pixelmaster-native/gpu/`。不要让多个进程同时保存同一份工程。
- 保存时写入同目录临时文件，同步完成后替换目标文件。新格式带独立版本与摘要头，项目列表读取封面路径和张数即可。正文通过 zstd 无损压缩并带校验，单个工具快照原始长度上限为 64 MiB，工程正文解压上限为 1 GiB。工具状态保留实际液化场和修复笔触。保存前请留意未保存标识和失败提示。
- `rust/pm-desktop/src/app/` 负责窗口、选择和交互。`render.rs` 管理预览会话和请求代次，`canvas.rs` 管理显示与缩放，`adjust/`、`masks/`、`tools/` 分别负责具体编辑操作。`library/` 负责项目读写与导入，`export/` 使用单独的后台会话和提交时的编辑快照。
- 默认在支持 Immediate 的窗口优先立即呈现，可能出现撕裂。需要同步显示时使用 `PM_DESKTOP_VSYNC=1 cargo run --release --locked`，程序优先选择 Mailbox，不支持时使用 FIFO。
- `PM_DESKTOP_TRACE=1 cargo run --release --locked` 可查看实际窗口的计时。`[direct]` 表示同设备纹理直出，`[display]` 记录窗口交换链提交和 `present()` 返回耗时，`[gpu-done]` 是同一 `seq` 的 GPU 完成回调观测值。`[preview]` 和 `[present]` 分别是后台帧准备与界面接收，并不表示显示完成。以上均未测量物理屏幕发光时间。
- 全图及已缓存的区域 SDR 调整复用 GPU 纹理，拖动和定稿使用同一视口分辨率。全图直方图在定稿后异步读回 4 KiB 统计数据，区域不覆盖全图统计。只有液化笔触的全图调色拖动可在 GPU 上预览变形，松手后恢复精确合成。大图区域缓存未命中、图章、修复、分屏、HDR 等仍使用合成路径。`PM_DESKTOP_RGBA=1` 可用于对照相同配方的画面。

[第一期验收记录](docs/technical/phase-one.md) 说明当前实测范围与待验项目。美颜和 AI 创意没有纳入第一期。项目沿用 [GPL 许可](LICENSE)，相关 [算法](docs/technical/licenses/algorithm-MIT.txt) 和 [Lucide 图标](docs/technical/licenses/icons-ISC.txt) 的许可单独列出。
