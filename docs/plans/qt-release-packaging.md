# Qt Linux 本地发布与验证

范围：普通源码工程构建，只处理 Linux Qt 发布脚本、外置模型、运行依赖和安装布局。发布产物包含 Qt 应用、原生 engine/AI 库、Halide workers、ONNX Runtime 和许可证，不包含模型、私钥、源码或构建缓存。

## 最终源码冻结后打包

先完成 Qt 源码测试，再运行以下命令。脚本默认调用现有 `scripts/build-qt.sh`；父任务已经完成最终增量构建时，可设置 `PM_QT_PACKAGE_SKIP_BUILD=1`，防止同时改动同一构建目录。

```bash
PM_MODELS="$PWD/models" \
PM_QT_BUILD_DIR="$PWD/build/qt-pixcake" \
PM_QT_PACKAGE_SKIP_BUILD=1 \
scripts/build-qt-package.sh
```

默认创建全新 `build/pixelmaster-qt-release-<UTC时间>-<PID>/`。可通过 `PM_QT_RELEASE_DIR` 指定一个**尚不存在**的目录，存在则退出 2，不覆盖旧包或运行目录。不要把它设成 `build/qt-pixcake-stage`。`PM_BUILD_ROOT` 和 `PM_WORKER_DIR` 沿用已有脚本约定。打包不会安装到系统、注册用户 desktop 入口或操作现有用户进程。

发布输出：

- `pixelmaster-qt/`：可独立于源码目录解压运行的应用树。
- `pixelmaster-qt-linux-x86_64.tar.gz`：同一应用树的归档；架构名称随本机变化。
- `pixelmaster_0.1.0_amd64.deb`：`/opt/pixelmaster/` 应用树、`/usr/bin/pixelmaster-qt` 链接及 `/usr/share/applications/pixelmaster.desktop`；版本和架构由构建缓存及 dpkg 取得。
- `SHA256SUMS`、`verification/result.json`、`verification/app.log`、`verification/loader.*`、`shlibdeps.txt` 和 `shlibdeps.log`：完整性、启动与依赖证据。

## 布局及依赖

应用为 `bin/pixelmaster-qt`；engine/AI 为 `lib/libpm_engine.so`、`lib/libpm_ai.so`。安装时由现有 CMake 规则把应用 RUNPATH 改为 `$ORIGIN/../lib`，验证拒绝绝对路径、空路径项和源码目录 RPATH。AI 使用 QLibrary 的应用相邻 `../lib` 候选；验证必须在 LD_DEBUG 的 `calling init` 记录中找到 staging 内的 engine 和 AI。

ORT 位于 `bin/onnxruntime-gpu/lib/`，验证不设置 `ORT_DYLIB_PATH`，必须观察到此目录中的 `libonnxruntime.so` 被加载。ORT CPU 核心被包含，CUDA/TensorRT provider 动态库也包含；GPU 模式仍需要宿主的驱动及相匹配的 CUDA/cuDNN/TensorRT SDK。应用和 workers 的强制 ELF 依赖必须全部可解析；可选 GPU provider 的 SDK 依赖写入 `NATIVE-DEPENDENCIES.txt`，不要求无 NVIDIA SDK 的主机强制安装 TensorRT。

workers 位于 `bin/`。验证清除 `PM_HALIDE_WORKER` 等继承覆盖值，使用产品本身的 CUDA → OpenCL → CPU 自动选择，观察 `/proc/<child>/exe` 的 memfd worker，并把执行中的字节 SHA256 与发布目录里的 worker 比对。

宿主仍需提供 Qt 6 Core/Gui/Widgets/Concurrent/Svg、Qt 平台插件、LibRaw、glibc、libstdc++ 和图形库。**tar 不是包含系统 Qt/glibc 的通用 AppImage**。`NATIVE-DEPENDENCIES.txt` 记录包内 ELF 的 NEEDED 和 GLIBC/GLIBCXX 版本要求；最终发行版兼容性需要在目标系统构建和验证。

桌面文件使用 `Exec=pixelmaster-qt %F` 和通用 `applications-graphics` 主题图标。deb 提供对应 PATH 链接；tar 可直接调用 `bin/pixelmaster-qt`，手工使用桌面文件时需要自行把它加入 PATH。

## 模型与许可证

约 18 GB 模型保留在外部，通过 `PM_MODELS=/absolute/path/to/models` 指定，打包和验证不会复制它们，也不创建指向模型目录的包内符号链接。只带入 `config/model-manifest.json` 至 `bin/model-manifest.json`。

`share/licenses/pixelmaster/` 包含与 GPUI 相同的 Lightcraft MIT notice，并附带 Lucide ISC、Halide 和 ONNX Runtime LICENSE/ThirdPartyNotices。Halide AOT 构建清单保留在现有 CMake 安装位置。ORT 头文件、CMake 和 pkg-config 开发文件会从独立 staging 中删除。

## Arch 上的 Debian 限制

本机有 `dpkg-deb` 和 `dpkg-shlibdeps`，但并无完整 Debian 包数据库。实际扫描报错：

```text
dpkg-shlibdeps: error: no dependency information found for /lib/libraw.so.25
```

默认情况下，扫描失败会返回非零；已通过验证的 tar 和错误日志留在新目录供检查。不要用忽略缺失依赖的选项伪造成功。

确需在 Arch 上制作本地解包测试 deb 时，可显式传入 `PM_DEB_DEPENDS`。只有扫描失败时才使用该值，发行构建应在目标 Debian 系统使用自动扫描。手工 Depends 不代表对应包名或版本在 Debian 仓库中存在：本机 Qt 6.11.2、LibRaw 0.22.2（SONAME 25），engine 及宿主 QtGui 实际要求 GLIBC_2.43，不能宣称兼容常见较旧 Debian/Ubuntu。

本地测试使用：

```bash
PM_MODELS="$PWD/models" \
PM_QT_BUILD_DIR="$PWD/build/qt-pixcake" \
PM_QT_PACKAGE_SKIP_BUILD=1 \
PM_DEB_DEPENDS='libc6 (>= 2.43), libstdc++6 (>= 16), libgcc-s1, libraw25 (>= 0.22.2), libqt6core6t64 (>= 6.11.2), libqt6gui6 (>= 6.11.2), libqt6widgets6 (>= 6.11.2), libqt6concurrent6 (>= 6.11.2), libqt6svg6 (>= 6.11.2), qt6-qpa-plugins (>= 6.11.2), libglx0, libopengl0' \
scripts/build-qt-package.sh
```

此模式在发布目录写 `DEBIAN-NOT-QUALIFIED.txt`，并在 deb 内写 `/usr/share/doc/pixelmaster/BUILD-QUALIFICATION.txt`。这是显式声明依赖的本地构造包，未经 Debian 解析安装认证。

## 重复验证解压包

```bash
mkdir /tmp/pixelmaster-unpack-unique
tar -xzf /path/to/pixelmaster-qt-linux-x86_64.tar.gz -C /tmp/pixelmaster-unpack-unique
PM_MODELS="$PWD/models" scripts/verify-qt-package.sh \
  /tmp/pixelmaster-unpack-unique/pixelmaster-qt \
  /tmp/pixelmaster-evidence-unique
```

deb 可用 `dpkg-deb --extract <包> <全新目录>`，再验证 `<全新目录>/opt/pixelmaster`。这是不需 root 的安装布局/解包运行验证；未执行 `dpkg -i`，也没有写系统目录或注册桌面入口。

验证器使用新建隔离 HOME/XDG 目录、96×64 彩色 PNG 输入（文件名含空格）、`--adjust 0 12 --export <含空格JPEG路径> --grab <PNG路径>`。通过 argv 数组直接启动，不经过 shell 拼接；检查退出 0、PNG 截图格式及大小、JPEG 完整首尾标记和 96×64 尺寸、真实动态库加载位置、worker 字节和模型/密钥/源码/缓存排除。错误返回非零，证据目录必须是新的。超时只终止验证器自己启动的应用子进程。

## 已执行的私有 staging 测试

测试目录：`build/pixelmaster-qt-release-stagingtest-artifacts-20261102T102615Z/`。这批产物来自打包子任务运行时的已存在构建，**未等待父任务最终源码冻结，不能作为父任务最终构建完成的证明**。

- `verification/result.json`：安装 staging 启动退出 0，JPEG 96×64，截图有效，staged engine/AI/ORT 全部实际加载。
- `verify-tar/result.json`：从实际 tar 解压到另一路径后同样通过。
- `verify-deb/result.json`：从实际 deb 解包到另一路径后同样通过。
- 三次验证均自动选用 CUDA worker，memfd 字节 SHA256 与包内 CUDA worker 相符。
- `.deb` 保存了上述手工 Depends 及未认证标记；`shlibdeps.log` 保存了真实 Arch 扫描错误。
- 用户已有 PID 1431016 未受操作。

未执行系统安装、桌面注册、跨发行版兼容认证或 CPU/OpenCL 专项回退覆盖。

## 中间冻结产物（后续审查修复前）

初次 editing/crop/presets/batch/boundaries 通过后执行过打包及两种归档的解包验证。这批产物早于立即导出/蒙版hook/批导草稿、快捷键与模型集合缓存修复，**不能作为最终源码发布包**。中间目录为 `build/pixelmaster-qt-release-20261102T102829Z-1542763/`，冻结时间 `2026-11-02T10:28:30Z`，基础 git HEAD 为 `99fb623a8339f7588661e73f6d8a67ad106c5913`，工作树有尚未提交的源码改动；完整逐文件源码 SHA256、tracked diff SHA256 及打包 runtime SHA256 保存在外部证据 `BUILD-IDENTITY.txt`。

| 项目 | 字节数 | SHA256 |
| --- | ---: | --- |
| `pixelmaster-qt-linux-x86_64.tar.gz` | 218466367 | `159a38742c3539aed8ec313a30876762ef9e32bae16f489f3519c14c9772e4e7` |
| `pixelmaster_0.1.0_amd64.deb` | 189167164 | `b44f72f63b3ed77d810e9e5641230183af008fb7e490a203b0e115b381e6d0a0` |
| `bin/pixelmaster-qt` | — | `0c369549fe29272c33b060da19cffa1a9080e74f580e3dcf08debc7b26ff133d` |
| v31 CUDA worker | — | `d5085d009cf0c944620f6f189e51a46148546446435b8a8b4ffa910018c4765d` |

`verification/result.json`、`verify-tar/result.json`、`verify-deb/result.json` 三份报告全部退出 0，app 哈希一致、JPEG 为 96×64、PNG 截图有效、动态加载库来自各自 staging/解包目录。实际 memfd worker 与所选 `build/backend-workers-v31/` 文件哈希一致，没有选择性能实验 worker。models 始终通过外部 `PM_MODELS` 传入。

本次 deb 使用上文显式 Depends，Arch 的 dpkg 扫描失败记录及未认证标记均保留。`NATIVE-DEPENDENCIES.txt` 给出包内 ELF 所需 ABI；本机组件为 glibc 2.44 开发快照、gcc-libs 16.2.1、Qt 6.11.2 和 LibRaw 0.22.2，原生 engine 和系统 QtGui 的实际 ELF 符号版本包括 GLIBC_2.43。该包不能被称为已通过 Debian 系统安装验证。

中间版本的 PNG 扩展名导出检查位于 `png-export-case/result.json`，当时 `--export export.png` 错误生成JPEG。**该问题已在后续共享导出入口修复**：仅允许 `.jpg` / `.jpeg`，其它扩展名返回失败且不创建伪装文件；真实Qt回归已覆盖。PNG输入及 `--grab` PNG界面截图继续支持。最终发布必须包含此修复。

负向检查同时确认：缺少 Qt install rules 返回 2，缺少 packaged app 的验证返回非零并指明文件名；shell 语法检查通过。原用户PID1431016保持运行。

## 最终 v32 发布

源码已提交为 `4c4969de8bf6b1039c780a1f648912d3b08f0768`，冻结目录 `build/pixelmaster-qt-release-final-v32/`，时间 `2026-11-02T11:09:44Z`。`BUILD-IDENTITY.txt` 的tracked源码diff SHA为SHA256空串，包来自已提交源码；发布说明后续补充不改变运行文件。

| 产物 | 字节数 | SHA256 |
|---|---:|---|
| `pixelmaster-qt-linux-x86_64.tar.gz` | 218580439 | `9eb4eb2493fb54119894f02d099c03054e7fcaa9e71439bb28a1da91dde6df81` |
| `pixelmaster_0.1.0_amd64.deb` | 189336568 | `21772f67119c14887c19f2f6d283e7205cf3524c4afe1b2a2300b7f03f0a8b7a` |
| `bin/pixelmaster-qt` | — | `e566e1f380b3d8deae2f6322a89ad3f7ab11f3d566a81fc614d2692737d7d031` |
| CUDA v32 worker | — | `8a0d2d40439ca6f8c81a02d4a1fb93760e6f118484409ebfa7c28408e07927c4` |

`verification/`、`verify-tar/`、`verify-deb/` 均实际启动退出0、导出96×64 JPEG、生成PNG截图；应用hash一致，engine/AI/ORT来自相应发布目录，实际执行的memfd worker与v32文件一致。未使用worker或ORT环境override。最终包额外验证 `--export rejected.png` 返回3，且没有生成错误扩展名文件。

deb仍是Arch宿主上显式依赖的本地构造包，有未认证标记，未执行Debian系统安装。GLIBC_2.43和Qt/LibRaw等依赖限制不变。OpenCL只构建验证，当前机器runtime不可用；CPU已独立执行Qt编辑像素回归。

最终发布目录的应用已另行启动实际RAW裁剪界面；原用户进程保持运行。分发包不包含原模型/keys/明文配置/未启用实验模块。
