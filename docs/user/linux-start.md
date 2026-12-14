# Linux 构建与启动

当前交付面向 Linux x86-64。桌面端使用 Electron / React，图像渲染默认由 Rust / wgpu 通过 Vulkan 执行，模型推理默认 Auto。需要可用的 Vulkan 设备和驱动；`PM_AI_CPU=1` 仅切换推理，不提供 CPU 图像渲染。其他操作系统尚未验证。

## 构建

在仓库根目录操作。准备 Rust stable、Node.js 22+、pnpm 10+，以及系统构建依赖。Ubuntu / Debian 可安装：

```bash
sudo apt install python3 build-essential libjpeg-dev liblcms2-dev zlib1g-dev libclang-dev libturbojpeg0-dev pkg-config
python3 scripts/prepare-libraw.py
pnpm --dir electron install
pnpm run build
pnpm dev
```

`pnpm run build` 构建 Rust N-API 插件及桌面端，`pnpm dev` 启动构建后的应用。基础调色、裁剪和导出不要求先加载 AI 模型；涉及人物分析、精修或 RAW AI 降噪时，需要对应模型及可加载的 ONNX Runtime 动态库。

## 外部模型与运行库

源码不附模型权重。模型获取与授权见[模型说明](models-and-licenses.md)，按模型包目录结构配置，不要只将文件移到同一层。

启动脚本接受以下环境变量；未设置时使用右侧仓库内默认路径：

| 变量 | 用途 | 默认路径 |
|---|---|---|
| `PM_MODELS` | 分析等模型根目录 | `models/` |
| `PM_RETOUCH_MODELS` | 精修导出根目录，其下包含 `retouch/` | `ml/exports/` |
| `ORT_DYLIB_PATH` | ONNX Runtime 动态库文件 | `build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0` |

可通过外部绝对路径启动：

```bash
PM_MODELS=/data/pixelmaster/models \
PM_RETOUCH_MODELS=/data/pixelmaster/exports \
ORT_DYLIB_PATH=/opt/onnxruntime/lib/libonnxruntime.so \
pnpm dev
```

路径需要指向已存在且与运行环境匹配的文件；应用不会在启动时自动下载模型。Vulkan 可用不代表 CUDA 依赖完整。用 `ldd build/onnxruntime-gpu/lib/libonnxruntime_providers_cuda.so` 核对当前包需要的动态库主版本和缺失项。不要用 CUDA 12 的库冒充 CUDA 13。

SDK 可显式传入 `modelsDir`、`retouchModelsDir`、`ortLibrary`、`renderBackend: 'wgpu'` 和 `backend: 'cpu'`；`backend: 'auto'` 仍受推理提供程序校准与资源预算约束，不保证可用。接入方式见 [SDK 文档](../../sdk/README.md)。

## 启动问题

- 原生插件缺失：先完成 `pnpm run build`，确认构建无错误。
- 首次渲染失败：检查 Vulkan 设备、驱动及资源预算；配置推理 CPU 无法替代 Vulkan。
- AI 功能提示模型或动态库缺失：检查上述路径、模型包目录及文件完整性，并查看功能返回的错误或警告。

返回[文档索引](../README.md)。
