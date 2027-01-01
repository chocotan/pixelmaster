# 附录：Windows 源码构建、GNU 链接修复与 GPU 后端说明

> 适用环境：Windows 11 x64、Rust 1.100.0、WGPU 24.0.5 / NAGA 24.0.0、LibRaw 0.22.3。
> 验证机型：NVIDIA GeForce RTX 4060 Laptop GPU + Intel RaptorLake-S 核显。

本附录整理贡献者在上述配置的 Windows 11 开发机上遇到的两个问题。GNU 工具链的链接问题只涉及该工具链。DX12 着色器的编译结果还受后端、驱动和系统编译器影响，与构建所用的 Rust 工具链分开验证。

---

## 1. 官方路径（MSVC，推荐）

README 列出的 Windows 依赖：Visual Studio C++ 构建工具、LLVM（`libclang`）、CMake、NASM 与 LibRaw，
并设置 `LIBRAW_DIR`、`LIBCLANG_PATH`。CI 参考实现见
[`.github/actions/setup-desktop/action.yml`](../../.github/actions/setup-desktop/action.yml)：
LibRaw 使用官方 `LibRaw-0.22.3-Win64.zip`（SHA-256 `4e2213a0b10e32199a30b9114a61376cdb40f94df861262b4a6dca659701276b`）。

```powershell
$env:LIBRAW_DIR   = '<LibRaw-0.22.3 SDK 根目录>'
$env:LIBCLANG_PATH = '<libclang.dll 所在目录>'
cargo build --release --locked --features local-retouch
```

该路径不触发第 2、3 节描述的问题。

---

## 2. 无管理员权限时的 GNU 工具链路径

当 VS Build Tools 的 C++ 工作负载无法安装（UAC 提权不可用）时，可用已安装的 Rust
`x86_64-pc-windows-gnu` 工具链，配合 zip 内置的 **zig cc** 作为 C/C++ 编译器。
以下组件可全部免管理员安装（`pip` 与普通解压）：

| 组件 | 获得方式 |
|---|---|
| `cmake`、`libclang`、`ninja`、`ziglang` | PyPI 包（`zig` 自带 MinGW 头文件与 `dlltool`/`ar` 子命令） |
| NASM | winget 或官方安装包 |
| LibRaw 0.22.3 Win64 SDK | 官方 zip，解压后 `include/`、`lib/`、`bin/` 布局需与第 1 节一致 |

构建环境（路径按本机实际值替换）：

```text
LIBRAW_DIR=<LibRaw-0.22.3 SDK 根目录>
LIBCLANG_PATH=<site-packages>/clang/native
BINDGEN_EXTRA_CLANG_ARGS=-target x86_64-pc-windows-gnu -isystem <site-packages>/ziglang/lib/include
  -isystem <site-packages>/ziglang/lib/libc/include/any-windows-any
  -isystem <site-packages>/ziglang/lib/libc/include/generic-gnu
CC=<wrapper>/zigcc.exe      CXX=<wrapper>/zigcxx.exe
AR=<wrapper>/ar.exe         RANLIB=<wrapper>/ranlib.exe
CC_x86_64_pc_windows_gnu=<wrapper>/zigcc.exe
CXX_x86_64_pc_windows_gnu=<wrapper>/zigcxx.exe
AR_x86_64_pc_windows_gnu=<wrapper>/ar.exe
TURBOJPEG_SOURCE=vendor
CMAKE_GENERATOR=Ninja
CMAKE_POLICY_VERSION_MINIMUM=3.5
```

`PATH` 需包含 `cargo`、包装器目录、`ninja`、NASM 与 LibRaw `bin`。自行准备包装器时注意：

1. **zig 目标三元组**：`cc-rs` 传入 `--target=x86_64-pc-windows-gnu`，zig 只接受
   `x86_64-windows-gnu`（否则报 `UnknownOperatingSystem`）。包装器需做该转换，
   并让 `zigcc.exe` / `zigcxx.exe` / `zigar.exe` / `zigranlib.exe` 分别转发到 `zig cc/c++/ar/ranlib`。
2. **`llvm-ar.exe` / `llvm-ranlib.exe`**：zig 报告的编译器是 Clang，CMake 在 Clang 模式下
   只查找这两个名字，需各提供一份包装器副本（内容同 `ar/ranlib`）。
3. **`dlltool.exe`**：Rust 工具链自带的 GNU `dlltool` 会尝试启动 `as.exe`（self-contained 中不存在），
   以 `CreateProcess` 失败退出；用一个调用 `zig dlltool <args>` 的转发器放到 `PATH` 前置即可。
4. **Ninja**：`cmake-rs` 在检测到 GNU 工具链但找不到 MSYS/MinGW `make` 时报
   `no valid generator found for GNU toolchain; MSYS or MinGW must be installed`；
   设置 `CMAKE_GENERATOR=Ninja` 即可（turbojpeg-sys 的 CMake 构建会用到）。
5. 仓库的 `.cargo/config.toml` 使用 `jobs = 4`，可按机器调整 `CARGO_BUILD_JOBS`。

```powershell
cargo +1.100.0-x86_64-pc-windows-gnu build --release --locked --features local-retouch
```

---

## 3. rust-lld 丢失 raw-dylib 导入描述符（GNU 构建专属）

### 3.1 症状

- exe 启动即退出或进入模型/AI 路径后闪退，事件日志为
  `Faulting module name: unknown ... Exception code: 0xc0000005`，
  `Fault offset` 指向一个落在镜像 `.idata` 节内的低地址（如 `0x632e1bc`）。
- 崩溃转储中异常信息为 `[8, <address>]`（execute AV），即进程跳到 `.idata` 中的
  hint/name 记录执行。
- 受影响的调用示例：`oleaut32!GetErrorInfo`（存在 `windows-rs` 错误路径）、
  `kernel32!GetSystemTime`（模型/分析路径）。

### 3.2 根因

出现问题的 Rust 1.100.0 GNU 构建使用 rust-lld。该样本链接 raw-dylib 导入时，
rust-lld 生成了 ILT/IAT 槽位却没有发出对应的 `IMAGE_IMPORT_DESCRIPTOR`，Windows 加载器
因此从未解析这些 IAT 槽位（仍保存 hint/name RVA）。观察到的孤儿导入组：

| DLL | 函数 |
|---|---|
| `oleaut32.dll` | `GetErrorInfo`、`SetErrorInfo`、`SafeArrayPutElement` |
| `kernel32.dll` | `FlushViewOfFile`、`HeapCompact`、`HeapCreate`、`HeapDestroy`、`HeapSize`、`HeapValidate`、`GetNativeSystemInfo`、`GetSystemTime`、`GetSystemTimeAsFileTime`、`GetTickCount` |

### 3.3 检查并生成修复副本

只对自己构建的未签名 x86-64 GNU 可执行文件使用 [链接检查脚本](../../scripts/patch-gnu-imports.py)。脚本只处理表中已知的两组符号。它会拒绝未知归属、不完整的导入组、不足或已有数据的填充空间，以及已签名、已绑定或布局不支持的文件。

先检查本机构建结果。显式使用目标三元组时，按 Cargo 的实际输出路径调整变量。

```powershell
python -m pip install pefile==2024.8.26
$exe = "target/release/pm-desktop.exe"
python scripts/patch-gnu-imports.py --check $exe
```

检查退出码 0 表示没有发现目标问题，1 表示需要修复，2 表示检查失败。仅在上一步返回 1 时执行以下命令。输出位置必须支持硬链接，并使用尚不存在的文件名。

```powershell
$fixed = "target/release/pm-desktop.fixed.exe"
python scripts/patch-gnu-imports.py $exe --output $fixed
if ($LASTEXITCODE -ne 0) { throw "GNU import repair failed" }
python scripts/patch-gnu-imports.py --check $fixed
if ($LASTEXITCODE -ne 0) { throw "GNU import verification failed" }
& $fixed --check-models
```

脚本在内存中补齐缺少的描述符和导入查找表，必要时移动原查找表或 DLL 名称，然后重新解析每个既有导入组和新导入组，核对名称、IAT 地址和表项。验证成功后才生成副本。保留原文件和 Cargo 构建缓存。复查导入表只能证明静态结构满足检查，启动、模型状态和着色器仍须分别实测。

### 3.4 重新构建

每次重新链接后检查本次 Cargo 输出。旧的修复副本不会自动更新。需要强制重新链接时可选择独立的 `--target-dir`，避免改动其他构建的硬链接与缓存。

---

## 4. DX12（FXC）着色器编译不兼容与 Vulkan 方案

### 4.1 症状

打开照片后提示：

```text
预览失败 · CorePipeline pipeline validation failed: Validation Error
Caused by:
  In Device::create_compute_pipeline, label = 'S1 complete geometry'
  Internal error: FXC D3DCompile error (0x80004005):
  ...\S1 complete geometry(868,24-49): error X3003: redefinition of 'NagaRWDimensions2D'
```

### 4.2 根因

NAGA 24.0.0 的 HLSL 后端为存储纹理的 `textureDimensions()` 生成辅助函数，函数名只包含
`(class/dim/arrayed/query)`，不包含存储格式。`s1_geometry.wgsl` 同时对
`output`（`rgba16float`）与 `source_fields`（`rgba32float`）调用 `textureDimensions()`，
于是生成两个同名但参数类型不同的 `NagaRWDimensions2D`，FXC 报重定义 `X3003`。
Vulkan/SPIR-V 后端不走 HLSL，不受影响。

### 4.3 全量着色器探测结果

以下结果来自贡献者当次构建，对 `rust/pm-gpu-engine/src/shaders/**/*.wgsl` 中当时的 60 个文件、123 个 `@compute` 入口做
headless 编译探测（`layout: None` 自动布局，仅验证着色器编译）：

| 后端 | 结果 |
|---|---|
| Vulkan（NVIDIA RTX 4060） | 除 3 个 `include` 模板（`aux_warp_common.wgsl`、`s1_source_bounds.wgsl`、`s6_cosmetics.wgsl`，因缺少宿主提供的前缀标识符无法单独解析，属正常）外全部通过 |
| DX12（NVIDIA） | 除上述 3 个模板外还存在：`s1_geometry.wgsl`（X3003 `NagaRWDimensions2D`）、`aux_raw_dcp.wgsl`（X3500 `array reference cannot be used as an l-value`）、`s3_hlfreq.wgsl`（X3511 `unable to unroll loop, 83 iterations`） |

结论：在这台开发机的 NAGA 24 / FXC 组合中，测试的 DX12 路径未通过；彻底修复需要升级 NAGA/WGPU，
或逐个改写上述着色器。

### 4.4 `s1_geometry.wgsl` 的建议修复（可消除 X3003）

不再对 `source_fields` 调用 `textureDimensions()`。`encode.rs` 已通过
`GeometryParams::validate_with_halo` 保证 `source_fields` 尺寸为
`full_fields ? output : max(output - 2*halo, 0)`，因此可直接从 `output` 的尺寸推导：

```wgsl
let core_size = vec2<u32>(max(vec2<i32>(size) - vec2<i32>(2 * i32(halo)), vec2<i32>(0)));
let fields_size = select(core_size, size, full_fields);
if (full_fields || all(invocation.xy >= vec2<u32>(halo)))
    && all(core_pixel < fields_size) {
    ...
}
```

本地验证中该改动消除了 DX12 上的 X3003；但 `aux_raw_dcp.wgsl` 与 `s3_hlfreq.wgsl` 的
FXC 错误仍然存在，DX12 路径整体仍不可用，因此未把该改动作为 DX12 修复合入仓库。

### 4.5 当前可用方案：选择 Vulkan 适配器

`GpuContext::adapter_indices` 支持用 `PM_GPU_INDEX=<enumerate_adapters 下标>` 指定适配器；
Windows 默认排序（`adapter_rank` / `backend_rank`）偏好 DX12，因此需要显式指定 Vulkan 适配器。
本机在 `Vulkan | DX12 | Metal` 下的枚举顺序：

```text
0  Vulkan  DiscreteGpu    NVIDIA GeForce RTX 4060 Laptop GPU
1  Vulkan  IntegratedGpu  Intel(R) RaptorLake-S Mobile Graphics Controller
2  Dx12    DiscreteGpu    NVIDIA GeForce RTX 4060 Laptop GPU
3  Dx12    IntegratedGpu  Intel(R) UHD Graphics
4  Dx12    DiscreteGpu    NVIDIA GeForce RTX 4060 Laptop GPU
5  Dx12    Cpu            Microsoft Basic Render Driver
```

适配器索引由本机枚举顺序决定。下面只示范在当前 PowerShell 会话中选择上表的下标 0。启动前先确认本机该下标对应 Vulkan。

```powershell
$env:PM_GPU_INDEX = "0"
& $exe
```

若本次构建需要链接修复，运行 `& $fixed`。独立显示设备还可通过 `PM_DISPLAY_GPU_INDEX` 显式指定。贡献者在上述开发机选择 Vulkan 后能正常启动并操作应用。

---

## 5. 可复用验证清单

| 检查 | 方法 | 期望 |
|---|---|---|
| 模型与依赖 | `pm-desktop.exe --check-models` | 按所用版本核对模型总数，`unavailable=0` 且退出码为 0 |
| 导入完整性 | 对修复副本执行 `--check` | 输出 `no orphan import groups found` |
| 适配器枚举 | `Instance::enumerate_adapters(Backends::all())` 打印 `info.backend/device_type/name` | 找到 Vulkan 适配器下标 |
| 着色器编译 | 对 WGSL 解析 `@compute` 入口，用目标后端 adapter 创建 `ComputePipeline`（auto layout）并读取 validation error scope | Vulkan 全部通过 |

---

## 6. 已知限制

- GNU 工具链与导入表修复仅适用于这里记录的链接情况。官方发布构建使用 MSVC。
- 切换至 Vulkan 不能修复 DX12 着色器编译问题。下标 0 只适用于上表的枚举顺序。
- 本附录的验证结果来自 Windows 11 + NVIDIA RTX 4060 Laptop + Intel 核显 的开发机，其他组合需自行复核。
