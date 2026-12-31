# 附录：Windows 源码构建、GNU 链接修复与 GPU 后端说明

> 适用环境：Windows 11 x64、Rust 1.100.0、WGPU 24.0.5 / NAGA 24.0.0、LibRaw 0.22.3。
> 验证机型：NVIDIA GeForce RTX 4060 Laptop GPU + Intel RaptorLake-S 核显。

本附录记录在 Windows 上从源码构建 PixelMaster Studio 时已知的两类问题及对应处理：
一是无管理员权限时用 **Rust GNU 工具链** 构建会遇到的 rust-lld 导入表缺陷；
二是 **DX12（FXC）/ NAGA HLSL 后端** 的着色器编译不兼容。两者都不影响官方 MSVC 工具链的构建方式。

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
5. 默认 `cargo` 构建用 `jobs = 4`，可按机器调整 `CARGO_BUILD_JOBS`。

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

Rust 1.100.0 的 `x86_64-pc-windows-gnu` 工具链默认使用 rust-lld。链接 raw-dylib 导入时，
rust-lld 生成了 ILT/IAT 槽位却没有发出对应的 `IMAGE_IMPORT_DESCRIPTOR`，Windows 加载器
因此从未解析这些 IAT 槽位（仍保存 hint/name RVA）。观察到的孤儿导入组：

| DLL | 函数 |
|---|---|
| `oleaut32.dll` | `GetErrorInfo`、`SetErrorInfo`、`SafeArrayPutElement` |
| `kernel32.dll` | `FlushViewOfFile`、`HeapCompact`、`HeapCreate`、`HeapDestroy`、`HeapSize`、`HeapValidate`、`GetNativeSystemInfo`、`GetSystemTime`、`GetSystemTimeAsFileTime`、`GetTickCount` |

### 3.3 修复：链接后 PE 补丁

脚本 [`scripts/patch-gnu-imports.py`](../../scripts/patch-gnu-imports.py)（依赖 `pefile`）在链接完成后
修补 `pm-desktop.exe`：

1. 解析现有导入描述符，记录全部 ILT/IAT 槽位与 IAT 地址区间；
2. 在 `.idata` 中扫描“连续指向合法 hint/name 记录”的 qword 序列：落在 IAT 区间且未被任何
   描述符覆盖的块即孤儿 IAT；
3. 用 `System32` 下系统 DLL 的导出表确认每个孤儿组所属 DLL（名字取自现有描述符的 DLL 名字符串）；
4. 扩展描述符表：把原终止符位置改写成新描述符 + 新终止符。若该区域被现有描述符的 ILT 或
   DLL 名字符串占用，先把它们整体搬移到 `.idata` 原始数据的零填充区并更新原描述符指针；
5. 为每个孤儿组生成一份带空终止符的 ILT 副本，写入描述符
   （`OriginalFirstThunk` = 新 ILT，`Name` = DLL 名，`FirstThunk` = 孤儿 IAT）。

```powershell
python scripts/patch-gnu-imports.py target/release/pm-desktop.exe
# 幂等：再次运行应输出 "no orphan import groups found; nothing to patch"
```

验证：`target\release\pm-desktop.exe --check-models` 应输出
`beauty=44 unavailable=0` 且退出码为 0。

### 3.4 重链注意事项

Cargo 在最终 exe 缺失时会从 `target\release\build\pm-desktop\<hash>\out\pm_desktop.exe`
直接复制/硬链回 `target\release\pm-desktop.exe`，可能不会真正重链。若改动了链接产物而希望
强制重链，需要同时删除这两个文件后再构建；构建完成后由脚本重新打补丁。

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

对 `rust/pm-gpu-engine/src/shaders/**/*.wgsl` 共 60 个文件、123 个 `@compute` 入口做
headless 编译探测（`layout: None` 自动布局，仅验证着色器编译）：

| 后端 | 结果 |
|---|---|
| Vulkan（NVIDIA RTX 4060） | 除 3 个 `include` 模板（`aux_warp_common.wgsl`、`s1_source_bounds.wgsl`、`s6_cosmetics.wgsl`，因缺少宿主提供的前缀标识符无法单独解析，属正常）外全部通过 |
| DX12（NVIDIA） | 除上述 3 个模板外还存在：`s1_geometry.wgsl`（X3003 `NagaRWDimensions2D`）、`aux_raw_dcp.wgsl`（X3500 `array reference cannot be used as an l-value`）、`s3_hlfreq.wgsl`（X3511 `unable to unroll loop, 83 iterations`） |

结论：在当前 NAGA 24 / FXC 下，Windows 的 DX12 路径不可用；彻底修复需要升级 NAGA/WGPU，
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

设置当前用户环境变量（对新进程生效；已打开的终端需重新设置 `$env:PM_GPU_INDEX='0'`）：

```powershell
setx PM_GPU_INDEX 0
```

或使用启动器（`target\release\run-vulkan.cmd`，设置变量后启动 exe）。
已验证该方案下 Vulkan 适配器全部真实着色器可编译、应用可持续运行且窗口响应正常。

---

## 5. 可复用验证清单

| 检查 | 方法 | 期望 |
|---|---|---|
| 模型与依赖 | `pm-desktop.exe --check-models` | `beauty=44 unavailable=0`，exit 0 |
| 导入完整性 | 运行 `scripts/patch-gnu-imports.py` 两次 | 第二次输出 `no orphan import groups found` |
| 适配器枚举 | `Instance::enumerate_adapters(Backends::all())` 打印 `info.backend/device_type/name` | 找到 Vulkan 适配器下标 |
| 着色器编译 | 对 WGSL 解析 `@compute` 入口，用目标后端 adapter 创建 `ComputePipeline`（auto layout）并读取 validation error scope | Vulkan 全部通过 |

---

## 6. 已知限制

- GNU 工具链路径与 PE 补丁是 rust-lld 缺陷的本地绕过，不是长期方案；官方发布构建仍应使用 MSVC 工具链。
- DX12 路径在当前 NAGA 24 + FXC 下仍存在多处不兼容；`PM_GPU_INDEX=0`（Vulkan）只是规避。
- 本附录的验证结果来自 Windows 11 + NVIDIA RTX 4060 Laptop + Intel 核显 的开发机，其他组合需自行复核。
