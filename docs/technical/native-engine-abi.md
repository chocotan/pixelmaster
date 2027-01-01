# 原生引擎 C 接口

启用 [pm-engine 的 `native-capi` 功能](../../rust/engine/Cargo.toml)后，使用 [cbindgen 配置](../../rust/engine/cbindgen.toml)生成 `pm_engine.h`，并提供同一版本的 [pm_skin_texture.h](../../rust/engine/include/pm_skin_texture.h)。本文的结构名均指生成的 C 头。Rust 端的同名类型映射见[布局声明与编译期断言](../../rust/engine/src/capi/types.rs)。

## 选择布局

| C 类型 | 局部调整记录 × 每条值数 | 64 位布局大小 | 使用方式 |
|---|---|---|---|
| `PmAdjustments` | 110 × 12 | 16,572 字节 | 沿用 v0.2.1 的无版本符号和按值返回的默认结构 |
| `PmAdjustmentsV2` | 134 × 14 | 21,124 字节 | 通过带字节数的 V2 函数写入文档 |

两种结构都按 4 字节对齐。局部数组改变了后续字段的位置，不能强制转换指针或按前缀复制。`extended_flags` 的最低位只控制扩展参数是否生效。旧版 Qt 0.1.0 存在仅分配 16,288 字节的宿主，无版本入口收不到缓冲区长度，不能给这种宿主直接替换动态库。请保持配套库，或使用明确匹配的头文件重新编译调用端。

## 调用顺序

建立引擎后，在第 2、3 步中选择与调用方结构匹配的一种，随后执行第 4 步。

1. 用 `pm_engine_create` 建立引擎，通过 `pm_source_open` 和 `pm_engine_load_source` 装入图像。同一引擎的所有调用必须串行。源句柄由调用方用 `pm_source_free` 释放。
2. **V1** 调用 `pm_adjustments_default()` 取得结构，修改后将其地址传给 `pm_engine_output_size`、`pm_engine_render` 或 `pm_engine_export_jpeg`。成功后参数留在文档中。旧结构只能覆盖旧记录的对应列，保留新列、新槽及未知 JSON 字段。
3. **V2** 改用 `pm_adjustments_init_v2(&v, sizeof v)` 初始化完整的 `PmAdjustmentsV2`，修改后调用 `pm_engine_set_adjustments_v2(engine, &v, sizeof v)`。写入成功后，向上述三个操作的参数结构位置传 `NULL`，读取当前文档。两个版本的入口定义见[原生参数接口](../../rust/engine/src/capi/native_adjustments.rs)。
4. 用 `pm_frame_free` 释放返回帧。用 `pm_engine_get_params_json` 读取文档时按返回的 `len` 读取 UTF-8 字节，再调用 `pm_bytes_free`。最后用 `pm_engine_free` 释放引擎。详见[句柄约定](../../rust/engine/src/capi/lifecycle.rs)。

## 错误与状态

尺寸查询、JPEG 导出和 V2 初始化或设置成功返回 0，失败返回 −1。预览失败返回 `NULL`。以本次返回值为准，有效引擎上的操作失败后立即调用 `pm_engine_last_error`，若有消息，在同一引擎的下一次调用前复制，不自行释放。

[尺寸查询、预览与导出](../../rust/engine/src/capi/render.rs)仅在整个操作成功后[合并传入参数](../../rust/engine/src/capi/params.rs)并清除旧错误。失败保留原文档。V2 显式设置在参数校验通过时立即提交，大小不符或校验失败不写入。设置成功不保证后续渲染所需的材料已经具备。例如瘦脸需要 SDK 准备的几何数据，缺少时后续操作会失败，已经成功设置的 V2 文档仍然保留。
