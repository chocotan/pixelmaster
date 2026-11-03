# 无原生half算术的OpenCL兼容修复

本机OpenCL ICD现已可用，枚举出RTX5090和RTX4080SUPER，均为OpenCL C1.2且未声明 `cl_khr_fp16`。历史v38 worker目标为 `host-opencl-cl_half`；实际 `probe` 进入设备编译后失败：`CL_BUILD_PROGRAM_FAILURE`，驱动日志为 `ptxas fatal: Unresolved extern function 'as_half'`。不能将这次失败继续描述为没有OpenCL设备，也不能以平台枚举成功算产品执行通过。

仅删除 `cl_half` 仍不够：原 `cast<float>(reinterpret(Float(16),source_bits))` 会被Halide拒绝为 `OpenCL kernel uses half type, but CLHalf target flag not enabled`。修复在共享SourceBuild输入边界：OpenCL使用已固定Halide21的官方 `Halide::Internal::float16_to_float32` 表达式展开IEEE half位模式；CPU/CUDA保留原cast。线性缓存仍是float32，后续像素算法不变，没有Rust转换旁路或新依赖。

OpenCL目标现统一为 `host-opencl`，CMake、便携构建脚本、worker构建、引擎身份/回退校验及AMD验收脚本同步。原生half不再是运行要求。旧worker和旧发布目录保持原字节；新应用通过新AOT版本隔离它们。

## 实际设备验证

两张GPU均执行了生产SourceBuild→SourceMip→SourcePreview和非零曝光候选，输出与CPU一致，设备buffer及device-dirty检查避免静默CPU回退。独立表达式探针覆盖全部65,536种half编码，有限值、正负零、无穷大逐bit一致，NaN按分类比较。生产源导入按既有规则将非有限值变0、RGB负值归0及alpha夹紧，并保留HDR有限最大值65504。

正式 `tests/source_half_contract.cpp` 直接链接实际SourceBuild AOT，以独立IEEE标量解码核对全部编码在四通道中的生产结果；262144个linear值精确相等，另262144个gamma/alpha值最大误差1.7518e-7，alpha精确。在设备0和设备1上均通过。生成的OpenCLsource/mip/preview代码不含half、as_half或cl_khr_fp16。

正式亮眼合同也已实际运行OpenCL：131072个灰度/有符号残差byte值精确，16组独立最宽路径重建精确，20592个图像通道对独立标量参考最大1.32818e-7，门限/零值/alpha精确。后端身份与严格回退13项测试通过。

## 应用首次设备编译预算

无half目标首次probe在全新HOME/XDG/驱动缓存下约8.125秒，旧2秒预算误判正常设备不可用。已知CPU/CUDA候选仍限2秒，OpenCL及后端尚未知的显式override限20秒；不根据文件名或提前输出信任身份，输出64KiB、进程组kill/reap和超时消息检查保留，15项回归通过。

真实Qt随后验证到首次Portraiture效果仍有独立冷编译：自有全新缓存的1024×768 native请求中，标准preview冷6.707秒，实际16,247,743字节Portraiture OpenCL模块首次preview32.439秒，首tile含准备35.066秒；热重复分别约35.09/5.14/1.58ms。不能用141秒多变体合同总时长代替单请求测量，也不能将热缓存称作冷启动。

resolver已认证的backend现在经crate-private构造接口传入client；公开未认证spawn API保持原签名，不猜文件名。仅 `Some(Opencl)`、canvas两维大于49且Portraiture主项非零的调整preview/export使用120秒总请求预算（包含原重试/replay）。CPU/CUDA、零值、小图、普通preview250ms及AI/cache2秒保持原策略。120秒也适用于此OpenCL效果的热请求，这是避免复杂首次状态管理的明确取舍；它保证正常冷编译有界完成，不是编译速度优化。测试覆盖后端身份、阈值/正负、小canvas、first/later/whole、HDR/exposure及上限，79项共享引擎测试通过、2项忽略。

原错误、独立表达式及生产路径日志见 `build/runtime/opencl-compatibility/`；正式half和亮眼设备结果见 `build/evidence/platform-qualification/`。完整新worker、全部效果与实际Qt导出资格以 `build/evidence/v41-export-platform/` 最终report为准。以上已通过的边界/图合同不能替代当时尚未完成的全部worker验收，也不外推AMD真机、跨厂商性能或多日稳定性。
