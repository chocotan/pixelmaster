# 原皮肤清晰度 SharpnessSkin：数值核与原输入边界

原 `SharpnessSkin` 的工厂、shader与标量绑定现已闭合，替代此前“仅附近公式、实现入口未知”的结论。数值核位于 `halide/generator/graph/skin_sharpness.h`，没有接入生产图或新增控件。

## 原实现身份

原工厂精确比较 `SharpnessSkin` 后调用构造函数 `0x143e19930`，vtable为 `0x148e66e20`。它与 `SharpnessFace`、`SharpnessRaw` 是不同构造分支；不能用RAW亮度双频公式替代。

| 原输入 | 已验证映射 |
| --- | --- |
| ParamFlag | 8070，`EnhanceSkinSharpness` |
| Count 468 | float32 `468 * 0.01` → `4.679999828338623`，是增强系数 |
| Threshold 0 | float32 `Threshold / 255` →0 |
| Radius | `0.7300000190734863`，步长为Radius/缩放后尺寸 |
| 锐化Program | `0x88`，`SharpnessWithMask.frag/.vert` |
| 模糊Program | `0x22`，`SimpleGauss.frag/.vert` |
| Mask enum 0 | `MASK_R`，不是按名字猜皮肤蒙版 |
| NOWARPMASK | 原初始化默认关，其他运行状态未据此认证 |

FixedSize 2000保持面积：根据宽高比求缩放尺寸后取整、对齐偶数、限制源图尺寸；4000×3000示例为2310×1732。它不是长边2000。该规则有原指令证据，尚未转成生产缩放适配器。

## 已移植数值核

`simple_gauss` 接受已采样的9份RGBA，顺序严格为中心、−x、+x、−y、+y、(+x,+y)、(−x,−y)、(−x,+y)、(+x,−y)。RGB依次累加，中心权重1/4、四轴各1/8、四角各1/16；alpha取中心。只做一次，不把Count当作模糊次数。

`enhance` 接受分别采样的src、base、blur及mask.r：

```text
D = base.rgb - blur.rgb
D = max(D - threshold, 0) - max(-D - threshold, 0)
a = alpha * mask.r
if a > 0:
    rgb = mix(src.rgb, clamp(src.rgb + factor * D, 0, 1), a)
else:
    rgb = src.rgb
output.a = src.a
```

不补强度/mask/最终输出clamp。调用方必须提供采样值；这个模块不生成ROI、蒙版、网格或未知重采样。

## 实际检查

CPU、CUDA、OpenCL各执行22,528个RGBA比较，覆盖全部9个冲激权重、不同alpha、0/正负阈值及相邻float、失活精确归零、soft/超1/负mask和强度、零系数、源RGB超界，以及“先clamp再混合”和“末尾再clamp”的反例。每后端9,928个门控/alpha值逐bit核对。

| 后端 | 锐化标量最大误差 | 原GL锐化最大误差 | 相同采样值下原GL模糊误差 |
| --- | ---: | ---: | ---: |
| CPU | 0 | 1.19209e-7 | 0 |
| CUDA | 1.19209e-7 | 1.19209e-7 | 0 |
| OpenCL | 1.19209e-7 | 1.19209e-7 | 0 |

容差保持5e-5。原GL测试编译四份原vertex/fragment，显式指定RGBA32F纹理条件；CUDA/OpenCL/GL在RTX4080 SUPER执行。四份原shader篡改负例也通过：只修改私有副本后，Ninja重新配置并因SHA不符拒绝。

**采样限制保留：**直接把理想float32双线性采样当作GL实际采样的初次比较失败，单样本最大偏差0.00216061。随后独立捕获GL真实9份采样值再送入原Halide数值核，验证的是权重/顺序/alpha计算，不能据此宣称插值、缩放或全图效果等价。初次失败日志未删除、容差未放宽。

复现沿用 `halide/tests/readable` 独立CMake项目（与卧蚕共用）：

```sh
cmake -S src-tauri/pm-halide-worker/halide/tests/readable \
  -B build/readable-beauty-contracts -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/readable-beauty-contracts
CUDA_VISIBLE_DEVICES=1 HL_GPU_DEVICE=0 ctest \
  --test-dir build/readable-beauty-contracts -R 'skin_sharpness_(cpu|cuda)_contract' --output-on-failure
HL_GPU_DEVICE=1 HL_OCL_DEVICE_TYPE=gpu ctest \
  --test-dir build/readable-beauty-contracts -R skin_sharpness_opencl_contract --output-on-failure
```

GPU编号是本机示例，未检测到设备会失败，不会静默计通过。

## 整项生产接线还缺什么

原render消费上下文中已经存在的per-face grid map，或已经存在的global grid；它不在此阶段生成蒙版。尚缺填入grid的原生产者、mask语义、source/base/mask三种UV的完整关系、原base重采样/纹理与framebuffer状态，以及运行时degree写入。

这些不能以当前skin mask或106点自行代替。既有 `skinTexture` 对应8069、有signed范围，与8070不是同一项，保持原样。未恢复此前被拒绝的194、SkinUnify/SkinDB、backend-layout、生产parsing或HairGloss。

来源：`build/evidence/next-original-beauty/skin-sharpness-binding/REPORT.json` 与验证器核对31个有界原区间、5张表及4份原生shader；数值、原GL、采样失败、篡改负例和51项校验索引在 `build/evidence/next-original-beauty/skin-sharpness-component/`。原PE未执行。

原shader字节与来源在 `halide/assets/pixcake/source-manifest.json`；独立合同不会修改v44的61项生产AOT输入、资源预算、worker或旧安装包。本次完成原数值组件，整项皮肤清晰度仍未生产启用。
