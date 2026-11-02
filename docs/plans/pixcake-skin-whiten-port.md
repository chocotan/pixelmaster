# PixCake 肤色美白 LUT 分支移植

本次替换现有 `skinWhiten` 的 `0.12 * mask * strength * max(1-C,0)` 简化白色混合，接入原 `SkinAdjustV2.frag` 的 `SKIN_WHITEN` 分支及配置选中的原美白 LUT。沿用 v33 修正后的源空间皮肤/五官保护图，不改变控件键、工程版本或像素执行边界。

## 原资源与精确范围

`SkinAdjust/effect.json` 的 `EffectName=SkinAdjust_PixCook`、`WhitenPath=whiten.png`。原图是512×512 RGB、行优先8×8图块，每个64×64图块对应蓝色一层，共64³颜色格点。原配置封装通过已有解码器读取并完整密文回环验证；不发布密钥或解码表。

`assets/pixcake/source-manifest.json` 记录归档成员和三层摘要：

- 原封装图：`515643766e1bd27539f07c0c8a11382736786c0a13286ea3c947b5930726ed00`。
- 原PNG：`5e2e75a81860a00a9e7ec4ae19898b4ab80b3c5acca919f0b4e0bb632f3d721d`。
- 原RGB像素：`a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad`，786432字节，不翻转行。
- 原明文shader：`c1c8c8994a3c480925da07c8bc8e23e559ddccf901dd901651aef5c486f99ec4`。

图像与shader位于 `src-tauri/pm-halide-worker/halide/assets/pixcake/`。这是用户要求移植的颜色资源，不是神经模型；模型、密钥和私有恢复工具仍留在忽略的build目录。原色表文件与shader按原像素/文本保留，数据摘要独立登记。

原shader步骤：

1. `B*63` 的floor与ceil决定两个蓝色切片；R、G在各64×64图块内采样。
2. 原半纹素归一化坐标和GL双线性采样，蓝色方向再做一次线性混合。
3. `alpha = mask * u_skin_whiten_alpha`；只在 `alpha > 0.001` 时将原色和LUT色混合，原alpha不变。

**范围限制：** 只移植已证实的 `SKIN_WHITEN` 分支。可选 `SKIN_GREY` 是否由原运行时启用仍未证明，未擅自启用；未宣称整条原程序效果管线、效果排序、GL framebuffer量化逐字节一致。当前用户强度0..100映射为该分支归一化alpha，保持已有控件与工程约定。

## 生产接线

`generator/graph/skin_whiten.h` 实现原色表查找与分支混合。CMake严格核对资产SHA和长度，输入变化会触发生成器重建；通过Halide只读常量Buffer嵌入AOT，没有新运行时资源加载、Input ABI、RPC、渲染器或Rust产品RGB处理。37项来源清单显式新增graph、合同和RGB资产，不把色表当作未追踪文件。

当前产品工作空间为线性sRGB，原shader消费规范化RGB纹理。进入LUT前转换为规范化sRGB，原shader查表/混合后回到线性空间；已有曝光、白平衡和色调阶段继续按原顺序执行。零强度/零蒙版/未过阈值直接保留原线性中间值，不引入sRGB往返舍入或提前clamp，避免影响其它皮肤控件。LUT在规范化域工作，对超出1的场景高光保留原线性余量，防止原SDR分支截断HDR。

先前的皮肤保护修复保持不变：原FaceSkin概率、眉眼口唇核心，眼部按每张脸尺度的一次性软保护；不回到大方块保护，也不按输出分辨率重复膨胀。

## 验证

Halide CPU JIT合同 `pm_skin_whiten_contract`：

- 全部64³格点×3通道与原色表节点，最大误差7.44e-8。
- 778个独立原GL纹理坐标采样，含各图块/蓝切片边界、端点和分数值，最大误差4.42e-7。
- 独立身份色表方向校验、错误尺寸/短长文件拒绝、严格0.001阈值、零mask/强度原样返回。
- `infer_arguments()`为空，原色表是嵌入常量，不新增生成函数输入参数。
- 独立复核再对比10258个标量坐标点，图块坐标化简与原GL数学公式一致；发现并修复增量CMake只检查长度、未重跑SHA的资产校验漏洞。真实增量构建对同长度修改的LUT副本返回失败，原资产未改。

真实worker合同 `halide_skin_whiten_contract.rs` 使用独立Rust标量GL纹理公式作为测试参考：

- 固定原色表SHA、黑白端点、非等通道肤色与暗色、蓝切片边界。
- 旧v33 CPU和CUDA均在“黑色必须保持黑色”的断言失败，证明测试会拒绝旧向白推近似。
- 新worker需要通过全强度/半强度/部分覆盖、原五官和背景保护、原shader阈值、预览/整图/非零origin分块的像素对照。参考色经f16存储，允许不超过1个输出byte的量化差，不宣称原Windows产品动态golden。
- 独立HDR回归使用场景线性 `[2,1.5,1.25]` 与实际HDR导出，检查LUT白端点保持原高光余量，避免SDR归一化色表截掉HDR。

## 实际 CPU 与 RAW 验收

v34 CPU worker已通过3项新合同（原资产/标量参考、实际HDR高光、实际LUT/蒙版），以及9项现有人像像素合同。原LUT全强度RGB MAE0.027778、半强度0.041667、半蒙版0.013889，最大差均为1 byte，与参考重新存为f16造成的量化差一致。黑色固定点、阈值、背景/五官保护、预览/导出/分块检查均通过。日志：`build/evidence/v34-native-whitening/early-cpu-halide_skin_whiten_contract.log`。

同一真实`DSC08947.ARW`、2732×4096预览、美白100已用新CPU实际渲染，旧版本为同后端v33。`build/runtime/pixcake-whitening-raw-cpu/raw-validation.json`确认零强度、源空间蒙版、五官核心和背景逐像素保持；约100948个强皮肤预览像素中，新旧效果RGB平均差12.487。前后图：`build/runtime/pixcake-whitening-raw-cpu/before-after.png`。这是原色表替换旧近似后的实际效果变化，不冒充原Windows framebuffer动态差分。

## 构建门禁与范围

新版本在独立v34目录按现有生成资源预算、来源摘要、CPU/CUDA实际worker像素合同验收；旧v33和用户进程保留。原CUDA检查将“设备指针数≤外部ABI输入数”当作上限，新增嵌入LUT后17个设备指针对16个外部输入触发失败；实际最大设备指针19，仍小于原24上限。修正后的门禁先核对生成host stub恰好包含一个512×512×3常量atlas，全部平面字节与原RGB资产一致，再把这个已证明的内部指针计入比较。24缓冲和其它数值资源限制未放宽，同长度替换LUT会被构建及生成物校验拒绝。

## 正式 v34 验收

正式worker已生成于 `build/backend-workers-v34/`，canonical AOT位于 `build/authorities/halide-u1-v34/`，完整报告 `build/evidence/v34-native-whitening/report.json`。CPU/CUDA各3项原LUT合同和9项现有人像合同通过；source-cache合同、37项来源校验及tonecheck来源测试通过。OpenCL构建完成，本机runtime不可用，未标像素通过；原24个device buffer上限与其它数值预算保持不变。

CUDA全强度RGB MAE0.027778、半强度0.055556、半mask0.013889，最大差均1 byte。真实RAW检查在 `build/runtime/pixcake-whitening-raw-cuda/raw-validation.json`：零强度、原蒙版、五官核心、背景保持不变，原LUT实际替换旧白色混合。`before-after.png`是同一RAW美白100的对照。CPU/CUDA的真实Qt25控件/归零/切图/裁剪导出/退出工作流均通过；正式CUDA下Qt6/6 CTest通过。

首次最终校验记录了一项旧任务日志的自然变化：原v33观察器原先stdout为空，稍后写入唯一成功行；它不是sealed产物。最终检查单独验证该行与摘要，535份其它受保护v33文件（包括worker/权威AOT）逐字节不变，用户旧进程未改变。未以重新生成或改写历史产物掩盖差异。

其他美颜仍按独立真实算法口径推进；红润的原色表与顺序合同已取得，亮眼/牙齿目前只是可读shader组件合同，缺完整绑定时不生产冒充。
