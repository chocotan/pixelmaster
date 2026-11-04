# 原卧蚕 SilkWorm：数值核与输入接线

## 已完成

原 `SilkWorm.frag/.vert` 已逐字节保存，数值核位于 `halide/generator/graph/silkworm.h`。它使用现有 Halide；没有第二生产渲染器，也没有新增人像控件。

原工厂直接比较 `SilkWorm`，构造 `0x143d0c6b0`；实际 vtable 是 `0x148e59cc0`。配置解析、filter、通道 switch 和 uniform 上传已按原字节核对。Program `0x3e` 的注册区间也已核实：它登记的两个指针确实指向已恢复的原压缩 fragment/vertex，而非仅凭同名 shader 推断。

选定配置为 `Makeups/Suit/MU00000002/Eyemakeup/effect.json` 的第三个 effect。该节点与前两个眼妆节点不同：

| 输入 | 原消费契约 |
| --- | --- |
| NormalEnhance.ChannelType 1 | `NORMAL_ENHANCE_CHANNEL_G` |
| GammaEnhance.ChannelType 2 | `GAMMA_ENHANCE_CHANNEL_B` |
| NormalEnhance.Factor | float32 1.14 直接上传 |
| GammaEnhance.Factor | float32 1.29 复制到 RGB，未取倒数 |
| Opacity 75 | 乘 float32 0.01，后续结合有效 degree/人脸衰减 |
| 左右素材 | 原 `left.png/right.png`，各181×91 RGBA，完整编码往返和PNG/像素校验通过 |

数值核接受已经采样的输入，按以下原顺序运算：

1. 单通道直接取值，多通道相加后才 clamp 到 `[0,1]`。
2. 分别计算 `normal_weight * alpha`、`gamma_weight * alpha`；门槛均为严格 `> 0.01f`。
3. normal 阶段向 `src.rgb * normal_factor` 混合。
4. gamma 阶段从当前中间结果向 `pow(src.rgb, gamma_factor)` 混合；pow 的输入始终是原始 RGB。
5. alpha 原样保留，不补额外输出/强度限幅，也不把 gamma=0 改成零效果。

`ShaderChannels` 是原 GLSL 宏的具名选择，刻意不使用原宿主枚举序号。原 switch 的12/13是GBA/RGBA，没有RBA分支；shader本身支持RBA，不能插入该枚举并把后续原值错位。

## 数值验证

CPU、CUDA、OpenCL均执行全部256种 normal/gamma宏组合，每后端589,824个RGBA值，另检查294,912个mask权重。覆盖0和0.01两侧相邻float、乘alpha后再判断、正负/超1权重、clamp顺序、逐通道gamma、源0/1和正HDR、alpha负零以及明确的错误实现反例。独立float32标量参考没有调用组件的通道或混合函数。

实际原可读GLSL及Program `0x3e`登记的原生压缩GLSL均直接编译、渲染并回读，使用已声明的RGBA32F nearest/clamp合成纹理条件。原生源码保持字节不变，驱动按其原uniform/attribute名绑定。

| 后端 | 标量最大误差 | 原可读/原生GL最大误差 |
| --- | ---: | ---: |
| CPU | 4.76837e-7 | 1.19209e-6 |
| CUDA | 5.96046e-7 | 7.15256e-7 |
| OpenCL | 7.15256e-7 | 5.96046e-7 |

门槛保持5e-5；失活分支/alpha另做逐bit验证。GL和GPU合同使用RTX4080 SUPER。上述合成采样条件不是原宿主纹理上传或实际照片位置认证。

独立构建不更改v44生产AOT输入清单：

```sh
cmake -S src-tauri/pm-halide-worker/halide/tests/readable \
  -B build/readable-beauty-contracts -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHalide_DIR="$PWD/build/toolchain/Halide-21.0.0-x86-64-linux/lib/cmake/Halide"
cmake --build build/readable-beauty-contracts
CUDA_VISIBLE_DEVICES=1 HL_GPU_DEVICE=0 ctest \
  --test-dir build/readable-beauty-contracts -R 'silkworm_(cpu|cuda)_contract' --output-on-failure
HL_GPU_DEVICE=1 HL_OCL_DEVICE_TYPE=gpu ctest \
  --test-dir build/readable-beauty-contracts -R silkworm_opencl_contract --output-on-failure
```

GPU编号只适用于本机；测试失败不会静默算通过。原GL复现工具和数据记录在 `build/evidence/next-original-beauty/silkworm/component/`。

## 已找到的网格与剩余输入

原网格生产函数 `0x145731990` 已定位。它生成13个顶点、26个三角形，使用五个原人脸/模板控制点和八个矩形环点；左右眼各有固定控制索引，原78项uint16拓扑完整留证。它先做五控制点的加权局部仿射，再修正下缘。position经过MVP；源UV按图像尺寸归一化，mask UV由模板眼矩形归一化，直接传入vertex输出。此前“没有日志引用就无法找到网格”的判断已撤回，SSE字符串拷贝不能用单一LEA搜索排除。

生产接线仍缺以下真实输入，当前图未调用此组件：

- 原人脸点表、模板点表与模板眼矩形的实际数据；不能以现有106点猜对应关系。
- 下缘修正尾段的三个间接数学调用和完整数值契约；该消费接口已找到，但尚无已验证可执行网格移植。
- 运行时参数回调填入的有效degree，以及backlight/face-blur状态。原代码是条件乘法，并非在缺失元数据时默认全1。
- 资源裁切、上传方向、采样和framebuffer格式/混合行为。

原mask只留忽略目录，未嵌入生产；不拿“像素变化”或合成GL通过证明照片位置。Standalone `Makeups/Silkworm/SILK00000001` 是另一条 `SymEyeImageMakeupAdjustMaterial` 路径，不与本节点混用。

## 来源与旧产物

可读frag SHA `60b0064706258fb5c45fd8719f262a9f762172e86778a72b31a4aa4b18eaafca`；vert SHA `98381b580bb713a61c017d106bb4acb6c03e0a483708eaa9655748307711fa11`。`.gitattributes`保留原换行字节；独立CMake核对SHA，并在文件变化时重新配置。

原生绑定来源 `build/tmp/pix-worker.exe` SHA `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`，函数/表/指令和素材验证在 `build/evidence/next-original-beauty/silkworm/native-binding/`；Program `0x3e`补充登记证据在上级 `program-registration.json`。这些均为离线静态证据，无原PE/Wine运行。

新源码组件不代表整项卧蚕已经生产可用。v44 worker、归档、安装包和原窗口保持不变；此前被拒绝的194/中性灰/backend-layout/生产parsing/HairGloss恢复均未重试。
