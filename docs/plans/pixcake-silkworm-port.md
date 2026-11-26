# 原卧蚕 SilkWorm：数值核与输入接线

最新数值核见 [Whole batch137 ASCII edge striations and lensblur py blend consumers](pixcake-readable-beauty-ports.md#whole-batch137-ascii-edge-striations-and-lensblur-py-blend-consumers)：当前246＝历史240＋新注册6，fresh6（至此pixcake_2.zip全部待移植.frag消费批batch-128..137完成）；字符画/边缘条纹（ASCIIArt/ASCIILab/ASCIILabSubject/EdgeStriations）与镜头模糊金字塔遮罩/上采样混合/背景反射/光晕丝带（LB_PyMask/LB_UpSampleBlend/BgReflection/GlowBlendRibbon，以及GL2.1下LB_PySum 4条EXPECTED_RAW_REJECTION）9个非PRNG源码组件（108 GL profile＝104条活动绘制＋4条raw编译拒绝）仅限定提供RGBA纹理、双组UV与gl_FragCoord/供参uniform；Glow_ScreenBlendOrgColor.frag在GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json显式密封为未合格GPU sin/fract PRNG边界不予推广，完整美颜、生产和真实照片位置仍false，模型保持项目既有开源／自训练，历史正文数值见新节指针。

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

## 已实现的供参CPU网格与剩余输入

原网格生产函数 `0x145731990` 已定位。它生成13个顶点、26个三角形，使用五个原人脸/模板控制点和八个矩形环点；左右眼各有固定控制索引，原78项uint16拓扑完整留证。它先做五控制点的加权局部仿射，再修正下缘。position经过MVP；源UV按图像尺寸归一化，mask UV由模板眼矩形归一化，直接传入vertex输出。此前“没有日志引用就无法找到网格”的判断已撤回，SSE字符串拷贝不能用单一LEA搜索排除。

下缘三处间接调用现已通过文件内新旧IAT记录和标准导入描述符静态对应：旧槽 `0x1497a0470→atan2f`、`0x1497a04b8→cosf`、`0x1497a0600→sinf`。这是预期导入名称的闭合，不是原Windows CRT运行时或完整曲线的数值认证。补充证据在 `build/evidence/next-original-beauty/eye-whiten/degree-expression/import-remap.json` 与 `verify-import-remap.py`（同批还核对原眼白expf），没有执行、修补或解包原程序。

`graph/silkworm_mesh.h` 与 `tests/silkworm_mesh_contract.cpp` 现已实现完整供参CPU几何：五控制点MLS→13个position、精确atan2f/cosf/sinf下缘式、原78项uint16/26三角形，以及两套13×2 UV的先求倒数再乘法。canonical五点、actual五点、未变换13点分别显式供参；第四actual点用于下缘投影，不能误当模板点。`template_vertices`仅将供参int32矩形按原端点/中点顺序转换，不提供默认模板或PM106映射。

固定类型数组与有限/维度/canonical可逆性/运算域校验拒绝不支持输入；仅canonical p协方差求逆，actual q只需有限且变换后top edge非零，可共线。新增两侧uniform/nonuniform共4组共线actual正例与SSE逐项精确，4组coincident actual仍由tail零边拒绝；canonical/有限/FP检查保留，修复前回归及四种compiler/sanitizer profile通过结果见mesh报告。每个F32/F64阶段及原顺序保留，无正则化、identity fallback或新gain选项。原native曾读但未参与五控制拟合的point57不是此selected-controls接口的参数，未来native adapter仍须另核对。position和source UV使用修正后的点，mask UV始终用未变换模板点；原重复/反向三角形全部保留。

128组完整mesh与512组相似变换、独立SSE2分阶段代数/控制点插值/UV/拓扑及拒绝域检查通过；GCC strict/native/ASan+UBSan、Clang strict均通过。实际平台std float三角函数不认证原Windows CRT末位，host要求IEEE RNE且FTZ/DAZ关闭。CPU几何准备不是第二像素引擎；新13点mesh也不是整项卧蚕完成或真实照片位置证明。

原下缘公式与可执行移植不再是缺口；生产接线仍缺以下真实输入，当前图未调用此组件：

- 原人脸点表、模板五点和模板眼矩形的实际数据；不能以现有106点猜对应关系。
- 原Windows CRT数学库行为、原运行时浮点状态与实际照片位置。
- 实际运行时degree、backlight/face-blur元数据与真实调用时序；有界callback/setter与供参alpha算法已闭合，但没有生成这些状态或补参数map默认值。
- 资源裁切、上传方向、GL采样、MVP和framebuffer格式/混合行为。

新公式证据：[ring-tail/REPORT.md](../../newbuild/evidence/next-original-beauty/silkworm/ring-tail/REPORT.md)；实现及检查：[mesh-component/REPORT.md](../../newbuild/evidence/next-original-beauty/silkworm/mesh-component/REPORT.md)。旧报告与旧GL容差保持不变。

原mask只留忽略目录，未嵌入生产；不拿“像素变化”或合成GL通过证明照片位置。Standalone `Makeups/Silkworm/SILK00000001` 是另一条 `SymEyeImageMakeupAdjustMaterial` 路径，不与本节点混用。

## 选定90033运行时标量与crop request

[runtime-binding报告](../../newbuild/evidence/next-original-beauty/silkworm/runtime-binding/REPORT.md) 的58段/43见证绑定实际callbacks：face map命中优先于global fallback；空face列表清除完整cell map，非空仅更新current face；参数tree查询miss用 `param+0xe0` default。此为source consumer证明，不是实际session状态。

`graph/silkworm_runtime.h` / `tests/silkworm_runtime_contract.cpp` 已直接实现本选定MU00000002、90033节点的CPU供参函数，见 [runtime-component报告](../../newbuild/evidence/next-original-beauty/silkworm/runtime-component/REPORT.md)：

- `effective_alpha_nearest_even(resolved_degree, backlight, blur)` 按key0后key3独立F32乘法；metadata<1才乘factor×metadata，blur恰为1绕过0.7；最后opacity `75*float32(.01)=.75`。所选demographic/small-face因子全1、shelter关闭，不能扩张到其它profile；没有metadata生成或参数map/default替代。
- `mask_crop_request(R,T)` 保留不对称端点：R.xy+wh−1、T.xy+wh。contained或disjoint均返回原R/false，否则返回交集起点及差+1/true；正尺寸及int32运算域显式校验。它不是texture loader。

每build 34,113个alpha与26,576个crop独立SSE/整数检查，加非法域/FP拒绝，GCC strict/native、Clang及ASan/UBSan均通过；只验证严格RNE、无FTZ/DAZ的CPU供参算术。新增host target [ctest23.log](../../newbuild/evidence/next-original-beauty/runtime-component-ctest/ctest23.log) 单项PASS，合计旧19+另3+新1=23；既有22源码合同不变且未重跑，不是fresh23或功能数。

实际fresh mask请求LINEAR/clamp、unsized RGBA/U8、无mipmap，源纹理d=unit0、mask h=unit1。path-only缓存命中可能在新crop之前返回旧纹理，因此crop公式不能证明实际纹理内容。SourceTexture具体状态、cache history、optional transform、FBO/blend/dither与原Windows GL仍未知。

模板T与纹理crop C不能混用：原mesh入口仍读取template对象+0x6c44/+0x6c54，未改用cell中的crop请求。`template_vertices`与`prepare`均传T，只有loader接收R/C。独立错误接线反例在两侧各改变20个UV分量与3个位置分量；见 [矩形角色与回归](../../newbuild/evidence/next-original-beauty/silkworm/rectangle-roles/REPORT.md)。该合成反例不提供原T实际值，也不是照片位置验收。

### 新参数入口报告的限定范围

已就绪的 [parameter-entry报告](../../newbuild/evidence/next-original-beauty/silkworm/parameter-entry/REPORT.md) 以27段source、两份实际vtable、33见证及723次合成状态转换绑定native scalar/per-face collection setters、clear和global reset：输入F32原样存储，无÷100/clamp；顺序为dirty=1→写值/tree/currentID/list→dispatch，dispatcher正常callback返回后清dirty。直接face mutator只改状态、不自行dispatch，pending ID可重复、currentID/tree更新，显式0保留override；clear先清parameter tree/list，再由callback清完整cell map。外层per-face wrapper交换selector/faceID参数顺序。选定90033的解析range/default归一化与setter原样存储是两回事。

此报告不证明外部host/Qt API、scalar-value getter、live collection选择或跨event时序；12槽vtable没有scalar value setter/getter，不把邻类槽当本类接口。不将100005接到SilkWorm，不把90033子节点计为整套Suit完成，也不据此创建public参数适配器。

### 实际模板依赖与有界素材盘点

[template-assets报告](../../newbuild/evidence/next-original-beauty/silkworm/template-assets/REPORT.md) 只盘点该Suit前缀29成员；所选两配置与左右181×91 PNG未建立canonical五点/模板eyeRect资产。两PNG仅IHDR/IDAT/IEND且CRC有效，没有ancillary metadata；这是有界负结果，不是全局缺失证明。

runtime模板T取自context `+0x50`，canonical表由virtual `+0x38`供应，眼矩形为 `T+0x6c44/+0x6c54`，不同于配置R。没有追producer，**未证明其是originalFaceTemplate或194服务**；不能自动归为194，也不能用PM106猜值。此前停止的模型/194/backend-layout工作保持停止。

## 来源与旧产物

可读frag SHA `60b0064706258fb5c45fd8719f262a9f762172e86778a72b31a4aa4b18eaafca`；vert SHA `98381b580bb713a61c017d106bb4acb6c03e0a483708eaa9655748307711fa11`。`.gitattributes`保留原换行字节；独立CMake核对SHA，并在文件变化时重新配置。

原生绑定来源 `build/tmp/pix-worker.exe` SHA `509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`，函数/表/指令和素材验证在 `build/evidence/next-original-beauty/silkworm/native-binding/`；Program `0x3e`补充登记证据在上级 `program-registration.json`。这些均为离线静态证据，无原PE/Wine运行。

新源码组件不代表整项卧蚕已经生产可用，也不代表90033整个主题妆容完成。v44/v45 worker、归档、安装包和原窗口保持不变；HEAD仍为62d2afdc，此后的未提交数值/静态证据不改写旧包构建身份。此前被拒绝的194/中性灰/backend-layout/生产parsing/HairGloss恢复均未重试。
