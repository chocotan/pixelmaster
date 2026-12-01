# PixelMaster 自训程度100端点学生：有界只读接入审查

## 结论与范围

**推荐新增显式可选的研发入口，分别接“自训质感磨皮”和“自训面部中性灰”，不替换现有模型服务、不把成品端点塞进现有自动修复RGBA patch。** 学生输出已经包含教师蒙版，是满程度成品，不是LinearLight控制图：`E=clip(student(S),0,1)`，显示时`S+(E-S)*degree/100`。不能再做LinearLight、再乘面部蒙版，或把它当ABPN曲线。

本轮只读宿主 `/home/choco/Downloads/pixelmaster` 的指定源码与少量直接相邻引擎源码。未修改宿主、未build、未运行原软件、未反编译、未运行模型。唯一新增交付为本报告（位于训练仓库）。模型的训练/图像质量和是否当前已完成由主线程另行验收，本报告不据README分期宣称产品功能完成。

已检查：顶层与 `src-tauri/` 的AGENTS均不存在；分别在 `pm-ai`、`pm-domain`、`pm-sdk`、`qt` 窄目录查AGENTS，无文件。首次根目录带明确路径花括号的glob仍被工具实现展开遍历到build，产生权限错误；没有读取那些证据文件、没有提权或重试，随后只用窄目录。以后避免在宿主根运行glob，哪怕pattern看起来带路径。

## 1. 实际UI字段：现有名称不能直接冒充学生能力

实读 [PortraitControls.h](../pixelmaster/qt/PortraitControls.h#L18)：共有33项，而不是旧文档中的29项。

| 当前控件 | JSON key / C结构成员 | 实际范围 | 对新模型的判断 |
|---|---|---:|---|
| 中性灰平整 | `skinSmooth` / `PmAdjustments::skin_smooth` | 0..100 | 最接近面部中性灰，但当前仍有既有算法语义；仅在显式选择学生后端时才可考虑复用，不默认替换。 |
| 中性灰立体 | `neutralGrayStereoscopic` / `neutral_gray_stereoscopic` | 0..100 | 独立能力，不能把面部ZXH端点称为其等价实现。 |
| 皮肤纹理 | `skinTexture` / `skin_texture` | -100..100 | 是有符号纹理调整，不是“质感磨皮”0..100端点滑杆。 |
| 质感保留 | `keepTexture` / `keep_texture` | 0..100，默认50 | 是保留权重，不是学生磨皮程度；不应偷换含义。 |
| 祛斑祛痘 | `blemish` / `blemish` | 0..100 | 本轮两个学生不负责祛斑，不动现有检测/修复链。 |

证据：控件定义第19–24、48行。[PortraitPanel.cpp:159–192](../pixelmaster/qt/panels/PortraitPanel.cpp#L159) 按控件范围创建spinbox/slider，以key构成`<key>Value/Slider`对象名，value变化发`portraitChanged(index,amount)`。不存在本轮可证明的“学生质感磨皮”独立控件。

### 已实读的UI→参数→引擎边界

1. [PortraitPanel.cpp:187](../pixelmaster/qt/panels/PortraitPanel.cpp#L187)：spinbox→slider→`portraitChanged`。
2. [MainWindow.cpp:3001](../pixelmaster/qt/MainWindow.cpp#L3001)：接事件，调用`canvas_->setPortraitAdjustment(field,value)`、`persistPortrait(field,value)`；reshape另有分支，学生不应碰这些分支。
3. [CanvasPanel.cpp:687](../pixelmaster/qt/panels/CanvasPanel.cpp#L687)：按对应control范围clamp，写`portraitAdjustments_`，调用`scheduleRender()`。
4. [CanvasPanel.cpp:705–754](../pixelmaster/qt/panels/CanvasPanel.cpp#L705)：`currentAdjustments()`从`pm_adjustments_default()`构建`PmAdjustments`，第752–753行通过control.member逐字段写入。
5. 引擎源码已检索到 [capi.rs:284](../pixelmaster/src-tauri/engine/src/capi.rs#L284) 将`adj.skin_smooth`复制至`params.skin_smooth`，第305行复制`neutral_gray_stereoscopic`；[halide_params.rs:329–332](../pixelmaster/src-tauri/engine/src/halide_params.rs#L329) 将这些字段送至Halide参数索引。**字段通路存在，不等于已有学生ONNX执行。**
6. [CanvasPanel.cpp:776](../pixelmaster/qt/panels/CanvasPanel.cpp#L776) 是render timer调度。timer最终frame提交、具体Halide美颜阶段及其数值顺序未在本轮完整展开，不能据上面的字段复制宣称旧中性灰公式已全部核实。

`pm-domain`窄范围检索未发现这几个美颜key/member；当前可见调参承载在engine AdjustParams/C ABI及Qt控件。这个检索结果不等于pm-domain绝无其他相关抽象。

## 2. 现有AI/SDK路径：不要用旧修复缓存假装双学生缓存

### 现有ModelScope修复是可选加载

[analyzer.rs:274–306](../pixelmaster/src-tauri/pm-ai/src/analyzer.rs#L274) 的 `retoucher()` 需要三份`skin_retouch_detection/inpainting/abpn.onnx`均存在并通过`verify_model_path`，才创建`SkinRetoucher`；缺失、hash不符或初始化失败变为`OptionalModel::Unavailable`。这条fallback必须保留。

[analyzer.rs:309–344](../pixelmaster/src-tauri/pm-ai/src/analyzer.rs#L309)：按face slot取bbox，先算proxy rect，再映射`source_rect`，从解码源像素裁ROI，调用`infer_roi`。不是把2048proxy上采样覆盖原图。

已有 [compose_retouch_alpha:398–445](../pixelmaster/src-tauri/pm-ai/src/analyzer.rs#L398) 从FaceSkin和Brows/Eyes/Lips/Teeth/Mouth/OralCavity生成保护alpha，包含膨胀、blur与保护上限；[native_retouch_patch:475–494](../pixelmaster/src-tauri/pm-ai/src/analyzer.rs#L475) 把alpha放入预测RGB的第四通道。**学生端点已经包含教师mask，若直接复用这里再乘现有alpha，就改变了教师作用范围并重复衰减。**

### SDK分析、缓存与上传

[pm-sdk/lib.rs:262–307](../pixelmaster/src-tauri/pm-sdk/src/lib.rs#L262)：`Session::analyze(force)`用source stamp与`AnalysisCacheKey`检查/读取缓存；无缓存才`configure_ai_runtime()`并创建`NativePhotoAnalyzer`；推理后复查源文件和模型身份，再写缓存、`install_analysis`。不是每次滑杆事件都重新分析。

[pm-sdk/pipeline.rs:173–198](../pixelmaster/src-tauri/pm-sdk/src/pipeline.rs#L173)：上传68通道local mask bank、portrait RGBA mask，并把`analysis.retouch_patches`交给`engine.replace_automatic_inpaint_patches()`。

[product_halide.rs:1099–1113](../pixelmaster/src-tauri/engine/src/product_halide.rs#L1099)：automatic repair base与manual ROIs合并，patch总数≤16，manual flags有独立语义；[1074–1093](../pixelmaster/src-tauri/engine/src/product_halide.rs#L1074) 检查repair cache的source_id、source尺寸/revision。**这是修复ROI的单一缓存，不是可区分两种学生效果、两种程度和不同依赖源图的缓存。**

Qt也直接走现有引擎ABI：[CanvasPanel.cpp:498–509](../pixelmaster/qt/panels/CanvasPanel.cpp#L498) 调`pm_engine_set_retouch_patches`；[retryRenderer:400–452](../pixelmaster/qt/panels/CanvasPanel.cpp#L400) 会重传repair、mask和geometry。因此只改pm-sdk不能自动使Qt产品入口接到新功能；新endpoint sidecar也需纳入Qt恢复/清理生命周期。

[pm-sdk/lib.rs:321–369](../pixelmaster/src-tauri/pm-sdk/src/lib.rs#L321)：recipe准备会处理DCP，active face变化更新mask，geometry signature变化上传anchor；[pipeline.rs:239–291](../pixelmaster/src-tauri/pm-sdk/src/pipeline.rs#L239) DCP切换会重载源图、重传analysis、清部分render状态。**新端点缓存也必须在其真正输入像素改变时失效；不能仅以photo文件名判缓存命中。**

## 3. 两个最小功能接入点（建议，不是已实现）

### 接入点A：独立可选学生执行器与满强度端点缓存

新增 `pm-ai/src/student_endpoint.rs`，不要替换`SkinRetoucher`或`NativePhotoAnalyzer`的现有核心模型列表。

- 显式配置研发开关及两份路径，例如`PM_STUDENT_ENDPOINTS=1`、`PM_STUDENT_TEXTURE_MODEL=/.../textured-v4-strength100-10k-5090.onnx`、`PM_STUDENT_NEUTRAL_MODEL=/.../neutral_gray-v4-strength100-10k-5090.onnx`；名称仅为建议，当前源码没有这些变量。
- 新执行器合同：RGB float NCHW0..1、只pad16/裁回、不擅自减mean/转BGR/缩放整幅图；模型raw输出先clip，保存独立source与endpoint；degree0直接源图且不创建ORT session。
- 模型文件、export sidecar、teacher清单与固定preset逐项核验，不能只看文件后缀或报告`passed`。Rust manifest登记固定bytes/SHA；伴随记录teacher与split身份。
- 缓存至少包含source identity/revision、**实际输入像素域/颜色管线revision**、ROI/尺寸/仿射、模型SHA、preset、teacher/postprocess revision、full-strength endpoint标志。degree不进入推理缓存key，仅影响后续混合。
- 缺模型、关闭入口、未通过hash或未知preset：记录具体不可用原因，现有生产路径继续；不是悄悄换用其他学生或把错误视为成功。
- 源图和端点如在不同颜色域，不能直接相减。先限定512²、明确的普通RGB照片研发测试，再验证宿主RAW渲染域。

配置入口优先放`pm-sdk/src/config.rs`显式可选字段（并在Qt启动处通过相同规范设置），Session持有独立模型和端点缓存。不要只在`NativePhotoAnalyzer::analyze`的启动阶段生成一次就永不失效；也不要拖动degree触发全套人脸/身体模型。

### 接入点B：专用endpoint sidecar＋两个明确UI程度字段

新增“自训质感磨皮（研发）”与“自训面部中性灰（研发）”，key建议`studentTextureDegree`、`studentNeutralGrayDegree`，均0..100默认0；配合显式后端选择。先不重用`skinTexture`、`keepTexture`、`neutralGrayStereoscopic`，不改变旧工程语义。可在稳定后设计`skinSmooth`的可选后端，而非现在直接替换。

引擎需要专用可区分preset的endpoint sidecar，例如`set_student_endpoint(kind, source_descriptor, endpoint)`，程度另为标量。它应沿用源事务锁/身份校验的思想，但**不能占用automatic_inpaint repair槽**。混合只做：

```text
E = clamp(endpoint,0,1)
out = S + saturate(degree/100)*(E-S)
```

不再乘face_mask；不再`2R-1`；不使用`blemish`程度控制；不叠加旧skin_smooth/neutral gray算法造成双重修饰。degree=0不加载/执行新模型，旧工程不开启时结果应逐值保持。

两种效果组合顺序必须显式：若选择“磨皮→中性灰”，中性灰的source是磨皮后的像素，磨皮程度变化会使中性灰端点输入失效。简单把两张基于同一原图预测的端点按任意顺序覆盖，不等于两模型串联。第一轮可先每次只启用一种，稳定后再引入有序DAG和依赖缓存。

Qt链需从新控件→持久化→PmAdjustments/独立可选参数→专用sidecar/标量做到预览和导出一致。若扩展PmAdjustments跨ABI，必须同步Rust C ABI、Qt生成头、SDK/协议ABI资格和默认值测试；不要手改某一端头文件而保持其他端旧布局。更保守的研发版本可先采用新增JSON key＋版本化setter，仍须明示旧消费者行为。

## 4. 坐标、色彩、人物与缓存的实际限制

1. **源坐标与ROI**：[analyzer.rs:448–464](../pixelmaster/src-tauri/pm-ai/src/analyzer.rs#L448) 用ProxyTransform映射原图rect；这不是训练时的FFHQ对齐裁剪。不能直接认定student在任意人脸大小/旋转/背景比例上已合格。应记录训练512²与产品source ROI之间的缩放策略，另做资格验证；本轮不指定擅自拉伸到512的方案。
2. **色彩**：现有 `decoded_rgb_roi` 第467–472行从DecodedImage通道取值×255并round到u8；`decoded_rgb_channel`完整颜色解释、源RAW工作域和Halide阶段顺序未在本轮继续读完。因此不能声称`DecodedImage`任意像素可直接作为训练的sRGB0..1。必须核定色域、transfer function、DCP/白平衡/曝光相对位置后落合同。
3. **active face**：现有mask bank按slot组织，SDK的active face只更新portrait mask/geometry；学生endpoint内含教师mask，没有新的源ROI/人物归属缓存时，不可直接用现有active_face再遮罩声称支持单人选择。第一轮清楚标为单图/单功能研发，人物选择另验。
4. **几何变化**：crop、rotate、reshape、source_mapping变化和输入内容变化要区分。只能纯显示坐标变换且endpoint与source同变换时复用；实际网络输入改变则失效。Canvas已有renderSerial与sourceMapping，不代表新异步端点天然防止陈旧结果回写。
5. **缓存读取与渲染恢复**：现有analysis缓存/repair cache有版本/源身份门槛；新preset各自要有sidecar版本，空cache应明确清除旧图端点。retryRenderer需恢复新sidecar，关闭图像/换图需释放，取消推理不得晚到覆盖新图。
6. **分块**：Python支持pad16不意味着产品全RAW低显存分块已经合格。端点与source的同坐标、halo/overlap、边缘权重、可重现的导出结果需单独验证；不能以ONNX动态shape代替高分辨率SLA证据。
7. **范围差异**：Face0..100端点插值成立；BodyZXH的业务×2与mask后saturate、肚脐保护不由本次两个学生自动覆盖。不要把“面部中性灰”入口改名为“全身中性灰”。

## 5. Manifest与资格门禁：已存在，不能用“自训”自动越过

实读 [model_manifest.rs:17–116](../pixelmaster/src-tauri/pm-ai/src/model_manifest.rs#L17)：manifest编译进二进制；每模型要求唯一id/filename、bytes、64位hex SHA、HTTPS source URL及固定revision，许可/训练数据/evidence非空，approval只能`approved/development_only/blocked`。

[verify_file:201–235](../pixelmaster/src-tauri/pm-ai/src/model_manifest.rs#L201) 在加载前做bytes与SHA校验。[artifact_dependency_digest:127–188](../pixelmaster/src-tauri/pm-ai/src/model_manifest.rs#L127) 已有按模型固定身份、后处理revision、schema revision建立依赖摘要的工具，可复用给学生endpoint cache。

[release_check:238–255](../pixelmaster/src-tauri/pm-ai/src/model_manifest.rs#L238) 的**实际实现只筛required模型**，要求approved＋commercial_use/redistribution allowed；`required=false`的学生因此不一定触发该函数的发布拒绝。另一方面 [config/model-manifest.json:4–7](../pixelmaster/config/model-manifest.json#L4) 的policy要求development_only不得进公开/商业包。**可选≠可分发**：接入时还需实际打包文件allowlist检查，而不是靠required=false绕过policy。

当前manifest的自训SegNeXt条目第163–189行仍是`development_only`、commercial/redistribution blocked；ModelScope条目第193–240行同为研发。学生新条目应如实列FFHQ图像许可、图灵教师来源、student训练/导出合同与artifact SHA；本轮没有认定其商业许可或再分发已通过，不把训练算法代码许可替代教师/数据/权重权利。

## 6. 建议改动文件（后续实施清单，本轮未改）

| 文件/范围 | 最小职责 |
|---|---|
| 新`src-tauri/pm-ai/src/student_endpoint.rs`、`pm-ai/src/lib.rs` | 独立可选ORT执行器与endpoint类型；只载两个已验收student，不触碰旧retoucher。 |
| `config/model-manifest.json`、`pm-ai/src/model_manifest.rs`对应tests | 登记选定制品固定身份、degree100合同、来源与研发资格；新增测试不能仅改模型总数断言。 |
| `pm-sdk/src/config.rs`、`lib.rs`、`pipeline.rs` | 显式路径/开关，prepare/cache/invalidation/cancellation，缺文件fallback、逐图source身份。 |
| 引擎`product_halide.rs`与对应C API/contract协议 | 独立两类endpoint sidecar，缓存源身份，degree标量混合，不借automatic repair通道；preview/export同序。 |
| `qt/PortraitControls.h`、`PortraitPanel.cpp`、`MainWindow.cpp`、`CanvasPanel.*` | 两项研发控件或可选后端，JSON持久化/undo/reset/异步更新与renderer恢复。 |
| `qt/include/pm_engine.h`与实际头生成/ABI测试入口 | 仅在决定新增ABI后同步生成，不能独立手改。 |
| analysis cache相关（若选择持久化endpoint） | 新artifact/preset/source-domain schema，不让老cache被当作新端点；初版可仅Session内存缓存。 |

`pm-domain`是否需要新增domain事件/参数类型在本轮未闭合；目前不能无证据指定重构它。Rust `session.rs`实际ORT provider选择未本轮展开，先复用既有初始化但单独测设备/线程/回退，不声称GPU零拷贝已存在。

## 7. 小而有意义的测试顺序

1. **纯算术**：S/E固定fixture，degree0逐值源图、不创建session；100为clip后E；25/50/75线性；不能重复mask/LinearLight；NaN和非法degree拒绝。
2. **Rust/Python/ORT对齐**：同一真实512²图片和奇数非方形尺寸，验证RGB NCHW、pad16/裁回、full endpoint、degree档位，与训练仓库 [student.py](turing_sdk/student.py) 的真实CPU输出对照。degree每次更新用session计数证明不再次推理。
3. **缓存合同**：换源/DCP/模型SHA/ROI/颜色管线revision/前序效果使缓存失效；纯degree变化不失效；取消/换图防旧结果晚到覆盖；错hash/缺模型保留旧功能。
4. **UI与工程**：研发入口默认0且关闭；新key可保存/恢复、undo/redo、reset；现有33个control key/默认值不变；禁止把keepTexture和skinTexture视为学生程度。
5. **渲染合同**：同一source空间endpoint在fit/zoom/crop/rotate上的preview与export对应；renderer retry和clear source确实清理/恢复sidecar；既有自动/手动修复patch不丢失、16patch预算不被学生占用。
6. **真实照片资格**：FFHQ单脸之外，侧脸、遮挡、不同皮肤/年龄、多人、普通JPEG与真实RAW；512²结果通过不能直接外推25MP/SLA。分别观察teacher/学生/误差放大和背景改动，不只看平均PSNR。
7. **打包门槛**：显式development_only学生不进公开包；manifest/code allowlist和选定模型身份同时检查，不因required=false而漏过。

这些是后续建议，本轮没有执行测试或暗称通过。

## 8. 相关工作区变更与实施冲突

只运行指定路径的`git status --short --untracked-files=normal`，未检查或列举build/newbuild证据目录内容。审查时观察：

```text
 M src-tauri/pm-ai/src/analyzer.rs
 M src-tauri/pm-ai/src/lib.rs
 M src-tauri/pm-ai/src/native_capi.rs
 M src-tauri/pm-ai/src/retouch.rs
 M src-tauri/pm-ai/src/session.rs
?? src-tauri/pm-ai/examples/
?? src-tauri/pm-ai/src/analysis_cache.rs
?? src-tauri/pm-sdk/
```

在这次限定status输出中，Qt、pm-domain与config/model-manifest.json没有变更项；不推断其他未检查范围干净。没有stash/reset、checkout、格式化、编辑或build宿主。后续实施必须与这些未提交内容协调，特别不要覆盖`pm-sdk`整个未跟踪目录，也不要因其untracked就当不存在。

## 可交付状态

本报告已基于实读源码给出两个独立最小功能入口与必须保留的fallback。当前没有学生产品接入完成的证据：尚缺具体Halide美颜阶段/颜色域、Qt新增endpoint ABI、实际应用preview/export/人物选择一致性与商业发布资格。先小范围可选研发接入、逐项验收，再考虑替换默认算法。

## 9. 后续已实施：独立研发执行器与CLI（不含Qt/默认产品接线）

在lead新授权的两个互斥scope中新增：

- [student_endpoint.rs](../pixelmaster/src-tauri/pm-ai/src/student_endpoint.rs)：409行，SHA256 `c2fe4d02413b67d6c7101b6c2bdcfa69bce86ddb2c60945a591a0ed125755690`。
- [example student_endpoint.rs](../pixelmaster/src-tauri/pm-ai/examples/student_endpoint.rs)：89行，SHA256 `4cabc32d51da7bfe5e9cee079b8400401cec69f3bd23ffb1dff2037581170be8`。

只新增这两个源码文件，没有改`lib.rs`、config、SDK、Qt、Halide、C ABI或analyzer。两新路径写入前均不存在，写入后git状态仅为各自`??`。普通仓库无需REA，未反编译、下载、安装或使用GPU。

执行器API：`StudentEndpointModel::new_research(preset, StudentPaths)`，`process(&SourceRgb, degree)`，`prepare(&SourceRgb) -> PreparedEndpoint`，`prepared.at(degree)`。输入为自有不可变RGB f32结构，验证范围/finite/extent；edge-repeat pad16→NCHW，推理后验证形状/finite，裁回并clip。缓存有独立source/endpoint所有权，滑杆复用不推理。degree0精确返回source副本，不加载ORT、不读模型进入Session；constructor仍先验证固定制品来源。

模型allowlist仅指定已完成10k两个学生（各19,616,960B）：textured SHA `38bb20c2473301643372fc1db9db8410e0a10d4dc06357040becbf0396b48816`、neutral_gray SHA `c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627`；同时固定各自export sidecar SHA、split合同SHA、teacher signature，验证同内容teacher manifest（允许显式搬迁路径，固定SHA `035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f`）、单功能Params程度100及blend模式。不是把外部sidecar自报哈希当完整信任来源，也没有登记为商业approved。

ORT使用现有`session::ensure_ort_dylib` fallible动态加载器，创建独立CPU Session。已实读ort rc13默认可继承Environment execution providers，故显式`with_no_environment_execution_providers`并设置CPU EP，避免全局CUDA配置使研发例子意外占GPU。未调用现有`pm_session`的生产manifest路径；此处为独立固定local-research allowlist，后续产品仍需正式manifest和打包门禁。

示例以`#[path]`加载新模块和原session模块、引用现有`pm_ai::model_manifest`，不要求先修改库导出。仅支持普通JPEG/PNG单图，不宣称RAW域正确。示例拒绝覆盖输出文件，`--slider-dir`可从一次缓存生成0/25/50/75/100五档。

已验证：

```bash
cd /home/choco/Downloads/pixelmaster/src-tauri
cargo check --offline -p pm-ai --example student_endpoint
cargo test --offline -p pm-ai --example student_endpoint student_endpoint::tests -- --nocapture
```

离线check使用已有缓存，3.01s退出0；首次8fixture测试6.52s编译通过，补充wrong-artifact负例后最终**9 passed，0 failed，0 ignored**（0.39s编译，fixture0s，DSH任务`bash-fff27eef2d9446cb`已collect）。测试覆盖degree0不加载、clip后混合/无二次mask、非法输入/程度、RGB NCHW/edge padding、奇数尺寸裁回、缓存结果隔离和固定制品拒绝。没有真实ONNX推理证据；实际Rust/Python单图数值对照由lead接续执行。

可复现CPU例子（不自动构建大包）：

```bash
cargo run --offline -p pm-ai --example student_endpoint -- \
  --preset textured \
  --model /home/choco/Downloads/pixelmaster2/exports/textured-v4-strength100-10k-5090.onnx \
  --teacher-manifest /home/choco/Downloads/pixelmaster2/data/pairs-v4-strength100-10k/manifest.json \
  --ort-library /home/choco/venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0 \
  --input /path/portrait.png --output /path/new-preview.png --degree 50 \
  --slider-dir /path/new-slider-output
```

Cargo缓存位置为`/home/choco/Downloads/pixelmaster/src-tauri/target`，示例普通二进制预期位于`target/debug/examples/student_endpoint`。未来将模块导入pm-ai库后无需示例的session重复include；当前未改变应用全局默认路径。Qt/UI、预览导出颜色域、source/ROI sidecar和生产生命周期仍未接线，本节不能解释为产品已接入完成。
