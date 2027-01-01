# 本地人像精修引擎

PixelMaster 在 SDK 中登记了 **57 个精修阶段**。一个阶段描述一项可调效果怎样获取输入、处理像素和交付结果。多个阶段可以共享一次模型预测，一个阶段也可以依次运行多个模型。下文以实际执行顺序介绍人物归属、缓存失效、保护蒙版和回贴规则。

**定位问题时先看像素在哪里发生变化。** 例如，瘦脸后发束移动，应先检查几何映射和轮廓约束。发束位置没变但被磨皮抹平，应检查精修阶段的皮肤覆盖、头发排除和回贴采样。只有预览缩放或局部视口出现偏移时，再比较原图、模型和目标画布的像素中心。几何实现见[面部与全身塑形](geometric-sculpting-and-liquify.md)。

## 1. 请求、阶段与人物

### 1.1 两层调度与 57 个阶段的执行顺序

[请求执行器](../../rust/pm-sdk/src/execution/stage.rs)用 `RenderStage` 声明基础材料的依赖和生产者。请求校验、源图、合并分析与语义视图准备完成后，渲染命令按准备、渲染、叠图、手工工具、重采样、直方图和发布的顺序推进。精修在渲染过程中运行，执行记录写入当前请求的 [`RenderExchange`](../../rust/pm-sdk/src/execution/exchange.rs)。一次请求中的分块共用这份上下文。

[精修注册表](../../rust/pm-sdk/src/retouch/registry.rs)为每个 `StageId` 登记稳定编号和 `Retouch/<名称>` 组件名。[`STAGE_SPECS`](../../rust/pm-sdk/src/retouch/registry/catalog.rs)按编号索引，[`EXEC_ORDER_IDS`](../../rust/pm-sdk/src/retouch/registry/dependencies.rs)给出模型读取上游像素的顺序。编译时检查编号连续、表项对齐，且每个阶段在执行序列中恰好出现一次。

下表从 0 开始按**执行位置**列出所有阶段。分行只为便于查找。比如 `FaceBlemish` 的稳定编号是 42，执行位置是 17。

| 执行位置 | 阶段，按从左到右的顺序 | 关键依赖 |
|---|---|---|
| 0–4 | `ClothesWrinkle` → `ArmpitFold` → `DoubleChin` → `JawlineEnhance` → `DoubleChinShadow` | 双下巴折痕和阴影分处下颌线前后，阴影还读取下颌线强度。 |
| 5–11 | `HairColPos` → `HairColNeg` → `HairGray` → `HairFlyaway` → `HairStrand` → `HairSmooth` → `HairGloss` | 匀发色按正负号选一路。两种碎发处理共用前级输入。 |
| 12–16 | `FaceSkinUnify` → `BodySkinUnify` → `HairPart` → `NeckWrinkles` → `StretchMarks` | 身体匀色可读取同一人物的脸部参考。 |
| 17–19 | `FaceBlemish` → `FaceMole` → `TattooRemove` | 祛痣之后结算祛瑕组的保护。 |
| 20–25 | `HandVeins` → `HandNeutral` → `BodyBlemish` → `BodyBlemishDeep` → `BodyNeutralGray` → `FootVeins` | 手部处理先于身体中性灰。 |
| 26–33 | `CrowFeet` → `ForeheadWrinkles` → `FrownWrinkles` → `NasalWrinkles` → `CheekWrinkles` → `PerioralWrinkles` → `NasolabialFolds` → `MarionetteLines` | 八区共享祛纹输入，联合投影后结算本组胡型保护。 |
| 34–39 | `EyeDarkCircles` → `EyeBag` → `EyeAegyosalRemove` → `EyelidTape` → `BeardStubble` → `BeardShadow` | 卧蚕保留调制祛眼袋。主动祛胡渣先于祛胡青。 |
| 40–46 | `FaceTexturedSmooth` → `FaceNeutralGrayFlat` → `FaceNeutralGrayStereo` → `FaceFeatureLighting` → `FaceContourLighting` → `Plump` → `FaceDeoil` | 联合立体模型和独立光影阶段择一路。去油后结束面部保护组。 |
| 47–51 | `EyelidEnhance` → `EyeRedness` → `EyeWhiten` → `LipWrinkles` → `MakeupRemoval` | 眼白与祛红血丝共用输入。主动卸妆位于护妆组之后。 |
| 52–56 | `TeethRepair` → `TeethBlemish` → `TeethEdge` → `GlassesGlare` → `ClavicleEnhance` | 牙齿横带可传递前次结果。眼镜与锁骨独立判断覆盖。 |

当前[强度映射](../../rust/pm-sdk/src/retouch/params.rs)保留 `EyeAegyosalRemove` 和 `EyelidTape` 的编号，两者强度恒为零。“保留卧蚕”由 `EyeBag` 的辅助分割控制。登记数量不能用来推算可操作滑杆数、模型文件数或单次推理次数。

### 1.2 每个阶段共有的约定

`StageSpec` 声明模型预设、区域形状、输入方向、语义域、几何影响范围、保护区、预热优先级、高清取样和 GPU 合成能力。[调度器](../../rust/pm-sdk/src/execution/plan.rs)按请求强度和视口筛选依赖，生成可并行波次。[精修执行器](../../rust/pm-sdk/src/retouch/render/stage_executor/mod.rs)仍按登记的执行顺序处理阶段。同一波次只说明依赖已满足，实际并发和批大小由算子及设备决定。

`DomainMask` 包含面部皮肤、身体皮肤、眼睛、牙齿、头发和衣物六个像素域，另有 `FACE_TONE_REFERENCE` 表示脸部参考色依赖。相交阶段通常读取更早的结果。祛纹八区、两路碎发、祛红血丝与亮眼分别从各自组的同一输入估计修正。`WarpZoneMask` 记录画幅、眼、鼻、嘴、下颌脸颊、身体、头发七类几何变化。缓存失效按目标和保护区影响范围的并集计算。

每个阶段用 `StageMaterialContract` 列出依赖、读取的材料和产物。精修阶段统一交付 `protectedRetouchDelta`，实际载荷可以是稀疏裁片、GPU 图集或带专用投影的阶段数据。[执行记录](../../rust/pm-sdk/src/execution/exchange.rs)中的 `Ready` 需要绑定具体产物及缓存访问结果。零强度和本次不需要的阶段记录为 `Identity`，失败或取消记录为 `Failed`。局部视口内确认无贡献的 `ProvenNoOp` 只对已验证的矩形和依赖范围有效，不能据此跳过整图处理。

```mermaid
flowchart TD
    A["固定请求、人物选择、几何和可用模型"] --> B["准备区域与语义蒙版"]
    B --> C{"缓存质量、上游和覆盖均匹配？"}
    C -->|是| G["绑定当前阶段材料"]
    C -->|否| D["按需重放已完成的上游像素"]
    D --> E["裁切、配准、推理和输出保护"]
    E --> F["核对取消状态并提交材料"]
    F --> G
    G --> H["应用强度和子项，投影到目标画布"]
    H --> I["在组边界按蒙版恢复入口像素"]
```

[`StageRoutes`](../../rust/pm-sdk/src/retouch/request.rs)固定一次请求使用的模型和适配器。通用端点使用[模型池](../../rust/pm-sdk/src/retouch/model_pool.rs)，专用阶段可以管理自己的会话，独立执行的阶段可接受 SDK 选定的设备。牙齿与眼镜还要检查取得的模型是否支持横带输入。显式请求所需的模型、模板或外部权重不符合接口要求时，预检或加载会报告错误。`allow_gpu_fallback` 表示该功能存在着色器处理路径，不能据此忽略损坏的模型或推理失败。

[区域策略](../../rust/pm-sdk/src/retouch/registry/roi.rs)分别决定普通合成、重叠归一化和高清补偿如何使用蒙版。模型已经接受软蒙版的阶段可以只检查输出是否在允许区内。多块碎发修复按累计羽化权重归一，其他需要归一化的裁片按覆盖处理。高清补偿读取模型原始蒙版，另有自己的处理顺序。这样可避免同一软边在输入、回贴和补偿中被无意重复削弱。

### 1.3 人物选择、角色与蒙版归属

[语义库](../../rust/pm-render-contract/src/semantics.rs)每个人物槽有 17 个基础通道。稠密布局为 4 槽共 68 通道，稀疏布局用人物矩形存储，逻辑上限为 50 槽。实际处理按 `bank.slots()` 遍历。`slot_faces` 将语义槽映射到检测人脸，二者的序号可能不同。手工角色覆盖表有 16 项，按检测人脸索引。另一个独立限制来自[通用裁片推理](../../rust/pm-sdk/src/retouch/features/delta/inference.rs)，同批最多 4 个区域，偏好 CUDA 的端点一次准备 1 个区域。专用网络按各自的输入形状决定批大小。

[角色解析](../../rust/pm-ai/src/person_role.rs)优先使用有效手工覆盖，其次使用 `person_role.onnx` 的预测，缺失预测时按 `Female` 处理。可选模型读取 `face_rgb [1,3,128,128]`，输出 `role_logits`，也可带 `age_norm`。全员或指定角色筛选与当前选脸共同限定目标。关闭智能角色保护时，已选人物的倍率为 1。没有关联人脸的身体或服装槽，只有全员且未指定单脸时才取得通用倍率。

下表是[精修阶段分类](../../rust/pm-sdk/src/retouch/role_routing.rs)对应的智能保护倍率。表中计数包含保留编号。专用阶段可能把倍率用于准入、残差或通道增益，具体位置见后文。

| 类别 | 阶段数和范围 | 女士 | 男士 | 儿童 | 长辈 |
|---|---|---:|---:|---:|---:|
| `SkinSmooth` | 7，质感、平光与联合立体中性灰、脸体匀色、身体和手部中性灰 | 1 | 0.45 | 0 | 0.25 |
| `Blemish` | 8，脸部祛瑕与痣、身体两路祛瑕、妊娠纹、手足青筋、纹身 | 1 | 0.85 | 0.25 | 0.45 |
| `Wrinkles` | 12，八区祛纹、颈纹、唇纹、双下巴两阶段 | 1 | 0.55 | 0 | 0.35 |
| `EyeCare` | 6，黑眼圈、眼袋、祛红血丝、亮眼及两个保留编号 | 1 | 0.75 | 0.20 | 0.40 |
| `Deoil` | 1，面部去油 | 1 | 1 | 0.30 | 0.70 |
| `Reshape` | 3，下颌线、腋下褶皱、锁骨 | 1 | 0.25 | 0 | 0.15 |
| `Makeup` | 5，独立五官光影、独立轮廓光影、饱满、眼皮、卸妆 | 1 | 0 | 0 | 0.20 |
| `HairAndClothes` | 15，头发八阶段、祛须两阶段、牙齿三阶段、衣服、眼镜 | 1 | 1 | 1 | 1 |

要区分**编辑目标**和**遮挡者**。选中某张脸后，另一个人的手、头发或衣物仍可能覆盖目标。各阶段从目标槽位读取允许编辑的范围，并按需检查其他槽位。角色与单脸筛选改变可用区域，可能导致重新准备蒙版或推理。

### 1.4 如何新增和维护一个精修阶段

先判断调节项改变的是模型输入、缓存材料，还是现有结果的合成强度。只有需要独立执行和失效的效果才分配新的阶段编号。纯几何、局部调色和 GPU 叠加效果沿用各自管线。

| 维护任务 | 实现入口 | 核对要点 |
|---|---|---|
| 定义控制项 | [默认值](../../rust/engine/src/render_types/defaults.rs)、[联动](../../rust/engine/src/render_types/linkage.rs)、[强度校验](../../rust/pm-sdk/src/retouch/validation.rs)、[分析需求](../../rust/pm-sdk/src/session/analysis/requirements.rs) | 区分未提供、显式零和初值。核对主项、左右分侧、单人编辑及直接导出。 |
| 注册阶段 | [登记表](../../rust/pm-sdk/src/retouch/registry/catalog.rs)、[顺序与依赖](../../rust/pm-sdk/src/retouch/registry/dependencies.rs)、[角色映射](../../rust/pm-sdk/src/retouch/role_routing.rs) | 在稳定编号末尾追加 ID，再确定执行位置、读写域、共享输入截止位置、重叠和保护规则。 |
| 取得输入与模型 | [执行路由](../../rust/pm-sdk/src/retouch/request.rs)、[处理入口](../../rust/pm-sdk/src/retouch/render/stage_executor/process.rs)、[模型标识](../../rust/pm-sdk/src/retouch/render/plan.rs) | 核对张量名、通道、精度、方向、模板与输出单位。专用适配器可能自行定位，不能统一按方形 ROI 是否为空跳过。 |
| 约束修改范围 | [语义采样](../../rust/pm-sdk/src/retouch/features/rois/semantic_sample.rs)、[蒙版模式](../../rust/pm-sdk/src/retouch/features/mask_cache/modes.rs)、[遮挡](../../rust/pm-sdk/src/retouch/features/occlusion.rs) | 分开描述模型可见范围、允许回贴范围和组保护。区分无标签、空蒙版与无效分析。 |
| 接入合成与缓存 | [阶段材料](../../rust/pm-sdk/src/retouch/pixels.rs)、[子参数](../../rust/pm-sdk/src/retouch/params/components.rs)、[依赖键](../../rust/pm-sdk/src/retouch/keys.rs)、[回贴](../../rust/pm-sdk/src/retouch/stages/projection.rs)、[GPU 策略](../../rust/pm-sdk/src/retouch/gpu_compose/blend_policy.rs) | 覆盖首次计算、缓存恢复、条带输入、最终成片及高清差量。会改变下游像素的子项须进入相应依赖键。 |

## 2. 滑杆如何变成实际强度

新旧配方都按当前规则解释。[工程与配方的文件版本](processing-versions.md)描述可保存的字段，不能切换算法。[参数定义](../../rust/engine/src/render_types/adjust.rs)保留用户输入，[联动函数](../../rust/engine/src/render_types/linkage.rs)计算有效值，SDK 再按模型合同选择执行阶段。参数初值以 [`AdjustParams` 默认值](../../rust/engine/src/render_types/defaults.rs)为准。以下乘积都按百分数计算，`P(M,C) = clamp(M,0,100) × clamp(C,0,100) / 100`，显式填写的零有效。

| 控制 | 规则 | 可核对的例子 |
|---|---|---|
| 祛胡须 | 总量默认 0。胡青、胡渣各默认 100，分别取 `P(总量,子项)`。 | 总量 50、胡青 100、胡渣 0，只启用 50 的胡青。 |
| 胡型保护 | `retouch_beard_protect > 0.5` 开启。只约束受保护的皮肤编辑，不降低主动祛须强度。 | 只开祛胡渣时，切换护须不改变祛胡渣的权重。 |
| 双下巴 | 总量默认 0，折痕、阴影默认 90、80，分别取乘积。双网分别运行，单端点在合成时使用两个乘积。 | 总量 50 对应折痕 45、阴影 40。总量为零时两路均关闭。 |
| 立体中性灰 | 总量默认 0，五官、轮廓默认 80、80。总量 ≤ 1 或两个子项都 ≤ 1 时关闭。激活后五官取乘积，轮廓取 `max(P(总量,轮廓),10)`。 | 总量为 60 时，默认两路均为 48。将轮廓调到 0，五官仍为 48，轮廓为 10。 |
| 法令纹 | 左右侧分别取 `max(总量,同侧值)`，再转为祛纹增益。登记强度取三者最大值。 | 总量 40、左 60、右 0，两侧分别以 60 和 40 进入曲线。 |
| 单眼皮 | 款式取整为 5 且强度在 `(0,100]` 时，有效强度固定为 100。零档关闭。 | 25、50、100 对已通过准入的眼睛使用同一擦除强度。切回其他款式仍读取原来的滑杆值。 |
| 发丝柔顺 | 主项默认 0，发丝调整默认 100。主项决定启用和细节层，发丝调整控制替换层。两项归一化值均小于 0.001 时跳过。 | 主项为零时，单独改变发丝调整不会启动柔顺。主项有效且替换为零时，仍可保留细节层。 |

[`SparseSubParams`](../../rust/pm-sdk/src/retouch/params/components.rs)把生效的子项传给合成和缓存。不能仅比较阶段总量。例如，左右法令纹互换、立体两通道互换或发丝替换量改变，阶段最大强度可能不变，下游模型看到的像素却会变化。单眼皮模式下隐藏的褶线几何参数在计算键中归一到 50，编辑值仍保留。

## 3. 从蒙版到成片

### 3.1 坐标、采样和允许修改的区域

[`SemanticPoint`](../../rust/pm-sdk/src/retouch/features/rois/semantic_sample.rs)以包含视口原点的画布像素为输入，沿几何映射回到源图，再换算到分析代理图的像素中心。同一点的基础语义、精细标签和其他人物共用四个采样邻点。各效果仍需明确先对邻点做分类排除，还是先插值后判断置信度。两种顺序在头发、手指和镜框等细边处会得到不同结果。

[`Orientation`](../../rust/pm-render-contract/src/orientation.rs)区分像素中心和半开矩形边界。镜像时，像素索引用 `w - 1 - x`，矩形边界用 `w - x`。需要正向输入的裁片连同 RGB 和辅助平面一起转正，回贴时恢复画布方向。裁剪、拉直和形变仍包含在几何映射中。

| 共用实现 | 使用范围和必须保留的差异 |
|---|---|
| [模板读取](../../rust/pm-ai/src/model_paths/landmarks.rs)与[画布映射](../../rust/pm-sdk/src/retouch/features/affine/template.rs) | 194 点模板先校验字节数与 SHA-256，再按小端 `f32` 解码并检查有限值。代理坐标在无形变时仍可能需要按原图比例缩放。去油的 142 点二进制模板和质感磨皮的 JSON 点集分别解析。 |
| [拟合](../../rust/pm-sdk/src/retouch/features/affine/landmarks.rs)与[仿射类型](../../rust/pm-render-contract/src/geometry/affine.rs) | 黑眼圈和下颌线保留原生 `f32` 全脸定位及裁片内二次拟合。眼袋与眼皮共用逐点累加方差的 `f64` 拟合。唇纹和面部祛纹处理横轴反射。保留各自的退化阈值、反射轴和运算顺序。 |
| [定点采样](../../rust/pm-sdk/src/retouch/features/affine/grid.rs)、[连续采样](../../rust/pm-sdk/src/retouch/features/affine/continuous.rs)与[缩放](../../rust/pm-sdk/src/retouch/features/resize.rs) | 定点路径分别舍入行列贡献到 1/1024 像素，双线性权重取 1/32 网格。眼袋检查相加后的坐标，黑眼圈和下颌线分别约束行列贡献。颈纹裁片与去油浮点残差保留连续坐标。上眼皮另用[双三次采样](../../rust/pm-sdk/src/retouch/features/eyelid_v2/sampling.rs)。 |

模型输入蒙版、输出允许区和最终保护层各有职责。以[面部中性灰](../../rust/pm-sdk/src/retouch/features/skin_db.rs)为例，使用当前槽的脸部皮肤，遍历全部槽排除眼眉、头发、衣物、唇齿、颈部、手臂和眼镜，向内羽化后的覆盖不超过原始蒙版。立体两路对 `EyeGlasses > 0.1` 的位置直接否决。[饱满](../../rust/pm-sdk/src/retouch/features/rois/plump.rs)则在整张分析图的 194 点外轮廓内判断可见皮肤是否达到 20%，避免把局部视口内恰好可见的一小块皮肤当成整张脸。

[身体区域](../../rust/pm-sdk/src/retouch/features/rois/semantic_sample/body.rs)按部位使用不同排除规则。足部先按左右脚及小腿证据确定侧别，再排除鞋袜、衣物和其他人物。妊娠纹、锁骨、足部及纹身都禁用直接从模型网格混合的 `Gpu512` 路径，保留目标像素上的归属检查。

### 3.2 妆容和胡型保护按组恢复

[`GroupRestore`](../../rust/pm-sdk/src/retouch/makeup_protect/groups.rs)在有贡献的受保护阶段开始前保存该组的输入。前面没有生效阶段时可直接使用基底。有前级修改时保存当前 RGB。即使末项滑杆为零，也要经过对应边界。两个保护层同时结算时，先恢复妆容，再恢复胡型。

| 执行位置 | 妆容层 | 胡型层 |
|---|---|---|
| 17–18，祛斑祛痘至祛痣 | 祛痣后结束本组 | 祛痣后结束本组 |
| 26–33，面部祛纹 | 面部组从首个活跃且涉及脸部皮肤的阶段开始 | 木偶纹后结束祛纹组 |
| 34–39，眼周和主动祛须 | 延续面部组，只有涉及 `FACE_SKIN` 的阶段能发起本组 | 此段不发起护须恢复，保留主动祛须 |
| 40–46，质感磨皮至去油 | 在 `FaceDeoil` 边界结束面部组 | 重新保存入口，在 `FaceDeoil` 边界结束 |
| 47 及以后 | 后置眼唇、卸妆等阶段在上述恢复后执行 | 不再恢复前级胡型 |

例如，同时开启祛纹、祛须和磨皮时，祛纹组先恢复胡须区域。主动祛须随后生效。磨皮组重新记录此时的画面，恢复时保留已经完成的祛须。如果所有组始终恢复到未编辑的源图，后面的磨皮会把刚去掉的胡须带回来。

[妆容保护](../../rust/pm-sdk/src/retouch/makeup_protect.rs)在能读取解码图像时结合局部颜色、皮肤和关键点构造保护场，缺少解码图像时使用语义代理。[胡须裁片](../../rust/pm-ai/src/body_parser/beard.rs)取人脸解析的独立 `AUX_BEARD` 输出，保留达到 128 的字节覆盖，做半径 3 的三角模糊，再按最大连通区域定位。裁片两边至少各 5 像素。[护须选择](../../rust/pm-sdk/src/retouch/makeup_protect/beard.rs)仅合并有效且被选中的人物，重叠位置取最大值。纯 22 类解析、未匹配到人物或没有可靠胡须信号时不补画蒙版，远景细胡渣可能得不到保护。

CPU 按字节混合。将保护覆盖乘 255 后四舍五入为权重 `m`，其中 255 映射为 256。设入口色为 `b`，组末色为 `p`，每通道写入 `((256 - m) × p + m × b) >> 8`。零权重或两者量化后相同的像素跳过，保留 alpha。[GPU 路径](../../rust/pm-sdk/src/retouch/gpu_compose/protection.rs)在图集中分别保存两层蒙版，按需插入快照与恢复操作。[高清残差](../../rust/pm-sdk/src/retouch/gpu_compose/hd_roi.rs)也按对应保护层衰减。底层 `QhqProtect` 需要显式辅助平面和权重，配方中的胡型保护不会设置该混合权重。

### 3.3 上游像素、缓存和条带回放

[执行器](../../rust/pm-sdk/src/retouch/render/stage_executor/mod.rs)将请求保存为 `FrameExchange`，为各阶段绑定 `StageExchange`。准备边界 `GeometryAndSemantics` 负责几何和语义。处理边界 `OrderedUpstreamPixels` 还要验证有序上游的实际内容。[输入准备](../../rust/pm-sdk/src/retouch/render/stage_executor/input.rs)按需将基底推进到当前模型所需的前缀。已执行的组保护也进入下游输入。

- [缓存查找](../../rust/pm-sdk/src/retouch/render/stage_executor/cache.rs)检查上游、质量、请求矩形和采样边缘。模型或伴随文件变更会使依赖其输出的阶段失效。临时回退的材料限当前视图使用。[持久化请求缓存](../../rust/pm-sdk/src/retouch/request_cache.rs)只接收符合条件的精确静止预览材料。拖动期间的近似结果不能充当精确导出结果。
- 更改强度通常可以复用当前模型的原始输出，再重算合成。上游像素改变、角色或保护范围变化、生成器引导变化，都可能要求重新推理。首次交互启用祛斑时，[渲染计划](../../rust/pm-sdk/src/retouch/render/plan.rs)会为它和必要的活动前缀选择精确处理。
- [高清裁片](../../rust/pm-sdk/src/retouch/render/stage_executor/process/hd_inputs.rs)用于符合条件的缩小预览和比较视图。当普通裁片小于模型输入，且原尺寸取样能提供更多像素时，可读原尺寸 L1 局部，或复用同一位置已有的更高分辨率输入。声明支持高清裁片不代表每次都读取原尺寸。
- 当完整 RGB 浮点缓冲超过 [256 MiB 暂存预算](../../rust/pm-sdk/src/retouch/mod.rs)时，[`stage_input_ordered`](../../rust/pm-sdk/src/retouch/stages/rows.rs)从现有 RGBA 基底取请求行，只重放模型所需前缀。最终 CPU 合成由 [`compose_sized_with_view`](../../rust/pm-sdk/src/retouch/stages.rs)分成每条最多 64 行。两者共用 `OrderedRows::replay`，先在循环外应用原生强度，再按行投影并处理组边界。`left` 相对缓存帧，`RgbStrip.origin` 包含画布偏移。未转换为 CPU 可用材料的 `Gpu512` 会报错。

[`NativePatches`](../../rust/pm-sdk/src/retouch/features/native_patches.rs)为黑眼圈、眼袋、质感磨皮、下颌线、双下巴、颈纹、中性灰和去油提供统一的原生矩形及有符号 RGB 差量接口。整帧和浮点条带读取同一批已应用强度的差量。祛纹、唇纹、眼皮及牙齿等保留专门的采样或重叠处理。

[直接投影](../../rust/pm-sdk/src/retouch/render/native.rs)按单独的混合顺序执行，要求每个活跃阶段都能投影到请求表面。混用普通方形裁片、视口内启用衣物金字塔、开启妆容保护、需要实时调色，或存在胡须覆盖且启用了相关皮肤编辑时，均退出该路径。其他配方由[合成入口](../../rust/pm-sdk/src/retouch/render/compose.rs)根据材料及设备能力选择 GPU 或 CPU。运行时选路不会改变配方含义。

## 4. 模型与回贴合同

本节的图像尺寸按宽 × 高书写，张量形状按 `[批次,通道,高,宽]` 书写。一个模型输出可以是目标颜色、带符号差量、控制图或概率。适配器必须先确认各平面的单位和含义，才能选择合成方式。

### 4.1 祛斑祛痘、祛痣与去油

[祛斑祛痘端点](../../rust/pm-ai/src/retouch_endpoint/inference.rs)接受 `rgb_mask [1,4,H,W]`，返回 `repair_and_masks [1,6,H,W]`。登记裁片为 512²。前三通道是修复 RGB，后三通道依次为综合瑕疵、痘印和色斑置信度。端点解码时按皮肤覆盖与允许编辑比例限制各置信度，完全受保护的位置保留输入色。[适配器](../../rust/pm-sdk/src/retouch/features/delta/inference/blemish.rs)把两个输出恢复到画布方向，计算 `Δ = 修复色 − 输入色`。置信度此时尚未乘角色倍率。

[稀疏合成](../../rust/pm-sdk/src/retouch/stages/sparse.rs)、[高清补偿](../../rust/pm-sdk/src/retouch/gpu_compose/hd_roi.rs)和 [WGSL 合成](../../rust/pm-gpu-engine/src/shaders/retouch_composite.wgsl)共用以下分量定义。`B、A、F` 为解码后的三个置信度，`a、f` 为归一化的祛痘、祛斑子项，`s` 为皮肤蒙版，`d` 为归一化主强度。

```text
C(x) = clamp(x, 0, 1) × smoothstep(0.12, 0.26, clamp(x, 0, 1))
全部 = C(max(B, A, F))
色斑 = C(F)
覆盖 = ((全部 − 色斑) × a + 色斑 × f) × smoothstep(0.04, 0.45, s)
```

先校准置信度，再给两部分分配强度。两子项均为 1 时，括号内恰好等于“全部”。[CPU 裁片](../../rust/pm-sdk/src/retouch/features/delta/blemish.rs)将角色倍率乘在 `Δ` 上，GPU 原始图集与高清补偿将它乘在 `d` 上。强度与覆盖相乘后限幅，再按适用的边缘策略合成，同一路径只应用一次角色倍率。

[材料生成](../../rust/pm-sdk/src/retouch/features/delta/inference/output.rs)已移除祛斑专用高频图的计算，`high_freq_512` 为 `None`。即使读到带旧细节平面的缓存，[上传策略](../../rust/pm-sdk/src/retouch/gpu_compose/blend_policy.rs)也因该纹理权重为零而省去上传。底层接口仍能表示这个可选平面。中性灰的 `keep_texture`、S3 高低频和放大时补偿原生裁片细节是独立处理。

[祛痣](../../rust/pm-sdk/src/retouch/guards/anatomy.rs)采用 768² 区域，额外保护鼻孔、眼部和唇内暗区。祛斑使用[睫毛边缘与遮挡判断](../../rust/pm-sdk/src/retouch/features/rois/semantic_sample/face.rs)。[去油](../../rust/pm-sdk/src/retouch/features/qyg_v21.rs)通过 142 点模板对齐，模型读 `rgb_skin [1,4,640,512]`，写 `signed_residual [1,3,640,512]`。关键点最大跨度超过 512 像素时先对齐到 1024×1280，再做 2×2 均值下采样。门槛作用于皮肤覆盖。回贴时从归一化输入色中**减去**有效强度、皮肤覆盖与残差的乘积，再限幅到 `[0,1]`。

### 4.2 八区祛纹共用预测，重叠区只回贴一次

[原生祛纹](../../rust/pm-sdk/src/retouch/features/wrinkles_323/detect.rs)使用 194 点配准到 1536²，缩放到 1024² 后把 RGB 与支持蒙版编码为 `[-1,1]` 的四通道 `t126`。[模型](../../rust/pm-ai/src/wrinkles_323.rs)输出全局门控 `t33`、九通道区域概率 `t67` 和修复 RGB `t427`。保留的有符号残差是同网格上的 `t427 − 输入 RGB`，单位为 RGB 字节值。

| 调节区 | [原始选择器](../../rust/pm-sdk/src/retouch/features/wrinkles_323/selectors.rs)读取的 `t67` 通道，从 0 开始 | [强度曲线](../../rust/pm-sdk/src/retouch/features/wrinkles_323.rs) |
|---|---|---|
| 抬头纹、川字纹 | 分别为 1/2、1 | 线性 |
| 鱼尾纹、鼻背纹 | 分别为 4/5/7、1/4/8 | 平方后平滑 |
| 脸颊纹、嘴周纹 | 分别为 4/6、0 | 平方后平滑 |
| 木偶纹 | 0/3/6 | 线性 |
| 法令纹 | 4/6，共用选择器，再按对齐的十点中线分左右 | 两侧分别平方后平滑 |

令 `x` 为归一化强度，`x ≤ 0.001` 时增益为零。线性区取 `x`。其他区域先取 `s = x²`，`s ≤ 0.001` 仍为零。在 `0.4 < s < 0.8` 内取 `0.4 + 0.4 × smoothstep(0.4,0.8,s)`，其余取 `s`。

[重叠处理](../../rust/pm-sdk/src/retouch/features/wrinkles_323/overlap.rs)对额头与眉间、脸颊与法令纹及木偶纹分别整合候选证据，再按相对解剖归属限制范围。法令纹拆成左右两张权重图，因此八个阶段对应九张可调选择图。每张图已含网络门控。按像素取 `max(区域增益 × 选择图)`，再乘公共器官允许区，限幅并量化为 `u16` 蒙版。投影到原生区域时继续检查眼周和皮肤保护，之后对校正量应用人物倍率。

[共享材料](../../rust/pm-sdk/src/retouch/features/wrinkles_323/material.rs)按输入签名、模型标识和完整画幅复用预测，按九个有效增益缓存完成的联合投影。各活跃阶段保留独立的依赖、取消和覆盖记录，执行序中第一个有效区域负责输出。[跨请求缓存](../../rust/pm-sdk/src/retouch/features/wrinkles_323/cache.rs)另外核对原生裁片、拟合与关键点，模型输入缓存检查完整 RGB 和支持平面。单区满强度诊断不能代替联合成片的差图。

### 4.3 磨皮与匀色

| 管线 | 输入、输出和混合位置 |
|---|---|
| [质感磨皮](../../rust/pm-sdk/src/retouch/features/textured.rs) | 从 194 点中取前 142 点，对齐到 288×384 有效区，左右各补 16 列，模型输入输出均为 `[1,4,384,320]`。按缩放比选择降采样层级，回贴时以 127 为中性字节。 |
| [平光中性灰](../../rust/pm-ai/src/skin_db.rs) | `Flat768` 读 `t364 [1,3,768,768]`，写 `t277 [1,4,768,768]`。可用时将 `skin_smooth` 和 `retouch_neutral_gray` 按 `100 − (100 − a)(100 − b)/100` 合并。角色缩放后归一化强度 ≤ 0.01 时跳过。强度曲线在对齐网格上执行，随后回到原生图做语义与色度保护。 |
| [立体中性灰](../../rust/pm-sdk/src/retouch/features/skin_db.rs) | `Stereo768` 读 `t111 [1,3,768,768]`，写 `t459 [1,5,768,768]`。RGB 残差配五官和轮廓两个权重。分路做色度限制与亮度直流校正，缓存以 127 为中性点的两幅控制图。合成时各自用归一化有效增益除以已编码的 `STEREO_SOLO = 0.8`，再乘角色和皮肤覆盖。联合模型不可用时，按有效百分数请求两个独立光影端点，角色分类见第 1.3 节。 |
| [身体中性灰](../../rust/pm-sdk/src/retouch/neutral_gray.rs) | 模型已经使用软蒙版。`mask ≤ 0` 或强度为零时跳过，其他位置直接取归一化强度，不再乘同一张软蒙版。 |
| [身体肤色统一](../../rust/pm-ai/src/retouch_endpoint/tensor.rs) | 同一人物的身体 RGB、身体蒙版、面部参考 RGB 和参考蒙版组成四路输入。`affine9` 给出逐像素 3×3 矩阵 `A`，`α = clamp((alpha_raw + 1)/2,0,1)`。有效位置取 `clamp(src + α × (A × src),0,1)`。分析确认没有关联人脸参考时，停用该模型阶段，保留原生身体匀色路径。 |

### 4.4 发丝柔顺的替换层与细节层

[发丝柔顺](../../rust/pm-sdk/src/retouch/features/hair_smooth.rs)按人物定位，检查头发与人体覆盖，排除皮肤、衣物和帽子。若存在可靠的人脸锚点，还会排除脱离头部的发区和遮挡。`M0` 在 448² 上预测候选 RGB 与 alpha，`M1` 在 384² 上读取按完整替换量生成的中间图和引导图。调节主项、发丝调整时，合成器使用已缓存的两级结果。

设 `S` 为归一化柔顺主项，`F` 为归一化发丝调整，`m` 为引导覆盖，`A` 为粗网归一化 alpha，`D` 为细节字节，`Z` 为[模型元数据](../../rust/pm-ai/src/hair_smooth.rs)指定的细节零点。未标记的模型使用 127.5，细节模型显式标记 `128` 时使用 128。只有原生支持字节为 255、引导非零且主项有效时才写入。

```text
替换权重 = A × F × m
基础色   = 输入色 × (1 − 替换权重) + M0 候选色 × 替换权重
细节     = (D − Z) × 4 × (m × S × 0.8)
输出色   = clamp(round_ties_even(基础色 + 细节), 0, 255)
```

`F` 只参与最终替换，不改变 `M1` 的输入。改变它会更新合成键以及后续发丝阶段的输入依赖。背景碎发与人物碎发另有独立端点，分别用同一个祛碎发总量乘以背景或人物子项，归一化乘积低于 0.001 时置零，再与对应的独立编辑按 `screen_percent` 合并。

### 4.5 眼部、口部、颈颌和服装的专用路径

| 功能 | 模型和区域合同 | 保护与回贴 |
|---|---|---|
| [眼皮](../../rust/pm-sdk/src/retouch/features/eyelid_v2.rs) | [准备阶段](../../rust/pm-sdk/src/retouch/features/eyelid_v2/prepare.rs)核对姿态、眼裂和可见度，用[512² 擦除模型](../../rust/pm-ai/src/eyelid_v2.rs)处理既有褶线，缓存 256² 干净眼部图。 | 单眼皮只使用蒙版内完整擦除量，角色倍率为零或眼睛不合格时跳过。其他款式读 256² RGB 和单通道引导图，改变褶线时可重新调用生成器。缺少擦除模型和模板时不能用旧生成器代替单眼皮。 |
| [黑眼圈](../../rust/pm-sdk/src/retouch/features/hyq.rs) | 安装配套的 1536² 模板时，按眼睛分别提取 384² 输入。[双输出端点](../../rust/pm-ai/src/retouch_endpoint/hyq.rs)读取 `t57`，返回修复色 `t9` 和不透明度 `t69`。 | 每眼计算 `(修复色 − 输入色) × 不透明度`，再应用角色、强度和原生保护。普通带蒙版的端点另行选路。 |
| [眼袋与卧蚕](../../rust/pm-sdk/src/retouch/features/qyd.rs) | 在 1024² 配准图上，`t39 [B,3,384,512]` 输入一或两只眼睛，`t15` 给出蒙版，`t41` 给出修复色。另取 384×128 横带运行[卧蚕分割](../../rust/pm-ai/src/retouch_endpoint/qyd.rs)。 | 卧蚕概率 `W` 平滑后，在配准图上取 `clamp(mask_gate × (1 − keep × W) × 有效强度,0,1)` 再逆投影。多张脸重叠时按检测顺序叠加。 |
| [眼镜祛反光](../../rust/pm-sdk/src/retouch/features/glasses.rs) | 若模型带佩戴分类器，对 256² 脸部图做五类判断，只有 `CLEAR` 进入修复。独立拟合的 768×384 横带使用[单通道和 RGB 双输出](../../rust/pm-ai/src/retouch_endpoint/glasses.rs)。 | 先检查镜框边缘，再在目标画布保护暗瞳和中性白色眼神光。着色反光和无彩暗部有不同判定。 |
| [唇纹](../../rust/pm-sdk/src/retouch/features/cw_v6.rs) | 194 点对齐到 1152×1536 模板，按嘴部高度选择 512×384 或 512×512 输入，[三通道输入与四通道输出](../../rust/pm-ai/src/cw_v6.rs)分别为 `t6` 和 `t33`。灰度 5×5 闭运算用于唇区包络。 | 保护头发、牙齿和口腔。[帧与条带](../../rust/pm-sdk/src/retouch/features/cw_v6/projection.rs)共用面积及双线性采样。[整幅源图预览](../../rust/pm-sdk/src/retouch/features/cw_v6/source_mip.rs)另保留奇数边缘重复、镜像轴和线性光差量。 |
| [牙齿](../../rust/pm-sdk/src/retouch/features/teeth.rs) | 适用的模型使用旋正横带。可见牙齿样本换算到分析代理图后，面积不足一个像素则跳过横带。 | 要求同槽 `Teeth + OralCavity ≥ 0.5`，同时检查各槽的唇、脸部皮肤、眼眉和背景。牙齿齐整可读取祛牙渍后的横带。 |
| [双下巴](../../rust/pm-sdk/src/retouch/features/sxb_v2.rs) | 双网读 `[1,5,384,576]`，写三通道有符号差量。RGB 以外两路分别是下巴核心距离构造的区域图和允许图。距离采用 5×5 模板近似。 | 先祛折痕，再处理下颌线，最后处理阴影。正面偏航比绝对值 ≤ 0.22 且角色调整后的下颌线强度 > 30 时，阴影倍率再乘 0.6。已合并的阴影输出统一缩放。 |
| [下颌线](../../rust/pm-sdk/src/retouch/features/jawline.rs) | [1536² 配准](../../rust/pm-sdk/src/retouch/features/jawline/geometry.rs)后，偏航比绝对值 ≤ 0.22 取 768×512 正面窗。侧面取 512×768 窗，按侧别镜像。 | 侧面先运行粗网，再用校正图运行高清网。逐级回贴时限制在允许的颌缘和皮肤区域。 |
| [颈纹](../../rust/pm-sdk/src/retouch/features/jw_v6.rs) | [对齐](../../rust/pm-sdk/src/retouch/features/jw_v6/alignment.rs)在下移 0.18 个脸高的 384² 视图定位颈部，二值开运算保留偶数核锚点。1536×1280 画布缩到 768×640 运行粗网。 | [颈部蒙版](../../rust/pm-sdk/src/retouch/features/jw_v6/alignment/masks.rs)区分颈部支持和输出保护，越界分别取黑和白。低分辨率差量先乘注意力再放大。12×10 路由图中 `t18 > 0.01` 的 128² 瓦片进入细网。 |
| [衣物去褶](../../rust/pm-sdk/src/retouch/features/clothes.rs) | 用全部衣物定位。[引导网](../../rust/pm-ai/src/clothes_wrinkle.rs)读取 `t12`，生成 `t52/t78/t92`。修复网读取 `t26` 和 1/8 尺度的 `t98`，输出 `t109`。选人及上下装粗细权重在混合时生效。 | [频段合成](../../rust/pm-ai/src/clothes_wrinkle/cascade.rs)分别加权低频差和剩余细节差。粗细相等时低频项抵消，无需另建低频金字塔。 |

## 5. GPU 人像处理与调色

SDK 中的 L1、L2、L3 描述基底、精修结果和实时调色之间的关系。GPU 的 S1 至 S6 指计算图中的处理顺序。两套编号不能直接对应。[GPU 执行入口](../../rust/pm-gpu-engine/src/core/execute.rs)在几何和降噪之后、S3 之前接入可以直接合成的精修材料。SDK 复用已合成的 L2 时，还可以通过[线性光调色传递](../../rust/pm-sdk/src/retouch/l3_transfer.rs)把实时调色作用于精修结果。该路径对 `(L3 + ε) / (L1 + ε)` 设置上限，大幅修正区域在满足条件时参考邻域增益。

### 5.1 S3 先水润，再高低频

[S3 计划](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/stages.rs)按激活项组织局部修复、表面与中性灰、去油与匀色，再执行[水润和高低频](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/late.rs)，最后叠加肤质材质。已经由 SDK 模型处理的参数会在交给原生渲染器前剥离，以免同一效果重复处理。

```mermaid
flowchart LR
    A["当前工作图"] --> B["水润金字塔"]
    B --> C["面部高低频"]
    C --> D["身体高低频"]
    D --> E["肤质材质"]
    E --> F["返回线性工作图"]
```

- [水润](../../rust/pm-gpu-engine/src/passes/portrait_beauty/moisture/plan.rs)构造五层定点金字塔，按 64 像素边界处理补齐与相位。镜像、整 90° 旋转时按源图方向组织采样，任意拉直角度沿显示方向。整帧处理与[分块输出](../../rust/pm-gpu-engine/src/export/moisture_consumer/shader.rs)共用[方向滤波核](../../rust/pm-gpu-engine/src/shaders/s3_moisture_filter.wgsl)，按层级和局部证据选择方向与采样点，顶层最多读取 10 个邻点。画幅超过 2560 像素不会另行放大滤波步长。
- [高低频](../../rust/pm-gpu-engine/src/passes/portrait_beauty/composition/hlf.rs)读取水润后的字节图。逐人区域路径先处理脸部，再处理身体。面部和身体各有总量、高频、低频三个控制，细分项默认 50。[分块路径](../../rust/pm-gpu-engine/src/export/portrait_stream/hlf.rs)按完整工作域计算缩放坐标和行统计，不能让每个输出块自行估计均值。
- [面部高低频的角色保护](../../rust/pm-sdk/src/masks/hlf.rs)按检测人脸解析 `SkinSmooth` 倍率，排除未选中或倍率为零的目标。图集用蓝通道的高位区分只参与保护的区域，避免写成表示通配的零。这里判断的是能否参与，不把非零角色倍率再当成逐像素权重。没有可靠归属可表达局部筛选时，[本次渲染](../../rust/pm-sdk/src/session/recipe.rs)会关闭面部高低频主项，保留原配方。
- 胡型保护只衰减 S3 面部皮肤覆盖。[常驻蒙版](../../rust/pm-gpu-engine/src/sidecars/portrait/beauty.rs)和[导出窗口](../../rust/pm-gpu-engine/src/export/product_renderer/materials.rs)使用同一字节计算，`R′ = floor((R × (255 − 护须值) + 127) / 255)`。[内部脸体图集](../../rust/pm-gpu-engine/src/sidecars/portrait.rs)的面部平面用 A 暂存扣减量，统计时使用原覆盖 `R′ + A`，重建只使用剩余覆盖。身体平面和 S4 统计使用各自的原始输入。水润已改变后一级的图像，组合输出仍需检查保护区外的变化。

### 5.2 S4 的源图统计与逐人透亮感

[人像统计](../../rust/pm-gpu-engine/src/passes/portrait_beauty/statistics/measure.rs)从[源图缩小层](../../rust/pm-gpu-engine/src/sidecars/portrait/analysis.rs)取样，宽高均不超过 512。统计键包括图像与分析修订、蒙版、语义、选脸及降噪来源。S1 几何或 S3 磨皮后的画面不用于重新估算源图亮度。

1. **全局样本**按像素中心最近邻读取源图蒙版。脸颈覆盖 `f`、身体覆盖 `b`、保护 `p` 归一化后，只有 `max(f × (1 − p), b × (1 − p)) > 0.5` 的像素入样。统计的是 gamma sRGB 字节尺度下的 HSV 明度 `V = max(R,G,B)`，以 `f64` 累加并转为 `f32` 均值。[有效样本少于 16](../../rust/pm-gpu-engine/src/uniforms/skin.rs)时均值回退到 160。没有可用皮肤蒙版时直接跳过肤色处理。
2. **逐人归属**仅在全员模式、语义库与全局蒙版同尺寸时启用。[归属计算](../../rust/pm-gpu-engine/src/passes/portrait_beauty/statistics/skin_owners.rs)从上述全局合格样本中找脸、颈或身体覆盖大于 127 的唯一槽位。多人同时覆盖只计入全局。每个槽位至少需要 16 个有效脸部样本，才能采用自己的脸颈和身体合计均值。至少两人达标才生成逐人表，其余槽位使用全局值。
3. **着色器读取**时使用 S1 提供的源图位置，双线性读取覆盖。[逐人表](../../rust/pm-gpu-engine/src/passes/skin_tone/gpu.rs)只改变透亮感调色中的明度分量。最强归属 ≤ 0.5 或第二强归属 ≥ 0.5 时，使用全局明度。其余边界按 `2 × min(最强归属, 1 − 第二强归属) − 1` 向该人物的明度过渡。预设色板和全局皮肤覆盖保持原规则。

[`s4_skin_tone.wgsl`](../../rust/pm-gpu-engine/src/shaders/s4_skin_tone.wgsl)依次处理透亮感、美白、红润、色温、色调、肤色预设和有符号明度。全图灰度判定另用[至多 32×32 的网格](../../rust/pm-gpu-engine/src/passes/skin_tone/statistics.rs)检查每格平均 RGB 的最大通道差是否均 ≤ 10。S3 匀色所需的脸体 Lab 中位数另行统计，保留独立的器官排除和样本门槛。

### 5.3 S6 眼部与彩妆

[亮眼](../../rust/pm-gpu-engine/src/shaders/s6_eyes.wgsl)按眼部区域和人物归属选择眼裂、虹膜及眼神光权重。[眼神光](../../rust/pm-gpu-engine/src/shaders/s6_eyelight.wgsl)用 24 点眼裂边界裁切，再在 49 顶点、72 三角形的虹膜网格上按重心坐标采样。[彩妆](../../rust/pm-gpu-engine/src/shaders/s6_cosmetics.wgsl)使用当前人物的姿态、语义和妆容参数。这里新增的眼妆、唇妆和眼神光，与第 3.2 节保留原有妆容的组恢复分别处理。

## 6. 联调和排查

| 现象 | 优先检查 |
|---|---|
| 瘦脸后头发被带动，或手指贴脸时折弯 | 对比几何基底、头发和肢体保护区的位移。单独关闭精修，确认变化是否已经发生在采样坐标上。 |
| 只选一人，另一人被磨皮或改色 | 检查检测 ID 与语义槽映射、角色覆盖、跨人遮挡、图集归属和 S4 全局回退。注意主动编辑对象与统计样本的选择条件可能不同。 |
| 护须开启后祛须被撤销 | 检查祛纹组是否在木偶纹后结算，后续磨皮组是否在主动祛须后重新保存入口。再看解析器是否实际提供了胡须裁片。 |
| 子项调整后画面没变，切图回来却改变 | 先核对主项、激活阈值和有效通道，再查 `StageExecutionRecord` 的执行提供者、缓存结果、波次与覆盖范围，以及 `StageTrace` 记录的依赖材料。 |
| 局部视口出现细边偏移或分块接缝 | 比较裁片原点、半开边界、镜像和预览缩放相位。核对上游行回放与最终条带使用同一组入口，高清补偿与基础层使用相同保护范围。 |

通过[统一自动验收](automated-acceptance.md)选择相应检查组。核对同一图像的冷启动、连续微调和切图返回，再比较静止预览、局部视口和目标尺寸输出。分别记录控件是否注册、参数是否生效、原始像素及目视结果、模型专项验收。执行记录能解释阶段是否运行，成片质量还需目标区与保护区的同图对照。

另见[整体架构](architecture.md)、[多人语义与蒙版](multi-person-and-masking.md)、[GPU 渲染与分块导出](gpu-rendering-and-export.md)及[缓存与显存](caching-vram-and-culling.md)。
