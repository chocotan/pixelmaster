# ADR-0001：区域图、语义场与类型化效果 DAG

- 状态：Draft（2026-09-05 从 Accepted 降级：主体未落地，见下方实施状态说明）
- 日期：2026-08-07
- 决策范围：PixelMaster AI 分析资产、区域寻址、效果编排与渐进迁移

> **实施状态说明（2026-09-05）**：截至今日，本 ADR 宣称的 RegionStore、RegionSelector 组合代数、typed Effect DAG、legacy compiler 与 shadow adapter 均未实现。`pm-domain` 当前仅有内容身份、实体/区域 ID、坐标空间等基础类型（4 个文件），唯一实际消费者是 `pm-ai`（InstanceId），`pm-engine` 尚不依赖 `pm-domain`。在主体落地前，本 ADR 不构成已接受架构，仅作为设计方向草案。重新提级为 Accepted 的前置条件：engine 实际消费 pm-domain 类型，且 RegionSelector/Effect DAG 至少有一条端到端路径落地。

## 背景

PixelMaster 已经在导入/选图阶段生成并缓存人脸、姿态、人物关联、脸部语义 mask、身体皮肤实例 mask、MLS 位移场和 LaMa 修复资产。现有渲染能保持源图、mask、位移场和修复 patch 的 source-UV 一致性，但区域语义仍隐式编码在固定 RGBA 通道、人物数组下标和 WGSL binding 中。继续按现有方式增加头部、衣服、主体、背景、眼白、虹膜等区域，会扩大 `commands`、Engine 资源状态和大型 ADJUST shader 的耦合。

区域也不是互斥分类：脸部皮肤同时属于脸、头部、人物和主体；发丝、透明衣物和边缘需要软覆盖；液化、修复和重光照还依赖几何、频率、参考色或深度，不能建模成简单的“硬区块 + 滤镜”。

## 决策

采用 **RegionGraph + RegionStore + Typed Effect DAG**，通过兼容适配器渐进迁移，不做一次性引擎重写。RegionStore 是 soft semantic fields、ownership、边缘 patch 及其物化状态的统一存储边界。

### 1. 中立领域契约

新增不依赖 Tauri、wgpu、ORT、`pm-ai` 或 `pm-engine` 的 `pm-domain` crate，作为以下概念的唯一契约来源：

- 内容身份与 artifact fingerprint
- 稳定实体/区域 ID
- 坐标空间和区域范围
- 人物、脸、头部、衣物和配饰的实体关系
- 区域类型、状态、provenance 和 schema version
- RegionSelector 组合代数
- EffectNode、阶段和输入依赖

`pm-ai` 是分析资产生产者，`pm-engine` 是编译后 RenderPlan/RegionBinding 的消费者；二者不直接共享模型实现类型。

### 2. 混合区域表示

权威表示由四类资产组成，而不是一张互斥标签图：

1. **实例 ownership map**：表示像素归属哪个人物或处于歧义状态。
2. **soft semantic fields**：分别表示皮肤、头发、脸、身体皮肤、衣物、主体、背景等覆盖率。
3. **边缘细化 patch**：只在发丝、透明材质和主体边界保存高分辨率 alpha refinement。
4. **geometry components**：人脸关键点、姿态、bbox、可靠度以及未来的 478 点/3DMM。

硬 label map 和固定 RGBA packing 只允许作为 GPU/legacy 派生视图，不作为 canonical representation。

`coverage` 与 `confidence` 分开保存。低置信区域必须保守降级，不能把模型概率直接当最终 alpha。

### 3. 区域代数

效果通过 `RegionSelector` 引用区域，不直接依赖纹理 binding。首批代数支持：

- All / Region / Kind / Instance
- Union
- Intersection
- Difference

例如：

```text
FaceSkin(person-2)
  = Person(person-2) ∩ Face ∩ Skin
    - Eyes - Lips - Hair - Occluder
```

常用 selector 编译成缓存的 R8 纹理或现有 active-face/body-slot 参数，无法表达的 selector 必须显式报错，不允许静默扩大作用范围。

### 4. 坐标空间

canonical region 固定在解码、EXIF orientation 和黑边裁剪后的源图坐标空间。所有 artifact 显式声明坐标域和 extent。

几何节点生成 target-to-source composite map；后续 source-space 区域统一经该 inverse map 采样。预览 proxy、全分辨率导出和 ROI 运算必须使用显式转换，不能依赖宽高或当前 mip 的隐式约定。

本次结构重构不同时切换当前颜色域。颜色空间迁移必须作为独立 ADR 和视觉基线任务处理。

### 5. 类型化效果 DAG

内部效果节点声明：

- effect kind 和 typed params
- target RegionSelector
- geometry/frequency/reference-color 等 guides
- 输入/输出坐标域与颜色域
- 所属 stage 和 cache fingerprint

初始阶段由 legacy compiler 把 typed nodes 编译回现有 `AdjustParams + curves + face/body mask + warp + inpaint`，继续复用当前 Engine。只有 shadow 路径通过像素等价门禁后，才逐阶段拆分大型 ADJUST shader。

固定宏阶段为：

```text
Decode
  -> Source Repairs
  -> Geometry Map
  -> Region-local Appearance
  -> Global Tone / HSL / Curve
  -> Output Transform
```

UI 继续提供业务滑杆和人物选择器，不暴露自由节点编辑器。

### 6. 身份、生命周期与缓存

持久实体 ID 与运行时 GPU slot 分离。当前按横坐标生成的 `person_id: u8` 和 face array index 只保留为 legacy runtime slot，不能成为持久身份。

区域状态显式区分：Missing、Computing、Ready、Empty、Failed、Stale。模型成功但没有检测结果写入 `Empty`；模型或后处理失败写入可重试的 `Failed`，不得伪装成 Empty。零人物和空 mask 是有效结果，不等于缓存 miss。

`Ready` 还必须保留 coverage 语义：已计算的全尺寸零覆盖 field 与“没有 field/禁用 legacy mask”不是同一状态。兼容适配器不能把前者折叠成 1×1 disabled texture。

缓存键必须覆盖：

- 源内容 fingerprint
- EXIF orientation、decoder/profile 和 crop revision
- 模型 SHA/revision
- 前后处理和 region schema version
- 坐标域、resolution/ROI
- 用户 add/erase delta revision

工程 JSON 只保存 manifest、关系、效果图和 sidecar 引用。mask、pyramid、edge patch 和修复像素进入内容寻址二进制 sidecar，并继续遵守“像素不走 JSON IPC”。

### 7. 分析调度

批量导入不得被完整 AI 分析阻塞。调度优先级为：

1. 当前照片基础人物/脸/ownership。
2. 胶片栏邻近照片核心语义场。
3. 眼白、虹膜、牙齿、皱纹、衣物细类等按工具首次使用或空闲时生成。

后台分析不能复用共享当前 Engine 的可变照片状态。耗时任务读取独立 proxy，完成后按照片身份、source revision 和 generation 条件发布。

### 8. 预览与导出一致性

预览和导出编译同一个不可变 `RenderPlanSnapshot`，绑定同一 RegionRevision。二者只允许在 mip、输出尺寸和输出 ICC 上不同。

结构迁移必须保留：

- 参数 JSON、像素二进制帧 IPC
- `AdjustParams` 与当前 uniform/FaceData/Inpaint ABI
- source-UV mask/warp/inpaint 对齐
- LaMa 在调色前合成且抑制原图 sharpen detail
- 跨照片 photoPath + selection lock + latest-wins 契约

## 迁移策略

1. 冻结当前 ABI 和像素行为。
2. 新增首轮实际需要的 `pm-domain` 最小区域契约。
3. 用 shadow RegionStore/legacy adapter 替换现有 RuntimeMasks cache 的所有者，并收口 GPU 上传，Engine 行为不变。
4. 从 U3 分出两条可并行迁移线：内容寻址 sidecar/后台分析，以及 stable ID reconciliation；两者在 selector compiler 前汇合。
5. 由明确的人像功能需求触发 RegionSelector compiler，不预建通用图平台。
6. 建立 typed Effect DAG legacy compiler。
7. 仅在具体功能或性能指标需要时，按宏阶段逐步提取 shader pass，每步做双路像素对比。

U1–U3 是有限的兼容基础工作，不产生直接批量效率收益。完成后必须通过 stop/go 评审；优先推进能缩短重开等待、避免错人并支撑 M3 批量同步/导出的 U4/U5，U6–U8 不默认连续开工。

## 被拒绝的方案

### 单张互斥硬标签图

拒绝作为权威表示。它无法同时表达层级、重叠、透明边缘、置信度和人物实例关系。可保留为派生加速视图。

### 每个区域裁成独立图片处理

拒绝。它会破坏滤波 halo、液化连续性、边缘上下文和重光照关系，并增加纹理复制和合成成本。

### 一次性替换 shader 与工程格式

拒绝。当前 GPU ABI 曾发生静默 offset 漂移，且跨照片事务、修复顺序和坐标一致性已有大量回归保护；必须使用兼容适配器和逐单元像素门禁。

## 后果

### 正面

- 新区域、新模型和多人功能不再要求增加固定 binding 或复制 shader 人物过滤逻辑。
- AI 分析、区域资产、效果参数和渲染执行获得明确边界。
- 支持持久缓存、精确失效、人工区域修正和模型升级。
- 478 点、3DMM、眼部/牙齿模型可作为独立 geometry/field producer 接入。

### 成本

- 需要新增领域 crate、sidecar、后台调度和 selector compiler。
- 迁移期同时维护 canonical graph 与 legacy GPU packing。
- soft fields、edge refinement 和多人实例需要显存/磁盘预算与硬件基准。

## 验证门槛

- shadow adapter 前后同尺寸输出逐像素一致。
- mask 外和液化远场误差不超过 1/255。
- preview/full 在相同尺寸和色彩设置下逐像素一致。
- 人物重排、删脸、重分析和模型升级不能把区域绑定到错误人物。
- 缓存键任一直接依赖变化时只失效相关 artifact 及下游。
- 缺失、空、失败和 stale 区域都有确定降级行为。
