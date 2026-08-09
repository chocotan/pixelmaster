---
title: "refactor: 建立区域图与类型化效果管线"
type: refactor
status: active
date: 2026-08-07
origin: docs/adr/0001-region-graph-and-effect-dag.md
---

# refactor: 建立区域图与类型化效果管线

## Overview

将现有隐式的 face/body RGBA mask、人物数组下标和大型 ADJUST shader，渐进迁移为中立领域契约、RegionGraph/RegionStore、稳定实体身份、RegionSelector 代数、内容寻址 sidecar 与 typed Effect DAG。

迁移不改变产品交互，不让像素经过 JSON IPC，不在首轮调整颜色域、GPU uniform、FaceData、Inpaint atlas 或效果顺序。第一批工作只执行 U1–U3：冻结现状、建立 `pm-domain`、接入 shadow RegionStore/legacy adapter。

---

## Problem Frame

PixelMaster 已经拥有可用的人脸、人物姿态、脸部语义、身体皮肤实例、MLS 位移缓存和 LaMa 局部修复。但区域语义分散在 `AIContext`、`RuntimeMasks`、body slot、FaceData padding、WGSL 通道约定和前端 face index 中。继续增加头部、衣服、主体、背景、眼白、虹膜等区域，会把模型、缓存、IPC 和 shader 更紧地耦合。

现有架构也缺少持久内容身份和区域状态机：mask LRU 只按路径命中，工程重开后 `ai` 为空，`person_id` 会按横向位置重排。若直接引入 RegionGraph 或 Effect DAG 而不冻结 ABI 和像素行为，容易重演 uniform offset 漂移、跨照片旧状态发布和 mask/warp 坐标错位。

---

## Requirements Trace

### 区域与坐标

- R1. 区域必须支持重叠、层级、人物实例、soft coverage、confidence 和歧义状态，不能依赖单一互斥分类图。
- R2. 所有 canonical 区域固定在显式 SourceSpace；preview、full、ROI 和 warp 只能通过显式坐标转换消费。

### 身份与生命周期

- R3. 持久 `InstanceId/RegionId` 与 face index、`person_id: u8`、GPU slot 分离，并支持重分析后的身份继承。
- R4. RegionGraph 保存可序列化关系和 provenance，RegionStore 保存可物化像素资产；模型成功但零结果是 `Empty`，失败是可重试 `Failed`。
- R9. 缓存按内容和完整依赖 fingerprint 失效；后台任务按照片身份、source revision 和 generation 条件发布。

### 效果与渲染兼容

- R5. 效果通过 RegionSelector 和 guides 声明依赖，并最终形成 typed Effect DAG；UI 仍保持业务滑杆。
- R6. 像素继续只留在 Rust/wgpu 或二进制 sidecar，禁止通过 JSON IPC。
- R7. 迁移期保留 `AdjustParams`、384 字节 uniform、FaceData、64 anchors、binding 7/9/10/11/12 和当前视觉顺序。
- R8. preview 与 export 必须编译同一不可变 RenderPlanSnapshot，并绑定同一 RegionRevision。

### 质量门禁

- R10. 各迁移单元覆盖与自身风险适用的 characterization、区域代数、缓存失效、多人身份或像素隔离门禁；计划整体必须覆盖全部五类。

---

## Scope Boundaries

- 首轮 U1–U3 不替换现有 ONNX 模型，也不实现 478 点或 3DMM。
- 首轮 U1–U3 不改变前端信息架构或增加自由节点编辑器。
- 首轮 U1–U3 不切换 display-gamma/linear/Rec.2020 颜色处理语义。
- 首轮 U1–U3 不拆分大型 ADJUST shader，不改变 wgpu binding 和 uniform layout。
- 全计划不把 mask、修复像素或 RAW 像素写入工程 JSON。
- 全计划不承诺跨照片人物 Re-ID；stable ID 首先保证单照片重分析和数组重排稳定。
- U6–U8 不是默认连续基础设施项目，只能由已排期人像功能或可量化性能瓶颈触发。

### Deferred to Follow-Up Work

- U4/U5 在 U1–U3 stop/go 通过后进入；二者可并行，在 U6 前汇合。
- M3 批量参数同步和批量导出必须在 U3 后重新排优先级，不得被 U6–U8 长期挤占。

---

## Context & Research

### Relevant Code and Patterns

- `src-tauri/pm-ai/src/lib.rs`：`Face/FaceRegions/AIContext` 的 serde 和 source-pixel 几何契约。
- `src-tauri/pm-ai/src/pose.rs`：当前 `person_id` 按横向中心分配及 Face↔Pose 一一关联。
- `src-tauri/src/lib.rs`：`RuntimeMasks`、128 MiB LRU、single Engine 和锁边界。
- `src-tauri/src/commands/mod.rs`：分析、缓存、上传、工程和导出编排；photoPath 条件发布范本。
- `src-tauri/engine/src/lib.rs`：WarpCacheKey、FaceData、uniform 和 GPU 资源生命周期。
- `src-tauri/engine/src/shader.rs`：source-UV、mask/body slot、inpaint 和效果顺序。
- `src-tauri/engine/src/bin/selftest.rs`：真实 GPU 像素门禁。
- `src-tauri/pm-ai/src/model_manifest.rs`：SHA-256、schema 校验、临时文件和原子替换模式。

### Institutional Learnings

- `.learnings/LEARNINGS.md` 记录 `b9.w` offset 漂移曾让液化静默失效；GPU ABI 必须有布局断言和输出像素测试。
- `.learnings/ERRORS.md` 记录 photoPath 契约新增时漏掉 undo/redo；身份参数必须贯穿所有入口。
- Todo 13/15 已验证“保留 legacy 绑定、增加实例/patch adapter、再用像素门禁”的渐进模式。
- mask、warp、五官区域和 inpaint 必须统一 inverse-warp source UV；结构重构不能同时更改颜色语义。

### External References

- darktable pixelpipe：参数化操作栈、完整 hash 缓存和下游精确失效。
- OpenFX/Nuke：canonical/pixel/proxy 坐标域与变换 concatenation。
- Lightroom AI mask：预计算、sidecar 持久化、显式 stale 和惰性更新。
- GEGL/Graphite：薄前端、图式非破坏处理和像素留在 native/GPU 层。

---

## Key Technical Decisions

| 决策 | 选择 | 理由 |
|---|---|---|
| 权威区域表示 | ownership + soft fields + edge patches + geometry | 同时支持人物实例、重叠、透明边缘和几何 guide |
| 领域边界 | 新建 `pm-domain` | 防止 `pm-ai` 模型类型或 `pm-engine` GPU 类型污染跨层契约 |
| 首轮执行方式 | shadow graph/store + legacy adapter | 能做等价验证，不立即改变渲染结果 |
| 坐标域 | canonical SourceSpace + 显式 transform | 保留当前 source-UV 正确性并消除隐式宽高约定 |
| 持久身份 | 128-bit opaque ID；runtime slot 单独映射 | 避免删脸、重排和模型升级改变效果目标 |
| sidecar | 内容寻址 blob + 原子 manifest | mask 不进 JSON，支持复用、校验和精确失效 |
| Effect DAG | typed nodes，先编译回 LegacyAdjust | 避免大爆炸拆 shader；UI 无需暴露节点编辑器 |
| 分析时机 | 当前/邻近/按需三级优先队列 | 批量导入可立即使用，同时实现“编辑前已分析” |

---

## Open Questions

### Resolved During Planning

- canonical region 是否使用单一 label map：否。label map 仅作派生加速视图。
- 是否把每个区块裁成独立图片处理：否。效果需要跨边界上下文。
- 是否首轮拆 shader：否。先建立 shadow compiler 和像素等价门禁。
- 是否立即引入跨照片 Re-ID：否。先解决单照片 stable identity。

### Deferred to Implementation

- soft field 在目标硬件上使用 R8 texture array、atlas 还是按 selector 预编译 scratch texture：由 U6 micro-benchmark 决定。
- sidecar blob 使用无压缩 R8、PNG、zstd tile 或混合编码：由 U4 在真实婚礼照片集上比较空间与加载延迟。
- stable ID reconciliation 的最终阈值：U5 用 bbox IoU、关键点距离和 pose 可靠度数据标定。
- Effect DAG 的 first-class pass 拆分顺序：U7 shadow compiler 统计实际 dirty/cost 后确定。

---

## Output Structure（首轮 U1–U3）

```text
src-tauri/
├── pm-domain/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       └── region.rs
└── src/core/
    ├── mod.rs
    └── regions.rs

docs/
├── adr/0001-region-graph-and-effect-dag.md
└── plans/2026-08-07-001-refactor-region-graph-foundation-plan.md
```

---

## High-Level Technical Design

> 该图只用于表达评审方向，不是实现规范。执行时应遵守现有代码模式和各 U-ID 的验收边界。

```mermaid
flowchart TB
    Decode[Canonical Source]
    Analyze[Analysis Producers]
    Graph[RegionGraph]
    Store[RegionStore]
    Selectors[Selector Compiler]
    Effects[Typed Effect DAG]
    Legacy[Legacy Compiler]
    Engine[Existing pm-engine]
    Output[Preview / Export]

    Decode --> Analyze
    Analyze --> Graph
    Analyze --> Store
    Graph --> Selectors
    Store --> Selectors
    Selectors --> Effects
    Effects --> Legacy
    Legacy --> Engine
    Engine --> Output
```

迁移期间 `Legacy Compiler` 继续产生现有 `AdjustParams`、face/body bindings、warp anchors 和 inpaint patches。U1–U3 不改变 Engine 输入。

---

## Implementation Units

```mermaid
flowchart TB
    U1[U1 ABI characterization]
    U2[U2 pm-domain]
    U3[U3 Shadow RegionStore]
    U4[U4 Sidecar and scheduler]
    U5[U5 Stable identity]
    U6[U6 Selector compiler]
    U7[U7 Effect DAG legacy compiler]
    U8[U8 Shader extraction]

    U1 --> U2
    U2 --> U3
    U3 --> U4
    U3 --> U5
    U4 --> U6
    U5 --> U6
    U6 --> U7
    U7 --> U8
```

- [x] U1. **冻结当前 ABI 与像素行为**

**Goal:** 在新增领域抽象前，为 GPU uniform、FaceData、RuntimeMasks、项目 v1 读取和当前效果顺序建立 characterization 门禁。

**Requirements:** R2, R7, R8, R10

**Dependencies:** None

**Files:**
- Modify: `src-tauri/engine/src/lib.rs`
- Modify: `src-tauri/engine/src/bin/selftest.rs`
- Modify: `src-tauri/src/commands/mod.rs`
- Test: `src-tauri/engine/src/lib.rs`
- Test: `src-tauri/engine/src/bin/selftest.rs`
- Test: `src-tauri/src/commands/mod.rs`

**Approach:**
- 将 uniform 长度和三个动态 flag offset 提升为命名常量，并直接断言 `pack_params` 布局。
- Characterize 32-float public face payload、36-float internal ABI、body slot remap 和项目 v1 默认迁移。
- 保留现有 GPU selftest 的 source-UV、mask 外、warp 远场、inpaint/sharpen 和 preview/export 路径。

**Execution note:** 先增加 characterization tests，再移动常量或提取 helper；测试必须先证明现有行为。

**Patterns to follow:**
- `src-tauri/engine/src/bin/selftest.rs` 的逐像素断言。
- `.learnings/LEARNINGS.md` 中 named offset + 输出像素回归。

**Test scenarios:**
- Happy path：默认参数打包长度严格为 384 字节，mask/warp/body flag 位于 176/220/236。
- Edge case：无 face/body/warp 时动态 flag 为 0，不能采样上一张照片资源。
- Integration：固定输入通过现有 RuntimeMasks 与 Engine 渲染，mask 外和远场误差不超过 1/255。
- Compatibility：v1 `.pmp` 缺 AI/sidecar 字段时仍恢复参数和四通道曲线。

**Verification:**
- 所有新增 characterization 通过，未改变任何 IPC、shader binding 或输出像素。

- [x] U2. **新增最小中立 pm-domain 区域契约**

**Goal:** 只建立 U3 会实际消费的坐标、区域描述、provenance、状态和 RegionGraph 验证类型，不提前冻结 selector/effect/sidecar 抽象。

**Requirements:** R1, R2, R4, R6, R10

**Dependencies:** U1

**Files:**
- Create: `src-tauri/pm-domain/Cargo.toml`
- Create: `src-tauri/pm-domain/src/lib.rs`
- Create: `src-tauri/pm-domain/src/region.rs`
- Modify: `src-tauri/Cargo.toml`
- Test: `src-tauri/pm-domain/src/region.rs`

**Approach:**
- 定义 `RegionId`、`CoordinateSpace::SourcePixels`、`RegionKind`、extent、RegionProvenance 和 RegionState。
- RegionGraph 首轮只保存节点与包含关系，并校验重复 ID、悬空 parent 和 cycle。
- `Ready` 可以携带零 coverage；`Empty` 表示模型成功但没有对应 artifact；`Failed` 可重试，不能被缓存命中逻辑当作 Empty。
- SourceFingerprint 延至 U4，持久 InstanceId 延至 U5，RegionSelector 延至 U6，EffectNode 延至 U7。

**Execution note:** 纯领域行为测试优先，crate 必须保持依赖最小。

**Patterns to follow:**
- `src-tauri/pm-ai/src/model_manifest.rs` 的 schema/version/校验风格。
- 现有 serde `camelCase` 与 `#[serde(default)]` 兼容策略。

**Test scenarios:**
- Happy path：RegionGraph JSON roundtrip 后 ID、层级、状态和 provenance 完全一致。
- Edge case：拒绝重复 RegionId、悬空 parent、自引用和多节点 cycle。
- State：Ready/Empty 是有效完成状态；Missing/Computing/Failed/Stale 不被误判为可复用完成资产。
- Coverage：Ready + 零 coverage 与 Empty roundtrip 后仍可区分。
- Dependency：`cargo tree -p pm-domain` 不包含 Tauri、wgpu、ort、pm-ai 或 pm-engine。

**Verification:**
- `pm-domain` 可独立构建测试，且每个类型都在 U3 有明确消费者或测试用途。

- [x] U3. **以 RegionStore 替换现有 mask cache 并收口 legacy 上传**

**Goal:** 让现有 RuntimeMasks 的缓存、descriptor 和 GPU 发布只有一个所有者；继续调用原有 Engine API并保持输出不变。

**Requirements:** R1, R2, R4, R6, R7, R10

**Dependencies:** U1, U2

**Files:**
- Create: `src-tauri/src/core/regions.rs`
- Modify: `src-tauri/src/core/mod.rs`
- Modify: `src-tauri/src/lib.rs`
- Modify: `src-tauri/src/commands/mod.rs`
- Modify: `src-tauri/Cargo.toml`
- Test: `src-tauri/src/core/regions.rs`
- Test: `src-tauri/src/commands/mod.rs`
- Characterization: `src-tauri/engine/src/bin/selftest.rs`

**Approach:**
- `RuntimeRegionStore` 直接接管并替换现有 `mask_cache` 的 `VecDeque + Arc + 128 MiB` 实现，不新增第二套 MRU 或预算。
- Region descriptor 按需从同一 `Arc<RuntimeMasks>` 派生，不复制额外全图像素。
- Legacy binding 显式描述 texture role、channel、value predicate、coverage decode 和 sampling：尤其区分 alpha=255 lips 与 alpha=128 hair。
- U3 只表达 legacy face index/body slot，不伪造持久 InstanceId；stable identity 由 U5 引入。
- `analyze_photo` 和 `refresh_cached_context` 停止直接上传 face/body texture，只返回结构化 outcome；selection transaction 通过 adapter 单点发布。
- adapter 在任何 Engine 调用前整包校验尺寸、长度、mode 和 slot；无效 payload 返回错误且不修改 Engine。wgpu device failure 仍沿现有不可恢复策略，不在 U3 宣称 GPU rollback。
- 已计算的全尺寸零覆盖 mask 保持 `Ready` 且继续上传全尺寸纹理；只有 legacy 语义本来就是缺失/禁用时才上传 1×1 disabled texture。
- 用可替换的 `LegacyRegionSink` 记录 adapter 调用和 payload；`pm-engine` selftest 只负责既有 shader/ABI characterization，避免 crate 依赖环。

**Execution note:** 先用 recording sink 固定 direct legacy 调用序列与 payload，再替换 commands 调用点。

**Patterns to follow:**
- 现有 mask/inpaint `VecDeque + Arc + 字节预算 + MRU`。
- `inpaint_prepare` 的整包验证、身份校验和失败前不发布。

**Test scenarios:**
- Happy path：face-only、legacy body 和四人物 body 都生成预期 RegionKind/channel/predicate/slot binding。
- State：Ready 全尺寸零覆盖仍启用 semantic mask；Empty/Missing/Failed/Stale 等无 payload 状态使用 1×1 disabled，不能把失败伪装为 Empty 或改变 fallback 语义。
- Validation：任一 face/body 长度、mode、尺寸或 slot 非法时 sink 调用数为 0，旧 snapshot 保持。
- Alpha ABI：lips=255 使用 coverage 规则，hair=128 使用离散 nearest 规则，二者不会互相命中。
- Cache：同 path MRU 提升且只有一套预算；淘汰不能影响持有中的 Arc snapshot。
- Integration：analyze、refresh、cache hit、delete-face remap 都通过 adapter；不存在直接 `set_mask/set_body_*` 发布路径。
- Race：非当前照片 outcome 不能在 selection transaction 外上传到共享 Engine。

**Verification:**
- 所有 RuntimeMasks 缓存与上传从单一 RegionStore/adapter 进入 Engine；前端和 Engine 公共 API 无变化，现有 GPU selftest 保持全绿。

- [x] U4. **实现内容寻址 sidecar 与后台分析调度**

**Implementation record（2026-08-07，主线程验收完成）：** 全局仓库固定为 `~/PixelMaster/.cache/regions-v1`；SourceFingerprint 包含内容 SHA-256、orientation、decoder route/revision、profile 与 crop revision。选图和预取先复制私有不可变源快照，在复制时计算 fingerprint，decode 只读取该快照，发布前再复核原路径，关闭 hash/decode TOCTOU。sidecar 使用 zstd level 3 content-addressed RGBA objects、manifest-last 原子提交和逐 artifact dependency digest；manifest v2 分离完整 `SourcePixels` extent 与 proxy texture extent。`RuntimeRegionStore` 仍是唯一 128 MiB 像素 MRU/LRU，entry 同时拥有 canonical RegionGraph，持久 graph 原样 hydration；局部刷新只替换 legacy producer 节点，不删除未来 identity producer。ORT 已迁移到独立 immutable RGB proxy、单 worker、有界 32-job `Current > Neighbor > Demand > Background` 队列；generation/cancellation、absolute path、source key、Engine source identity、selection lock 和 mutation revision 共同约束发布。后台完成事件只携带 AIContext/identity 参数，Engine faces/masks 由 Rust 单一发布，前端经 source key + revision 二次确认后更新 UI。

**Acceptance record：** `pixelmaster` 56/56、`pm-domain` 9/9、`pm-ai` 21/21、`pm-engine` 2/2、workspace check、前端 production build、定向 rustfmt、diff check 和 release GPU selftest 全部通过。真实 `/tmp/ref.jpg` cache-miss 在约 5.1s 完成 1 face/1 person 并写入 1 manifest + 2 zstd objects；同 HOME 重开无任何 pose/body/AI 推理日志；同 bytes 移动到 `/tmp/pm-u4-moved.jpg` 后仍为 1 个 manifest 且零重复推理。500/1000 job 确定性调度测试中队列深度上限均为 32，Current 会淘汰低优先级任务，generation/seed 元数据在完成、取消和淘汰后归零。

**Goal:** 持久化 RegionGraph/RegionArtifact，并在批量导入后按优先级异步分析而不阻塞图库。

**Requirements:** R4, R6, R8, R9, R10

**Dependencies:** U3

**Files:**
- Create: `src-tauri/src/core/region_repository.rs`
- Create: `src-tauri/src/core/analysis_scheduler.rs`
- Modify: `src-tauri/src/core/mod.rs`
- Modify: `src-tauri/src/commands/mod.rs`
- Modify: `src-tauri/src/lib.rs`
- Modify: `src-tauri/pm-ai/src/model_manifest.rs`
- Test: `src-tauri/src/core/region_repository.rs`
- Test: `src-tauri/src/core/analysis_scheduler.rs`

**Approach:**
- sidecar 使用 manifest + content-addressed objects，blob 临时写入并原子 rename，manifest 最后提交。
- SourceFingerprint 覆盖文件内容、orientation、decoder/profile 和 crop revision。
- 调度器区分当前、邻近、按需优先级，worker 使用独立 analysis proxy；发布采用照片身份 + source revision + generation 三元条件 compare-and-swap。
- fingerprint 和 decode 必须读取同一不可变字节源，或在发布前复核内容 fingerprint，避免同路径外部替换产生 TOCTOU。

**Test scenarios:**
- 同路径内容变化必须 miss；同内容移动路径可以复用；hash/decode 间替换文件时不得把 B 的分析结果提交到 A fingerprint。
- 模型 SHA 或 postprocess/schema 变化只标记相关 artifact Stale。
- 写 blob 或 manifest 中途失败不能留下被引用的半成品。
- manifest 已提交后，单个 blob 缺失、截断或 hash 不符时工程仍可打开；整个 snapshot 原子降级为 Missing/Stale 并可重分析。
- A→B→A 时旧 A worker 不能覆盖新 A generation。
- Ready Empty 在工程重开后仍为命中，不重跑模型；注入模型错误必须得到可重试 Failed，而不是 Empty。
- 500/1000 张项目记录当前照片可编辑 p50/p95、邻近照片预就绪率、实际等待率和队列吞吐。

**Verification:**
- 工程重开可恢复区域资产；批量导入立即返回，当前照片分析优先完成。

- [ ] U5. **实现稳定实体身份与重分析对账**

**Goal:** 将效果目标从数组下标迁移到 stable InstanceId，并保留 runtime slot adapter。

**Requirements:** R3, R4, R9, R10

**Dependencies:** U3

**Files:**
- Create: `src-tauri/pm-ai/src/reconcile.rs`
- Modify: `src-tauri/pm-ai/src/lib.rs`
- Modify: `src-tauri/pm-ai/src/pose.rs`
- Modify: `src-tauri/src/core/regions.rs`
- Modify: `src/types/index.ts`
- Test: `src-tauri/pm-ai/src/reconcile.rs`
- Test: `src-tauri/src/commands/mod.rs`

**Approach:**
- 使用 bbox IoU、关键点归一化距离和 pose reliability 做一一匹配，继承旧 ID。
- face index/person slot 只在编译 RenderPlan 时分配。
- 删除脸、人物重排和模型升级保留未受影响实体的 ID 与效果目标。

**Test scenarios:**
- 两人交换横向顺序但几何连续时 ID 不交换。
- 删除中间脸后其它实体 ID 不变，runtime slot 正确重排。
- 新增/消失人物只创建/退休对应 ID。
- 歧义匹配低于阈值或最优/次优代价接近并列时创建新 ID，不错误继承。
- 两名相似人物遮挡后恢复、候选输入顺序变化时，匹配结果保持排列不变或保守新建，不交换效果目标。

**Verification:**
- 单照片重分析、删脸和数组重排不会把调整应用到另一人物。

**Implementation record（2026-08-09）：** `9aff33a` 已建立 opaque 128-bit `InstanceId`、同源全局一一对账、retired/UserDeleted ledger 和歧义保守新建策略；`6fe6ead` 已贯通 project v2、RegionGraph owner、runtime body slot adapter、stable preview/export target、后端权威删除事务和前端 latest-wins/projectOperation 流程。代码门禁通过 `pm-domain` 13、`pm-ai` 47、`pixelmaster` 78 tests、workspace check、TypeScript check/build 和 release GPU selftest。该 U-ID 保持未勾选，唯一剩余门槛是本计划 Phase B 定义的真实多人照片错人次数为 0 验收；验收步骤和换机恢复见 `docs/09-换机交接与后续开发指南.md`。

- [ ] U6. **编译 RegionSelector 与 GPU RegionAtlas**

**Goal:** 将 selector 解析为可缓存 mask/slot 绑定，逐步解除固定 RGBA 通道语义。

**Requirements:** R1, R2, R5, R7, R9, R10

**Dependencies:** U4, U5

**Files:**
- Create: `src-tauri/src/core/selector_compiler.rs`
- Modify: `src-tauri/engine/src/lib.rs`
- Modify: `src-tauri/engine/src/shader.rs`
- Modify: `src-tauri/src/core/regions.rs`
- Test: `src-tauri/src/core/selector_compiler.rs`
- Test: `src-tauri/engine/src/bin/selftest.rs`

**Approach:**
- 先 micro-benchmark label query、R8 array/atlas 和 scratch selector texture。
- selector fingerprint 只依赖直接 region revisions；相同表达式共享物化结果。
- 保留 binding 7/9 adapter，直到所有现有功能通过新编译器。

**Test scenarios:**
- Union/intersection/difference 的 soft alpha 数学正确且保持 0..1。
- 相同 selector/region revisions 命中缓存；单一输入变化只失效相关 selector。
- 单人、多人与歧义 ownership 不扩大作用范围。
- source-UV、warp 和高分辨率 edge patch 对齐。

**Verification:**
- 现有皮肤、身体、眼、牙齿、唇和头发保护可完全通过 selector compiler 表达。

- [ ] U7. **建立 typed Effect DAG legacy compiler**

**Goal:** 用类型化节点描述现有效果，并编译回当前 Engine 输入。

**Requirements:** R5, R7, R8, R9, R10

**Dependencies:** U6

**Files:**
- Create: `src-tauri/src/core/effect_graph.rs`
- Create: `src-tauri/src/core/render_plan.rs`
- Modify: `src-tauri/src/commands/mod.rs`
- Modify: `src-tauri/src/lib.rs`
- Modify: `src/types/index.ts`
- Test: `src-tauri/src/core/effect_graph.rs`
- Test: `src-tauri/src/core/render_plan.rs`
- Test: `src-tauri/engine/src/bin/selftest.rs`

**Approach:**
- 先建 `LegacyAdjust` compiler，输出仍为 AdjustParams、curves、faces、anchors、regions 和 inpaint patches。
- preview/export 捕获同一不可变 plan snapshot；参数变化仅 dirty 当前节点及下游。
- Rust 为 TS 生成 effect/region metadata 契约，停止手写重复字段。

**Test scenarios:**
- 默认 graph 编译输出与当前 defaultParams 完全一致。
- 任一 slider 只改变对应 node fingerprint 和下游。
- 曲线底纹 persist=false 不修改工程 graph。
- 相同尺寸 preview/export 使用同一 plan 时逐像素一致。
- 并发交错：export A 捕获 snapshot 后，select B 必须被 selection transaction 阻塞到 A 提交完成，或 A 使用完全隔离资源，不能导出 A 参数+B GPU 资产。
- 编译失败保留上一已验证 plan，不上传半成品 Engine 状态。

**Verification:**
- 所有现有 UI 行为均通过 typed graph 编译，Engine 公共参数 ABI 尚未删除。

- [ ] U8. **按宏阶段逐步提取 shader pass**

**Goal:** 在 typed graph 和 selector compiler 稳定后，减少大型 ADJUST shader 的耦合并启用节点级缓存。

**Requirements:** R2, R5, R7, R8, R9, R10

**Dependencies:** U7

**Files:**
- Modify: `src-tauri/engine/src/lib.rs`
- Modify: `src-tauri/engine/src/shader.rs`
- Modify: `src-tauri/engine/src/bin/selftest.rs`
- Test: `src-tauri/engine/src/bin/selftest.rs`

**Approach:**
- 依次提取 Source Repairs、Geometry Map、Region-local Appearance、Global Tone / HSL / Curve、Output Transform；相邻几何变换先 concat，避免重复采样。
- 每提取一阶段都保留 legacy 双路渲染和像素/SSIM 比较，稳定后才删除旧代码。
- 中间纹理使用预分配 ping-pong 和预算缓存，禁止 slider 热路径分配。

**Test scenarios:**
- 每阶段提取前后固定输入输出满足逐像素或约定 SSIM 门禁。
- 参数只使本节点及下游 cache dirty。
- Preview/full ROI 和 mip 不复用错误尺寸缓存。
- 缺失 mask、模型失败和显存预算不足时可回退 LegacyAdjust。

**Verification:**
- ADJUST 不再承担全部业务分支，预览帧时间和显存不劣于基线，视觉门禁持续通过。

---

## System-Wide Impact

```mermaid
flowchart TB
    React[React parameter UI]
    IPC[Tauri command facade]
    Domain[pm-domain contracts]
    AI[pm-ai producers]
    Core[RegionStore / RenderPlan]
    Engine[pm-engine / wgpu]
    Disk[Project JSON + sidecar]

    React --> IPC
    IPC --> Core
    AI --> Core
    Domain --> AI
    Domain --> Core
    Core --> Engine
    Core --> Disk
    Engine --> IPC
```

- **Interaction graph:** import/select/reanalysis/delete-face/manual region mutation/render/export 都必须通过同一照片身份和 RegionRevision。
- **Error propagation:** 模型成功但零结果写入 Empty；模型或后处理失败写入可重试 Failed。selector/compiler 失败不得静默扩大区域。U3 先整包验证 legacy payload，再开始顺序上传；wgpu device failure 保持现有不可恢复策略，不虚构 rollback。
- **State lifecycle risks:** background worker、single Engine、LRU eviction、project reopen 和 model upgrade 都可能产生 stale/partial state，必须使用不可变 snapshot 和条件发布。
- **API surface parity:** Rust domain、Tauri IPC、TS types、undo/redo snapshot 和 PM_* headless paths 必须同步；首轮 U1–U3 不改变前端契约。
- **Integration coverage:** 单元测试之外必须覆盖 select→analysis→adapter upload→render→export 和 project reopen→cache restore。
- **Unchanged invariants:** 像素不走 JSON、RAW/调色语义、source-UV、single-flight latest-wins、selection_lock、LaMa 顺序和商业模型门禁保持不变。

---

## Phased Delivery

### Phase A：兼容基础（本轮）

- 执行 U1–U3；直接用户收益为 0，价值是降低后续错人、重复推理和区域扩展风险。
- 完成后做 stop/go：如果 adapter 未收口所有上传、出现视觉差异或维护面明显增加，停止并回退，不进入后续平台化。
- **Stop/go（2026-08-09）：GO。** face/body 上传已全部收口到单一 adapter，旧 `mask_cache` 已由唯一 RegionStore 替换，release GPU selftest 无视觉回归，correctness/architecture 复审无 blocker。U4 已通过真实 cache miss、重开和移动复用验收；U5 的代码门禁已由 `9aff33a` 与 `6fe6ead` 完成，当前只剩真实多人照片验收。U6–U8 继续保持功能或性能需求触发。

### Phase B：可量化用户收益

- U4 已以工程重开零重复推理、同内容移动复用、区域缓存对象数量和 500/1000 job 有界队列验收；更大真实图库的 p50/p95 与邻近预就绪率继续作为运行指标记录。
- U5 以多人样本集错人应用次数为 0 验收。
- U4/U5 后重新评估 M3 批量参数同步和 1000 张批量导出；它们优先于无具体功能消费者的 U6–U8。

### Phase C：功能触发的扩展

- 只有头发/衣物/背景/眼部等已排期功能无法由 legacy adapter 清晰实现时，才启动 U6 selector compiler。
- 只有至少两个现有效果需要共享 dirty/caching 语义时，才启动 U7。
- 只有性能基准或功能隔离证明大型 ADJUST 成为阻塞时，才启动 U8。

---

## Risks & Dependencies

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| stable ID 错配人物 | 中 | 高 | U5 一一匹配、歧义新建 ID、多人重排测试 |
| GPU ABI/offset 漂移 | 中 | 高 | U1 布局断言、named constants、真实像素门禁 |
| canonical graph 与 legacy payload 漂移 | 中 | 高 | Store entry 共同拥有 graph 与 Arc payload、manifest hydration 原样恢复、单点 adapter 上传 |
| path identity 与 content identity 混用 | 低 | 中 | runtime path 仅用于当前会话定位；持久仓库按 SourceFingerprint 寻址并用不可变 source snapshot 关闭 decode TOCTOU |
| soft fields 显存/磁盘放大 | 中 | 中 | ROI-local fields、R8、边缘 patch、预算 LRU 和 micro-benchmark |
| 后台分析污染当前 Engine | 中 | 高 | 独立 proxy、source revision/generation 条件发布 |
| 工程 schema 漂移 | 中 | 中 | 显式版本、v1 fixture、原子 sidecar manifest |
| shader 拆分增加 pass 成本 | 中 | 中 | 宏阶段而非一功能一 pass、fusion、ping-pong 和基准 |

---

## Success Metrics

### 首轮 U1–U3

- 所有现有测试和 GPU selftest 通过，固定输入输出无视觉差异。
- `pm-domain` 不含 Tauri/wgpu/ort/pm-ai/pm-engine 依赖，且没有未被 U3 消费的 selector/effect/fingerprint 抽象。
- 所有现有 RuntimeMasks 缓存和上传从单一 RegionStore/legacy adapter 进入 Engine。
- RegionGraph/RegionStore 能区分 Ready 零覆盖、Empty 和 Failed，不复制或建立第二套全图像素缓存。
- 无效 legacy payload 在任何 sink/Engine 调用前被拒绝，不能产生新 face + 旧 body 混合状态。

### 后续用户指标

- U4 后同内容重开项目无需重跑基础分割；同路径内容替换不会误命中。
- 500/1000 张项目记录当前照片可编辑 p50/p95、相邻照片预就绪率、区域缓存命中率、重复推理次数和队列积压时间。
- U5 后多人重分析、删除和重排样本集中的错人应用次数为 0。
- M3 另行验收批量参数覆盖正确率、1000 张导出完成率、总耗时和峰值内存。
- U7 后 preview/export 由同一 plan snapshot 驱动。

---

## Documentation / Operational Notes

- ADR 为目标架构的决策来源；本计划的 U-ID 勾选记录实际迁移进度。U5 在真实多人验收完成前保持未勾选，即使代码门禁已经通过。
- `docs/09-换机交接与后续开发指南.md` 是新机器恢复、U5 真实验收和后续 M3/M4 路线的总入口。
- `docs/02-技术方案.md` 在 U3、U4、U5 验收和 U7 完成时更新当前实现状态，避免提前宣称 sidecar/DAG 已落地。
- 模型新增仍需先更新 `config/model-manifest.json` 并通过 verify/release-check。
- `.pi-subagents/`、sidecar 测试产物和模型文件保持 gitignored 或写入临时目录。

---

## Sources & References

- Origin decision: `docs/adr/0001-region-graph-and-effect-dag.md`
- Current architecture: `docs/02-技术方案.md`
- Portrait matrix: `docs/03-AI精修功能矩阵.md`
- Current M2 implementation notes: `docs/07-M2任务拆解.md`
- Model gate: `docs/08-模型来源与合规清单.md`
- Related code: `src-tauri/pm-ai/src/lib.rs`, `src-tauri/src/lib.rs`, `src-tauri/src/commands/mod.rs`, `src-tauri/engine/src/lib.rs`, `src-tauri/engine/src/shader.rs`
- darktable pixelpipe cache: https://github.com/darktable-org/darktable/blob/master/src/develop/pixelpipe_cache.h
- OpenFX coordinate systems: https://openfx.readthedocs.io/en/latest/Reference/ofxCoordSystem.html
- Graphite architecture: https://graphite.art/volunteer/guide/codebase-overview/
