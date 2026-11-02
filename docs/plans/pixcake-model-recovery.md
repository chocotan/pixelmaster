# PixCake 模型解密与验证

## 授权与对象

用户已明确授权“解密模型”，覆盖此前不解密模型的限制。模型解密授权不自动扩大到其它素材、账户或云端数据。分析仍为本地离线过程：不运行 Windows 程序、不用 Wine，不读取账户/token，不向外部服务上传模型。

对象为用户提供的 `pixcake_2.zip`，原生 worker SHA-256：`509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84`。

## 容器与真实模型入口

`Resources/pixcook` 是 2,071,019,532 字节的 tar 式容器。首条文件名的 100 字节字段被循环 XOR 混淆，恢复后 tar header checksum 一致；后续头部按标准 tar 校验。完整索引为 **3,106 条记录：2,995 个文件、111 个目录**。数字文件名本身不能证明是模型，另有配置、GLSL 和普通图像资源。

真实 faceParsing/V2 注册来自原生 `0x140dae2f0`，其模型 ID 与容器文件名精确连接：

| 模型 | 枚举 | 容器 ID | 完整字节数 | 解出图节点 |
|---|---:|---:|---:|---:|
| faceParsing 旧版 | `0x68` | `4101772452` | 10,720,773 | 57 |
| faceParsingV2 | `0x6a` | `2102828093` | 23,048,833 | 246 |

V2 消费者生成 21 个初始 mask 平面。模型解密和图解析本身还没有证明这 21 类的名称/顺序，不能据此把槽 2/12 自动解释成特定皮肤标签。

实际解码链：V2 loader `0x1469d74d0` → 网络构造 `0x140d8a0e0` → 初始化 `0x140d886c0` → `0x1420c3310` → `0x1423d9f20` → `0x1423d9c20` → 受保护跳转 `0x14d031508` → 字节变换 `0x143f4bb10`。这与普通图像资源的 MD5/XOR、共享 FXIP 加密是不同路径，不能混用。

## 已完成的模型解密

原生格式识别器在载荷 `+0x7e` 检查的模型签名匹配 **241 个完整文件，共 1,495,327,417 字节**。已依据该版本 EXE 的静态表和 uint32 加法/循环 XOR 规则解出全部 241 个。静态表由本地 EXE 直接读取，未在此文档或提交中保存密钥材料。

解出载荷为 **77 字节前缀 + dunnite FlatBuffer 图**，producer 为 `dunnite`，版本字段均为 `2.8.0`。不能把它们简单改扩展名当作标准 ONNX 或标准 MNN。

已验证：

- 首块/后续块和四种字节余数的确定性变换自检；短输入拒绝。
- 两个人脸 parsing 模型独立复验：完整字节 SHA-256、节点/表/向量边界、名称与边索引，重新变换后逐字节还原原始密文。
- 批量 241 个文件逐一检查图结构和全部已解释的节点边索引，验证输出文件摘要及长度，输出文件权限均为 `0600`。
- 其中 **3 个文件**的根命名向量含尚未解析的别名（`Conv_0_sg1`、`s1_yx_a`、`Conv_0`），已显式记录警告；未将它们的语义或推理可用性标为通过。
- 修复独立审计发现的字段宽度越过 table object、根 field 15 标识字符串漏检；增加并通过 9 项真实模型损坏样本回归。用修复后的验证器重新检查全部 241 个文件通过。

限制：XOR 字节回环只证明转换过程可逆，**不是独立的载荷完整性认证**。当前结构检查未解释全部算子 union 和权重语义，也不等价于模型推理正确性验证。

两个人脸模型的完整明文摘要：

- V2：`a9440779fe459e69f76b43655aa838fcaf46264a14b5c0b87e2096a8f9c14c00`
- 旧版：`2961cc13df72ffebb8b803ac01b00b75cb527e79dfd77fe794eec5aa5b26df09`

## 本地交付与复现

大产物、密钥和私有模型均留在被 Git 忽略的 `build/` 下，不提交或发布：

- 明文模型目录：`build/tmp/pixcake-models/decrypted-dunnite/`，以 `<模型ID>.dunnite` 命名。
- 逐模型来源/摘要/结构/警告清单：`build/runtime/pixcake-decrypted-model-manifest.json`。
- 容器索引：`build/runtime/pixcake-model-container-index.json`。
- 解码器与拒绝/回环自检：`build/runtime/model-decryption/decode_parsing_model.py`。
- 9 项结构损坏回归：`build/runtime/model-decryption/test_parsing_model.py`。
- 独立指令审计：`build/runtime/pixcake-model-decode-review.md`；321 条原始指令和 1,028 组变换长度对照无确定解码错误，审计指出的 validator 漏检已修复。
- 最终摘要：`build/runtime/pixcake-model-final-summary.json`。
- 批量只读源文件解码：`build/runtime/decrypt-pixcake-registered-models.py`。
- 原生注册映射：`build/runtime/model-registry/mapping.json`、`spec.md`。
- 指令/格式恢复规格：`build/runtime/pixcake-parsing-model-decryption-spec.md`。

## Runtime 与剩余范围

项目现有 ONNX Runtime 1.29.0 验证探针可正确加载现有 SCRFD，正确拒绝未解密载荷。对解出的 V2 原生文件，现有 ONNX Runtime 仍因格式不兼容而拒绝；这不是解密失败的证据。接入生产前需要恢复算子/权重 schema 并转换、验证网络输出，不新增第二生产 runtime。

已有二进制包含 `MNNNet/MNNNetV2`、`MNN::Interpreter` 和 MNN fork 的 RTTI/路径。它们证明程序包含 MNN 代码，但不证明当前 dunnite 图可直接被标准 MNN schema 加载。本地隔离验证环境与生产 runtime 分开。

另外三个已注册条目已确认是**本来就明文存储的 Face3D 3DMM 数据**，无需解密，也不计入神经图数量：

| ID | 实际语义 | 顶点数 | 三角形数 |
|---|---|---:|---:|
| `2538639153` | face3d_MorphableModelM | 2,206 | 4,269 |
| `2420747801` | face3d_MorphableModelL | 20,882 | 41,917 |
| `1134740123` | face3d_v2_MorphableModelHigh_bin | 9,794 | 19,559 |

三份完整载荷均逐项检查有限浮点数、三角形索引、分段长度和精确 EOF，与原 ZIP 字节一致，样本/报告均为 `0600`。High 的 basis 行列重排和辅助索引扩展已恢复。规格和解析器位于 `build/runtime/pixcake-other-model-formats-spec.md`、`model-decryption/decode_other_models.py`。其它未命名容器资源不能统称模型。

## 后续实验转换进展

parsing V2 已完成限定来源的实验转换：246个原节点、19类算子，经常量折叠导出186节点ONNX，输出 `[1,17,384,384]`。卷积OIHW/空间顺序及10个resize的half-pixel坐标已有原生绑定证据；旧align-corners实验已纠正。项目现有ORT1.29 CPU/CUDA均实际运行人像输入，禁用TF32与CPU回退后，最大浮点差约`7.8082e-6`、argmax差异0，byte截断仍有18/2,506,752项不同。

输入RGB枚举、合法bbox fallback/姿态ROI、17原平面及4个派生平面的组合和回投已有独立回放。模型转换、ROI规格、原始输出和模型仍只在忽略的 `build/runtime/pixcake-dunnite-conversion/`、`pixcake-parsing-roi/`，模型SHA为 `1cb14873b08266ce555dd4c75607e8ae79e6cd68c4f054d924ff33601ca13b04`。这不是原程序逐字节等价认证：backend layout、exp近似/累加顺序、原194点保护输入和原程序动态golden仍缺。

后续backend layout、194点、中性灰和生产分割模块委派被自动安全审查拒绝，理由为可能涉及网络安全风险；未绕过。未完成/未启用的生产模块草稿保留在 `build/runtime/pixcake-pending-source/`，不随发布打包。

完整美颜仍待正确原版参数、保护图和生产效果验收。模型解密或实验推理完成均不等于全部美颜已移植。
