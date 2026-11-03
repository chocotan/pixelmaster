# 原肤色冷暖与色调LUT移植

两项已接入参数、C ABI、Qt/GPUI和同一Halide生产图，完成三后端实际worker、真实照片、两卡与安装包验收。输入明确适配本项目signed控件和source skin mask；原宿主/原mask完整等价仍未证明，不能把本次算法核心与实际目标功能交付扩张为整个原产品输入链完成。

## 原算法与资产

同一份原 `SkinAdjustV2.frag` 已用于美白/红润，本次接入其中明确的 `SKIN_TEMP`、`SKIN_TINT` 两分支。原配置 `SkinAdjust/effect.json` 的 `TempColdPath`、`TempWarmPath`、`TintGreenPath`、`TintMagentaPath` 分别选择 `cold.png`、`warm.png`、`TintGreen.png`、`TintMagenta.png`。这四项是颜色查表数据，不是神经模型。

| 原配置 | 原像素资产 | RGB SHA-256 |
| --- | --- | --- |
| TempColdPath | skin-cold.rgb | f8113b9bd53057d1ef58f817f973a5f57e67d927a3fb978f0d8a90e6a23fb712 |
| TempWarmPath | skin-warm.rgb | 83049ce75c2b68ea70d644b8037dd7231ad2cfd535e0ff7525ec7337d92afb11 |
| TintGreenPath | skin-tint-green.rgb | 6b2c95ea7c2f381383020a3444105e46a6968aba812b85ecb304614f0b18937a |
| TintMagentaPath | skin-tint-magenta.rgb | da9d4ecb87b34e50fed98f0966bad8d6ca72e385aebfc7984e46a0c235e5f4d4 |

均为512×512 RGB uint8、786432字节，原PNG行序，无翻转/颜色管理转换。已核ZIP字段/载荷CRC、完整PNG所有chunk CRC及IEND到EOF、解码回环、Pillow实际load/raw往返；八顶点独立插值和193个中性灰点核对实际冷/暖/绿/品红方向。来源manifest只入公开颜色资产身份，不包含解码材料或密钥。

## 参数与适配范围

原参数记录80003 `SkinColorTemperature`、21015 `SkinColorHue` 范围均−100..100；表默认归一值0.5，原Web界面初值0。本项目新增 `skinTemperature`、`skinTint`，默认0；负值分别选择冷/绿，正值选择暖/品红，原shader程度为 `abs(value)/100`。这是明确PixelMaster输入适配，原host正负选择/纹理上传和完整参数生产关系仍未恢复，不宣称完全一致。

蒙版继续使用本项目已有源空间皮肤覆盖 `max(R*(1-G),B)`。原mask/model/194点及实例选择并未被这次移植证明等价。没有启用 `SKIN_GREY`、`SKIN_CHOOSE`、`SKIN_LIGHTNESS` 或此前被拒绝的模型恢复路径。

原shader顺序严格为美白→红润→温度→色调，全部在同一归一sRGB域。每步计算 `alpha=mask*amount`，仅在严格大于0.001时采样原64³ cube并混合；没有插入量化、额外clamp或第二渲染器。最后只做一次回线性并恢复HDR超1余量；源alpha不进入颜色LUT。

两个新参数都为0时必须保持旧效果路径；全0、无覆盖和完全保护区域要求原值逐位保留。新增中间Func只是局部调度边界，实际旧v43与新图的原生C ABI兼容测量单独进行，不通过篡改旧版本协议来绕过身份核验。

## 实际跨层接线

- AdjustParams：`skin_temperature` / `skin_tint`，默认0；typed与wire拒绝NaN、Inf或超出−100..100。
- 参数槽1745/1746，原1792浮点块不扩大；parameter修订17、render18、AOT33，CONTRACT_VERSION8不变。
- C ABI仅尾部追加两float，偏移16288/16292，总大小16296；原字段偏移保留。
- Qt与GPUI追加第27/28索引，两项归入肤色组；原27项顺序、牙齿子项默认70及项目未知字段保留。
- 旧项目缺省0，显式负值/0保留；控件复位、历史/撤销及序列化纳入现有合同。

## 设备常量与原预算

v43最大设备缓冲数22，直接添加四个原图会超原24上限。本次只将每个控制的两个原RGB平面拼为一个512×512×6只读常量：前3通道冷/绿，后3通道暖/品红；符号选择偏移0/3。原Lut3D仍只看一个RGB切片，像素公式不变。

构建门禁对四个旧RGB常量和两个新packed常量逐字节匹配原八份资产的平面字节，检查尺寸/步长和全部源SHA。不得通过把常量从计数中删除、重命名对象或扩大24缓冲/8MiB PTX/16MiB对象/3GiB生成内存限额来签发。实际新AOT测量决定是否符合原预算。

## 已执行检查

类型参数/协议：engine82项通过、2项原有忽略；render-contract49通过；GPUI check与signed slider/分析触发定向测试通过。C ABI12项通过，Qt29参数分发/负值/零值/组复位/旧项目/undo/redo/往返与静态编译通过；这不代替新worker实际运行。

独立Halide合同对四张LUT全部64³×3格点通过，两个packed常量的完整shape/stride/原字节一致。67083组RGBA×33参数组合，989694次bitwise no-op，门限、符号、顺序反例及alpha保持通过；独立八顶点GL坐标参考CPU最大3.2261e-6、CUDA最大3.5689e-6，严格小于1e-5。原whitening合同仍通过。

真实worker合同 `engine/tests/halide_skin_temperature_contract.rs` 包含原资产SHA和独立采样oracle、Gamma/Linear/HDR、正负/软mask/保护区/严格阈值、奇数tile和非零origin、源坐标预览覆盖，CPU/OpenCL/CUDA均实际6/6通过。每后端九套实际像素、各6项Qt工作流、各15项RAW支持区/alpha/精确归零及完整JPEG通过；客户端CPU分块修复后又用当前客户端重跑三后端九套/Qt6以及CPU完整RAW15，证据分别保留。

旧v43 worker与发布不变，新图使用独立v44目录。新v44自身也已完成实际610.396秒、25轮、零重启、FD43的600秒标准验收；首次初始化缓存重放超时及同条件短诊断通过均单独留证，未上调产品期限或冒充首次失败已定位。没有48小时任务。

## 最终实际交付

正式canonical16/16、CPU13/13、OpenCL15/15通过，完整生成12分07秒，在原3GiB/0swap硬限内。实际两张NVIDIA均通过五模块禁JIT正控/原PTX负控；真实坏native拒绝、caller state恢复和原PTX成功读回覆盖default及四个signed方向。原GLSL的RGB32F浮点色表分支与Halide最大误差2.02e-6；RGB8线性采样没有达到同一严格浮点门限，限制保留。

额外四核检查定位到普通4096² CPU块约7.4秒，超过原5秒请求预算；共享chooser已按认证CPU backend将edge限制1024，导出与计划一致，不修改图、参数或deadline。四核实际Qt/RPC完整RAWneutral28.95秒、冷暖正负约28–29秒、色调/组合约26–27秒、Portraiture35.26秒，全尺寸/精确重复base及新效果差异通过。详情见 `cpu-export-tile-budget.md`。先前v44未修正包保留并明确标记中间产物。

最终Linux三后端包在 `build/pixelmaster-qt-release-skin-temperature-tint-v44-cpu-tiles-final/`，tar SHA为 `10cee5b56f80d2a2a0e57b3662651bac5a818659a24823b76cff9d1758f25f91`，本地deb为 `fff9bb1bbb5e3f77e30b698f266f9870f8292aec5632aa630e670369d9e0edf8`。staging、实际tar/deb解包运行、loader/ORT/sealed worker、错误PNG扩展名拒绝和27个运行文件字节一致通过；本地deb明确未认证Debian安装，受当前主机ABI约束。

Debian13四核CPU最终包交付副本在 `build/debian-native/v44-trixie-cpu-tiles-final/release/`，与实际构建目录 `newbuild/debian-native/v44-trixie-cpu-tiles-final/release/` 六份交付文件逐字节相同。应用deb SHA为 `fa2b9b34368ce61cdd4f09af24f357fd4464e2937246e8f0b278329976f715ab`；tar为 `a8ae12917376853a4e2347bc0c8b7c9b50a6f384ea30746a34ba1eb9d8cbba87`。先安装同目录LibRaw0.22.2真实依赖包，再安装应用；clean apt和依赖检查、AOT33接受/32拒绝、已安装worker Penryn RPC及新16296字节ABI/29控件通过，不外推完整Qt/AI旧CPU资格。

统一报告在 `build/evidence/v44-skin-temperature-tint/report.json`。旧v43默认0兼容为134组、7,410,048,160字节零差异，完整RAW热时间中位数差0.6%–2.1%，均为有界共享机器观察。最终源码提交后另逐文件核对471份Linux与512份Debian生产输入，不更改包的原HEAD加diff构建身份。
