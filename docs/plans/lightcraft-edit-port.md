# LightCraft 编辑器移植执行清单

用户目标：保留 PixelMaster 基座和 AI，补齐 LightCraft Edit 实有功能、
Crop & Rotate、Remove、History；界面和蒙版基本 UI 参照 LightCraft 重构。
拖动始终显示清晰版本，不以低分辨率草稿替换画面。

上游固定提交：`b70ae1741e8236757377ca85eecaafb8788a82ab`。
直接核对来源：`crates/ui-egui/src/panels/{edit,right,masking}.rs`、
`crates/develop/src/settings.rs`、`crates/engine/src/cmd/develop.rs`。
下面是待验收清单，不代表已经完成。复制代码保留 MIT 来源与许可。

## Edit

| 功能 | 当前基础 | 待验收工作 |
|---|---|---|
| Light 六项 | 曝光/对比/高光/阴影/白/黑已接线 | 组开关、Auto、HDR和SDR rendition |
| Tone Curve | RGB点曲线、局部曲线 | 参数曲线四区、三个分割点、细化饱和度、目标调整 |
| White Balance | 色温/色调、源统计API | As Shot/Auto/各预设、吸管、JPEG相对刻度 |
| Color Mixer | 八带OkLCh已移植 | B&W模式和八带黑白混合、目标调整 |
| Color Grading | 旧槽保留，产品控件已移除 | 四轮、混合、平衡和亮度、预览导出 |
| Point Color | 无 | 采色、范围/精细化、色相/彩度/亮度/variance、样本管理 |
| Profiles/Presets | 默认RAW look | 上游自有基础profiles及amount、用户预设应用/保存/导入 |
| Effects | Texture/Clarity/Dehaze基础算法 | 分组控件；完整Vignette三style/羽化/圆度/高光；Grain roughness |
| Detail | 基础sharp/NR参数已有 | masking、NR detail/contrast/color detail/smoothness及UI |
| Optics | 畸变/横向CA基础参数 | 文件内镜头数据、自动CA、手动暗角、紫/绿去边范围 |
| Calibration | RGB主色六项 | Shadows tint及组开关 |
| HDR/AI Denoise | 现有输出RGBA8，AI人像模型 | 新数据/模型能力必须实际验证，不以开关冒充HDR/AI降噪 |

## Crop & Rotate（上游 right.rs）

- 自由、原始、1:1、4:5、8.5:11、5:7、2:3、4:3、16:9、16:10、自定义比例；锁/交换。
- 源相对裁剪框、拖动与句柄、90°左右旋转、H/V翻转、重置/应用/取消。
- 拉直角度数值/滑杆、地平线工具、Auto。
- 三分/网格/黄金/对角/三角/螺旋/无叠加及叠加方向。
- Geometry Upright Off/Auto/Guided/Level/Vertical/Full，最多四guide、约束裁剪和手动变换。
- 验收必须包括预览、AI蒙版坐标、尺寸、保存恢复和真实裁剪导出。

## Remove（上游 right.rs / pipeline spots.rs）

- Remove、Heal、Clone；Size/Feather/Opacity，点/笔刷、目标/源选取。
- 选中spot修改、刷新源点、删除单点/全部；Visualize Spots及threshold；Find Dust。
- 独立 Red Eye/Pet Eye 工具按上游实际入口核对。
- 上游名称不等于生成式模型：只迁移上游真实数学，AI使用 PixelMaster 可验证模型。
- 记录原始源相对坐标，操作/采样顺序确定，范围外不变；预览和导出一致。

## History

- 单照片快照列表、清空历史、跳转；Ctrl+Z/重做，拖动合并。
- 设置、主/局部曲线、蒙版、裁剪、修复均需统一快照，不跨照片串扰。
- 历史应用不再次记入历史；新的编辑清空redo；保存恢复与原工程兼容。

## UI 与蒙版

- 大画布、右侧直方图和折叠组、窄工具rail、底部filmstrip；保留图库/工程/AI入口。
- LightCraft深灰平面样式、按钮/数值输入/滑杆、色温和色彩方向渐变、焦点和tooltip。
- 蒙版列表、创建/命名/显隐/删除/复制/反转、叠加、组件Add/Subtract/Intersect、Amount。
- 基础Brush/Linear/Radial/亮度范围/色彩范围与现有人像AI区域清晰区分；模型型Object/Prompt/Sky等只有真实依赖可运行才验收。

## 执行与集成

各模块在独立工作副本完成并提交，主会话检查实际diff后逐项集成。共享状态/工程/
桥接和固定参数ABI由主会话协调；避免两个写者修改同一checkout。Halide继续是
产品像素执行者，新增数学不引入第二个像素引擎。新增参数尾部拟使用1605以后
空位；实际查验后1605..1609仍属于身体肤色/眼牙控制，Edit从1610起，Crop从1770起。
不得覆盖110条局部调整记录或五项已有cosmetics。版本/源哈希/资源门禁在最终图确定后刷新。

最终验证覆盖清晰拖动、每个真实控件、工具坐标、历史跳转、保存恢复、原图对比、
预览/导出、三后端、内存和响应；未通过的项继续保留待办，不标完成。
