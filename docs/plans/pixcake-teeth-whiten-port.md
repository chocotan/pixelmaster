# 原牙齿双LUT移植

产品牙齿美白的旧去饱和/加白公式已替换为 `WhitenTeethV3.frag` 的两次原始LUT操作：先Whiten，再Bright。使用原配置 `UseGrayFuse=false`、`SoftLightAlpha=0` 对应分支；两个分支都严格使用 `alpha > 0.001` 的原门限，分别混合，不合并alpha、不反转次序，保留输入alpha。

## 证据和范围

原shaderSHA256为 `1e926c7b43ed17d29f27a1f3f2feabe2f6718e1c9abcd38125f654b917b78f17`。原Whiten atlas为 `1c783ab2b335b8d036c77ce99347c18b73d0fc4b92edb3a39471210c339ba2ed`；原Bright atlas为 `112f2d16c36cfdfda00e902d7467820b0fd175b14b10f5c80ef611b21fb8a6f7`。两张都是512×512 RGB、8×8排列64层的原图字节，运行时作为Halide常量嵌入；没有新文件路径、额外渲染器或外部图像缓冲ABI。

原 `ToothMaskCombine.frag` 的明文输入契约是mask.g乘 `u_whiten/u_bright`，写入mask.r/g；consumer按mask.r/g分别乘 `u_degree`。原包脚本表明108/109/110范围0..100、子项缺省70。尚未证明原host的109/110绑定、combine输出实际dispatch及原ROI，不把这些输入路径声明为已恢复。

这里显式使用项目当前牙齿语义蒙版与项目用户强度作为适配层。项目 `teethWhite` 仍是总强度；`teethDesaturation` 作为Whiten权重、`teethBrightness` 作为Bright权重，三项从0..100归一化。mask为 `semantic_union(9) * source_face_mask.g`；这里的G是项目现有五官区域，不宣称来自原194点或原分割模型。产品保留现有前后阶段顺序。

## 参数和界面

子项默认70，主项仍默认0。旧`.pmp`、预设和历史缺少子项时补70；显式0必须保留；两子项全0或主项0时逐字节旁路。Qt和GPUI都添加两个真实子项，Qt组复位和双击复位恢复各自默认值。原25项人像控件索引保留，新两项追加；新ABI尾部也追加，不移动旧字段。

原生 `PmAdjustments` 16280→16288，尾部字段offset16280/16284；生成头模板与C++/Rust断言同步。固定1792-float渲染块使用1743/1744，parameter schema16、render schema17、AOT pipeline29，避免新版参数被旧worker错误接受。v36已签发到 `build/backend-workers-v36/` 与 `build/authorities/halide-u1-v36/`，273份受保护v35文件逐字节未变，旧窗口保留。

## 验收

`pm_teeth_whiten_contract` 用独立原GL atlas坐标公式验证23040个RGB、单项/组合权重、严格门限、零效果和原顺序反例；生产生成器编译通过。两张牙齿常量atlas加入现有host stub门禁，逐张核对全部平面浮点字节，设备缓冲数上限继续24。

Rust实际worker合同为 `halide_teeth_whiten_contract`：独立标量双LUT参考覆盖mask0/128/255、主项0/50/100、独立子项和双子项0、默认70、预览/导出和非零origin分块；原始参考通过产品中性渲染与f16输入，容差最多1 byte。未提供worker的纯编译不算实际像素验收。

v36的三后端预构建与canonical各9/9 Halide合同通过，生成器通过原数值资源预算，来源集合精确43项，全部23项tonecheck通过。CPU/CUDA各2项原牙齿、5项原肤色、9项人像和3项源图合同通过；18组独立牙齿组合最大差1 byte，零主项、双零子项与空蒙版精确不变，预览/整图/非零origin分块相同。

同一真实 `DSC08947.ARW` 在CPU和CUDA都通过RAW/AI/27项控件工作流、牙齿独立单项/默认组合与精确归零检查。旧项目恢复、显式0、双击复位与主项保持0由边界合同覆盖，6/6 Qt边界/裁剪/预设/真实批导/编辑/保护蒙版回归通过。真实图片位于 `build/runtime/pixcake-teeth-after-v36-{cpu,cuda}/`；完整构建、资源预算、像素及包验证状态记录在 `build/evidence/v36-original-teeth/` 的日志、status与report.json。OpenCL仅构建通过，当前runtime不可用。

两后端额外完成同一RAW的2732×4096实际预览：组合默认70各改变3021个像素，全部位于保守的源牙齿语义支持区，范围外像素与alpha精确不变。祛黄/明度独立输出不同，主项0与两子项0都精确恢复原帧；实际JPEG导出尺寸4688×7028。对照图和统计在 `build/runtime/pixcake-teeth-full-v36-{cpu,cuda}/{before-after.png,raw-validation.json}`。

独立发布目录 `build/pixelmaster-qt-release-original-teeth-v36/` 的staging、实际tar与deb解包运行均验证原生库/ORT/worker来源、JPEG输出、PNG截图和错误扩展名拒绝。tar SHA256 `580debd6bb98eb89bbf7177511692525e9e26ef1b7c4d73d14577f5be316036a`，deb `e521810d5ec2d19c4c70fcfbb792d97f04e8a3578dfee4132c3b87062ecea3a9`。桌面PID2238125已从独立目录打开，牙齿主项100、子项各70，实际sealed CUDA worker摘要 `5a75b6176eb854310534ffd19388c218ca4b103c7e7bebd9fe900ec1a51a76d8` 与发布文件相同；原窗口和用户工程保留。deb仍是本机Arch构造，未经Debian系统安装认证。

不包含亮眼生产替换、灰度融合分支、原194点/分割模型证明或Windows原程序framebuffer逐字节差分。自动审查已拒绝的其它恢复工作保持停止，未重新委派绕过。
