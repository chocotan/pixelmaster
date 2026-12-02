# PixelMaster Roadmap

以下功能入口已在精修工作台前端暂时隐藏（代码注释保留于 `electron/src/components/inspector/AdjustTab.tsx`），待后续算法/模型接入后重新开放：

## 精修 · 色彩调整

- [ ] **AI 智能调整**：统一 AI 调色面板容器与强度协同调度
- [ ] **AI 智能校色**：基于画面曝光、白平衡与肤色倾向的自动校色模型（支持「偏好原图 / 标准」风格切换与程度滑块）
- [ ] **AI 对样追色**：导入参考样片自动提取影调与色彩映射并迁移至当前照片
- [ ] **滤镜**：内置风格化滤镜分类与实时强度调节（源码已保留注释于 `electron/src/components/inspector/AdjustTab.tsx`）
