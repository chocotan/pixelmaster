桌面端 AI 智能修图软件（代号：PixelMaster）开发需求文档 (PRD) & 技术架构文档 (TDD)第一部分：产品需求文档 (PRD)1. 产品定位与目标针对商业摄影、婚纱写真、批量人像精修场景，打造一款支持跨平台（Windows / macOS）的高性能桌面端修图工具。具备 RAW 格式高保真解析、60fps 实时预览、基于 AI 的精细人像修图（皮肤磨皮、面部液化、智能美型）以及极速批量导出能力。2. 核心功能模块清单模块名称核心功能点需求描述工程与图库管理文件导入与胶片索引支持单张及批量文件夹导入（RAW/TIFF/JPG/PNG）；支持生成 Fast-Preview 缓存。元数据与EXIF读取并展示 ICC Profile、相机型号、镜头参数、ISO、快门、光圈等信息。非破坏性编辑引擎基础参数调节曝光、高光、阴影、对比度、色温/色相、饱和度、HSL 调色、色调曲线。色彩管理 (CMS)支持广色域（Display P3 / Adobe RGB）精准映射转换至显示器与导出目标 ICC。历史记录与撤销节点化（DAG）参数追踪，支持无限次 Undo/Redo，编辑历史可序列化存储。AI 人像精修人脸与人体分割自动识别图像中所有人脸，返回 106+ 面部关键点与全身语义分割 Mask（皮肤、头发、衣服、眼睛、牙齿）。中性灰/高低频磨皮结合 AI Mask 与频域分解算法，保留皮肤纹理（毛孔）的同时消除痘印、斑点与阴影。智能液化与美型基于人脸关键点提供眼睛放大、瘦脸、下巴调整、微笑唇等参数化控制。智能牙齿美白/亮眼针对局部 Mask 的色彩映射与对比度增强。批量导出与同步预设批量应用将当前图片的调节参数与 AI 精修开关一键同步给多张选中图片。高并发导出管线支持后台多线程批量导出 JPG/TIFF/PNG，自动防止显存与内存溢出 (OOM)。3. 非功能性需求 (NFR)实时响应速度： 拖动基础调色滑块（曝光、对比度等）在 4K 显示器下预览帧率不低于 50-60 fps。AI 推理时延： 2000 万像素单张人像全套 AI 检测 + 分割推理耗时在 RTX 3060 / Apple M1 以上设备小于 300ms。稳定性保障： 连续导出 1000 张 RAW 文件，内存/显存占用保持平稳，禁止出现泄露与 OOM 崩溃。第二部分：系统技术架构文档 (TDD)1. 技术选型矩阵+-----------------------------------------------------------------------+
|                         Tauri Frontend (React / Next.js)              |
|                     UI State, Canvas WebGL, Sliders, Layout           |
+-----------------------------------------------------------------------+
                                   | (Tauri IPC / Serde JSON)
+-----------------------------------------------------------------------+
|                          Rust Application Core                        |
|        Task Queue, State Management, File I/O, Project Serializer     |
+-----------------------------------------------------------------------+
            | (C-ABI / Direct Bindings)             | (C-ABI)
+---------------------------------------+ +-----------------------------+
|    GPU Render Engine (C++ / WGPU)     | | AI Inference Engine (C++)   |
| LibRaw, Halide, WGSL Shaders, LCMS2  | | ONNX Runtime / TensorRT/CoreML|
+---------------------------------------+ +-----------------------------+
桌面客户端外壳： Tauri v2 (Rust + React 18 + Tailwind CSS)后端调度核心： Rust (Tokio, Crossbeam, Serde)图像解码与预处理： LibRaw (C++) + FFmpeg/Skia渲染与 Shader 管线： WGPU (Rust) 或 C++ / WGSL色彩管理系统： LittleCMS 2 (LCMS2)AI 推理引擎： ONNX Runtime（通用平台）/ TensorRT（NVIDIA 加速）/ CoreML（macOS 加速）2. 关键管线与算法设计2.1 图像渲染管线（非破坏性编辑）所有的图像调节操作均不修改原图，而是构建为一个 有向无环图 (DAG)，最终由 Shader 计算绘制：[ RAW File ] -> LibRaw Decode -> [ Linear RGB Float32 ]
                                       |
                                       v
[ Mipmap Pyramid / Tile Loader ] -> Base Adjustments Shader (Exposure, Contrast, HSL)
                                       |
                                       v
[ AI Mask Overlay & HF/LF Fusion Shader ] -> Color Grade (LUT / Curves)
                                       |
                                       v
[ LCMS2 Color Space Conversion ] -> Display Canvas (WGPU Framebuffer)
Mipmap 金字塔加载： 针对超大 RAW 文件（例如 6000 万像素），建立 1/1, 1/2, 1/4, 1/8 多级分辨率金字塔。当前 Viewport 缩放比例仅加载对应层级，避免无谓的高分辨率计算。高低频分解磨皮算法 (Frequency Separation)：低频层 (Low Frequency)： 通过高斯/双边滤波提取色彩与光影，应用 AI 皮肤 Mask 进行局部光影平滑，消除瑕疵与色斑。高频层 (High Frequency)： 通过原图减去低频图提取皮肤毛孔与纹理细节，最后将低频平滑图与高频细节图重新叠加，实现“留纹理去瑕疵”的高级质感磨皮。2.2 端侧 AI 推理管线Input Image -> Resize & Normalization (GPU) -> ONNX Runtime Execution
                                                    |
         +------------------------------------------+------------------------------------------+
         |                                          |                                          |
         v                                          v                                          v
[ Face Keypoints Model ]                [ Skin/Portrait Segment ]                  [ Feature Extraction ]
(106 Points Array)                      (8-bit Alpha Mask)                         (Lighting/Age Features)
         |                                          |                                          |
         +------------------------------------------+------------------------------------------+
                                                    |
                                                    v
                                  Unified AI Context Object (JSON/Struct)
推理优化策略： 导入新图时在后台 Worker 异步触发 AI 检测，生成 AIContext 缓存（包含人脸框、关键点坐标、语义 Mask 索引），后续调节滑块时直接复用缓存，零推理开销。2.3 高并发批量导出与内存保护机制为防止批量导出时多线程挤爆内存/显存，设计 Token-Bucket 资源配额池 (Resource Pool Guard)：根据系统可用显存限制同时在 GPU 中处理的图像数量（例如 24GB 显存允许 4 路并发，8GB 显存允许 1 路并发）。采用 Producer-Consumer 模式，生产者读取 RAW 文件，Worker 线程执行 Shader 渲染与导出，消费完释放内存，确保内存曲线平稳。3. IPC 通信协议与数据结构契约Rust 核心与 React 前端通过类型安全的 JSON-RPC / Protobuf 协议通信。3.1 图像调整参数结构体 (AdjustmentParams)TypeScript// Shared Data Contract: AdjustmentParams.ts
export interface AdjustmentParams {
  imageId: string;
  // 基础调节
  basic: {
    exposure: number;      // -5.0 to +5.0
    contrast: number;      // -100 to +100
    highlights: number;    // -100 to +100
    shadows: number;       // -100 to +100
    temperature: number;   // 2000 to 12000 (Kelvin)
    tint: number;          // -100 to +100
  };
  // HSL 调色
  hsl: Record<string, { hue: number; saturation: number; luminance: number }>;
  // AI 精修
  aiPortrait: {
    enable: boolean;
    smoothSkin: number;    // 磨皮强度 0 - 100
    keepTexture: number;   // 纹理保留 0 - 100
    removeBlemish: boolean;// 自动祛痘
    enlargeEyes: number;   // 放大眼睛 0 - 100
    slenderFace: number;   // 瘦脸 0 - 100
    whitenTeeth: number;   // 牙齿美白 0 - 100
  };
}
3.2 IPC 命令定义 (Tauri Commands)Rust// Rust side IPC Definition
#[tauri::command]
async fn load_image_project(path: String) -> Result<ImageMetadata, String> {
    // 1. Decode Metadata & EXIF
    // 2. Generate Mipmap Fast Cache
    // 3. Return JSON Metadata to Frontend
}

#[tauri::command]
async fn update_render_pipeline(params: AdjustmentParams) -> Result<(), String> {
    // 1. Push updated params to GPU Render Engine Thread
    // 2. Trigger Canvas Re-render
}

#[tauri::command]
async fn start_batch_export(task: ExportTaskConfig) -> Result<String, String> {
    // 1. Initialize Task Queue
    // 2. Spawn Workers with GPU Guard
    // 3. Emit progress events to Frontend
}
4. 代码目录结构与 AI Agent 拆解开发指南为了让 AI Agent 顺畅地编写代码，项目建议初始化为以下目录规划：Plaintextpixelmaster/
├── src-tauri/                 # Rust 后端与 Tauri 配置
│   ├── src/
│   │   ├── main.rs            # 应用入口与 Tauri 事件轮询
│   │   ├── commands/          # Tauri IPC 接口定义 (Frontend-Backend Bridge)
│   │   ├── core/              # 业务逻辑与调度
│   │   │   ├── task_queue.rs  # 批量处理队列与内存控制
│   │   │   ├── project.rs     # 工程序列化与撤销重做
│   │   ├── engine/            # FFI 绑定层 (Rust -> C++/GPU/ONNX)
│   │   │   ├── render_ffi.rs  # C++ 渲染库接口
│   │   │   └── ai_ffi.rs      # AI 推理库接口
├── native/                    # 底层高性能 C++/CUDA 引擎
│   ├── include/               # C-ABI 头文件
│   ├── src/
│   │   ├── render/            # WGSL/C++ 图像处理算法与 LCMS2 色彩映射
│   │   ├── ai/                # ONNX Runtime 封装、TensorRT 逻辑、面部关键点/Mask 提取
│   │   └── raw/               # LibRaw 解析封装
│   └── CMakeLists.txt
├── src/                       # React / Next.js 前端代码
│   ├── components/
│   │   ├── canvas/            # WebGL / WGPU 渲染画布组件
│   │   ├── sliders/           # 参数调节面板与历史记录
│   │   └── gallery/           # 底栏胶片流与图库视图
│   ├── store/                 # Zustand 前端状态管理
│   └── types/                 # 与 Rust 对应的 TypeScript 类型定义
└── docs/                      # 算法与 Shader 规格说明文档
