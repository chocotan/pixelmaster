<p align="center">
  <a href="https://pixmaster.art/">
    <img src="website/favicon.svg" width="84" height="84" alt="PixelMaster Studio">
  </a>
</p>

<h1 align="center">PixelMaster Studio</h1>

<h3 align="center">Your RAW darkroom. Your portrait studio. 100% on your machine.</h3>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b>
</p>

<p align="center">
  <b>An open-source, non-destructive RAW developer and offline AI portrait retouching workbench, built in Rust.</b><br>
  Native GPU rendering with <code>wgpu</code>. Local AI inference with ONNX Runtime. Zero cloud uploads. Zero subscriptions.
</p>

<p align="center">
  <a href="https://www.rust-lang.org/"><img alt="Rust" src="https://img.shields.io/badge/Rust-1f1f24?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="https://wgpu.rs/"><img alt="wgpu" src="https://img.shields.io/badge/wgpu-Vulkan%20%C2%B7%20Metal%20%C2%B7%20DX12-1f1f24?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/License-GPL--3.0-1f1f24?style=flat-square"></a>
  <a href="https://github.com/chocotan/pixelmaster/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/chocotan/pixelmaster?style=flat-square&color=e83e6b&labelColor=1f1f24"></a>
  <a href="https://pixmaster.art/"><img alt="Website" src="https://img.shields.io/badge/Website-pixmaster.art-e83e6b?style=flat-square"></a>
  <a href="https://huggingface.co/chocotan2026/pixelmaster"><img alt="Hugging Face Models" src="https://img.shields.io/badge/HuggingFace-Models-1f1f24?style=flat-square&logo=huggingface&logoColor=ffd21e"></a>
</p>

<br>

<p align="center">
  <img src="website/assets/screenshot-retouch.jpg" width="100%" alt="PixelMaster Studio native portrait retouching workbench">
  <br>
  <sub><i>PixelMaster Studio running natively on Linux — automatic multi-person analysis with continuous 0–100 local AI portrait retouching.</i></sub>
</p>

<table width="100%">
  <tr>
    <td width="50%" valign="top" align="center">
      <h3>Download PixelMaster Studio</h3>
      <p>Ready-to-run releases for <b>Linux</b>, <b>macOS (Apple Silicon)</b>, and <b>Windows</b> — ONNX Runtime and verified local AI models included out of the box.</p>
      <strong><a href="https://github.com/chocotan/pixelmaster/releases/latest">Download Latest Release →</a></strong>
    </td>
    <td width="50%" valign="top" align="center">
      <h3>Website &amp; Documentation</h3>
      <p>Explore the darkroom architecture, inference pipeline, dataset boundaries, and model contracts.</p>
      <strong><a href="https://pixmaster.art/">pixmaster.art →</a></strong> &nbsp;·&nbsp; <strong><a href="docs/README.md">Technical Docs →</a></strong>
    </td>
  </tr>
</table>

<p align="center">
  <a href="#a-complete-raw-darkroom">RAW Darkroom</a> ·
  <a href="#studio-grade-ai-portrait-retouching--100-offline">AI Portrait Retouching</a> ·
  <a href="#before--after">Before &amp; After</a> ·
  <a href="#semantic-masking-that-understands-subjects">Semantic Masking</a> ·
  <a href="#liquify-sculpt--intelligent-removal">Liquify &amp; Remove</a> ·
  <a href="#fast-native-private">Performance &amp; Privacy</a> ·
  <a href="#downloads">Downloads</a> ·
  <a href="#build-from-source">Build from Source</a> ·
  <a href="#license--credits">License</a>
</p>

---

## A complete RAW darkroom

PixelMaster Studio starts as a serious, non-destructive RAW developer. Originals are never modified, and adjustments execute on the GPU through a scene-linear `wgpu` pipeline built for speed and color fidelity.

<table>
<tr>
<td width="50%" valign="top">

### ☀️ Light &amp; Dual-Engine RAW Decode
**Exposure, Contrast, Highlights, Shadows, Whites, Blacks**, live histogram, parametric region curves, and RGB/per-channel point curves. **LibRaw + Rawler** dual-engine decoding covers Bayer RAWs, Fujifilm X-Trans, Apple ProRAW JPEG-XL DNG, LinearRaw, and DNG Stage-2 `OpcodeList2/GainMap`, with **`.dcp`** camera profiles, **Lightroom `.xmp` preset import**, and **HDR EXR** output.

### 🎨 Color, AI Style Match &amp; 3D Relight
Ohno Planckian white balance &amp; eyedropper, **8-band HSL mixer**, **3-way color grading wheels**, targeted **point-color**, and B&amp;W mixing. Match any reference photo locally with **Spatial AI Color Match** (strict zero drift on self-reference) and shape virtual key/fill/rim light with **3D Normal Portrait Relighting**.

</td>
<td width="50%" valign="top">

### ✨ Optics, X-Trans/Bayer AI Denoise &amp; 2.5D Bokeh
**Lensfun** distortion/vignette profiles, **automatic lateral chromatic aberration** estimation for unprofiled lenses, and perspective crop; **RawNIND** Bayer AI denoise, **Fujifilm X-Trans joint AI demosaic &amp; denoise**, and depth-aware **GPU 2.5D Optical Lens Blur**.

### ⚡ 5K Culling, Bounded-VRAM Export &amp; Headless CLI
Native **`.pmn`** multi-photo projects, **5,000+ photo** filmstrip culling with offline AI quality scoring, cross-photo sync (`Ctrl+Shift+S`), bounded-VRAM tiled batch export (60–100 MP on 6 GB GPUs, Display P3 / Adobe RGB / target KB cap / borders &amp; watermarks), plus the **`pm-cli` headless CLI**.

</td>
</tr>
</table>

---

## Studio-grade AI portrait retouching — 100% offline

Commercial portrait retouchers charge per-photo cloud credits and upload client RAWs to remote servers. PixelMaster Studio runs an entire studio retouching suite **locally on your own GPU or CPU** — with per-person isolation for group shots (up to 4 subjects), continuous **0–100** sliders, double-click reset, and instant before/after preview.

### Before &amp; after

<table width="100%">
  <thead>
    <tr>
      <th width="33%">Original</th>
      <th width="33%">PixelMaster Studio (Local AI)</th>
      <th width="34%">Live Comparison</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="website/assets/demo-before.jpg" width="100%" alt="Original unretouched portrait"></td>
      <td align="center"><img src="website/assets/demo-after.jpg" width="100%" alt="Portrait retouched offline in PixelMaster Studio"></td>
      <td align="center"><img src="website/assets/retouch-before-after.gif" width="100%" alt="Before and after toggle showing offline blemish, skin, wrinkle, eye, teeth, hair and clothing retouching"></td>
    </tr>
  </tbody>
</table>

<p align="center">
  <sub><i>100% offline desktop output: blemish removal · textured &amp; frequency skin smoothing · nasolabial folds · eye redness · teeth whitening · hair smoothing · clothing de-wrinkling.</i></sub>
</p>

- **Blemishes &amp; Wrinkles** — Acne, blemishes, moles, oil shine, dark circles, eye bags (preserving aegyosal), unified 8-zone facial wrinkles, lip/neck wrinkles, double chin, two-stage glasses glare removal, beard stubble/shadow softening, and makeup softening.
- **Skin Texture &amp; Tone** — Textured skin smoothing, flat &amp; sculptural dodge-and-burn (face, body, hands), face/body skin tone unification, 3D facial contour &amp; feature lighting, brightening, rosiness, and custom skin-tone sampler.
- **Eyes, Lips &amp; Teeth** — Eye redness removal, sclera whitening, eye brightening, catchlight presets, two-stage AI double eyelid, AI tooth repair, teeth blemish &amp; edge refinement, whitening, and studio makeup overlays.
- **Hair, Body &amp; Clothing** — Flyaway &amp; stray hair cleanup, two-stage hair smoothing, gloss, gray-hair coverage, hair-part filling, hair color unification; body blemishes, armpit folds, clavicle &amp; jawline enhancement, hand/foot veins, stretch marks, AI tattoo removal, and **two-stage clothing de-wrinkling** that preserves fabric texture and prints.

<details>
<summary><strong>View full local AI portrait retouching &amp; sculpting catalog</strong></summary>

<br>

| Category | Local AI Models, GPU Shaders &amp; Sculpting Controls |
|---|---|
| **Blemishes &amp; Wrinkles** | Acne &amp; blemishes, mole removal, oil shine removal, dark circles, eye bags (with aegyosal protection), 8-zone facial wrinkles (forehead, frown, crow's feet, nose bridge, nasolabial, cheek, marionette, perioral), lip wrinkles, neck wrinkles, double chin, two-stage glasses glare removal (with glasses gate), beard stubble &amp; shadow softening, makeup softening |
| **Skin Texture &amp; Tone** | Textured smoothing, facial dodge-and-burn (flat / sculptural), body dodge-and-burn, hand dodge-and-burn, face &amp; body skin-tone unification, whitening, rosiness, facial contour &amp; feature 3D lighting, dewy glow, custom skin-tone eyedropper |
| **Body, Hands &amp; Feet** | Body blemishes, armpit fold cleanup, hand vein removal, foot vein removal, stretch marks, AI tattoo removal, AI clavicle enhancement, multi-angle jawline enhancement |
| **Eyes, Teeth &amp; Makeup** | Eye redness removal, sclera whitening, eye brightening, aegyosal brightening, two-stage AI double eyelid (generator + remover), catchlight presets, AI tooth repair, teeth blemish removal, teeth edge alignment, teeth whitening, themed makeup, lipstick, blush, contour |
| **Hair &amp; Clothing** | Stray hair removal (person &amp; outer edge), two-stage hair smoothing, hair gloss, gray-hair coverage, hair-part fill, hair color unify &amp; darken; two-stage clothing de-wrinkling (structure guide + detail repair) |
| **Facial &amp; Body Sculpting** | Facial contour fluency flow, slim face, V-line, cheekbones, jaw, eyes/nose/mouth/hairline micro-tuning; AI full-body shaping flow, conditional routing, 11-region local body shaping (height, legs, head, neck, shoulders, arms, waist, pregnancy belly protection) |

</details>

---

## Semantic masking that understands subjects

<p align="center">
  <img src="website/assets/screenshot-mask.jpg" width="100%" alt="PixelMaster Studio AI semantic masking and local color grading">
  <br>
  <sub><i>Automatic multi-person semantic segmentation with independent GPU local grading per mask layer.</i></sub>
</p>

- **Automatic Subject &amp; Organ Segmentation**: 26-channel facial parsing, 29-class body &amp; 4-task parsing (with automatic high-resolution zoom for small subjects in wide frames), fine hair-edge matting refinement, person role/age recognition, and 12-class scene &amp; pet segmentation.
- **Multi-Person Isolation**: Select up to **4 individual people** independently in group photos — isolate whole subject, face/body skin, brows, sclera, iris, lips, teeth, hair, clothing, sky, pets, or background in one click.
- **Composable Local Grading**: Combine AI semantic layers with brushes, linear/radial gradients, luminance ranges, and color ranges using add, subtract, and intersect operations. Every mask layer drives independent **Direct-GPU local tone, HSL, and curves**.

---

## Liquify, sculpt &amp; intelligent removal

<table>
<tr>
<td width="50%" valign="top">

### 🪞 Real-Time GPU Liquify &amp; Auto Sculpt
- Native `wgpu` mesh liquify with **push, push-left, smooth, twirl, pinch, bloat, reconstruct**, and one-click **freeze protection** for faces, organs, subjects, or backgrounds.
- **30+ facial** (with independent left/right controls) and **20+ body** proportion sliders applied per subject slot.

</td>
<td width="50%" valign="top">

### 🪄 Heal, Clone &amp; AI Object Removal
- Spot heal, seamless **Poisson healing brush**, and multi-blend **clone stamp** for classic cleanup.
- Built-in **SAM 2** interactive click-to-select, **LaMa** structural inpainting, and **Depth Anything V2** depth-assisted passerby removal.

</td>
</tr>
</table>

---

## Fast, native, private

- **Pure native desktop**: Written in **Rust** with **egui / winit** and **wgpu** compute/render pipelines (Vulkan on Linux, Metal on macOS, DirectX 12 / Vulkan on Windows) for low memory footprint and instant response.
- **Smart local acceleration**: AI inference defaults to `Auto` — CUDA on Linux/Windows, CoreML on macOS, with seamless fallback to multi-threaded CPU. Set `PM_AI_CPU=1` to run AI on CPU while keeping GPU rendering active.
- **100% local-first**: No sign-in, no cloud storage, no per-image credits, no subscription, zero telemetry. Your RAW files and client portraits never leave your disk.

---

## Current status

PixelMaster Studio is under active development and ships frequent releases:

- **Linux (x64)** is our primary hardware-verified daily-driver platform (Vulkan rendering + CUDA / CPU inference).
- **macOS (Apple Silicon)** and **Windows (x64)** release archives are built automatically by GitHub Actions on every release tag and bundle ONNX Runtime and verified local models.
- All core RAW development, semantic masking, GPU liquify, smart removal, AI color match, and local portrait retouching pipelines work fully offline today.

---

## Downloads

Grab a ready-to-run release archive from **[GitHub Releases](https://github.com/chocotan/pixelmaster/releases)** (includes `SHA256SUMS.txt`, ONNX Runtime, and verified local models — no separate model setup required):

| Platform | Package | Render &amp; AI Backends | Status |
|---|---|---|---|
| **Linux (x64)** | `PixelMaster-<version>-linux-x64.AppImage` | Vulkan · CUDA / CPU | Hardware-verified |
| **macOS (Apple Silicon)** | `PixelMaster-<version>-macos-arm64.tar.gz` | Metal · CoreML / CPU | CI-built release |
| **Windows (x64)** | `PixelMaster-<version>-windows-x64.zip` | DX12 / Vulkan · CUDA / CPU | CI-built release |

On Linux, make the AppImage executable and run (add `--appimage-extract-and-run` if FUSE is unavailable):

```bash
chmod +x PixelMaster-*-linux-x64.AppImage && ./PixelMaster-*-linux-x64.AppImage
```

> Linux requires a working Vulkan driver and X11/Wayland session (`fontconfig` and Noto Sans CJK are recommended for CJK UI text).

---

## Build from source

Requires stable **Rust**, **LibRaw**, and standard native build tools:

```bash
# 1. Clone the repository
git clone https://github.com/chocotan/pixelmaster.git
cd pixelmaster

# 2. (Optional) Download the local AI model pack from Hugging Face
hf download chocotan2026/pixelmaster --local-dir .

# 3. Build & launch the desktop workbench
cargo run --release --locked
```

Basic RAW decoding, global grading, cropping, and manual brush/heal tools work without downloading any models.

<details>
<summary><strong>System dependencies, build options, packaging &amp; environment variables</strong></summary>

### System dependencies
- **Ubuntu / Debian**:
  ```bash
  sudo apt install python3 build-essential cmake nasm pkg-config clang libclang-dev \
    libraw-dev libssl-dev libwayland-dev libxkbcommon-dev libx11-dev libxcb1-dev \
    libxkbcommon-x11-0 libx11-xcb1 libxcursor1 libxi6
  ```
- **macOS**:
  ```bash
  brew install libraw llvm pkgconf cmake
  ```
- **Windows (x64)**: Install Visual Studio C++ Build Tools, LLVM (`libclang`), CMake, NASM, and LibRaw (set `LIBRAW_DIR` and `LIBCLANG_PATH`).

### Useful commands
```bash
# Launch with local retouch manifest support or open a folder / .pmn project directly
cargo run --release --locked --features local-retouch
cargo run --release --locked -- /path/to/photos
cargo run --release --locked -- /path/to/project.pmn

# Headless CLI for metadata inspection, single render, or batch .xmp export
cargo run --release --locked -p pm-cli -- info photo.arw
cargo run --release --locked -p pm-cli -- render photo.arw -o out.jpg --color-space p3 --max-kb 2048
cargo run --release --locked -p pm-cli -- batch ./raws ./exports --preset film.xmp

# Run workspace architecture, pipeline-cache, i18n & WGSL quality gates
cargo run -p xtask -- baseline-run

# Verify release model inventory & SHA-256 pins
python3 scripts/fetch-release-models.py --dry-run

# Package a self-contained release bundle (with or without bundled models)
python3 scripts/package-desktop.py dev-local --bundle-models
python3 scripts/package-desktop.py dev-local --no-bundle-models
```

### Model directory layout &amp; environment variables
PixelMaster checks `models/` next to the executable first, then at the repository root (mapped by [`config/model-paths.json`](config/model-paths.json) and SHA-256 pinned in [`config/model-manifest.json`](config/model-manifest.json), [`config/local-retouch.json`](config/local-retouch.json), and [`scripts/fetch-release-models.py`](scripts/fetch-release-models.py)):

```text
models/
├── pretrained/
│   ├── face/scrfd_2.5g_bnkps.onnx
│   ├── person/{person_detector_dfine_s_obj2coco_fp16_folded.onnx, pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx}
│   ├── raw/{rawnind_bayer.onnx, xtrans-fast.onnx, xtrans-best.onnx}
│   ├── inpaint/{inpaint_lama.onnx, sam2_hiera_tiny_encoder.onnx, sam2_hiera_tiny_decoder.onnx}
│   └── depth/depth_anything_v2_small.onnx
├── custom/
│   ├── {face_parser, body_parser, matting_refine, person_role, scene_pet_seg}.onnx
│   ├── {pm_landmark_142, pm_landmark_ext52, ai_color_match}.onnx
│   └── {face_fluency_flow, body_condition, body_shaping, body_shaping_local}.onnx + *.template.bin
├── retouch/
│   └── *.onnx + companion *.onnx.export.json / *.template.{bin,json}
└── onnxruntime-gpu/lib/libonnxruntime.so (optional platform runtime)
```

| Environment Variable | Purpose |
|---|---|
| `PM_MODELS` / `PM_RETOUCH_MODELS` | Override root model directory / parent directory containing `retouch/` |
| `ORT_DYLIB_PATH` | Explicit path to `libonnxruntime` shared library |
| `PM_AI_CACHE_DIR` | Custom AI analysis &amp; `.ort` optimized graph cache directory |
| `PM_AI_CPU=1` | Force CPU inference for AI while keeping `wgpu` GPU rendering |
| `PM_DESKTOP_VSYNC=1` / `PM_DESKTOP_TRACE=1` | Enable VSync presentation or real-time frame timing logs |

</details>

<details>
<summary><strong>Keyboard shortcuts</strong></summary>

<br>

| Shortcut | Action |
|---|---|
| `Ctrl + O` / `Ctrl + S` / `Ctrl + E` | Import photos / Save `.pmn` project / Export |
| `Ctrl + Z` / `Ctrl + Shift + Z` (or `Ctrl + Y`) | Undo / Redo |
| `Ctrl + 0` / `Ctrl + 1` / `Ctrl + ±` | Fit to window / 100% view / Zoom |
| `Ctrl + Shift + S` | Sync grading &amp; curve adjustments across photos |
| `←` / `→` | Previous / Next photo |
| `C` / `E` / `O` / `[` `]` | Crop / Focus exposure / Toggle mask overlay / Brush size |
| Hold `\` / `Enter` / `Esc` | Hold for before-original / Confirm tool / Cancel |

</details>

<details>
<summary><strong>Workspace architecture &amp; ML documentation</strong></summary>

### Native Rust workspace (10 crates)

```text
  RAW / Image / .pmn / .xmp
         │
         ▼
  pm-domain · pm-engine · pm-cache    ── Dual RAW decode, DCP/XMP/optics, projects & 9-partition cache
         │
         ▼
  pm-render-contract · pm-gpu-engine  ── Single-source WGSL ABI, Direct-GPU viewport, 2.5D bokeh/relight & tiled export
         │
         ▼
  pm-ai                               ── ONNX Runtime pool, semantic analysis, AI denoise & warp solvers
         │
         ▼
  pm-sdk                              ── Headless GUI-free photo session, 57-stage retouch & export orchestration
         │
     ┌───┴────┐
     ▼        ▼
  pm-desktop  pm-cli                  ── Native egui/winit darkroom workbench & headless batch CLI (xtask runs arch/i18n gates)
```

- **9-part Technical Whitepaper Suite ([`docs/README.md`](docs/README.md))**:
  1. [System Architecture, Single-Source WGSL ABI & Headless Session Engine](docs/technical/architecture.md)
  2. [Dual-Engine Scene-Linear RAW, X-Trans/Bayer AI Denoise & Color/Optics](docs/technical/raw-and-color-science.md)
  3. [Zero-Readback Direct-GPU Rendering, L3 Delta Transfer, 2.5D Effects & Tiled Export](docs/technical/gpu-rendering-and-export.md)
  4. [Multi-Person Reconciliation, 512px Geodesic Partitioning & Semantic Masking](docs/technical/multi-person-and-masking.md)
  5. [57-Stage Local AI Portrait Retouch DAG, Dual-Stage Pipelines & High/Low-Freq Skin Engine](docs/technical/portrait-retouch-engine.md)
  6. [Neural Dense Flow, Proportion Solvers & Fold-Free Jacobian GPU Liquify](docs/technical/geometric-sculpting-and-liquify.md)
  7. [SAM 2 + LaMa Interactive Removal, Depth Passerby Cleanup & Poisson Healing](docs/technical/smart-removal-and-healing.md)
  8. [Adaptive VRAM Governance, 48 GiB 9-Partition Cache, 5K Culling & `.pmn` Container](docs/technical/caching-vram-and-culling.md)
  9. [Model Training Algorithms, Anti-Collapse Loss Engineering & Dual-Layer Verification](docs/technical/model-training.md)
- **Model contracts &amp; open training guides**: [`ml/README.md`](ml/README.md) and [`ml/models/`](ml/models/) (repository rules in [`AGENTS.md`](AGENTS.md); this git repo never ships images, private labels, or model weights).
- **Official website**: [`website/`](website/index.html) (auto-deployed to [pixmaster.art](https://pixmaster.art/) via GitHub Pages).

</details>

---

## License &amp; credits

PixelMaster Studio source code is licensed under **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**. Additional third-party notices: [algorithm-MIT.txt](docs/technical/licenses/algorithm-MIT.txt) · [icons-ISC.txt](docs/technical/licenses/icons-ISC.txt) · [lensfun-CC-BY-SA-3.0.txt](docs/technical/licenses/lensfun-CC-BY-SA-3.0.txt).

No model weights are bundled in this source repository. Separately downloaded third-party pretrained models remain subject to their respective upstream licenses:

<details>
<summary><strong>Third-party pretrained model licenses</strong></summary>

<br>

| Pretrained Model | Size | Role | Upstream Project | Upstream License / Terms |
|---|---|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | 3.1 MB | Face detection | [InsightFace (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) | Code MIT; pretrained weights under InsightFace non-commercial research terms |
| `person_detector_dfine_s_obj2coco_fp16_folded.onnx` | 20.2 MB | Person detection | [D-FINE](https://github.com/Peterande/D-FINE) | Code Apache-2.0; upstream pretrained weight terms apply |
| `pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx` | 25.9 MB | Human pose estimation | [OpenMMLab RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Code Apache-2.0; Body7 dataset licenses apply (incl. non-commercial restrictions) |
| `rawnind_bayer.onnx` | 29.6 MB | Bayer RAW AI denoise | [darktable-ai (RawNIND UtNet2)](https://github.com/darktable-org/darktable-ai/tree/master/models/rawdenoise-nind) | **GPL-3.0** (dataset CC BY 4.0 / CC0) |
| `xtrans-fast.onnx` / `xtrans-best.onnx` | 4.7 / 19.4 MB | Fujifilm X-Trans AI demosaic &amp; denoise | [Greycard / CalibRaw](https://github.com/Duecki1/CalibRaw) | **GPL-3.0-or-later** |
| `inpaint_lama.onnx` | 101.4 MB | AI structural inpainting | [Big-LaMa](https://github.com/advimman/lama) | **Apache-2.0** |
| `sam2_hiera_tiny_{encoder,decoder}.onnx` | 76.2 MB | Interactive object segmentation | [Meta SAM 2](https://github.com/facebookresearch/sam2) | **Apache-2.0** |
| `depth_anything_v2_small.onnx` | 25.7 MB | Monocular depth estimation | [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | **Apache-2.0** |

</details>

---

## Star history

<p align="center">
  <a href="https://star-history.com/#chocotan/pixelmaster&Date">
    <img src="https://api.star-history.com/svg?repos=chocotan/pixelmaster&type=Date" alt="Star History Chart" width="620">
  </a>
</p>
