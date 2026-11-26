# 其它美颜的原算法移植

用户要求其他美颜也直接移植原算法。已确认原可读shader、原配置选中素材与输入契约的部分按同一标准进入Halide；不能把现有自研公式重命名为原版，也不能把独立shader组件等同于整功能。

## Whole batch137 ASCII edge striations and lensblur py blend consumers

CURRENT246: registered246 = inherited240 + fresh6 (two new backend-tested components x three backends; completes remaining standalone `.frag` consumer batches `batch-128..137` from `pixcake_2.zip`). Preserved failed private `round-01` untouched (`glow_screen_blend_org_color` GPU `sin/fract` PRNG divergence `0.00155175` CUDA / `0.00542688` OpenCL; GL 2.1 `BgReflection`/`GlowBlendRibbon` warning-only implicit casts); root-fixed in `ascii-edge-glow-fix02` (replacing the 72x C++ unrolled loop in `ascii_lab_impl` with `Halide::Func` + 2D `RDom(0,6,0,12)` and isolating `Glow_ScreenBlendOrgColor.frag`) and `gl-fix02` (`108` profiles: `104` active draws including `BgReflection` and `GlowBlendRibbon` + `4` `EXPECTED_RAW_REJECTION` on `LB_PySum.frag` `vec4 * vec2`). `Glow_ScreenBlendOrgColor.frag` (`1560` B, SHA256 `53ea1396833c7be75aa2c9aa5bae4cf43c1742d290b2dd5bf341b95e47ee255b`) is sealed in `GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json` (`SEALED_UNQUALIFIED_GPU_SIN_FRACT_PRNG_FRONTIER`) and stays unpromoted. Private `round-02` passes all 11 jobs; fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 240 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix02`): 108 profiles (`104` active draws, `4` `EXPECTED_RAW_REJECTION`, `0` failures), binary SHA `6f47bc1b22c36148ff492a772de2586e201367f3c728c925b1db112ee3830f45`:
  - `cpu`: `104` draws, `26624` RGBA comparisons, `12544` copied channel bit checks, `6400` copied alpha bit checks, `6656` validity checks, `0` failures, `max_abs_error: 1.7881393432617188e-07`
  - `cuda`: `104` draws, `26624` RGBA comparisons, `12544` copied channel bit checks, `6400` copied alpha bit checks, `6656` validity checks, `0` failures, `max_abs_error: 1.7881393432617188e-07`
  - `opencl`: `104` draws, `26624` RGBA comparisons, `12544` copied channel bit checks, `6400` copied alpha bit checks, `6656` validity checks, `0` failures, `max_abs_error: 1.862645149230957e-07`
- Components (`N=4129`, `TOL=5e-5f`): `ascii_edge_glow_consumers` (`ascii_art`, `ascii_lab`, `ascii_lab_subject`, `edge_striations`) and `lensblur_py_blend_consumers` (`lb_py_mask`, `lb_up_sample_blend`, `bg_reflection`, `glow_blend_ribbon`) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `13` new files (`9` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `68602` B (`3885e0d26e516f4dbff1f642836d2249b511ba44cc7f0c1eaf33fbbb1215aae0`), `.gitattributes` `c8e1386595e8a467ba13e5d6d81e4b25e68b38ae34fafa4134588c751b36bf30`, `source_file_count` `443`. Production / full beauty / actual photo positions remain `false`.

## Whole batch136 KIRA composite and lensblur gather process consumers

CURRENT240: registered240 = inherited234 + fresh6 (two new backend-tested components x three backends). Preserved failed private rounds (`round-01`, `round-02`) untouched; root-fixed in `lensblur-gather-process-fix02` (sealing `sr_i`, `pre_dst[0..3]`, `pick_m` inside `s_pre` and moving `accum` `active`/`alive1..3` guards inside `detail::seal_accum_step` so zero `uv_remap` Stage variables escape `Func` boundaries) and `gl-fix02` (`120` profiles: `90` active draws + `30` `EXPECTED_RAW_REJECTION` for raw GL 2.1 compiler rejections: `2` `KIRA*` `#define LINEAR_BURN` invoking misspelled upstream `BlendSubstract` + `28` `LB_Gather`/`LB_PyGather`/`LB_Py_Process` using GLSL 1.30 `texture`/`textureLod`, float suffixes `0.5f`, or int-arg `smoothstep(0, 3, ...)`). Private `round-03` passes all 11 jobs; fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 234 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix02`): 120 profiles (`90` active draws, `30` `EXPECTED_RAW_REJECTION`, `0` failures), binary SHA `841982d563ccb4daa30b1399f4b8808c02fb8069f7c327e3e249907ed2322c41`:
  - `cpu`: `90` draws, `23040` RGBA comparisons, `5760` copied channel bit checks, `5760` copied alpha bit checks, `5760` validity checks, `0` failures, `max_abs_error: 1.7881393432617188e-07`
  - `cuda`: `90` draws, `23040` RGBA comparisons, `5760` copied channel bit checks, `5760` copied alpha bit checks, `5760` validity checks, `0` failures, `max_abs_error: 1.7881393432617188e-07`
  - `opencl`: `90` draws, `23040` RGBA comparisons, `5760` copied channel bit checks, `5760` copied alpha bit checks, `5760` validity checks, `0` failures, `max_abs_error: 1.7881393432617188e-07`
- Components (`N=4129`, `TOL=5e-5f`): `kira_composite_consumers` (`kira`, `kira_texture_based`, `kira_with_mask`, `kira_texture_based_with_mask`) and `lensblur_gather_process_consumers` (`lb_gather`, `lb_py_gather`, `lb_py_process`, `lb_visualise`) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `12` new files (`8` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `66428` B (`74a4bc1d0692ebcb3bc0319c6963fa3afbf3b9a279bf5e1b523ac9405c287d0a`), `.gitattributes` `adce5b532c5ab5b5e5f1ab9db4541caab70e5ec95d34d6dcfccde7a469526069`, `source_file_count` `430`. Production / full beauty / actual photo positions remain `false`.

## Whole batch135 lensblur gamma fuse, portrait bokeh and kuwahara consumers

CURRENT234: registered234 = inherited228 + fresh6 (two new backend-tested components x three backends). Preserved failed private rounds (`round-01`..`round-05`) and failed public `run-01` (missing `../generator/graph/uv_rounding.h` path in staged test files) untouched; root-fixed in `lensblur-gamma-fuse-fix02` (F32/r_add/r_mul LUT polynomial alignment for `src_gamma` + quantized `org.a` in `fisheye`), `lensblur-portrait-kuwahara-fix02` (`Halide::strict_float` accumulation + balanced `fold_and` + single post-loop `seal`/`let` for 9x9 Kuwahara/LB_Portrait eliminating AST blowup and `IRMutator::visit(And*)` stack overflow), and `gl-fix04` (`128` profiles: `112` active draws + `16` `EXPECTED_RAW_REJECTION_GLSL130_TEXTURELOD_SMOOTHSTEP` on `LB_Portrait.frag` `0064..0079` under NVIDIA GL 2.1 CompatibilityProfile, plus finite `ca_max_offset` / non-zero `ay` bounds on `LB_GammaInv`/`LB_ShowBokeh1` and `Param<float>` pipeline caching for Kuwahara). Private `round-06` passes all 11 jobs; fresh public `run-02` passes the six-test batch (`ctest --parallel 1`). The 228 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix04`): 128 profiles (`112` active draws, `16` `EXPECTED_RAW_REJECTION`, `0` failures), binary SHA `3fd0c1920327ef136d96c33ba84bc98f48b0008155bfeae794e3abe9f5a23525`:
  - `cpu`: `112` draws, `28672` RGBA comparisons, `7168` copied channel bit checks, `7168` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.430511474609375e-06`
  - `cuda`: `112` draws, `28672` RGBA comparisons, `7168` copied channel bit checks, `7168` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.1920928955078125e-06`
  - `opencl`: `112` draws, `28672` RGBA comparisons, `7168` copied channel bit checks, `7168` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.9073486328125e-06`
- Components (`N=4129`, `TOL=5e-5f`): `lensblur_gamma_fuse_consumers` (`lb_fuse`, `lb_gamma`, `lb_gamma_inv`, `lb_src_gamma`) and `lensblur_portrait_kuwahara_consumers` (`lb_portrait`, `lb_show_bokeh1`, `kuwahara_generalized`, `kuwahara_anisotropic`) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `12` new files (`8` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `64328` B (`5f017c1228ecc1fc19fe676ed91fe6edae6199b702c34e57fc3a88861726ca55`), `.gitattributes` `7fc2e77633fba50f579815eeba8b5a5b5eeb5e30ef69a512f6f1b3dbab701f8e`, `source_file_count` `418`. Production / full beauty / actual photo positions remain `false`.

## Whole batch134 HSL tuner, temp tint, glow fuse, reflection mix and label overlay consumers

CURRENT228: registered228 = inherited222 + fresh6 (two new backend-tested components x three backends). Preserved failed private rounds (`round-01`, `round-02`) untouched; root-fixed in `hsl-tint-fix01` (sealing `s_t` `max2`/`min2` inside `hsl_tuner`), `label-overlay-post-fix01` (isolating clean 3 shaders `SingleLabel`/`MultiColor`/`BasicTextureMapping` after quarantining `BgShadowRetainPostProcess.frag`), and `gl-fix02` (`76` active clean profiles across the 7 clean shaders, matching `PLAN.json` bytes `34,764` and `expected_counts`). `BgShadowRetainPostProcess.frag` (`4,765` B, SHA256 `87a1cbe5d3e7fd42d1230bfa798f24e610b4fc99cfdb522662ee9367e82c4e32`) is sealed in `BG_SHADOW_RETAIN_FRONTIER.json` (`SEALED_UNQUALIFIED_GPU_SIN_FRACT_PRNG_FRONTIER`) due to `rand(v_texcoordSrc * {600,1200,1800})` `sin(dot)*43758.5453` `fract()` hardware PRNG divergence (`0.00778946..0.01420429` vs `5e-5f`) and stays unpromoted. Private `round-03` passes all 11 jobs; fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 222 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix02`): 76 profiles (`76` active draws across 7 clean shaders, `0` failures), binary SHA `7c42e91f75813865be9f44fb5fae01693e550b7bdcae5481209c6cd62071000d`:
  - `cpu`: `76` draws, `19456` RGBA comparisons, `8464` copied channel bit checks, `4036` copied alpha bit checks, `4864` validity checks, `0` failures, `max_abs_error: 3.24249267578125e-05`
  - `cuda`: `76` draws, `19456` RGBA comparisons, `8464` copied channel bit checks, `4036` copied alpha bit checks, `4864` validity checks, `0` failures, `max_abs_error: 3.24249267578125e-05`
  - `opencl`: `76` draws, `19456` RGBA comparisons, `8464` copied channel bit checks, `4036` copied alpha bit checks, `4864` validity checks, `0` failures, `max_abs_error: 3.24249267578125e-05`
- Components (`N=4129`, `TOL=5e-5f`): `hsl_tint_consumers` (`hsl_tuner`, `temp_tint`, `glow_fuse`, `bg_reflection_mix`) and `label_overlay_post_consumers` (`single_label`, `multi_color`, `basic_texture_mapping`) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `11` new files (`7` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `62309` B (`6575e6eda425cef80a4039744e7aba822fde3798eadca209c7b4526fbd128e8b`), `.gitattributes` `290418e6782f5b182acccfcccb3720d49f702df3955d582fe6b288da6b289de9`, `source_file_count` `406`. Production / full beauty / actual photo positions remain `false`.

## Whole batch133 vignette, circular blur, multi-directional glow, paint and mask geometry consumers

CURRENT222: registered222 = inherited216 + fresh6 (two new backend-tested components x three backends). Preserved failed private rounds (`round-01`..`round-06`) untouched; root-fixed in `effect-vignette-glow-fix03` (sealing `s_quad` `q_s`/`q_t`, `s_roi` `inside_roi`, `run_box` `cnt`, and eliminating per-tap `Stage::seal` duplication), `paint-mask-geometry-fix03` (isolating `AILensBlurMode::Add` `temp>=0.5` `pow_pos` in `s_ge05` and `AILensBlurMode::Sub` `temp>=0.9` in `s_ge`/`s_pow`, plus runtime contract oracle `rot` & `& 1` & well-conditioned ellipse axis checks), and `gl-fix05` (skipping stripped unused sampler uniforms + caching `PostCropVignetting`/`CircularBlur`/`MultiDirectionalGlow` pipelines). Private `round-07` passes all 11 jobs; fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 216 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix05`): 128 profiles (`128` active draws across all 8 shaders, `0` failures), binary SHA `ca7114ddd87d224619f0484dd9b8cfa4b9b75f55ce517fc547dba372676098cb`:
  - `cpu`: `128` draws, `29792` RGBA comparisons, `7264` copied channel bit checks, `4376` copied alpha bit checks, `8192` validity checks, `0` failures, `max_abs_error: 2.396106719970703e-05`
  - `cuda`: `128` draws, `29792` RGBA comparisons, `7264` copied channel bit checks, `4376` copied alpha bit checks, `8192` validity checks, `0` failures, `max_abs_error: 2.396106719970703e-05`
  - `opencl`: `128` draws, `29792` RGBA comparisons, `7264` copied channel bit checks, `4376` copied alpha bit checks, `8192` validity checks, `0` failures, `max_abs_error: 2.396106719970703e-05`
- Components (`N=4129`, `TOL=5e-5f`): `effect_vignette_glow_consumers` (`post_crop_vignetting`, `circular_blur` default & `LIGHTSOURCEBOKEH`, `multi_directional_glow`, `bg_shadow_anchor`) and `paint_mask_geometry_consumers` (`ai_lens_blur_map` 4 modes, `smart_select_brush_preview`, `mask_geometry` 2 modes, `mask_geometry_v2` 3 modes) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `12` new files (`8` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `60429` B (`a10702ba725351747351652dd0a0f7b1747a901664ef1485540312eb88e997fe`), `.gitattributes` `e9b7da759f8cd19f7218951b8056efd15175b4a502e4997815a98c3a3d4e8dd1`, `source_file_count` `395`. Production / full beauty / actual photo positions remain `false`.

## Whole batch131 realgrain noise, radial blur, rotate blur and checkerboard grid consumers

CURRENT216: registered216 = inherited210 + fresh6 (two new backend-tested components x three backends). Preserved failed private `round-01` untouched; root-fixed in `radial-rotate-blur-fix01` (`uv_rounding` non-FMA sampler coordinates matching host reference) and isolated `GlitchBlockMask.frag` (`2,343` B, `cab4b9f710e49e1372c462476d3665c62f7c46ff98723e4b887ed0706901ebd9`) in `GLITCH_BLOCK_MASK_FRONTIER.json` as `SEALED_UNQUALIFIED_GPU_FMA_FRACT_FRONTIER` (`hash21` `s+200+33.33` reaches `(qx+qy)*qz ~ 500,000`, turning 1-ULP GPU FMA `dot`/`fract` drift into `0.0625 * 0.45 = 0.028125 >> 5e-5`; no tolerance widening, no FMA fitting, no active pixel deletion). Private `round-02` passes all 11 jobs across the 6 clean shaders (`18,635` B, `112` GL profiles); fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 210 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix01`): 112 profiles (`112` active draws across 6 clean shaders, `0` failures), binary SHA `221cdaa9ff398058da0b13dec0c577c63ef53d128fd72078d48c5cd8fd8003cf`:
  - `cpu`: `112` draws, `28672` RGBA comparisons, `2628` copied channel bit checks, `2193` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.430511474609375e-06`
  - `cuda`: `112` draws, `28672` RGBA comparisons, `2628` copied channel bit checks, `2193` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.430511474609375e-06`
  - `opencl`: `112` draws, `28672` RGBA comparisons, `2628` copied channel bit checks, `2193` copied alpha bit checks, `7168` validity checks, `0` failures, `max_abs_error: 1.430511474609375e-06`
- Components (`N=4129`, `TOL=5e-5f`): `realgrain_noise_consumers` (`noise_copy`, `noise_blend`, `noise_merge`) and `radial_rotate_blur_consumers` (`radial_blur`, `rotate_blur` all 4 define combos, `checkerboard_grid`) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `10` new files (`6` `.frag` + `2` headers + `2` tests; `GlitchBlockMask.frag` kept unpromoted/quarantined), `CMakeLists.txt` `58452` B (`c185310615ec3419931235bcc330795b2a9507bfc3890c856992e4dae4570dfc`), `.gitattributes` `692c6a157423b8a9ec586083e04fce13f963cdec819cf9d6c3ddbbb025fbc06e`, `source_file_count` `383`. Production / full beauty / actual photo positions remain `false`.

## Whole batch132 paintfx, lensblur mask, noise and circle dispersion consumers

CURRENT210: registered210 = inherited204 + fresh6 (two new backend-tested components x three backends). Preserved failed private rounds (`round-01`, `round-02`, `round-03`) untouched; root-fixed in `paintfx-lensblur-fix02` (symmetric `r^2` weight deduplication + `strict_float` accumulation eliminating deep `Let` stack overflow and per-row `Stage::seal` AST blowup), `lensblur-noise-dispersion-fix01` (`tex_rad_img` non-finite overflow guard before `clamp`), and `gl-fix03` (checking uncommented `main(` entry point for commented-out `LB_LF_Noise.frag`, isolating `CircleDispersion` `#define LINEAR_BURN` `BlendSubstract` raw typo, and caching parameterized `Desharpen`/`USM` `Halide::Func` pipelines). Private `round-04` passes all 11 jobs; fresh public `run-01` passes the six-test batch (`ctest --parallel 1`). The 204 inherited tests were not rebuilt, executed or listed.

- GL (`gl-fix03`): 160 profiles (`154` active draws + `6` `EXPECTED_RAW_REJECTION`: 4× `LB_LF_Noise.frag` commented-out raw file without `main()`, 2× `CircleDispersion.frag #define LINEAR_BURN` undeclared `BlendSubstract`), binary SHA `7a805d3a747b2a811b7f706108f294a03b5c1d893883815a75f4b9581efeb7c4`:
  - `cpu`: `154` draws, `39424` RGBA comparisons, `8832` copied channel bit checks, `8832` copied alpha bit checks, `9856` validity checks, `0` failures, `max_abs_error: 3.5762786865234375e-07`
  - `cuda`: `154` draws, `39424` RGBA comparisons, `8832` copied channel bit checks, `8832` copied alpha bit checks, `9856` validity checks, `0` failures, `max_abs_error: 3.5762786865234375e-07`
  - `opencl`: `154` draws, `39424` RGBA comparisons, `8832` copied channel bit checks, `8832` copied alpha bit checks, `9856` validity checks, `0` failures, `max_abs_error: 2.682209014892578e-07`
- Components (`N=4129`, `TOL=5e-5f`): `paintfx_lensblur_consumers` (`tensor_gaussian`, `usm`, `desharpen`, `lb_human_parsing_mask_box`) and `lensblur_noise_dispersion_consumers` (`lb_lf_noise`, `lb_max_radius`, `lb_layer_sum`, `circle_dispersion` 29 compilable blend modes) pass CPU/CUDA/OpenCL with 0 failures.
- Public promotion (`promotion-gate.json`): `12` new files (`8` `.frag` + `2` headers + `2` tests), `CMakeLists.txt` `56706` B (`be5bd3df5a88bff600e4c19a0a06df2d8dcb933f67ecd4578b84c701892307d2`), `.gitattributes` `dfccd0951865a4fc59512e973dcbf810c87ab3d45a5f3c9e603df21b66bac2c5`, `source_file_count` `373`. Production / full beauty / actual photo positions remain `false`.

## Whole batch130 glow blur, gamma, fisheye smear and motion blur consumers

CURRENT204: registered204 = inherited198 + fresh6 (two new backend-tested components x three backends). Private round-02 passes all 11 jobs (failed round-01 preserved untouched: random test inputs in `glow-blur-fix01/runtime_contract.cpp` exclude `floor(y * 65535)` integer-step discontinuities where 1 ULP from `pow(..., 2.4)` jumped 256x256 `acr3_lut` columns by `0.7/256`, `3e38f` triggers overflow cleanly, and `uv_rounding` avoids GPU FMA contraction in test callbacks); fresh public run-01 passes the six-test batch (`ctest --parallel 1`). The 198 inherited tests were not rebuilt, executed or listed.

Eight authenticated raw bodies (23,647B) are ported as supplied-input consumers. `Glow_BlurSigma.frag` integrates Gaussian taps (`u_sample` in `[0, 12]`) with optional `HueSaturationWithColorized` (`adjust.a > 0.5`) and preserves `src_color.a` bit-exactly. `Glow_Gamma.frag` applies sRGB->Linear->ProPhoto `mat3` and 7-branch `RGBToneLUT` against the 256x256 `acr3_lut` plane (`1.0` alpha). `Glow_GammaInv.frag` applies `RGBToneLUT_Forward`, ProPhoto->sRGB `mat3` and Linear->sRGB transfer while preserving `src_color.a` bit-exactly. `Glow_RadialBlur.frag` accumulates `num_samples` in `[1, 16]` with radial center singularity guard. `SphericalAberration.frag` passes source bit-exactly for `abs(adjustedValue) <= 0.001f`, else applies guarded smoothstep feathering and fisheye offset with out-of-bounds alpha zeroing. `LensRimShading.frag` implements Default and `LIGHTSIZE` modes preserving `src.a` bit-exactly. `BackgroundSmear.frag` (`num_samples` in `[1, 16]`) and `MotionBlur.frag` (even `num_samples` in `[2, 16]`) apply directional blur with optional gradient mask.

The raw GL packet runs the complete bodies with six 8x8 RGBA32F planes plus a 256x256 `acr3_lut` plane, one UV varying and 144 profiles. Literal texel/alpha copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 144 profiles, 36,864 RGBA comparisons, 6,656 copied-channel bit checks, 5,888 copied-alpha bit checks, 9,216 validity checks, max error 8.225440979003906e-06 each backend.

CMake 52,967+1,852=54,819 bytes SHA256 `7f095e137e35cc09b214feacce96f858a8d6b9a7ca22041b68c61d0291f7c85f`; 12 new public files, 6 new test registrations, 2 new executables, public source count 361. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch129 lensblur bokeh, gamma, light threshold and glow consumers

CURRENT198: registered198 = inherited192 + fresh6 (two new backend-tested components x three backends). Private round-04 passes all 11 jobs (preserved failed round-01..round-03 untouched: `runtime_contract.cpp` test boundary rows fixed for exact binary zero-base `0^2`/`0^0`/`0^-1`, gamma exponent range `[0.75, 1.5]`, `3e38f` overflow trigger without trig ULP amplification, and `uv_rounding` non-FMA sampler lambdas; headers required no algorithm change); fresh public run-01 passes the six-test batch (`ctest --parallel 1`). The 192 inherited tests were not rebuilt, executed or listed.

Eight authenticated raw bodies (11,955B) are ported as supplied-input consumers. `LB_ShowBokeh0.frag` flips Y, rotates by `fRotation`, scales by `fAspectRatio` and recenters UV. `LB_ShowBokeh2.frag` applies lateral chromatic aberration radial/axial channel shifts when `CA_Lateral.r != 0.0` (with zero-length guard on `normalize(xy)`), otherwise passing RGB bit-exactly with alpha `1.0`. `LB_BoxBlur.frag` averages alpha over `[-lb_kernel_size, lb_kernel_size]` (`lb_kernel_size` in `[0, 8]`) while copying center RGB bit-exactly. `LBS_Gamma.frag` applies `pow(color.rgb, gamma_degree.r)` with GLSL `pow` domain guard and highlight ramp boost (`ratio`), outputting alpha `1.0`. `LBS_NormalizeAndGammaInv.frag` unpremultiplies `src_rgb.rgb / src_rgb.a` (`src_rgb.a > 0`) to look up `s_lut_tex` via `floor`/`fract` and `* fLutMaxValue` or falls back to `src_rgb_org.rgb`, preserving `src_rgb_org.a` bit-exactly. `ThresholdRGBGamma.frag` applies quadratic rolloff below `u_threshold` and optional `u_gamma == 1` power. `Glow_OutherGlow.frag` separates `is_new < 0.5` power/luminance/optional-mask/`LevelsMin` extraction from `src_color.rgb * brightness_ratio`. `Glow_ShowRange.frag` implements `RGBtoHCV`/`RGBtoHSL`/`HSLtoRGB` with `HueSaturation` (`adjust.a <= 0.5`) and `HueSaturationWithColorized` (`blend3`), preserving `src_color.a` bit-exactly.

The raw GL packet runs the complete bodies with RGBA32F planes (including positive-alpha, zero-alpha, mixed-alpha, LUT and mask planes), two UV varyings and 136 profiles. Literal texel/alpha copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 136 profiles, 34,816 RGBA comparisons, 14,615 copied-channel bit checks, 6,144 copied-alpha bit checks, 8,704 validity checks, max error 9.5367431640625e-07 each backend.

CMake 51,104+1,863=52,967 bytes SHA256 `fccb4eb73e766e7420b88a3955af6f6385a38033ee3d1f928192bec947587012`; 12 new public files, 6 new test registrations, 2 new executables, public source count 349. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch128 kira basic fisheye and special effect consumers

CURRENT192: registered192 = inherited186 + fresh6 (two new backend-tested components x three backends). Private round-03 passes all 11 jobs (failed round-01 and round-02 preserved untouched: post-warp `inputRatio > 1.0` in `Fisheye.frag` scales `uv1.y *= inputRatio`, GPU FMA contraction in `runtime_contract.cpp` sampler lambdas prevented via `uv_rounding`, and `gl-fix01/dispatch.h` relative header includes fixed); fresh public run-01 passes the six-test batch (`ctest --parallel 1`). The 186 inherited tests were not rebuilt, executed or listed.

Eight authenticated raw bodies (14,413B) are ported as supplied-input consumers. `KIRAAlphaBoxDownsample.frag` weights 2x2 offset taps by `mix(alpha, 1.0, u_src_premult)` and averages RGBA. `Basic.frag` supports both Default direct pass-through (preserving RGBA bit-exactly) and `DEF_CATMULL_ROM` 9-tap separable bicubic sampling. `Fisheye.frag` applies aspect-ratio scaling (`uv1.y /= ratio` pre-warp and `uv1.y *= ratio` post-warp for `ratio > 1`), radial tangent remap (`PI = 3.1415926`), smoothstep `distortion` mix, out-of-bounds `uv1` alpha zeroing when `value * p > 0.0001`, and edge vignette (`aa`). `FisheyeReverse.frag` preserves `srcColor` bit-exactly for `value < 0.001 || dist < 0.0001 || R < 0.0001`, otherwise applying piecewise cubic Hermite warp (`sb = -1.5`). `RowShift.frag` shifts alternating rows `(floor(uv.y * u_height) mod 2)` blended by `u_fade * mask`. `GlitchBlockDisplace.frag` applies mirror-wrapped tile displacement when `s_soft_mask.r * u_degree > 0.001` while preserving `base.a` bit-exactly. `Pixelated.frag` samples quantized `(floor(uv * u_blocksize) + 0.5) / u_blocksize` with non-zero block size guard. `MoveAndBlur.frag` accumulates `num_samples` in `[1, 16]` preserving `totalWeight += 4.0 * sampleWeight` and mixing by `u_alpha`.

The raw GL packet runs the complete bodies with 8x8 RGBA32F planes, one UV varying and 128 profiles across four UV groups. Literal texel copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 128 profiles, 32,768 RGBA comparisons, 4,930 copied-channel bit checks, 1,915 copied-alpha bit checks, 8,192 validity checks, max error 1.4901161193847656e-06 each backend.

CMake 49,220+1,884=51,104 bytes SHA256 `635ddb0da31ed189be5090a03d757eebce7ba20119d0d91777632b8b1abb8a91`; 12 new public files, 6 new test registrations, 2 new executables, public source count 337. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch127 lensblur mask, paintfx, ID photo line and utility consumers

CURRENT186: registered186 = inherited180 + fresh6 (two new backend-tested components x three backends). Private round-02 passes all11 jobs (failed round-01 is preserved untouched: `detail::sample` had passed `s.seal(uv[0/1])` instead of bare Stage-bound `uv[0/1]` variables, causing exponential `Let` duplication on 8-tap `StructureTensor` and hitting the 3 GiB cgroup OOM limit; root-fixed in sibling `*-fix01` dirs to pass `uv[0], uv[1]` matching `uv_remap::detail::Stage::sample`); fresh public run-01 passes the six-test batch (`ctest --parallel 1`). The 180 inherited tests were not rebuilt, executed or listed.

Nine authenticated raw bodies (9,112B) are ported as supplied-input consumers. `LB_BlendWidthDepth.frag` scales `depth_img.r * 255.0`, computes the clamped depth-difference ramp, overrides `alpha` with `alpha_img.r > 0.0` (`index < 0.5`) or `mask_img.r > 0.0` (else), clamps `mix(org, blur, alpha)` to `[0, 1]` and copies `org.a`. `LB_ShowMask.frag` scales `mask.rgb * 2.0` when `type == 4.0`, mixes `rgba.rgb` toward `mask` by `alpha` and copies `rgba.a`. `LB_UpdateRadius.frag` samples `s_radius_tex(vec2(depth, 0.5)).gba`, applies `1.0 - field * dis * dis` (`dis = clamp(0.7071 - distance(uv, 0.5), 0.0, 1.0)`) when `field > 0.0` and preserves `depth` bit-exactly (and `radius` bit-exactly when `field <= 0.0`). `IDPhotoTypesettingLine.frag` returns solid black for `u_mode == 0`, otherwise checks canvas spacing/grid bounds to return `u_spacingColor`, solid white, or `s_texture(v_texcoordSrc)`. `BrushStamp.frag` multiplies `srcColor.rgb * v_colorOut.rgb` and `stamp.a * v_colorOut.a * srcColor.a` (with `s_face_mask.r` when `u_useFaceMask == 1`). `StructureTensor.frag` evaluates the 8-tap Rec.709-luma Sobel `/4` structure tensor `(Ix^2, Ix*Iy*0.5+0.5, Iy^2, 1.0)`. `Color.frag`, `Point.frag` and `MultiLabel.frag` output literal `u_color`, `vec4(u_drawColor, 1.0)` and `vec4(v_color.rgb, 1.0)`.

The raw GL packet runs the complete bodies with six RGBA32F planes (five 8x8 planes plus an 8x1 `radius` LUT plane), three UV varyings, one vec4/vec3 color varying and 112 profiles across four UV groups. Literal texel/uniform/varying copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 112 profiles, 28,672 RGBA comparisons, 14,592 copied-channel bit checks, 5,632 copied-alpha bit checks, 7,168 validity checks, max error 1.1920928955078125e-07 each backend.

CMake 47,289+1,931=49,220 bytes SHA256 `e465eb565728a068567869ed2bbe3734d3164011e38ff611da0d65d2e71348b4`; 13 new public files, 6 new test registrations, 2 new executables, public source count 325. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch126 paint channel, sharpness, light threshold and LBS blend

CURRENT180: registered180 = inherited174 + fresh6 (two new backend-tested components x three backends). Private round-01 passes all11 jobs; fresh public run-02 passes the six-test batch (failed run-01 with `ctest --parallel 3` hitting concurrent CUDA/OpenCL `cuCtxCreate` `CUDA_ERROR_OUT_OF_MEMORY` on the shared 4080 SUPER is preserved untouched; run-02 serializes ctest with `--parallel 1` and zero source changes). The 174 inherited tests were not rebuilt, executed or listed.

Eight authenticated raw bodies (6,861B) are ported as supplied-input consumers. `PaintBase.frag` and `PatchCopy.frag` perform exact RGBA texel copies from `v_texcoordSrc` and `v_texcoord`. `SingleChannel.frag` covers the default path plus both `HasLimitAreaWithAlpha` and `HasLimitAreaWithRed` compile-time macros with `u_reverseLimitArea == 1` inversion, outputting `vec4(u_opacity * mask * alpha, 0.0, 0.0, 1.0)`. `SmoothSingleChannel.frag` computes radial falloff `distance = 0.5 - sqrt((x-0.5)^2 + (y-0.5)^2)` and squared `smoothstep(0.0, u_emergenceRadius * 0.5, distance)` when `emergenceRadius > distance` (valid domain explicitly requires `emergenceRadius > 0.0` when that branch is taken). `LumaToAlpha.frag` (non-`FRAMEBUFFER_FETCH` desktop sampler path) preserves `src.rgb` bit-exactly and computes `dot(src.rgb, vec3(0.2989, 0.5870, 0.1140))` in alpha. `Sharpness.frag` (non-`FRAMEBUFFER_FETCH` desktop sampler path) computes the thresholded deadband `base - blur` high-frequency delta, clamps `src.rgb + u_factor * diff`, mixes by `u_alpha` and copies `src.a`. `Threshold.frag` applies `HardThreshold(value, u_thresholdLow, u_thresholdHigh)` per RGB channel, scales `src.rgb` by `sumThreshold / max(r+g+b, 1e-6)` and copies `src.a`. `LBS_Blend.frag` computes `alpha = clamp((abs(depth - depth_mid) - depth_th) * extend_ratio, 0.0, 1.0)`, mixes `big.rgb` toward `small.rgb` and copies `big.a`.

The raw GL packet runs the complete bodies with four 8x8 RGBA32F planes (`source`, `base`, `blur`, `mask`), two active supplied varyings (`v_texcoordOut`/`v_texcoord` on slot 0, `v_texcoordSrc` on slot 1) and 108 profiles across four UV groups. Literal texel/constant copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 108 profiles, 27,648 RGBA comparisons, 15,616 copied-channel bit checks, 6,400 copied-alpha bit checks, 6,912 validity checks, max error 2.980232238769531e-07 each backend.

CMake 45,445+1,844=47,289 bytes SHA256 `46a79d19192c2ee12a601ef75d1b06a0db296d29b8f3f4b2b9a3d6140072d750`; 12 new public files, 6 new test registrations, 2 new executables, public source count 312 (5 pre-existing post-batch125 Nov 18-19 production Halide edits were preserved untouched and audited in `preservation-before.json`). Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch125 customize watermark, ID photo typesetting, invert color, mask geometry preview and patch preview

CURRENT174: registered174 = inherited168 + fresh6 (two new backend-tested components x three backends). Private round-01 passes all11 jobs; the fresh public six-test batch passes. The 168 inherited tests were not rebuilt, executed or listed.

Five authenticated raw bodies (3,591B) are ported as supplied-input consumers. `CustomizeWaterMark.frag` checks `v_water_texcoord` inside `[0,1]^2`, computes `clamp(water.a, 0.0, 1.0) * (water_alpha / 100.0)` and applies `Premultiply_Blend` over `s_texture(v_texcoord)`. `IDPhotoTypesetting.frag` outputs `s_texture(v_texcoord)` when `v_background < 0.5` and `background_color` otherwise. `InvertColor.frag` outputs `vec4(1.0 - src.rgb, src.a * u_Opacity)`. `MaskGeometryPreview.frag` outputs `vec4(u_previewColor, (1.0 - mask.r) * u_opacity)`. `PatchPreview.frag` returns `s_srcTexture(v_texcoordSrc)` outside `[0,1]^2` on `v_texcoordMask` or `v_texcoordDst`, and blends `src` toward `dst` by `mask.r * u_opacity` inside bounds.

The raw GL packet runs the complete bodies with three 8x8 RGBA32F planes (`source`, `water`, `mask`), supplied varyings and 80 profiles (16 profiles per fragment across four UV groups). Literal texel/uniform copies are checked bit-exactly; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 80 profiles, 20,480 RGBA comparisons, 2,240 copied-channel bit checks, 2,048 copied-alpha bit checks, 5,120 validity checks, max error 1.1920928955078125e-07 each backend.

CMake 43,855+1,590=45,445 bytes SHA256 `3ca8c5fde9a4377a819695ff1d3d5b7906f79ee400b150d9f11a87e6defafe2e`; 9 new public files, 6 new test registrations, 2 new executables, public source count 300. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch124 glow exposure, layer merge, offset blur and overlay

CURRENT168: registered168 = inherited162 + fresh6 (two new backend-tested components x three backends). Private round-01 passes all11 jobs; the fresh public six-test batch passes. The 162 inherited tests were not rebuilt, executed or listed.

Four authenticated raw bodies (2,560B) are ported as supplied-input consumers. `Glow_Exposure.frag` reads `rgb_img(v_texcoordOut).rgb`, scales by `brightness_ratio`, clamps above with `min(color, vec3(1.0))` and writes alpha `1.0`. `Glow_LayerMerge.frag` samples `small_img` and `big_img` at `v_texcoordOut`, computes `1.0 - (1.0 - big.rgb) * (1.0 - small.rgb)` and copies `big.a`. `Glow_OffsetBlur.frag` samples R, G and B at `v_texcoordOut + offset_{r,g,b}` with literal alpha `1.0`. `GlowOverlay.frag` samples `s_texture` and `s_glowtexture` at `v_texcoord`, multiplies `glow.rgb * u_glowColor`, evaluates `clamp(src.rgb + glow - src.rgb * glow, 0.0, 1.0)` and copies `src.a`.

The raw GL packet runs the complete bodies with two 8x8 RGBA32F planes (`source`, `glow`), supplied `v_texcoord`/`v_texcoordOut` varyings and 72 profiles (20 exposure, 16 layer-merge, 16 offset-blur, 20 glow-overlay over four UV groups). Literal texel copies and constant alpha `1.0` are checked bit-exactly; computed RGB channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 72 profiles, 18,432 RGBA comparisons, 7,680 copied-channel bit checks, 4,608 copied-alpha bit checks, 4,608 validity checks, max error 5.960464477539063e-08 each backend.

CMake 42,446+1,409=43,855 bytes SHA256 `c820e0ca861317bd2ed0b1705414d45fa11bd3727295af23438ab63e24c2b85c`; 8 new public files, 6 new test registrations, 2 new executables, public source count 291. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch123 dispersion, RGB dispersion and fade

CURRENT162: registered162 = inherited156 + fresh6 (two new backend-tested components x three backends). Private round-02 passes all11 jobs; the fresh public six-test batch passes. The 156 inherited tests were not rebuilt, executed or listed.

Three authenticated raw bodies (2,054B) are ported as supplied-input consumers. `ColorDispersion.frag` samples `source(uv+offset).r`, `source(uv).g`, `source(uv-offset).b` and `source(uv).a` in source order with no clamp or wrap added. `ColorDispersionRGB.frag` samples each channel at its own supplied `u_offsetR/G/B` and the centre alpha, again in source order. `Fade.frag` evaluates `curve=(-0.87*x+1.515)*x*x+0.24` and `mix(x,curve,u_fade)` per RGB channel with the source alpha copied unclamped; `u_fade` outside the source comment's 0..1 range is a declared rejected domain, never extrapolated.

The raw GL packet runs the complete bodies with one provided `v_texcoord` varying, one 8x8 RGBA32F source plane and 60 profiles (24 dispersion, 16 RGB-dispersion, 20 fade over four UV groups). Channels that are literal texel copies at the fragment's own computed coordinates are checked bit-exactly against the actually uploaded texture; Fade RGB is computed and compared to the real GL frame with the unchanged absolute 5e-5 bound.

Root repairs during this batch: the first public configure used an include path that only works with a generator `-I` (`graph/uv_remap.h`); the public header now uses the house `uv_remap.h` include-only transform, with no expression or math change. Public builds before this were retained as failed attempts. No tolerance, sample, constant or source byte was changed.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 60 profiles, 15,360 RGBA comparisons, 11,520 copied-channel bit checks, 3,840 copied-alpha bit checks, 3,840 validity checks, max error 5.960464477539063e-08 each backend.

CMake 41,107+1,339=42,446 bytes SHA256 `55b206a389f69f68d6e2d5e54db7b24ff9e7a3d79246f6b1303391409823c8b3`; 7 new public files, 6 new test registrations, 2 new executables, public source count 283. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch122 frame colorize and dominant color

CURRENT156: registered156 = inherited150 + fresh6 (two new backend-tested components x three backends). Private round-02 passes all11 jobs; the fresh public six-test batch passes. The 150 inherited tests were not rebuilt, executed or listed.

Two authenticated raw bodies (4,846B) are ported as supplied-input consumers. `FrameColorize.frag` keeps its order exactly: dominant 1x1 fetch first, frame UV `(v-offset)/scale` with `step` in/out mask, source UV `(v-0.5-offset)/max(scale,1e-3)+0.5` with mask and `src.rgb*=mask`, the source rgb2hsv form (K vec4, two mixes, `d/(q.x+1e-10)`), diagonal hue `fract(h+(t-0.5)*range)`, `sat=max(hsv.y,0.35)*scale` clamped, `hsv2rgb` with `fract(x+K)*6-3` and clamp, `a=clamp(frame.a*opacity,0,1)`, `mix(src,tinted,a)*frame_mask`, and the final `texture2D(s_texture,v_texcoordOut).a` copy. `FrameDominantColor.frag` keeps its 24x24 uniform grid, `(i+0.5)/24`/`(j+0.5)/24` UVs, `sat=(maxc-minc)/max(maxc,1e-3)`, `lumw=clamp(1-2*|maxc-0.5|,0,1)`, `w=(sat*1.5+0.05)*(lumw*0.5+0.5)`, `acc/total` with a `1e-4` denominator floor and alpha 1.

Root repairs during this batch: the GL harness initially bound every sampler uniform to texture unit 0, and the first dominant transcription expanded 576 nodes so CPU JIT exceeded both the 120s and 600s bounded limits. Each sampler now owns its own unit, and the dominant reduction is a serial 24x24 RDom in the original j/i order with the same operations; no source formula, constant, tolerance or sample count changed. Failed run-01 evidence (GL capture/compare harness fixes, public run-01 argv mismatch) is retained.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 51 profiles, 13,056 RGBA comparisons, 3,264 copied-alpha bit checks, 3,264 validity checks, max error 6.556510925292969e-07 each backend. Copied bits are only the source-alpha copy and the dominant literal alpha 1; computed channels are compared against the real GL frame with the unchanged absolute 5e-5 bound.

CMake 39,847+1,260=41,107 bytes SHA256 `9503166d5c069990f60c57c5bc409dc475900da1c4fa4ce831d97393600a7a5f`; 6 new public files, 6 new test registrations, 2 new executables, public source count 276. Production, full original beauty and actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch120 paint brush, liquify and blend consumers

CURRENT150: registered150 = inherited144 + newly registered6; fresh_public_tests9 = 3 replaced RunWarp contracts + 6 newly registered Blend/Mask contracts. Private round09 passes all14 jobs; public fresh nine-test batch passes. Replaced public RunWarp header/test and LiquifyRunWarp.frag are counted as replacements, not new registrations.

One authenticated 23,766-byte source set covers Paint LiquifyRunWarp nine modes, BlendEffect ten mask types/eight modes/default, CloneStamp five modes/no invented default, Symmetric mirrored Dst2 plus 5x5 smoothOutside, and MaskBlendToEffect ten modes/default. Source quirks retained: Paint discards outside, uses freeze.R*direction, previous.XY/mag+UV with mag always dividing, Reconstruct/Smooth early writes and final result*mag-uv*mag; BlendEffect has its own SoftLight and Dodge max(1-src,.001); Clone outputs premultiplied result mixed with dst by mask; MaskBlend uses premultiplied softlight division by original alpha and exact BgReplace mask==0/effectA==0 branches. Missing default is rejected, never invented.

Root repairs after first failures: Mask BgReplace leaf lets sealed and degree kept branch-local (SkyBg mask<1 does not read degree); Blend fallback discarded changed from Int32 to scalar Bool; CPU RunWarp uses C99 powf/cosf/sinf to match the independent oracle while GPU keeps native Halide intrinsics; Blend source #if priority is Normal first; GL profiles use finite edge0 substitutes, alpha-nonzero SoftLight fixtures and an inside Symmetric 180 group. The original failed rounds/seals remain.

Physical GL RTX5090 driver615.71.09 is guarded before any draw; CUDA uses physical4080SUPER1/logical0 and OpenCL full-enumeration1/CLDoubles/NVIDIA CUDA. Each tree is 3GiB/zero swap. Across CPU/CUDA/OpenCL: 242 profiles, 58,680 RGBA comparisons, 24,067 copied-channel bit checks, 12,903 copied-alpha bit checks, 15,488 validity checks, max errors 6.67572021484375e-6 / 4.76837158203125e-6 / 1.52587890625e-5. No source/oracle/fixture math or tolerance was weakened; full original program and photo positions remain false.

CMake 38,188+1,659=39,847 bytes SHA256 `ab13d3c4e3dfadf04b1339cebef074c507c51d43d7d8e9f652c6a656702e2d09`; 8 new public files, 3 replacements, 6 new test registrations, 9 fresh tests, 2 new executables. Public source count is 270. Production/full beauty/actual photo positions remain false; project open-source/self-trained models and pre-ORT guards stay intact; all prior STOP recoveries stay STOP.

## Whole batch119 brush and channel consumers

CURRENT144: registered144 = inherited135 + fresh9; private14/public9 PASS,3 new executables. Inherited tests were not rebuilt/run/listed. Registration follows acceptance (117/118 before116/119), not numeric order or feature count.

Trace retains computed RGBA alpha MAX(bgA, weighted mask), with background premultiplication only on its source leg; Shadow A copies source background. MaskBlend keeps seven modes/default and the computed A=1+(OUT.x×1e-6). CheckMaxChannel clamps only R; its nonnegative uMaxCheck is a documented finite subset. Selected inverted GLSL clamp bounds are rejected. Smart kind0/1/2 combines provided masks without AI inference. Water alpha keeps source left association and independent MaskUV. Diff keeps source LIQUIFY/merge/plain RG/BA math, not generic RGB difference. ChannelTransfer reuses pure array routing for all source/destination bitsets and priority, adding metadata only; NaN payload coverage is a supplied array profile, not a native GL NaN claim.

All197 complete raw shader profiles compile and draw. Finite supplied inputs and actual selected flags bound the claim; no universal F32 or original native binding is certified. Trace CLR computes alpha, ChannelWater copies RGB and DifLiquify copies RG; BA0/alpha1 are constants only where the original source says so.

Authenticated8 raw source bodies/11284 bytes; 197 raw GL profiles pass. Per CPU/CUDA/OpenCL backend: 50432 RGBA, 22751 copy/constant bits, 5376 copied-alpha bits, 12608 validity checks. Backend max errors: cpu=4.76837158203125e-07; cuda=4.76837158203125e-07; opencl=4.76837158203125e-07; fixed bound5e-5.

Provided finite component UV/RGBA/masks/maps/scalars and caller sampling only; original linked-program hidden input bits, Windows binding, upstream producers and actual photo positions remain unqualified. Full beauty/production/photos remain false; existing project models, pre-ORT guards, STOP recoveries and UI29/AOT33/ABI16296/398 stay unchanged.

[Batch report](../../newnewbuild/evidence/next-original-beauty/batch-119-brush-mask-consumers/REPORT.md) · [Private receipt](../../newnewbuild/evidence/next-original-beauty/batch-119-brush-mask-consumers/round-02/REPORT.json) · [Public receipt](../../newnewbuild/evidence/next-original-beauty/batch-119-brush-mask-consumers/public-qualification/run-01/REPORT.json)

## Whole batch116 body consumers and measured interface

HISTORICAL135: registered135 = inherited129 + fresh6; private11/public6 PASS,2 new executables. Inherited tests were not rebuilt/run/listed. Registration follows acceptance (117/118 before116/119), not numeric order or feature count.

Four body UV formulas retain source order: EnhanceBreast protection-mask OFF is literal1 with aspect divide/multiply; BodyLiquid sums original UV while SelfRefresh uses the current sequence; Multiple keeps signed degree X/Y, mask and zoom order. Protection retains its three distinct full-alpha contracts, direct copies, map BA and Cat weighted A. DegreeMask/RefineShift are pure literal packing metadata, with zero added headers or targets. No point labels or anatomy are produced.

The GL reference is a finite measured component-input fixture (DERIVED_INTERFACE_INPUT_OBSERVATION_FINITE_CONTROLLEDGPU7VARYING_FIXTURE). Seven actual varying floats are UV0.xy/UV2.xy/RGB3; UV1.xy is uniform-only. Independent probe inputs were archived before algorithm capture: 12×64×9, 161280 post-vertex bit checks retain negative zero; diagnostic fragment encoding observes480 negative-zero to positive-zero transitions, others unchanged. Sixteen uniform/NEAREST/FBO controls retain zero/subnormal bits. The diagnostic uses a different link: original linked-program hidden input bits remain UNPROVEN. Candidate and independent HOST expectations consume observed inputs in all144 mapped groups; original uploaded UV/RGB bytes retain negative zero. All144 uncorrected original bodies draw and fresh raw frames replay byte-exactly against sealed round01. There is no zero normalization, ignored sign, weaker bit check, tolerance or sampling change. The calibration qualifies both measured input boundaries, not universal rasterization or a full original program.

Authenticated6 raw source bodies/16111 bytes; 144 raw GL profiles pass. Per CPU/CUDA/OpenCL backend: 36864 RGBA, 19456 copy/constant bits, 6528 source-alpha bits, 9216 validity checks. Backend max errors: cpu=9.5367431640625e-07; cuda=9.5367431640625e-07; opencl=1.0728836059570312e-06; fixed bound5e-5.

Provided finite component UV/RGBA/masks/maps/scalars and caller sampling only; original linked-program hidden input bits, Windows binding, upstream producers and actual photo positions remain unqualified. Full beauty/production/photos remain false; existing project models, pre-ORT guards, STOP recoveries and UI29/AOT33/ABI16296/398 stay unchanged.

[Batch report](../../newnewbuild/evidence/next-original-beauty/batch-116-body-shift-consumers/REPORT.md) · [Private receipt](../../newnewbuild/evidence/next-original-beauty/batch-116-body-shift-consumers/round-02/REPORT.json) · [Public receipt](../../newnewbuild/evidence/next-original-beauty/batch-116-body-shift-consumers/public-qualification/run-01/REPORT.json)

## Whole batch118 bright eye sampled consumers

HISTORICAL129 — task118_standalone_registration_snapshot; current144 and historical135 are documented above.

Registered129 = inherited123 + fresh6; private11 and public6 actual PASS. Only2 new executables were built; inherited tests were not rebuilt, run or listed. This is a registration count, not a fresh129 matrix or feature count.

Normal adds the missing complete gray-curve, eye-R-weighted sharpness, full extra-selector weights and HSV paths, retaining epsilon1e-10 and GLSL mod. Both Pupil helpers reuse existing exact algebra and adapt complete sampled branches/Stage validity and colored curves; no new Pupil algorithm or extra sharpening feature is counted. Activation uses EyeR while the final Pupil blend uses EyeG. The shared eight-neighbor sharpen adaptation adds the four literal cardinal zero operations and preserves their source zero bits. Selected saturation-atlas input requires RGB in[0,1]; disabled saturation has no atlas-range condition.

Before QA, three P2 coverage gaps closed with16 selectors, asymmetric one-hot masks, unused-field poison, preclamp overflow, adjacent-zero and source-zero probes. The initial launcher asserted14 rather than11 after source-only execution: four sealed files remain, with no pixel execution. A new driver AST-checks11 unique jobs and the entire11-job round passed. Qt preflight renamed local slots to coordinates only; the166 source fixtures stayed unchanged.

Authenticated5 unchanged full source bodies total28744 raw bytes. GL records166 statuses: 166 numeric passes and0 expected raw rejections. Per CPU/CUDA/OpenCL backend: 42496 RGBA checks, 30484 copy/constant bits, 10624 source-alpha bits and10624 validity checks. Maximum absolute error1.6763806343078613e-06; fixed bound5e-5.

Provided finite UV/RGBA/masks/maps/curves/scalars and caller sampling only; original program binding, Windows state, upstream producers and actual photo positions UNKNOWN. Production, full original beauty and actual photo qualification remain false. UI29/AOT33/ABI16296/398 classifications remain unchanged. Models remain the project's existing open-source/self-trained models; original194/pose, SkinUnify/SkinDB, parsing and HairGloss remain STOP.

[Batch report](../../newnewbuild/evidence/next-original-beauty/batch-118-bright-eye-consumers/REPORT.md) · [Private receipt](../../newnewbuild/evidence/next-original-beauty/batch-118-bright-eye-consumers/round-02/REPORT.json) · [Public receipt](../../newnewbuild/evidence/next-original-beauty/batch-118-bright-eye-consumers/public-qualification/run-01/REPORT.json)

## Whole batch117 fill and brush consumers

Registered123 = inherited114 + fresh9; private14 and public9 actual PASS. Only3 new executables were built; inherited tests were not rebuilt, run or listed. This is a registration count, not a fresh123 matrix or feature count.

BackFill mixes RGB with source alpha and copies backup alpha; CutOut preserves source mask/channel and alpha rules. Lens and Liquify retain source guards, tap order, edge/map branches and caller-provided fields. Seven-mode RunWarp consumes provided brush/field inputs, without certifying original body semantics or producers. MaskEmergence reuses batch110 LayerMaskBlur exactly plus the source radius<1 return: the F32 loop cap101 retains99 pairs, and radius100 retains100.

The first whole round collected all14 jobs and retained2784 failed files. Only Sampling's62 groups failed at freeVar before Realize; the helper now receives the caller Var at two calls. Math, oracle and fixture data are unchanged. The second entire14-job round passed. Copy claims cover actual input texels and literal constants; skip/bypass and signed-zero cases retain their source-specific scope, without universal interpolation or floating-point equivalence.

Authenticated6 unchanged full source bodies total14608 raw bytes. GL records203 statuses: 198 numeric passes and5 expected raw rejections. Per CPU/CUDA/OpenCL backend: 50688 RGBA checks, 35794 copy/constant bits, 7239 source-alpha bits and12672 validity checks. Maximum absolute error3.814697265625e-06; fixed bound5e-5.

Provided finite UV/RGBA/masks/maps/curves/scalars and caller sampling only; original program binding, Windows state, upstream producers and actual photo positions UNKNOWN. Production, full original beauty and actual photo qualification remain false. UI29/AOT33/ABI16296/398 classifications remain unchanged. Models remain the project's existing open-source/self-trained models; original194/pose, SkinUnify/SkinDB, parsing and HairGloss remain STOP.

[Batch report](../../newnewbuild/evidence/next-original-beauty/batch-117-fill-liquid-consumers/REPORT.md) · [Private receipt](../../newnewbuild/evidence/next-original-beauty/batch-117-fill-liquid-consumers/round-02/REPORT.json) · [Public receipt](../../newnewbuild/evidence/next-original-beauty/batch-117-fill-liquid-consumers/public-qualification/run-01/REPORT.json)

Batch116 round01 whole11 remains FAIL; packed/reuse worst25 diagnostics and independent pure-pack signed-zero checks pass on all3 backends. The finite measured post-raster input reference is compiled and static-reviewed, while full144 raw replay and whole11 reacceptance are pending. Diagnostic linkage limits original hidden-input claims; no zero normalization or weakened bit checks is used. Batch113 MLS retains8 XY frontiers each (max0.00021338); batch115 tiny contrast exp/reciprocal span retains a frontier. Batch112 powgamma1 and batch106 fractsin remain UNQUALIFIED with zero promotion.

## Whole batch111 Gaussian and neighborhood consumers

**PASS_TWELVE_COMPLETE_SUPPLIED_GAUSS_NEIGHBORHOOD_SOURCE_CONSUMERS_SERIAL_LOOP_PRIVATE11_PUBLIC6。HISTORICAL114（task111_standalone_registration_snapshot；当前129见上方batch118）＝108（完整保存为task114历史快照）＋Gauss3＋neighborhood3。整批round03原11项全部PASS，随后只构建两个新目标、单次6项公共CTest PASS，旧108未重建／运行／列举。** 这是12条完整供参fragment消费数学；完整美颜、生产和真实照片位置仍未完成。权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-111-neighborhood/REPORT.md)／[REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-111-neighborhood/REPORT.json)。

| Header | 完整原fragment | 源规则 |
| --- | ---: | --- |
| `gauss_consumers.h` | 6 | 固定mask核、双边1D、masked双边、sample/sigma/曝光高斯、SimpleGauss、1DGaussBlur |
| `neighborhood.h` | 6 | Mean、2×2 Box、3×3 Median原比较网络、Dilate、Erode、16通道选择Stacked Erode |

逐源保留tap／权重／累计／阈值与通道。Mean从0按行累计后乘供参倒数；Box从首样本累计，RGBA均乘.25；Median保持原交换网络和ties，Dilate／Erode以0／1起始，StackedErode将源mask最小值写入四通道。alpha按各源分别处理：SimpleGauss、Median、Dilate、Erode复制源alpha；其余相应加权或计算，GaussStep曝光作用于全部RGBA。

**两次完整失败均保留。** round01／02各11项全部收齐，只有Gauss OpenCL与GL CUDA在100-tap展开图被终止，两轮各954文件封存。第一次共用Let输出packing减小重复图，但第二轮仍失败。最终把原`i=1..100`改为同顺序Halide串行RDom：每像素严格负tap再正tap，RGBA逐项乘后相加、norm随后累计，不重排／不原子化。trace cell0为中心，199／200为第100负／正tap，实际201单元保留UV、RGBA、weight、valid。GPU初始化和update都在GuardWithIf设备循环内；F32舍入、exp／sqrt及源边界公式不变。

独立复核78d05另发现tuple lowering先写RGBA、再计算valid会重读新sum。`a=2^126`的三个源项仍有限，但错误validity检查多加第四项溢出。改为内部`[valid,R,G,B,A,norm]`，先计算有效性；新增8行实际反例三后端PASS，并保留七种半径的全部实际trace读回。此前17组Gauss／34组GL诊断保留为该修正前历史；完整round03再次覆盖所有原任务。

Gauss每后端执行全部27个默认调用，包括N8／4129、fractional／exposure、99.5／101的真实100-tap与负例；63输入列、RGBA及valid仍组成68个full-cap输出，其他fixture的callback导出不删。Median覆盖3^9＝19683种ternary模式；Neighborhood组行数分别24774／4129／23812／4129／4129／66064，Stacked含16×4129。所有computed数值用固定绝对5e-5；复制位对照独立导出的实际同后端输入。

原12完整body在141个raw GL profiles全部编译、draw，无别名／派生修复／编译拒绝。每CPU／CUDA／OpenCL直接比较36096 RGBA、3008 copied-channel bits、2240 source-alpha bits及9024 valid／discard检查。最大差CPU／CUDA为4.76837158203125e-7、OpenCL为5.960464477539062e-7。参考draw前检查5090／615.71.09；Halide CUDA为4080SUPER physical1经CV1/logical0，OpenCL full enumeration1／CLDoubles。各树3GiB／零swap，最终最大waited-child RSS481256KiB（约470MiB，非aggregate峰值）。

一次接入16新路径：2算法headers、2 tests、一个仅测试用`packed_outputs.h`、11原assets；既有SimpleGauss asset逐字节复用不重写，不新增多余算法／目标。CMake保留29109B前缀＋2226B＝31335B，SHA `ed7ebbbdc9ec68debd30bbbeeacbae3fe42ce8b0823380dffa36b6abb6443599`，仅追加11行新资产Git属性。114批的108阶段3058文件封存、所有更早快照／protected release／模型代码保持历史；只用项目现有开源／自训练模型，ORT前filename／size／SHA gate不变。

batch106 shadow、batch112 gamma1、旧Sharpness／reciprocal仍未资格；batch113在保留全部2540首轮文件后整批复验，MLS原GL算术前沿未改判。供参UV、texture、coefficients和mask不证明原宿主绑定或照片位置。无新增UI29／AOT33／ABI16296／.pmpv2／release／398分类，完整原美颜false。

## Whole batch114 HLFreq and moisturizing consumers

**PASS_SIX_COMPLETE_SUPPLIED_HLFREQ_MOISTURIZING_SOURCE_CONSUMERS_PRIVATE11_PUBLIC6。历史108（精确task114快照；当前114见上节）＝102（batch109/110精确公共基线）＋HLFreq consumers3＋moisturizing consumers3；整轮11项round01 PASS，只新建2个executable且单次fresh public 6项CTest PASS，旧102未重建/运行/列举。这是6条供参完整非fetch source consumer路径，不是fresh108矩阵或6个完整美颜功能。**权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-114-retouch-consumers/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-114-retouch-consumers/REPORT.json)。

| Header | 原fragment | 范围 |
| --- | ---: | --- |
| `hlfreq_consumers.h` | 2 | RetouchHLFreqProcessSimple / RetouchHLFreqProcessWithRoi |
| `moisturizing_consumers.h` | 4 | RetouchMoisturizingProcess / WithMask / WithTwoMask / WeightData |

HLFreq源先替换RED LUT，随后G/B都在**更新后的red**采样并各取不同返回通道；plain外层`SkinR>.001`，ROI外层`FaceR>.001`，spotless按`FaceG`混合，最终按`SkinR×FaceR`混合。nested acne/near-black分支、`7.07`方差权重再平方min1、degree0仍执行diff clamp、以及left-assoc mean/wf/alpha/clamp均按源保留；既有CPU byte split/apply属于不同pipeline，未改名冒充该源。

Moisturizing保留三条process完整采样路径、YUV literal `mat3`列序与原GLSL `mix=a*(1-t)+b*t`结合顺序；旧partial helper用Halide `lerp`并非该stage，因此不重写旧路径。weight为`R*degree*mask*extra`左结合、两个water mask共用同一UV、覆盖16个selector，这三条process逐bit复制source alpha。`WeightData`按`srcB/srcR`读skin map，只有`skin>0`时同时使用source A和blur A的亮度数据，`clamp(srcA+2*(1-blurA)-1)`后与srcA平均；输出`R=skin,B=0,A=1`，G在该分支为`1-hardlight`、否则为0。供参texture/LUT不是原资产绑定；既有public moisturizing/hlfreq CPU core字节不变，只有一个Halide engine。

HLFreq每后端2 profiles（N8/N4129）＋18000 scalar Stage RNE；N4129 validity收据为simple有效3881/无效248、ROI有效3879/无效250，是正确负向invalidity，不是failed test。Moisturizing每后端41/41 type guards、279 calls＝274个N8 group＋5个声明的N4129 core group；全部256 pair在N8覆盖，**没有**声称256对随机N4129。copy/rounding输入从真实同后端input独立导出，不是CPU callback。

Reference GL以6份完整原body执行**330 raw draws**、0 compile reject、draw前RTX5090/driver615.71.09 guard。每后端直接比较**84480 RGBA**、**55483 copy/constant bits**、**20864 source-alpha bits**、另计**256 WeightData A1 bits**、**21120 validity**、**21120 discard**（实际无Discard）。三后端max均**1.7881393432617188e-7**，低于未放宽5e-5。Halide CUDA用physical4080SUPER1/CV1/logical0/target virtual cap86；OpenCL full enum1/CLDoubles/NVIDIA CUDA platform。各tree3GiB/零Swap，final最大waited-child RSS453976KiB≈443MiB（非aggregate）。

10个路径一起promote：2 headers＋2 include-only tests＋6 byte-identical assets。CMake原27374B＋1735B＝**29109B/SHA `e7b20686224770487084c81e4f535e84393a740c6a0ffb911133431c80e5eff0`**；6行Git属性保留原CRLF。旧HEAD28路径/SHA、旧102 counts与所有旧快照不变；无UI29/AOT33/ABI16296/.pmpv2/release/398 ledger改动。模型只用项目既有open/selftrained；`pm_session`在ORT前filename/size/SHA校验未改，model-policy14 graphs与67/3历史未重跑，旧model report不刷新，不声称rerun models。

**其他失败前沿仍不判PASS：**batch106 shadow `fract(sin(...))`整批3轮FAIL、0 promote，保持未治愈；batch112整批2轮FAIL，proof显示GL runtime `pow` gamma1把约.2放大2ULP，CPU/CUDA6 pixels/18 RGB max1失败而OpenCL272通过、9个component backend全PASS，但0 promote，3207份seal SHA `4af8649d...`仍**UNQUALIFIED**、不是全算法完成；当时batch111仍待whole验收；其后原11项／公共6已通过，最新收据见上节；batch113 whole14已FAIL于sampling validity probes/MLS CUDA row16+3 GL MLS residual profiles，2540 files sealed无promotion，正在root fix。详见[batch112 REPORT](../../newnewbuild/evidence/next-original-beauty/batch-112-teeth-mask-pyramid/REPORT.md)；这些private packet未触碰。

**不能让渡的边界：**没有真实照片anatomy proof，pixels changed/reset不等于位置；original source/asset绑定、framebuffer fetch、native window、model与producer/ROI/production仍未知。完整原美颜false。

## Whole batch110 mask consumers and sticker reuse

**PASS_EIGHT_NEW_MASK_CONSUMERS_AND_EXACT_STICKER_REUSE_PRIVATE11_PUBLIC3_WITH_PROVIDED_OPERATOR_SCOPE。历史HISTORICAL 102（精确task110快照）＝99（batch109精确task109快照）＋mask_consumers3；当时整轮11项round03 PASS，只新建1个executable且单次fresh public 3项CTest PASS，旧99未重建/运行/列举。最新CURRENT 114见 [Whole batch111 Gaussian and neighborhood consumers](#whole-batch111-gaussian-and-neighborhood-consumers)。这是8条新mask consumer函数＋3条Sticker SOURCE精确复用，不是8个完整美颜功能、fresh102矩阵或新Sticker实现。**权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-110-sticker-mask/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-110-sticker-mask/REPORT.json)。

`mask_consumers.h`覆盖copy_with_mask、layer_mask_blur、mask_min_alpha、expand_shrink9、mask_opacity、mask_threshold、human_mask_restore、iris_red_mask；所有color/mask/material/UV均为供参，source order/channel/clamp/alpha保持，min_alpha返回host必须检查的Boolean discard。**原`LIMIT`宏body不在认证plaintext中，operator binding UNKNOWN**；只有4个显式caller min/max上下文，`MaskExpandShink9`从`LIMIT(center.r,0)`开始，FIRST alpha与early return都用该staged值，不臆造原binding。`LayerMaskMinAlpha`的Let随Bool discard sealed；Iris采用declared algebraic `t*t*(3-2*t)`，reversed smoothstep在GLSL未定义，仅formula extension/observed driver。

3条Sticker源不新增header/wrapper/public target/test：逐行复用不可变[batch106 overlay-fix01](../../newnewbuild/evidence/next-original-beauty/batch-106-color-compositing/overlay-fix01/overlay_blend.h)（10387B/SHA `4333a451135a6ee979df3ed3a8f1820e6eb15fb76dacd1c7a5344c17365bff71`）的`apply_image_sampled`，源内缺失的`REFINE_MATERIAL_COLOR`/`FILPMASK` pin false，`u_mix_color.a`→`u_alpha`只作argument映射，无blend重写/count trick。238 variants、4096+64行、3,960,320比较、510,272 exact bits、495,040 exact alpha、113拒绝，cross-entry max0/2.384185791015625e-7/0（CPU/CUDA/OpenCL）。batch106仍whole3轮FAIL（shadow `fract(sin(...))`）、public0、不治愈/不改判。

**不能声称unmodified GL全通过。** 11份原body保持原字节；3条`LINEAR_BURN`使用未定义vector `BlendSubstract`、1条`LIMIT`无operator，共**4条raw compiler error保留**。GL矩阵**167 profiles=163 numeric draws+4 raw reject**；每后端直接比较**41,600 RGBA**、**21,782 copied channel bits**、**6,572 source-alpha bits**、**10,432 validity**、**256 discard**，max **1.1920928955078125e-7**（<5e-5，未放宽）。draw前guard RTX5090/615.71.09；Halide CUDA physical4080SUPER1 via CV1/logical0，OpenCL full enum1/CLDoubles。

round01/round02整批FAIL分别保留**702/25**份文件：round02仅GL binary SHA receipt仍用旧`gl`/`reference` key而actual为新`gl-fix01`/`reference`，gl-fix02动态key修复无numeric变化，round03全部11项PASS。每tree3GiB/零Swap，final最大waited-child RSS516612KiB≈504MiB（非aggregate）。CMake在原25380B prefix后append1994B＝**27374B/SHA `69b593a2456be8bbdb58645296bc3d397c540a559a0b6c43f6cba565f5435892`**；11行Git属性保留CRLF。旧99及旧counts/SHA/快照不变；无UI29/AOT33/ABI16296/.pmpv2/release/398 ledger改动；完整美颜、真实照片、producer/ROI与未知LIMIT绑定仍未完成。

## Whole batch109 UV and matrix consumers

**历史99（精确task109快照；最新CURRENT 114见 [Whole batch111 Gaussian and neighborhood consumers](#whole-batch111-gaussian-and-neighborhood-consumers)）。PASS_SIXTEEN_SUPPLIED_UV_MATRIX_CONSUMER_PATHS_PRIVATE17_PUBLIC12_WITHOUT_UPSTREAM_PRODUCER_CLAIMS。当时99＝87（batch108精确task108快照）＋affine3＋fields3＋remap3＋stretch3；整轮17项round02 PASS，只新建4个executable且单次fresh public 12项CTest PASS，旧87未重建/运行/列举。这是16条供参UV/matrix/map consumer fragment路径，不是16个完整美颜功能或fresh99矩阵。**权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-109-uv-consumers/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-109-uv-consumers/REPORT.json)。

| Header | 原fragment | 范围 |
| --- | ---: | --- |
| `uv_affine.h` | 4 | Warp/WarpAffine/WarpAffineIncremental/PerspectiveTransform |
| `uv_fields.h` | 5 | UVDeltaMap/UVMapWarp/Normal/V2/V2FuseEye offset |
| `uv_remap.h` | 5 | Normal/V2Warp/FaceWarp3D/ReshapeNormal/AdjClampEdge |
| `uv_stretch.h` | 2 | GlobalStretch/AIBodyReshape |

`uv_affine.h`保留GLSL `m*v`、供参mat、clear/fb/sample与Perspective原`|w|<1e-6` discard的keep flag；`uv_fields.h`保留delta map/warp与三个fuse offset的`.25` decode/ROI UV；`uv_remap.h`保留Direct/CatmullRom、RG/BA、None/Low/High及5个named remap；`uv_stretch.h`保留GlobalStretch piecewise GetFactor/GetOffset分母/clamp顺序/ref与AIBodyReshape。全部矩阵/map/UV/texture/clear/scalar供参，无pose/194/template/NN/ROI/geometry producer。共享`uv_rounding.h`不是第3个test注册而被4组件复用；`f32()`用`Call::Extern`（NVVM `d2f.rn`/`convert_float_rte`）阻止uniform device-only RNE conversion被hoist到HOST；public `eye_whiten.h`不变。

round01整批FAIL保留**387**文件；根因是uniform device conversion被hoist到HOST，改为Extern后全部**4129**诊断行CPU/CUDA/OpenCL bit-exact。pre-QA另修：GlobalStretch每piecewise branch独立validity且mask0跳过offset域；Perspective保留`co=mix(clearColor,vec4(1,0,0,1),alpha)*0`并加全部4通道后替换XY；Remap selected intermediate validity+sampler Let sealed。未改shader/profile/fixture。round02 17/17 PASS无skip；每tree3GiB/零Swap，final最大waited-child RSS685056KiB≈669MiB（非aggregate）。

GL 60 profiles/16 full bodies；每后端直接比较**15,360 RGBA**、**8,192 actual input copy bits**、**7,680 host valid/keep**，max **1.9073486328125e-6**（<5e-5）。guard before draw；Halide CUDA physical4080SUPER1 CV1/logical0、OpenCL enum1。Perspective reversed `smoothstep`在GLSL未定义，仅declared algebraic extension/observed driver，不声称原runtime语义。

25公共路径（5 headers含shared rounding、4 tests、16 assets）一起promote；header/test仅include path不同，asset逐byte。CMake原22821B＋2559B＝**25380B/SHA `0fa2b89adab1b9f609e08459bbfacd693183dd22003db95d1381ea7d46cbe962`**；16行Git属性保留CRLF。旧87与旧counts/SHA/快照不变；无UI/AOT/ABI/.pmp/release/ledger改动；完整美颜、真实照片、producer/ROI仍false。

## Whole batch108 LUT and curve functions

**历史批次（HISTORICAL 87，精确task108快照；历史99为精确task109快照，最新CURRENT 114见 [Whole batch111 Gaussian and neighborhood consumers](#whole-batch111-gaussian-and-neighborhood-consumers)）。PASS_EIGHTEEN_SUPPLIED_LUT_CURVE_FUNCTION_PATHS_PRIVATE11_PUBLIC6_WITH_EXPLICIT_LITE_ALIAS_AND_RGB_DECLARATION_REFERENCE_SCOPE。当时87＝81（batch107精确task107快照）＋Atlas3＋curves3；整轮11项final PASS，只新建2个executable且单次fresh public 6项CTest PASS，旧81未重建/运行/列举。这是18条供参LUT/curve函数路径，不是18个完整美颜功能或fresh87矩阵。**权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-108-lut-curves/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-108-lut-curves/REPORT.json)。

新公开header覆盖Atlas四布局×plain/单mask/双mask与Gray/RGB curves×3：原blue缩放63/31/15、tile坐标、floor/ceil、上平面、half-texel、通道与结合顺序、clamp、mask优先级及source alpha复制均按源保留。采样AtlasAPI返回`Result{RGBA color,Expr valid}`，全部finite/中间值/sourceRGB域条件进入Boolean，必须在readback后由host检查；CPU/CUDA/OpenCL都保留校验，又不在OpenCL void kernel内注入host handler。63个nonfinite与6个sourceRGB域负探针保留，type/enum/callback检查不变。

| Header | 源profile | 范围 |
| --- | ---: | --- |
| `lut_atlas.h` | 12 | Normal512/1024×32/256×16/Lite64×(plain/单mask/双mask) |
| `lut_curves.h` | 6 | Gray/RGB×(plain/单mask/双mask) |

**不能声称18条unmodified GL全部编译。** 3个Lite源定义`Lut3DLite`却调用未定义`Lut3D`；原intended callee/runtime注入/实际program选择**UNKNOWN**。60条仍以未修改源编译并保留actual undefined-symbol诊断；另60条仅加声明性`#define Lut3D Lut3DLite`，label `SOURCE_DEFINED_LITE_FUNCTION_WITH_EXPLICIT_CALLER_ALIAS`，只资格source-defined函数数学。原plain `LUT_RGBCurves.frag`在外层`vec4 src_color`后于#else重复声明；5条保留actual declaration-conflict错误，另5条0420–0424用单独hash的reference仅去掉内层`vec4 `，label `FULL_SOURCE_BODY_WITH_DUPLICATE_LOCAL_DECLARATION_REMOVED`，原选择仍UNKNOWN。18份原body保持原字节。final矩阵**425状态＝295原draw＋60 Lite alias draw＋5 derived RGB draw＋65 observed compiler reject**；420旧行deep equal、原360行保留；覆盖为14条valid raw main＋3条source-defined Lite函数＋1条RGB derived main。

round01整批FAIL保留816文件：source、AtlasCPU/OpenCL、curves3 PASS；AtlasCUDA坐标oracle失败、reference因5个意外RGB错误阻塞3项比较。根因是CUDA F32 ceil对正subnormal（fixture blue bits00000001×63=0000003f）返回0而非1；exact F64 promotion before ceil＋既有显式F32 RNE barrier修复，5760 fixtures/oracle/tolerance/69负探针全未改。整轮round02 11/11 PASS无skip；每tree 3GiB/零Swap，final最大waited-child RSS433124KiB≈423MiB（非aggregate）。

Atlas每后端5760 fixtures/1,843,200数值/89,600 validity/69,120坐标/69 host拒绝；Curves每后端4096+32 samples/2,146,560比较/536,640 alpha bits/3,072 no-effect/59 type拒绝。GL在draw前核对RTX5090/driver615.71.09；每后端直接比较92160 RGBA、23040 exact source-alpha bits与23040 validity flags，360帧最大差**2.384185791015625e-7**（<5e-5，未放宽）。Halide CUDA physical4080SUPER1 via CV1/logical0，OpenCL枚举1；合成采样profile，不认证通用硬件过滤或照片。

2 headers＋2 include-adjusted tests＋18份原assets一起promote，public 22路径同时；public tests只改include路径。CMake在原20065B prefix后append2756B＝**22821B/SHA `c3317a24b4445054811d9e249661c4527adaf8d45886cdb8b373c6c68f08a367`**；新增18行Git属性保留CRLF。旧81及旧counts/SHA/快照不变。模型策略不变：只用项目既有开源/自训练模型。batch106仍3轮FAIL、unqualified/public0；旧Sharpness/reciprocal FAIL不变。当时batch109仍在private开发；其后16条供参UV/matrix/map消费者整批及公共验收通过，见上节 [Whole batch109 UV and matrix consumers](#whole-batch109-uv-and-matrix-consumers)，生产边界未升级。无新UI29/AOT33/ABI16296/.pmpv2/release/398 ledger改动；完整美颜、真实照片、producer/ROI、native Windows与未知绑定仍未完成。

## Whole batch107 skin filter algorithms

**PASS_TWENTY_ONE_SUPPLIED_SKIN_SHADER_ALGORITHMS_PRIVATE17_PUBLIC12_WITH_EXPLICIT_HESSIAN_REFERENCE_REPAIR。当前81＝69（batch99–101精确task102快照）＋post3＋smooth3＋foggy3＋texture3（HISTORICAL，精确task107快照；最新CURRENT 114见 [Whole batch111 Gaussian and neighborhood consumers](#whole-batch111-gaussian-and-neighborhood-consumers)）。** 整轮17项final PASS，只新建4个executable，单次fresh public 12项CTest PASS，旧69未重建/运行/列举。这是21条供参fragment数学路径，不是21个美颜功能。权威收据：[REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-107-skin-filters/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-107-skin-filters/REPORT.json)。

4个新header＋4个test＋21份原assets＝29个路径一起promote；原fragment路径按post5/smooth6/foggy6/texture4分列，全部来自用户提供archive的精确plaintext TAR记录，source验证直读range并与公开assets逐byte相等。

| Header | 原fragment路径 | 范围 |
| --- | ---: | --- |
| `skin_postprocess.h` | 5 | brightness/contrast曲线、fill/soft light、两条Spotless composite |
| `skin_smooth.h` | 6 | FacialSmooth box/process/simple/V2、Hessian blur与composite |
| `skin_foggy.h` | 6 | mean、mask→alpha、variance、simple、masked simple、advanced process |
| `skin_texture.h` | 4 | guide及normal/一mask/两mask process |

逐项核对原function/branch/constant/channel/邻域坐标/累加顺序/mask优先级/alpha规则；输入、曲线、kernel、mask、UV均为明确供参，只在finite RNE profile内资格。原GPU driver FMA在strict Hessian gate处显式barrier；`MAX_RGB`嵌套min与Spotless字面零饱和度等源码怪癖按原样保留。

**不能声称21条unmodified GL全部编译。** 原`HessianBlur.frag`在声明GL profile内先声明整数循环`c`、再同作用域声明float `c`，无法编译。192条原reference行保持DEEP相等，3条原Hessian行仍以unmodified编译并保留actual declaration-conflict日志；另3条**additional** derived行仅把8个循环标识符`c→col`（后置float `c`、全部公式/常量/参数/tex输入不变），label为`FULL_SOURCE_BODY_WITH_LOCAL_LOOP_IDENTIFIER_ALPHA_RENAMING`。故final矩阵为**195记录＝189 raw-body draw＋3 derived draw＋3 observed原compiler reject**；Hessian数值参考是derived-source reference，不证明原product选择或编译该raw body，原runtime/Hessian selection仍未知。

CPU/CUDA/OpenCL每后端比较**49,152个RGBA值**，其中**10,624项source-alpha位检查完全一致**；GL direct max分别为**1.1920928955078125e-7 / 8.46455805003643e-7 / 1.7881393432617188e-7**，均低于未放宽的5e-5。GL在draw前检查RTX5090/driver615.71.09；Halide CUDA用physical4080SUPER1 via CV1/logical0，OpenCL用full enumeration1。输入为显式NEAREST/CLAMP/RGBA32F texture/UV/curve/kernel/mask，不是照片anatomy；GPU复制bit对照**独立导出的实际INPUT sample**（非OUTPUT期望值），全部input/output另有独立CPU oracle的5e-5检查，未放宽tolerance或删除sample。Post 4324 fixtures（564 type）、Smooth每group 4160×6、Foggy每profile 4096+256 boundary×6、Texture每API 4096且全部1444 mask pair通过。

round01/02/03整批FAIL分别保留446/1044/1044份文件，final round04全部17项PASS。roots只在REPORT详列：Spotless非法clamp边界用显式`min(max)` fixture extension（非valid域外原版parity）；Hessian `pow`固定平方近似跨strict gate→exact multiply/CUDA trace add；false copy-vs-CPU-sampler-FMA→actual GPU input bits独立数值；texture错误CLI→`--backend`；非法test vector在API前cast→legal F32×4再由entry拒绝；8-pixel tile默认64 shift−56→`GuardWithIf`。全部test tree硬限3GiB/零Swap，final最大记录waited-child 347164KiB≈339MiB（非aggregate peak声称）。

**其他仍未完成（如实）：** batch106 overlay/lip/layer/body数学通过但整批3轮FAIL（shadow `fract(sin(...))`放大.0039噪声），**无public promote**，不得把这14项都算完成；107本批PASS不治愈106 shadow或旧Sharpness/reciprocal FAIL。batch108的18条LUT/curve已整轮round02 PASS并public promote，见上节 [batch108](#whole-batch108-lut-and-curve-functions)。旧69的batch99–101“CURRENT”横幅现为**HISTORICAL 69且为精确task102快照**，81亦为精确task107历史快照，最新CURRENT 108见 [batch114](#whole-batch114-hlfreq-and-moisturizing-consumers)。CMake仅一次append：原16,672B prefix精确保留＋3,393B＝**20,065B/SHA `ff623264a7a892181a9c8862afbf539c0ccf7b9d85c4260da6ffa473594d467e`**；21行Git属性保留shader CRLF字节；原HEAD28路径/SHA与全部旧counts/文档历史不变。模型策略沿用用户要求：只用项目既有开源/自训练模型；共享`pm_session`在ORT前校验filename/size/SHA不变，无新model recovery。无新UI29/AOT33/ABI16296/.pmpv2/release改动，398条ledger分类不变。本批尚未认证实际照片位置、上游producer/ROI/slot mapping、Windows或模型适配，完整美颜生产仍未完成；这些供参算法仍需实际应用adapter与位置/人像隔离/preview/export验收。

## Whole batch99-101 complete supplied color and highlight

**历史批次（HISTORICAL 69，精确task102快照；历史81见上节 [Whole batch107 skin filter algorithms](#whole-batch107-skin-filter-algorithms)，最新CURRENT 108见 [batch114](#whole-batch114-hlfreq-and-moisturizing-consumers)）。PASS_COMPLETE_SUPPLIED_HSL_AND_HIGHLIGHT_ALGORITHMS_BOUNDED_PRIVATE14_PUBLIC6。本历史独立合同注册69＝63 inherited＋完整HSL pipeline三后端3＋highlight mask三后端3，仅在当时有效。** 整轮private14全部PASS、fresh public单次6项CTest PASS；只新建2个executable，旧63不build/run/list。这是3条完整**供参**fragment数学链，不是3个完整美颜功能、fresh69矩阵或生产启用。完整细节见 [父级REPORT.md](../../newnewbuild/evidence/next-original-beauty/batch-99-101/REPORT.md) / [REPORT.json](../../newnewbuild/evidence/next-original-beauty/batch-99-101/REPORT.json)。

新公开 [skin_hsl_pipeline.h](../../src-tauri/pm-halide-worker/halide/generator/graph/skin_hsl_pipeline.h) 补齐既有HMM helper周围的整条供参颜色链：GammaG inverse→GL列主序**行向量×mat3**→RunInv与GammaA→既有hue/max/min→74 bin tuner→逆HMM RGB→RunB→反向行向量矩阵→RGB clamp→GammaR；`Run/RunInv`保留全部6种tone顺序、strict/非strict ties、r≥g==b特殊分支与middle-channel插值。Skin `apply_sampled`保持mask>.001门限、`clamp(src+(converted−src)*alpha)`在mask混合**之前**并逐bit复制source alpha；Palette保留其unclamped mix与optional FP，`palette_mask_weight`实现A/G/B/faceG×.39的有序求和与max(base)，不生成或猜parsing mask。Gamma callback（显式0R/1G/2B/3A）、maps与矩阵均为**提供输入**，不是原native Gamma资产。

新公开 [highlight_mask.h](../../src-tauri/pm-halide-worker/halide/generator/graph/highlight_mask.h) 直接移植完整 **HightLightEnhanceMask.frag**（非8068 LUT效果）：aspect缩x、两条line各自dot/length后独立除以距离、各自clamp0..1再取最大；enable/reverse保留F32>.5判断；.299/.587/.114 luma与左结合factor×10×.693147×(lum−low)/(high−low)送入`max(1,exp(...))`，G/B/A为精确正零，不复制alpha、不把响应clamp到1。原body 1812B/SHA `4ef63993facc1139512669344045888d4f755b9e10edb475c386ea4c636f04a3` 逐byte匹配用户ZIP内ZIP_STORED plaintext TAR `Resources/pixcook` 的 `glsl/glsl/SpecialEffectBlur/HightLightEnhanceMask.frag`；是原算法数学，不是近似或替代renderer。

5个public path一起promote（2 headers、2 tests、1 original asset）；readable CMake仅**一次1,379B append**：15,293B→**16,672B**，SHA `6d5964d40155c04967520900b3bb36ede2f4a431397d0a0c1a7f10fc181a7324`。另一行Git属性追加保留原CRLF字节；本批不刷新旧prefix pins。

**实际内存事故历史保留：** round01 owned GL CPU compiler runaway RSS≈85GiB、host used109GiB/swap59GiB，被STOPPED而非PASS，75份文件封存；新 `bounded_run.py` 对**每个** test tree 施加3GiB MemoryMax/零Swap cgroup并在退出/超时清理（实际tiny OOM测试验证）。root fix把每个既有F32转换stage绑定为依赖有序Let、共享resource；不改公式、顺序或数据，16 rows 0.696s/RSS94,560KiB。整轮final largest waited-child RSS 296,880KiB≈290MiB（累计最大子进程，不是aggregate peak声称）。return-only CSE不足的失败保留。

round02整批FAIL只因oracle早期断言max≤1：原median overshoot给出finite **3f800001**，原shader在更晚的Run才clamp，故修正断言为允许unclamped extremum并保留exact witness，数学/输入/输出不变。round03整批FAIL只因要求clamp后RGB零的**符号**，而GLSL clamp不承诺该符号；保留4,032 nonzero tone bit＋1,728 exact-zero value＝5,760见证，全部61,440 alpha bits与55,296 bypass bit、10,240 rows/341 types/5e-5门槛**完全未变**。所有失败修订/数据/log只保留；final whole round04 **14/14 PASS无skip**。父级reader初次把C的6-group与9 variants混淆的assert错误，仅READONLY修正reader，原始numeric未重跑。

实际数值：HSL每后端**10,240 fixtures/286,720** RGB比较、341 type/map/callback拒绝、61,440 source-alpha bits、55,296 bypass bits、5,760 tone-tie、17,665 matrix-orientation、5,147 strength-clamp、11,302 clamp-before-mask、3,789 unclamped Palette输出、6,056 parsing-mask见证，failure0。Highlight每后端4,224 fixtures、12,672 RGB对staged-float与独立double reference、12,672 exact GBA零、100 type拒绝，1,917响应>1如原行为。

| Backend | HSL max abs | Highlight max abs |
| --- | --- | --- |
| CPU | 3.6135315895080566e-7 | 4.76837158203125e-7 |
| CUDA | 2.6226043701171875e-6 | 1.9073486328125e-6 |
| OpenCL | 3.3676624298095703e-6 | 3.814697265625e-6 |

GL在**任何draw之前**检查NVIDIA Corporation/RTX5090/4.6.0NVIDIA615.71.09；**3个FULL ORIGINAL FRAGMENTS（本批无HSL helper wrapper）/18 draws/4,608 pixels/8供参输入**，每后端直接比较13,824 RGB、4,608 alpha bits、3,072 HSL source-alpha bits与4,608 highlight GBA零；direct max CPU/CUDA **5.7220458984375e-6**、OpenCL **1.52587890625e-5**，mismatch0，5e-5门槛未变。采样为显式NEAREST/CLAMP/RGBA32F＋供参Gamma/matrix/maps/UV，**不认证**原native Gamma资产、Windows、通用byte等价或照片；Palette FP mask的GL variant未跑（helper有unit test），hue>6循环/fetch变体在qualified profile之外，不声称补全。Reference GL用5090，Halide CUDA physical4080SUPER1 via CV1/logical0、OpenCL full enumeration1。

模型策略为**用户明确要求**：模型只用项目既有开源/自训练模型，算法按原源码忠实移植。生产审计未发现需切换的PixCake model binding（本已无），共享 `pm_session` 在ORT前校验filename/size/SHA，14个project graph SHA全匹配、67既有unit＋3新boundary test PASS；该独立授权变更见 [opensource-model-policy.md](opensource-model-policy.md)，只在此处链接一次。**不是**“必须恢复其194模型才能启用我们的adapter”，旧已停止的model recovery历史保持STOP；不得推断106＝194或同seg槽位，input adapter位置仍需测试。

完整美颜生产仍false：无新UI（29）、AOT33、ABI16296、.pmp、release改动，398条ledger分类与394封存/96基线不变（本批只加CMake/Gitattrs suffix与5个new paths），original HEAD28路径与既有Sharpness/reciprocal FAIL/停点保持。

## Whole batch94-96 six function kernels

**历史批次；本节收据在99–101前有效，历史69（task102精确快照）见 [Whole batch99-101 complete supplied color and highlight](#whole-batch99-101-complete-supplied-color-and-highlight)；历史81见本节上方 [batch107](#whole-batch107-skin-filter-algorithms)，最新CURRENT 108见 [batch114](#whole-batch114-hlfreq-and-moisturizing-consumers)。历史独立合同注册63＝57 inherited＋skin_hsl CPU/CUDA/OpenCL3＋sharpness_raw CPU/CUDA/OpenCL3。** 两个新公开header实际实现6个数学函数，2个新executable/6个backend contracts；这不是6个完整美颜功能、63个功能或fresh63矩阵。旧57从未在本批重建、执行或列举。父级 `verify.py --record` 已实际PASS：`PASS_SIX_NEW_FUNCTION_KERNELS_AFTER_BATCH_REPAIRS_PRIVATE14_PUBLIC6_WITH_INPUT_FRONTIERS`；本次文档同步只做只读一致性检查，不调用verifier/编译器/GL/GPU/CTest。

权威收据：[父级报告](../../newnewbuild/evidence/next-original-beauty/batch-94-96/REPORT.md) / [JSON](../../newnewbuild/evidence/next-original-beauty/batch-94-96/REPORT.json)、[promotion gate](../../newnewbuild/evidence/next-original-beauty/batch-94-96/promotion-gate.json)、[fresh public run-01](../../newnewbuild/evidence/next-original-beauty/batch-94-96/public-qualification/run-01/REPORT.json)。[source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json) 用 [source-manifest.before-docs.json](../../newnewbuild/evidence/next-original-beauty/batch-94-96/source-manifest.before-docs.json) 的旧current57对象原样建立 `task93_standalone_registration_snapshot`，再建立current63；旧Task76历史51与85–88的 `latest_validation_without_registration` 深度相等保留，历史57/51/47/42/41/40所有header/test/CMake SHA保持原路径和原值。

### Six function APIs and qualified input domains

[skin_hsl.h](../../src-tauri/pm-halide-worker/halide/generator/graph/skin_hsl.h) 实现 `to_hue_max_min`、`from_hue_max_min`、`tune_hue_max_min`。原名HSL实际为 **[hue 0..6, MAX, MIN]，不是标准HSL**。tuner按原HUE/SATURATION/LIGHTNESS三个1D single-output F32 map的0..73共74 bins插值，保留Light biquadratic、两次min/max lift、正Sat的0.83333331F32与k分母、负Sat average分支及gray identity。输入为finite RGB∈[0,1]或hue∈[0,6]/0≤min≤max≤1；调用者提供qualified finite 74-entry maps、finite intermediates与选中k≠0，StrictFloat为前提。两份原shader的三个函数经whitespace-normalized brace extraction确认共享相同函数体。没有gamma texture、ProPhoto matrix、完整原main、map producer或完整HSL pipeline资格。

[sharpness_raw.h](../../src-tauri/pm-halide-worker/halide/generator/graph/sharpness_raw.h) 实现 `luma_sampled`、`gauss_sampled`、`compose_sampled`。Luma为RGB dot {4899,9617,1868}/16384的F32，输出(Y,0,0,1)，不是U8转换。Gauss为center*w0+(prev+next)*w1，不假定归一化、不clamp，输出(r,0,0,1)。Compose保留两个detail bands、sign/min/dbfactor boost与threshold/strength，**先clamp(y+detail)，再只把允许的亮度增量加到RGB，最后RGB clamp，source alpha逐bit复制**。Uniforms已经是normalized F32，没有65535换算或CPU16bit等价声明；dbfactor>0、threshold≥0及finite/StrictFloat为前提。这不是SharpnessSkin8070 binding。

公共header/test SHA以promotion gate为权威：

| Component | Header SHA256 | Test SHA256 |
| --- | --- | --- |
| skin_hsl | `fd61df241c7c023c0d0190b3a241a755e8c86d13c84898d834a7cf5a6f6a1205` | `87926b38217f86576b599c970ab1cbe6b49bb0d7bbdb5de5f2e96cb4330809fe` |
| sharpness_raw | `108683f5b3581156409ad5547016ed78de29709b41aba1d470064ab507d0c331` | `cf03ade88959a600d1741b5819f326bbf2a5093c4d8f5fe62a422332db516112` |

### Source98 exact packaged shader authentication

用户 `pixcake_2.zip` 为3,862,566,352B，SHA `511b5ef052d9cfccc2c6e4bbe5a85a42332c7f752ae1c6b07072e6192ea5173e`；carrier `pixcake_2/Resources/pixcook` 为ZIP_STORED plaintext TAR，2,071,019,532B、SHA `50eab3c3efd946400f7b9abea6021b50ceb3d6798e1b948eac6fd04a800ff96f`。只保存5个source body共22,864B，包含CRLF逐byte匹配历史recovered source；无RCC/decompression/decryption、NN/model/key/native executable执行或其它payload提取。来源准备报告的READY/NOTRUN保持历史；父级正式重放已通过5 exact matches及5种tamper×5＝25拒绝，见 [asset-origin identity manifest](../../newnewbuild/evidence/next-original-beauty/batch-94-96/asset-origin/source-manifest.json) 和父级实际REPORT。

| Original record / public asset | Bytes | Raw SHA256 |
| --- | ---: | --- |
| `glsl/SkinRetune/SkinRetuneHsl.frag` | 10566 | `6ede2cd967579f6e42d224f5d110d8299df3647cd26ac1eab06857e30a273ec0` |
| `glsl/glsl/PixCook/SkinRetuneHslPalette.frag` | 9149 | `5aca70b405faa6d01012a83aa88e4dff78641cce0eab31ff4d5f43830b03cf6b` |
| `glsl/glsl/SharpnessRaw/SharpnessRawLuma.frag` | 566 | `c0c31c033047ffbb4ae6736b0f51f7f1fefd6de2c13630e7854eb38bd46013e2` |
| `glsl/glsl/SharpnessRaw/SharpnessRawGauss.frag` | 876 | `63ac5e25a91d179bac95415a113cd0ebf9026cf7212eaae371738ec2dcc5de87` |
| `glsl/glsl/SharpnessRaw/SharpnessRawCompose.frag` | 1707 | `2a612e48124c8c2edb2ac1608d52794a3da908698dc0bda83daeeca5db434e03` |

worker shader-name hits只证明name，raw body搜索miss不能证明缺失。正向packaged identity不证明native embedding、dispatch、factory selection或runtime行为；历史提取脚本的实际生产者仍未知。

### Whole failed round, batch repairs and whole reacceptance

全部4路开发先CLOSED，再做whole round01：source A/B/C/D全部PASS，Raw三后端PASS；HSL三个executable均ABORT −6/Halide::CompileError，GL capture因父级job log目录名等于要求fresh的output目录名而在context创建前FileExistsError，三个GL compares全部BLOCKED。先收齐全轮失败再修复；[round-01-failure-seal.json](../../newnewbuild/evidence/next-original-beauty/batch-94-96/round-01-failure-seal.json) 封存全部38 files，旧 `skin-hsl/`、`gl-reference/` packet/script/data/pins不可变。

新diagnostic wrapper捕获Halide::Error，实际信息为 **`Buffer b1 may be accessed in an unbounded way in dimension 0`**。新sibling `skin-hsl-fix01/` 在已知valid hue0..6下把int n显式clamp至0..72，让Halide看见table0..73/n+1上界；qualified input上的值、数学staging、fixture、shader与5e-5门槛均不变，无outside-domain声明。原test body除外层Halide error catch外不变。新 `gl-reference-fix01/` 仅重建新header依赖，27份reference payloads、PLAN、fixtures及source labels逐byte相同。父级log采用C-prefix并assert日志/输出目录disjoint，未放松fresh-output guard。

两项root repair全部闭合后，WHOLE round02重新执行4来源＋10数值（6组件＋capture＋3 compares）＝**14/14 PASS，无fail/blocked/skip**。24 source-negative groups/44 variants：A7、B6、C6、D5类，其中D5类各对5 bodies应用。流程保持ALL development→整批验收收齐失败→batch repair→整批重验；不刷新旧失败或逐小项验收。

### Actual component and direct GL-reference metrics

HSL每backend 5,858 fixtures，三个API分别17,574 / 17,574 / 70,296 RGB comparisons；63 type/map rejects，74 bins全覆盖，8,220 gray identity、7,664 positive Sat / 7,756 negative Sat、5,206 Light0 / 15,486 nonzero Light、1,314 nonstandard-HSL witnesses，failure0。

| Backend | to-HMM max abs | reverse max abs | tuner max abs |
| --- | ---: | ---: | ---: |
| CPU | 0 | 5.9604644775390625e-8 | 0 |
| CUDA | 0 | 5.9604644775390625e-8 | **1.811981201171875e-5** |
| OpenCL | 4.76837158203125e-7 | 5.9604644775390625e-8 | 4.76837158203125e-7 |

CUDA tuner实际误差明确保留，小于未改变的5e-5，不声称bit-exact。Raw每backend 4,096 random＋32 boundary、78,480 checks、12,384 alpha bits、110 type rejects、36 zero-endpoint checks和12 stage/order/headroom witnesses；CPU max SSE error0，CUDA/OpenCL4.76837158203125e-7，独立F64 max5.6841690820874646e-7，fail0。

GL在任何draw前guard NVIDIA Corporation / RTX5090 / 4.6.0 NVIDIA615.71.09；owned NEAREST/CLAMP RGBA32F与provided coordinates，6 kernels / 14 draws / 3,584 pixels / 14 F32 captures。Raw与HSL reference各1,792 pixels。**Raw3为 `ORIGINAL_RESOURCE_LITERAL_WITH_DECLARED_VERSION`：精确packaged full fragment bodies；HSL3为 `SOURCE-DERIVEDFUNCTIONREFERENCE`：原函数chunks放入owned wrappers，不是完整原shader/main。** HSL wrapper constant alpha1只是reference输出约定，不代表原fullshader alpha。

每CPU/CUDA/OpenCL直接对reference比较10,752 RGB及3,584 alpha bits＝768 Raw-compose source alpha＋2,816 constant1（Raw luma/gauss与HSL wrappers）；max RGB CPU/CUDA4.76837158203125e-7、OpenCL1.7881393432617188e-7，mismatch0。5e-5不变，无byte/ULP allowance、FBO8资格、ideal/native UV、拟合硬件或transitive bound。GL5090与Halide CUDA物理4080SUPER1（CV1/logical0）、OpenCL full enumeration1分开记录；不扩展到其它平台、Windows、native sampling或照片。

### Unified public promotion and preserved frontiers

整批PASS后9个新public paths统一promote：2 headers、2 tests、5 original assets，header逐byte来自修复后candidate，Raw test逐byte相同、HSL public test仅首行include不同。readable CMake保留完整13,096B prefix（SHA `378886265ff234109637b2fd9c93688cd790bb4c1279d2f9fe1d440209d250c1`）＋**一次2,197B append**（SHA `58f16b917c779dc57879113ee17947cd0ca04b6cd63cbd26172d227282a4f5b7`）＝15,293B，current SHA **`34b983c73bef7437f6314950dcf4d690ded26e47eb488d89af684bd6e19fbbb6`**。5 assets有独立CMake SHA guards。父级既有 `.gitattributes` 保留exact baseline prefix，仅追加5行；config SHA `24cc0af7f47710947091841aaa554a68e98ff9af3c386676b7d7a2b9c401dc74`、exact append和实际check-attr均记录在promotion gate；本次不编辑配置。

fresh public只build两个新target，单次6/6 CTest PASS，registered63，旧57不build/run/list。[accepted-run-files.json](../../newnewbuild/evidence/next-original-beauty/batch-94-96/accepted-run-files.json) 固定168个accepted round02/public files，另保留首轮38失败seal。父级实际record replay检查两轮、repair、所有payloads、新index差异、prior163 inside/73 external、87 baseline的仅CMake/Gitattrs两个suffix例外及61 production/82 published/170 historical-eye/4 v45保护；文档阶段不重复运行。

原HEAD28 SHA叶保持原JSON路径；398 ledger、29 UI、AOT33、ABI16296、`.pmp` v2、生产/旧包/commit保持。原gamma/matrix/maps/current metadata/resource、ROI/mask/canvas/sampler/参数/factory、Windows runtime与真实照片输入未知；194/pose/template/NN layout/parsing/SkinUnify/SkinDB/HairGloss停止边界不变。Sharpness full32/36、5,864 byte/max3 FAIL、8 subnormal unknown和reciprocal FAIL保留。没有新UI/production/AOT/ABI/release或完整feature升级，**full original beauty仍false**。

## Whole batch90-92 new shader kernels

以下为**历史57**注册及3个kernel的独立资格；历史63见 [Whole batch94-96 six function kernels](#whole-batch94-96-six-function-kernels)，**历史69（task102快照）** 见 [Whole batch99-101 complete supplied color and highlight](#whole-batch99-101-complete-supplied-color-and-highlight)，**历史81** 见 [#whole-batch107-skin-filter-algorithms](#whole-batch107-skin-filter-algorithms)，最新CURRENT 108见 [#whole-batch114-hlfreq-and-moisturizing-consumers](#whole-batch114-hlfreq-and-moisturizing-consumers)；不刷新本节收据或3-kernel指标。

**历史独立合同注册57＝51 inherited＋SurfaceBlur CPU/CUDA/OpenCL3＋MatteRefinement CPU/CUDA/OpenCL3。** 本批新增3个数值算法、2个executable、6个backend contracts，不是57个功能、fresh57矩阵或3个完整美颜功能。实际新增源码不属于旧8068合同扩展；8068的 [batch85–88供参GL资格](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) 与 [batch73–78历史51](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) 保持各自历史。

全部三路开发完成后，只做一次whole private acceptance：3来源gate＋6组件运行＋literal GL捕获＋3直接比较＝**13项首轮全部PASS**，18项semantic mutations全部拒绝，failure/blocked/repair均0。7个公共路径一起promote，CMake只append一次；fresh public单次6项CTest全部PASS，只构建2个新executable，旧51未重建、执行或列举。父级 `verify.py --record` 已实际接受 `PASS_THREE_NEW_LITERAL_GLSL_KERNELS_PRIVATE13_PUBLIC6_WITH_FEATURE_INPUT_FRONTIERS`；本文同步不执行旧verifier或运行时。

实际收据：[父级报告](../../newnewbuild/evidence/next-original-beauty/batch-90-92/REPORT.md) / [JSON](../../newnewbuild/evidence/next-original-beauty/batch-90-92/REPORT.json)、[promotion gate（7路径权威清单）](../../newnewbuild/evidence/next-original-beauty/batch-90-92/promotion-gate.json)、[public run-01](../../newnewbuild/evidence/next-original-beauty/batch-90-92/public-qualification/run-01/REPORT.json)。原C wrapper要求输出在整个batch root之外，父级遵守，实际GL/source receipts在owned sibling [batch-90-92-runs/round-01/](../../newnewbuild/evidence/next-original-beauty/batch-90-92-runs/round-01/)，不在batch内部。`accepted-run-files.json` 固定batch内部80文件及external73 pins；prior414-file seal（408c0c0a…）与79-file旧源码baseline保留，唯一旧源码例外为精确CMake suffix，另有7个新公共路径（2 headers、2 tests、3 assets）。

### 数值接口与原资产身份

[graph/surface_blur.h](../../src-tauri/pm-halide-worker/halide/generator/graph/surface_blur.h) 提供两个独立API：`apply_sampled` 与 `apply_basic_sampled`，均接受center RGBA、8个有序provided RGB neighbors与threshold，29个expression必须是defined scalar F32。邻居顺序是shift1.xy/zw至shift4.xy/zw。Regular逐通道 `w=max(0,1-abs(center-neighbor)*threshold)`，sum从center、norm从1开始，有序累加再归一化；没有weight上界或final clamp。Basic使用Euclidean RGB distance及scalar `1-smoothstep(0,positiveThreshold,distance)` 权重，8次有序累加、共享normalization。Basic仅认证positive threshold、zero-or-normal finite distance domain；threshold≤0的GLSL smoothstep未定义，不新增policy，subnormal/overflow距离等价未认证。两者均逐bit复制center alpha。

这是原GPU shader公式，**不是既有CPU `hlfreq` histogram SurfaceBlur，也未证明SkinTexture8069 factory绑定**。sampled helpers不恢复ideal UV、native vertex/sampler、ROI、semantic mask或parameter producer；所有输入及中间值finite、StrictFloat是前提。

[graph/matte_refinement.h::apply_sampled](../../src-tauri/pm-halide-worker/halide/generator/graph/matte_refinement.h) 接受origin RGBA、result RGBA、mask_red、strength（10个defined scalar F32 guards）。mask与strength分别clamp至0..1后相乘，再 `origin*(1-weight)+result*weight` 混合全部4个RGBA，包括alpha；没有alpha copy、final clamp、premultiply或额外activation。finite inputs/intermediates、StrictFloat前提相同。原shader本来就blend alpha，所以alpha按float ≤5e-5对照，不放宽旧source-alpha bit-copy合同。

3份公共原shader均从既有 `build/evidence/next-original-beauty/plaintext-skin-detail/source-identity.json` 逐byte复制；没有新native RE、model或factory恢复：

| 原resource record / 公共asset | Bytes | 原SHA256 |
| --- | ---: | --- |
| `glsl/glsl/Surface/SurfaceBlur.frag` → `SurfaceBlur.frag` | 2617 | `436d2a17c5ae7fdfc7c600401994dfbee3d1030529e8be9462ce115132b441dd` |
| `glsl/glsl/Surface/SurfaceBlurBasic.frag` → `SurfaceBlurBasic.frag` | 2786 | `3ccaf5b6284d5726ea4f2fbfe050a98b2347abfb39c0b81f5a8e9d0cfaef79f1` |
| `glsl/glsl/PixCook/MatteRefinementMix.frag` → `MatteRefinementMix.frag` | 655 | `7608af374afa3202bbf3d741fe8e6e8e4d69a90f713882e40ca73114f87bd809` |

Headers逐byte promote，public test body仅首行include path与candidate不同。实际public header/test SHA分别为Surface `77983a5a6d9b4a66d8143676621628917aa002c7ac2e9923b3acad73b82886da` / `943aa3be04642cde03312d1bb2e47028d95e5566dda5f9d5eac9fd0769d433f4`，Matte `963f01eaa0107cfbe46d8bb4f990ed927fcde0ed193ece2a8c3aaf8691b99b5e` / `63f16e27dc15913d1bb243d69c1f9b41d41a60e6d6a3f755cb386b34020c3fbd`。readable CMake为完整历史11,180B prefix（SHA `25865cdb1faac1972f8a29db5b0a9642d6b745722db1b093a383f0ffbc101742`）＋单次1,916B append＝13,096B，实际SHA `378886265ff234109637b2fd9c93688cd790bb4c1279d2f9fe1d440209d250c1`；原asset SHA拒绝门槛明确保留。[source manifest](../../src-tauri/pm-halide-worker/halide/assets/pixcake/source-manifest.json) 先将旧current51完整对象原样保存为 `task76_standalone_registration_snapshot`，再单列current57；`latest_validation_without_registration` 仍是85–88历史最新无注册批次，不被本次有6项新注册的阶段覆盖。

父级按现有逐文件惯例为3份CRLF原shader在既有 `.gitattributes` 追加3行 `-text whitespace=cr-at-eol`，实际check-attr PASS；这是7个新公共路径之外1个既有Git配置的最小追加，无numeric/CMake/asset变化，身份见 [git-byte-preservation.json](../../newnewbuild/evidence/next-original-beauty/batch-90-92/git-byte-preservation.json)。

### 实际组件与literal GL结果

Surface每backend、每method 4,352 fixtures，合计26,112 RGB比较、8,704 source-alpha bit-exact及290 type rejects；constant192/order192/boundary96/permutation384/channel-independence64/basic-coupling64。Matte每backend 5,329 tuples、21,316 RGBA比较及5,329 alpha float比较，32 exact binary witnesses、50 type rejects、16,904 endpoint checks；1,375 alpha-changed与13,849 out-of-unit outputs确认真实alpha blend及无final clamp。两组件float bound均为原5e-5，nonfinite/failure均0。

| Backend | Regular RGB max | Basic RGB max | Matte RGBA max / alpha max |
| --- | ---: | ---: | ---: |
| CPU | 0 | 0 | 3.9131723994501044e-7 / 4.2036845115944743e-8 |
| CUDA | 2.384185791015625e-7 | 3.5762786865234375e-7 | 3.0095962388898556e-7 / 4.4102591800765367e-8 |
| OpenCL | 3.5762786865234375e-7 | 3.5762786865234375e-7 | 2.7861980234078487e-7 / 4.2036845115944743e-8 |

GL在任何draw之前检查NVIDIA Corporation / RTX5090 / 4.6.0 NVIDIA615.71.09；原3份literal fragment使用owned provided vertex、NEAREST/CLAMP exact texel centers、RGBA32F single-sample FBO，PBO/row-length/skips/samplers均0、pack/unpack alignment4。Regular thresholds0/1/8/64、Basic .001/.1/1/4、Matte strengths−.5/0/.2/1/2，各256 pixels，共13 draws、3,328 pixels、13 literal F32 captures。每CPU/CUDA/OpenCL都**直接对literal**比较9,984 RGB、2,048 Surface alpha bits及1,280 Matte alpha floats；GL maxRGB为CPU2.384185791015625e-7、CUDA/OpenCL1.7881393432617188e-7，Matte alpha max均5.960464477539063e-8，Surface alpha逐bit、mismatch0，5e-5不变。

GL为5090；Halide为4080SUPER physical1（CUDA visibility1/logical0，OpenCL full enumeration device1），615.71.09。这是显式owned sampling数值资格；不证明RGBA8/FBO8、native UV/sampler、硬件plane rule、原Windows状态或照片；没有transitive bound、fitting或容差补丁。

61 production / 82 published / 170 historical-eye / 4 sealed-v45、原28 HEAD SHA叶子及原JSON keypaths、398 ledger分类、UI29/AOT33/ABI16296/`.pmp` v2、旧包/commits/用户窗口保持。Sharpness full32/36、5,864 byte/max3 FAIL、8 subnormal unknown与reciprocal FAIL保留；194/pose/template/NN-layout/production parsing/SkinUnify/SkinDB/HairGloss停止边界不变。原factory/参数/semantic mask/ROI/native sampling/live resource/Windows/photo与feature binding仍缺，无新UI或生产启用，**全部原美颜仍未完成**。

## 历史8068及既有交付证据

历史8068 [Whole batch85-88 supplied control and canvas GL chain](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) 首轮17项整批PASS：全部四路开发先闭合，再通过来源/负例、8 host配置、GL捕获、三后端比较及实际上传mask回归，无失败、阻塞或新修复轮。选定callback/remap及原画布矩阵复用现有helper，24供参GL配置通过；fetch宿主初始化仍PARTIAL，nonfetch/metadata/坐标是供参条件。原Web/current/events、实际输入/ROI/mask、Windows状态和照片位置仍缺，whole-mask/production/full-beauty不升级。历史51保持，本批公共源码/CMake/注册/CTest均0，旧51未重建/运行/列举；详细指标集中见canonical和manifest，上一注册批次47＋4/fresh4不刷新。

历史 [Whole batch79-84 supplied GL composition](pixcake-face-highlight-port.md#whole-batch79-84-supplied-gl-composition) 完成实际Linux GL组合：首轮整批5来源PASS、私有caller把U8 cutoff隐式构造成Int32而在draw前FAIL，三个后端BLOCKED；保留失败轮，新sibling显式cast修复一次后，整批5来源/30组36变体＋捕获＋三后端PASS。源选定NOWARPMASK/cG、明确供参nonfetch、12 cases与原5e-5门槛不变；每后端27,648直接literal RGB max5.960464477539063e-8、36,864 alpha bits精确，实际h独立3,000,000 byte回归零差异。Qt5槽的静态GL请求名已证，真实loaded driver/live allocator、原Windows/fetch/upload/cache与source/ROI/mask producer/照片仍未认证。历史51、本批公共源码/CMake/新注册/CTest均0，旧51未重建/运行/列举；全开发完成→整批验收→批量修bug→整批重验，whole-mask/production/full-beauty仍false。

以下为batch73–78历史注册批次及更早历史（GL未知项是当时边界，最新供参资格见上）：batch73–78历史独立合同注册 **51＝继承47＋input-LUT host1＋histogram三后端3**，仅新增4项fresh CTest单次调用全部PASS，旧47未重建、执行或列举，无fresh51矩阵或51功能，UI仍29。[Whole batch73-78 mask image chain](pixcake-face-highlight-port.md#whole-batch73-78-mask-image-chain) / [父级实际PASS](../../newnewbuild/evidence/next-original-beauty/batch-73-75/REPORT.md) 记录五路准备＋依赖P全部完成后的6来源gate、17数值任务、36组/37变体负例整批PASS，无数值bugfix轮，4文件统一promote/CMake一次append。供参Byte LUT→masked histogram→cutoff/GE→另一mask AND→capped byte三角blur三后端各24,000,000 byte零差异。局部CV8UC1与format1 byte路径条件闭合，bit0来自外部R9=-1；原producer/ROI、backing/color、native step/continuity、Windows运行时与GL采样/照片仍缺，完整mask/production/full-beauty仍false。以下47与reader FAIL→修复是历史Task72：[Whole batch69-71 acceptance](pixcake-face-highlight-port.md#whole-batch69-71-acceptance) 与 [父级实际PASS](../../newnewbuild/evidence/next-original-beauty/batch-69-71/REPORT.md) 集中记录供参GrayU8 unsigned GE、positive-I32 radius和logical-F32 histogram cutoff；三路并行全部READY后首轮17项全PASS，6文件一起promote、CMake一次append。公共5项实际PASS后summary reader因CTest4.4彩色格式FAIL，保留raw run/旧reader；reader修复后ENTIRE original17＋public5 records只读重验及4项reader负例PASS，无numeric/CTest重跑、fit或tolerance修改。最新工作流为全部开发完成→whole-batch acceptance收集全部失败→batch bugfix→whole-batch reacceptance→重复，不逐项A→B→C验收。Task67历史42＝41＋factor1、[batch65–67历史](pixcake-face-highlight-port.md#parallel-batch65-67)、Task64历史41、Task60历史40与Task54历史37保留；whole-mask/production仍false，无UI/AOT/adapter或feature完成状态升级。[Task54/55 canonical](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness) 记录selected uniform映射与P+0x62 Boolean writer/reset静态闭合。[实际三后端composition PASS](../../newbuild/evidence/next-original-beauty/bright-eye-control-consumer-composition/REPORT.md) 已贯通actual controls→parents→uniforms→既有颜色算术，仅供参sampled colors/masks，新增0注册；normalized steps仅上传/检查，不认证采样或byte chain。Boolean写入不证明payload可用、真实frame或producer输入。uniform child为文档同步前历史PASS，两份授权asset文档漂移由[Task54/55历史父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-54-55/REPORT.md)单列old/current SHA，未改旧收据。55号shader静态注册CLOSED，实际ROI/metadata/extra与Windows照片仍未认证。[Task48 dispatch](pixcake-skin-temperature-tint-port.md#task48最终native-dispatch边界) 正向补齐owner→holder首qword→source virtual+0xB8，source vptr/具体setter/worker边界仍未知。[SkinAdjust export scalar component](pixcake-skin-temperature-tint-port.md#skinadjust-export-scalar-component) 各后端157901次F64逐bit零差异，half-away六位scalar与current-F32运行时路线独立。[输入证据](pixcake-skin-temperature-tint-port.md#条件observer与intended-resource输入) 已闭合原resource静态字节身份及目标metadata条件注册，opaque source virtual+0xB8/live实例/worker handoff仍未知。[FixedSize host](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件) fresh PASS与旧preservation FAIL保留；[rsqrt诊断](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断) 24候选均未通过旧22、GPU完整链仍FAIL且新holdout gate CLOSED。眼白既有结果未重跑；生产adapter/AOT/ABI/29控件/资产SHA/旧包/398分类和停止边界不变，无feature状态升级。

| 效果 | 原算法证据 | 当前状态 |
|---|---|---|
| 肤色美白 | `SkinAdjustV2.frag::SKIN_WHITEN`、`SkinAdjust/effect.json::WhitenPath`与原512RGB atlas | v34生产接入，CPU/CUDA各3项独立LUT/HDR合同及9项现有合同、真实RAW/Qt/导出通过；独立版本已打开 |
| 皮肤红润 | 同shader的`SKIN_RUDDY`紧随美白、`RuddyPath= ruddy_new.png`，原512RGB atlas | v35生产接入，CPU/CUDA独立参考、顺序、HDR与实际RAW通过；旧线性红色增量公式删除 |
| 牙齿美白 | 原`WhitenTeethV3.frag`、原Bright/Whiten两张LUT、`UseGrayFuse=false`、`SoftLightAlpha=0` | 已替换产品旧去饱和/增白公式，添加默认70的祛黄/明度子项；显式使用项目牙齿语义蒙版和强度适配；v36 CPU/CUDA独立参考、真实RAW+27控件、6项Qt回归及独立包解包运行通过；原host dispatch/109/110绑定及ROI仍未认证 |
| 肤色冷暖/色调 | 原 `SKIN_TEMP` / `SKIN_TINT`、配置选中的cold/warm/TintGreen/TintMagenta四张512RGB LUT | v44实际参数、C ABI、Qt/GPUI两控件接入；原GLSL浮点分支与Halide、CPU/CUDA/OpenCL实际worker9套/新6项及真实RAW15支持区通过，默认0旧v43全字节兼容；signed方向已获原生consumer正向证明且与目标适配一致；Phase39已证同次调用携带精确文件名/embedded源指针、冷加载RGB/U8与linear/clamp请求、Web signed值原样序列化；runtime program/SourceRegistry、实际GPU状态、raw Web→native F32 u端到端换算与原mask仍未认证。完整包/600秒资格见新交付记录 |
| 眼白净化/祛红血丝 | 原EyeWhiten 100005/100004实际material/颜色循环、actual M U8与raw delta F32分配、baseline gain及CV warp来源已核对 | `graph/eye_whiten.h` 的nearest-even baseline组件三后端各38,076,928次F32、58,592,768次byte精确比较及38项类型负例通过；新增 `eye_whiten_affine.h` 与 `eye_whiten_warp.h` 实现供参矩阵/原线性零边界采样。field的exp仍仅host expf最大1 ULP；新增14个fixture的test-only每眼数值消费链三后端各44,067,856 F32/8,292,116 U8精确（target narrow-double-exp模型），前处理已证复用同一原affine而非普通resize；原运行时FMA分支、目标平面/mask、实际ROI与完整颜色状态未认证，未替换eyeBright/eyeRed。见 [原眼白组件](pixcake-eye-whiten-port.md) |
| 卧蚕 SilkWorm | 精确原工厂/Program0x3e注册、ChannelType1→G/2→B、原1.14/1.29直接上传、原可读与压缩GLSL、完整供参mesh公式 | `graph/silkworm.h` 三后端各589,824RGBA、256通道组合与原GL对照通过；新 `graph/silkworm_mesh.h` 已实现5控制MLS、原下缘三角函数、13位置/双UV/78索引，128组mesh/512相似变换及GCC/Clang/消毒器通过。实际模板/face数据、Windows CRT、真实degree/元数据/GL/frame状态仍缺；选定90033供参runtime alpha/crop已实现，native setters/clear/reset来源已证，外部host/Qt绑定与scalar getter/事件时序仍未知，不新增生产控件。见 `pixcake-silkworm-port.md` |
| 8068 FaceHighLightEnhance | 实际工厂/filter选定program28 `glsl/LUT/LUT_GrayCurveWithTwoMask.frag`及vertex，三张原曲线独立PASS；不是HightLightEnhanceMask或CPU21105 | batch85–88复用选定callback/remap与原画布矩阵，24供参GL及三后端直接比较首轮整批17项PASS，无新修复轮；旧mask/GL资格与batch79–84的12-case cast修复独立保留。fetch宿主能力仍PARTIAL，完整Web/current/events/demographics/global metadata、原source/backing/color/stride/live allocator、真实canvas/ROI/geometry/mask值、Windows FP/Qt5/driver、upload/cache/lifecycle和照片仍缺；whole-mask/production false，85–88历史51注册、本批公共源码/CMake/注册/CTest均0，见 [canonical8068](pixcake-face-highlight-port.md#whole-batch85-88-supplied-control-and-canvas-gl-chain) |
| 皮肤清晰度 8070 | 精确SharpnessSkin构造、Program0x88/0x22、Count468→4.68、Threshold/255及Radius步长；原红mask unsharp与9点SimpleGauss | 新 `graph/skin_sharpness.h` 三后端各22,528值、原GL数值对照通过；另有 [选定FixedSize host几何](pixcake-skin-sharpness-port.md#选定fixedsize运行时几何组件)，未接入生产resize。硬件采样与理想插值不相等单独保留，不能冒充全图输入等价。标准全画布VBO和默认0..1 UV已确认，+0x68消费独立texture-like mask；实际incoming纹理/语义mask/GL状态与精度仍缺；私有组合预测新留出图仍失败，同视口诊断将未解点收窄为通用硬件插值平面建立规则。既有8069 skinTexture不改。见 `pixcake-skin-sharpness-port.md` |
| 亮眼 | 已核验7个明文shader、完整BrightEyeWithPupil配置与4张原素材；后续闭合原uniform/3张实际256曲线 | 原GLSL与Halide真实纹理143360RGBA对照通过；原15位灰度、高光8连通重建及byte三角模糊CPU/CUDA对照原纯内核golden逐字节一致；另已核对灰度2x缩小、55号extra shader注册及投影消费端；原核现已纳入正式 `graph/bright_eye.h` 与CPU/CUDA合同；供参ROI host几何、CPU投影、控制/父alpha及selected uniforms通过，actual sampled-color三后端composition PASS、P+0x62 Boolean writer/reset静态闭合，详见 [当前合同](pixcake-bright-eye-bindings.md#task54-selected-uniforms-and-task55-readiness)；实际grid/ROI、metadata/输入、extra payload有效性/方向/采样与完整宿主仍缺，尚未替换`eyeBright`/`eyeRed` |

美白仍只声明原`SKIN_WHITEN`分支+原色表的移植；可选`SKIN_GREY`原运行时开关、完整原mask和整管线排序未认证。原程序Windows framebuffer逐字节差分未执行。

## 后续原核与实际输入边界

新增卧蚕、皮肤清晰度与眼白组件使用同一Halide，独立合同入口为 `halide/tests/readable/CMakeLists.txt`，来源和复现命令见各自计划；历史旧19+另构建每眼3+新runtime host1合计23项；新 `pm_silkworm_runtime_contract` 仅单项build/CTest PASS，见 [ctest23.log](../../newbuild/evidence/next-original-beauty/runtime-component-ctest/ctest23.log)。既有22源码合同未改且未重跑，不是一轮fresh23或功能数量；前两段证据见 `newbuild/evidence/next-original-beauty/final-consumers-matrix19/` 与 `final-consumers-added3/`。父级最终接收见 [final-runtime-sampling/REPORT.md](../../newbuild/evidence/next-original-beauty/final-runtime-sampling/REPORT.md)。生产根CMake、AOT清单、协议/ABI与v44 worker均不改；没有第二像素引擎或未接线控件。原生与可读shader都实际渲染核对，但合成采样一致不能替代真实照片的区域定位。

此前“配置名不等于文件名”或“日志字符串没有LEA引用”的结果仅是有限搜索；本轮从精确名称比较和SSE字符串拷贝找到实际工厂，已闭合两项shader/标量绑定。眉形DeformPoints也已纠正为18个平铺标量，不能称作18组三元组或原人脸关键点编号。

错误链修复 `bb743cab` 的完整debug worker协议已补齐：49项协议合同、83项引擎库测试通过（另2项原忽略）；注入重启/PID变化、sidecar replay、SIGSTOP首因保留、缺失worker、显式重试和事务替换全部通过，恢复8.23ms低于原300ms。它不代表新增生产美颜功能。

## 眼白供参数值组件继续推进

实际尾跳转与material vtable已将 `0x147f2e4e0` 绑定至 `0x147f2bd20/0x147f2cd20/0x147f2e100`。第一段两次mask混合间向零截断为byte，第二段按有序F32加法叠delta后nearest-even转byte，第三段对已warp输入做残差/opacity合成并保留第四通道。`graph/eye_whiten.h` 已移植这些算术，并增加residual、coverage、byte change/max、field准备和双灰度map；供参组件没有构成完整图像效果。

GPU原先的FMA差异已用逐阶段F64及显式F32 RNE窄化修复（CUDA NVVM、OpenCL convert_float_rte）；原点运算5,770,240次F32及8,130,048次byte精确门槛未放宽。field新增7,091,712次pre-exp阶段逐bit精确；exp用F64后显式F32 RNE，与host double exp零差异、与host expf有591项最大1 ULP差异，仅此超越函数单列，未执行原Windows CRT。FP64为必需，OpenCL还需CLDoubles；原宿主MXCSR/FTZ/DAZ仍未知。

最终双灰度map为 `(s>1?255:0, g>1?g:0)`，已穷举全部65,536个独立U8输入组合，两输出共131,072次byte比较精确；进一步复用原有 `bright_eye::grayscale_u8(c2,c1,c0)` 穷举16,777,216个供参U8三元组，新增50,331,648次精确byte比较。code6/10路由及swap=0已证；新增31函数/140见证从image+0x64与type=channels*8−8闭合实际M为CV8UC3/4，canvas/absdiff/max保持类型，后续channel-only测试本身仍不能证明depth。原final-mask的23个函数/16个窗口及原16个内层函数与38个有界剩余consumer核对保留，没有执行原PE。

degree已闭合实际四处MULSS→CVTSS2SD系数与raw delta type0x15分配，新增 `evaluate_degree_baseline_nearest_even(Color, Expr gainF32)`：±1分别加正零/正零减x，其余F32乘后独立加正零。每后端新增25,214,976次F32精确检查，与旧12,861,952合为38,076,928；byte旧58,592,768不变，类型负例38。原优化CvScale先窄alpha再FMA，负subnormal下溢可与baseline有-0/+0差异，实际运行时选择仍未证，不能称原所有分支等价。kind48填0、kind49额外单通道F32填1及静态expf导入已核对。

原CV warp已有直接数值实现：`eye_whiten_affine.h` 消费显式forward 2×3矩阵，CPU做F64逆与1024分轴RNE量化，GPU仅整数坐标/phase；三后端各30,816个axis及4,963,275个packed值、16项拒绝通过。`eye_whiten_warp.h` 消费量化I16xy/U16phase，原5bit INTER_LINEAR零边界U8/F32 C3/C4每后端2,867,200 U8与11,468,800 F32精确、18项拒绝通过；原15bit U8表修正等价已证，F32四乘左累加不收缩。没有GL profile或原照片位置猜测；各组件计数不相加为整效果比例。`tests/eye_whiten_affine_warp_contract.cpp` 的真实矩阵→sampler→coverage组合已三后端通过，各39,648 U8/52,864 F32/13,216 coverage精确，另7个gate-only见证；详情见 `newbuild/evidence/next-original-beauty/eye-whiten/affine-composition/REPORT.md`。

新增 [每眼数值组合](pixcake-eye-whiten-port.md#每眼数值消费链组合) 直接接现有helper，无新public wrapper：mask delta→两baseline gain→ordered color；仅第一delta→field+常1→actual warp/coverage；warped baseline与独立original crop求residual，warped corrected与另一个original求Color4 composite。B的masked/combine与clone baseline有+0x1200/+0xe70实际callbinding；两份original crop及byte3/第四字节保持独立。所有14个fixture检查全源阶段；λ1影响H、λ2不入field，兼容供参零gain只证明每眼identity，不是global NoEffect或FullEye。整链target narrow-double-exp匹配不认证原WinCRT；实际coverage为1或≤31/32，阈值邻居仍只是gate-only见证。固定512×384前处理format0x300/0x301、CV8UC3/2×3 CV32F、flags1/border0/scalar0已证走同一原affine，复用现有实现；前处理与backprojection矩阵分别供参，未证明互逆。新报告在 `newbuild/evidence/next-original-beauty/eye-whiten/{eye-consumer,image-preprocess}/REPORT.md`。

新证据在 `newbuild/evidence/next-original-beauty/eye-whiten/{caller-depth,gain-evaluation,gain-component,linear-remap}/REPORT.md`；供参affine结果在 `build/evidence/next-original-beauty/eye-whiten/affine-sampling/verification.json`。既有资源只读盘点241模型/768配置无精确Eye模型ID绑定，85条output-name匹配不是模型绑定，也不证明全局不存在。原目标平面/mask语义、raw storage/尾部维度元数据、source pose/实际ROI、原Windows CRT/浮点环境、native CPU替代分支、完整颜色与外部别名/下游caller所有权仍未闭合，未替换 `eyeBright`/`eyeRed`。新 [plane-extraction](../../newbuild/evidence/next-original-beauty/eye-whiten/plane-extraction/REPORT.md) 已绑定T1/M1/T2/M2和独立G，四次U8转换scale1/offset0；`material+0x328` 与 `[+0x358,+0x360)` 仍非认证decoded-image接口，无新pack API/输入生成。[crop-output-binding](../../newbuild/evidence/next-original-beauty/eye-whiten/crop-output-binding/REPORT.md) 已证入口image+0x38非拥有Mat、zero step=width×channels、逐眼ROI直接写回，无renderer内整帧clone；眼2读眼1当前frame。两份clone分配不同但前三字节一致、code1丢alpha不swap，条件每眼零gain接到实际original crop，旧独立original反例保留。末端virtual `0x147f35c10` 复制gray change到material+0x100并更新点向量，binary support到+0x78；不是额外未知RGB merge。详细合同与证据见 [原眼白组件](pixcake-eye-whiten-port.md)。

8070直接消费端已区分独立全画布VBO与texture-like mask，不再把它描述为未知face vertex map。新中间纹理请求linear/clamp、无mipmap、unsized GL_RGBA/U8；实际incoming纹理/语义mask生产者和原GL上下文仍未知。旧采样探针42批/3,208,804通道及odd/U8失败冻结保留。新 [有限extent校准](../../newbuild/evidence/next-original-beauty/sampler-extent-holdout/QUALIFIED.md) 在capture前同时登记max-dimension与per-axis；两轴取max(21,ceil_log2(max(W,H))+8)在两卡615驱动的15尺寸通过7门禁，per-axis有10尺寸失败，fixed21的16383×2失败仍保留。F32→float仅≤5e-5（最大2.384e-7），U8与FBO byte在有限fixtures内精确。[私有Halide U8](../../newbuild/evidence/next-original-beauty/sampler-halide-u8/REPORT.md) 三后端46批与冻结两卡oracle精确，84个F32-source batch排除；这是功能校准，非原shader直接移植/硬件内部实现/通用driver证明，无public API或生产adapter。选定U8 point-profile已有校准，真实source/mask/frame/varyings/原Windows context仍缺；与眼白CV五位sampler不同。见 `build/evidence/next-original-beauty/skin-sharpness-sampling/REPORT.md` 和 `sampler-precision/REPORT.md`。

8070的 [组合预测](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-combined-profile/REPORT.md) 旧样本回放精确，但新留出图仍有四帧失败，完整链保持Integrity PASS、numeric FAIL；实测UV代入后的解释不算独立修复。[同视口诊断](../../newnewbuild/evidence/next-original-beauty/skin-sharpness-roi-diagnostic/REPORT.md) 发现Basic与Sharpness ROI UV相同，769视口原顶点输出也精确，18个候选均未通过全部视口，未解的是通用硬件插值平面建立规则。实验仅使用六份锁定原shader与自建RGBA8图/mask；没有公共移植或生产接线，既有历史23项源码合同与46批私有点采样结果不变。新增全局RTZ斜率区间仅描述捕获，不作预测输入；32个reciprocal/staging候选无一覆盖22个capture，≥25位正确RN/RZ reciprocal的排除仅限精确numerator乘法→RTZ32系数族。33次图元draw中原对角线的顺序/绕序等变体UV不变，换对角线仅U变化；alternate primitive0无可行零截距RZ U系数，指向setup/anchor staging，实际系数形成仍未知。新完整性/自检PASS不改变旧discovery66帧/103766856 byte精确或fresh32/36、5864 byte/max3失败，也不构成GPU plane source/Windows资格。详见 [完整反例与诊断](pixcake-skin-sharpness-port.md#完整受控shader链的实际反例与诊断)。

## 新增肤色冷暖与色调

v44从原SkinAdjust配置精确取得四张颜色表，按原shader美白→红润→温度→色调顺序执行；每步严格mask×amount>0.001，最终仅一次回线性/HDR余量恢复。`skinTemperature`、`skinTint`范围−100..100，默认0；负值选择冷/绿，正值选择暖/品红，使用现有源空间皮肤mask。新增 [原生消费端证据](../../newbuild/evidence/next-original-beauty/skin-temp-tint-host-binding/REPORT.md) 已闭合精确SkinAdjust_PixCook工厂/caller、80003/21015的F32查询fallback0.5及有序 `s=F32(F32(u+u)-1)`：负冷/绿、正暖/品红，`abs(s)` 原样送 `dA`/`dw`，u=.5中性0，host严格abs>.001及匹配片段mask×amount>.001；21 spans/13 direct calls与verify PASS。fallback不涵盖所有missing/non-F32 variant状态。方向与目标适配一致，无须改生产。Phase39新增 [program](../../newnewbuild/evidence/next-original-beauty/skin-adjust-program-binding/REPORT.md)、[texture](../../newnewbuild/evidence/next-original-beauty/skin-adjust-texture-binding/REPORT.md)、[UI](../../newnewbuild/evidence/next-original-beauty/skin-adjust-ui-value-binding/REPORT.md)：同次精确文件名/embedded源指针及explicit-source条件consumer已证，cache存program对象而非source；冷加载已证可选flip与独立后处理flag、三通道RGB跳过flip、unsized GL_RGB/U8与linear/clamp/no mipmaps请求；Web signed numeric值及人物/FR context原样到条件mock序列化边界（160 matrix cases/164 total mock请求）。SourceRegistry关联/实际program选择、实际reader/dispatch/cache与GPU sampler/storage/frame、原mask以及raw→native F32 u归一仍未知；不能假定归一公式或声称生产分支实际调用。原始/可读SHA不同，仅TEMP/TINT及64³ helper语义匹配。[continuation-39父级PASS](../../newnewbuild/evidence/next-original-beauty/continuation-39/REPORT.md) 与详细边界、计数/哈希集中见 [冷暖/色调计划](pixcake-skin-temperature-tint-port.md#参数与适配范围)。

原四LUT完整PNG/解码/字节回环通过，CPU/CUDA独立采样误差约3.6e-6，v44归一化理想RGB32F保存byte/255值的测试与Halide误差不超过2.02e-6，不是完整byte等价。原RGB8硬件线性采样差异仍大于1e-5，未满足同一严格浮点阈值，失败保留。两个新参数为0时，134组直接原生C ABI、新旧约7.41GB回读逐字节相等；真实RAW热导出中位数差约0.6%–2.1%，共享机器有界观察不作p95承诺。

新AOT33、参数17、render18，29控件和16296字节C ABI匹配；四原图编译时打包成两个512×512×6常量，实际六份常量逐字节核验，最大24设备缓冲及原内存/对象/native预算未增加。详见 `pixcake-skin-temperature-tint-port.md`。

## 红润与组合顺序

原红润atlas像素SHA为 `fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0`。沿用原Lut3D采样，在同一个规范化sRGB域内先执行美白，再执行红润；两个阶段各自按 `mask*amount > .001` 判断和混合，中间没有线性转换、量化或其它效果插入。

目标工程继续使用`skinRuddy`、slot161和已有0..100用户范围；这是本项目将用户强度映射到该原shader归一化alpha的接线，不伪称恢复了原版所有用户参数换算。蒙版使用v33已修复的源空间皮肤/五官保护，仍明确不是原模型等价证明。两项均为0时保留原线性中间值，要求与v34逐字节一致。只做美白且红润0时，显式sRGB阶段的浮点计算重排可能影响最后1个输出byte，按独立原shader/f16参考既定的1-byte容差检查，不宣称逐字节相同。HDR余量只在两项结束后恢复一次，原`faceBright`在后续阶段执行。

独立合同检查全部64³红润格点×3通道，最大误差8.742e-8；16691个颜色/掩码样本×23对强度，原GL坐标参考最大差1.967e-6；125882次精确no-op检查。顺序颠倒的反例差0.134117305，合同能够发现把两阶段顺序接反。该独立通过结果不替代后续实际CPU/CUDA worker和真实RAW验收。

v35 CPU早期worker已通过5项原色表/顺序/HDR/像素合同与9项现有人像合同。同一RAW2732×4096实际渲染红润100、美白50+红润50和双100通过区域检查：两项全0、源空间蒙版、背景和五官核心逐字节不变；红润0/美白100对照v34的44761088个通道值中4个相差1，最大1。完整诊断和首次严格相等断言失败记录保留，未改写旧图或隐瞒该量化差。

CPU实际前后图与机器记录：`build/runtime/pixcake-skin-color-after-v35-cpu/before-after.png`、`raw-validation.json`。

正式v35已签发：`build/backend-workers-v35/`、`build/authorities/halide-u1-v35/`，报告 `build/evidence/v35-native-skin-color/report.json`。33个生成器通过原有数值预算，8项canonical合同、CPU/CUDA各5项原肤色/顺序/HDR像素合同、9项现有人像合同和3项源图合同通过；全部23项tonecheck校验通过，来源集合精确39项。两个atlas在实际生成host stub中逐个匹配原资产的全部平面字节，外部ABI不变，设备缓冲上限仍24。OpenCL构建完成，当前runtime不可用，未标真机像素通过。

v34→v35的14组美白兼容帧中，CPU13组逐字节一致、1组256字节差1；CUDA14组逐字节一致。所有零效果帧严格一致，未发现超过1 byte的差异；新版内部预览/整图/分块/非零origin region全部逐字节一致。271份受保护v34产物和已有Qt进程未变。

CUDA同一RAW的2732×4096实测也通过：两项归零、原蒙版、背景与五官核心逐字节不变；该真实样本红润0时旧美白逐字节一致。原红润100、两项50及双100都有实际色表作用，记录和前后图位于 `build/runtime/pixcake-skin-color-after-v35-cuda/`。正式CUDA的Qt编辑/裁剪/预设/肤色保护/真实批导6/6 CTest通过。独立应用位于 `build/pixelmaster-qt-release-original-skin-color-v35/pixelmaster-qt/bin/pixelmaster-qt`，发布校验实际启动退出0、JPEG导出和PNG截图、原生库/ORT/worker来源与相对RPATH通过。源码提交 `8ff21375`，只包含已验证原算法/色表及来源记录，不含模型/密钥。实际桌面PID2079939使用v35 CUDA worker `5aef52beb7a00ff79dab8c0a1e345c6474eb1823eef988a93407c9c1186c2020`，已置于前台；独立试看工程设美白50/红润50，原窗口和用户工程保留。deb仍为本机Arch构造、未经Debian系统安装认证。

## 牙齿生产适配与亮眼的输入证据

牙齿原shader明确先 `mask.r*u_degree` 做Whiten LUT，再 `mask.g*u_degree` 做Bright LUT，alpha保持原值。独立CPU JIT 23040个RGB比较通过，最大误差9.254e-7。另一个明文 `ToothMaskCombine.frag` 明确将输入mask.g乘 `u_whiten/u_bright` 写到输出R/G；vertex用独立mask仿射矩阵。已读全部899个header核验明文shader、768份已恢复配置JSON和43份原包JavaScript，后者确认108/109/110范围0..100、子项默认70。但这些源码尚未证明combine输出实际连到consumer、原109/110如何进入两个uniform、108如何进入u_degree及原ROI。不能只按uniform名字将猜测写成原版完成。

目前产品接入的是原牙齿双LUT算法和原素材，输入明确采用本项目牙齿语义mask、`teethWhite`主项及新增的`teethDesaturation/teethBrightness`子项；主项归一化到degree，子项作为独立mask权重，缺省70。Qt/GPUI、项目/预设、协议、原生ABI与严格零效果/两子项独立合同同步。原宿主接线未证明的结论保留；详细范围与实际签发记录见 [原牙齿双LUT移植](pixcake-teeth-whiten-port.md)。

亮眼组件核对1024个CPU JIT输入与10个手算锐化样本，通过mask阈值、分数坐标偏移、alpha保持和不额外clamp等检查。后续原单眼调用及scalar uploader已闭合E/ad/P/L/V/K、实际SharpFactor/Threshold/Count及3张配置曲线；原GLSL与Halide图像对照143360个RGBA值最大2.71797e-5，透明度精确。原15位灰度208组71472byte、高光8连通重建96组25464byte、byte三角模糊96组1018656byte，Halide CPU/CUDA均与隔离运行的原数值内核输出逐字节一致；原4连通一组差异单列、不计为全部一致。后续单通道灰度2x缩小505图539437byte/后端精确；BaseOption五项、55号extra shader静态注册与原vertex人工ROI实际GL通过。extra算法用共享实际GL绿色采样值时CPU/CUDA各524288RGBA通过；理想extra采样的5e-5浮点合同仍失败，量化8bit最大差1byte，单独记录、不冒充严格通过。原配置仍包含完整左右眼/materialgrid/高光输入和宿主父项，不能用单滑杆猜测这些接线。后续原图像/灰度/8连通step/残差已移入正式 `generator/graph/bright_eye.h`，合成标量与最宽路径参考、原GL/原内核golden重新对正式源码验证通过，CMake已注册CPU/CUDA合同。模块不加载私有资产，生产 `eyeBright` 仍待输入接线。详细新证据与剩余边界见 [原亮眼输入与图像合同](pixcake-bright-eye-bindings.md)。

上述独立代码、来源摘要、合同与有界搜索记录位于忽略的：

- `build/runtime/pixcake-ruddy-readable-port/`
- `build/runtime/pixcake-teeth-readable-port/`与`binding-audit/`
- `build/runtime/pixcake-eye-readable-port/`

未通过重新委派绕过此前原194点、中性灰、backend layout和生产分割恢复的自动审查拒绝；后来HairGloss原工厂绑定恢复也被拒绝并保持停止。本轮两项从各自新的精确工厂入口推进，没有恢复这些停止分支；原模板/模型/元数据仅保留消费接口。全量原版美颜仍未完成，状态详见 `pixcake-full-beauty-port.md`。
