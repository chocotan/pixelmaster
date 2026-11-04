# Original skin and teeth color atlases and readable shader components

`skin-whiten.rgb` contains the original RGB pixels selected by `SkinAdjust/effect.json` → `WhitenPath: whiten.png` from the user-supplied `pixcake_2.zip`.

- 512×512×3 bytes, RGB interleaved, PNG file row order.
- 8×8 tiles of 64×64 texels encode a 64³ color cube.
- R/G locate a texel inside each tile; B selects the two adjacent tiles for interpolation.
- Pixel SHA-256: `a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad`.

`skin-ruddy.rgb` contains the already verified original pixels selected by `SkinAdjust/effect.json` → `RuddyPath: ruddy_new.png`. It uses the same dimensions, interleaved row order and cube layout. Pixel SHA-256: `fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0`. This integration copies only the existing raw RGB asset; it performs no decoding or native analysis.

`SkinAdjustV2.frag` preserves the original plaintext shader used to define the port's sampling and blend contract. `source-manifest.json` records the archive member, encoded image, PNG and pixel hashes. No decoder secrets are included.

`skin-cold.rgb`, `skin-warm.rgb`, `skin-tint-green.rgb` and `skin-tint-magenta.rgb` contain the original pixels selected by `TempColdPath`, `TempWarmPath`, `TintGreenPath` and `TintMagentaPath` in that same SkinAdjust config. Each is 512×512×3 uint8 RGB in original file row order. Their PNG and pixel SHA values are recorded in `source-manifest.json`; complete PNG CRC/end checks and decoded pixel roundtrips passed. They add no neural model or private decoder material.

The target's `skinTemperature` and `skinTint` controls use −100..100, default0; negative selects cold/green, positive warm/magenta and `abs(value)/100` is the shader amount. This is an explicit PixelMaster adapter using the existing source skin mask. Original host sign selection, texture upload and full original mask equivalence remain uncertified. The shader stages execute white→ruddy→temperature→tint before the one conversion back to linear/HDR restoration. All inactive gates preserve the original working-linear value.

The two signed directions are packed at generation time into one planar 512×512×6 Buffer per control, negative RGB first and positive RGB last. Actual embedded bytes are checked against each original three-channel asset, and the device-buffer limit stays24. Packing changes constant storage only; the original LUT lookup and alpha-threshold formula remain unchanged. `tests/skin_temperature_contract.cpp` uses independent GL coordinate/eight-vertex references; the engine contract exercises actual workers when explicitly supplied.

CMake pins the size/hash and rechecks them when the asset changes, including incremental builds. The generator reads each atlas into a planar Halide constant Buffer; AOT embeds both in each applicable worker. Runtime does not open this path or add another renderer/AI runtime. The asset is a color lookup table, not a neural-network model.

The original `SKIN_WHITEN` and `SKIN_RUDDY` blocks run consecutively in normalized sRGB, using the same skin coverage and independent strict `mask * amount > 0.001` gates. There is no byte quantization, linear conversion or face brightening between them. The final result converts to linear once, retains HDR excess once, then receives existing face brightening. Both inactive gates preserve the original linear input exactly. Optional `SKIN_GREY` and other shader branches are not enabled.

`tests/skin_color_contract.cpp` checks every ruddy cube node and the complete chain against an independent normalized GL sampler, including order, thresholds, masks, alpha and fuzz samples. `engine/tests/halide_skin_whiten_contract.rs` also checks actual worker output when `PM_HALIDE_WORKER` is supplied. Whitening scope and validation: `docs/plans/pixcake-skin-whiten-port.md`.

## SilkWorm sampled arithmetic

`SilkWorm.frag` and `SilkWorm.vert` preserve the original plaintext shader bytes; their identities and the independently verified native program-62 binding are recorded in `source-manifest.json`. `generator/graph/silkworm.h` implements the original channel-selection, strict `weight * alpha > 0.01` gates and ordered normal/gamma mixes. Gamma targets the original RGB; alpha is unchanged, and no extra clamp is added.

CPU, CUDA and OpenCL contracts cross all 256 named channel-selection pairs against an independent scalar reference. Actual original readable and native registered GL shaders were also rendered for comparison. Build the standalone `tests/readable` CMake project with the same Halide 21 bundle. Its shader-hash checks rerun after source changes; it is independent of the production AOT fingerprint.

This component is not called by the production graph. The original native channel types 1/2 select G/B; the selected suit uploads factors 1.14 and 1.29 directly. Its eye mesh, runtime degree/attenuation state and texture contract still need verified native inputs. The recovered masks remain private evidence and are not embedded. No portrait control or guessed landmark adapter is added. Scope and reproduction commands: `docs/plans/pixcake-silkworm-port.md`.

## SharpnessSkin sampled arithmetic

`SharpnessWithMask.frag/.vert` and `SimpleGauss.frag/.vert` retain the original plaintext bytes. Their native program bindings are 136 and 34. `source-manifest.json` records all four hashes and the verified Count468→factor4.68, Threshold/255 and Radius mappings. The constant-area FixedSize rule is documented; no production resize/grid adapter is inferred.

`generator/graph/skin_sharpness.h` implements the original nine supplied samples and center-alpha Gaussian, followed by the separately sampled non-fetch `MASK_R` unsharp math. It preserves the positive amount gate, threshold residuals, clamp-before-mix and source alpha, without an added final clamp. The standalone `tests/readable` project registers CPU/CUDA/OpenCL contracts and incrementally verifies the original shader hashes.

Original GL sharpening matched all three backends within1.2e-7. Gaussian arithmetic matched exactly when supplied the same actual GL samples; ideal bilinear samples differed from hardware filtering on the test fixture, so sampler/resize equivalence is explicitly unproven. This component is not used by the production graph and adds no control. Details: `docs/plans/pixcake-skin-sharpness-port.md`.

`teeth-whiten.rgb` and `teeth-bright.rgb` are the original 512×512 RGB atlases selected by `TeethWhitenV3/effect.json`. Their SHA-256 values are `1c783ab2b335b8d036c77ce99347c18b73d0fc4b92edb3a39471210c339ba2ed` and `112f2d16c36cfdfda00e902d7467820b0fd175b14b10f5c80ef611b21fb8a6f7`. `WhitenTeethV3.frag` preserves the original two-stage Whiten→Bright arithmetic for the verified gray-fuse-disabled/soft-light-zero configuration. The project supplies its current teeth semantic mask and explicitly normalized master/child weights; original host dispatch, 109/110 binding and ROI are not certified. These two atlases are also embedded constants and verified byte-for-byte by the generated host-stub gate. Scope and actual CPU/CUDA/RAW validation: `docs/plans/pixcake-teeth-whiten-port.md`.
