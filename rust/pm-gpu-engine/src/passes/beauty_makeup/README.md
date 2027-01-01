# S6 portrait display pass

The [main shader](../../shaders/s6_cosmetics.wgsl) applies teeth whitening and
brightness, eye brightening, optional eye lighting, sclera redness reduction,
eye and lip cosmetics, lower-eyelid shading and face contour in that order.
When no operation changes the display RGB, the shader copies the input pixel.

## Input and output domains

| [Boundary](domain.rs) | Input | Main output | Transfer |
|---|---|---|---|
| `LegacyLinearF16` | Linear RGBA16Float | Linear RGBA16Float | Encode on entry, decode and restore HDR excess once on exit |
| `LegacyLinearF32` | Linear RGBA32Float | Linear RGBA16Float | Same linear path and nearest-even F16 storage |
| `NativeDisplaySrgbF32` | Display-sRGB RGBA32Float | Display-sRGB RGBA32Float | S5 supplies bounded display RGB and independent R32F headroom for S7 |

`MakeupPass::new` uses the linear path. Select
`MakeupPass::new_native_display_srgb_f32` explicitly for HDR display input.
The display pass borrows the creating context and checks the actual device
before binding resources. It preserves straight alpha bit-for-bit. The
[pipeline](pipeline.rs) compiles `main`, `probe_before_red` and
`probe_after_red` for each domain. The two diagnostic outputs use F32.

## Source masks and selection

[MakeupInputs](mod.rs) supplies the selected source RGBA8 face mask,
S1 normalized source coordinates in RGBA32Float, poses and any required
semantic bank. Dense banks carry four lanes of 17 U8 channels. The sparse
ROI1 representation supports up to 50 owners. [Validation](validation.rs)
checks selection, required inputs, texture formats and device limits.
Contour and stereo controls require appropriate pose data. Teeth coverage
comes from the semantic mask.

[Eye assets](eyes.rs) associate each 200 × 200 RGBA8 catchlight plane with
its source rectangle and owner. The bank supports two eyes per person.
Optional lower-eyelid curves follow the active mask bytes. Skin coverage is
restricted to the curve's owner and excludes the eye aperture. The separate
[eye lighting mesh](eye_mesh.rs) uses its own material and selection data.

Identity controls alias the input. A verified empty mask can also bypass
work when eye lighting is inactive. Missing required inputs return an error.
`MakeupNode::cache_key` includes boundary, extent and producer revision.
Include source, geometry, semantic, selection and eye material changes in
the relevant producer revisions. [Tiled export](tile/mod.rs) uses global
coordinates, the actual source window and `MakeupTileProducerKey`.

## Allocation and submission

1. Build [MakeupResourcePlan::for_boundary](resources.rs). An active pass
   dispatches once. `required_texture_bytes()` includes the output and
   temporary images. Output costs 16 bytes per pixel for display F32 and
   8 for linear F16. A bypass requires zero additional image bytes.
2. Acquire the planned keys and layer counts from the shared pool. Upload
   the 8,192-byte curve and Gaussian table and the 131,072-byte contour
   texture once per allocation. Two 1 × 1 placeholders preserve the
   catchlight bindings. Account separately for source images, geometry,
   masks, eye storage, staging and LUT residency.
3. Submit S4 work and release its node before mutating the registry for S6.
   Prepare S6, encode, submit, then drop the node before the next mutation.
   The node borrows its LUTs through submission.

The [LUT registry](../../../assets/luts/README.md) stores up to ten distinct
64³ RGB atlases in a single 7,864,320-byte bank. The shader interpolates the
original atlas bytes. This bank shares one 8 MiB limit and one external pool
reservation with the S4 cubes and curve buffer.

## Checks and numerical bounds

Run the existing checks from the workspace root with

```sh
cargo test --locked -p pm-gpu-engine --test makeup --test makeup_native_f32 \
  --test makeup_tiled --test shaders --test luts
```

Ignored comparisons need a selected GPU and, where indicated, saved fixtures.
The [saved linear comparisons](../../../tests/makeup/parity.rs) check exact
alpha, a display error of at most 1 LSB and RGB PSNR of at least 52 dB.
They bound pre-redness gamma error at `5e-5`. The byte-quantized redness
checkpoint permits `1/255 + 2e-6` gamma error and a decoded linear error up to
`D(1) - D(254/255) + 5e-6`, where `D` is sRGB decoding. The downstream
comparison uses the saved injected reference and a linear bound of `2/1024`.
Cases without redness correction also apply that bound to the final frame.
