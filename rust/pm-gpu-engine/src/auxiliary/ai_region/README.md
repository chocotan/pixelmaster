# GPU AI regions and owned tensors

`pm_gpu_engine::aux::ai_region` prepares regional inputs, transfers f32 tensors
and converts supported outputs into image or tensor artifacts. The caller
selects the crop, owns the model session, reserves memory and publishes results.

## Preparing and publishing an artifact

1. Create a `HostTensorBridge` for a `SourceEpoch`. Call `begin(transaction)`
   to obtain an `AiTicket`.
2. Build a `PreparePlan::new(transaction, rgba_descriptor, sampling)` and reserve
   its `resource_plan().total_bytes`. Pass the plan, ticket and source buffer
   to `bridge.prepare`. LaMa also requires a mask and its descriptor.
3. Pass the resulting `OwnedPreparedAiInput` to `bridge.execute` with a
   caller-owned `OwnedModelExecutor`. An executor validates the input before
   borrowing `bundle.nchw(slot)` or `bundle.slot(slot)`. It can return outputs
   through `OwnedTensorBundle::pack` or provide a checked descriptor and
   `Arc<[f32]>` to `OwnedTensorBundle::new`.
4. For a supported output, build `PostprocessPlan::new(transaction, &output)`,
   reserve the plan and call `bridge.postprocess`. Check the GPU error scope
   and device status before committing.
5. Call `bridge.commit(&ticket, artifact)` under the caller’s publication guard.
   If installation is deferred, recheck the source epoch under that guard.

The bridge validates request IDs, source and analysis revisions, tensors,
auxiliary revisions and transforms. It accepts eight live tickets and keeps
64 finished IDs to reject replay. Cancelling a ticket, replacing the source or
submitting a newer AI revision can invalidate pending work. Inference and
readback run outside the bridge lock.

## Pixel and tensor contracts

`TensorModel::input_extent()` returns width and height. Image tensors have
shape `[1,3,H,W]` in RGB order. Each slot starts at a 64-byte aligned offset
in the payload. The underlying allocation has natural f32 alignment. Inputs
and published tensor artifacts must contain finite values.

| Model | Input width × height | Behavior in this module |
|---|---:|---|
| SCRFD | 640 × 640 | Normalize RGB and return finite detection tensors for the caller to decode |
| Landmark | 192 × 192 | Preserve RGB byte values in f32 and return finite landmark tensors |
| Pose | 192 × 256 | Normalize RGB and return finite pose tensors |
| FaceParser | 512 × 512 | Read the first 22 classes of finite 22- or 26-channel logits and return a hard RGBA semantic mask |
| BodyParser | 768 × 1024 | Apply separable Triangle resampling and ImageNet normalization to the selected crop |
| LaMa | 512 × 512 | Prepare the RGB image in slot 0 and a one-channel mask in slot 1. Restore the patch at output size |
| RawNindBayer | 512 × 512 | Validate owned four-plane inputs. Pixel preparation and camera RGB output belong to `aux::raw_denoise` |

`CropPlan` samples tight linear f32 RGBA at output pixel centers using the
supplied affine, bilinear interpolation and clamped edges. It converts the
result to packed sRGB RGBA8. The caller composes any repair patches first.

`Sampling::Letterbox` takes a rendered RGBA8 crop and retains the affine as
metadata. BodyParser uses the full rectangular model grid, a vertical f32
pass and horizontal rounding to U8 before normalization. `Sampling::Affine`
directly samples packed RGB with a black exterior for Landmark and Pose and
clamped edges for SCRFD and FaceParser. BodyParser and LaMa reject direct
affine sampling.

The independent BodyParser skin-mask postprocessor accepts a single finite
`[1,29,512,384]` tensor in slot 0. It samples logits before argmax using the
clamped `+1.5` pixel convention, feathers the skin mask with a chamfer
distance and applies a chroma gate. Supply the original RGBA crop at the
requested output extent. The application’s dual-head BodyParser also returns
`[1,4,512,384]` task logits. Its complete output requires the dedicated
application postprocessor. Passing that bundle to this single-head API fails
validation.

LaMa accepts predictions in the 0–255 range. Restoration uses the rounded
letterbox rectangle, nearest prediction sampling and a 9×9 feather. RGB
changes stay inside the mask. Cumulative alpha retains earlier coverage.

## Memory budget

`ResourcePlan` includes a 96-byte uniform, operation-owned buffers, staging
and host copies. The caller separately budgets borrowed source buffers,
expanded masks, retained patches, model sessions and concurrent work.
Readback is synchronous.

Use `B` for tensor bytes, `S` for four bytes per logits pixel, `D` for four
bytes per output pixel and `A` for the artifact byte length.

| Operation | GPU bytes | Staging | Host peak |
|---|---:|---:|---:|
| Standard preparation | B + 96 | B | 2B |
| Body preparation | B + source_width × 1024 × 12 + 96 | B | 2B |
| Body skin mask | B + S + 2D + 16 + 96 | D | 2D + 2A |
| Face mask | B + S + D + 96 | D | 2D + 2A |
| LaMa restoration | B + D + 96 | D | 2D + 2A |
| Affine crop | D + 96 | D | 2D |
| Finite tensor copy | 2B + 96 | B | 2B |

Auxiliary mask descriptors use one U8 channel. Each GPU mask sample occupies
one u32. RGBA8 buffers use one packed u32 per pixel.

## Existing checks

Run `cargo test -p pm-gpu-engine --test ai_region` from the repository root to validate
tensor contracts, ticket handling and all six WGSL modules with Naga.
On a GPU host, append `-- --ignored` to exercise uploads, readback, resource
limits, cancellation and stale commits. These checks use synthetic tensors.
They do not load model weights or establish end-to-end image quality.
