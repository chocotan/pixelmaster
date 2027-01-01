# Portrait controls in the GPU graph

The [parameter adapter](../wgpu_pack_portrait.rs) maps a validated recipe
to S3 beauty, S4 skin tone and S6 eye, teeth and cosmetic controls. S5 tone
and local color sit between S4 and S6. The SDK resolves model stages before
submitting these native controls.

- S3 uses the selected portrait masks and an optional face and body atlas.
  Moisture precedes high and low frequency smoothing. A protected face can
  retain coverage for other effects while rejecting smoothing writes.
- S4 uses statistics computed from the source, before geometry and beauty.
  Skin translucency can use a separate brightness mean for each sufficiently
  sampled face. Shared pixels keep the global mean.
- S6 takes pose and coverage from the same analysis revision. Each eye has
  its own light transform. This is separate from eye whitening.

The GPU retains host copies for recovery after trimming. New resource
versions are published only after validation. Each node borrows the shared
LUT registry through submission. The packed S6 bank accepts makeup and
teeth atlases, while S4 binds 3D textures. Both use the same 8 MiB budget.

[Selected face masks](../../../../pm-gpu-engine/src/sidecars/portrait.rs)
carry the active face identity. A failed selection or analysis upload cannot
replace the accepted preview. The [SDK upload transaction](../../../../pm-sdk/src/pipeline/analysis_upload.rs)
tracks which writes need restoration before the next draw.
