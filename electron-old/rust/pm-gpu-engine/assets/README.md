# S7 measured transfer tables

`native-ei-ek.f32le` contains 514 little-endian IEEE 754 binary32 values:

- samples 0–256: inverse-contrast `ei`;
- samples 257–513: forward-contrast `ek`.

Both tables have 257 samples, including endpoints 0 and 1. Sampling is clamped linear interpolation on a 256-interval grid. Global color adjustment uses min/max hue-preserving remapping; vignette uses independent per-channel sampling. These two behaviors must remain distinct.

The data was copied without fitting from the repository's measured `graph/native_lut_data.h` tables. The provenance script is `ml/tools/migrate_wgpu_color_luts.py`; it needs the historical Halide tree only when regenerating this asset. The GPU crate has no runtime or compile-time dependency on that tree.

SHA-256: `e4caadc01f7929160b535d2c644a4cd5520294d19c6820cffb5d875335173417`.
