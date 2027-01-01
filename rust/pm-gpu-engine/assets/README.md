# Measured transfer tables

`native-ei-ek.f32le` stores 514 little-endian IEEE 754 binary32 values.
Samples 0–256 hold inverse contrast `ei`. Samples 257–513 hold forward contrast
`ek`. Each 257-sample table includes endpoints 0 and 1 and uses clamped linear
interpolation over 256 intervals.

The [S4 curve atlas](../src/passes/skin_tone/curve_asset.rs),
[S5 tone pass](../src/passes/s5_tone_local/luts.rs) and
[color uniform code](../src/uniforms/color.rs) embed the same measurements.
Global color adjustment uses min/max hue-preserving remapping. Vignette samples
each channel independently.

The samples came directly from the historical `graph/native_lut_data.h` tables.
The 2,056-byte asset has SHA-256
`e4caadc01f7929160b535d2c644a4cd5520294d19c6820cffb5d875335173417`.
See [portrait LUTs](luts/README.md) for the separate color atlases and curves.
