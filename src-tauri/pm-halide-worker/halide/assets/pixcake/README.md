# Original skin whitening and ruddy color atlases

`skin-whiten.rgb` contains the original RGB pixels selected by `SkinAdjust/effect.json` → `WhitenPath: whiten.png` from the user-supplied `pixcake_2.zip`.

- 512×512×3 bytes, RGB interleaved, PNG file row order.
- 8×8 tiles of 64×64 texels encode a 64³ color cube.
- R/G locate a texel inside each tile; B selects the two adjacent tiles for interpolation.
- Pixel SHA-256: `a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad`.

`skin-ruddy.rgb` contains the already verified original pixels selected by `SkinAdjust/effect.json` → `RuddyPath: ruddy_new.png`. It uses the same dimensions, interleaved row order and cube layout. Pixel SHA-256: `fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0`. This integration copies only the existing raw RGB asset; it performs no decoding or native analysis.

`SkinAdjustV2.frag` preserves the original plaintext shader used to define the port's sampling and blend contract. `source-manifest.json` records the archive member, encoded image, PNG and pixel hashes. No decoder secrets are included.

CMake pins the size/hash and rechecks them when the asset changes, including incremental builds. The generator reads each atlas into a planar Halide constant Buffer; AOT embeds both in each applicable worker. Runtime does not open this path or add another renderer/AI runtime. The asset is a color lookup table, not a neural-network model.

The original `SKIN_WHITEN` and `SKIN_RUDDY` blocks run consecutively in normalized sRGB, using the same skin coverage and independent strict `mask * amount > 0.001` gates. There is no byte quantization, linear conversion or face brightening between them. The final result converts to linear once, retains HDR excess once, then receives existing face brightening. Both inactive gates preserve the original linear input exactly. Optional `SKIN_GREY` and other shader branches are not enabled.

`tests/skin_color_contract.cpp` checks every ruddy cube node and the complete chain against an independent normalized GL sampler, including order, thresholds, masks, alpha and fuzz samples. `engine/tests/halide_skin_whiten_contract.rs` also checks actual worker output when `PM_HALIDE_WORKER` is supplied. Whitening scope and validation: `docs/plans/pixcake-skin-whiten-port.md`.
