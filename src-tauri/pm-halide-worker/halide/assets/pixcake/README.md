# Skin whitening color atlas

`skin-whiten.rgb` contains the original RGB pixels selected by `SkinAdjust/effect.json` → `WhitenPath: whiten.png` from the user-supplied `pixcake_2.zip`.

- 512×512×3 bytes, RGB interleaved, PNG file row order.
- 8×8 tiles of 64×64 texels encode a 64³ color cube.
- R/G locate a texel inside each tile; B selects the two adjacent tiles for interpolation.
- Pixel SHA-256: `a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad`.

`SkinAdjustV2.frag` preserves the original plaintext shader used to define the port's sampling and blend contract. `source-manifest.json` records the archive member, encoded image, PNG and pixel hashes. No decoder secrets are included.

CMake pins the size/hash and rechecks them when the asset changes, including incremental builds. The generator reads the RGB bytes into a planar Halide constant Buffer; AOT embeds it in each applicable worker. Runtime does not open this path or add another renderer/AI runtime. The asset is a color lookup table, not a neural-network model.

Only `SKIN_WHITEN` is enabled by this port. Optional `SKIN_GREY` and other shader branches are not silently enabled. Scope and validation: `docs/plans/pixcake-skin-whiten-port.md`.
