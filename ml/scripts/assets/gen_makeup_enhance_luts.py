#!/usr/bin/env python3
"""PixelMaster 7.1 original display-RGB LUTs (§3.2) and interim affine masks.

All binary assets are outputs only. The JSON manifest retains unrelated entries.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[3] / "rust/pm-gpu-engine/assets/luts"
VERSION = "1.0.0"


def tables():
    # Build directly in atlas order: x = 64*(b%8)+r, y = 64*(b//8)+g.
    y, x = np.indices((512, 512))
    c = np.stack((x % 64, y % 64, 8 * (y // 64) + x // 64), axis=-1) / 63.0
    r, g, b = np.split(c, 3, axis=-1)
    Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    C = c - Y
    W = 4 * Y * (1 - Y)
    T = 4 * c * (1 - c)
    R = np.maximum(r - (g + b) / 2, 0)

    def S(k):
        return Y + k * C

    yield "eyebrow-lut", c - .17 * T * (1.15 - .3 * c)
    yield "eyebrow-dodge", c + .115 * (1 - c) + .014 * T
    yield "eyeshadow-lut", .82 * S(1.32) - .02 * W
    yield "eyeshadow-dodge", S(.69) + .075 * W * (1 - Y) + W * (.018, 0, 0)
    yield "eye-sat-pos", S(1 + .38 * W)
    yield "eye-sat-neg", S(1 - .47 * W) + W * (.006, 0, -.009)
    yield "eye-luma-pos", c + .075 * T + .035 * (1 - c)
    yield "eye-luma-neg", c - .07 * T - .035 * c
    depth = np.concatenate((.15 * R, np.full_like(R, .045), np.full_like(R, .032)), axis=-1)
    yield "lip-master", S(1.22) + (1 - Y)**2 * (.145, 0, 0) - W * depth
    yield "lip-dodge", S(.60) + .047 * W + W * (.018, .016, .024)
    yield "lip-sat-pos", S(1 + .31 * W)
    yield "lip-sat-neg", S(1 - .46 * W) + W * (.024, .008, -.012)
    yield "lip-luma-pos", c + .066 * T
    yield "lip-luma-neg", c - .066 * T


def affine_masks():
    """Original soft lobes in normalized face/eye ROIs until mesh materials land."""
    y, x = np.indices((128, 128)) / 127.0

    def lobe(cx, cy, rx, ry):
        t = np.maximum(0, 1 - ((x - cx) / rx)**2 - ((y - cy) / ry)**2)
        return t * t * (3 - 2 * t)

    light = .30 * lobe(.45, .29, .18, .15) + .42 * lobe(.45, .53, .05, .17)
    shade = np.zeros_like(light)
    for side in (-1, 1):
        light += .32 * lobe(.45 + side * .22, .55, .14, .08)
        shade += .36 * lobe(.45 + side * .29, .65, .13, .17)
        shade += .24 * lobe(.45 + side * .065, .55, .04, .12)
    lid = lobe(.5, .40, .44, .24)
    left, right = lobe(.25, .40, .23, .18), lobe(.75, .40, .23, .18)
    return np.stack((light, shade, lid, lid, 1 - left, .65 * lid, 1 - right, .65 * lid), axis=-1)


def main():
    path = OUT / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assets = {a["name"]: a for a in manifest.pop("assets")}

    def emit(name, values, kind, order):
        data = np.floor(255 * np.clip(values, 0, 1) + .5).astype(np.uint8).tobytes()
        digest = sha256(data).hexdigest()
        (OUT / name).write_bytes(data)
        cube = kind == "cube"
        assets[name] = dict(
            name=name, kind=kind, bytes=len(data), source_shape=list(values.shape),
            encoding="normalized-sRGB" if cube else "normalized-byte-data",
            gpu_edge=64 if cube else None, order=order, sha256=digest,
            source=Path(__file__).name, version=VERSION, license="project-original",
            author="PixelMaster", transform="none",
        )
        if cube:
            print(f"{digest}  {name}")

    for role, values in tables():
        emit(role + ".rgb", values, "cube", "atlas x=(b%8)*64+r, y=(b/8)*64+g; RGB interleaved")
    emit("portrait-contour-maps.bin", affine_masks(), "contour",
         "interleaved: white/black face alpha, L/R lid, L luma/alpha, R luma/alpha")
    manifest["source_bytes_total"] = sum(a["bytes"] for a in assets.values())
    manifest["cube_rgba_gpu_bytes_total"] = sum(4 * a["gpu_edge"]**3 for a in assets.values() if a["kind"] == "cube")
    header = ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in manifest.items())
    rows = ",\n".join("    " + json.dumps(a, sort_keys=True) for a in assets.values())
    path.write_text('{\n' + header + ',\n  "assets": [\n' + rows + '\n  ]\n}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
