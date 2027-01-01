#!/usr/bin/env python3
"""Generate the project-original PMUV v1 base atlas.

No asset inputs are needed. Pillow only renders the inspection sheet.
The loader derives the oriented atlas once in rust/pm-ai/src/warp/uv_mesh/
atlas/oriented.rs. The canonical positions, reference measurements and all
16 displacement grids share one transform. PMUV v1 identifies the file format.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


QA = Path(__file__).resolve().parents[2] / 'qa/face_uv_atlas_clean'
HEADER = struct.Struct('<4s4I')
GRID = struct.Struct('<5H3f')
N = 280
SIZE = np.array([1000., 1500.])  # atlas.rs REFERENCE_SIZE, in pixels, independent of N
RADII = np.array([310., 440.])  # Original half-width and half-height before the five rings
# This isotropic basis belongs to the serialized v1 template. Changing it
# alone would desynchronize the ring extent, normalized UVs and grid units.
RINGS = np.array([0, 1, 1, 0, 2, 2, -2, 2], dtype='<f4')
NAMES = ('VFaceLeftPos', 'VFaceLeftNeg', 'VFaceRightPos', 'VFaceRightNeg',
         'ShortFacePos', 'ShortFaceNeg', 'ChinTuckPos', 'ChinTuckNeg',
         'PhiltrumPos', 'PhiltrumNeg', 'MidFacePos', 'MidFaceNeg',
         'LowerFacePos', 'LowerFaceNeg', 'MouthMPos', 'FaceLift')
GAINS = [1.] * 14 + [.7, 1.5]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def facial_points():
    """Frontal anatomy in half-width/half-height units, in live expansion order."""
    p = np.zeros((526, 2))
    t = np.linspace(0, 1, 5)
    brow = np.column_stack((.81 - .65*t, -.26 - .085*np.sin(np.pi*t)))
    a = np.arange(16) * np.pi / 8
    for side, b, eye, wing in [(-1, 0, 20, 60), (1, 10, 37, 67)]:
        p[b:b+10] = np.vstack((brow, [.12, -.236], brow[:0:-1] + [0, .048])) * [side, 1]
        p[eye:eye+16] = np.column_stack((side*(.43 + .23*np.cos(a)), -.075 - .068*np.sin(a)))
        p[eye+16] = [side*.43, -.075]
        p[wing:wing+5] = np.column_stack((side*(.095 + .16*t**2), -.065 + .30*t))
        p[wing+5:wing+7] = [[side*.205, .269], [side*.12, .256]]
    p[54:60, 1] = [-.236, -.11, .01, .12, .22, .29]  # glabella through subnasale

    # Upper lip with paired peaks, lower lip and a slightly open inner loop.
    u = np.linspace(-1, 1, 11)
    p[74:85, 0] = .39*u
    p[74:85, 1] = .49 - (1-u*u)*(.052 + .027*np.exp(-((u*u-.09)/.09)**2))
    u = np.linspace(1, -1, 13)[1:-1]
    p[85:96] = np.column_stack((.39*u, .49 + .095*(1-u*u)))
    a = np.arange(12)*np.pi/6
    p[96:108] = np.column_stack((-.317*np.cos(a), .495 - .021*np.sin(a)))
    u = np.linspace(-1, 1, 7)
    p[108:115] = np.column_stack((.3225*u, .358 + .012*u*u))

    # 33 jaw samples (including temples) and 23 crown samples (excluding temples).
    a = np.r_[np.linspace(0, np.pi, 33), np.linspace(np.pi, 2*np.pi, 25)[1:-1]]
    p[115:171] = np.column_stack((-np.cos(a), np.sin(a)))
    for start, temple, step, eye, wing, arc, corner in [
        (171, 115, 1, 20, 61, 108, 74), (191, 147, -1, 37, 68, 114, 84)
    ]:
        jaw = p[temple + step*np.arange(10)]
        p[start] = (jaw[0] + p[eye])/2
        i = start + 1
        for k, count in enumerate((5, 4, 3, 3)):
            p[i:i+count] = np.linspace(jaw[2+k], p[wing+k], count+2)[1:-1]
            i += count
        p[i:i+2] = np.linspace(jaw[7], p[arc], 4)[1:-1]
        p[i+2:i+4] = np.linspace(jaw[9], p[corner], 4)[1:-1]

    for row in range(2):
        left = p[189+row]
        bend = p[128] + (row+1)*(p[93]-p[128])/3
        half = np.array([left, (left+bend)/2, bend, (bend+[0, .86-.14*row])/2])
        p[211+7*row:218+7*row] = np.vstack((half[1:], [0, .86-.14*row], half[:0:-1]*[-1, 1]))
    i = 225
    for row, count in enumerate((5, 7, 9)):
        x, y = p[154-2*row]
        u = np.linspace(-1, 1, count+2)[1:-1]
        p[i:i+count] = np.column_stack((x*u, y + (-.81 + .19*row - y)*(1-u*u)))
        i += count
    for k in range(5):
        p[246+56*k:302+56*k] = p[115:171]*(1.1 + .1*k)
    return p * RADII


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def triangulate(points):
    """Bowyer-Watson on the convex face, then stitch corresponding contour edges."""
    n = 246
    xy = np.vstack((points[:n]/1000, [[-16, -8], [16, -8], [0, 16]]))
    tris = np.array([[n, n+1, n+2]])
    for i, q in enumerate(xy[:n]):
        a, b, c = (xy[tris] - q).transpose(1, 0, 2)
        # Fixed insertion order breaks cocircular ties in favor of existing edges.
        det = ((a*a).sum(1)*cross(b, c) + (b*b).sum(1)*cross(c, a)
               + (c*c).sum(1)*cross(a, b))
        bad = det > 1e-14
        boundary = {}
        for v0, v1, v2 in tris[bad].tolist():
            for u, v in ((v0, v1), (v1, v2), (v2, v0)):
                if (v, u) in boundary:
                    del boundary[v, u]
                else:
                    boundary[u, v] = None
        tris = np.vstack((tris[~bad], [(u, v, i) for u, v in boundary]))
    mesh = tris[(tris < n).all(axis=1)].tolist()
    inner = 115
    for outer in range(246, 526, 56):
        for j in range(56):
            k = (j+1) % 56
            mesh.extend([[inner+j, inner+k, outer+j], [outer+j, inner+k, outer+k]])
        inner = outer
    return np.asarray(mesh, dtype='<u2')


def references(uv, tris):
    xy = uv.astype(float)*SIZE
    # for_scale expands the same contour about the nose tip (lm194[57]),
    # whereas the live mesh expands it about the face center.
    for k in range(1, 6):
        xy[246+56*(k-1):246+56*k] = xy[115:171] + .1*k*(xy[115:171]-xy[58])
    a, b, c = xy[tris].transpose(1, 0, 2)
    area = cross(b-a, c-a)/2
    dist = np.linalg.norm(xy-xy[55], axis=1)
    dist[55] = 1.  # Positive file placeholder. The live mesh inherits both scales from 54.
    require(np.all(area > 0) and np.all(dist > 0), 'degenerate scale reference')
    return 1/np.sqrt(area), 1/dist


def head_factors():
    # HeadNarrow 222: jaw k=0..16, then 7 right-to-left forehead anchors.
    # Profile poses expand the occluded far-side outer boundary up to ~4.5x so Subdiv2D rings never crowd the face.
    ang = np.r_[np.linspace(0, np.pi, 17), np.linspace(np.pi, 2*np.pi, 9)[1:-1]]
    x, y = -np.cos(ang), np.sin(ang)
    neutral = (1.58 + 0.20 * (x * x) * (y >= -0.2)
               + 0.08 * np.exp(-((ang - np.pi / 2) / 0.25) ** 2)
               - 0.08 * np.clip(-y, 0.0, 1.0))

    def circ_dist(a, c):
        return (a - c + np.pi) % (2.0 * np.pi) - np.pi

    left_prof = (1.44 + 3.12 * np.exp(-0.5 * (circ_dist(ang, np.pi - 0.12) / 0.42) ** 2)
                 + 0.12 * np.exp(-0.5 * (circ_dist(ang, 0.20) / 0.50) ** 2))
    right_prof = (1.44 + 3.12 * np.exp(-0.5 * (circ_dist(ang, 0.12) / 0.42) ** 2)
                  + 0.12 * np.exp(-0.5 * (circ_dist(ang, np.pi - 0.20) / 0.50) ** 2))
    return np.stack((neutral, left_prof, right_prof))


def fields():
    """Backward offsets at texel centers in PMUV reference frame (FW=620px):
    positive dy lifts content, negative left dx narrows."""
    t = (np.arange(N) + 0.5) / N - 0.5
    x, y = np.meshgrid(t * SIZE[0] / RADII[0], t * SIZE[1] / RADII[1])
    radius = np.hypot(x, y)

    def bump(cx, cy, rx, ry):
        r = np.hypot((x - cx) / rx, (y - cy) / ry)
        return 0.5 * (1.0 + np.cos(np.pi * np.minimum(1.0, r)))

    def rising(t, lo, hi):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((t - lo) / (hi - lo), 0.0, 1.0))

    def radial_outer(r_start, r_end):
        u = np.clip((radius - r_start) / (r_end - r_start), 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * u))

    def vector(dx, dy):
        return np.stack(np.broadcast_arrays(dx, dy), axis=-1) / SIZE

    # Slots 0..3: follow the jaw arc. Widening covers a shorter, more lateral
    # segment than narrowing. Keep the chin centre and mouth corners stationary.
    angle = np.arctan2(y, np.abs(x))
    lip_clearance = np.hypot((np.abs(x) - .39) / .16, (y - .49) / .14)
    jaw_support = rising(lip_clearance, .75, 1.5)
    for side in (-1, 1):
        for sign, center, span, start, dx, dy in (
            (1, 1.10, .485, .585, 6.3, 16.1),
            (-1, 1.035, .43, .685, 6.95, 13.3),
        ):
            along = 1.0 - rising(np.abs(angle - center), .04, span)
            across = rising(radius, start, .96) * radial_outer(.978, 1.172)
            w = sign * along * across * rising(side * x, .045, .15) * jaw_support
            yield vector(side * dx * w, dy * w)

    # Slots 4..5: both directions carry the mouth and jaw together, with more
    # lateral taper on shortening. Start below the lower eyelids even after blur.
    side_y = y - .21 * rising(np.abs(x), .25, .98)
    mid = rising(side_y, .04, .50)
    low = rising(side_y, .40, 1.)
    sides = np.tanh(x / .27) * rising(np.abs(x), .06, .47) * rising(y, .23, .70)
    # A broad lift carries the lateral cheek, while lengthening tapers
    # towards a narrower central section below the jaw.
    chin = np.hypot(.62 * x, y)
    up = radial_outer(1.31, 1.49) * (1.0 - rising(chin, 1.02, 1.48))
    yield vector(8.0 * sides * up, (9.6 * mid + 10.1 * low) * up)
    lower = rising(y, .39, 1.0)
    down = radial_outer(1.21, 1.495) * (1.0 - rising(np.abs(x), .4, 1.035))
    jaw_sides = rising(np.abs(x), .5, .9) * radial_outer(.98, 1.2)
    dx = np.tanh(x / .27) * rising(y, .04, .34) * (6.9 * jaw_sides + 1.4 * down)
    yield vector(-dx, -(9.1 * mid + 10.3 * lower) * down)

    # Slots 6..7: backward sampling places peak contraction on the inner jaw
    # and peak extension on the outer jaw, well below the mouth.
    jaw_width = 1.0 - rising(np.abs(x), .32, 1.06)
    jaw_up = rising(y, .565, .91) * radial_outer(.94, 1.32) * jaw_width
    jaw_down = rising(y, .564, 1.095) * radial_outer(1.107, 1.31) * jaw_width
    yield vector(0., 27.5 * jaw_up)
    yield vector(0., -29.5 * jaw_down)

    # Slots 8..11: the philtrum starts at the nose base and the mid-face starts
    # on the bridge. Compensate the scale from v55 to keep the chin moving.
    band = 1.0 - rising(np.abs(x), .85, 1.2)
    shelf = np.hypot(.79 * x, y)
    philtrum_y = y - .29 * rising(np.abs(x), .28, .9)
    bridge_y = y - .095 * rising(np.abs(x), .30, .88)
    for anatomy, start, up, down, top, bottom in (
        (philtrum_y, .28, .45, .48, 14.0, 16.3),
        (bridge_y, .045, .235, .25, 13.2, 15.5),
    ):
        drift = band * (top + (bottom - top) * rising(y, .36, 1.0))
        yield vector(0., drift * rising(anatomy, start, up) * (1.0 - rising(shelf, .91, 1.18)))
        yield vector(0., -drift * rising(anatomy, start, down) * (1.0 - rising(shelf, 1., 1.185)))

    # Slots 12..13: changing the lower third translates both lips and the jaw.
    # The shallow bilateral component tapers under the corners of the mouth.
    taper = 3.0 * np.tanh(x / .24) * bump(0., .595, 1.02, .275)
    upper = 10.0 * rising(philtrum_y, .27, .46) * band * (1.0 - rising(shelf, .918, 1.24))
    lower = 10.0 * rising(philtrum_y, .27, .48) * band * (1.0 - rising(shelf, 1.03, 1.30))
    yield vector(taper, upper + 17.0 * jaw_up)
    yield vector(-taper, -lower - 18.5 * jaw_down)

    # Slot 14 (MouthMPos, gain=0.7): central upper-lip tubercle pull DOWN (-dy) + Cupid peaks & corners lift UP (+dy).
    tubercle = bump(0.0, 0.458, 0.117, 0.138)
    cupid_l, cupid_r = bump(-0.18, 0.435, 0.11, 0.055), bump(0.18, 0.435, 0.11, 0.055)
    corner_l, corner_r = bump(-0.37, 0.522, 0.165, 0.148), bump(0.37, 0.522, 0.165, 0.148)
    yield vector(3.7 * (corner_l - corner_r), -9.8 * tubercle + 2.8 * (cupid_l + cupid_r) + 5.25 * (corner_l + corner_r))

    # Slot 15 (FaceLift, gain=1.5): broad sweeping jawline ribbon from upper cheek through
    # jaw angle and lower mandible, zero on organs, tight outer-ring dy falloff (ring 3..5 = 0).
    def smoothstep(e0, e1, val):
        u = np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    jaw = np.arctan2(y, np.abs(x)) * (2.0 / np.pi)
    arc_rise = smoothstep(-0.06, 0.64, jaw)
    arc_fall = 1.0 - smoothstep(0.72, 1.00, jaw)
    arc = (arc_rise ** 0.72) * (arc_fall ** 0.68)
    arc = arc / arc.max()
    depth_in = smoothstep(0.62, 1.00, radius)
    depth_out_x = 1.0 - smoothstep(0.98, 1.36, radius)
    depth_out_y = 1.0 - smoothstep(0.96, 1.30, radius)
    mouth_r = np.hypot(x / 0.46, (y - 0.49) / 0.15)
    mouth_keep = smoothstep(0.88, 1.28, mouth_r)
    eye_r = np.hypot((np.abs(x) - 0.43) / 0.30, (y + 0.075) / 0.14)
    eye_keep = smoothstep(0.95, 1.35, eye_r)
    organ_keep = mouth_keep * eye_keep
    wx = arc * depth_in * depth_out_x * organ_keep
    wy = arc * depth_in * depth_out_y * organ_keep
    yield vector(29.0 * np.tanh(x / 0.03) * wx, 13.4 * wy)


def build():
    points = facial_points()
    tris = triangulate(points)
    uv = (.5 + points/SIZE).astype('<f4')
    inv_area, inv_dist = references(uv, tris)
    blob = bytearray(HEADER.pack(b'PMUV', 1, len(uv), len(tris), len(NAMES)))
    blob.extend(RINGS.tobytes())
    blob.extend(tris.tobytes())
    for values in (uv, inv_area, inv_dist, head_factors()):
        blob.extend(values.astype('<f4').tobytes())
    for slot, field in enumerate(fields()):
        peak = np.abs(field).max(axis=(0, 1))
        scales = np.where(peak > 0, peak, peak.max()).astype('<f4') / 127
        q = np.rint(field/scales).clip(-127, 127).astype('i1')
        y, x = np.nonzero(q.any(axis=2))
        x0, y0 = x.min(), y.min()
        w, h = x.max()+1-x0, y.max()+1-y0
        blob.extend(GRID.pack(slot, x0, y0, w, h, *scales, GAINS[slot]))
        blob.extend(q[y0:y0+h, x0:x0+w].tobytes())
    return bytes(blob)


def stats(values):
    return dict(min=float(values.min()), max=float(values.max()), mean=float(values.mean()))


def validate(data):
    """Read as atlas.rs does, then enforce stricter candidate invariants including EOF."""
    require(HEADER.unpack_from(data) == (b'PMUV', 1, 526, 994, 16), 'PMUV v1 header')
    cur = HEADER.size

    def take(shape, dtype='<f4'):
        nonlocal cur
        arr = np.frombuffer(data, dtype, int(np.prod(shape)), cur).reshape(shape)
        require(np.isfinite(arr).all(), f'nonfinite value at block {cur}')
        cur += arr.nbytes
        return arr

    rings = take(8)
    tris = take((994, 3), '<u2')
    uv = take((526, 2))
    inv_area, inv_dist = take(994), take(526)
    factors = take((3, 24))
    require(cur == 16592, 'first grid offset')
    require(np.array_equal(rings, RINGS), 'ring coefficients')
    require(np.all((0 <= uv) & (uv <= 1)), 'UV bounds')
    for k, ring in enumerate(uv[246:].reshape(5, 56, 2)):
        expected = (uv[115:171]-.5)*(1.1+.1*k) + .5
        require(np.allclose(ring, expected, rtol=0, atol=2e-7), 'radial ring order')
    require(np.array_equal(np.unique(tris), np.arange(526)), 'triangle index range/coverage')
    a, b, c = (uv[tris]*SIZE).transpose(1, 0, 2)
    area = cross(b-a, c-a)/2
    require(np.all(area > 0), 'triangle winding')
    edges = np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    rim = np.arange(470, 526)
    expected = {tuple(sorted(edge)) for edge in zip(rim, np.roll(rim, 1))}
    require(counts.max() == 2 and set(map(tuple, unique[counts == 1])) == expected,
            'nonmanifold edge or unexpected boundary')
    for ref, target in zip((inv_area, inv_dist), references(uv, tris)):
        require((ref > 0).all() and np.array_equal(ref, target.astype('<f4')), 'scale reference')
    require((factors > 1).all() and np.array_equal(factors, head_factors().astype('<f4')),
            'HeadNarrow sector or pose order')
    report = dict(magic='PMUV', version=1, byte_order='little', bytes=len(data),
                  vertex_count=len(uv), triangle_count=len(tris), slot_count=16,
                  uv_min=uv.min(0).tolist(), uv_max=uv.max(0).tolist(),
                  triangle_area_px2=stats(area), boundary_edges=len(expected), rings=rings.tolist(),
                  ref_inv_sqrt_area=stats(inv_area), ref_inv_dist_v55=stats(inv_dist),
                  head_contour_factors=dict(feature=222, shape=[3, 24], **stats(factors)),
                  units='decoded q*scale over stored ROI before gain, blur and pose', slots=[])
    decoded = []
    for i, name in enumerate(NAMES):
        idx, x, y, w, h, sx, sy, gain = GRID.unpack_from(data, cur)
        cur += GRID.size
        require(idx == i and w and h and x+w <= N and y+h <= N, f'{name} ID/ROI')
        require(np.isfinite([sx, sy]).all() and min(sx, sy) > 0 and
                gain == float(np.float32(GAINS[i])), f'{name} scales/gain')
        field = take((h, w, 2), 'i1') * np.array([sx, sy])
        dx, dy = field.transpose(2, 0, 1)
        sign = -1 if name.endswith('Neg') else 1
        direction = '+dy / up' if sign > 0 else '-dy / down'
        if i < 4:
            require((dy*sign >= 0).all() and (dy*sign > 0).any(), f'{name} vertical sign')
            side = -1 if i < 2 else 1
            require((x+w <= N//2 if side < 0 else x >= N//2) and
                    (dx*sign*side >= 0).all() and dx.any(), f'{name} jaw side/sign')
            direction = ('-dx' if side*sign < 0 else '+dx') + ', ' + direction
        elif i in (4, 5, 12, 13):
            require((dy*sign >= 0).all() and (dy*sign > 0).any(), f'{name} vertical sign')
            require(2*x+w == N and np.array_equal(dx, -dx[:, ::-1]) and
                    np.array_equal(dy, dy[:, ::-1]) and (dx[:, :w//2]*sign <= 0).all()
                    and dx.any(), f'{name} bilateral taper')
            direction = ('L-dx R+dx, ' if sign > 0 else 'L+dx R-dx, ') + direction
        elif i < 14:
            require((dy*sign >= 0).all() and (dy*sign > 0).any(), f'{name} vertical sign')
            require(not dx.any(), f'{name} lateral drift')
        elif i == 14:
            require(2*x+w == N and np.array_equal(dx, -dx[:, ::-1]) and
                    np.array_equal(dy, dy[:, ::-1]) and dy.min() < 0 and dy.max() > 0,
                    f'{name} tri-lobe symmetry/sign')
            direction = 'center -dy / corners +dy'
        else:
            require((dy >= 0).all() and (dy > 0).any(), f'{name} vertical sign')
            require(2*x+w == N and np.array_equal(dx, -dx[:, ::-1]) and
                    np.array_equal(dy, dy[:, ::-1]) and (dx[:, :w//2] <= 0).all()
                    and dx.any(), f'{name} bilateral split')
            direction = 'L-dx R+dx, +dy / up'
        report['slots'].append(dict(index=i, name=name, gain=GAINS[i], roi=[x, y, w, h],
                                    scale=[sx, sy], dx=stats(dx), dy=stats(dy),
                                    magnitude=stats(np.hypot(dx, dy)), dominant_sign=direction))
        decoded.append(field)
    require(cur == len(data), 'trailing bytes')
    return report, uv, decoded


def preview(path, slots, uv, decoded):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new('RGB', (4*360, 4*420), '#edf1f5')
    title, label = ImageFont.load_default(size=19), ImageFont.load_default(size=15)
    palette = np.array([[14, 27, 48], [17, 93, 130], [22, 169, 161], [245, 198, 86], [241, 98, 72]])
    for slot, field in zip(slots, decoded):
        i = slot['index']
        tile = Image.new('RGB', (350, 410), 'white')
        draw = ImageDraw.Draw(tile)
        draw.text((13, 10), f"{i:02}   {slot['name']}", '#132b44', title)
        draw.text((338, 12), f"gain {slot['gain']:.1f}", '#0d7366', label, anchor='ra')
        mag = slot['magnitude']
        draw.text((13, 37), f"max {mag['max']:.6f}    mean {mag['mean']:.6f}", '#375474', label)
        x, y, w, h = slot['roi']
        canvas = np.zeros((N, N, 2))
        canvas[y:y+h, x:x+w] = field
        intensity = np.linalg.norm(canvas, axis=2)/mag['max']
        heat = np.stack([np.interp(intensity*4, np.arange(5), channel) for channel in palette.T], -1)
        # The lip peaks occupy only a few texels; show a labeled 4x crop there.
        zoom = 4 if i == 14 else 1
        origin = np.array([N//2, y+h//2]) - N//8 if i == 14 else np.zeros(2, dtype=int)
        ox, oy = origin
        crop = heat[oy:oy+N//zoom, ox:ox+N//zoom]
        tile.paste(Image.fromarray(crop.astype('uint8')).resize((320, 320)), (15, 60))
        scale = 320*zoom/N
        outlines = [(74, 96), (96, 108)] if i == 14 else [(115, 171), (20, 36), (37, 53), (74, 96)]
        for start, stop in outlines:
            line = [tuple(pt) for pt in (uv[start:stop]*N-origin)*scale + [15, 60]]
            draw.line(line + line[:1], '#7492a7')
        if i == 14:
            draw.text((27, 70), '4x lip detail', 'white', label)
        # Arrows show apparent motion (negative backward vector).
        stride = 3 if i == 14 else 14
        for row in range(y+h//2 % stride, y+h, stride):
            for col in range(x+w//2 % stride, x+w, stride):
                m = intensity[row, col]
                if m < .12:
                    continue
                v = -canvas[row, col]*SIZE
                unit = v/np.linalg.norm(v)
                normal = np.array([-unit[1], unit[0]])
                center = (np.array([col, row])+.5-origin)*scale + [15, 60]
                offset = unit*stride*zoom*(.2+.27*m)
                tip = center + offset
                base = tip - unit*4
                draw.line([tuple(center-offset), tuple(tip)], 'white', width=2)
                draw.polygon([tuple(tip), tuple(base+normal*2), tuple(base-normal*2)], 'white')
        draw.text((15, 387), slot['dominant_sign'], '#132b44', label)
        draw.text((335, 387), 'motion arrows', '#375474', label, anchor='ra')
        sheet.paste(tile, (360*(i % 4)+5, 420*(i//4)+5))
    sheet.save(path, 'JPEG', quality=95, subsampling=0)
    with Image.open(path) as image:
        image.load()
        require(image.size == sheet.size and image.convert('L').getextrema()[0] < 50, 'preview decode')
        print('JPEG', image.size, path.stat().st_size, 'bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-bin', type=Path, default=QA/'face_uv_atlas_original.bin')
    parser.add_argument('--out-manifest', type=Path, default=QA/'manifest.json')
    parser.add_argument('--preview', type=Path, nargs='?', const=QA/'slots_preview.jpg',
                        default=QA/'slots_preview.jpg')
    parser.add_argument('--verify', action=argparse.BooleanOptionalAction, default=True,
                        help='repeat generation and compare bytes (default: enabled)')
    args = parser.parse_args()
    data = build()
    digest = hashlib.sha256(data).hexdigest()
    require(not digest.startswith('d4cae6fb'), 'excluded digest prefix')
    if args.verify:
        require(data == build(), 'nondeterministic build')
    report, uv, decoded = validate(data)
    report.update(source=Path(__file__).name, license='project-original', sha256=digest,
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  determinism_verified=args.verify, numpy_version=np.__version__)
    for path in (args.out_bin, args.out_manifest, args.preview):
        path.parent.mkdir(parents=True, exist_ok=True)
    preview(args.preview, report['slots'], uv, decoded)
    args.out_bin.write_bytes(data)
    require(args.out_bin.read_bytes() == data, 'binary write mismatch')
    args.out_manifest.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'PMUV v1: {len(data)} bytes, 526 vertices, 994 triangles, 3x24 factors, 16 slots; validation PASS')
    print('SHA-256', digest, 'determinism_verified:', args.verify)


if __name__ == '__main__':
    main()
