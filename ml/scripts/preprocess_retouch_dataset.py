#!/usr/bin/env python3
"""Production-parity dataset preprocessor for PixelMaster portrait retouching models.

Converts raw portrait photos (FFHQ, PPR10K, EasyPortrait, ATR, CIHP, CRHD-3K, or custom
folders) into standardized `inputs/<id>.png` and `masks/<id>.png` pairs matching the exact
ROI framing and semantic mask contract used by `rust/pm-sdk/src/retouch_features.rs`.

Open-source ONNX models used for ROI detection & mask extraction (all downloadable via
`python3 scripts/download-models.py`):
  - `models/pretrained/face/scrfd_2.5g_bnkps.onnx`   (face detection)
  - `models/pretrained/face/landmark_2d106.onnx`     (106-point face landmarks for eye/submental ROIs)
  - `models/pretrained/face/yolov8n_pose.onnx`       (COCO-17 body keypoints for armpit/hand ROIs)
  - `models/custom/face_parsing_segnext22.onnx`      (22-class face parsing mask)
  - `models/custom/body_parsing_convnext29.onnx`     (29-class body parsing mask)

Supported `--preset` modes:
  - `face_head`   : 512x512 face/head crop; masks: skin_face_seg | face_seg | teeth_seg_dil11 | none
  - `head_neck`   : 512x512 expanded head+neck crop (1.65x); mask: skin_full_seg (jw)
  - `sxb_tight`   : 512x512 submental-shifted tight chin/neck crop (1.42x, +12% Y); mask: skin_full_seg (sxb)
  - `eye_roi`     : 256x256 centered left/right eye ROI (2.0x eye radius, 3-ch RGB, no mask) (eye_hxs)
  - `hair_head`   : 512x512 hair+head crop (1.50x); masks: hair_seg | hair_dil9 | hair_dil15 | hair_halo
  - `body_skin`   : 512x512 person/body crop; masks: body_only_seg | skin_full_seg
  - `armpit_roi`  : 256x256 shoulder/armpit crop via YOLOv8n-Pose; mask: skin_full_seg (furu)
  - `hand_roi`    : 512x512 wrist/hand crop via YOLOv8n-Pose; mask: skin_full_seg (hand_veins/hand_neutral)
  - `clothes_roi` : 512x512 clothing crop; mask: cloth_seg (clothes_coarse/clothes_detail)

Background handling (`--bg-mode`):
  - `keep` (default & recommended): keep original background pixels in `inputs/<id>.png`.
    4-channel models (`in_ch=4`) apply `torch.where(mask > 0, rgb, 0)` internally before conv1
    and `torch.where(mask > 0, out, rgb)` at output, so background pixels never leak into
    training gradients while natural boundary context stays intact.
  - `black` / `white`: optionally zero/whiten pixels outside `mask` in `inputs/<id>.png` if
    an external pipeline requires background-stripped images.

Usage:
  python3 ml/scripts/preprocess_retouch_dataset.py \
    --src-dir ml/data/shared/ffhq/images1024x1024 \
    --out-dir ml/data/models/flw/pairs/v4-custom \
    --preset face_head \
    --mask-kind skin_face_seg \
    --size 512 \
    --limit 3000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# 22-class face_parsing_segnext22 IDs:
# 0:bg, 1:skin, 2:nose, 3:eye_g, 4:l_eye_w, 5:r_eye_w, 6:l_brow, 7:r_brow, 8:l_ear, 9:r_ear,
# 10:mouth, 11:u_lip, 12:l_lip, 13:hair, 14:hat, 15:ear_r, 16:neck_l, 17:neck, 18:cloth,
# 19:l_iris, 20:r_iris, 21:teeth

# 29-class body_parsing_convnext29 (Goliath) IDs:
# 0:bg, 1:apparel, 2:eyeglass, 3:face_neck, 4:hair,
# 5..8,11,12,14..17,20..22: body skin limbs/torso/hands/feet,
# 9,10,13,18,19,23: clothes/garments, 24..28: lips/teeth/tongue
BODY_CLOTH_IDS = {1, 9, 10, 13, 18, 19, 23}
BODY_SKIN_ONLY_IDS = {5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22}
BODY_SKIN_FULL_IDS = BODY_SKIN_ONLY_IDS | {3}
BODY_HAIR_IDS = {4}


def make_ort_session(path: Path, device: str = "cuda") -> ort.InferenceSession:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required model missing: {path}\n"
            f"Run `python3 scripts/download-models.py --required-only` first."
        )
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), providers=providers)


def crop_square_clamped(img: np.ndarray, cx: float, cy: float, half: float, out_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = int(round(cx + half))
    y1 = int(round(cy + half))
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def bbox_to_square(box: tuple[float, float, float, float], expand: float, shift_y_ratio: float = 0.0) -> tuple[float, float, float]:
    x0, y0, x1, y1 = box
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1) + bh * shift_y_ratio
    half = 0.5 * max(bw, bh) * expand
    return cx, cy, half


def run_face_parsing(sess: ort.InferenceSession, rgb_u8: np.ndarray) -> np.ndarray:
    im512 = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (im512.transpose(2, 0, 1)[None] - IMAGENET_MEAN) / IMAGENET_STD
    logits = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})[0][0]
    cls = logits.argmax(axis=0).astype(np.uint8)
    if cls.shape[:2] != rgb_u8.shape[:2]:
        cls = cv2.resize(cls, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cls


def run_body_parsing(sess: ort.InferenceSession, rgb_u8: np.ndarray) -> np.ndarray:
    im = cv2.resize(rgb_u8, (768, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (im.transpose(2, 0, 1)[None] - IMAGENET_MEAN) / IMAGENET_STD
    logits = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})[0][0]
    cls = logits.argmax(axis=0).astype(np.uint8)
    return cv2.resize(cls, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_NEAREST)


def run_yolov8_pose(sess: ort.InferenceSession, rgb_u8: np.ndarray, conf_thr: float = 0.35) -> list[np.ndarray]:
    """Return list of [17, 3] (x, y, conf) COCO-17 keypoints in original pixel coordinates."""
    h, w = rgb_u8.shape[:2]
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (640 - nw) // 2
    pad_y = (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    inp = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]  # [56, 8400]
    scores = out[4]
    keep = np.where(scores > conf_thr)[0]
    if len(keep) == 0:
        return []
    # Pick highest-confidence person(s) with simple score sorting
    order = keep[np.argsort(-scores[keep])]
    people: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    for idx in order:
        cx, cy, bw, bh = out[0:4, idx]
        box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        # Simple IoU suppression
        dup = False
        for prev in boxes:
            ix0, iy0 = max(box[0], prev[0]), max(box[1], prev[1])
            ix1, iy1 = min(box[2], prev[2]), min(box[3], prev[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            a1 = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            a2 = max(1.0, (prev[2] - prev[0]) * (prev[3] - prev[1]))
            if inter / (a1 + a2 - inter + 1e-6) > 0.45:
                dup = True
                break
        if dup:
            continue
        boxes.append(box)
        kps = out[5:56, idx].reshape(17, 3).copy()
        kps[:, 0] = (kps[:, 0] - pad_x) / scale
        kps[:, 1] = (kps[:, 1] - pad_y) / scale
        people.append(kps)
        if len(people) >= 3:
            break
    return people


def dilate_u8(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask_bin, k)


def build_mask_from_crop(
    crop_rgb: np.ndarray,
    mask_kind: str,
    fp_sess: ort.InferenceSession | None,
    bp_sess: ort.InferenceSession | None,
) -> np.ndarray | None:
    if mask_kind == "none":
        return None
    h, w = crop_rgb.shape[:2]

    if mask_kind in {"skin_face_seg", "face_seg", "teeth_seg_dil11", "hair_seg", "hair_dil9", "hair_dil15", "hair_halo"}:
        cls = run_face_parsing(fp_sess, crop_rgb)
        if mask_kind == "skin_face_seg":
            # Face skin + nose (strictly excluding eyes, brows, lips, teeth, hair, neck)
            m = np.isin(cls, [1, 2]).astype(np.uint8) * 255
        elif mask_kind == "face_seg":
            # Face skin + lips (for cw lip-wrinkle / around-mouth models)
            m = np.isin(cls, [1, 2, 10, 11, 12]).astype(np.uint8) * 255
        elif mask_kind == "teeth_seg_dil11":
            # Teeth + inner mouth dilated by 11px for edge completion / blemish repair
            m = dilate_u8(np.isin(cls, [10, 21]).astype(np.uint8) * 255, 5)
        elif mask_kind == "hair_seg":
            m = (cls == 13).astype(np.uint8) * 255
        elif mask_kind == "hair_dil9":
            m = dilate_u8((cls == 13).astype(np.uint8) * 255, 4)
        elif mask_kind == "hair_dil15":
            m = dilate_u8((cls == 13).astype(np.uint8) * 255, 7)
        else:  # hair_halo (stray hair outside face skin)
            hair_dil = dilate_u8((cls == 13).astype(np.uint8) * 255, 12)
            face_skin = dilate_u8(np.isin(cls, [1, 2, 4, 5, 6, 7, 11, 12, 19, 20]).astype(np.uint8) * 255, 3)
            m = np.where(face_skin > 0, 0, hair_dil).astype(np.uint8)
        return m

    # Body-parsing driven masks
    bcls = run_body_parsing(bp_sess, crop_rgb)
    if mask_kind == "cloth_seg":
        return np.isin(bcls, list(BODY_CLOTH_IDS)).astype(np.uint8) * 255
    if mask_kind == "body_only_seg":
        body_skin = np.isin(bcls, list(BODY_SKIN_ONLY_IDS)).astype(np.uint8) * 255
        # Strictly exclude face region using dilated class 3 (face_neck upper) or face parsing if available
        if fp_sess is not None:
            fcls = run_face_parsing(fp_sess, crop_rgb)
            face_dil = dilate_u8(np.isin(fcls, [1, 2, 4, 5, 6, 7, 10, 11, 12, 19, 20, 21]).astype(np.uint8) * 255, 8)
            body_skin = np.where(face_dil > 0, 0, body_skin).astype(np.uint8)
        return body_skin
    if mask_kind == "skin_full_seg":
        skin = np.isin(bcls, list(BODY_SKIN_FULL_IDS)).astype(np.uint8) * 255
        if fp_sess is not None:
            fcls = run_face_parsing(fp_sess, crop_rgb)
            fskin = np.isin(fcls, [1, 2, 17]).astype(np.uint8) * 255
            prot = dilate_u8(np.isin(fcls, [4, 5, 6, 7, 10, 11, 12, 13, 19, 20, 21]).astype(np.uint8) * 255, 2)
            skin = np.where(prot > 0, 0, np.maximum(skin, fskin)).astype(np.uint8)
        return skin
    return np.full((h, w), 255, dtype=np.uint8)


def mask_bbox(bin_mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.where(bin_mask > 0)
    if len(xs) < 64:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def extract_crops(
    rgb: np.ndarray,
    preset: str,
    size: int,
    fp_sess: ort.InferenceSession | None,
    bp_sess: ort.InferenceSession | None,
    pose_sess: ort.InferenceSession | None,
) -> list[tuple[str, np.ndarray]]:
    h, w = rgb.shape[:2]

    if preset in {"face_head", "head_neck", "sxb_tight", "hair_head"}:
        # Use body parsing if available to locate head/face cleanly on full portraits; fallback to full frame (e.g. FFHQ)
        box: tuple[float, float, float, float] | None = None
        if bp_sess is not None:
            bcls = run_body_parsing(bp_sess, rgb)
            ids = [3, 4] if preset == "hair_head" else [3]
            box = mask_bbox(np.isin(bcls, ids).astype(np.uint8))
        if box is None:
            fcls = run_face_parsing(fp_sess, rgb)
            ids = [1, 2, 13] if preset == "hair_head" else [1, 2]
            box = mask_bbox(np.isin(fcls, ids).astype(np.uint8))
        if box is None:
            return []
        if preset == "face_head":
            cx, cy, half = bbox_to_square(box, expand=1.35)
        elif preset == "head_neck":
            cx, cy, half = bbox_to_square(box, expand=1.65, shift_y_ratio=0.18)
        elif preset == "sxb_tight":
            cx, cy, half = bbox_to_square(box, expand=1.42, shift_y_ratio=0.12)
        else:  # hair_head
            cx, cy, half = bbox_to_square(box, expand=1.45, shift_y_ratio=-0.05)
        return [("", crop_square_clamped(rgb, cx, cy, half, size))]

    if preset == "eye_roi":
        # Extract centered left & right eye 256x256 crops directly from face parsing eye+iris regions
        fcls = run_face_parsing(fp_sess, rgb)
        out = []
        for tag, eye_ids in [("eyeL", [4, 19]), ("eyeR", [5, 20])]:
            box = mask_bbox(np.isin(fcls, eye_ids).astype(np.uint8))
            if box is None:
                continue
            cx, cy, half = bbox_to_square(box, expand=2.6)
            if half < 16:
                continue
            out.append((f"_{tag}", crop_square_clamped(rgb, cx, cy, half, size)))
        return out

    if preset == "body_skin":
        bcls = run_body_parsing(bp_sess, rgb)
        box = mask_bbox(np.isin(bcls, list(BODY_SKIN_ONLY_IDS)).astype(np.uint8))
        if box is None:
            return []
        cx, cy, half = bbox_to_square(box, expand=1.18)
        return [("", crop_square_clamped(rgb, cx, cy, half, size))]

    if preset == "clothes_roi":
        bcls = run_body_parsing(bp_sess, rgb)
        box = mask_bbox(np.isin(bcls, list(BODY_CLOTH_IDS)).astype(np.uint8))
        if box is None:
            return []
        cx, cy, half = bbox_to_square(box, expand=1.12)
        return [("", crop_square_clamped(rgb, cx, cy, half, size))]

    if preset in {"armpit_roi", "hand_roi"}:
        people = run_yolov8_pose(pose_sess, rgb)
        out = []
        for p_idx, kps in enumerate(people):
            # COCO-17: 5=L_sh, 6=R_sh, 7=L_elb, 8=R_elb, 9=L_wri, 10=R_wri
            l_sh, r_sh = kps[5], kps[6]
            sh_w = float(np.hypot(r_sh[0] - l_sh[0], r_sh[1] - l_sh[1])) if (l_sh[2] > 0.3 and r_sh[2] > 0.3) else min(w, h) * 0.25
            if preset == "armpit_roi":
                for tag, sh_i, el_i in [(f"_p{p_idx}_armL", 5, 7), (f"_p{p_idx}_armR", 6, 8)]:
                    if kps[sh_i, 2] < 0.35 or kps[el_i, 2] < 0.35:
                        continue
                    cx = 0.72 * kps[sh_i, 0] + 0.28 * kps[el_i, 0]
                    cy = 0.72 * kps[sh_i, 1] + 0.28 * kps[el_i, 1] + 0.12 * sh_w
                    half = max(64.0, 0.45 * sh_w)
                    out.append((tag, crop_square_clamped(rgb, cx, cy, half, size)))
            else:  # hand_roi
                for tag, el_i, wr_i in [(f"_p{p_idx}_handL", 7, 9), (f"_p{p_idx}_handR", 8, 10)]:
                    if kps[wr_i, 2] < 0.35:
                        continue
                    if kps[el_i, 2] >= 0.30:
                        dx, dy = kps[wr_i, 0] - kps[el_i, 0], kps[wr_i, 1] - kps[el_i, 1]
                        cx, cy = kps[wr_i, 0] + 0.35 * dx, kps[wr_i, 1] + 0.35 * dy
                        half = max(80.0, 0.55 * float(np.hypot(dx, dy)))
                    else:
                        cx, cy, half = kps[wr_i, 0], kps[wr_i, 1], max(80.0, 0.40 * sh_w)
                    out.append((tag, crop_square_clamped(rgb, cx, cy, half, size)))
        return out

    raise ValueError(f"Unknown preset: {preset}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess raw portraits into ROI inputs & semantic masks.")
    ap.add_argument("--src-dir", type=Path, required=True, help="Directory of raw portrait images")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output pair directory (writes inputs/ & masks/)")
    ap.add_argument(
        "--preset",
        type=str,
        required=True,
        choices=["face_head", "head_neck", "sxb_tight", "eye_roi", "hair_head", "body_skin", "armpit_roi", "hand_roi", "clothes_roi"],
    )
    ap.add_argument(
        "--mask-kind",
        type=str,
        default="skin_face_seg",
        choices=["none", "skin_face_seg", "face_seg", "teeth_seg_dil11", "hair_seg", "hair_dil9", "hair_dil15", "hair_halo", "body_only_seg", "skin_full_seg", "cloth_seg"],
    )
    ap.add_argument("--size", type=int, default=512, help="Output square crop resolution (512 or 256)")
    ap.add_argument("--bg-mode", type=str, default="keep", choices=["keep", "black", "white"], help="Background pixel policy outside mask")
    ap.add_argument("--min-mask-ratio", type=float, default=0.015, help="Skip crops whose valid mask ratio is below threshold")
    ap.add_argument("--limit", type=int, default=0, help="Optional max source images to process (0 = all)")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    need_fp = args.preset in {"face_head", "head_neck", "sxb_tight", "hair_head", "eye_roi"} or args.mask_kind in {
        "skin_face_seg", "face_seg", "teeth_seg_dil11", "hair_seg", "hair_dil9", "hair_dil15", "hair_halo", "body_only_seg", "skin_full_seg"
    }
    need_bp = args.preset in {"body_skin", "clothes_roi", "head_neck", "sxb_tight", "hair_head"} or args.mask_kind in {
        "body_only_seg", "skin_full_seg", "cloth_seg"
    }
    need_pose = args.preset in {"armpit_roi", "hand_roi"}

    fp_sess = make_ort_session(ROOT / "models/custom/face_parsing_segnext22.onnx", args.device) if need_fp else None
    bp_sess = make_ort_session(ROOT / "models/custom/body_parsing_convnext29.onnx", args.device) if need_bp else None
    pose_sess = make_ort_session(ROOT / "models/pretrained/face/yolov8n_pose.onnx", args.device) if need_pose else None

    inp_out = args.out_dir / "inputs"
    msk_out = args.out_dir / "masks"
    inp_out.mkdir(parents=True, exist_ok=True)
    if args.mask_kind != "none":
        msk_out.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    src_imgs = sorted(p for p in args.src_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if args.limit > 0:
        src_imgs = src_imgs[: args.limit]
    if not src_imgs:
        raise SystemExit(f"No images found under {args.src_dir}")

    t0 = time.time()
    saved = 0
    for idx, p in enumerate(src_imgs, 1):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        crops = extract_crops(rgb, args.preset, args.size, fp_sess, bp_sess, pose_sess)
        for suffix, crop_rgb in crops:
            msk = build_mask_from_crop(crop_rgb, args.mask_kind, fp_sess, bp_sess)
            if msk is not None:
                ratio = float((msk > 0).mean())
                if ratio < args.min_mask_ratio:
                    continue
                if args.bg_mode == "black":
                    crop_rgb = np.where(msk[..., None] > 0, crop_rgb, 0).astype(np.uint8)
                elif args.bg_mode == "white":
                    crop_rgb = np.where(msk[..., None] > 0, crop_rgb, 255).astype(np.uint8)
            sample_id = f"{idx:06d}{suffix}"
            cv2.imwrite(str(inp_out / f"{sample_id}.png"), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
            if msk is not None:
                cv2.imwrite(str(msk_out / f"{sample_id}.png"), msk)
            saved += 1
        if idx % 100 == 0 or idx == len(src_imgs):
            print(f"[preprocess {args.preset}] {idx}/{len(src_imgs)} saved={saved} ({time.time() - t0:.1f}s)")

    print(f"[done] Wrote {saved} samples to {args.out_dir}")


if __name__ == "__main__":
    main()
