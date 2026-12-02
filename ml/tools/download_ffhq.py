#!/usr/bin/env python3
"""Download an FFHQ subset from the HuggingFace mirror (marcosv/ffhq-dataset, CC licence).

Layout: Part1/… Part7/, 10,000 PNG (1024x1024) each. We pull whole parts with max_workers parallel
connections, resumable, into data/ffhq/images/. Run:

    /home/choco/venv/bin/python tools/download_ffhq.py --parts 1 2 --out data/ffhq/images
"""
import argparse
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='*', type=int, default=[1, 2], help='which PartN folders (1..7)')
    ap.add_argument('--out', default='data/shared/ffhq/images')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--limit-per-part', type=int, default=0, help='0 = all 10k')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    allow = [f'Part{p}/*' for p in args.parts]
    t0 = time.time()
    for p in args.parts:
        before = sum(1 for _ in (out / f'Part{p}').glob('*.png')) if (out / f'Part{p}').exists() else 0
        snapshot_download(
            repo_id='marcosv/ffhq-dataset', repo_type='dataset', local_dir=str(out),
            allow_patterns=[f'Part{p}/*'] if not args.limit_per_part else None,
            max_workers=args.workers,
        )
        after = sum(1 for _ in (out / f'Part{p}').glob('*.png'))
        print(f'Part{p}: {before} -> {after} pngs  ({time.time()-t0:.0f}s)', flush=True)
    total = sum(1 for _ in out.glob('Part*/*.png'))
    print(f'done: {total} images in {out}, {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
