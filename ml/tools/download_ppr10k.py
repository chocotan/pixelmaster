#!/usr/bin/env python3
"""Download selected official PPR10K archives using existing gdown; no login or quota bypass.
Official README: https://github.com/csjliang/PPR10K
Public root: 1kB2OSAGy8uc0xUXaMKoPB0HMSc-rkrLW
Listing checked 2026-11-30. Source images are 360p 16-bit TIFF, no augmented variants.
"""
import json
from pathlib import Path
import time
import gdown

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'shared' / 'ppr10k'
FILES = [
    ('1Bt_ishGRgIMSQVCCED4XfeTNI0KAQFU4', 'source.zip', 12079675100),
    ('1_cEuGXT_Yh8itZwxlvIeLM-oNkaG_CQr', 'masks_360p.zip', 36915637),
]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        'source': 'https://github.com/csjliang/PPR10K',
        'public_folder': 'https://drive.google.com/drive/folders/1L2n4JlZ4lYuFOvj5s-egkGgPQE9-NgOd',
        'selected': [{'id': fid, 'filename': name, 'expected_bytes': size} for fid, name, size in FILES],
        'excluded': ['313GB camera RAW', 'source_aug_6_zip augmented variants', 'target_a.zip', 'target_b.zip', 'target_c.zip', 'pretrained models', 'full-resolution masks', 'XMP'],
        'license': 'non-commercial research per official README',
    }
    (ROOT / 'download_manifest.json').write_text(json.dumps(manifest, indent=2))
    for fid, name, size in FILES:
        path = ROOT / name
        if path.exists() and path.stat().st_size == size:
            print(f'COMPLETE {name} {size} bytes', flush=True)
            continue
        print(f'DOWNLOAD {name} expected_bytes={size} drive_id={fid}', flush=True)
        started = time.monotonic()
        last = [-60.0]
        def progress(done, total):
            elapsed = time.monotonic() - started
            if elapsed - last[0] >= 30 or done == total:
                last[0] = elapsed
                print(f'PROGRESS {name} bytes={done}/{total} elapsed={elapsed:.1f}s', flush=True)
        result = gdown.download(id=fid, output=str(path), quiet=True, resume=True,
                                timeout=(20, 120), retries=2, progress=progress)
        if not result or not path.exists():
            raise RuntimeError(f'Public Drive download failed for {name}; no login or quota workaround attempted')
        actual = path.stat().st_size
        if actual != size:
            raise RuntimeError(f'{name}: size mismatch {actual} != {size}')
        print(f'COMPLETE {name} bytes={actual}', flush=True)


if __name__ == '__main__':
    main()
