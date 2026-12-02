#!/usr/bin/env python3
"""Smoke-test every converted ONNX model in onnxruntime (CPU) and record output stats."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def run(model_dir: Path, report_path: Path, size=256):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    rows = []
    for f in sorted(model_dir.glob('*.onnx')):
        row = dict(file=f.name)
        try:
            sess = ort.InferenceSession(str(f), so, providers=['CPUExecutionProvider'])
            feeds = {}
            for i in sess.get_inputs():
                shape = [d if isinstance(d, int) and d > 0 else size for d in i.shape]
                if i.type == 'tensor(float)':
                    feeds[i.name] = np.random.rand(*shape).astype(np.float32)
                else:
                    feeds[i.name] = np.zeros(shape, dtype=np.int64)
            t = time.time()
            outs = sess.run(None, feeds)
            dt = time.time() - t
            row.update(status='ok', sec=round(dt, 3),
                       inputs=[(i.name, list(feeds[i.name].shape)) for i in sess.get_inputs()],
                       outputs=[(o.name, list(y.shape), float(y.min()), float(y.max()), bool(np.isfinite(y).all())) for o, y in zip(sess.get_outputs(), outs)])
        except Exception as e:
            row.update(status='error', error=repr(e)[:300])
        rows.append(row)
        print(f"{row['status']:5} {f.name[:36]:36} {row.get('sec','')} {row.get('outputs', row.get('error',''))[:1] if row['status']=='ok' else row['error'][:120]}", flush=True)
    ok = sum(r['status'] == 'ok' for r in rows)
    report_path.write_text(json.dumps(dict(ok=ok, total=len(rows), rows=rows), indent=1, ensure_ascii=False))
    print(f'\n{ok}/{len(rows)} ran in onnxruntime')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path('/tmp/ort_smoke.json'))
