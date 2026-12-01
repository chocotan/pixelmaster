#!/usr/bin/env python3
"""Re-decode the 94 Sentis payloads with BOTH encrypted regions.

Finding (2026-11-30): each `uni_sdk/raw_data/*` TextAsset has TWO 512-byte XOR-encrypted
regions, not one:
  * first  512 bytes : key_head = f32bbe29d8c6cc64280e2d9e16a10ead   (keystream key_head[i % 16], i = file offset)
  * last   512 bytes : key_tail = ad0ea1169e2d0e2864ccc6d829be2bf3   (keystream key_tail[i % 16], i = offset within block)

`_re/tl/investigation/unity/decode_sentis.py` only handled the head, so the last ~504 bytes of
every constant buffer (final 1x1 conv weights / bias / resize scales) stayed encrypted. This
script re-decodes from the combined stream and writes clean `.sentis` files to `models/sentis/`.

key_tail was recovered by known-plaintext: the native FP16 P01 SkinSegmenter shares its final
conv weights with the Sentis twin, so W[5:128] plaintext (492 B) XOR ciphertext gave the 16-byte
periodic stream. Verified on 6 models: bias → -0.48, resize scales → [1,1,4,4], 100% plausible
floats in the decoded tail.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEY_HEAD = bytes.fromhex('f32bbe29d8c6cc64280e2d9e16a10ead')
KEY_TAIL = bytes.fromhex('ad0ea1169e2d0e2864ccc6d829be2bf3')
ENC = 512


def decode(raw: bytes) -> bytes:
    n = len(raw)
    assert n >= 2 * ENC
    head = bytes(b ^ KEY_HEAD[i % 16] for i, b in enumerate(raw[:ENC]))
    body = raw[ENC:n - ENC]
    tail = bytes(b ^ KEY_TAIL[i % 16] for i, b in enumerate(raw[n - ENC:]))
    return head + body + tail


def main():
    src = ROOT / '_re' / 'tl' / 'investigation' / 'unity'
    out = ROOT / 'models' / 'sentis'
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / 'manifest.json').read_text())
    rows = []
    with (src / 'combined_stream.bin').open('rb') as f:
        for c in manifest['candidates']:
            f.seek(c['payload_stream_offset'])
            raw = f.read(c['size'])
            assert hashlib.sha256(raw).hexdigest() == c['sha256'], c['name']
            dec = decode(raw)
            (out / (c['name'] + '.sentis')).write_bytes(dec)
            tail = np.frombuffer(dec[-ENC:], dtype=np.float32)
            rows.append(dict(name=c['name'], size=c['size'], decoded_sha256=hashlib.sha256(dec).hexdigest(),
                             tail_plausible_float=float(np.mean(np.isfinite(tail) & (np.abs(tail) < 1e3)))))
    (out / '_decode_manifest.json').write_text(json.dumps(dict(key_head=KEY_HEAD.hex(), key_tail=KEY_TAIL.hex(), encrypted_bytes_each_side=ENC, entries=rows), indent=1))
    bad = [r for r in rows if r['tail_plausible_float'] < 0.99]
    print(f'{len(rows)} re-decoded → {out}; tail plausible ≥0.99: {len(rows)-len(bad)}/{len(rows)}')
    for r in bad:
        print('  LOW', r['name'], r['tail_plausible_float'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
