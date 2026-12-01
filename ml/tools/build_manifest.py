#!/usr/bin/env python3
"""Build turing-models-manifest.json: every 图灵 model we ship, in a schema compatible with
pixelmaster/config/model-manifest.json (schemaVersion/models[].{id,filename,task,required,source,artifact,compliance})
plus a `turing` extension block (sdkType, guid, provider, io, semantics).

Output: models/turing-models-manifest.json
"""
import hashlib
import json
import sys
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from turing_sdk.models import ALL  # noqa: E402

PROVIDER_LABEL = {'unity-sentis': 'Unity Sentis v4 (data.unity3d uni_sdk/raw_data), decoded + converted to ONNX',
                  'native-ort': 'SugoiNativeSDK.dll embedded ONNX, decoded'}
TASK_PREFIX = '图灵精修 · '

# which models are on the PixelMaster roadmap (PLAN.md §1); others are exported but marked required=false, phase=D
ROADMAP = {
    'blemish': ('P0', 'C3'), 'zxh': ('P0', 'C2'), 'textured_skin_smoothing': ('P0', 'C2'),
    'uniform_skin_tone': ('P1', 'D1'), 'face_color': ('P1', 'D1'), 'body_color': ('P1', 'D1'),
    'hyq': ('P1', 'D1'), 'lk': ('P1', 'D1'), 'qwc': ('P1', 'D1'),
    'flw': ('P1', 'D1'), 'ttw': ('P1', 'D1'), 'jw': ('P1', 'D1'), 'yzw': ('P1', 'D1'), 'bbw': ('P1', 'D1'), 'ljw': ('P1', 'D1'), 'zzw': ('P1', 'D1'),
    'qxc': ('P0', 'C3'), 'qhq': ('P1', 'D2'), 'qhz': ('P1', 'D2'), 'scar': ('P1', 'D2'),
    'skin_face_seg': ('P1', 'C2'), 'skin_full_seg': ('P1', 'C2'), 'skin_body_seg': ('P1', 'C2'), 'skin_neck_seg': ('P2', 'D1'),
    'face_seg': ('P2', 'D1'), 'face_seg_384': ('P2', 'D1'),
    'mole_box': ('P1', 'D2'), 'mole_cls': ('P2', 'D2'), 'lama_inpaint': ('P0', 'C3'),
    'skin_seg_native': ('P2', 'D1'), 'clothes_seg_native': ('P2', 'D3'), 'bg_seg_native': ('P2', 'D3'),
    'hand_neutral_gray': ('P2', 'D1'),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def io_of(path: Path):
    m = onnx.load(str(path), load_external_data=False)
    def shape(t):
        return [d.dim_value if d.dim_value else d.dim_param or '?' for d in t.type.tensor_type.shape.dim]
    ins = [(i.name, shape(i)) for i in m.graph.input]
    outs = [(o.name, shape(o)) for o in m.graph.output]
    return ins, outs, len(m.graph.node)


def main():
    models = []
    for key, s in sorted(ALL.items(), key=lambda kv: kv[1].sdk_type if kv[1].sdk_type else 999):
        if not s.exists():
            print('MISSING', key, file=sys.stderr); continue
        ins, outs, nodes = io_of(s.path)
        phase, step = ROADMAP.get(key, ('D', 'not-planned'))
        rec = dict(
            id=f'turing-{key.replace("_", "-")}',
            filename=s.path.name,
            task=TASK_PREFIX + (s.note.split(' ', 1)[1] if ' ' in s.note else s.note),
            required=False,                      # never required: PM must run without 图灵 weights
            source=dict(project='图灵精修 (Turing) v4.22 — extracted, not original distribution',
                        revision='2026-11-30', url='', upstream='commercial software; reverse-engineered for research'),
            artifact=dict(bytes=s.path.stat().st_size, sha256=sha256(s.path)),
            compliance=dict(
                code_license='n/a (weights only)', model_license='proprietary — 图灵精修 EULA', training_data='undisclosed',
                training_data_license='undisclosed', commercial_use='no', redistribution='no',
                approval='research only', evidence_urls=['_re/美颜算法提取报告.md', '_re/tl/investigation/unity/FULL_DECODE_FINDINGS.md'],
                notes=f'extracted from {PROVIDER_LABEL[s.provider]}; see pixelmaster2/PLAN.md §5'),
            turing=dict(key=key, sdkType=s.sdk_type, guid=s.guid, provider=s.provider, inputs=ins, outputs=outs, nodes=nodes,
                        phase=phase, planStep=step),
        )
        models.append(rec)
    manifest = dict(schemaVersion=1, reviewedAt='2026-11-30', models=models)
    out = ROOT / 'models' / 'turing-models-manifest.json'
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    by_phase = {}
    for m in models:
        by_phase.setdefault(m['turing']['phase'], []).append(m['turing']['key'])
    print(f'{len(models)} models → {out}')
    for ph in sorted(by_phase):
        print(f'  {ph}: {len(by_phase[ph])}  ' + ', '.join(by_phase[ph])[:160])
    return 0


if __name__ == '__main__':
    sys.exit(main())
