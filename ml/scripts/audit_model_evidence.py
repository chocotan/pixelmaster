#!/usr/bin/env python3
"""Inventory configured local artifacts and flag evidence that cannot qualify a model.

Reads the archived Electron configuration and its matching Rust code, not a live process. Never
loads a checkpoint, runs inference, edits a deployment or grants publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / 'ml'
LEGACY = ROOT / 'electron-old'
EXTERNAL = {'qyg', 'blemish', 'blemish_multihead'}


def relative(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT))


def digest(p: Path) -> str:
    with p.open('rb') as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
        return sha.hexdigest()


def artifact(path: Path) -> dict:
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        return {'error': 'outside_workspace'}
    if not path.is_file():
        return {'path': relative(path), 'error': 'missing'}
    before = path.stat()
    sha = digest(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_ctime_ns) != (after.st_ino, after.st_size, after.st_ctime_ns):
        raise RuntimeError(f'Artifact changed during audit: {relative(path)}')
    return {'path': relative(path), 'bytes': after.st_size, 'sha256': sha}


def inspect_model(path: Path) -> dict:
    row = artifact(path)
    if 'error' in row:
        return row
    graph = onnx.load(path, load_external_data=False).graph
    external = set()
    for tensor in graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            external.add(next(item.value for item in tensor.external_data if item.key == 'location'))
    row['external'] = [artifact(path.parent / loc) for loc in sorted(external)]
    for kind in ('input', 'output'):
        row[kind] = [{'name': v.name, 'dtype': onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type),
                      'shape': [dim.dim_param or dim.dim_value for dim in v.type.tensor_type.shape.dim]}
                     for v in getattr(graph, kind)]
    return row


SCHEMA = LEGACY / 'electron/src/schema'
UI_FILES = [SCHEMA / 'controls.ts', SCHEMA / 'portraitSchema.ts', *sorted((SCHEMA / 'portrait').glob('*.ts'))]


def stage_controls() -> list[list[dict]]:
    params = (LEGACY / 'rust/pm-sdk/src/retouch/params.rs').read_text()
    block = params.split('fn degrees_with_dir(', 1)[1].split('let mut out = [', 1)[1].split('];', 1)[0]
    # Only top-level commas separate controls; clamp() has its own commas.
    expressions = []
    start = depth = 0
    block = re.sub(r'//[^\n]*', '', block)
    for i, char in enumerate(block):
        depth += (char in '({[') - (char in ')}]')
        if depth == 0 and char == ',':
            expressions.append(block[start:i].strip())
            start = i + 1
    ui = {relative(path): path.read_text() for path in UI_FILES}
    result = []
    for expr in expressions:
        if expr.isidentifier():
            expr = params.split('let ' + expr + ' = ', 1)[1].split(';', 1)[0]
        fields = []
        for field in sorted(set(re.findall(r'\bp\.(\w+)', expr))):
            key = re.sub(r'_([a-z])', lambda m: m[1].upper(), field)
            fields.append({'parameter': field, 'ui_key': key,
                           'schema': [p for p, text in ui.items() if f"'{key}'" in text]})
        result.append(fields)
    return result


def routes() -> dict[str, list[dict]]:
    """Resolve STAGE_SPECS via the preset keys; activation also depends on the recipe."""
    registry = (LEGACY / 'rust/pm-sdk/src/retouch/registry.rs').read_text()
    presets = (LEGACY / 'rust/pm-ai/src/retouch_endpoint/preset.rs').read_text()
    keys = dict(re.findall(r'Self::(\w+)\s*=>\s*"(\w+)"', presets))
    result = defaultdict(list)
    rows = re.findall(r'^\s*(roi_stage|tiled)\(S::(\w+),\s*P::(\w+),', registry, re.M)
    if len(rows) != int(re.search(r'const COUNT: usize = (\d+);', registry).group(1)):
        raise ValueError('Unrecognized STAGE_SPECS format; review the registered routes')
    for (mode, stage, preset), controls in zip(rows, stage_controls(), strict=True):
        result[keys[preset]].append({'stage': stage, 'mode': mode, 'controls': controls})
    return result


def local_path(text: str) -> Path | None:
    # Legacy reports may point at an older checkout. Never read arbitrary outside paths.
    path = Path(text)
    if path.is_absolute():
        if path.is_relative_to(ROOT):
            return path
        if '/ml/' not in text:
            return None
        path = Path('ml') / text.split('/ml/', 1)[1]
    if not path.parts:
        return None
    if path.parts[0] != 'ml':
        path = Path('ml') / path
    path = ROOT / path
    return path if path.resolve().is_relative_to(ML) else None


def evidence(key: str, model: dict, report: Path) -> dict:
    info = artifact(report)
    issues = []
    result = {'report': info, 'issues': issues, 'quality': 'unverified', 'publish': False}
    if 'error' in info:
        issues.append('missing_report')
        return result
    meta = json.loads(report.read_text())
    if (model.get('sha256'), model.get('bytes')) != (meta.get('onnx_sha256'), meta.get('onnx_bytes')):
        issues.append('wrong_onnx')
    if any('error' in item for item in model.get('external', [])):
        issues.append('missing_external_weights')
    for field in ('evaluation', 'numerical_validation', 'checkpoint_sha256'):
        if not meta.get(field):
            issues.append('missing_' + field)
    result['reported_status'] = meta.get('status')
    result['reported_feature'] = meta.get('feature')
    metrics = meta.get('evaluation') or {}
    if metrics.get('val_neg', metrics.get('val_negatives')) == 0:
        issues.append('no_negatives')
    for field in ('checkpoint', 'pairs_manifest'):
        if meta.get(field):
            p = local_path(meta[field])
            item = artifact(p) if p else {'error': 'unresolved_path'}
            if field == 'checkpoint' and item.get('error') == 'missing' and meta.get('checkpoint_sha256'):
                moved = item['path'].replace('ml/runs-', 'ml/runs/', 1).replace(
                    'ml/runs/beauty_v2/quzhi/', 'ml/runs/beauty_v2_pixcake/quzhi/', 1)
                if moved != item['path']:
                    candidate = artifact(ROOT / moved)
                    if candidate.get('sha256') == meta['checkpoint_sha256']:
                        result['missing_original_checkpoint'] = item
                        item = candidate
            result[field] = item
            if 'error' in item or item.get('sha256') != meta.get(field + '_sha256'):
                issues.append('unverified_' + field)
    if meta.get('sources'):
        manifests = []
        for source in meta['sources']:
            p = local_path(source.split(' (w=', 1)[0])
            manifests.append(artifact(p / 'manifest.json') if p else {'error': 'unresolved_path'})
        result['observed_source_manifests'] = manifests
        issues.append('source_hash_not_bound_at_training')
    if not meta.get('pairs_manifest_sha256') and not meta.get('split_contract') and not meta.get('sources'):
        issues.append('missing_training_data_identity')
    # Never infer checkpoint affiliation from an ONNX basename alone.
    if meta.get('checkpoint'):
        ck = local_path(result['checkpoint'].get('path', meta['checkpoint']))
        if ck and ck.is_file():
            run = ck.parent.parent if ck.parent.name == 'ckpt' else ck.parent
            for candidate in sorted(run.glob('*.onnx.export.json')):
                history = json.loads(candidate.read_text())
                if not history.get('checkpoint_sha256') or history['checkpoint_sha256'] != meta.get('checkpoint_sha256'):
                    continue
                if history.get('onnx_sha256') == model.get('sha256'):
                    continue
                old = artifact(candidate.with_suffix('').with_suffix(''))
                same = [k for k in ('evaluation', 'numerical_validation') if meta.get(k) and meta[k] == history.get(k)]
                if same:
                    issues.append('metrics_shared_with_different_onnx')
                    result.setdefault('conflicts', []).append({'historical_report': artifact(candidate),
                        'historical_onnx': old, 'claimed_sha256': history.get('onnx_sha256'), 'shared_fields': same})
    return result


def build() -> dict:
    overrides = [k for k in ('PM_MODEL_PATHS_CONFIG', 'PM_MODELS', 'PM_RETOUCH_MODELS') if os.getenv(k)]
    if overrides:
        raise RuntimeError(f'Non-default SDK paths: {overrides}. Audit overrides separately.')
    config_file = LEGACY / 'config/model-paths.json'
    manifest_file = LEGACY / 'config/model-manifest.json'
    cfg = json.loads(config_file.read_text())
    catalog = {r['filename']: r for r in json.loads(manifest_file.read_text())['models']}
    bindings = routes()
    rows = {}
    for category in ('pretrained', 'custom'):
        for key, spec in cfg[category].items():
            p = LEGACY / cfg['modelsDir'] / spec['path']
            item = inspect_model(p)
            rec = catalog.get(spec['filename'], {})
            expected = rec.get('artifact', {})
            status = 'unregistered' if not rec else 'unpinned' if not expected.get('bytes') else (
                'match' if all(item.get(k) == expected.get(k) for k in ('sha256', 'bytes')) else 'mismatch')
            rows[key] = {'category': category, 'required': spec['required'], 'model': item, 'manifest': status,
                         'approval': rec.get('compliance', {}).get('approval'), 'publish': False}
    exports = ROOT / cfg['retouchModelsDir']
    weights = {}
    retouch = {}
    for key, spec in cfg['retouchModels'].items():
        if key in EXTERNAL:
            retouch[key] = {'state': 'externally_managed', 'publish': False}
            continue
        p = exports / spec['model']
        report = exports / spec['report']
        fallback = False
        if not p.is_file() and spec.get('legacyModel') and (exports / spec['legacyModel']).is_file():
            p = exports / spec['legacyModel']
            report = p.with_suffix('.onnx.export.json')
            fallback = True
        if p not in weights:
            weights[p] = inspect_model(p)
        item = weights[p]
        stages = bindings.get(key, [])
        route = ('shared' if len(stages) > 1 else 'no_default_stage' if not stages else
                 'no_control' if not stages[0]['controls'] else 'registered')
        retouch[key] = {'model': item, 'stages': stages, 'route': route, 'legacy_fallback': fallback,
                        **evidence(key, item, report)}
    if set(bindings) - set(retouch):
        raise ValueError(f'Unmapped presets: {set(bindings) - set(retouch)}')
    counts = Counter(issue for row in retouch.values() for issue in row.get('issues', []))
    return {'observed_at': datetime.now(timezone.utc).isoformat(), 'scope': 'default local paths, not process telemetry',
            'environment_overrides': overrides,
            'sources': [artifact(p) for p in (config_file, manifest_file, Path(__file__), *UI_FILES,
                         LEGACY / 'rust/pm-ai/src/model_paths.rs', LEGACY / 'electron/electron-src/nativeBridge.ts',
                         LEGACY / 'rust/pm-sdk/src/retouch/registry.rs', LEGACY / 'rust/pm-sdk/src/retouch/params.rs',
                         LEGACY / 'rust/pm-ai/src/retouch_endpoint/preset.rs')],
            'summary': {'base': len(rows), 'retouch': len(retouch), 'issues_by_entry': dict(counts),
                        'excluded': sorted(EXTERNAL), 'distinct_audited_sha256': len({m['sha256'] for m in weights.values() if 'sha256' in m})},
            'foundation': rows, 'retouch': retouch}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', args.run_id):
        parser.error('Invalid run id')
    destination = ML / 'qa/remediation/inventory' / args.run_id
    if destination.exists():
        parser.error('Use a new run id; previous evidence is immutable')
    report = build()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'inventory.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(relative(destination), json.dumps(report['summary']))
