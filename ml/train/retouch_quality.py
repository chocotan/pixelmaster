"""Admission and paired validation for non-deploying retouch experiments.

The review files are local attestations, not a substitute for independent human review.
All paths are relative to ml/. Neither this module nor a passing comparison publishes.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import retouch_objective as objective
else:
    import retouch_objective as objective

ML = Path(__file__).resolve().parents[1]
ROLES = ('data', 'rights', 'training', 'qa', 'product')
LIMITS = ('min_active_improvement', 'max_inactive_increase_u8', 'max_p99_increase_u8',
          'max_negative_edit_u8', 'max_negative_increase_u8', 'max_full_increase_u8',
          'max_direction_drop', 'max_amplitude_error_increase')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_evidence(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get('path'), str):
        raise ValueError('Missing evidence reference')
    path = (ML / ref['path']).resolve()
    if not path.is_relative_to(ML) or any(s in path.as_posix().lower() for s in ('qyg','blemish')):
        raise ValueError('Evidence must be in the permitted ML tree')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise ValueError(f'Changed evidence: {path}')
    return json.loads(raw)


def requirements(args, sources, rows, train):
    population = sorted((r['directory'], r['key'], r['is_positive']) for r in rows)
    totals = objective.require_manifest(rows, sources)
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['source_id']].append(row)
    counts = defaultdict(Counter)
    for split, records in [('train', train), ('val', rows)]:
        for row in records:
            directory, sep, domain = row['source_id'].partition('::')
            known, group = objective.group_identity(args.feature, row['group'])
            if (not sep or directory != row['directory'] or directory not in sources or group != row['group']
                    or objective.source_domain(domain, known) != domain):
                raise ValueError('Unresolved data source')
            label = 'pos' if row['is_positive'] else 'neg'
            counts[row['source_id']][f'{split}_{label}'] += 1
    scopes = {name: {'val_pos': 0, 'val_neg': 0, **scope, **objective.group_counts(by_source[name])}
              for name, scope in counts.items()}
    return dict(feature=args.feature, native_size=args.native_size, in_ch=args.in_ch,
                mask_kind=args.mask_kind, act_thr_u8=args.act_thr_u8, sources=sources,
                evaluation_sources=scopes, val_n=totals['val_pos'] + totals['val_neg'],
                val_pos=totals['val_pos'], val_neg=totals['val_neg'],
                population_sha256=hashlib.sha256(json.dumps(population).encode()).hexdigest(),
                **objective.selection_binding(rows), **objective.group_counts(rows),
                metric_sha256=hashlib.sha256(Path(__file__).with_name('retouch_objective.py').read_bytes()).hexdigest())


def check_independence(ref, task, deployed, exposure):
    if exposure or not ref:
        raise ValueError('Known previous training exposure or no independent split review')
    report = load_evidence(ref)
    if (report['task'] != task or report['deployed'] != deployed
            or not isinstance(report['reviewer'], str) or not report['reviewer'].strip()
            or report['independent'] is not True
            or any(type(report[k]) is not int or report[k] != 0 for k in ('unknown_groups','overlap_groups'))):
        raise ValueError('Missing independent group review or group overlap')


def validate_limits(limits):
    for field in LIMITS:
        value = limits.get(field)
        if not finite(value) or value < 0 or (field == 'min_active_improvement' and not 0 < value <= 1):
            raise ValueError(f'Missing or invalid threshold: {field}')
    for field in ('min_positive_groups', 'min_negative_groups'):
        if type(limits.get(field)) is not int or limits[field] <= 0:
            raise ValueError(f'Missing independent group budget: {field}')


def comparison(baseline, candidate, limits, channels):
    """Identical validation population; this checks quality only, not distribution rights."""
    validate_limits(limits)
    failures = []
    for key in ('val_n','val_pos','val_neg','val_active','val_inactive','active_pixels','inactive_pixels','zero_mask_pixels'):
        if type(baseline.get(key)) is not int or type(candidate.get(key)) is not int or baseline[key] != candidate[key]:
            failures.append('population:'+key)
    for key in ('baseline_mae_act_u8','baseline_mae_inactive_u8','baseline_mae_all_u8'):
        if not finite(baseline.get(key)) or candidate.get(key) != baseline[key]:
            failures.append('target:'+key)
    if not candidate.get('val_active') or not candidate.get('val_neg'):
        failures.append('empty_class')
    if channels == 4 and (candidate.get('zero_mask_max') != 0 or baseline.get('zero_mask_max') != 0):
        failures.append('protected_region')
    changes = {}
    for key, limit in [('mae_act_u8','min_active_improvement'),('mae_inactive_u8','max_inactive_increase_u8'),
                       ('inactive_fp_p99_u8','max_p99_increase_u8'),('mae_all_u8','max_full_increase_u8'),
                       ('neg_fp_u8','max_negative_increase_u8'),('cos','max_direction_drop'),
                       ('mag_ratio','max_amplitude_error_increase')]:
        a,b = baseline.get(key),candidate.get(key)
        if not finite(a) or not finite(b):
            failures.append('missing:'+key)
            continue
        if key=='mae_act_u8':
            if a <= 0 or b > a*(1-limits[limit]): failures.append(limit)
            changes[limit] = 1-b/a if a>0 else None
            continue
        delta = a-b if key=='cos' else abs(b-1)-abs(a-1) if key=='mag_ratio' else b-a
        changes[limit]=delta
        if delta > limits[limit]: failures.append(limit)
    if not finite(candidate.get('neg_fp_u8')) or candidate['neg_fp_u8'] > limits['max_negative_edit_u8']:
        failures.append('max_negative_edit_u8')
    return dict(changes=changes, failed=failures)


def admission(path, task, val):
    """Bind signoffs, group budgets and a full deployed validation to this exact task."""
    contract = json.loads(path.read_bytes())
    plan = contract['plan']
    if type(plan['version']) is not int or plan['task'] != task or plan['version'] != 1:
        raise ValueError('Quality contract does not bind this validation set and code')
    baseline = load_evidence(plan['baseline'])
    if (baseline['task'] != task or baseline['full_validation'] is not True or baseline['split'] != 'val'
            or type(baseline.get('source_exposure')) is not int or baseline['source_exposure'] != 0):
        raise ValueError('Missing full validation baseline without historical training exposure')
    deployed = (ML / baseline['deployed']['path']).resolve()
    if not deployed.is_relative_to(ML/'exports/retouch') or any(t in deployed.name.lower() for t in ('qyg','blemish')):
        raise ValueError('Invalid deployed reference')
    config = json.loads((ML.parent/'config/model-paths.json').read_bytes())
    configured = ML.parent/config['retouchModelsDir']/config['retouchModels'][task['feature']]['model']
    if deployed != configured.resolve() or hashlib.sha256(deployed.read_bytes()).hexdigest() != baseline['deployed']['sha256']:
        raise ValueError('Baseline no longer matches deployment')
    check_independence(baseline.get('independence_evidence'), task, baseline['deployed'], sum(r['exposure'] for r in val))
    if (baseline['independent'] is not True or baseline['selection_score'] is not None
            or any(task[k] != v for k, v in objective.selection_binding(val).items())
            or objective.ranking_score(baseline, task) is None):
        raise ValueError('Unverified validation independence, population or baseline metrics')
    # An existing signature for another revision must not carry over to this plan.
    for role in ROLES:
        review = load_evidence(contract['reviews'][role])
        if (review['role'] != role or review['plan_sha256'] != digest(plan) or review['approved'] is not True
                or not isinstance(review['reviewer'],str) or not review['reviewer'].strip()):
            raise ValueError(f'Missing review for this plan: {role}')
    scopes = defaultdict(list)
    for row in val:
        scopes[row['source_id']].append(row)
    if 'all' in scopes:
        raise ValueError('Source name all is reserved for the aggregate')
    scopes['all'] = val
    expected = task['evaluation_sources'].keys()
    if any(source.endswith('::unknown') for source in expected):
        raise ValueError('Unresolved data source')
    if scopes.keys() != plan['thresholds'].keys() or baseline['by_source'].keys() != expected or set(scopes) != {'all', *expected}:
        raise ValueError('Missing validation population, source thresholds or baseline')
    for name, rows in scopes.items():
        bounds = plan['thresholds'][name]
        validate_limits(bounds)
        for positive, label in ((True,'positive'),(False,'negative')):
            count = len({r['group'] for r in rows if r['is_positive'] is positive})
            if count < bounds['min_'+label+'_groups']:
                raise ValueError(f'Insufficient independent {label} groups for {name}: {count}')
        data = baseline if name=='all' else baseline['by_source'][name]
        positive_count = sum(r['is_positive'] for r in rows)
        expected_counts = {'val_n': len(rows), 'val_pos': positive_count, 'val_neg': len(rows)-positive_count}
        if any(type(data.get(k)) is not int or data[k] != v for k, v in expected_counts.items()):
            raise ValueError(f'Baseline population mismatch: {name}')
        if type(data.get('val_active')) is not int or not 0 < data['val_active'] <= positive_count:
            raise ValueError(f'Invalid active population: {name}')
        pixels = [data.get(k) for k in ('active_pixels', 'inactive_pixels', 'zero_mask_pixels')]
        if (any(type(n) is not int or n < 0 for n in pixels) or pixels[0] < data['val_active']
                or pixels[1] < data['val_inactive'] or sum(pixels) != len(rows) * task['native_size'] ** 2
                or (task['in_ch'] == 3 and pixels[2]) or data.get('negative_acceptance_blocked') is not False):
            raise ValueError(f'Invalid pixel counts or missing editable negatives: {name}')
        needed = ('mae_act_u8','mae_inactive_u8','inactive_fp_p99_u8','mae_all_u8','neg_fp_u8','cos','mag_ratio',
                  'baseline_mae_act_u8','baseline_mae_inactive_u8','baseline_mae_all_u8')
        if any(not finite(data.get(k)) for k in needed):
            raise ValueError(f'Incomplete baseline for {name}')
        if task['in_ch']==4 and (not finite(data.get('zero_mask_max')) or data['zero_mask_max']!=0):
            raise ValueError(f'Baseline zero-mask failure: {name}')
    return contract,baseline


def review_epoch(metrics,contract,baseline):
    plan=contract['plan']
    task = plan['task']
    if (set(plan['thresholds']) != {'all', *task['evaluation_sources']} or baseline['task'] != task
            or metrics['target_thresholds'] != plan['thresholds']):
        raise ValueError('Missing or changed review scope, task or thresholds')
    objective.require_full(baseline, task)
    score = objective.ranking_score(metrics, task)
    if not finite(score) or not finite(metrics['selection_score']) or metrics['selection_score'] != score:
        raise ValueError('Expected a reproducible full validation selection score')
    results={}
    for name,limits in plan['thresholds'].items():
        ref = baseline if name=='all' else baseline['by_source'][name]
        cur = metrics if name=='all' else metrics['by_source'][name]
        results[name]=comparison(ref,cur,limits,plan['task']['in_ch'])
    return dict(plan_sha256=digest(plan), scopes=results, passed=all(not r['failed'] for r in results.values()))
