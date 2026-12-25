"""M06 evaluation shared with the frozen candidate trainer. No approval semantics."""
from collections import defaultdict
import re

import numpy as np

import retouch_objective as objective


def source(name):
    match = re.search(r'(?:^|_)(ffhq|celeba|lapa|ep|crhd|ppr|comfy)(?:_|-)', name.lower())
    return match[1] if match else 'unknown'


def measure(x, target, output, mask, negative, channels, threshold_u8):
    if negative is not None and type(negative) is not bool:
        raise ValueError('label must be boolean or explicitly unknown')
    if not np.isfinite(output).all() or output.shape != target.shape or x.shape != target.shape:
        raise ValueError('Invalid output')
    valid = mask if channels == 4 else np.ones_like(mask)
    # Unlabelled rows are summarized separately, never used for scoring or class counts.
    row = objective._measure(x, target, output, valid, negative is not True, threshold_u8 / 255.)
    if negative is None:
        row.update(positive=None, weak=None)
    return row


def summary(rows):
    labelled = [r for r in rows if r['positive'] is not None]
    unknown = [r for r in rows if r['positive'] is None]
    result = objective._grouped(labelled)
    observed = {}
    for key in ('mae_act_u8', 'baseline_mae_act_u8', 'mae_all_u8', 'baseline_mae_all_u8',
                'mae_inactive_u8', 'inactive_fp_p99_u8', 'cos', 'mag_ratio', 'zero_mask_max'):
        values = [r[key] for r in unknown if r[key] is not None]
        observed[key] = (max(values) if key == 'zero_mask_max' else float(np.mean(values))) if values else None
    result.update(n=len(rows), unknown_label=len(unknown), groups=len({r['group'] for r in rows}),
                  unlabelled_diagnostic=observed)
    result['active_wins'] = sum(r['mae_act_u8'] < r['baseline_mae_act_u8'] for r in labelled if r['active_pixels'])
    result['selection_score'] = None
    return result


def aggregate(rows):
    sources = defaultdict(list)
    for row in rows:
        sources[row['source']].append(row)
    return dict(**summary(rows), by_source={k: summary(v) for k, v in sources.items()})
