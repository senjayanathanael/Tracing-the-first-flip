from pathlib import Path
from collections import Counter, defaultdict
from itertools import groupby
import csv
import math
import pandas as pd

STEP_LOG = Path('/.../step_decision_log.csv')
POOLED_BASE = Path('/.../base_metrics_all_generators_pooled.csv')
GENERATOR_BASE = Path('/.../base_metrics_by_generator.csv')

# If your file is saved in the other notebook folder, change GENERATOR_BASE to its path.
THRESHOLD_MODE = 'generator_detector'  # or 'generator_detector' (separate sensitivity analysis)
OUT = Path('/kaggle/working/first_flip_recovery_at_base_eer_' + THRESHOLD_MODE)
WRITE_EER_STEP_LOG = False  # True creates a much larger, recalculated step CSV

if THRESHOLD_MODE not in ('pooled_detector', 'generator_detector'):
    raise ValueError('Choose pooled_detector or generator_detector')
source = POOLED_BASE if THRESHOLD_MODE == 'pooled_detector' else GENERATOR_BASE
for path in (STEP_LOG, source):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; change its path at the top of the cell')
metrics = pd.read_csv(source)
key_cols = ['detector'] if THRESHOLD_MODE == 'pooled_detector' else ['generator', 'detector']
required_metric_cols = set(key_cols + ['stage', 'nearest_eer_threshold', 'eer_nearest_pct'])
if required_metric_cols - set(metrics.columns):
    raise ValueError(f'Missing metric columns: {required_metric_cols - set(metrics.columns)}')
if not metrics.stage.eq('Base').all() or metrics.duplicated(key_cols).any():
    raise ValueError('Expected exactly one Base EER-threshold row per threshold group')
threshold_map = {}
for item in metrics.itertuples(index=False):
    key = item.detector if THRESHOLD_MODE == 'pooled_detector' else (item.generator, item.detector)
    t = float(item.nearest_eer_threshold)
    if not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError(f'Invalid EER threshold for {key}: {t}')
    threshold_map[key] = (t, float(item.eer_nearest_pct))

OUT.mkdir(parents=True, exist_ok=True)
TRAJ_KEY = ('job_id', 'subset', 'generator_group', 'detector')
GROUP_COLS = ('subset', 'generator_group', 'detector', 'flip_direction')
overall = defaultdict(Counter)
by_level = defaultdict(Counter)
by_attack_level = defaultdict(Counter)
recovery = defaultdict(lambda: defaultdict(Counter))
seen_trajectories = set()

trajectory_cols = [
    *TRAJ_KEY, 'speaker', 'flip_direction', 'threshold_mode', 'eer_threshold',
    'base_eer_pct', 'p_spoof_clean', 'correct_clean_eer', 'correct_clean_0_5',
    'correct_L0_eer', 'correct_L5_eer', 'first_flip_level_eer',
    'first_flip_transformation', 'first_flip_parameter', 'first_flip_level_0_5',
    'first_recovery_level_eer', 'ever_recovered_later',
    'ended_correct_at_L5_after_flip', 'recovered_then_ended_wrong',
    'relapsed_after_recovery_anytime',
]
recovery_cols = [
    *TRAJ_KEY, 'speaker', 'flip_direction', 'eer_threshold', 'first_flip_level',
    'first_flip_transformation', 'first_flip_parameter',
    'has_later_level', 'first_recovery_level', 'ever_recovered_later',
    'ended_correct_at_L5_after_flip', 'recovered_then_ended_wrong',
    'relapsed_after_recovery_anytime',
]
step_cols = [
    *TRAJ_KEY, 'speaker', 'flip_direction', 'level', 'transformation', 'parameter',
    'eer_threshold', 'p_spoof_before', 'p_spoof_after', 'correct_before',
    'correct_after', 'at_risk_for_first_flip', 'first_flip_at_this_level',
    'transition',
]

def write_row(writer, data):
    writer.writerow(data)

def pct(num, den):
    return 100 * num / den if den else float('nan')

def save_table(filename, rows, columns):
    with (OUT / filename).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

def trajectory_key(row):
    return tuple(row[k] for k in TRAJ_KEY)

with STEP_LOG.open('r', newline='', encoding='utf-8') as log, \
     (OUT / 'trajectory_first_flips_eer.csv').open('w', newline='', encoding='utf-8') as traj_file, \
     (OUT / 'first_flip_recovery_trajectories_eer.csv').open('w', newline='', encoding='utf-8') as rec_file:
    reader = csv.DictReader(log)
    needed = set(TRAJ_KEY) | {
        'level', 'p_spoof_before', 'p_spoof_after', 'transformation', 'parameter',
        'speaker', 'flip_direction',
    }
    if needed - set(reader.fieldnames or []):
        raise ValueError(f'Step log missing columns: {needed - set(reader.fieldnames or [])}')
    traj_writer = csv.DictWriter(traj_file, fieldnames=trajectory_cols)
    rec_writer = csv.DictWriter(rec_file, fieldnames=recovery_cols)
    traj_writer.writeheader()
    rec_writer.writeheader()
    step_file = None
    try:
        if WRITE_EER_STEP_LOG:
            step_file = (OUT / 'step_decision_log_eer.csv').open('w', newline='', encoding='utf-8')
            step_writer = csv.DictWriter(step_file, fieldnames=step_cols)
            step_writer.writeheader()

        for key, stream in groupby(reader, key=trajectory_key):
            rows = list(stream)  # six rows only; the original writer makes them contiguous
            if key in seen_trajectories:
                raise ValueError(f'Noncontiguous/duplicate trajectory: {key}')
            seen_trajectories.add(key)
            if len(rows) != 6 or [r['level'] for r in rows] != [str(i) for i in range(6)]:
                raise ValueError(f'Expected consecutive L0-L5 for trajectory {key}')
            job_id, subset, generator, detector = key
            real = subset == 'bona_fide'
            direction = 'false_positive' if real else 'false_negative'
            if any(r['flip_direction'] != direction for r in rows):
                raise ValueError(f'Wrong flip_direction for trajectory {key}')
            threshold_key = detector if THRESHOLD_MODE == 'pooled_detector' else (generator, detector)
            if threshold_key not in threshold_map:
                raise ValueError(f'No Base EER threshold for {threshold_key}')
            threshold, eer_pct = threshold_map[threshold_key]
            before = [float(r['p_spoof_before']) for r in rows]
            after = [float(r['p_spoof_after']) for r in rows]
            if any(not math.isfinite(p) or p < 0 or p > 1 for p in before + after):
                raise ValueError(f'Invalid probability in trajectory {key}')
            if any(abs(before[i] - after[i-1]) > 1e-12 for i in range(1, 6)):
                raise ValueError(f'Previous/next level scores do not agree: {key}')

            # Use >=, the same convention as sklearn's ROC thresholds.
            def correct(p, t):
                pred_spoof = p >= t
                return pred_spoof != real
            clean = correct(before[0], threshold)
            decisions = [correct(p, threshold) for p in after]
            clean_05 = correct(before[0], 0.5)
            decisions_05 = [correct(p, 0.5) for p in after]
            first = next((i for i, good in enumerate(decisions) if not good), None) if clean else None
            first_05 = next((i for i, good in enumerate(decisions_05) if not good), None) if clean_05 else None
            group = (subset, generator, detector, direction)
            stats = overall[group]
            stats['n_trajectories'] += 1
            stats['n_correct_clean'] += int(clean)
            stats['n_correct_L0'] += int(decisions[0])
            stats['n_first_flips'] += int(first is not None)
            stats['n_correct_through_L5'] += int(clean and first is None)
            stats['n_correct_clean_0_5'] += int(clean_05)
            stats['n_first_flips_0_5'] += int(first_05 is not None)
            if clean and clean_05:
                stats['n_clean_correct_both'] += 1
                stats['n_flips_eer_on_common'] += int(first is not None)
                stats['n_flips_0_5_on_common'] += int(first_05 is not None)

            recovery_row = None
            first_recovery = None
            recovered = False
            has_later = first is not None and first < 5
            ended_correct = False
            ended_wrong_after_recovery = False
            relapsed = False
            if first is not None:
                for i in range(first + 1, 6):
                    if decisions[i]:
                        first_recovery = i
                        break
                recovered = first_recovery is not None
                ended_correct = bool(has_later and decisions[5])
                ended_wrong_after_recovery = bool(recovered and not ended_correct)
                relapsed = bool(recovered and any(not decisions[j] for j in range(first_recovery + 1, 6)))
                transformation = rows[first]['transformation']
                parameter = rows[first]['parameter']
                recovery_row = {
                    'job_id': job_id, 'subset': subset, 'generator_group': generator,
                    'detector': detector, 'speaker': rows[0]['speaker'],
                    'flip_direction': direction, 'eer_threshold': threshold,
                    'first_flip_level': first, 'first_flip_transformation': transformation,
                    'first_flip_parameter': parameter, 'has_later_level': int(has_later),
                    'first_recovery_level': '' if first_recovery is None else first_recovery,
                    'ever_recovered_later': int(recovered),
                    'ended_correct_at_L5_after_flip': int(ended_correct),
                    'recovered_then_ended_wrong': int(ended_wrong_after_recovery),
                    'relapsed_after_recovery_anytime': int(relapsed),
                }
                rec_writer.writerow(recovery_row)
                rec_keys = [
                    ('detector', (subset, direction, detector)),
                    ('detector_level', (subset, direction, detector, first)),
                    ('detector_generator', (subset, generator, direction, detector)),
                    ('detector_generator_level', (subset, generator, direction, detector, first)),
                ]
                for name, rec_key in rec_keys:
                    c = recovery[name][rec_key]
                    c['n_first_flips'] += 1
                    c['n_first_flips_with_later_level'] += int(has_later)
                    c['n_ever_recovered_later'] += int(recovered)
                    c['n_ended_correct_at_L5'] += int(ended_correct)
                    c['n_recovered_then_ended_wrong'] += int(ended_wrong_after_recovery)
                    c['n_relapsed_after_recovery_anytime'] += int(relapsed)

            traj_writer.writerow({
                'job_id': job_id, 'subset': subset, 'generator_group': generator,
                'detector': detector, 'speaker': rows[0]['speaker'],
                'flip_direction': direction, 'threshold_mode': THRESHOLD_MODE,
                'eer_threshold': threshold, 'base_eer_pct': eer_pct,
                'p_spoof_clean': before[0], 'correct_clean_eer': int(clean),
                'correct_clean_0_5': int(clean_05), 'correct_L0_eer': int(decisions[0]),
                'correct_L5_eer': int(decisions[5]),
                'first_flip_level_eer': '' if first is None else first,
                'first_flip_transformation': '' if first is None else transformation,
                'first_flip_parameter': '' if first is None else parameter,
                'first_flip_level_0_5': '' if first_05 is None else first_05,
                'first_recovery_level_eer': '' if first_recovery is None else first_recovery,
                'ever_recovered_later': int(recovered),
                'ended_correct_at_L5_after_flip': int(ended_correct),
                'recovered_then_ended_wrong': int(ended_wrong_after_recovery),
                'relapsed_after_recovery_anytime': int(relapsed),
            })
            for i, r in enumerate(rows):
                prev_correct = clean if i == 0 else decisions[i - 1]
                c_to_w = prev_correct and not decisions[i]
                w_to_c = not prev_correct and decisions[i]
                at_risk = clean and (first is None or i <= first)
                first_here = first == i
                level_key = (*group, i)
                attack_key = (*group, i, r['transformation'])
                for c in (by_level[level_key], by_attack_level[attack_key]):
                    c['n_at_risk'] += int(at_risk)
                    c['n_first_flips'] += int(first_here)
                    c['n_correct_before_step'] += int(prev_correct)
                    c['n_correct_to_wrong'] += int(c_to_w)
                    c['n_wrong_to_correct'] += int(w_to_c)
                if WRITE_EER_STEP_LOG:
                    transition = ('correct_to_wrong' if c_to_w else 'wrong_to_correct' if w_to_c
                                  else 'stayed_correct' if decisions[i] else 'stayed_wrong')
                    step_writer.writerow({
                        'job_id': job_id, 'subset': subset, 'generator_group': generator,
                        'detector': detector, 'speaker': rows[0]['speaker'],
                        'flip_direction': direction, 'level': i,
                        'transformation': r['transformation'], 'parameter': r['parameter'],
                        'eer_threshold': threshold, 'p_spoof_before': before[i],
                        'p_spoof_after': after[i], 'correct_before': int(prev_correct),
                        'correct_after': int(decisions[i]), 'at_risk_for_first_flip': int(at_risk),
                        'first_flip_at_this_level': int(first_here), 'transition': transition,
                    })
            if len(seen_trajectories) % 10000 == 0:
                print(f'Processed {len(seen_trajectories):,} trajectories', flush=True)
    finally:
        if step_file is not None:
            step_file.close()

if not overall:
    raise ValueError('Step log contained no trajectories')

def group_dict(key):
    return dict(zip(GROUP_COLS, key))

overall_rows = []
for key, c in sorted(overall.items()):
    tkey = key[2] if THRESHOLD_MODE == 'pooled_detector' else (key[1], key[2])
    threshold, base_eer = threshold_map[tkey]
    n = c['n_correct_clean']
    n05 = c['n_correct_clean_0_5']
    common = c['n_clean_correct_both']
    if c['n_first_flips'] > n or c['n_first_flips_0_5'] > n05:
        raise ValueError(f'First-flip count exceeds clean-correct count: {key}')
    overall_rows.append({
        **group_dict(key), 'threshold_mode': THRESHOLD_MODE, 'eer_threshold': threshold,
        'base_eer_pct': base_eer, 'n_trajectories': c['n_trajectories'],
        'n_correct_clean': n, 'n_incorrect_clean': c['n_trajectories'] - n,
        'n_correct_L0': c['n_correct_L0'], 'n_first_flips': c['n_first_flips'],
        'n_correct_through_L5': c['n_correct_through_L5'],
        'first_flip_rate_pct_of_correct_clean': pct(c['n_first_flips'], n),
        'n_correct_clean_0_5': n05, 'n_first_flips_0_5': c['n_first_flips_0_5'],
        'first_flip_rate_0_5_pct': pct(c['n_first_flips_0_5'], n05),
        'n_clean_correct_both': common,
        'n_flips_eer_on_common': c['n_flips_eer_on_common'],
        'n_flips_0_5_on_common': c['n_flips_0_5_on_common'],
        'flip_rate_eer_on_common_pct': pct(c['n_flips_eer_on_common'], common),
        'flip_rate_0_5_on_common_pct': pct(c['n_flips_0_5_on_common'], common),
    })
save_table('first_flip_rates_by_detector_generator_subset.csv', overall_rows, list(overall_rows[0]))

level_rows = []
for key, c in sorted(by_level.items()):
    group, level = key[:4], key[4]
    n_clean = overall[group]['n_correct_clean']
    level_rows.append({
        **group_dict(group), 'level': level, **dict(c),
        'first_flip_pct_of_at_risk': pct(c['n_first_flips'], c['n_at_risk']),
        'first_flip_pct_of_correct_clean': pct(c['n_first_flips'], n_clean),
        'any_correct_to_wrong_pct': pct(c['n_correct_to_wrong'], c['n_correct_before_step']),
    })
save_table('first_flip_rates_by_level.csv', level_rows, list(level_rows[0]))

attack_rows = []
for key, c in sorted(by_attack_level.items()):
    group, level, attack = key[:4], key[4], key[5]
    attack_rows.append({
        **group_dict(group), 'level': level, 'transformation': attack, **dict(c),
        'first_flip_pct_of_at_risk': pct(c['n_first_flips'], c['n_at_risk']),
        'any_correct_to_wrong_pct': pct(c['n_correct_to_wrong'], c['n_correct_before_step']),
    })
save_table('first_flip_rates_by_transformation_level.csv', attack_rows, list(attack_rows[0]))

REC_COLUMNS = {
    'detector': ['subset', 'flip_direction', 'detector'],
    'detector_level': ['subset', 'flip_direction', 'detector', 'first_flip_level'],
    'detector_generator': ['subset', 'generator_group', 'flip_direction', 'detector'],
    'detector_generator_level': ['subset', 'generator_group', 'flip_direction', 'detector', 'first_flip_level'],
}
for name, cols in REC_COLUMNS.items():
    entries = []
    for key, c in sorted(recovery[name].items()):
        denominator = c['n_first_flips_with_later_level']
        entries.append({
            **dict(zip(cols, key)), **dict(c),
            'ever_recovered_pct': pct(c['n_ever_recovered_later'], denominator),
            'ended_correct_at_L5_pct': pct(c['n_ended_correct_at_L5'], denominator),
            'recovered_then_ended_wrong_pct': pct(c['n_recovered_then_ended_wrong'], denominator),
            'relapsed_after_recovery_anytime_pct': pct(c['n_relapsed_after_recovery_anytime'], denominator),
        })
    if entries:
        save_table(f'first_flip_recovery_by_{name}.csv', entries, list(entries[0]))

print('Threshold mode:', THRESHOLD_MODE)
print('Saved outputs to:', OUT)
print('First flips: EER-threshold versus p>=0.5 (separate and common clean-correct denominators):')
display(pd.DataFrame(overall_rows).head(30).round(2))
if recovery['detector_generator_level']:
    print('Recovery after first flip:')
    display(pd.read_csv(OUT / 'first_flip_recovery_by_detector_generator_level.csv').head(30).round(2))
print('Recovery percentages exclude L5 first flips from the denominator because L5 has no later level.')
print('Bona-fide rows grouped by generator refer to the matched spoof job; the real recording was not synthesized.')