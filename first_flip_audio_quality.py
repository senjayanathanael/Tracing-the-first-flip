from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from IPython.display import display

REAL_JSON = Path('/.../batched_real_generation.json')
SPOOF_JSON = Path('/.../batched_generation.json')
OUTPUT_DIR = Path('/output_dir/')
THRESHOLD = 0.5
STOI_CUTOFF = 0.85
METRICS = ('utmos', 'pesq', 'stoi')
TEXT_SUBSETS = {
    'source_transcript': 'reference_text_spoof',
    'random_mcv_text': 'novel_text_spoof',
}

def levels_by_number(record, job_id):
    levels = record['levels']
    result = {int(entry['level']): entry for entry in levels}
    if len(levels) != 6 or set(result) != set(range(6)):
        raise ValueError(f'Job {job_id}: expected exactly one entry at each level L0-L5')
    return result

def spoof_probability(score, job_id, detector, level):
    value = float(score['spoof_probability'])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Job {job_id}, {detector}, {level}: invalid probability')
    return value

def predicted_class(probability):
    # Same threshold rule as your original first-flip cell.
    return 'spoof' if probability > THRESHOLD else 'real'

def attack_label(entry):
    attack = str(entry['attack_type']).lower()
    parameter = str(entry['attack_parameter'])
    if attack == 'compression':
        attack = parameter.split('_', 1)[0].lower()
    elif attack == 'background_noise':
        attack = 'cafe_background'
    return attack, parameter

def numeric_metric(entry, name):
    value = entry.get(name)
    if value is None:
        return np.nan
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if math.isfinite(value) else np.nan

def summarize(frame, group_columns):
    result = []
    for key, group in frame.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_columns, key))
        row['n_first_flips'] = len(group)
        for name in METRICS:
            values = group[name].dropna()
            row[f'{name}_n'] = len(values)
            row[f'{name}_median'] = values.median()
            row[f'{name}_p05'] = values.quantile(.05)
            row[f'{name}_p25'] = values.quantile(.25)
            row[f'{name}_p75'] = values.quantile(.75)
            row[f'{name}_p95'] = values.quantile(.95)
        valid_stoi = group['stoi'].dropna()
        row['pct_stoi_gt_0_85'] = (
            100 * (valid_stoi > STOI_CUTOFF).mean()
            if len(valid_stoi) else np.nan
        )
        result.append(row)
    return pd.DataFrame(result)

for path in (REAL_JSON, SPOOF_JSON):
    if not path.is_file():
        raise FileNotFoundError(f'Cannot find {path}; edit the path at the top of the cell')

print('Loading linked real and spoof manifests...')
with REAL_JSON.open(encoding='utf-8') as handle:
    real_manifest = json.load(handle)
with SPOOF_JSON.open(encoding='utf-8') as handle:
    spoof_manifest = json.load(handle)

real_by_job = {}
for record in real_manifest.values():
    job_id = str(record['identity']['planned_from_generated_job'])
    if job_id in real_by_job:
        raise ValueError(f'Duplicate real record for spoof job {job_id}')
    real_by_job[job_id] = record

flip_rows = []
seen_real = set()
initially_correct = {'false_positive': 0, 'false_negative': 0}

for spoof_record in spoof_manifest.values():
    job_id = str(spoof_record['job_id'])
    if job_id not in real_by_job:
        raise ValueError(f'No matched real record for spoof job {job_id}')
    real_record = real_by_job[job_id]
    seen_real.add(job_id)

    text_source = str(spoof_record['identity']['text_source_subset']).strip().lower()
    if text_source not in TEXT_SUBSETS:
        raise ValueError(f'Unknown spoof text subset for job {job_id}: {text_source}')
    generator = str(spoof_record['mode'])
    spoof_levels = levels_by_number(spoof_record, job_id)
    real_levels = levels_by_number(real_record, job_id)
    for level in range(6):
        if attack_label(spoof_levels[level]) != attack_label(real_levels[level]):
            raise ValueError(f'Job {job_id}: real/spoof transformations differ at L{level}')

    for subset, true_class, record, levels in (
        (TEXT_SUBSETS[text_source], 'spoof', spoof_record, spoof_levels),
        ('bona_fide', 'real', real_record, real_levels),
    ):
        direction = 'false_negative' if true_class == 'spoof' else 'false_positive'
        detectors = sorted(levels[0]['detector_scores'])
        clean_scores = record.get('detector_scores')
        if not isinstance(clean_scores, dict) or set(clean_scores) != set(detectors):
            raise ValueError(f'Job {job_id}, {subset}: clean detector scores are missing')
        for level in range(1, 6):
            if set(levels[level]['detector_scores']) != set(detectors):
                raise ValueError(f'Job {job_id}, {subset}: detector set changes at L{level}')

        for detector in detectors:
            p_clean = spoof_probability(clean_scores[detector], job_id,
                                         detector, 'clean')
            if predicted_class(p_clean) != true_class:
                continue
            initially_correct[direction] += 1

            p_before = p_clean
            for level in range(6):
                entry = levels[level]
                p_after = spoof_probability(entry['detector_scores'][detector],
                                            job_id, detector, level)
                if predicted_class(p_after) != true_class:
                    attack, parameter = attack_label(entry)
                    flip_rows.append({
                        'job_id': job_id,
                        'speaker': str(record['identity'].get('speaker_id', job_id)),
                        'subset': subset,
                        'generator_group': generator,
                        'detector': detector,
                        'flip_direction': direction,
                        'level': level,
                        'transformation': attack,
                        'parameter': parameter,
                        'p_spoof_before': p_before,
                        'p_spoof_after': p_after,
                        **{name: numeric_metric(entry, name) for name in METRICS},
                    })
                    break
                p_before = p_after

if seen_real != set(real_by_job):
    raise ValueError(f'{len(set(real_by_job) - seen_real)} real records have no spoof job')

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
flips = pd.DataFrame(flip_rows)
flips.to_csv(OUTPUT_DIR / 'first_flip_quality_events.csv', index=False)

by_direction_level = summarize(flips, ['flip_direction', 'level'])
by_subset_level = summarize(flips, ['subset', 'flip_direction', 'level'])
by_detector_level = summarize(flips, ['flip_direction', 'detector', 'level'])

by_direction_level.to_csv(OUTPUT_DIR / 'quality_by_direction_level.csv', index=False)
by_subset_level.to_csv(OUTPUT_DIR / 'quality_by_subset_level.csv', index=False)
by_detector_level.to_csv(OUTPUT_DIR / 'quality_by_detector_level.csv', index=False)

print('Initially correct detector-audio decisions:', initially_correct)
print('\nSaved to:', OUTPUT_DIR)
for path in sorted(OUTPUT_DIR.glob('*.csv')):
    print(' -', path.name)
print('STOI > 0.85 uses only flips with a recorded STOI value as its denominator.')
print('If L0 has no quality scores, its medians and percentage are blank.')