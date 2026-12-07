from pathlib import Path
import json
import math
import pandas as pd

REAL_JSON = Path('/.../batched_real_generation.json')
SPOOF_JSON = Path('/.../batched_generation.json')
OUTPUT_DIR = Path('/output_dir/')
STOI_CUTOFF = 0.85
THRESHOLD = 0.5


def predicted_class(score):
    p = float(score['spoof_probability'])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f'Invalid spoof probability: {p}')
    return 'spoof' if p > THRESHOLD else 'real'


def analyze(path, true_class):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as handle:
        manifest = json.load(handle)
    records = manifest.items() if isinstance(manifest, dict) else enumerate(manifest)
    rows = []

    for record_key, record in records:
        audio_id = str(record_key)
        levels = {int(item['level']): item for item in record['levels']}
        if set(levels) != set(range(6)) or len(record['levels']) != 6:
            raise ValueError(f'{true_class} audio {audio_id}: expected L0-L5')
        clean_scores = record['detector_scores']
        detectors = sorted(clean_scores)

        for detector in detectors:
            first_flip_level = None
            clean_correct = predicted_class(clean_scores[detector]) == true_class
            if clean_correct:
                for k in range(6):
                    if predicted_class(levels[k]['detector_scores'][detector]) != true_class:
                        first_flip_level = k
                        break

            for k in range(6):
                eligible = clean_correct and (first_flip_level is None or k <= first_flip_level)
                if not eligible:
                    continue
                stoi = levels[k].get('stoi')
                try:
                    stoi = float(stoi)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(stoi) or stoi <= STOI_CUTOFF:
                    continue
                rows.append({
                    'audio_class': true_class,
                    'audio_id': audio_id,
                    'detector': detector,
                    'level': k,
                    'stoi': stoi,
                    'first_flip_here': int(first_flip_level == k),
                })
    return rows


rows = analyze(REAL_JSON, 'real') + analyze(SPOOF_JSON, 'spoof')
data = pd.DataFrame(rows)
if data.empty:
    raise ValueError('No levels with STOI > 0.85 were found')

# Each detector-audio trajectory contributes one decision at a given level.
by_detector = data.groupby(
    ['audio_class', 'detector', 'level'], as_index=False
).agg(
    n_eligible_audio_stoi_gt_0_85=('first_flip_here', 'size'),
    n_first_flipped=('first_flip_here', 'sum'),
)
by_detector['pct_first_flipped_given_stoi_gt_0_85'] = (
    100 * by_detector.n_first_flipped / by_detector.n_eligible_audio_stoi_gt_0_85
)

# Pooled across detectors: count a clip once if any detector is eligible,
# and once in the numerator if any eligible detector first flips.
one_row_per_audio = data.groupby(
    ['audio_class', 'audio_id', 'level'], as_index=False
).agg(first_flip_any_detector=('first_flip_here', 'max'))
by_level = one_row_per_audio.groupby(
    ['audio_class', 'level'], as_index=False
).agg(
    n_audio_eligible_on_any_detector_stoi_gt_0_85=('first_flip_any_detector', 'size'),
    n_audio_first_flipped_any_detector=('first_flip_any_detector', 'sum'),
)
by_level['pct_first_flipped_given_stoi_gt_0_85'] = (
    100 * by_level.n_audio_first_flipped_any_detector /
    by_level.n_audio_eligible_on_any_detector_stoi_gt_0_85
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
by_detector.to_csv(OUTPUT_DIR / 'eligible_flip_given_stoi_by_detector_level.csv', index=False)
by_level.to_csv(OUTPUT_DIR / 'eligible_flip_given_stoi_by_level_any_detector.csv', index=False)

print('Per-detector results:', OUTPUT_DIR / 'eligible_flip_given_stoi_by_detector_level.csv')