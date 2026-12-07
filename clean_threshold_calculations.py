from collections import defaultdict
from pathlib import Path
import math
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

try:
    import ijson
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ijson"])
    import ijson

GENERATED_JSON = Path("/.../batched_generation.json")
REAL_JSON = Path("/.../batched_real_generation.json")
OUTPUT_DIR = Path("/output_dir/")

THRESHOLD = 0.5

def iter_records(path):
    """Stream records from a JSON object keyed by record ID."""
    with path.open("rb") as handle:
        yield from ijson.kvitems(handle, "", use_float=True)


def base_scores(record, description, expected_detectors=None):
    """Read and validate ONLY the clean/base detector scores."""
    score_records = record["detector_scores"]
    detector_set = set(score_records)

    if not detector_set:
        raise ValueError(f"{description}: no base detector scores")

    if expected_detectors is not None and detector_set != expected_detectors:
        raise ValueError(
            f"{description}: detector set differs from other records. "
            f"Missing: {sorted(expected_detectors - detector_set)}; "
            f"extra: {sorted(detector_set - expected_detectors)}"
        )

    scores = {}
    for detector, entry in score_records.items():
        p = float(entry["spoof_probability"])
        if not math.isfinite(p) or not (0 <= p <= 1):
            raise ValueError(
                f"{description}, {detector}: invalid spoof_probability {p}"
            )
        scores[detector] = p

    return scores


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def compute_metrics(bona_scores, spoof_scores):
    """EER from the ROC curve; all other decision metrics at p >= 0.5."""
    bona = np.asarray(bona_scores, dtype=np.float64)
    spoof = np.asarray(spoof_scores, dtype=np.float64)

    if len(bona) == 0 or len(spoof) == 0:
        raise ValueError("Both bona-fide and spoof samples are required.")

    # Fixed-threshold decisions: equality is classified as SPOOF.
    bona_pred_spoof = bona > THRESHOLD
    spoof_pred_spoof = spoof > THRESHOLD

    tn = int((~bona_pred_spoof).sum())
    fp = int(bona_pred_spoof.sum())
    fn = int((~spoof_pred_spoof).sum())
    tp = int(spoof_pred_spoof.sum())

    n_bona = len(bona)
    n_spoof = len(spoof)
    n_total = n_bona + n_spoof

    spoof_recall = tp / n_spoof
    bona_recall = tn / n_bona
    fpr_fixed = fp / n_bona
    fnr_fixed = fn / n_spoof

    # EER: sweep thresholds rather than fixing the threshold at 0.5.
    labels = np.concatenate([
        np.zeros(n_bona, dtype=np.int8),
        np.ones(n_spoof, dtype=np.int8),
    ])
    scores = np.concatenate([bona, spoof])

    fpr_curve, tpr_curve, roc_thresholds = roc_curve(
        labels,
        scores,
        pos_label=1,
        drop_intermediate=False,
    )
    fnr_curve = 1.0 - tpr_curve

    # Same nearest-ROC-point convention used by your existing EER script.
    nearest = int(np.argmin(np.abs(fpr_curve - fnr_curve)))
    eer_nearest = (fpr_curve[nearest] + fnr_curve[nearest]) / 2.0

    # Also report the linearly interpolated FPR=FNR crossing.
    eer_interpolated = np.interp(
        0.0,
        fpr_curve - fnr_curve,
        fpr_curve,
    )

    return {
        "n_bona_fide": n_bona,
        "n_spoof": n_spoof,
        "n_total": n_total,
        "threshold_for_decision_metrics": THRESHOLD,
        "decision_rule": "spoof if p >= 0.5",

        # Confusion matrix; positive class = spoof.
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,

        # All metrics below use the FIXED p >= 0.5 rule.
        "accuracy_pct": pct(tp + tn, n_total),
        "precision_spoof_pct": pct(tp, tp + fp),
        "spoof_recall_pct": 100.0 * spoof_recall,
        "bona_fide_recall_pct": 100.0 * bona_recall,
        "f1_spoof_pct": pct(2 * tp, 2 * tp + fp + fn),
        "f1_bona_fide_pct": pct(2 * tn, 2 * tn + fp + fn),
        "macro_f1_pct": (
            pct(2 * tp, 2 * tp + fp + fn)
            + pct(2 * tn, 2 * tn + fp + fn)
        ) / 2.0,
        "balanced_accuracy_pct": 50.0 * (
            spoof_recall + bona_recall
        ),
        "fpr_at_0_5_pct": 100.0 * fpr_fixed,
        "fnr_at_0_5_pct": 100.0 * fnr_fixed,
        "balanced_error_at_0_5_pct": 50.0 * (
            fpr_fixed + fnr_fixed
        ),

        # EER and AUROC use the CONTINUOUS scores.
        "eer_nearest_pct": 100.0 * eer_nearest,
        "eer_interpolated_pct": 100.0 * eer_interpolated,
        "nearest_eer_threshold": float(
            roc_thresholds[nearest]
        ),
        "auroc": float(roc_auc_score(labels, scores)),
    }


for path in (GENERATED_JSON, REAL_JSON):
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find {path}\n"
            "Use Kaggle's file browser to copy its exact path."
        )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# These lists hold BASE probabilities only—not the ~190 MB manifests.
all_spoof = defaultdict(list)
all_bona = defaultdict(list)
spoof_by_generator = defaultdict(lambda: defaultdict(list))

generated_job_ids = set()
real_job_ids = set()
detector_set = None
n_generated = 0
n_real = 0

print("Streaming generated/spoof base scores...", flush=True)

for _, record in iter_records(GENERATED_JSON):
    job_id = str(record["job_id"])
    if job_id in generated_job_ids:
        raise ValueError(f"Duplicate generated job_id: {job_id}")
    generated_job_ids.add(job_id)

    generator = str(record.get("mode", "")).strip()
    if not generator:
        raise ValueError(f"Job {job_id}: missing generator mode")

    parsed = base_scores(
        record,
        f"Generated job {job_id}",
        expected_detectors=detector_set,
    )
    if detector_set is None:
        detector_set = set(parsed)

    for detector, probability in parsed.items():
        all_spoof[detector].append(probability)
        spoof_by_generator[generator][detector].append(probability)

    n_generated += 1
    if n_generated % 1000 == 0:
        print(f"  {n_generated:,} generated records", flush=True)


print("Streaming bona-fide/real base scores...", flush=True)

for _, record in iter_records(REAL_JSON):
    job_id = str(
        record["identity"]["planned_from_generated_job"]
    )
    if job_id in real_job_ids:
        raise ValueError(
            f"More than one bona-fide record linked to job {job_id}"
        )
    real_job_ids.add(job_id)

    parsed = base_scores(
        record,
        f"Bona-fide record linked to job {job_id}",
        expected_detectors=detector_set,
    )
    for detector, probability in parsed.items():
        all_bona[detector].append(probability)

    n_real += 1
    if n_real % 1000 == 0:
        print(f"  {n_real:,} bona-fide records", flush=True)


missing_real = generated_job_ids - real_job_ids
extra_real = real_job_ids - generated_job_ids

if missing_real or extra_real:
    raise ValueError(
        f"Job-link mismatch: {len(missing_real)} generated jobs "
        f"without a real record; {len(extra_real)} real records "
        "without a generated job."
    )

# MAIN result: all generators pooled, with all bona-fide controls pooled.
overall_rows = []
for detector in sorted(detector_set):
    overall_rows.append({
        "scope": "all_generators_pooled",
        "stage": "Base",
        "detector": detector,
        **compute_metrics(
            all_bona[detector],
            all_spoof[detector],
        ),
    })

overall_df = pd.DataFrame(overall_rows)
overall_path = OUTPUT_DIR / "base_metrics_all_generators_pooled.csv"
overall_df.to_csv(overall_path, index=False)

# Optional breakdown: one generator's spoof samples versus the same
# complete pooled bona-fide control set. Do not sum these real counts
# across generator rows; the control pool is intentionally reused.
generator_rows = []
for generator in sorted(spoof_by_generator):
    for detector in sorted(detector_set):
        generator_rows.append({
            "scope": "generator_vs_shared_bona_fide_pool",
            "stage": "Base",
            "generator": generator,
            "detector": detector,
            **compute_metrics(
                all_bona[detector],
                spoof_by_generator[generator][detector],
            ),
        })

generator_df = pd.DataFrame(generator_rows)
generator_path = OUTPUT_DIR / "base_metrics_by_generator.csv"
generator_df.to_csv(generator_path, index=False)

print(
    f"\nValidated {n_generated:,} generated records and "
    f"{n_real:,} linked bona-fide records."
)

print("\nSaved:")
print(" -", overall_path)
print(" -", generator_path)