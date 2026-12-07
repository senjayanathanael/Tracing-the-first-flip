# Paste this entire file into ONE Kaggle notebook cell.
# It describes detector decisions; it does not fit a regression.
# A "first flip" means the first correct -> incorrect decision after clean audio.
# It may happen at L0 (the initial codec) or at any later level through L5.
# A trajectory already incorrect on clean audio is not eligible for that measure.
# The separate step log also records later flips and recoveries.

from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import math

import pandas as pd


REAL_JSON = Path("/.../batched_real_generation.json")
SPOOF_JSON = Path("/.../batched_generation.json")
OUTPUT_DIR = Path("/output_dir/")
THRESHOLD = 0.5

TEXT_SUBSETS = {
    "source_transcript": "reference_text_spoof",
    "random_mcv_text": "novel_text_spoof",
}


def levels_by_number(record, job_id):
    levels = record["levels"]
    by_number = {int(entry["level"]): entry for entry in levels}
    if len(levels) != 6 or set(by_number) != set(range(6)):
        raise ValueError(f"Job {job_id}: expected exactly one entry at each level L0-L5")
    return by_number


def spoof_probability(score, job_id, detector, level):
    p = float(score["spoof_probability"])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"Job {job_id}, detector {detector}, L{level}: invalid probability {p}")
    return p


def predicted_class(p):
    # This matches the threshold rule used in the previous Kaggle analyses.
    return "spoof" if p > THRESHOLD else "real"


def attack_label(entry):
    attack = str(entry["attack_type"]).lower()
    parameter = str(entry["attack_parameter"])
    if attack == "compression":
        attack = parameter.split("_", 1)[0].lower()
    elif attack == "background_noise":
        attack = "cafe_background"
    return attack, parameter


def new_counts():
    return {"n_trajectories": 0, "n_correct_clean": 0,
            "n_correct_L0": 0, "n_first_flips": 0,
            "n_correct_through_L5": 0}


def new_level_counts():
    return {"n_at_risk": 0, "n_first_flips": 0,
            "n_correct_before_step": 0, "n_correct_to_wrong": 0,
            "n_wrong_to_correct": 0}


def new_attack_counts():
    return {"n_at_risk": 0, "n_first_flips": 0,
            "n_correct_before_step": 0, "n_correct_to_wrong": 0}


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else float("nan")


def save_rows(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


for path in (REAL_JSON, SPOOF_JSON):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {path}; change the path at the top of this cell")

print("Loading manifests...")
with REAL_JSON.open("r", encoding="utf-8") as handle:
    real_manifest = json.load(handle)
with SPOOF_JSON.open("r", encoding="utf-8") as handle:
    spoof_manifest = json.load(handle)

real_by_job = {}
for record in real_manifest.values():
    job_id = str(record["identity"]["planned_from_generated_job"])
    if job_id in real_by_job:
        raise ValueError(f"More than one bona-fide record is linked to job {job_id}")
    real_by_job[job_id] = record

jobs = []
subset_counts = Counter()
for spoof_record in spoof_manifest.values():
    job_id = str(spoof_record["job_id"])
    if job_id not in real_by_job:
        raise ValueError(f"No bona-fide record is linked to spoof job {job_id}")
    text_source = str(spoof_record["identity"]["text_source_subset"]).strip().lower()
    if text_source not in TEXT_SUBSETS:
        raise ValueError(f"Job {job_id}: unknown identity.text_source_subset={text_source!r}")
    generator = str(spoof_record.get("mode", "unknown"))
    if generator == "unknown":
        raise ValueError(f"Job {job_id}: missing generator in spoof_record['mode']")
    subset = TEXT_SUBSETS[text_source]
    subset_counts[subset] += 1
    jobs.append((job_id, spoof_record, real_by_job[job_id], subset, generator))

unused_real = set(real_by_job) - {job[0] for job in jobs}
if unused_real:
    raise ValueError(f"{len(unused_real)} bona-fide records have no linked spoof job")

print("Jobs by spoof text condition:", dict(subset_counts))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

trajectory_columns = [
    "job_id", "speaker", "subset", "generator_group", "detector",
    "flip_direction", "correct_clean", "correct_L0", "correct_L5", "eligible_first_flip",
    "first_flip_level", "first_flip_transformation", "first_flip_parameter",
    "n_correct_to_wrong_transitions", "n_wrong_to_correct_transitions",
    "p_spoof_clean", "p_spoof_L0", "p_spoof_L5",
]
step_columns = [
    "job_id", "speaker", "subset", "generator_group", "detector",
    "flip_direction", "previous_level", "level", "transformation", "parameter",
    "p_spoof_before", "p_spoof_after", "prediction_before", "prediction_after",
    "correct_before", "correct_after", "transition", "at_risk_for_first_flip",
    "first_flip_at_this_level",
]

overall = defaultdict(new_counts)
by_level = defaultdict(new_level_counts)
by_attack_level = defaultdict(new_attack_counts)
trajectory_path = OUTPUT_DIR / "trajectory_first_flips.csv"
step_path = OUTPUT_DIR / "step_decision_log.csv"

with trajectory_path.open("w", newline="", encoding="utf-8") as trajectory_handle, \
     step_path.open("w", newline="", encoding="utf-8") as step_handle:
    trajectory_writer = csv.DictWriter(trajectory_handle, fieldnames=trajectory_columns)
    step_writer = csv.DictWriter(step_handle, fieldnames=step_columns)
    trajectory_writer.writeheader()
    step_writer.writeheader()

    for job_id, spoof_record, real_record, spoof_subset, generator in jobs:
        spoof_levels = levels_by_number(spoof_record, job_id)
        real_levels = levels_by_number(real_record, job_id)
        for level in range(6):
            spoof_attack = attack_label(spoof_levels[level])
            real_attack = attack_label(real_levels[level])
            if spoof_attack != real_attack:
                raise ValueError(f"Job {job_id}: bona-fide/spoof transformations differ at L{level}")

        for subset, audio_class, record, levels in (
            (spoof_subset, "spoof", spoof_record, spoof_levels),
            ("bona_fide", "real", real_record, real_levels),
        ):
            speaker = str(record["identity"].get("speaker_id", job_id))
            flip_direction = "false_negative" if audio_class == "spoof" else "false_positive"
            detectors = sorted(levels[0]["detector_scores"])
            if not detectors:
                raise ValueError(f"Job {job_id}, {subset}: no detector scores at L0")
            clean_scores = record.get("detector_scores")
            if not isinstance(clean_scores, dict) or set(clean_scores) != set(detectors):
                raise ValueError(
                    f"Job {job_id}, {subset}: clean detector scores must be present "
                    "for every detector to measure first flips from clean audio"
                )
            for level in range(1, 6):
                if set(levels[level]["detector_scores"]) != set(detectors):
                    raise ValueError(f"Job {job_id}, {subset}: detector set changes at L{level}")

            for detector in detectors:
                p_clean = spoof_probability(clean_scores[detector], job_id,
                                            detector, "clean")
                prediction_clean = predicted_class(p_clean)
                clean_correct = prediction_clean == audio_class
                probabilities = [
                    spoof_probability(levels[level]["detector_scores"][detector],
                                      job_id, detector, level)
                    for level in range(6)
                ]
                predictions = [predicted_class(p) for p in probabilities]
                correct = [prediction == audio_class for prediction in predictions]
                group = (subset, generator, detector)
                overall[group]["n_trajectories"] += 1
                overall[group]["n_correct_clean"] += int(clean_correct)
                if correct[0]:
                    overall[group]["n_correct_L0"] += 1

                first_flip_level = None
                first_flip_transformation = None
                first_flip_parameter = None
                n_correct_to_wrong = 0
                n_wrong_to_correct = 0

                for level in range(6):
                    attack, parameter = attack_label(levels[level])
                    level_key = (*group, level)
                    attack_key = (*group, level, attack)
                    before_correct = clean_correct if level == 0 else correct[level - 1]
                    before_p = p_clean if level == 0 else probabilities[level - 1]
                    before_prediction = prediction_clean if level == 0 else predictions[level - 1]
                    at_risk = bool(clean_correct and first_flip_level is None)
                    first_flip_now = bool(at_risk and not correct[level])
                    c_to_w = bool(before_correct and not correct[level])
                    w_to_c = bool(not before_correct and correct[level])

                    if at_risk:
                        by_level[level_key]["n_at_risk"] += 1
                        by_attack_level[attack_key]["n_at_risk"] += 1
                    if before_correct:
                        by_level[level_key]["n_correct_before_step"] += 1
                        by_attack_level[attack_key]["n_correct_before_step"] += 1
                    if c_to_w:
                        n_correct_to_wrong += 1
                        by_level[level_key]["n_correct_to_wrong"] += 1
                        by_attack_level[attack_key]["n_correct_to_wrong"] += 1
                    if w_to_c:
                        n_wrong_to_correct += 1
                        by_level[level_key]["n_wrong_to_correct"] += 1
                    if first_flip_now:
                        first_flip_level = level
                        first_flip_transformation = attack
                        first_flip_parameter = parameter
                        overall[group]["n_first_flips"] += 1
                        by_level[level_key]["n_first_flips"] += 1
                        by_attack_level[attack_key]["n_first_flips"] += 1

                    transition = (
                        "correct_to_wrong" if c_to_w else
                        "wrong_to_correct" if w_to_c else
                        "stayed_correct" if correct[level] else "stayed_wrong"
                    )
                    step_writer.writerow({
                        "job_id": job_id, "speaker": speaker, "subset": subset,
                        "generator_group": generator, "detector": detector,
                        "flip_direction": flip_direction,
                        "previous_level": "clean" if level == 0 else level - 1,
                        "level": level,
                        "transformation": attack, "parameter": parameter,
                        "p_spoof_before": before_p,
                        "p_spoof_after": probabilities[level],
                        "prediction_before": before_prediction,
                        "prediction_after": predictions[level],
                        "correct_before": int(before_correct),
                        "correct_after": int(correct[level]),
                        "transition": transition,
                        "at_risk_for_first_flip": int(at_risk),
                        "first_flip_at_this_level": int(first_flip_now),
                    })

                if clean_correct and first_flip_level is None:
                    overall[group]["n_correct_through_L5"] += 1
                trajectory_writer.writerow({
                    "job_id": job_id, "speaker": speaker, "subset": subset,
                    "generator_group": generator, "detector": detector,
                    "flip_direction": flip_direction,
                    "correct_clean": int(clean_correct),
                    "correct_L0": int(correct[0]),
                    "correct_L5": int(correct[5]),
                    "eligible_first_flip": int(clean_correct),
                    "first_flip_level": "" if first_flip_level is None else first_flip_level,
                    "first_flip_transformation": first_flip_transformation or "",
                    "first_flip_parameter": first_flip_parameter or "",
                    "n_correct_to_wrong_transitions": n_correct_to_wrong,
                    "n_wrong_to_correct_transitions": n_wrong_to_correct,
                    "p_spoof_clean": p_clean,
                    "p_spoof_L0": probabilities[0],
                    "p_spoof_L5": probabilities[5],
                })

overall_rows = []
level_rows = []
attack_rows = []
for (subset, generator, detector), counts in sorted(overall.items()):
    base = {"subset": subset, "generator_group": generator, "detector": detector,
            "flip_direction": "false_negative" if subset != "bona_fide" else "false_positive"}
    n_initial = counts["n_correct_clean"]
    n_flips = counts["n_first_flips"]
    overall_rows.append({
        **base, **counts,
        "n_incorrect_clean": counts["n_trajectories"] - n_initial,
        "first_flip_rate_pct_of_correct_clean": pct(n_flips, n_initial),
    })
    cumulative_flips = 0
    for level in range(6):
        item = by_level[(subset, generator, detector, level)]
        cumulative_flips += item["n_first_flips"]
        level_rows.append({
            **base, "level": level, **item,
            "first_flip_pct_of_at_risk": pct(item["n_first_flips"], item["n_at_risk"]),
            "first_flip_pct_of_correct_clean": pct(item["n_first_flips"], n_initial),
            "cumulative_first_flips": cumulative_flips,
            "cumulative_flip_pct_of_correct_clean": pct(cumulative_flips, n_initial),
            "any_correct_to_wrong_pct": pct(item["n_correct_to_wrong"],
                                              item["n_correct_before_step"]),
        })

for (subset, generator, detector, level, attack), item in sorted(by_attack_level.items()):
    attack_rows.append({
        "subset": subset, "generator_group": generator, "detector": detector,
        "flip_direction": "false_negative" if subset != "bona_fide" else "false_positive",
        "level": level, "transformation": attack, **item,
        "first_flip_pct_of_at_risk": pct(item["n_first_flips"], item["n_at_risk"]),
        "any_correct_to_wrong_pct": pct(item["n_correct_to_wrong"],
                                          item["n_correct_before_step"]),
    })

save_rows(OUTPUT_DIR / "first_flip_rates_by_detector_generator_subset.csv",
          overall_rows, list(overall_rows[0]))
save_rows(OUTPUT_DIR / "first_flip_rates_by_level.csv",
          level_rows, list(level_rows[0]))
save_rows(OUTPUT_DIR / "first_flip_rates_by_transformation_level.csv",
          attack_rows, list(attack_rows[0]))

print("\nSaved files to", OUTPUT_DIR)
for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(" -", path.name)
print("\nImportant: generator_group on bona_fide rows is the matched spoof job's")
print("generator. The bona-fide recording itself was not synthesized.")
print("First flips include clean -> L0 codec flips and L0 -> L1 through L4 -> L5.")
print("A trajectory is eligible only if its clean-audio decision is correct.")

print("\nCalculating recovery after the first flip...")

trajectory_df = pd.read_csv(trajectory_path)
step_df = pd.read_csv(step_path)

trajectory_key = ["job_id", "subset", "generator_group", "detector"]

# Keep only trajectories that were correct on clean audio and subsequently
# experienced a first correct-to-incorrect flip.
first_flips = trajectory_df.loc[
    (trajectory_df["eligible_first_flip"] == 1)
    & trajectory_df["first_flip_level"].notna(),
    trajectory_key
    + [
        "speaker",
        "flip_direction",
        "first_flip_level",
        "first_flip_transformation",
        "first_flip_parameter",
        "correct_L5",
    ],
].copy()

first_flips["first_flip_level"] = first_flips["first_flip_level"].astype(int)
first_flips["has_later_level"] = first_flips["first_flip_level"] < 5

# Attach the first-flip level to every step from the same trajectory and retain
# only observations occurring strictly after that first flip.
future_steps = step_df.merge(
    first_flips[trajectory_key + ["first_flip_level"]],
    on=trajectory_key,
    how="inner",
    validate="many_to_one",
)
future_steps = future_steps.loc[
    future_steps["level"] > future_steps["first_flip_level"]
].copy()

# The first later level at which the detector returns to the correct label.
first_recovery = (
    future_steps.loc[future_steps["correct_after"] == 1]
    .groupby(trajectory_key, as_index=False)["level"]
    .min()
    .rename(columns={"level": "first_recovery_level"})
)

first_flips = first_flips.merge(
    first_recovery,
    on=trajectory_key,
    how="left",
    validate="one_to_one",
)
first_flips["ever_recovered_later"] = (
    first_flips["first_recovery_level"].notna().astype(int)
)
first_flips["ended_correct_at_L5_after_flip"] = (
    first_flips["has_later_level"]
    & (first_flips["correct_L5"] == 1)
).astype(int)
first_flips["recovered_then_wrong_again"] = (
    (first_flips["ever_recovered_later"] == 1)
    & (first_flips["ended_correct_at_L5_after_flip"] == 0)
).astype(int)


def summarize_recovery(frame, group_columns):
    summary = (
        frame.groupby(group_columns, dropna=False, as_index=False)
        .agg(
            n_first_flips=("job_id", "size"),
            n_first_flips_with_later_level=("has_later_level", "sum"),
            n_ever_recovered_later=("ever_recovered_later", "sum"),
            n_ended_correct_at_L5=("ended_correct_at_L5_after_flip", "sum"),
            n_recovered_then_wrong_again=("recovered_then_wrong_again", "sum"),
        )
    )
    denominator = summary["n_first_flips_with_later_level"]
    summary["ever_recovered_pct"] = [
        pct(n, d)
        for n, d in zip(summary["n_ever_recovered_later"], denominator)
    ]
    summary["ended_correct_at_L5_pct"] = [
        pct(n, d)
        for n, d in zip(summary["n_ended_correct_at_L5"], denominator)
    ]
    summary["temporary_recovery_pct"] = [
        pct(n, d)
        for n, d in zip(summary["n_recovered_then_wrong_again"], denominator)
    ]
    return summary


# Pooled across generator groups, separately for each audio subset, detector,
# and first-flip level. This is the main per-detector/per-level recovery table.
recovery_by_detector_level = summarize_recovery(
    first_flips,
    ["subset", "flip_direction", "detector", "first_flip_level"],
)

# Pooled across both generator groups and first-flip levels. Its denominator is
# all first flips occurring at L0-L4 for the detector and subset.
recovery_by_detector = summarize_recovery(
    first_flips,
    ["subset", "flip_direction", "detector"],
)

# Detailed table retaining the matched generator group.
recovery_by_detector_generator_level = summarize_recovery(
    first_flips,
    [
        "subset",
        "generator_group",
        "flip_direction",
        "detector",
        "first_flip_level",
    ],
)

recovery_trajectory_path = OUTPUT_DIR / "first_flip_recovery_trajectories.csv"
recovery_detector_level_path = OUTPUT_DIR / "first_flip_recovery_by_detector_level.csv"
recovery_detector_path = OUTPUT_DIR / "first_flip_recovery_by_detector.csv"
recovery_detailed_path = (
    OUTPUT_DIR / "first_flip_recovery_by_detector_generator_level.csv"
)

first_flips.to_csv(recovery_trajectory_path, index=False)
recovery_by_detector_level.to_csv(recovery_detector_level_path, index=False)
recovery_by_detector.to_csv(recovery_detector_path, index=False)
recovery_by_detector_generator_level.to_csv(recovery_detailed_path, index=False)

print("\nSaved recovery files:")
for path in (
    recovery_trajectory_path,
    recovery_detector_level_path,
    recovery_detector_path,
    recovery_detailed_path,
):
    print(" -", path.name)

print(
    "\nRecovery percentages use first flips at L0-L4 as the denominator. "
    "A first flip at L5 is retained in the tables but has no later level in "
    "which recovery could be observed, so its recovery percentage is NaN."
)
