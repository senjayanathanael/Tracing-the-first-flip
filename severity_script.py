from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

REAL_JSON = Path("/.../batched_real_generation.json")
SPOOF_JSON = Path("/.../batched_generation.json")
OUTPUT_DIR = Path("/.../output_dir")
THRESHOLD = 0.5
INCLUDE_LEVEL_0 = False  # Report L1--L5 by default, but always check L0 for eligibility.
MIN_GROUP_SIZE = 100

# A first flip is the first error among trajectories classified correctly on
# clean audio. A trajectory remains eligible only while every preceding
# decision was correct. Output fields named 'new_error' count first flips.
# The model adjusts for detector, level, and generation-system condition.
# Standard errors are clustered by speaker.

def numeric_parameter(value):
    match = re.search(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)", str(value))
    return float(match.group()) if match else np.nan


def attack_and_severity(entry):
    attack = str(entry["attack_type"]).lower()
    parameter = str(entry["attack_parameter"])
    # Some manifests call the same cafe/background-noise operation by either name.
    if attack == "background_noise":
        attack = "cafe_background"
    if attack == "compression":
        codec, bitrate = parameter.split("_", 1)
        attack = codec.lower()
        value = numeric_parameter(bitrate)
        unit = "kbps"
        oriented = -value
    elif attack in {"gaussian_noise", "white_noise", "cafe_background", "bgm"}:
        value = numeric_parameter(parameter)
        unit = "SNR dB"
        oriented = -value
    elif attack == "resampling":
        value = numeric_parameter(parameter)
        unit = "sample rate Hz"
        oriented = -value
    elif attack == "reverb":
        value = numeric_parameter(parameter)
        unit = "room size"
        oriented = value
    else:
        raise ValueError(f"Unknown transformation {attack!r}; define its severity direction first")
    if not np.isfinite(value):
        raise ValueError(f"Cannot read severity of {attack}: {parameter!r}")
    return attack, value, oriented, unit


def levels_by_number(record):
    result = {}
    for entry in record["levels"]:
        level = int(entry["level"])
        if level in result:
            raise ValueError(f"Duplicate level {level}")
        result[level] = entry
    if set(result) != set(range(6)):
        raise ValueError(f"Expected levels 0--5; found {sorted(result)}")
    return result


def is_correct(score, audio_class):
    probability = float(score["spoof_probability"])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Invalid spoof probability: {probability}")
    return probability <= THRESHOLD if audio_class == "real" else probability > THRESHOLD


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    output = np.full(len(p_values), np.nan)
    valid = np.flatnonzero(np.isfinite(p_values))
    if len(valid):
        order = np.argsort(p_values[valid])
        ranked = p_values[valid][order] * len(valid) / np.arange(1, len(valid) + 1)
        output[valid[order]] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return output


for path in (REAL_JSON, SPOOF_JSON):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {path}; edit the path at the top of this cell")

print("Loading JSON manifests...")
with REAL_JSON.open("r", encoding="utf-8") as handle:
    real_manifest = json.load(handle)
with SPOOF_JSON.open("r", encoding="utf-8") as handle:
    spoof_manifest = json.load(handle)

real_by_spoof_job = {}
for record in real_manifest.values():
    job_id = str(record["identity"]["planned_from_generated_job"])
    if job_id in real_by_spoof_job:
        raise ValueError(f"Multiple real partners for spoof job {job_id}")
    real_by_spoof_job[job_id] = record

rows = []
for spoof_record in spoof_manifest.values():
    job_id = str(spoof_record["job_id"])
    if job_id not in real_by_spoof_job:
        raise ValueError(f"No real partner for spoof job {job_id}")
    real_record = real_by_spoof_job[job_id]
    spoof_levels = levels_by_number(spoof_record)
    real_levels = levels_by_number(real_record)

    for level in range(6):
        spoof_attack = attack_and_severity(spoof_levels[level])
        real_attack = attack_and_severity(real_levels[level])
        if spoof_attack != real_attack:
            raise ValueError(f"Unmatched transformation in job {job_id}, level {level}")

    for audio_class, record, levels in (
        ("real", real_record, real_levels),
        ("spoof", spoof_record, spoof_levels),
    ):
        speaker = str(record["identity"].get("speaker_id", job_id))
        generator = str(spoof_record.get("mode", "unknown"))
        previous_correct = {
            detector: is_correct(score, audio_class)
            for detector, score in record["detector_scores"].items()
        }
        correct_so_far = previous_correct.copy()
        for level in range(6):
            current = levels[level]
            attack, value, stronger_value, unit = attack_and_severity(current)
            for detector in previous_correct:
                before_correct = previous_correct[detector]
                eligible_for_first_flip = correct_so_far[detector]
                after_correct = is_correct(current["detector_scores"][detector], audio_class)
                previous_correct[detector] = after_correct
                correct_so_far[detector] = eligible_for_first_flip and after_correct

                # Track L0 before skipping its output, so a flip there excludes later levels.
                if level == 0 and not INCLUDE_LEVEL_0:
                    continue

                rows.append({
                    "pair_id": job_id,
                    "speaker": speaker,
                    "generator": generator,
                    "audio_class": audio_class,
                    "detector": detector,
                    "level": level,
                    "attack": attack,
                    "parameter_value": value,
                    "parameter_unit": unit,
                    "stronger_value": stronger_value,
                    "correct_before": int(before_correct),
                    "correct_after": int(after_correct),
                    "eligible_for_first_flip": int(eligible_for_first_flip),
                    "retained_correct": int(eligible_for_first_flip and after_correct),
                    "new_error": int(eligible_for_first_flip and not after_correct),
                })

observations = pd.DataFrame(rows)
eligible = observations.loc[observations.eligible_for_first_flip.eq(1)].copy()
if eligible.empty:
    raise ValueError("No decisions were eligible for a first flip at the included levels")

# Standardize separately for each transformation. +1 is one observed SD
# stronger within that transformation, never across different transformations.
severity_stats = eligible.groupby("attack", observed=True).stronger_value.agg(["mean", "std"])
eligible = eligible.join(severity_stats, on="attack")
eligible["severity_z"] = (eligible.stronger_value - eligible["mean"]) / eligible["std"]

# Empirical first-flip rates among trajectories still eligible at each step.
by_setting = (
    eligible.groupby(["attack", "parameter_unit", "parameter_value", "audio_class"], observed=True)
    .agg(n_initially_correct=("new_error", "size"), new_errors=("new_error", "sum"))
    .reset_index()
)
by_setting["retained_correct_pct"] = 100 * (1 - by_setting.new_errors / by_setting.n_initially_correct)
by_setting["new_error_pct"] = 100 * by_setting.new_errors / by_setting.n_initially_correct

by_detector = (
    eligible.groupby(["attack", "parameter_value", "audio_class", "detector"], observed=True)
    .agg(n_initially_correct=("new_error", "size"), new_errors=("new_error", "sum"))
    .reset_index()
)
by_detector["retained_correct_pct"] = 100 * (1 - by_detector.new_errors / by_detector.n_initially_correct)
by_detector["new_error_pct"] = 100 * by_detector.new_errors / by_detector.n_initially_correct

# Per-level tables count first flips among trajectories that stayed correct
# on clean audio and at each earlier level.
by_level_setting = (
    eligible.groupby(
        ["attack", "parameter_unit", "parameter_value", "audio_class", "level"],
        observed=True,
    )
    .agg(n_initially_correct=("new_error", "size"), new_errors=("new_error", "sum"))
    .reset_index()
)
by_level_setting["new_error_pct"] = (
    100 * by_level_setting.new_errors / by_level_setting.n_initially_correct
)
by_level_setting["retained_correct_pct"] = 100 - by_level_setting.new_error_pct

by_level_detector = (
    eligible.groupby(
        ["attack", "parameter_unit", "parameter_value", "audio_class", "level", "detector"],
        observed=True,
    )
    .agg(n_initially_correct=("new_error", "size"), new_errors=("new_error", "sum"))
    .reset_index()
)
by_level_detector["new_error_pct"] = (
    100 * by_level_detector.new_errors / by_level_detector.n_initially_correct
)
by_level_detector["retained_correct_pct"] = 100 - by_level_detector.new_error_pct

# One adjusted severity association per transformation and audio class.
# An odds ratio above 1 indicates higher first-flip odds at stronger settings.
model_rows = []
for (attack, audio_class), group in eligible.groupby(["attack", "audio_class"], observed=True):
    common = {
        "attack": attack,
        "audio_class": audio_class,
        "n_initially_correct": len(group),
        "n_speakers": group.speaker.nunique(),
        "new_errors": int(group.new_error.sum()),
        "severity_levels": group.parameter_value.nunique(),
        "unit": group.parameter_unit.iloc[0],
        "mildest_setting": group.loc[group.stronger_value.idxmin(), "parameter_value"],
        "strongest_setting": group.loc[group.stronger_value.idxmax(), "parameter_value"],
    }
    if (len(group) < MIN_GROUP_SIZE or group.speaker.nunique() < 2
            or group.severity_z.nunique() < 2 or group.new_error.nunique() < 2):
        model_rows.append({**common, "status": "insufficient data or no outcome variation"})
        continue

    formula = "new_error ~ severity_z + C(level) + C(detector) + C(generator)"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fitted = smf.glm(
                formula=formula,
                data=group,
                family=sm.families.Binomial(),
            ).fit(
                cov_type="cluster",
                cov_kwds={"groups": group.speaker},
                maxiter=100,
            )
        coefficient = float(fitted.params["severity_z"])
        standard_error = float(fitted.bse["severity_z"])
        if not (np.isfinite(coefficient) and np.isfinite(standard_error)):
            raise ValueError("nonfinite model estimate")
        model_rows.append({
            **common,
            "status": "ok",
            "odds_ratio_new_error_per_1sd_stronger": float(np.exp(coefficient)),
            "ci95_low": float(np.exp(coefficient - 1.96 * standard_error)),
            "ci95_high": float(np.exp(coefficient + 1.96 * standard_error)),
            "p_value": float(fitted.pvalues["severity_z"]),
        })
    except (ValueError, np.linalg.LinAlgError) as error:
        model_rows.append({**common, "status": f"model failed: {error}"})

models = pd.DataFrame(model_rows)
models["q_bh"] = bh_adjust(models.get("p_value", pd.Series(np.nan, index=models.index)))

# The severity-by-level interaction tests whether the association between a
# stronger setting and first flips differs by level.
level_model_rows = []
interaction_rows = []
for (attack, audio_class), group in eligible.groupby(["attack", "audio_class"], observed=True):
    levels = sorted(group.level.unique())
    common = {"attack": attack, "audio_class": audio_class}
    if (len(levels) < 2 or len(group) < MIN_GROUP_SIZE or group.speaker.nunique() < 2
            or group.severity_z.nunique() < 2 or group.new_error.nunique() < 2):
        interaction_rows.append({**common, "status": "insufficient data or no outcome variation"})
        continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fitted = smf.glm(
                formula="new_error ~ severity_z * C(level) + C(detector) + C(generator)",
                data=group,
                family=sm.families.Binomial(),
            ).fit(
                cov_type="cluster",
                cov_kwds={"groups": group.speaker},
                maxiter=100,
            )

        names = list(fitted.params.index)
        slope_name = "severity_z"
        interaction_names = [f"severity_z:C(level)[T.{level}]" for level in levels[1:]]
        if slope_name not in names or any(name not in names for name in interaction_names):
            raise ValueError("Missing severity-by-level coefficient")
        covariance = fitted.cov_params().to_numpy()
        if not (np.isfinite(fitted.params.to_numpy()).all()
                and np.isfinite(covariance).all()):
            raise ValueError("Nonfinite model estimate")

        for level in levels:
            weights = np.zeros(len(names))
            weights[names.index(slope_name)] = 1
            if level != levels[0]:
                weights[names.index(f"severity_z:C(level)[T.{level}]")] = 1
            coefficient = float(weights @ fitted.params.to_numpy())
            standard_error = float(np.sqrt(weights @ covariance @ weights))
            p_value = float(fitted.t_test(weights).pvalue)
            level_group = group.loc[group.level.eq(level)]
            level_model_rows.append({
                **common,
                "level": int(level),
                "n_initially_correct": len(level_group),
                "new_errors": int(level_group.new_error.sum()),
                "odds_ratio_new_error_per_1sd_stronger": float(np.exp(coefficient)),
                "ci95_low": float(np.exp(coefficient - 1.96 * standard_error)),
                "ci95_high": float(np.exp(coefficient + 1.96 * standard_error)),
                "p_value": p_value,
                "status": "ok",
            })

        contrast = np.zeros((len(interaction_names), len(names)))
        for row_index, name in enumerate(interaction_names):
            contrast[row_index, names.index(name)] = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            interaction_p = float(fitted.wald_test(contrast).pvalue)
        interaction_rows.append({
            **common,
            "n_initially_correct": len(group),
            "n_levels": len(levels),
            "interaction_p_value": interaction_p,
            "status": "ok",
        })
    except (ValueError, np.linalg.LinAlgError) as error:
        interaction_rows.append({**common, "status": f"model failed: {error}"})

level_models = pd.DataFrame(level_model_rows)
if not level_models.empty:
    level_models["q_bh"] = bh_adjust(level_models.p_value)
interactions = pd.DataFrame(interaction_rows)
interactions["interaction_q_bh"] = bh_adjust(
    interactions.get("interaction_p_value", pd.Series(np.nan, index=interactions.index))
)

# Show how many observations remain eligible at each level and setting.
eligibility = (
    observations.groupby(["attack", "audio_class", "level", "parameter_value"], observed=True)
    .agg(
        n_total=("correct_before", "size"),
        n_correct_before=("correct_before", "sum"),
        n_eligible_for_first_flip=("eligible_for_first_flip", "sum"),
    )
    .reset_index()
)
eligibility["correct_before_pct"] = 100 * eligibility.n_correct_before / eligibility.n_total
eligibility["first_flip_eligible_pct"] = (
    100 * eligibility.n_eligible_for_first_flip / eligibility.n_total
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
by_setting.to_csv(OUTPUT_DIR / "retention_by_severity.csv", index=False)
by_detector.to_csv(OUTPUT_DIR / "retention_by_severity_detector.csv", index=False)
by_level_setting.to_csv(OUTPUT_DIR / "retention_by_level_severity.csv", index=False)
by_level_detector.to_csv(OUTPUT_DIR / "retention_by_level_severity_detector.csv", index=False)
models.to_csv(OUTPUT_DIR / "adjusted_severity_associations.csv", index=False)
level_models.to_csv(OUTPUT_DIR / "adjusted_severity_by_level.csv", index=False)
interactions.to_csv(OUTPUT_DIR / "severity_level_interaction.csv", index=False)
eligibility.to_csv(OUTPUT_DIR / "eligibility_by_level_severity.csv", index=False)

print(f"\nSaved results to {OUTPUT_DIR}")