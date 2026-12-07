#!/usr/bin/env python3
"""Estimate transformation-at-level effects on detector spoof scores.

This script reads the two raw experiment JSON files, calculates the score
change produced at each cumulative level, and fits one mixed-effects model per
detector.  The model estimates separate effects for bona-fide and spoof audio
while accounting for repeated measurements of the same utterance.

Primary outcome
---------------
    delta_logit = logit(score_after) - logit(score_before)

Interpretation
--------------
* Bona-fide: positive change moves the sample toward an incorrect spoof label.
* Spoof:     negative change moves the sample toward an incorrect bona-fide label.
* ``adverse`` effects reverse the spoof sign, so positive always means movement
  toward the incorrect class.

Model fitted for every detector
-------------------------------
    delta_logit ~ C(audio_class) * C(attack_level)
                  + C(generator)
                  + C(audio_class):C(attack_name):severity_z
                  + (1 | utterance)

``severity_z`` is standardized within transformation family and oriented so
larger values represent stronger degradation: lower bitrate, lower SNR, lower
sample rate, or larger room size.

Usage
------------

    !python mixedlm_script.py \
      --spoof-json /kaggle/input/MY-DATA/batched_generation.json \
      --real-json /kaggle/input/MY-DATA/batched_real_generation.json
      
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from patsy import build_design_matrices
from scipy.special import expit, logit
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


LEVELS = tuple(range(6))
EPSILON = 1e-6

ATTACKS = (
    "compression_aac",
    "compression_mp3",
    "compression_opus",
    "gaussian_noise",
    "white_noise",
    "cafe_background",
    "bgm",
    "resampling",
    "reverb",
)

ATTACK_LABELS = {
    "compression_aac": "AAC",
    "compression_mp3": "MP3",
    "compression_opus": "Opus",
    "gaussian_noise": "Gaussian",
    "white_noise": "White",
    "cafe_background": "Bg. noise",
    "bgm": "BGM",
    "resampling": "Resample",
    "reverb": "Reverb",
}

DETECTOR_ORDER = (
    "rawnet_pretrained",
    "rawnet_asvspoof2024",
    "aasist_pretrained",
    "aasist_asvspoof2024",
    "whisper_whisper_frontend_mesonet",
    "rawbmamba_pretrained",
    "hyperpotter_pretrained",
    "slsforasvspoof_pretrained",
    "prosdd_asvspoof2019",
    "prosdd_asvspoof2024",
    "sonar-full_pretrained",
)

DETECTOR_LABELS = {
    "rawnet_pretrained": "RawNet2–2019",
    "rawnet_asvspoof2024": "RawNet2–ASVspoof 5",
    "aasist_pretrained": "AASIST–2019",
    "aasist_asvspoof2024": "AASIST–ASVspoof 5",
    "whisper_whisper_frontend_mesonet": "Whisper–MesoNet",
    "rawbmamba_pretrained": "RawBMamba",
    "hyperpotter_pretrained": "HyperPotter",
    "slsforasvspoof_pretrained": "XLS-R+SLS",
    "prosdd_asvspoof2019": "ProSDD–2019",
    "prosdd_asvspoof2024": "ProSDD–ASVspoof 5",
    "sonar-full_pretrained": "SONAR-Full",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spoof-json", type=Path, default=None)
    parser.add_argument("--real-json", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/transformation_mixedlm_results"),
    )
    parser.add_argument(
        "--detectors",
        nargs="*",
        default=None,
        help="Detector field names to fit. Default: all eleven known detectors.",
    )
    parser.add_argument(
        "--max-jobs-per-class",
        type=int,
        default=None,
        help="Optional debugging limit. Do not use for final reporting.",
    )
    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--save-long-table",
        action="store_true",
        help="Also save the potentially large row-level table as CSV.GZ.",
    )
    return parser.parse_args()


def discover_json(explicit: Path | None, filename: str) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"JSON file not found: {path}")
        return path

    candidates: List[Path] = []
    for root in (Path("/kaggle/input"), Path.cwd()):
        if root.exists():
            candidates.extend(path.resolve() for path in root.rglob(filename))
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"Could not find {filename}. Supply its location explicitly."
        )
    raise RuntimeError(
        f"Found multiple copies of {filename}:\n"
        + "\n".join(f"  {path}" for path in candidates)
        + "\nSupply the intended path explicitly."
    )


def iter_jobs(json_path: Path) -> Iterator[Tuple[str, Mapping]]:
    """Stream top-level JSON jobs with ijson when it is available."""
    try:
        import ijson  # type: ignore
    except ImportError:
        ijson = None

    if ijson is not None:
        with json_path.open("rb") as handle:
            yield from ijson.kvitems(handle, "")
        return

    print("ijson unavailable; loading the full JSON document into memory.")
    with json_path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    yield from document.items()


def normalized_attack(
    level_entry: Mapping,
    planned_entry: Mapping | None,
) -> Tuple[str, Dict]:
    planned_entry = planned_entry or {}
    name = planned_entry.get("attack_name") or level_entry.get("attack_type") or "unknown"
    parameters = planned_entry.get("parameters")
    if parameters is None:
        parameters = {"value": level_entry.get("attack_parameter")}
    return str(name), dict(parameters)


def numeric_value(value) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group()) if match else np.nan


def severity_information(attack_name: str, parameters: Mapping) -> Tuple[str, float, float]:
    """Return parameter name, original value and direction-normalized severity."""
    if attack_name.startswith("compression_"):
        value = numeric_value(parameters.get("bitrate"))
        return "bitrate_kbps", value, -value
    if attack_name in {
        "gaussian_noise",
        "white_noise",
        "cafe_background",
        "bgm",
    }:
        value = numeric_value(parameters.get("snr_db"))
        return "snr_db", value, -value
    if attack_name == "resampling":
        value = numeric_value(parameters.get("sample_rate"))
        return "sample_rate_hz", value, -value
    if attack_name == "reverb":
        value = numeric_value(parameters.get("room_size"))
        return "room_size", value, value
    return "unknown", np.nan, np.nan


def clipped_logit(probability: float) -> float:
    return float(logit(np.clip(float(probability), EPSILON, 1.0 - EPSILON)))


def build_change_table(
    spoof_json: Path,
    real_json: Path,
    detectors: Sequence[str],
    max_jobs_per_class: int | None,
) -> Tuple[pd.DataFrame, Dict]:
    records: List[Dict] = []
    validation = {
        "jobs_read": 0,
        "jobs_used": 0,
        "incomplete_jobs": 0,
        "missing_detector_scores": 0,
    }

    for audio_class, json_path in (("spoof", spoof_json), ("real", real_json)):
        print(f"Reading {audio_class}: {json_path}")
        used_in_class = 0
        for job_key, job in iter_jobs(json_path):
            if max_jobs_per_class is not None and used_in_class >= max_jobs_per_class:
                break
            validation["jobs_read"] += 1

            level_map = {int(entry["level"]): entry for entry in job.get("levels", [])}
            planned_map = {
                int(entry["level"]): entry for entry in job.get("planned_trajectory", [])
            }
            if any(level not in level_map for level in LEVELS):
                validation["incomplete_jobs"] += 1
                continue

            identity = job.get("identity", {})
            generator = str(job.get("mode", "unknown_generator"))
            subset = (
                identity.get("text_source_subset", "unknown_spoof_subset")
                if audio_class == "spoof"
                else identity.get("cohort", "unknown_real_subset")
            )
            utterance_id = f"{audio_class}:{job_key}"
            speaker_id = str(identity.get("speaker_id", "unknown_speaker"))
            source_pair_id = str(identity.get("source_pair_id", job_key))

            attack_by_level: Dict[int, Tuple[str, Dict]] = {}
            for level in LEVELS:
                attack_by_level[level] = normalized_attack(
                    level_map[level], planned_map.get(level)
                )

            base_scores = job.get("detector_scores", {})
            job_was_used = False
            for detector in detectors:
                base_entry = base_scores.get(detector)
                if base_entry is None:
                    validation["missing_detector_scores"] += 1
                    continue

                previous_probability = float(base_entry["spoof_probability"])
                previous_logit = clipped_logit(previous_probability)
                detector_complete = True
                detector_records: List[Dict] = []

                for level in LEVELS:
                    score_entry = level_map[level].get("detector_scores", {}).get(detector)
                    if score_entry is None:
                        validation["missing_detector_scores"] += 1
                        detector_complete = False
                        break

                    current_probability = float(score_entry["spoof_probability"])
                    current_logit = clipped_logit(current_probability)
                    attack_name, parameters = attack_by_level[level]
                    parameter_name, parameter_value, severity_raw = severity_information(
                        attack_name, parameters
                    )

                    delta_probability = current_probability - previous_probability
                    delta_logit = current_logit - previous_logit
                    adverse_sign = 1.0 if audio_class == "real" else -1.0

                    detector_records.append(
                        {
                            "job_key": job_key,
                            "job_id": job.get("job_id"),
                            "utterance_id": utterance_id,
                            "source_pair_id": source_pair_id,
                            "speaker_id": speaker_id,
                            "audio_class": audio_class,
                            "subset": str(subset),
                            "generator": generator,
                            "detector": detector,
                            "level": level,
                            "attack_name": attack_name,
                            "attack_level": f"L{level}:{attack_name}",
                            "parameter_name": parameter_name,
                            "parameter_value": parameter_value,
                            "severity_raw": severity_raw,
                            "parameters_json": json.dumps(
                                parameters, ensure_ascii=False, default=str
                            ),
                            "randomization_seed": planned_map.get(level, {}).get(
                                "randomization_seed",
                                level_map[level].get("randomization_seed"),
                            ),
                            "previous_spoof_probability": previous_probability,
                            "current_spoof_probability": current_probability,
                            "delta_probability": delta_probability,
                            "previous_logit": previous_logit,
                            "current_logit": current_logit,
                            "delta_logit": delta_logit,
                            "adverse_delta_probability": adverse_sign * delta_probability,
                            "adverse_delta_logit": adverse_sign * delta_logit,
                            "stoi": level_map[level].get("stoi"),
                            "pesq": level_map[level].get("pesq"),
                            "utmos": level_map[level].get("utmos"),
                        }
                    )
                    previous_probability = current_probability
                    previous_logit = current_logit

                if detector_complete:
                    records.extend(detector_records)
                    job_was_used = True

            if job_was_used:
                used_in_class += 1
                validation["jobs_used"] += 1

    table = pd.DataFrame.from_records(records)
    if table.empty:
        raise RuntimeError("No complete score-change records could be extracted.")

    severity_stats = table.groupby("attack_name")["severity_raw"].agg(["mean", "std"])
    table = table.join(severity_stats, on="attack_name")
    table["severity_z"] = np.where(
        table["std"].notna() & table["std"].gt(0),
        (table["severity_raw"] - table["mean"]) / table["std"],
        0.0,
    )
    table["severity_z"] = table["severity_z"].fillna(0.0)
    table = table.drop(columns=["mean", "std"])

    for column in (
        "audio_class",
        "generator",
        "detector",
        "attack_name",
        "attack_level",
        "subset",
    ):
        table[column] = table[column].astype("category")

    return table, validation


def fit_detector_model(data: pd.DataFrame, detector: str, maxiter: int):
    detector_data = data[data["detector"].astype(str) == detector].copy()
    detector_data = detector_data.dropna(subset=["delta_logit", "severity_z"])
    detector_data["audio_class"] = detector_data["audio_class"].cat.remove_unused_categories()
    detector_data["generator"] = detector_data["generator"].cat.remove_unused_categories()
    detector_data["attack_name"] = detector_data["attack_name"].cat.remove_unused_categories()
    detector_data["attack_level"] = detector_data["attack_level"].cat.remove_unused_categories()

    formula = (
        "delta_logit ~ C(audio_class) * C(attack_level) "
        "+ C(generator) "
        "+ C(audio_class):C(attack_name):severity_z"
    )

    model = smf.mixedlm(
        formula,
        data=detector_data,
        groups=detector_data["utterance_id"],
        re_formula="1",
    )

    attempted = []
    last_error = None
    result = None
    for method in ("lbfgs", "powell"):
        attempted.append(method)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                candidate = model.fit(
                    reml=False,
                    method=method,
                    maxiter=maxiter,
                    disp=False,
                )
            result = candidate
            warning_messages = " | ".join(str(item.message) for item in caught)
            if candidate.converged:
                break
        except Exception as error:  # keep a diagnostics row instead of aborting all models
            last_error = error

    if result is None:
        raise RuntimeError(
            f"MixedLM failed for {detector} using {attempted}: {last_error}"
        )

    return result, detector_data, warning_messages


def average_design_vector(result, grid: pd.DataFrame) -> pd.Series:
    # statsmodels <=0.14 exposes ``design_info`` while >=0.15 stores the same
    # Patsy object as ``model_spec``.
    design_info = getattr(result.model.data, "design_info", None)
    if design_info is None:
        design_info = result.model.data.model_spec
    matrix = build_design_matrices([design_info], grid, return_type="dataframe")[0]
    vector = matrix.mean(axis=0)
    return vector.reindex(result.fe_params.index, fill_value=0.0)


def contrast_statistics(result, vector: pd.Series) -> Tuple[float, float, float, float, float]:
    names = list(result.fe_params.index)
    vector = vector.reindex(names, fill_value=0.0)
    covariance = result.cov_params().loc[names, names]
    estimate = float(np.dot(vector, result.fe_params.loc[names]))
    variance = float(np.dot(vector, np.dot(covariance, vector)))
    standard_error = math.sqrt(max(variance, 0.0))
    lower = estimate - 1.96 * standard_error
    upper = estimate + 1.96 * standard_error
    p_value = float(2.0 * norm.sf(abs(estimate / standard_error))) if standard_error > 0 else np.nan
    return estimate, standard_error, lower, upper, p_value


def probability_change_from_logit_shift(previous_logits: np.ndarray, shift: float) -> float:
    if len(previous_logits) == 0 or not np.isfinite(shift):
        return np.nan
    return float(np.mean(expit(previous_logits + shift) - expit(previous_logits)))


def marginal_effects(result, detector_data: pd.DataFrame, detector: str) -> pd.DataFrame:
    generators = sorted(detector_data["generator"].astype(str).unique())
    combinations = (
        detector_data[["audio_class", "attack_level", "attack_name", "level"]]
        .drop_duplicates()
        .sort_values(["audio_class", "level", "attack_name"])
    )
    rows: List[Dict] = []

    for combination in combinations.itertuples(index=False):
        grid = pd.DataFrame(
            {
                "audio_class": [str(combination.audio_class)] * len(generators),
                "attack_level": [str(combination.attack_level)] * len(generators),
                "attack_name": [str(combination.attack_name)] * len(generators),
                "severity_z": [0.0] * len(generators),
                "generator": generators,
            }
        )
        vector = average_design_vector(result, grid)
        estimate, standard_error, lower, upper, p_value = contrast_statistics(result, vector)

        cell = detector_data[
            (detector_data["audio_class"].astype(str) == str(combination.audio_class))
            & (detector_data["attack_level"].astype(str) == str(combination.attack_level))
        ]
        previous_logits = cell["previous_logit"].to_numpy(float)
        probability_effect = probability_change_from_logit_shift(previous_logits, estimate)
        probability_lower = probability_change_from_logit_shift(previous_logits, lower)
        probability_upper = probability_change_from_logit_shift(previous_logits, upper)

        adverse_sign = 1.0 if str(combination.audio_class) == "real" else -1.0
        adverse_probability_bounds = sorted(
            [adverse_sign * probability_lower, adverse_sign * probability_upper]
        )

        rows.append(
            {
                "detector": detector,
                "audio_class": str(combination.audio_class),
                "level": int(combination.level),
                "attack_name": str(combination.attack_name),
                "attack_level": str(combination.attack_level),
                "n": len(cell),
                "estimate_delta_logit": estimate,
                "se_delta_logit": standard_error,
                "ci95_low_delta_logit": lower,
                "ci95_high_delta_logit": upper,
                "p_value": p_value,
                "estimate_adverse_delta_logit": adverse_sign * estimate,
                "estimate_delta_probability": probability_effect,
                "ci95_low_delta_probability": min(probability_lower, probability_upper),
                "ci95_high_delta_probability": max(probability_lower, probability_upper),
                "estimate_adverse_delta_probability": adverse_sign * probability_effect,
                "ci95_low_adverse_delta_probability": adverse_probability_bounds[0],
                "ci95_high_adverse_delta_probability": adverse_probability_bounds[1],
                "observed_mean_delta_probability": cell["delta_probability"].mean(),
                "observed_mean_adverse_delta_probability": cell[
                    "adverse_delta_probability"
                ].mean(),
            }
        )

    return pd.DataFrame(rows)


def severity_effects(result, detector_data: pd.DataFrame, detector: str) -> pd.DataFrame:
    generators = sorted(detector_data["generator"].astype(str).unique())
    rows: List[Dict] = []

    for audio_class in sorted(detector_data["audio_class"].astype(str).unique()):
        for attack_name in sorted(detector_data["attack_name"].astype(str).unique()):
            attack_levels = detector_data.loc[
                detector_data["attack_name"].astype(str) == attack_name,
                ["attack_level", "level"],
            ].drop_duplicates()
            if attack_levels.empty:
                continue
            representative = attack_levels.sort_values("level").iloc[0]

            base_grid = pd.DataFrame(
                {
                    "audio_class": [audio_class] * len(generators),
                    "attack_level": [str(representative["attack_level"])] * len(generators),
                    "attack_name": [attack_name] * len(generators),
                    "severity_z": [0.0] * len(generators),
                    "generator": generators,
                }
            )
            stronger_grid = base_grid.copy()
            stronger_grid["severity_z"] = 1.0
            contrast = average_design_vector(result, stronger_grid) - average_design_vector(
                result, base_grid
            )
            estimate, standard_error, lower, upper, p_value = contrast_statistics(
                result, contrast
            )
            adverse_sign = 1.0 if audio_class == "real" else -1.0
            rows.append(
                {
                    "detector": detector,
                    "audio_class": audio_class,
                    "attack_name": attack_name,
                    "contrast": "+1 SD stronger severity",
                    "estimate_delta_logit": estimate,
                    "se_delta_logit": standard_error,
                    "ci95_low_delta_logit": lower,
                    "ci95_high_delta_logit": upper,
                    "p_value": p_value,
                    "estimate_adverse_delta_logit": adverse_sign * estimate,
                }
            )
    return pd.DataFrame(rows)


def position_contrasts(result, detector_data: pd.DataFrame, detector: str) -> pd.DataFrame:
    generators = sorted(detector_data["generator"].astype(str).unique())
    rows: List[Dict] = []

    for audio_class in sorted(detector_data["audio_class"].astype(str).unique()):
        for attack_name in sorted(detector_data["attack_name"].astype(str).unique()):
            observed = (
                detector_data.loc[
                    detector_data["attack_name"].astype(str) == attack_name,
                    ["attack_level", "level"],
                ]
                .drop_duplicates()
                .sort_values("level")
            )
            if len(observed) < 2:
                continue
            reference = observed.iloc[0]

            def grid_for(attack_level: str) -> pd.DataFrame:
                return pd.DataFrame(
                    {
                        "audio_class": [audio_class] * len(generators),
                        "attack_level": [attack_level] * len(generators),
                        "attack_name": [attack_name] * len(generators),
                        "severity_z": [0.0] * len(generators),
                        "generator": generators,
                    }
                )

            reference_vector = average_design_vector(
                result, grid_for(str(reference["attack_level"]))
            )
            for target in observed.iloc[1:].itertuples(index=False):
                target_vector = average_design_vector(
                    result, grid_for(str(target.attack_level))
                )
                contrast = target_vector - reference_vector
                estimate, standard_error, lower, upper, p_value = contrast_statistics(
                    result, contrast
                )
                adverse_sign = 1.0 if audio_class == "real" else -1.0
                rows.append(
                    {
                        "detector": detector,
                        "audio_class": audio_class,
                        "attack_name": attack_name,
                        "reference_level": int(reference["level"]),
                        "target_level": int(target.level),
                        "estimate_delta_logit_difference": estimate,
                        "se": standard_error,
                        "ci95_low": lower,
                        "ci95_high": upper,
                        "p_value": p_value,
                        "estimate_adverse_logit_difference": adverse_sign * estimate,
                    }
                )
    return pd.DataFrame(rows)


def add_fdr_within_detector_class(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["p_fdr_bh"] = np.nan
    table["significant_fdr_05"] = False
    for _, indices in table.groupby(["detector", "audio_class"]).groups.items():
        indices = list(indices)
        valid = [index for index in indices if np.isfinite(table.loc[index, "p_value"])]
        if not valid:
            continue
        rejected, adjusted, _, _ = multipletests(
            table.loc[valid, "p_value"].to_numpy(float),
            alpha=0.05,
            method="fdr_bh",
        )
        table.loc[valid, "p_fdr_bh"] = adjusted
        table.loc[valid, "significant_fdr_05"] = rejected
    return table


def plot_detector_panels(
    effects: pd.DataFrame,
    detectors: Sequence[str],
    audio_class: str,
    output_dir: Path,
    dpi: int,
) -> None:
    subset = effects[effects["audio_class"] == audio_class].copy()
    if subset.empty:
        return

    values = 100.0 * subset["estimate_adverse_delta_probability"]
    finite = np.abs(values[np.isfinite(values)])
    color_limit = max(1.0, float(np.nanpercentile(finite, 98))) if len(finite) else 1.0

    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.titlesize": 10,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )

    ncols = 3
    nrows = math.ceil(len(detectors) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows), squeeze=False)
    normalization = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
    image = None

    for index, detector in enumerate(detectors):
        axis = axes.flat[index]
        detector_subset = subset[subset["detector"] == detector]
        matrix = detector_subset.pivot(
            index="level", columns="attack_name", values="estimate_adverse_delta_probability"
        ).reindex(index=LEVELS, columns=ATTACKS)
        significance = detector_subset.pivot(
            index="level", columns="attack_name", values="significant_fdr_05"
        ).reindex(index=LEVELS, columns=ATTACKS)

        annotations = np.full(matrix.shape, "", dtype=object)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix.iloc[row, column]
                if np.isfinite(value):
                    star = "*" if bool(significance.iloc[row, column]) else ""
                    annotations[row, column] = f"{100 * value:+.1f}{star}"

        image = sns.heatmap(
            100.0 * matrix,
            mask=matrix.isna(),
            annot=annotations,
            fmt="",
            cmap="RdBu_r",
            norm=normalization,
            linewidths=0.6,
            linecolor="white",
            cbar=False,
            ax=axis,
        )
        axis.set_title(DETECTOR_LABELS.get(detector, detector))
        axis.set_xlabel("")
        axis.set_ylabel("Cumulative level")
        axis.set_xticklabels([ATTACK_LABELS[name] for name in ATTACKS], rotation=35, ha="right")
        axis.set_yticklabels([f"L{level}" for level in LEVELS], rotation=0)

    for index in range(len(detectors), nrows * ncols):
        axes.flat[index].axis("off")

    class_phrase = "bona-fide → spoof" if audio_class == "real" else "spoof → bona-fide"
    single_row = nrows == 1
    figure.suptitle(
        f"Model-estimated adverse score shifts: {class_phrase}",
        fontsize=15,
        y=0.99,
    )
    figure.text(
        0.5,
        0.925 if single_row else 0.965,
        "Cells show average marginal movement toward the incorrect class (percentage points); * BH-FDR < .05",
        ha="center",
        fontsize=9,
    )

    scalar_mappable = plt.cm.ScalarMappable(norm=normalization, cmap="RdBu_r")
    scalar_mappable.set_array([])
    colorbar = figure.colorbar(
        scalar_mappable,
        ax=list(axes.flat),
        fraction=0.018,
        pad=0.012,
    )
    colorbar.set_label("Adverse change (percentage points)")
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))

    figure.text(
        0.01,
        0.005,
        "Effects are evaluated at mean within-family severity and averaged equally across generator strata. Gray cells were not observed by design.",
        fontsize=8,
        style="italic",
    )
    figure.subplots_adjust(
        top=0.82 if single_row else 0.92,
        bottom=0.22 if single_row else 0.08,
        left=0.06,
        right=0.91,
        hspace=0.45,
        wspace=0.18,
    )

    stem = f"mixedlm_adverse_effects_{audio_class}"
    figure.savefig(output_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(figure)


def notebook_args() -> argparse.Namespace:
    return argparse.Namespace(
        spoof_json=Path(KAGGLE_SPOOF_JSON) if KAGGLE_SPOOF_JSON else None,
        real_json=Path(KAGGLE_REAL_JSON) if KAGGLE_REAL_JSON else None,
        output_dir=Path(KAGGLE_OUTPUT_DIR),
        detectors=KAGGLE_DETECTORS,
        max_jobs_per_class=KAGGLE_MAX_JOBS_PER_CLASS,
        maxiter=KAGGLE_MAXITER,
        dpi=KAGGLE_DPI,
        save_long_table=KAGGLE_SAVE_LONG_TABLE,
    )


def main(args: argparse.Namespace | None = None) -> None:
    args = parse_args() if args is None else args
    spoof_json = discover_json(args.spoof_json, "batched_generation.json")
    real_json = discover_json(args.real_json, "batched_real_generation.json")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    detectors = tuple(args.detectors) if args.detectors else DETECTOR_ORDER
    unknown = sorted(set(detectors) - set(DETECTOR_ORDER))
    if unknown:
        print(f"Note: fitting explicitly requested detector fields: {unknown}")

    print(f"Spoof JSON: {spoof_json}")
    print(f"Real JSON:  {real_json}")
    print(f"Output:     {output_dir}")
    print(f"Detectors:  {len(detectors)}")

    table, validation = build_change_table(
        spoof_json,
        real_json,
        detectors,
        args.max_jobs_per_class,
    )
    with (output_dir / "validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(validation, handle, indent=2)

    if args.save_long_table:
        print("Saving compressed row-level table...")
        table.to_csv(output_dir / "transformation_score_changes.csv.gz", index=False)

    descriptive = (
        table.groupby(
            ["detector", "audio_class", "level", "attack_name"],
            observed=True,
            as_index=False,
        )
        .agg(
            n=("delta_probability", "size"),
            mean_delta_probability=("delta_probability", "mean"),
            sd_delta_probability=("delta_probability", "std"),
            mean_adverse_delta_probability=("adverse_delta_probability", "mean"),
            mean_delta_logit=("delta_logit", "mean"),
            mean_adverse_delta_logit=("adverse_delta_logit", "mean"),
            mean_parameter_value=("parameter_value", "mean"),
        )
    )
    descriptive.to_csv(output_dir / "descriptive_transformation_level_changes.csv", index=False)

    all_effects: List[pd.DataFrame] = []
    all_severity: List[pd.DataFrame] = []
    all_positions: List[pd.DataFrame] = []
    all_fixed: List[pd.DataFrame] = []
    diagnostics: List[Dict] = []

    for detector in detectors:
        print(f"\nFitting {detector}...")
        try:
            result, detector_data, warning_messages = fit_detector_model(
                table, detector, args.maxiter
            )
            effects = marginal_effects(result, detector_data, detector)
            severity = severity_effects(result, detector_data, detector)
            positions = position_contrasts(result, detector_data, detector)
            fixed = pd.DataFrame(
                {
                    "detector": detector,
                    "term": result.fe_params.index,
                    "estimate": result.fe_params.values,
                    "standard_error": result.bse_fe.values,
                }
            )
            fixed["z"] = fixed["estimate"] / fixed["standard_error"]
            fixed["p_value"] = 2.0 * norm.sf(np.abs(fixed["z"]))
            fixed["ci95_low"] = fixed["estimate"] - 1.96 * fixed["standard_error"]
            fixed["ci95_high"] = fixed["estimate"] + 1.96 * fixed["standard_error"]

            all_effects.append(effects)
            all_severity.append(severity)
            all_positions.append(positions)
            all_fixed.append(fixed)
            diagnostics.append(
                {
                    "detector": detector,
                    "n_observations": int(result.nobs),
                    "n_utterances": detector_data["utterance_id"].nunique(),
                    "converged": bool(result.converged),
                    "log_likelihood": float(result.llf),
                    "aic": float(result.aic),
                    "bic": float(result.bic),
                    "random_intercept_variance": float(result.cov_re.iloc[0, 0]),
                    "residual_variance": float(result.scale),
                    "warnings": warning_messages,
                    "error": "",
                }
            )
            print(
                f"  converged={result.converged}; n={int(result.nobs):,}; "
                f"groups={detector_data['utterance_id'].nunique():,}"
            )
        except Exception as error:
            diagnostics.append(
                {
                    "detector": detector,
                    "n_observations": 0,
                    "n_utterances": 0,
                    "converged": False,
                    "log_likelihood": np.nan,
                    "aic": np.nan,
                    "bic": np.nan,
                    "random_intercept_variance": np.nan,
                    "residual_variance": np.nan,
                    "warnings": "",
                    "error": repr(error),
                }
            )
            print(f"  FAILED: {error}")
        gc.collect()

    diagnostics_df = pd.DataFrame(diagnostics)
    diagnostics_df.to_csv(output_dir / "mixedlm_model_diagnostics.csv", index=False)

    if not all_effects:
        raise RuntimeError(
            "No mixed model completed. Inspect mixedlm_model_diagnostics.csv and "
            "try a single detector with --max-jobs-per-class 500."
        )

    effects_df = add_fdr_within_detector_class(pd.concat(all_effects, ignore_index=True))
    severity_df = add_fdr_within_detector_class(pd.concat(all_severity, ignore_index=True))
    positions_df = add_fdr_within_detector_class(pd.concat(all_positions, ignore_index=True))
    fixed_df = pd.concat(all_fixed, ignore_index=True)

    effects_df.to_csv(output_dir / "mixedlm_transformation_level_effects.csv", index=False)
    severity_df.to_csv(output_dir / "mixedlm_severity_effects.csv", index=False)
    positions_df.to_csv(output_dir / "mixedlm_position_contrasts.csv", index=False)
    fixed_df.to_csv(output_dir / "mixedlm_all_fixed_coefficients.csv", index=False)

    successful_detectors = [
        detector for detector in detectors if detector in set(effects_df["detector"])
    ]
    for audio_class in ("real", "spoof"):
        plot_detector_panels(
            effects_df,
            successful_detectors,
            audio_class,
            output_dir,
            args.dpi,
        )

    print("\nCreated:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path.name}")


if __name__ == "__main__":
    main(notebook_args() if "ipykernel" in sys.modules else None)
