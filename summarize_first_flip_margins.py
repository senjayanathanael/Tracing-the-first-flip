"""Generate the threshold-margin heatmap input from the fixed-0.5 step log."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_COLUMNS = ["flip_direction", "level", "transformation"]
INPUT_COLUMNS = [
    *GROUP_COLUMNS, "speaker", "p_spoof_after", "first_flip_at_this_level",
]
OUTPUT_FILENAME = "pooled_first_flip_threshold_margins.csv"
THRESHOLD = 0.5


def summarize_margins(step_log: Path) -> pd.DataFrame:
    steps = pd.read_csv(step_log, usecols=INPUT_COLUMNS, dtype={"speaker": "string"})
    flags = steps["first_flip_at_this_level"]
    if not flags.isin([0, 1]).all():
        raise ValueError("first_flip_at_this_level must contain only 0 or 1.")

    flips = steps.loc[flags.eq(1)].copy()
    if flips.empty:
        raise ValueError("The step log contains no first flips.")
    if flips[INPUT_COLUMNS].isna().any().any():
        raise ValueError("A first-flip row is missing a required value.")
    if not flips["level"].isin(range(6)).all():
        raise ValueError("First-flip levels must be integers from 0 through 5.")

    probabilities = pd.to_numeric(flips["p_spoof_after"], errors="raise")
    if not probabilities.between(0, 1).all():
        raise ValueError("First-flip spoof probabilities must be between 0 and 1.")
    expected_direction = np.where(
        probabilities.gt(THRESHOLD), "false_positive", "false_negative"
    )
    if not flips["flip_direction"].eq(expected_direction).all():
        raise ValueError("First-flip directions do not match the fixed p > 0.5 rule.")

    flips["distance_pp"] = 100 * (probabilities - THRESHOLD)
    flips["absolute_distance_pp"] = flips["distance_pp"].abs()
    rng = np.random.default_rng(42)
    rows = []

    for keys, cell in flips.groupby(GROUP_COLUMNS, sort=True):
        # Sample speakers with replacement, carrying all their flips in this cell.
        clusters = cell.groupby("speaker")["absolute_distance_pp"].agg(["sum", "count"])
        sums = clusters["sum"].to_numpy()
        counts = clusters["count"].to_numpy()
        n_speakers = len(clusters)
        sampled = rng.integers(n_speakers, size=(2000, n_speakers))
        bootstrap_means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])

        rows.append({
            **dict(zip(GROUP_COLUMNS, keys)),
            "n_first_flips": len(cell),
            "mean_signed_distance_from_50_pct_pp": cell["distance_pp"].mean(),
            # The heatmap script converts these absolute intervals to signed ones.
            "margin_ci95_low_pp": low,
            "margin_ci95_high_pp": high,
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step_log", type=Path, help="Fixed-0.5 step_decision_log.csv")
    parser.add_argument("--output", type=Path, default=Path(OUTPUT_FILENAME))
    args = parser.parse_args()

    if args.step_log.resolve() == args.output.resolve():
        parser.error("The input and output must use different paths.")

    summary = summarize_margins(args.step_log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {len(summary)} cells to {args.output}")


if __name__ == "__main__":
    main()
