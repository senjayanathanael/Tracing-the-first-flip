# Tracing the First Flip

This repository contains the metadata and analysis scripts for *Tracing the First Flip: Audio Deepfake Detection Under Compound Transformation Trajectories*, submitted to *Computer Speech & Language*.

## Metadata

| File | Contents |
| --- | --- |
| [`batched_generation.json`](batched_generation.json) | Metadata, detector scores, and audio quality measurements for spoof audio. |
| [`batched_real_generation.json`](batched_real_generation.json) | Metadata, detector scores, and audio quality measurements for bona fide audio. |

## Analysis scripts

| Script | Purpose | Manuscript section |
| --- | --- | --- |
| [`first_flip_audio_quality.py`](first_flip_audio_quality.py) | Summarizes UTMOS, PESQ, and STOI at the first flip, including the share of first flips with STOI > 0.85. | 3.3.2 |
| [`conditional_audio_quality_first_flip.py`](conditional_audio_quality_first_flip.py) | Estimates first-flip rates at each level among eligible detector–utterance observations with STOI > 0.85. | 3.3.2 |
| [`mixedlm_script.py`](mixedlm_script.py) | Fits mixed-effects models to estimate transformation-associated changes in detector scores. | 3.2.3 |
| [`severity_script.py`](severity_script.py) | Estimates how transformation severity is associated with the odds of a first flip. | 3.3.3 |
| [`first_flip_recovery_0p5.py`](first_flip_recovery_0p5.py) | Computes first-flip timing, incidence, and recovery at the fixed 0.5 threshold. It also writes `step_decision_log.csv`. | 3.3.1, 3.3.4 |
| [`clean_threshold_calculations.py`](clean_threshold_calculations.py) | Computes clean-audio metrics and selects the EER thresholds used in the threshold-sensitivity analysis. | 3.2.1, 3.3.1 |
| [`first_flip_recovery_clean_threshold.py`](first_flip_recovery_clean_threshold.py) | Recomputes first-flip and recovery statistics using the clean-audio EER thresholds. | 3.3.1, 3.3.4 |
| [`summarize_first_flip_margins.py`](summarize_first_flip_margins.py) | Summarizes how far first-flip scores land beyond the 0.5 threshold and writes `pooled_first_flip_threshold_margins.csv`, the input for the threshold-distance heatmap. | 3.3.4 |

## Run order

1. Run `first_flip_recovery_0p5.py` and `clean_threshold_calculations.py` in either order.
2. Run `first_flip_recovery_clean_threshold.py` with `step_decision_log.csv` and the pooled clean-audio EER thresholds. Use `THRESHOLD_MODE = "pooled_detector"` for one threshold per detector.
3. Run `summarize_first_flip_margins.py` with `step_decision_log.csv` to generate the threshold-distance summary.

The MixedLM, severity, and audio quality analyses read the metadata JSON files directly.

## Audio dataset

The [audio dataset on Hugging Face](https://huggingface.co/datasets/sentuLLL/TTFF/tree/main) will be made publicly available upon acceptance.
