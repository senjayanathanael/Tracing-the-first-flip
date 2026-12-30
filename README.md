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

The [audio dataset on Hugging Face](https://huggingface.co/datasets/sentuLLL/TTFF/tree/main) is publicly available.

## Speech generators and spoofing detectors

The paired speech experiment uses 10 speech generators and 11 detector checkpoints across eight detector families. Each pair shares a reference recording, generator, and transformation schedule. One clip uses the reference transcript and the other uses novel text from Common Voice.

### Speech generators

The code column identifies the Python package or repository used for inference. The weights column links to the published model or release.

| Generator | Inference code | Model weights |
| --- | --- | --- |
| Qwen3-TTS Base | [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen-tts`) | [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) |
| Chatterbox | [Chatterbox](https://github.com/resemble-ai/chatterbox) (`chatterbox-tts`) | [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) |
| CosyVoice 3 | [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (local checkout) | [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) |
| F5-TTS v1 Base | [F5-TTS](https://github.com/SWivid/F5-TTS) (`f5-tts`) | [F5TTS_v1_Base](https://huggingface.co/SWivid/F5-TTS/tree/main/F5TTS_v1_Base) |
| YourTTS | [Coqui TTS](https://github.com/idiap/coqui-ai-TTS) (`coqui-tts`) | [YourTTS release](https://github.com/coqui-ai/TTS/releases/tag/v0.10.1_models) |
| XTTS v2 | [Coqui TTS](https://github.com/idiap/coqui-ai-TTS) (`coqui-tts`) | [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) |
| StyleTTS2 | [Python package](https://github.com/sidharthrajaram/StyleTTS2) (`styletts2`) and [original project](https://github.com/yl4579/StyleTTS2) | [StyleTTS2-LibriTTS](https://huggingface.co/yl4579/StyleTTS2-LibriTTS) |
| VoxCPM2 | [VoxCPM](https://github.com/OpenBMB/VoxCPM) (`voxcpm`) | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) |
| MaskGCT | [Amphion](https://github.com/open-mmlab/Amphion) (local checkout) | [MaskGCT](https://huggingface.co/amphion/MaskGCT) |
| OpenVoice V2 | [OpenVoice](https://github.com/myshell-ai/OpenVoice) (local checkout) and [MeloTTS](https://github.com/myshell-ai/MeloTTS) (`melotts`) | [OpenVoice V2](https://huggingface.co/myshell-ai/OpenVoiceV2) and [MeloTTS English](https://huggingface.co/myshell-ai/MeloTTS-English-v3) |

### Spoofing detectors

The detector links point to the upstream code repositories. The final column lists the checkpoint filenames used in the paired experiment. RawNet2, AASIST, and ProSDD each use two checkpoints.

| Detector | Upstream code | Checkpoint filenames |
| --- | --- | --- |
| RawNet2 | [ASVspoof 2021 DF inference code](https://github.com/asvspoof-challenge/2021/tree/main/DF/Baseline-RawNet2) | ASVspoof 2019 LA training split: `pre_trained_DF_RawNet2.pth`<br>ASVspoof 5 (2024) variant: `RawNet2_Trained2024.pth` |
| AASIST | [clovaai/aasist](https://github.com/clovaai/aasist) | `AASIST.pth`, `AASIST_Trained2024.pth` |
| Whisper–MesoNet | [deepfake-whisper-features](https://github.com/piotrkawa/deepfake-whisper-features) | `whisper_mfcc_mesonet_finetuned/weights.pth` |
| RawBMamba | [RawBMamba](https://github.com/cyjie429/RawBMamba) | `rawbmamba_bset.pt` |
| HyperPotter | [HyperPotter](https://github.com/HyperPotter/HyperPotter) | `HyperPotter.pth` |
| XLS-R + SLS | [SLSforASVspoof-2021-DF](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF) | `MMpaper_model.pth` |
| ProSDD | [ProSDD](https://github.com/ProSDD/codes) | `ProSDD_Trained2019`, `ProSDD_Trained2024` |
| SONAR-Full | [SONAR](https://github.com/idonithid/SONAR-Audio-DF-Detection) | `sonar_full_xlsr_aasist_eer6.pth` |
