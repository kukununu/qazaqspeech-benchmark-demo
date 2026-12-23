# QazaqSpeech Benchmark

How well does a local speech pipeline transcribe Kazakh and Russian? This repository includes the inference code, the reference and predicted transcripts for one synthetic lesson, and a browser report for inspecting individual errors.

**[Watch or download the 2-minute demo](https://github.com/kukununu/qazaqspeech-benchmark-demo/raw/refs/heads/main/media/demo.mp4)** · [Video on GitHub](media/demo.mp4) · [Download the interactive report](https://github.com/kukununu/qazaqspeech-benchmark-demo/raw/refs/heads/main/report.html)

[![QazaqSpeech report showing word and character errors, runtime and four voice clusters](media/overview.png)](media/demo.mp4)

## What the run shows

The pipeline processed **45 minutes of synthetic speech in 111.784 seconds**. The source track consisted of 231 turns assembled from 30 repeated classroom phrases and four synthetic voices. This is a controlled engineering test. The results do not estimate performance on real classrooms or unseen speakers.

| Metric | Result | Calculation |
|---|---:|---|
| Word error rate | 5.33% | 234 edits / 4,388 reference words |
| Character error rate | 1.91% | 556 edits / 29,107 reference characters |
| Real-time factor | 0.0414 | 111.784 seconds / 2,700 seconds |

On a separate **92-second excerpt**, changing the batch size from 1 to 8 reduced median processing time from 4.841 to 3.595 seconds (25.7%). WER was 6.04% in all six runs. See the [raw timings](data/speed.csv). There were only three trials per setting.

## Explore without installing anything

Save [report.html](report.html) locally and open it in a browser. All data is embedded. Under **Transcript**, choose Kazakh or Russian, select **Word errors**, then move between turns. The highlighted words show one alignment. Speaker labels indicate acoustic clusters and do not identify people.

The [captioned walkthrough](media/demo.mp4) covers the recognition pipeline at 00:16, word-level examples at 00:48, batch timing at 01:20 and local replay at 01:52. It plays without audio.

## Recompute the scores

Use Python 3.12. Install the scoring dependency in a virtual environment. No GPU, API key or model download is needed for replay.

```sh
python -m venv .venv
# Activate in PowerShell with .\.venv\Scripts\Activate.ps1
# On macOS or Linux use source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --build
python -m unittest -v
```

[benchmark.py](benchmark.py) reads the [reference turns](data/reference.json) and [model predictions](data/prediction.json). It joins each transcript in chronological order and scores the full texts with JiWER. [text_ops.py](text_ops.py) applies case folding, Unicode NFC, punctuation removal and whitespace normalization. Timing values come from the saved run. Rebuilding the report does not rerun inference.

For inspection only, each prediction segment is assigned to the reference interval closest to its midpoint. This grouping keeps the interface readable. The official error rates use the full transcripts. The four colored bars represent speech time and do not measure diarization error rate.

## Run the recognizer on your own recording

[transcribe.py](transcribe.py) includes speech detection, [FastConformer](https://huggingface.co/OpenVoiceOS/stt_kk_ru_fastconformer_hybrid_large_onnx) on CPU for words, Whisper turbo on CUDA for language detection and punctuation, and CAM++ embeddings for speaker grouping. Word alignment prevents Whisper-only words from entering the final transcript. Each segment gets one of two language labels, even if the speaker switches mid-sentence.

Use an NVIDIA GPU with a compatible CUDA and cuDNN environment. The optional dependency list targets the original Windows environment. First use downloads external weights from Hugging Face and GitHub. Review the upstream terms before using them. Use recordings you have permission to process.

```sh
python -m pip install -r requirements-asr.txt
python transcribe.py example.wav --output runs/example
```

The command writes JSON, TXT and SRT files. Use --offline with cached models or --speakers 4 for a known speaker count. To score a new transcript in Python, call benchmark.score(reference_text, predicted_text, audio_seconds, processing_seconds).

The public package contains synthetic text and measurements. Original audio, model weights, school data and private repository history are excluded. You can reproduce the reported text scores, while exact GPU timing requires the original workload and hardware.
