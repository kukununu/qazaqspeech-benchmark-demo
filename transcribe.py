"""Local hybrid ASR with pause-based speaker clustering."""

import hashlib
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

from text_ops import restore

SR = 16000

URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
DIGEST = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"


def engines(offline):
    bins = Path(sys.prefix, "Lib/site-packages/nvidia").glob("*/bin")
    os.environ["PATH"] = os.pathsep.join([*map(str, bins), os.environ["PATH"]])
    import onnx_asr
    import onnxruntime
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(
            "OpenVoiceOS/stt_kk_ru_fastconformer_hybrid_large_onnx",
            revision="489c2d5b5671509737c64b44ee6b2a2b7d619558",
            local_files_only=offline,
            allow_patterns=["model.onnx", "config.json", "vocab.txt"],
        )
    )
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = 4
    net = onnx_asr.load_model(
        path=folder, sess_options=opts, providers=["CPUExecutionProvider"]
    )

    def predict(audio):
        return net.recognize(audio, sample_rate=SR).strip()

    turbo = WhisperModel(
        "turbo", device="cuda", compute_type="int8_float16", local_files_only=offline
    )
    return predict, turbo


def speaker_model(offline):
    import sherpa_onnx as so

    path = Path(".models/speaker.onnx")
    if not path.exists() and not offline:
        path.parent.mkdir(exist_ok=True)
        blob = urllib.request.urlopen(URL, timeout=90).read()
        if hashlib.sha256(blob).hexdigest() != DIGEST:
            raise ValueError("Unexpected embedding weights")
        path.write_bytes(blob)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Invalid speaker.onnx")
    return so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
    )


def intervals(x):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        min_silence_duration_ms=370,
        min_speech_duration_ms=280,
        speech_pad_ms=65,
        max_speech_duration_s=8,
    )
    # Look ahead beyond the ownership boundary, then restart from the next
    # complete speech onset. Never truncate an utterance at the block edge.
    offset = 0
    while offset < len(x):
        part = x[offset : offset + SR * 132]
        if len(part) < 512:
            break
        last = offset + len(part) == len(x)
        boundary = offset + 120 * SR
        resume = boundary
        for s in get_speech_timestamps(part, options):
            a, b = offset + s["start"], offset + s["end"]
            if not last and a >= boundary:
                break
            if b > a:
                yield a, b
                resume = max(resume, b)
        if last:
            break
        offset = resume


def cluster(vectors, count=0, threshold=0.52):
    if len(vectors) < 2:
        return [1] * len(vectors)
    tree = linkage(np.array(vectors), method="average", metric="cosine")
    labels = (
        cut_tree(tree, n_clusters=min(count, len(vectors))).ravel()
        if count
        else fcluster(tree, t=threshold, criterion="distance")
    )
    stable = {}
    return [stable.setdefault(k, len(stable) + 1) for k in labels]


def smooth(rows):
    """Conservative auto-only smoothing. Retain the original ID for audit."""
    counts = Counter(r["speaker"] for r in rows)
    for prev, r, nxt in zip(rows, rows[1:], rows[2:]):
        if (
            counts[r["speaker"]] == 1
            and r["end_ms"] - r["start_ms"] < 1000
            and prev["speaker"] == nxt["speaker"]
            and prev["speaker"] != r["speaker"]
            and r["start_ms"] - prev["end_ms"] <= 500
            and nxt["start_ms"] - r["end_ms"] <= 500
        ):
            r["original_speaker"] = r["speaker"]
            r["speaker"] = prev["speaker"]


def stats(segments):
    totals = Counter()
    for s in segments:
        totals[s["speaker"]] += s["end_ms"] - s["start_ms"]
    duration = sum(totals.values())
    return [
        {"id": k, "speech_ms": v, "share_pct": round(100 * v / duration, 2)}
        for k, v in totals.items()
    ]


def stamp(ms):
    h, rest = divmod(ms, 3600000)
    m, rest = divmod(rest, 60000)
    s, ms = divmod(rest, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def export(report, fmt):
    import json

    if fmt == "json":
        return json.dumps(report, ensure_ascii=False, indent=2)
    if fmt not in ("txt", "srt"):
        raise ValueError(fmt)
    out = []
    for s in report["segments"]:
        a, b = stamp(s["start_ms"]), stamp(s["end_ms"])
        label = f"{s['speaker']} [{s['language']}]"
        text = s["text"].strip() or "[…]"
        if fmt == "srt":
            out.append(f"{len(out) + 1}\n{a} --> {b}\n{label}: {text}\n")
        else:
            out.append(f"{a} – {b}  {label}  {text}")
    return "\n".join(out) + "\n"


class Engine:
    def __init__(self, offline=True):
        self.fc, self.whisper = engines(offline)
        self.encoder = speaker_model(offline)

    def cpu(self, x):
        st = self.encoder.create_stream()
        st.accept_waveform(SR, x)
        st.input_finished()
        if not self.encoder.is_ready(st):
            raise ValueError("Insufficient speech for embedding")
        return self.encoder.compute(st), self.fc(x)

    def gpu(self, batch):
        from faster_whisper.transcribe import (
            Tokenizer,
            get_suppressed_tokens,
            pad_or_trim,
        )

        w = self.whisper
        features = np.stack([pad_or_trim(w.feature_extractor(x)) for x in batch])
        enc = w.encode(features)
        langs = []
        prompts = []
        for pairs in w.model.detect_language(enc):
            p = dict(pairs)
            lang = max(("kk", "ru"), key=lambda k: p.get(f"<|{k}|>", 0))
            langs.append(lang)
            tok = Tokenizer(w.hf_tokenizer, True, task="transcribe", language=lang)
            prompts.append(w.get_prompt(tok, [], without_timestamps=True))
        preds = w.model.generate(
            enc,
            prompts,
            beam_size=5,
            max_length=224,
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tok, (-1,)),
        )
        return [
            (lang, tok.decode(pred.sequences_ids[0]).strip())
            for lang, pred in zip(langs, preds, strict=True)
        ]

    def run(self, x, count=0, batch_size=8, progress=None):
        if not len(x) or batch_size < 1:
            raise ValueError("Expected audio and positive batch size")
        start = time.perf_counter()
        spans = list(intervals(x))
        rows, vectors = [], []
        with ThreadPoolExecutor(max_workers=1) as pool:
            for i in range(0, len(spans), batch_size):
                group = spans[i : i + batch_size]
                audio = [x[a:b] for a, b in group]
                futures = [pool.submit(self.cpu, v) for v in audio]
                decoded = self.gpu(audio)
                for (a, b), future, (lang, marks) in zip(
                    group, futures, decoded, strict=True
                ):
                    vector, words = future.result()
                    vectors.append(vector)
                    rows.append(
                        {
                            "start_ms": round(a / 16),
                            "end_ms": round(b / 16),
                            "language": lang,
                            "text": restore(words, marks),
                        }
                    )
                if progress:
                    progress(len(rows), len(spans))
        for r, k in zip(rows, cluster(vectors, count), strict=True):
            r["speaker"] = f"S{k:02}"
        if not count:
            smooth(rows)
        duration = len(x) / SR
        elapsed = time.perf_counter() - start
        return {
            "duration_ms": round(duration * 1000),
            "processing_s": round(elapsed, 3),
            "rtf": round(elapsed / duration, 5),
            "batch_size": batch_size,
            "requested_speakers": count,
            "speakers": stats(rows),
            "segments": rows,
        }


if __name__ == "__main__":
    import argparse

    from faster_whisper.audio import decode_audio

    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--output", default="runs/lesson")
    p.add_argument("--speakers", type=int, default=0, choices=range(21))
    p.add_argument("--offline", action="store_true")
    opts = p.parse_args()
    out = Path(opts.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    r = Engine(opts.offline).run(decode_audio(opts.file), opts.speakers)
    for ext in ("json", "txt", "srt"):
        out.with_suffix("." + ext).write_text(export(r, ext), encoding="utf8")
    print(r["speakers"])
