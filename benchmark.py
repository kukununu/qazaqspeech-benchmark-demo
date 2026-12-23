"""Replay the reference score and build a portable inspection report."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from text_ops import errors, normalize

ROOT = Path(__file__).resolve().parent


def score(reference, hypothesis, seconds, elapsed):
    if seconds <= 0 or elapsed < 0:
        raise ValueError("Invalid timing")
    counts = errors(reference, hypothesis)
    return dict(
        **counts,
        wer=round(100 * counts["word_errors"] / counts["words"], 2),
        cer=round(100 * counts["char_errors"] / counts["chars"], 2),
        rtf=round(elapsed / seconds, 5),
    )


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def markers(a, b):
    from jiwer import process_words

    def tokens(text):
        return [i for i, t in enumerate(text.split()) for _ in normalize(t).split()]

    ids = [tokens(a), tokens(b)]
    changes = [set(), set()]
    for c in process_words(normalize(a), normalize(b)).alignments[0]:
        if c.type != "equal":
            changes[0].update(ids[0][c.ref_start_idx : c.ref_end_idx])
            changes[1].update(ids[1][c.hyp_start_idx : c.hyp_end_idx])
    return {"ref_marks": sorted(changes[0]), "hyp_marks": sorted(changes[1])}


def report():
    ref = load(ROOT / "data/reference.json")
    run = load(ROOT / "data/prediction.json")
    segments = run["segments"]
    for records in (ref, segments):
        end = 0
        for row in records:
            if not end <= row["start_ms"] < row["end_ms"] <= run["duration_ms"]:
                raise ValueError("Bad time interval")
            end = row["end_ms"]
    metrics = score(
        " ".join(t["text"] for t in ref),
        " ".join(s["text"] for s in segments),
        run["duration_ms"] / 1000,
        run["processing_s"],
    )
    groups = [[] for _ in ref]
    for seg in segments:
        mid = (seg["start_ms"] + seg["end_ms"]) / 2
        idx = min(
            range(len(ref)),
            key=lambda i: max(ref[i]["start_ms"] - mid, mid - ref[i]["end_ms"], 0),
        )
        groups[idx].append(seg)
    turns = []
    for t, group in zip(ref, groups, strict=True):
        text = " ".join(s["text"] for s in group)
        turns.append(
            dict(
                **t,
                hyp=text,
                speakers=sorted({s["speaker"] for s in group}),
                language=t["phrase"][:2],
                **markers(t["text"], text),
                **errors(t["text"], text),
            )
        )
    with (ROOT / "data/speed.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    speed = [
        {
            "batch": b,
            "median": median(
                float(r["processing_s"]) for r in rows if int(r["batch"]) == b
            ),
        }
        for b in (1, 8)
    ]
    return {
        "metrics": metrics,
        "turns": turns,
        "speed": speed,
        "trace": rows,
        "seconds": run["duration_ms"] / 1000,
        "elapsed": run["processing_s"],
        "speakers": run["speakers"],
    }


def render(data):
    template = (ROOT / "template.html").read_text(encoding="utf-8-sig")
    return template.replace(
        "__RUN__",
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--build", action="store_true", help="Rebuild report.html from the saved run"
    )
    args = p.parse_args()
    result = report()
    print(json.dumps(result["metrics"], indent=2))
    print("Batch timing", result["speed"])
    if args.build:
        (ROOT / "report.html").write_text(render(result), encoding="utf8", newline="\n")
