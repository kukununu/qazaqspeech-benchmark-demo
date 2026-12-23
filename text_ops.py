"""Normalization, scoring and punctuation alignment."""

import re
import unicodedata

from jiwer import process_characters, process_words

MARKS = ".,!?;:"


def normalize(text):
    text = unicodedata.normalize("NFC", text.casefold())
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def errors(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        raise ValueError("Speech benchmark needs a nonempty reference")
    result = {}
    for unit, calc in (("word", process_words), ("char", process_characters)):
        counts = calc(ref, hyp)
        result[unit + "_errors"] = (
            counts.substitutions + counts.insertions + counts.deletions
        )
        result[unit + "s"] = counts.hits + counts.substitutions + counts.deletions
    return result


def tokens(text):
    words, marks = [], []
    buf = ""
    for c in unicodedata.normalize("NFC", text.casefold()) + " ":
        if c.isspace() or unicodedata.category(c).startswith("P"):
            if buf:
                words.append(buf)
                marks.append("")
                buf = ""
            if c in MARKS and marks:
                marks[-1] += c
        else:
            buf += c
    return words, marks


def restore(base, donor=""):
    # Preserve the original recognizer's word tokens, including compounds.
    parts = re.findall(r"\S+", base)
    parts = [p.rstrip(".,!?;:") for p in parts if normalize(p)]
    if not parts:
        return ""
    owners = [i for i, p in enumerate(parts) for _ in normalize(p).split()]
    marks = [""] * len(parts)
    words, signs = tokens(donor)
    if words:
        aligned = process_words(normalize(" ".join(parts)), " ".join(words))
        for c in aligned.alignments[0]:
            if c.type not in ("equal", "substitute"):
                continue
            for i, j in zip(
                range(c.ref_start_idx, c.ref_end_idx),
                range(c.hyp_start_idx, c.hyp_end_idx),
            ):
                if signs[j]:
                    marks[owners[i]] = signs[j]
    if not marks[-1] or marks[-1][-1] not in ".!?":
        marks[-1] = "."
    result = []
    for i, (p, m) in enumerate(zip(parts, marks)):
        if not i or marks[i - 1].endswith((".", "!", "?")):
            p = p[:1].upper() + p[1:]
        result.append(p + m)
    text = " ".join(result)
    assert normalize(text) == normalize(base)
    return text
