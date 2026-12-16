#!/usr/bin/env python3
"""Measure how accurate ytview's speech sources are, against human subtitles.

usage: python tools/eval_speech.py VIDEO_ID [VIDEO_ID ...] [--lang pl] [--models turbo,large-v3]
       [--work DIR] [--no-whisper]

For each video (it must have human subtitles in its spoken language and YouTube auto-captions):
  - WER of YouTube auto-captions and of Whisper (batched on a GPU, as ytview runs it; plus any
    --models run sequentially) against the human subtitles,
  - how far word times of Whisper and YouTube auto-captions are apart (two independent clocks),
  - how well ytview's alignment puts the human text on word times (vs Whisper word times).
Human subtitles are often lightly cleaned up (fillers and repetitions removed), so even a perfect
transcript scores a few % WER; compare sources with each other rather than with zero.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills" / "youtube-viewer" / "scripts"))
import ytview  # noqa: E402

FILLERS = {"um", "uh", "er", "ah", "hmm", "mm", "erm", "eee", "yyy", "eh", "hm", "mhm"}


def norm(text: str) -> list[str]:
    t = text.lower().replace("’", "'")
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|♪", " ", t)
    t = re.sub(r"[^\w' ]+", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'") and w.strip("'") not in FILLERS]


def wer(ref: list[str], hyp: list[str]) -> tuple[float, int, int, int]:
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]  # (cost, S, D, I)
    for a in ref:
        cur = [(prev[0][0] + 1, prev[0][1], prev[0][2] + 1, prev[0][3])]
        for j, b in enumerate(hyp, 1):
            p = prev[j - 1]
            sub = (p[0] + (a != b), p[1] + (a != b), p[2], p[3])
            d = prev[j]
            dele = (d[0] + 1, d[1], d[2] + 1, d[3])
            c = cur[j - 1]
            ins = (c[0] + 1, c[1], c[2], c[3] + 1)
            cur.append(min(sub, dele, ins))
        prev = cur
    _, s, d, i = prev[-1]
    return (s + d + i) / max(1, len(ref)), s, d, i


def word_times(segments: list[dict]) -> list[tuple[str, float]]:
    out = []
    for sg in segments:
        for w in sg.get("words") or []:
            out += [(t, w["start"]) for t in norm(w["word"])]
    return out


def time_gaps(a: list[tuple[str, float]], b: list[tuple[str, float]]) -> list[float]:
    sm = difflib.SequenceMatcher(None, [x[0] for x in a], [x[0] for x in b], autojunk=False)
    return [abs(a[blk.a + k][1] - b[blk.b + k][1]) for blk in sm.get_matching_blocks() for k in range(blk.size)]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def fetch(vid: str, work: Path, lang: str) -> Path:
    d = work / vid
    d.mkdir(parents=True, exist_ok=True)
    y = ytview.YtDlp(work / ".state")
    url = f"https://www.youtube.com/watch?v={vid}"
    if not (d / f"video.{lang}.json3").exists() or not (d / f"video.{lang}-orig.json3").exists():
        info, _ = ytview.fetch_metadata(y, url)
        (d / "info.json").write_text(json.dumps(ytview.slim_info(info), ensure_ascii=False), encoding="utf-8")
        ytview.download_media(y, url, video_out=None, subs_out=d / "video", sub_keys=[lang, f"{lang}-orig"])
    if not list(d.glob("audio.*")):
        y.run(["-f", "ba[ext=m4a]/ba", "-o", str(d / "audio.%(ext)s"), url], what="audio")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--models", default="", help="extra Whisper models run sequentially, e.g. turbo,large-v3")
    ap.add_argument("--work", default=str(Path.home() / "claude-yt-viewer" / ".eval"))
    ap.add_argument("--no-whisper", action="store_true")
    a = ap.parse_args()
    work = Path(a.work)
    gpu_ok = ytview.gpu_status()[0]
    rows = []
    for vid in a.ids:
        d = fetch(vid, work, a.lang)
        manual = ytview.parse_json3(json.loads((d / f"video.{a.lang}.json3").read_text(encoding="utf-8")), False)
        auto = ytview.parse_json3(json.loads((d / f"video.{a.lang}-orig.json3").read_text(encoding="utf-8")), True)
        sources = {"youtube-auto": (auto, 0.0)}
        if not a.no_whisper:
            audio = ytview.decode_audio(next(d.glob("audio.*")))
            runs = [("turbo", 16)] if gpu_ok else []
            runs += [(m, 0) for m in a.models.split(",") if m]
            for model, batch in runs:
                name = f"whisper-{model}" + ("-batched" if batch else "")
                cache = d / f"{name}.json"
                if not cache.exists():
                    t0 = time.time()
                    segs, _, _ = ytview.transcribe(audio, model, a.lang, gpu_ok, batch)
                    cache.write_text(json.dumps({"elapsed": time.time() - t0, "segments": segs}), encoding="utf-8")
                c = json.loads(cache.read_text(encoding="utf-8"))
                sources[name] = (c["segments"], c["elapsed"])
        ref = [t for s in manual for t in norm(s["text"])]
        auto_wt = word_times(auto)
        print(f"\n{vid} [{a.lang}] human subtitles: {len(ref)} words")
        print(f"  {'source':24s} {'WER':>6s} {'S':>5s} {'D':>5s} {'I':>5s}  word time vs YouTube auto (median/p90)  time")
        for name, (segs, el) in sources.items():
            w, s, dl, i = wer(ref, [t for sg in segs for t in norm(sg["text"])])
            gaps = time_gaps(auto_wt, word_times(segs)) if name != "youtube-auto" else []
            g = f"{st.median(gaps):.2f}/{pct(gaps, 90):.2f} s" if gaps else "-"
            print(f"  {name:24s} {w:6.1%} {s:5d} {dl:5d} {i:5d}  {g:>36s}  {el:5.1f} s")
            rows.append({"video": vid, "source": name, "wer": round(w, 4), "elapsed": round(el, 1)})
        aligned, ratio = ytview.align_manual(manual, auto)
        ref_clock = next((sources[k][0] for k in sources if k.startswith("whisper")), None)
        if ref_clock:
            gaps = time_gaps(word_times(ref_clock), word_times(aligned))
            print(f"  human text on auto-caption timing: {ratio:.0%} of words matched; word times vs Whisper "
                  f"median {st.median(gaps):.2f} s, p90 {pct(gaps, 90):.2f} s")
    (work / "eval_results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
