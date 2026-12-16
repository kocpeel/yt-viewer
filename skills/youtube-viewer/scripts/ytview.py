#!/usr/bin/env python3
"""
ytview - let Claude "watch" a video.

Downloads a YouTube (or any yt-dlp supported) video, grabs one frame every N
seconds with ffmpeg, tiles the frames into timestamped contact sheets, takes
the video's own subtitles (manual first, then auto-captions in the original
language) or transcribes the audio with faster-whisper, and writes everything
into one synchronized timeline.md.

Usage:
    python ytview.py "https://www.youtube.com/watch?v=..."
    python ytview.py URL --interval 2 --langs en,de
    python ytview.py URL --force-whisper --whisper-model large-v3
    python ytview.py path/to/local_video.mp4
    python ytview.py --check                 # verify dependencies

Output (default ~/claude-yt-viewer/<video id>/, override with --out or YTVIEW_OUT):
    timeline.md          start here: metadata, chapters, one section per contact
                         sheet with the speech spoken during that time span
    sheets/sheet_NNN.jpg 4x3 grid of frames, timestamp burned into each tile
    frames/NNNNNN.jpg    full frames (number x interval = second in the video)
    transcript.txt/.srt/.json
    info.json, video.mp4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Some Windows setups have `pip_system_certs`, which globally swaps ssl.SSLContext
# for pip's vendored truststore. huggingface_hub (used to fetch Whisper models)
# injects truststore a second time and recurses forever. Undo pip's injection
# for this process only.
try:
    import ssl

    if "pip._vendor.truststore" in getattr(ssl.SSLContext, "__module__", ""):
        import pip._vendor.truststore as _pip_truststore  # type: ignore

        _pip_truststore.extract_from_ssl()
except Exception:
    pass

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")


def log(msg: str) -> None:
    print(f"[ytview] {msg}", flush=True)


def default_out_dir() -> Path:
    env = os.environ.get("YTVIEW_OUT")
    return Path(env).expanduser() if env else Path.home() / "claude-yt-viewer"


def fmt_ts(sec: float, srt: bool = False) -> str:
    sec = max(0.0, sec)
    h, m, s = int(sec // 3600), int(sec % 3600 // 60), int(sec % 60)
    if srt:
        ms = min(999, int(round((sec - int(sec)) * 1000)))
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80] or "video"


# --------------------------------------------------------------------------- #
# Dependency check
# --------------------------------------------------------------------------- #
def check_deps(verbose: bool = True) -> bool:
    ok = True
    rows = []
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        rows.append((tool, bool(found), "required", "install ffmpeg (winget install ffmpeg / brew install ffmpeg / apt install ffmpeg)"))
        ok &= bool(found)
    for mod, pipname, need in (("yt_dlp", "yt-dlp", "required"), ("PIL", "pillow", "required"),
                               ("numpy", "numpy", "for Whisper"), ("faster_whisper", "faster-whisper", "for Whisper")):
        found = importlib.util.find_spec(mod) is not None
        rows.append((pipname, found, need, f"pip install {pipname}"))
        if need == "required":
            ok &= found
    gpu = "-"
    try:
        import ctranslate2

        gpu = f"{ctranslate2.get_cuda_device_count()} CUDA device(s)"
    except Exception:
        pass
    if verbose:
        for name, found, need, hint in rows:
            print(f"  {'OK ' if found else 'MISSING'}  {name:15s} ({need}){'' if found else '  -> ' + hint}")
        print(f"  Whisper GPU: {gpu}")
        print(f"  Output dir:  {default_out_dir()}")
        print("All required dependencies present." if ok else "Some required dependencies are missing.")
    return ok


# --------------------------------------------------------------------------- #
# 1. Download (yt-dlp)
# --------------------------------------------------------------------------- #
def ytdlp_opts(cookies_from: str | None, **extra) -> dict:
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, **extra}
    if cookies_from:
        opts["cookiesfrombrowser"] = (cookies_from,)
    return opts


def ytdlp_info(url: str, cookies_from: str | None) -> dict:
    import yt_dlp

    with yt_dlp.YoutubeDL(ytdlp_opts(cookies_from, skip_download=True)) as ydl:
        return ydl.sanitize_info(ydl.extract_info(url, download=False))


def download_video(url: str, out_dir: Path, max_height: int, cookies_from: str | None) -> Path:
    import yt_dlp

    existing = [p for p in out_dir.glob("video.*") if p.suffix in VIDEO_EXTS]
    if existing:
        log(f"Video already downloaded: {existing[0].name}")
        return existing[0]
    opts = ytdlp_opts(
        cookies_from,
        format=f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b",
        merge_output_format="mp4",
        outtmpl=str(out_dir / "video.%(ext)s"),
    )
    log(f"Downloading video (max {max_height}p)...")
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = [p for p in out_dir.glob("video.*") if p.suffix in VIDEO_EXTS]
    if not files:
        raise RuntimeError("yt-dlp did not produce a video file")
    return files[0]


def pick_subtitle_track(info: dict, langs: list[str]) -> tuple[str, str, dict] | None:
    """Return (kind, lang, track): manual subs in a preferred language first, then
    auto-captions in the video's original language (never machine translations)."""
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    auto = info.get("automatic_captions") or {}
    orig_lang = (info.get("language") or "").split("-")[0]

    def json3(entries):
        return next((e for e in entries if e.get("ext") == "json3"), None)

    def find(tracks: dict, lang: str):
        for key in (lang, f"{lang}-orig"):
            if key in tracks:
                return key
        return next((k for k in tracks if k.split("-")[0] == lang and not k.endswith("-orig")), None)

    order = list(langs) + ([orig_lang] if orig_lang and orig_lang not in langs else [])
    for lang in order:
        key = find(manual, lang)
        if key and json3(manual[key]):
            return "manual", key, json3(manual[key])
    for key in auto:
        if key.endswith("-orig") and json3(auto[key]):
            return "auto", key, json3(auto[key])
    if orig_lang:
        key = find(auto, orig_lang)
        if key and json3(auto[key]):
            return "auto", key, json3(auto[key])
    for key, entries in manual.items():
        if json3(entries):
            return "manual", key, json3(entries)
    return None


def fetch_json3(track: dict, cookies_from: str | None) -> dict:
    import yt_dlp

    with yt_dlp.YoutubeDL(ytdlp_opts(cookies_from)) as ydl:
        return json.loads(ydl.urlopen(track["url"]).read().decode("utf-8"))


def parse_json3(data: dict) -> list[dict]:
    segments = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        start = ev.get("tStartMs", 0) / 1000
        dur = ev.get("dDurationMs", 0) / 1000
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not text:
            continue
        seg = {"start": round(start, 3), "end": round(start + dur, 3), "text": text}
        if len(segs) > 1 or "tOffsetMs" in segs[0]:
            words = [{"start": round(start + s.get("tOffsetMs", 0) / 1000, 3), "word": s.get("utf8", "").strip()}
                     for s in segs if s.get("utf8", "").strip()]
            if words:
                seg["words"] = words
        segments.append(seg)
    for a, b in zip(segments, segments[1:]):  # auto-captions roll over each other
        if a["end"] > b["start"]:
            a["end"] = b["start"]
    return segments


# --------------------------------------------------------------------------- #
# 2. Whisper (faster-whisper)
# --------------------------------------------------------------------------- #
def _add_cuda_dlls() -> None:
    """On Windows, ctranslate2 needs cuBLAS/cuDNN DLLs; reuse PyTorch's or nvidia-* wheels if present."""
    if os.name != "nt":
        return
    dirs = []
    spec = importlib.util.find_spec("torch")
    if spec and spec.origin:
        dirs.append(Path(spec.origin).parent / "lib")
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            dirs += list(Path(base).glob("*/bin"))
    for d in dirs:
        if d.is_dir():
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(d))
            except Exception:
                pass


def transcribe_whisper(video: Path, model_name: str, language: str | None) -> tuple[list[dict], str]:
    if importlib.util.find_spec("faster_whisper") is None:
        raise RuntimeError("No subtitles available and faster-whisper is not installed: pip install faster-whisper numpy")
    _add_cuda_dlls()
    import numpy as np
    from faster_whisper import WhisperModel

    # Decode audio with ffmpeg ourselves (avoids PyAV version mismatches inside faster-whisper).
    raw = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1",
         "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    if audio.size == 0:
        log("Video has no audio track")
        return [], "-"

    try:
        import ctranslate2

        devices = ["cuda", "cpu"] if ctranslate2.get_cuda_device_count() > 0 else ["cpu"]
    except Exception:
        devices = ["cpu"]

    last_err = None
    for device in devices:
        compute = "float16" if device == "cuda" else "int8"
        log(f"Whisper: model={model_name}, device={device} ({compute})...")
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute)
            seg_iter, info = model.transcribe(
                audio, language=language, word_timestamps=True, vad_filter=True, beam_size=5)
            log(f"Detected language: {info.language} (p={info.language_probability:.2f}), "
                f"duration {fmt_ts(info.duration)}")
            segments = []
            for s in seg_iter:
                seg = {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                if s.words:
                    seg["words"] = [{"start": round(w.start, 3), "word": w.word.strip()} for w in s.words]
                segments.append(seg)
                print(f"  [{fmt_ts(s.start)}] {seg['text']}", flush=True)
            return segments, info.language
        except Exception as e:
            last_err = e
            if device != "cpu":
                log(f"{device} failed ({e}); falling back to CPU")
    raise RuntimeError(f"Whisper failed: {last_err}")


# --------------------------------------------------------------------------- #
# 3. Frames + contact sheets
# --------------------------------------------------------------------------- #
def probe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def extract_frames(video: Path, frames_dir: Path, interval: float, width: int) -> list[tuple[float, Path]]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    stamp = frames_dir / ".interval"
    existing = sorted(frames_dir.glob("*.jpg"))
    if existing and (not stamp.exists() or stamp.read_text().strip() != f"{interval:g}"):
        for p in existing:  # interval changed -> re-extract
            p.unlink()
        existing = []
    if not existing:
        log(f"Extracting one frame every {interval:g}s (max width {width}px)...")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
             "-vf", f"fps=1/{interval},scale='min({width},iw)':-2",
             "-q:v", "3", "-start_number", "0", str(frames_dir / "%06d.jpg")],
            check=True,
        )
        stamp.write_text(f"{interval:g}")
        existing = sorted(frames_dir.glob("*.jpg"))
    else:
        log(f"Frames already extracted ({len(existing)})")
    return [(int(p.stem) * interval, p) for p in existing]


def _font(size: int):
    from PIL import ImageFont

    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_sheets(frames: list[tuple[float, Path]], sheets_dir: Path, cols: int, rows: int,
                 tile_w: int) -> list[dict]:
    from PIL import Image, ImageDraw

    sheets_dir.mkdir(parents=True, exist_ok=True)
    for old in sheets_dir.glob("sheet_*.jpg"):
        old.unlink()
    per, gap = cols * rows, 4
    font = _font(max(14, tile_w // 14))
    sheets = []
    for i in range(0, len(frames), per):
        chunk = frames[i:i + per]
        with Image.open(chunk[0][1]) as first:
            tile_h = round(first.height * tile_w / first.width)
        n_rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * tile_w + (cols - 1) * gap, n_rows * tile_h + (n_rows - 1) * gap),
                          (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for j, (t, p) in enumerate(chunk):
            with Image.open(p) as im:
                tile = im.convert("RGB").resize((tile_w, tile_h), Image.LANCZOS)
            x, y = (j % cols) * (tile_w + gap), (j // cols) * (tile_h + gap)
            sheet.paste(tile, (x, y))
            label = fmt_ts(t)
            bb = draw.textbbox((0, 0), label, font=font)
            draw.rectangle([x, y, x + bb[2] - bb[0] + 12, y + bb[3] - bb[1] + 12], fill=(0, 0, 0))
            draw.text((x + 6 - bb[0], y + 6 - bb[1]), label, fill=(255, 230, 0), font=font)
        name = f"sheet_{i // per:03d}.jpg"
        sheet.save(sheets_dir / name, quality=85)
        sheets.append({"file": f"sheets/{name}", "start": chunk[0][0], "end": chunk[-1][0],
                       "frames": [p.name for _, p in chunk]})
    log(f"Built {len(sheets)} contact sheets ({cols}x{rows})")
    return sheets


# --------------------------------------------------------------------------- #
# 4. Outputs
# --------------------------------------------------------------------------- #
def write_transcripts(segments: list[dict], out_dir: Path, meta: dict) -> None:
    (out_dir / "transcript.json").write_text(
        json.dumps({"source": meta, "segments": segments}, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out_dir / "transcript.srt", "w", encoding="utf-8") as f:
        for n, s in enumerate(segments, 1):
            f.write(f"{n}\n{fmt_ts(s['start'], True)} --> {fmt_ts(s['end'], True)}\n{s['text']}\n\n")
    with open(out_dir / "transcript.txt", "w", encoding="utf-8") as f:
        for s in segments:
            f.write(f"[{fmt_ts(s['start'])}] {s['text']}\n")


def write_timeline(out_dir: Path, info: dict, sheets: list[dict], segments: list[dict],
                   interval: float, sub_meta: dict, duration: float) -> Path:
    lines = [f"# {info.get('title') or out_dir.name}\n"]
    for label, key in (("Channel", "channel"), ("URL", "webpage_url"), ("Uploaded", "upload_date"),
                       ("Views", "view_count")):
        if info.get(key):
            lines.append(f"- **{label}:** {info[key]}")
    lines.append(f"- **Duration:** {fmt_ts(duration)}")
    lines.append(f"- **Frames:** one every {interval:g}s -> `frames/NNNNNN.jpg` (second = number x {interval:g})")
    lines.append(f"- **Speech source:** {sub_meta.get('kind')} ({sub_meta.get('lang')})")
    desc = (info.get("description") or "").strip()
    if desc:
        lines += ["\n## Description\n", desc[:1500] + ("..." if len(desc) > 1500 else "")]
    chapters = info.get("chapters") or []
    if chapters:
        lines.append("\n## Chapters\n")
        lines += [f"- {fmt_ts(c['start_time'])} {c.get('title', '')}" for c in chapters]

    lines.append("\n## Timeline\n")
    lines.append("Each section = one contact sheet (frame grid, timestamp in each tile's corner) "
                 "+ the speech spoken during that span.\n")
    seg_i = 0
    for k, sh in enumerate(sheets):
        start = sh["start"]
        end = sheets[k + 1]["start"] if k + 1 < len(sheets) else duration + 1
        chap = "".join(f" · chapter: {c.get('title', '')}" for c in chapters if start <= c["start_time"] < end)
        lines.append(f"### {fmt_ts(start)}-{fmt_ts(min(end, duration))} · `{sh['file']}`{chap}")
        said = []
        while seg_i < len(segments) and segments[seg_i]["start"] < end:
            s = segments[seg_i]
            said.append(f"[{fmt_ts(s['start'])}] {s['text']}")
            seg_i += 1
        lines.append("> " + "\n> ".join(said) if said else "> *(no speech)*")
        lines.append("")
    path = out_dir / "timeline.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Let Claude watch a video: frames + synchronized transcript")
    ap.add_argument("source", nargs="?", help="YouTube (or any yt-dlp supported) URL, or a local video file")
    ap.add_argument("--check", action="store_true", help="check dependencies and exit")
    ap.add_argument("--out", default=None, help="base output dir (default: ~/claude-yt-viewer or $YTVIEW_OUT)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between frames (default 1)")
    ap.add_argument("--frame-width", type=int, default=1280, help="max width of full frames")
    ap.add_argument("--max-height", type=int, default=720, help="max downloaded video height")
    ap.add_argument("--cols", type=int, default=4, help="contact sheet columns")
    ap.add_argument("--rows", type=int, default=3, help="contact sheet rows")
    ap.add_argument("--tile-width", type=int, default=384, help="tile width in contact sheets")
    ap.add_argument("--langs", default="en", help="preferred subtitle languages, comma separated")
    ap.add_argument("--force-whisper", action="store_true", help="ignore platform subtitles, always use Whisper")
    ap.add_argument("--whisper-model", default="turbo", help="faster-whisper model: tiny/base/small/medium/large-v3/turbo")
    ap.add_argument("--whisper-lang", default=None, help="force Whisper language (e.g. en)")
    ap.add_argument("--no-subs", action="store_true", help="skip speech entirely")
    ap.add_argument("--cookies-from", default=None, help="browser to read cookies from (chrome, firefox, edge...)")
    args = ap.parse_args()

    if args.check:
        return 0 if check_deps() else 1
    if not args.source:
        ap.error("source is required (or use --check)")
    if not check_deps(verbose=False):
        check_deps()
        return 1

    base = Path(args.out).expanduser() if args.out else default_out_dir()
    local = Path(args.source)
    is_local = local.is_file()
    try:
        if is_local:
            info = {"title": local.stem, "id": safe_id(local.stem)}
            out_dir = base / safe_id(local.stem)
            out_dir.mkdir(parents=True, exist_ok=True)
            video = local.resolve()
        else:
            log("Fetching metadata...")
            info = ytdlp_info(args.source, args.cookies_from)
            out_dir = base / safe_id(info.get("id") or info.get("title", "video"))
            out_dir.mkdir(parents=True, exist_ok=True)
            keep = {k: info.get(k) for k in ("id", "title", "channel", "webpage_url", "upload_date", "duration",
                                              "view_count", "description", "chapters", "language", "tags")}
            (out_dir / "info.json").write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
            log(f"\"{info.get('title')}\" ({fmt_ts(info.get('duration') or 0)}) -> {out_dir}")
            video = download_video(args.source, out_dir, args.max_height, args.cookies_from)
    except Exception as e:
        msg = str(e)
        log(f"ERROR: {msg}")
        if any(s in msg.lower() for s in ("sign in", "bot", "age", "cookies", "private")):
            log("Hint: retry with --cookies-from chrome (or firefox/edge) to use your browser's YouTube login.")
        return 2

    duration = probe_duration(video)

    segments: list[dict] = []
    sub_meta = {"kind": "none", "lang": "-"}
    if not args.no_subs:
        track = None
        if not args.force_whisper and not is_local:
            track = pick_subtitle_track(info, [l.strip() for l in args.langs.split(",") if l.strip()])
        if track:
            kind, lang, t = track
            log(f"Using platform subtitles: {kind} [{lang}]")
            try:
                segments = parse_json3(fetch_json3(t, args.cookies_from))
                sub_meta = {"kind": f"YouTube subtitles ({'manual' if kind == 'manual' else 'auto-generated'})",
                            "lang": lang}
            except Exception as e:
                log(f"Could not fetch subtitles ({e}); falling back to Whisper")
        if not segments:
            if not track and not args.force_whisper and not is_local:
                log("No subtitles available; transcribing with Whisper")
            try:
                segments, wlang = transcribe_whisper(video, args.whisper_model, args.whisper_lang)
                sub_meta = {"kind": f"Whisper {args.whisper_model}", "lang": wlang}
            except Exception as e:
                log(f"WARNING: no transcript - {e}")
        write_transcripts(segments, out_dir, sub_meta)
        log(f"Transcript: {len(segments)} segments")

    frames = extract_frames(video, out_dir / "frames", args.interval, args.frame_width)
    log(f"Frames: {len(frames)}")
    sheets = build_sheets(frames, out_dir / "sheets", args.cols, args.rows, args.tile_width)
    (out_dir / "sheets.json").write_text(json.dumps(sheets, indent=1), encoding="utf-8")

    tl = write_timeline(out_dir, info, sheets, segments, args.interval, sub_meta, duration)
    log("DONE")
    print(json.dumps({
        "dir": str(out_dir),
        "timeline": str(tl),
        "sheets": len(sheets),
        "seconds_per_sheet": args.cols * args.rows * args.interval,
        "frames": len(frames),
        "segments": len(segments),
        "speech_source": sub_meta,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
