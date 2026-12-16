---
name: youtube-viewer
description: Watch a YouTube video (or any yt-dlp supported URL, or a local video file) - downloads it, takes one frame per second, gets the video's subtitles or transcribes the audio with Whisper, and builds a timeline that syncs what is shown with what is said. Use when the user shares a video link or file and wants it watched, summarized, or asks what is said or shown at a given moment.
license: MIT
compatibility: Needs Python 3.9+, ffmpeg on PATH, network access, and pip packages yt-dlp and pillow (faster-whisper and numpy for videos without subtitles; a CUDA GPU makes Whisper much faster).
---

# YouTube Viewer

## 1. Process the video

```bash
python "${CLAUDE_SKILL_DIR}/scripts/ytview.py" "<URL or path to a video file>"
```

Use `python3` where `python` is not Python 3. Run it in the background for videos longer than
about 10 minutes, since downloading and Whisper can take a while.

If it reports missing dependencies, run `python "${CLAUDE_SKILL_DIR}/scripts/ytview.py" --check`,
tell the user what is missing and offer to install it:
`pip install -r "${CLAUDE_SKILL_DIR}/scripts/requirements.txt"` plus ffmpeg from the OS package manager.

Useful options:
- `--interval 2` - one frame every 2 s (for videos over ~30 min consider 2-5 s)
- `--langs pl,en` - preferred subtitle languages (match the user's language)
- `--force-whisper` - ignore YouTube subtitles (e.g. when auto-captions are poor)
- `--whisper-model large-v3` - more accurate than the default `turbo`
- `--cookies-from chrome` - when YouTube asks to sign in or confirm age
- `--out DIR` - where results go (default `~/claude-yt-viewer`, or `$YTVIEW_OUT`)

Re-running on the same video reuses the download and frames. The last thing printed is JSON with
`dir` (the result folder) and `timeline`.

## 2. Watch it

In the result folder:
- `timeline.md` - **start here**: metadata, description, chapters, then one section per contact
  sheet with the speech spoken in that span.
- `sheets/sheet_NNN.jpg` - 4x3 grid of frames, timestamp in each tile's top-left corner. One sheet
  is 12 seconds at the default interval. Open them with the Read tool (they are images).
- `frames/NNNNNN.jpg` - full frames; the number times the interval is the second in the video.
  Open one when a detail is too small on the sheet (on-screen text, code, charts, slides).
- `transcript.txt` / `.srt` / `.json` - speech only; the JSON has word-level timestamps.

How to watch:
1. Read `timeline.md` (in parts for very long videos).
2. For a question about a specific moment, compute the sheet: `sheet = floor(seconds / 12)` at the
   default interval, and go straight there. For a summary, read the sheets in order, several in
   parallel per step, pairing each with the speech from the same section.
3. Open a full frame from `frames/` whenever a detail matters and is not legible on the sheet.
4. Answer with mm:ss timestamps so the user can jump to the moment. Note when the speech comes from
   auto-generated captions, which can mishear words.
