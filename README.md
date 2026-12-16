# yt-viewer: let Claude watch videos

A Claude Code plugin with one skill, `youtube-viewer`. Give Claude a YouTube link (or any URL
[yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or a local video file) and ask about it.
Claude will:

1. download the video with **yt-dlp** (up to 720p),
2. take **one frame every second** with **ffmpeg** and tile them into timestamped 4x3 contact sheets,
3. take the video's **subtitles** (manual first, then auto-captions in the original language) or,
   when there are none, **transcribe the audio with Whisper** (faster-whisper, GPU if available),
4. write a `timeline.md` that pairs every 12 seconds of frames with what is said in them,

and then look at the frames and read the speech to answer you, with timestamps.

```
> what do they say at 11:50-11:55 and what is on screen?
```

## Install

In Claude Code:

```
/plugin marketplace add kocpeel/yt-viewer
/plugin install yt-viewer@yt-viewer
```

or from a shell:

```bash
claude plugin marketplace add kocpeel/yt-viewer
claude plugin install yt-viewer@yt-viewer
```

In the Claude desktop app you can also use **Plugins > Add > Upload plugin** with the
`yt-viewer.zip` from the [releases](https://github.com/kocpeel/yt-viewer/releases).

### Requirements

The skill runs a Python script on your machine, so it needs:

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/) on `PATH` (`winget install ffmpeg`, `brew install ffmpeg`, `apt install ffmpeg`)
- `pip install yt-dlp pillow`
- for videos without subtitles: `pip install faster-whisper numpy` (an NVIDIA GPU makes it much faster)

Check with:

```bash
python skills/youtube-viewer/scripts/ytview.py --check
```

Claude runs this check itself when something is missing and offers to install it.

## Output

Results go to `~/claude-yt-viewer/<video id>/` (change with `--out` or the `YTVIEW_OUT` variable):

| File | What it is |
| --- | --- |
| `timeline.md` | metadata, description, chapters, then one section per contact sheet with its speech |
| `sheets/sheet_NNN.jpg` | 4x3 grid of frames with the timestamp in each tile |
| `frames/NNNNNN.jpg` | full frames, number = second |
| `transcript.txt` / `.srt` / `.json` | speech; the JSON has word-level timestamps |
| `video.mp4`, `info.json` | the download and its metadata |

## Script options

```
python ytview.py URL [--interval 1] [--langs en] [--force-whisper] [--whisper-model turbo]
                     [--cookies-from chrome] [--max-height 720] [--out DIR] [--no-subs]
```

- `--interval N` - seconds between frames (use 2-5 for long videos)
- `--langs pl,en` - preferred subtitle languages
- `--force-whisper` - ignore YouTube subtitles
- `--whisper-model` - `tiny`, `base`, `small`, `medium`, `large-v3`, `turbo` (default)
- `--cookies-from chrome` - use your browser's YouTube login when YouTube asks to sign in

## Notes

- Downloading videos may be restricted by YouTube's Terms of Service and by copyright. Use it for
  videos you are allowed to download.
- Whisper models are downloaded from Hugging Face on first use (`turbo` is about 1.6 GB).

## License

MIT
