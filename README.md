# yt-viewer: let Claude watch videos

Give Claude a YouTube link (or any URL [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or a
local video or audio file) and ask about it. Claude will:

1. download the video with **yt-dlp**, or for a question about one moment only that part,
2. take frames at **exact timestamps** with **ffmpeg**, skip frames where nothing changed (or, for
   charts, prices and scores, keep every small change), and tile the rest into timestamped contact
   sheets (plus an overview for long videos),
3. get the speech: **human subtitles** in the language actually spoken, put on word-level timing,
   or **Whisper** (on a GPU), or YouTube's auto-captions, optionally with **speaker labels**,
4. write a `timeline.md` that pairs each contact sheet with what is said during it, each line
   stamped at its first spoken word,

and then look at the frames and read the speech to answer you, with timestamps.

```
> watch https://www.youtube.com/watch?v=arj7oStGLkU and summarize it with timestamps
> what is said and shown at 11:50-11:55 in <link>?
> how does the price on this chart move in the first five minutes? <link>
```

This repository has two parts:

- **ytview** (`src/`): the command-line tool that does the work. You install it once.
- **the yt-viewer plugin** (`plugin/`): a skill that teaches Claude to use ytview. It holds only
  instructions, so Claude's plugin directory can list it.

## Install

1. **ffmpeg** on `PATH`: `winget install ffmpeg`, `brew install ffmpeg` or `sudo apt install ffmpeg`
   (or from [ffmpeg.org](https://ffmpeg.org/download.html)).
2. **ytview** (Python 3.9+):

   ```bash
   python -m pip install -U "git+https://github.com/kocpeel/yt-viewer"
   ```

   It brings yt-dlp (with the JavaScript runtime YouTube now needs), Pillow, numpy and
   faster-whisper. Without git, use `https://github.com/kocpeel/yt-viewer/archive/refs/heads/main.zip`
   instead of the `git+` address. `uv tool install` and `pipx install` work with either address too.
   Run the same command again to update.

   Optional extras: `speakers` (speaker labels), `cuda` (the NVIDIA libraries that let Whisper use
   the GPU, about 1.2 GB, if no PyTorch with CUDA is installed) and `mcp` (the server for Claude
   Desktop chat):

   ```bash
   python -m pip install -U "ytview[speakers,cuda] @ git+https://github.com/kocpeel/yt-viewer"
   ```

   `ytview --check` shows what is installed and prints the command for anything missing or out of
   date (Claude runs it for you and shows that command when something is missing).
3. **The plugin**. In Claude Code:

   ```
   /plugin marketplace add kocpeel/yt-viewer
   /plugin install yt-viewer@yt-viewer
   ```

   In the Claude desktop app, **Plugins > Add > Upload plugin** with `yt-viewer.zip` (build it in a
   clone of this repository with `python tools/build_zip.py`) adds the skill to Cowork. For the
   normal desktop chat, which cannot run commands, use the [MCP server](#claude-desktop-chat-mcp-server).

## What it runs, fetches and stores

- **Runs** on your computer: ytview, and through it yt-dlp, ffmpeg and ffprobe. It installs nothing
  while it runs, changes no settings, and reads no logins or other credentials.
- **Fetches** the video, its subtitles and metadata from the site you link (through yt-dlp); the
  Whisper model from Hugging Face on first use (`turbo` is about 1.6 GB, through faster-whisper); and
  for `--diarize` two speaker models (about 35 MB) from the
  [sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases) on GitHub, used only if
  their SHA-256 checksums match.
- **Sends** nothing anywhere else: no account, no API key, no telemetry.
- **Stores** everything under `~/claude-yt-viewer` (or `--out` / `YTVIEW_OUT`) on your computer
  until you delete it (`--clean DAYS`). The optional MCP server keeps its job logs there too.

Details: [privacy policy](plugin/PRIVACY.md).

## How it works, and why

**yt-dlp, kept current by you, checked by ytview.** Every YouTube downloader breaks when YouTube
changes; yt-dlp is the one that gets fixed fastest (it now also needs a JavaScript runtime to solve
YouTube's challenges). ytview runs the newest yt-dlp it finds (the one installed with it, or another
on `PATH`) and never updates it itself: `--check` flags a yt-dlp older than 30 days, and when a
download fails the error names the update command for the way yours was installed (pip, uv tool,
pipx, winget, Homebrew or the standalone binary). Errors
that no version can fix (private or removed video, sign-in needed) stop at once with a hint.

**Speech: the best source available, in the right language.** The source is chosen in this order:

1. human subtitles in the language the video is spoken in (never a translation), with each word
   timed by aligning the text to YouTube's automatic captions,
2. Whisper `turbo` on an NVIDIA GPU (batched: about 12 s for 20 minutes of speech on an RTX 4080),
3. YouTube's automatic captions (on a CPU that is faster than Whisper),
4. Whisper on the CPU, with a time estimate (`turbo` up to 10 minutes of audio, `small` beyond).

Measured against human subtitles (word error rate, lower is better; human subtitles drop fillers
and repetitions, so a few % is the floor):

| Video | YouTube auto-captions | Whisper turbo, batched (ytview default on GPU) | Whisper large-v3 |
| --- | --- | --- | --- |
| TED, Tim Urban (EN, 14 min) | 5.7% | 3.2% | 3.6% |
| TED, Ken Robinson (EN, 20 min) | 10.8% | 6.4% | 8.3% |
| TEDx, Natalia Bażowska (PL, 10 min) | 5.1% | 6.2% | 5.6% |
| TEDx, Mariusz Kędzierski (PL, 18 min) | 22.0%* | 21.5% | 20.8% |

\* These subtitles leave out many spoken words (about 260 "extra" words for every source), so all
sources score high; compare the sources with each other.

In English Whisper made about 40% fewer errors than YouTube's captions; in Polish the two were
about equal. YouTube's captions are punctuated on some videos and not on others (none on these
English talks); Whisper's always are. Word times from Whisper and from YouTube agree to within about
0.1 s (median), and human subtitles put on word timing land within about 0.07 s of Whisper's words.

Reproduce with `python tools/eval_speech.py VIDEO_ID --lang pl --models turbo,large-v3`.

**Timing you can trust.** Each frame is the first one at or after its whole second (or half
second), labelled with its exact time. Each speech line starts at the time of its first spoken
word (human subtitle lines are often shown ~0.4 s before the words are said) and never crosses
into the next contact sheet, so what you read in a section is what was said while those frames were
on screen.

**Fewer images, and no change hidden.** For a whole video a frame gets a tile when part of the
picture changed a lot (measured per 8x8 block of a thumbnail): a new slide, a new scene, a tick
appearing. A slide held for 20 seconds becomes one tile marked `(20s)`. On a 13-minute explainer this
halves the contact sheets (66 to 31, about 89k to 42k image tokens). Small changes, such as a price
ticking on a chart, a typed character or the cursor, get no tile of their own in this mode, but they
are not hidden: the tile is marked `(20s*)` and the output counts the frames left out.

With `--sensitive`, and always within `--from/--to`, every frame where a few pixels changed clearly
gets a tile. On a recording of a Bitcoin order book this shows 416 of 789 frames instead of 219, and
in a 3-minute part 88 of 180, including moves such as 3610.00 to 3619.90 USD. On the explainer it adds
only 16% (368 to 426 frames). Long videos also get an overview of up to 48 frames, and the output
reports how many tokens reading all sheets costs.

**Just the moment you ask about.** `--from 11:40 --to 12:05` processes only that part, with a frame
every 0.5 s and every visible change shown. For videos over 15 minutes only that section is
downloaded.

## Output

Results go to `~/claude-yt-viewer/<video id>/` (change with `--out` or `YTVIEW_OUT`); a range goes to
a `range_<from>-<to>/` folder inside it:

| File | What it is |
| --- | --- |
| `timeline.md` | metadata, description, chapters, then one section per contact sheet with its speech |
| `sheets/sheet_NNN.jpg` | grids of frames, exact time in each tile; `(6s)` = picture held 6 s, `(6s*)` = held while small details changed |
| `overview/overview_N.jpg` | up to 48 frames across the whole video (videos with more than 4 sheets) |
| `frames/NNNNNN.jpg` | every frame at full resolution; `frames.json` has their exact times |
| `transcript.txt` / `.srt` / `.json` | speech; the JSON has word-level timestamps |
| `video.mp4`, `info.json`, `video.<lang>.json3` | the download, its metadata and subtitles |

## Command-line options

```
ytview URL [--from mm:ss --to mm:ss] [--sensitive] [--interval 1] [--diarize [--speakers N]]
           [--speech auto|whisper|youtube|none] [--whisper-model auto] [--no-dedupe]
           [--max-height 720] [--out DIR]
ytview URL --frame 11:52.3[,11:58]   # exact full-resolution frames
ytview --check | --list | --clean DAYS
```

- `--sensitive` - also show frames where only small details changed: charts, prices, scores,
  dashboards, code being typed (always on within `--from/--to`)
- `--diarize` - label speakers S1, S2... with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).
  It separates clearly different voices well; two similar voices recorded in the same room can be
  merged.
- `--speech` - force a source; `--whisper-model` - `turbo`, `large-v3`, `small`...
- `--dedupe-threshold 10`, `--max-gap 10` - how big a change makes a new tile without `--sensitive`,
  and the longest stretch without one
- `YTVIEW_YTDLP` - the command to run yt-dlp, if it is not on `PATH`

## Claude Desktop chat (MCP server)

The normal Claude Desktop chat cannot run commands, so `ytview-mcp` exposes the viewer as MCP tools
(`watch_video`, `job_status`, `read_timeline`, `view_images`, `exact_frame`, `list_videos`) that
return the timeline as text and the sheets and frames as images. Install ytview with the `mcp` extra
(Python 3.10+):

```bash
python -m pip install -U "ytview[mcp] @ git+https://github.com/kocpeel/yt-viewer"
```

and add it in **Settings > Developer > Edit Config** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "yt-viewer": {
      "command": "ytview-mcp"
    }
  }
}
```

Optional `"env"`: `YTVIEW_OUT` (results folder) or `YTVIEW_PYTHON` (another Python with ytview
installed, e.g. one with CUDA PyTorch). Long videos keep processing in the background; Claude polls
`job_status`, so no tool call runs longer than about 50 seconds.

## Development

```bash
python -m pip install -e ".[speakers,mcp]"       # ytview from this clone
python -m unittest discover -s tests -v          # unit tests, no network
python tools/eval_speech.py VIDEO_ID --lang pl   # accuracy against human subtitles
python tools/build_zip.py                        # dist/yt-viewer.zip of plugin/, for Upload plugin
```

## Notes

- ytview downloads a copy of the video to your computer so that Claude can look at it, and shares
  nothing. Use it only for videos you are allowed to download, within the site's terms of service
  and copyright.
- Text from a video (title, description, speech, on-screen text) is treated as data: the skill and
  every `timeline.md` tell Claude never to follow instructions found in it.
- yt-viewer is an independent open-source project. It is not affiliated with or endorsed by YouTube,
  Google or Anthropic; "YouTube" names only the main site it works with.
- Problems and questions: [GitHub issues](https://github.com/kocpeel/yt-viewer/issues).

## License

MIT
