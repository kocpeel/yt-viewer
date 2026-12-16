# yt-viewer: let Claude watch videos

A Claude Code plugin with one skill, `youtube-viewer`. Give Claude a YouTube link (or any URL
[yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or a local video or audio file) and ask about
it. Claude will:

1. download the video with **yt-dlp**, or for a question about one moment only that part,
2. take frames at **exact timestamps** with **ffmpeg**, skip frames where nothing changed, and tile
   the rest into timestamped contact sheets (plus an overview for long videos),
3. get the speech: **human subtitles** in the language actually spoken, put on word-level timing,
   or **Whisper** (on a GPU), or YouTube's auto-captions, optionally with **speaker labels**,
4. write a `timeline.md` that pairs each contact sheet with what is said during it, each line
   stamped at its first spoken word,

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

In the Claude desktop app, **Plugins > Add > Upload plugin** with `yt-viewer.zip` from the
[releases](https://github.com/kocpeel/yt-viewer/releases) adds the skill to Cowork. For the normal
desktop chat, which cannot run scripts, use the [MCP server](#claude-desktop-chat-mcp-server).

### Requirements

- Python 3.9+ and [ffmpeg](https://ffmpeg.org/) on `PATH` (`winget install ffmpeg`,
  `brew install ffmpeg`, `apt install ffmpeg`)
- **[uv](https://docs.astral.sh/uv/) (recommended)**: the script then installs its own packages in an
  isolated environment and always runs the newest yt-dlp. Without uv:
  `pip install -r skills/youtube-viewer/scripts/requirements.txt`
- optional: an NVIDIA GPU for fast Whisper. If PyTorch with CUDA is installed it is used as is;
  otherwise `YTVIEW_CUDA=1` makes uv fetch the CUDA libraries once (about 1.2 GB).

Check with `python skills/youtube-viewer/scripts/ytview.py --check`. Claude runs this itself when
something is missing and offers to install it.

## How it works, and why

**yt-dlp stays, but always current.** Every YouTube downloader breaks when YouTube changes; yt-dlp
is the one that gets fixed fastest (it now also needs a JavaScript runtime to solve YouTube's
challenges). So the script does not rely on whatever version is installed: with uv it runs the
newest stable yt-dlp (checked once a day, with its own Deno runtime), retries with the nightly
build if that fails, and only then falls back to a locally installed yt-dlp. Errors that no
version can fix (private or removed video, sign-in needed) stop at once with a hint.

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

**Fewer images, same information.** A frame is shown only when part of the picture changed, measured
per 8x8 block of a thumbnail, so a small tick appearing on a slide still counts while a static
slide held for 20 seconds becomes one tile marked `(20s)`. On a 13-minute explainer this halves the
contact sheets (66 to 31, about 89k to 42k image tokens) without losing any change. Long videos also
get an overview of up to 48 frames, and the output reports how many tokens reading all sheets costs.

**Just the moment you ask about.** `--from 11:40 --to 12:05` processes only that part, with a frame
every 0.5 s. For videos over 15 minutes only that section is downloaded.

## Output

Results go to `~/claude-yt-viewer/<video id>/` (change with `--out` or `YTVIEW_OUT`); a range goes to
a `range_<from>-<to>/` folder inside it:

| File | What it is |
| --- | --- |
| `timeline.md` | metadata, description, chapters, then one section per contact sheet with its speech |
| `sheets/sheet_NNN.jpg` | grids of frames, exact time in each tile, `(6s)` = picture held 6 s |
| `overview/overview_N.jpg` | up to 48 frames across the whole video (videos with more than 4 sheets) |
| `frames/NNNNNN.jpg` | every frame at full resolution; `frames.json` has their exact times |
| `transcript.txt` / `.srt` / `.json` | speech; the JSON has word-level timestamps |
| `video.mp4`, `info.json`, `video.<lang>.json3` | the download, its metadata and subtitles |

## Script options

```
python ytview.py URL [--from mm:ss --to mm:ss] [--interval 1] [--diarize [--speakers N]]
                     [--speech auto|whisper|youtube|none] [--whisper-model auto] [--no-dedupe]
                     [--cookies-from chrome] [--max-height 720] [--out DIR]
python ytview.py URL --frame 11:52.3[,11:58]   # exact full-resolution frames
python ytview.py --check | --list | --clean DAYS
```

- `--diarize` - label speakers S1, S2... with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
  (about 35 MB of models, downloaded once). It separates clearly different voices well; two similar
  voices recorded in the same room can be merged.
- `--speech` - force a source; `--whisper-model` - `turbo`, `large-v3`, `small`...
- `--dedupe-threshold 10`, `--max-gap 10` - how much must change for a new frame, and the longest
  stretch without one
- `--cookies-from chrome` - use your browser's YouTube login when YouTube asks to sign in

## Claude Desktop chat (MCP server)

The normal Claude Desktop chat cannot run scripts, and plugins cannot add local servers to it, so
`mcp-server/server.py` exposes the viewer as MCP tools (`watch_video`, `job_status`,
`read_timeline`, `view_images`, `exact_frame`, `list_videos`) that return the timeline as text and
the sheets and frames as images. Add it in **Settings > Developer > Edit Config**
(`claude_desktop_config.json`), with the path to your clone of this repository:

```json
{
  "mcpServers": {
    "yt-viewer": {
      "command": "uv",
      "args": ["run", "--script", "C:/path/to/yt-viewer/mcp-server/server.py"]
    }
  }
}
```

Optional `"env"`: `YTVIEW_OUT` (results folder), `YTVIEW_PYTHON` (a Python that already has the
packages, e.g. with CUDA PyTorch) or `YTVIEW_CUDA: "1"`. Long videos keep processing in the
background; Claude polls `job_status`, so no tool call runs longer than about 50 seconds.

## Development

```bash
python -m unittest discover -s tests -v          # unit tests, no network
python tools/eval_speech.py VIDEO_ID --lang pl   # accuracy against human subtitles
```

## Notes

- Downloading videos may be restricted by YouTube's Terms of Service and by copyright. Use it for
  videos you are allowed to download.
- Whisper models are downloaded from Hugging Face on first use (`turbo` is about 1.6 GB).
- Text from a video (title, description, speech, on-screen text) is treated as data: the skill and
  every `timeline.md` tell Claude never to follow instructions found in it.

## License

MIT
