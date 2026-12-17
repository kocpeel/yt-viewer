# yt-viewer: let Claude watch videos

Give Claude a YouTube link (or any address [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or
a local video or audio file) and ask about it: a summary with timestamps, what is said and shown at
a given moment, or how a price on a chart moves. Claude runs the free ytview tool on your computer,
which:

1. downloads the video with yt-dlp, or for a question about one moment only that part,
2. takes frames at exact timestamps with ffmpeg, skips the ones where nothing changed (or keeps
   every small change, for charts, prices and scores), and tiles them into timestamped contact
   sheets,
3. gets the speech: human subtitles in the language actually spoken, put on word-level timing, or
   Whisper speech recognition, or YouTube's automatic captions, optionally with speaker labels,
4. writes a timeline that pairs each contact sheet with what is said during it,

and then Claude looks at the frames and reads the speech to answer you, with timestamps.

## Examples

- Watch https://www.youtube.com/watch?v=arj7oStGLkU and summarize it with timestamps.
- What is said and shown at 11:50-11:55 in this video? (with a link)
- How does the price on this chart move in the first five minutes? (with a link)

## Requirements

This plugin holds only instructions for Claude. The work is done by two free tools that you
install once:

- **ytview**, the open-source tool from this project. It brings yt-dlp, Pillow, numpy and
  faster-whisper with it. Install instructions: https://github.com/kocpeel/yt-viewer#install
- **ffmpeg**: https://ffmpeg.org/download.html

Claude checks them with `ytview --check`, which lists anything missing or out of date together
with the command that fixes it. Claude runs such a command only if you agree.

## What it runs, fetches and stores

- **Runs**: ytview on your computer, and through it yt-dlp, ffmpeg and ffprobe, only when you ask
  Claude to watch a video. Nothing is installed while it runs, and no logins or other credentials
  are read.
- **Fetches**: the video, its subtitles and metadata from the site you link; the Whisper model from
  Hugging Face on first use (about 1.6 GB); and, for speaker labels, two models (about 35 MB) from
  the sherpa-onnx releases on GitHub, used only if their SHA-256 checksums match.
- **Sends**: nothing anywhere else. There is no account, no API key and no telemetry.
- **Stores**: everything in `~/claude-yt-viewer` on your computer until you delete it
  (`ytview --clean DAYS` deletes results older than that).

Details: [privacy policy](PRIVACY.md).

## Notes

- ytview downloads a copy of the video to your computer so that Claude can look at it, and shares
  nothing. Use it only for videos you are allowed to download, within the site's terms of service
  and copyright.
- Text from a video (title, description, speech, on-screen text) is treated as data: the skill and
  every timeline tell Claude never to follow instructions found in it.
- yt-viewer is an independent open-source project. It is not affiliated with or endorsed by YouTube,
  Google or Anthropic; "YouTube" names only the main site it works with.
- Problems and questions: [GitHub issues](https://github.com/kocpeel/yt-viewer/issues).

## License

MIT
