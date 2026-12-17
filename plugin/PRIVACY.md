# Privacy policy

yt-viewer is a Claude plugin that teaches Claude to use ytview, a command-line tool you install
on your own computer. Both work entirely on your computer: there is no server, no account, no
analytics and no telemetry, and their author receives no data from them.

## What they collect

Nothing about you. ytview processes only the video link or file you ask Claude to watch.

## What ytview connects to

- **The site of the video you link** (for example YouTube), through yt-dlp, to download that
  video, its subtitles and its metadata. The site sees an ordinary request from your computer, as
  it would from a browser, under that site's own privacy policy.
- **Hugging Face** (huggingface.co), once, to download the Whisper speech model, through
  faster-whisper. This happens only for videos without usable subtitles.
- **GitHub** (github.com), once, to download two speaker models from the sherpa-onnx releases.
  This happens only when you ask for speaker labels. Their SHA-256 checksums are verified before use.

It sends nothing else anywhere. It does not read logins, tokens or other credentials.

## What it stores, and for how long

The downloaded video, frames, contact sheets, subtitles and transcript stay on your computer, in
`~/claude-yt-viewer` (or the folder you choose with `--out` or `YTVIEW_OUT`), until you delete
them. Use `ytview --list` to see them and `ytview --clean DAYS` to delete old ones. The speaker
models are kept in `.models` inside that folder, and the Whisper model in the Hugging Face cache.

## What Claude sees

Claude reads the timeline, transcript and images it chooses to look at, as part of your
conversation. That conversation is covered by the terms and privacy policy of your Claude account.

## Children

yt-viewer is a general-purpose tool and is not directed at children.

## Contact

Questions or concerns: open an issue at https://github.com/kocpeel/yt-viewer/issues
