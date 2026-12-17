#!/usr/bin/env python3
"""Build dist/yt-viewer.zip of the plugin/ folder for Claude Desktop "Upload plugin"
(forward-slash paths, manifest at the root of the zip). The plugin holds only Markdown, JSON,
the license and the icon; the ytview tool it runs is installed separately (see README.md)."""
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "plugin"
FILES = [".claude-plugin", "skills", "README.md", "PRIVACY.md", "LICENSE"]


def main() -> None:
    out = REPO / "dist" / "yt-viewer.zip"  # outside plugin/: the plugin folder must not hold archives
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            p = ROOT / name
            for f in sorted([p] if p.is_file() else p.rglob("*")):
                rel = f.relative_to(ROOT).parts
                hidden = any(part.startswith(".") and part != ".claude-plugin" for part in rel)
                if f.is_file() and not hidden and "__pycache__" not in rel and f.suffix != ".pyc":
                    z.write(f, f.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    print(f"{out} ({out.stat().st_size // 1024} KB, {len(names)} files)")
    for n in names:
        print("  " + n)


if __name__ == "__main__":
    main()
