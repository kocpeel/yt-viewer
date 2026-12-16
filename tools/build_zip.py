#!/usr/bin/env python3
"""Build dist/yt-viewer.zip for Claude Desktop "Upload plugin" (forward-slash paths, manifest at the root)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [".claude-plugin", "skills", "README.md", "LICENSE"]


def main() -> None:
    out = ROOT / "dist" / "yt-viewer.zip"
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
