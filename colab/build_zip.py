"""
Rebuild colab/eeg_pipeline.zip from the current source.

Run this after any change to eeg_pipeline/ or scripts/, so the
zip teammates upload to Colab (the no-GitHub path in colab/README_COLAB.md)
never silently drifts from the actual code.

    python colab/build_zip.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "eeg_pipeline.zip"


def main() -> None:
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for py in sorted((ROOT / "eeg_pipeline").glob("*.py")):
            z.write(py, f"eeg_pipeline/{py.name}")
        for py in sorted((ROOT / "scripts").glob("*.py")):
            z.write(py, f"scripts/{py.name}")
        z.write(ROOT / "requirements.txt", "requirements.txt")

    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(names)} files)")
    for n in names:
        print("  ", n)


if __name__ == "__main__":
    main()
