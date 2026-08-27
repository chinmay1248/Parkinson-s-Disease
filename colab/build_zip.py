"""
Rebuild colab/eeg_pipeline.zip from the current source.

Run this after any change to eeg_pipeline/ or the run_phase*.py scripts, so the
zip teammates upload to Colab (the no-GitHub path in colab/README_COLAB.md)
never silently drifts from the actual code.

    python colab/build_zip.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "eeg_pipeline.zip"

SCRIPTS = ["run_pipeline.py", "run_phase2.py", "run_phase3_4.py", "run_phase5.py",
           "run_phase6.py", "requirements.txt"]


def main() -> None:
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for py in sorted((ROOT / "eeg_pipeline").glob("*.py")):
            z.write(py, f"eeg_pipeline/{py.name}")
        for name in SCRIPTS:
            path = ROOT / name
            if path.exists():
                z.write(path, name)

    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(names)} files)")
    for n in names:
        print("  ", n)


if __name__ == "__main__":
    main()
