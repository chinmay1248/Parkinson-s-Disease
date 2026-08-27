"""
Parallel downloader for OpenNeuro datasets.

OpenNeuro mirrors every dataset in a public S3 bucket that needs no credentials,
so the data can be pulled straight into whatever machine is doing the work. On a
home connection this is slow; inside a cloud notebook (Colab/Kaggle) the same
transfer runs one to two orders of magnitude faster, which is the entire reason
the project moves the heavy stages to a notebook.

Downloads run through a thread pool because each individual request spends
almost all of its time waiting on the network rather than on the CPU - so many
concurrent requests multiply throughput almost linearly up to the link limit.

The file list comes from each dataset's GitHub mirror, which stores the BIDS
metadata as real text files and the large binaries as pointers. That gives a
complete, authoritative path listing without downloading anything heavy.

Usage
-----
    from eeg_pipeline import fetch
    fetch.download_dataset("ds004584", Path("/content/data/ds004584"))
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3_BASE = "https://s3.amazonaws.com/openneuro.org"
GITHUB_TREE = "https://api.github.com/repos/OpenNeuroDatasets/{ds}/git/trees/master?recursive=1"

# Directories in the dataset repos that hold analysis scripts rather than data.
SKIP_PREFIXES = (".", "code/", "derivatives/", "sourcedata/")

DEFAULT_WORKERS = 16
RETRIES = 3


def list_dataset_files(dataset: str, timeout: int = 120) -> list:
    """Return every data file path in a dataset, via its GitHub mirror tree."""
    url = GITHUB_TREE.format(ds=dataset)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        tree = json.load(response)

    if tree.get("truncated"):
        raise RuntimeError(
            f"GitHub returned a truncated tree for {dataset}; cannot guarantee a complete file list."
        )

    paths = []
    for node in tree.get("tree", []):
        if node.get("type") != "blob":
            continue
        path = node["path"]
        if path.startswith(SKIP_PREFIXES):
            continue
        paths.append(path)
    return sorted(paths)


def _download_one(dataset: str, rel: str, dest: Path, timeout: int) -> tuple:
    """Download a single file. Returns (rel, status) where status is ok/skip/fail."""
    out = dest / rel
    if out.exists() and out.stat().st_size > 0:
        return rel, "skip", 0

    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE}/{dataset}/{rel}"
    tmp = out.with_suffix(out.suffix + ".part")

    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 256)
            # Rename only after a complete transfer, so an interrupted download
            # never leaves a truncated file that a later resume would skip.
            tmp.replace(out)
            return rel, "ok", out.stat().st_size
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == RETRIES - 1:
                tmp.unlink(missing_ok=True)
                return rel, "fail", 0
            time.sleep(2 * (attempt + 1))
    return rel, "fail", 0


def download_dataset(
    dataset: str,
    dest: Path,
    workers: int = DEFAULT_WORKERS,
    timeout: int = 300,
    files: list = None,
    progress_every: int = 25,
) -> dict:
    """
    Download an OpenNeuro dataset in parallel. Safe to re-run: existing files are
    skipped, so an interrupted download resumes where it left off.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    if files is None:
        print(f"[{dataset}] listing files...", flush=True)
        files = list_dataset_files(dataset)
    print(f"[{dataset}] {len(files)} files -> {dest}", flush=True)

    counts = {"ok": 0, "skip": 0, "fail": 0}
    failed, total_bytes = [], 0
    started = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, dataset, rel, dest, timeout) for rel in files]
        for i, future in enumerate(as_completed(futures), 1):
            rel, status, size = future.result()
            counts[status] += 1
            total_bytes += size
            if status == "fail":
                failed.append(rel)
            if i % progress_every == 0 or i == len(files):
                elapsed = max(time.time() - started, 1e-6)
                mb = total_bytes / 1048576
                print(
                    f"[{dataset}] {i}/{len(files)}  ok={counts['ok']} skip={counts['skip']} "
                    f"fail={counts['fail']}  {mb:.0f} MB  {mb / elapsed:.1f} MB/s",
                    flush=True,
                )

    elapsed = time.time() - started
    print(
        f"[{dataset}] done in {elapsed / 60:.1f} min - "
        f"ok={counts['ok']} skipped={counts['skip']} failed={counts['fail']}",
        flush=True,
    )
    if failed:
        print(f"[{dataset}] {len(failed)} file(s) failed; re-run to retry:", flush=True)
        for rel in failed[:10]:
            print(f"    {rel}", flush=True)

    return {"dataset": dataset, "dest": str(dest), "failed": failed, **counts}


def main(argv: list = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Download OpenNeuro datasets in parallel.")
    parser.add_argument("datasets", nargs="+", help="e.g. ds004584 ds003490")
    parser.add_argument("--dest", type=Path, required=True, help="Parent directory for the datasets")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args(argv)

    failures = 0
    for dataset in args.datasets:
        result = download_dataset(dataset, args.dest / dataset, workers=args.workers)
        failures += len(result["failed"])
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
