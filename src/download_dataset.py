"""Download the word-level MSL Medical clips (signs 1 to 40) and the two CSV files.

Sentence clips (signs 41 to 50) are skipped because the project does not use them.
The script is resumable: a file that already has the right size is not downloaded again.

Usage: python src/download_dataset.py --out data/raw
"""
import argparse
import json
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://www.kaggle.com/api/v1/datasets"
DATASET = "arkuuu21/msl-medical"
LAST_WORD_SIGN = 40


def list_files():
    """Return every file in the Kaggle dataset as (name, size in bytes)."""
    files, token = [], None
    while True:
        url = f"{API}/list/{DATASET}?pageSize=200"
        if token:
            url += "&pageToken=" + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        files += [(f["name"], f["totalBytes"]) for f in page["datasetFiles"]]
        token = page.get("nextPageToken")
        if not token:
            return files


def is_needed(name):
    """Keep the CSV files and the clips of signs 1 to 40."""
    if name.lower().endswith(".csv"):
        return True
    # Split from the right, because the signer "Sue_mum" contains an underscore.
    sign_number = int(Path(name).stem.rsplit("_", 2)[1])
    return 1 <= sign_number <= LAST_WORD_SIGN


def unzip_if_needed(part):
    """Kaggle sends some files inside a one-file zip. Replace the zip with its content."""
    if not zipfile.is_zipfile(part):
        return
    unpacked = part.with_name(part.name + ".unzipped")
    with zipfile.ZipFile(part) as archive:
        members = archive.infolist()
        if len(members) != 1:
            raise OSError(f"expected 1 file in the zip, found {len(members)}")
        with archive.open(members[0]) as source, open(unpacked, "wb") as f:
            shutil.copyfileobj(source, f, 1024 * 1024)
    unpacked.replace(part)


def download(name, size, out_dir, retries=4):
    """Download one file to a .part file, check its size, then rename it."""
    target = out_dir / Path(name).name
    if target.exists() and target.stat().st_size == size:
        return "skipped"
    part = target.with_name(target.name + ".part")
    url = f"{API}/download/{DATASET}/{urllib.parse.quote(name, safe='')}"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
                shutil.copyfileobj(response, f, 1024 * 1024)
            unzip_if_needed(part)
            if part.stat().st_size != size:
                raise OSError(f"got {part.stat().st_size} bytes, expected {size}")
            part.replace(target)
            return "downloaded"
        except (OSError, zipfile.BadZipFile):
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="folder for the files")
    parser.add_argument("--workers", type=int, default=4, help="files downloaded at once")
    parser.add_argument("--limit", type=int, help="only the N smallest files (for a quick test)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted((f for f in list_files() if is_needed(f[0])), key=lambda f: f[1])
    files = files[: args.limit]
    print(f"{len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB", flush=True)

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(download, n, s, args.out): n for n, s in files}
        for i, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed.append(jobs[job])
                print("FAILED", jobs[job], job.exception(), flush=True)
            if i % 50 == 0 or i == len(files):
                print(f"{i}/{len(files)} done", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} files failed. Run the script again to retry them.")


if __name__ == "__main__":
    main()
