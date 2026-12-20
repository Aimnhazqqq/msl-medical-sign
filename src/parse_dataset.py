"""Turn the video file names into tables: metadata, coverage, missing clips and labels.

Usage: python src/parse_dataset.py --raw data/raw --data data --results results
"""
import argparse
from pathlib import Path

import pandas as pd

SIGNERS = ["Amy", "Albert", "Choo", "Ernest", "Joel", "Sue", "Sue_mum"]
TAKES = ["a", "b", "c"]
WORD_SIGNS = range(1, 41)  # signs 41 to 50 are sentences, which we do not use


def parse_name(file_name):
    """Split '<Signer>_<SignNumber>_<Take>.mp4' into its three parts.

    We split from the right because the signer 'Sue_mum' contains an underscore,
    and lower-case the take because at least one file uses a capital letter.
    """
    signer, sign_number, take = Path(file_name).stem.rsplit("_", 2)
    return signer, int(sign_number), take.lower()


def build_metadata(raw_dir):
    """Return one row per word clip found in raw_dir."""
    rows = []
    for path in raw_dir.glob("*.mp4"):
        signer, sign_number, take = parse_name(path.name)
        if sign_number not in WORD_SIGNS:
            continue
        if signer not in SIGNERS or take not in TAKES:
            raise ValueError(f"Unexpected file name: {path.name}")
        rows.append((path.name, signer, sign_number, take, sign_number - 1))
    table = pd.DataFrame(rows, columns=["path", "signer", "sign_number", "take", "label"])
    if table.duplicated(["signer", "sign_number", "take"]).any():
        raise ValueError("Two files have the same signer, sign and take")
    return table.sort_values(["signer", "sign_number", "take"]).reset_index(drop=True)


def build_coverage(metadata):
    """Count clips for every signer (rows) and sign (columns)."""
    counts = pd.crosstab(metadata["signer"], metadata["sign_number"])
    return counts.reindex(index=SIGNERS, columns=list(WORD_SIGNS), fill_value=0)


def find_missing(metadata):
    """List every signer, sign and take combination that has no video."""
    found = set(zip(metadata["signer"], metadata["sign_number"], metadata["take"]))
    expected = [(p, s, t) for p in SIGNERS for s in WORD_SIGNS for t in TAKES]
    return pd.DataFrame([e for e in expected if e not in found],
                        columns=["signer", "sign_number", "take"])


def check_kaggle_split(raw_dir, metadata):
    """Compare the two Kaggle CSV files with the videos. They have no header row."""
    parts = {}
    for part in ("train", "test"):
        table = pd.read_csv(raw_dir / f"msl_medical_{part}_kaggle_fixed.csv",
                            header=None, names=["path", "label"])
        parsed = [parse_name(p) for p in table["path"]]
        wrong = sum(sign - 1 != label for (_, sign, _), label in zip(parsed, table["label"]))
        parts[part] = set(parsed)
        print(f"Kaggle {part}: {len(table)} rows, {len(table) - len(parts[part])} duplicates, "
              f"{wrong} labels that differ from sign number - 1")
    videos = set(zip(metadata["signer"], metadata["sign_number"], metadata["take"]))
    listed = parts["train"] | parts["test"]
    print(f"In both train and test: {len(parts['train'] & parts['test'])}")
    print(f"Videos not in a CSV: {sorted(videos - listed)}")
    print(f"CSV rows with no video: {sorted(listed - videos)}")


def write_labels(path):
    """Create the sign-name table once. Never overwrite names the team has filled in."""
    if path.exists():
        print(f"{path} already exists, left unchanged")
        return
    pd.DataFrame({"sign_number": list(WORD_SIGNS), "label": [s - 1 for s in WORD_SIGNS],
                  "malay": "", "english": ""}).to_csv(path, index=False)
    print(f"TODO: the dataset has no sign names. Fill in 'malay' and 'english' in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="folder with the videos and CSVs")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    metadata = build_metadata(args.raw)
    coverage = build_coverage(metadata)
    missing = find_missing(metadata)
    metadata.to_csv(args.data / "metadata.csv", index=False)
    coverage.to_csv(args.results / "coverage.csv")
    missing.to_csv(args.results / "missing_clips.csv", index=False)
    write_labels(args.data / "labels.csv")

    print(f"{len(metadata)} word clips, {metadata['signer'].nunique()} signers, "
          f"{metadata['sign_number'].nunique()} signs")
    print("Clips per signer:", coverage.sum(axis=1).to_dict())
    print(f"Missing clips: {len(missing)}")
    if len(missing) <= 20:
        print(missing.to_string(index=False))
    check_kaggle_split(args.raw, metadata)


if __name__ == "__main__":
    main()
