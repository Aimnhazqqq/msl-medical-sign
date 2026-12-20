"""The fixed leave-one-signer-out (LOSO) rounds.

Usage: python src/splits.py --metadata data/metadata.csv --labels data/labels.csv --results results
"""
import argparse
import json
from pathlib import Path

import pandas as pd

SIGNERS = ["Amy", "Albert", "Choo", "Ernest", "Joel", "Sue", "Sue_mum"]
# round: (test signer, validation signer). Everybody else is used for training.
ROUNDS = {1: ("Amy", "Albert"), 2: ("Albert", "Choo"), 3: ("Choo", "Ernest"), 4: ("Ernest", "Joel"),
          5: ("Joel", "Sue"), 6: ("Sue", "Amy"), 7: ("Sue_mum", "Amy")}


def round_signers(round_number, left_out=()):
    """Return the signers of each part. left_out removes signers from training (family check)."""
    test, validation = ROUNDS[round_number]
    train = [s for s in SIGNERS if s not in (test, validation, *left_out)]
    return {"train": train, "val": [validation], "test": [test]}


def split_metadata(metadata, round_number, left_out=()):
    """Split the clips by signer and stop if anybody appears in two parts."""
    signers = round_signers(round_number, left_out)
    parts = {name: metadata[metadata["signer"].isin(people)] for name, people in signers.items()}
    check_no_leakage(parts)
    return parts


def check_no_leakage(parts):
    """The test and validation signers must never be in training, or be the same person."""
    people = {name: set(part["signer"]) for name, part in parts.items()}
    assert all(people.values()), f"A part has no clips: {people}"
    assert not people["train"] & people["test"], "The test signer is in the training set"
    assert not people["train"] & people["val"], "The validation signer is in the training set"
    assert not people["val"] & people["test"], "The test signer is also the validation signer"


def count_classes(metadata, labels):
    """Count clips per sign for every round and part, with a 0 for absent signs."""
    rows = []
    for number in ROUNDS:
        for name, part in split_metadata(metadata, number).items():
            counts = part["sign_number"].value_counts()
            for sign in labels.itertuples():
                rows.append((number, name, "+".join(sorted(part["signer"].unique())), sign.sign_number,
                             sign.malay, int(counts.get(sign.sign_number, 0))))
    return pd.DataFrame(rows, columns=["round", "part", "signers", "sign_number", "malay", "clips"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    folds = {number: round_signers(number) for number in ROUNDS}
    (args.results / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    counts = count_classes(pd.read_csv(args.metadata), pd.read_csv(args.labels))
    counts.to_csv(args.results / "fold_class_counts.csv", index=False)
    print(counts.groupby(["round", "part"], sort=False)["clips"].agg(["sum", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
