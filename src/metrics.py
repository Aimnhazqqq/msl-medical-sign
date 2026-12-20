"""Scores for one set of predictions."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(scores, targets, k=5):
    """scores: (clips, classes). targets: true class per clip.

    Macro F1 is averaged over the signs that are present in this set, so a sign that the signer
    never recorded does not count as a 0.
    """
    predicted = scores.argmax(axis=1)
    top_k = np.argsort(-scores, axis=1)[:, :k]
    return {"accuracy": accuracy_score(targets, predicted),
            "macro_f1": f1_score(targets, predicted, labels=np.unique(targets), average="macro",
                                 zero_division=0),
            "top5": float((top_k == targets[:, None]).any(axis=1).mean())}
