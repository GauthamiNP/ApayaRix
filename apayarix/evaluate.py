"""Metrics that stay honest when fewer than 2 in 1,000 transactions are fraud."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def alert_threshold(scores, alert_rate):
    """The score that flags about `alert_rate` of transactions. Needs no fraud labels."""
    return float(np.quantile(scores, 1 - alert_rate))


def evaluate(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    flagged = scores > threshold
    caught = int((flagged & (y == 1)).sum())
    alerts, frauds = int(flagged.sum()), int((y == 1).sum())
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": caught / max(alerts, 1),
        "recall": caught / max(frauds, 1),
        "f1": 2 * caught / max(alerts + frauds, 1),
        "alerts": alerts,
        "caught": caught,
        "frauds": frauds,
    }


def pr_auc_interval(y, scores, rounds=300, seed=0):
    """95% bootstrap range. The test set has few frauds, so small gaps can be luck."""
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(rounds):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        values.append(average_precision_score(y[idx], scores[idx]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def pr_curve(y, scores):
    """Precision and recall for a chart: one point for each additional fraud caught."""
    precision, recall, _ = precision_recall_curve(y, scores)
    # Drop scikit-learn's artificial last point, then keep the best precision at each recall.
    best = {}
    for r, p in zip(recall[:-1], precision[:-1]):
        best[r] = max(p, best.get(r, 0))
    return [[round(float(r), 4), round(float(p), 4)] for r, p in sorted(best.items()) if r > 0]
