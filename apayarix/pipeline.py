"""Train and compare every detector, keep the best anomaly detector, and score new data."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, LABEL, download, load, make_features, split_by_time
from .detectors import ANOMALY_DETECTORS, SUPERVISED
from .evaluate import alert_threshold, evaluate, pr_auc_interval, pr_curve

MEDIUM = 98  # suspicion score where "Medium" risk starts


def train(data_path, model_path, results_dir, alert_rate=0.002, seed=42):
    from .plots import plot_comparison, plot_pr_curves  # only training draws charts

    df = load(download(data_path))
    parts = split_by_time(df)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = [
        (make_features(p), p[LABEL].to_numpy()) for p in parts
    ]
    results = {
        "alert_rate": alert_rate,
        "split": {
            name: {"rows": len(y), "frauds": int(y.sum())}
            for name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]
        },
        "models": {},
    }

    fitted, test_scores = {}, {}
    for name, cls in {**ANOMALY_DETECTORS, **SUPERVISED}.items():
        start = time.perf_counter()
        model = cls(seed=seed).fit(X_train, y_train)
        val_scores, scores = model.score(X_val), model.score(X_test)
        threshold = alert_threshold(val_scores, alert_rate)
        results["models"][name] = {
            "validation_pr_auc": evaluate(y_val, val_scores, threshold)["pr_auc"],
            "test": evaluate(y_test, scores, threshold),
            "test_pr_auc_95": pr_auc_interval(y_test, scores),
            "supervised": name in SUPERVISED,
            "pr_curve": pr_curve(y_test, scores),
            "seconds": round(time.perf_counter() - start, 1),
        }
        fitted[name], test_scores[name] = (model, val_scores), scores
        t = results["models"][name]["test"]
        print(f"{name:34} PR-AUC {t['pr_auc']:.3f}  caught {t['caught']}/{t['frauds']} "
              f"with {t['alerts']} alerts")

    # Pick on validation, never on test, so the test numbers stay a fair estimate.
    best = max(ANOMALY_DETECTORS, key=lambda n: results["models"][n]["validation_pr_auc"])
    results["chosen"] = best
    print(f"Chosen on validation data: {best}")

    model, val_scores = fitted[best]
    normal = X_train[y_train == 0]
    bundle = {
        "name": best,
        "model": model,
        "reference_scores": np.sort(val_scores),
        "alert_rate": alert_rate,
        "normal_mean": normal.mean(),
        "normal_std": normal.std(),
    }
    model_path, results_dir = Path(model_path), Path(results_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    (results_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_comparison(results, results_dir / "comparison.png")
    plot_pr_curves(y_test, test_scores, results_dir / "pr_curves.png")
    save_sample(parts[2], results_dir / "sample_transactions.csv", seed)
    save_dashboard_data(parts[2], test_scores[best], results_dir / "transactions.parquet")
    save_quickstart(bundle, normal, results_dir / "quickstart.npz", seed)
    return results


def save_sample(test_df, path, seed):
    """A small file for trying the dashboard. Fraud is over-represented on purpose."""
    fraud = test_df[test_df[LABEL] == 1]
    normal = test_df[test_df[LABEL] == 0].sample(2000, random_state=seed)
    fraud = fraud.sample(min(20, len(fraud)), random_state=seed)
    pd.concat([normal, fraud]).sort_values("Time").to_csv(path, index=False)


def save_dashboard_data(test_df, scores, path):
    """The scored test period, so the dashboard opens with real results and no training."""
    out = test_df.astype({c: "float32" for c in test_df.columns if c.startswith("V")})
    out.insert(0, "id", [f"TXN-{i:06d}" for i in test_df.index])
    out["raw_score"] = scores
    out.to_parquet(path, index=False)


def save_quickstart(bundle, normal, path, seed):
    """What the dashboard needs, as plain numbers instead of a pickled model.

    A detector that learns from a small sample can be rebuilt from that sample in seconds,
    on any scikit-learn version. For other detectors, scoring new files needs training first.
    """
    max_rows = bundle["model"].max_rows
    rows = np.empty((0, normal.shape[1]))
    if max_rows:
        rows = normal.to_numpy()
        if len(rows) > max_rows:
            rows = rows[np.random.default_rng(seed).choice(len(rows), max_rows, replace=False)]
    np.savez_compressed(
        path,
        name=bundle["name"],
        alert_rate=bundle["alert_rate"],
        reference_scores=bundle["reference_scores"],
        normal_mean=bundle["normal_mean"].to_numpy(),
        normal_std=bundle["normal_std"].to_numpy(),
        rows=rows.astype("float32"),
    )


def load_quickstart(path, with_model=True):
    """Read the quick-start file. The model takes a few seconds to rebuild, so it is optional."""
    with np.load(path) as saved:
        bundle = {
            "name": str(saved["name"]),
            "alert_rate": float(saved["alert_rate"]),
            "reference_scores": saved["reference_scores"],
            "normal_mean": pd.Series(saved["normal_mean"], FEATURES),
            "normal_std": pd.Series(saved["normal_std"], FEATURES),
        }
        rows = saved["rows"]
    if with_model:
        if not len(rows):
            raise ValueError("This detector has no quick start. Run `python -m apayarix train`.")
        bundle["model"] = ANOMALY_DETECTORS[bundle["name"]]().fit(rows, np.zeros(len(rows)))
    return bundle


def load_model(model_path, quickstart_path):
    """Prefer the model you trained. Fall back to the quick-start copy."""
    if Path(model_path).exists():
        return joblib.load(model_path)
    return load_quickstart(quickstart_path)


def suspicion(reference, raw):
    """Percent of past transactions that looked less unusual."""
    return 100 * np.searchsorted(reference, raw, side="right") / len(reference)


def risk_levels(suspicion_scores, alerts):
    """High for alerts, Medium for the most unusual of the rest, Low for everything else."""
    return np.select([alerts, suspicion_scores >= MEDIUM], ["High", "Medium"], "Low")


def deviations(bundle, df):
    """How far each feature is from normal, in standard deviations."""
    return (make_features(df) - bundle["normal_mean"]) / bundle["normal_std"]


def score(bundle, df, alert_rate=None):
    """Return df plus a 0-100 suspicion score, an alert flag and the oddest features."""
    X = make_features(df)
    raw = bundle["model"].score(X)
    reference = bundle["reference_scores"]
    threshold = alert_threshold(reference, alert_rate or bundle["alert_rate"])

    out = df.copy()
    out["suspicion"] = suspicion(reference, raw)
    out["alert"] = raw > threshold
    out["raw_score"] = raw
    z = deviations(bundle, df).to_numpy()
    top = np.argsort(-np.abs(z), axis=1)[:, :3]
    out["oddest_features"] = [
        ", ".join(f"{FEATURES[j]} ({z[i, j]:+.1f})" for j in row) for i, row in enumerate(top)
    ]
    return out.sort_values("raw_score", ascending=False)
