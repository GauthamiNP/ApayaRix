import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from apayarix.data import FEATURES, RAW_COLUMNS, load, make_features, split_by_time
from apayarix.detectors import ANOMALY_DETECTORS
from apayarix.evaluate import alert_threshold, evaluate
from apayarix.pipeline import score


def transactions(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(shift, 1, (n, len(RAW_COLUMNS))), columns=RAW_COLUMNS)
    df["Time"] = np.arange(n) * 60.0
    df["Amount"] = rng.gamma(2, 20, n)
    return df


@pytest.mark.parametrize("name", ANOMALY_DETECTORS)
def test_detectors_rank_obvious_outliers_first(name):
    normal, odd = transactions(1500), transactions(20, shift=8, seed=1)
    model = ANOMALY_DETECTORS[name]().fit(make_features(normal), np.zeros(len(normal)))
    assert model.score(make_features(odd)).min() > np.median(model.score(make_features(normal)))


def test_known_fraud_is_kept_out_of_normal():
    df = pd.concat([transactions(500), transactions(50, shift=8, seed=1)])
    y = np.r_[np.zeros(500), np.ones(50)]
    model = ANOMALY_DETECTORS["K-Means distance"]().fit(make_features(df), y)
    assert model.scaler.n_samples_seen_ == 500


def test_split_never_trains_on_the_future():
    train, val, test = split_by_time(transactions(100).sample(frac=1, random_state=0))
    assert train["Time"].max() < val["Time"].min() < val["Time"].max() < test["Time"].min()


def test_load_drops_duplicates(tmp_path):
    df = transactions(10)
    pd.concat([df, df]).to_csv(tmp_path / "t.csv", index=False)
    assert len(load(tmp_path / "t.csv")) == 10


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="Missing columns: V3"):
        make_features(transactions(5).drop(columns="V3"))
    df = transactions(5)
    df.loc[2, "V1"] = np.nan
    with pytest.raises(ValueError, match="1 row"):
        make_features(df)


def test_metrics():
    result = evaluate([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], threshold=0.5)
    assert (result["precision"], result["recall"], result["alerts"]) == (0.5, 0.5, 2)
    assert (np.arange(1000) > alert_threshold(np.arange(1000), 0.01)).sum() == 10


def test_score_sorts_flags_and_explains():
    normal = transactions(1500)
    X = make_features(normal)
    model = ANOMALY_DETECTORS["Isolation Forest"]().fit(X, np.zeros(len(X)))
    bundle = {
        "model": model, "reference_scores": np.sort(model.score(X)), "alert_rate": 0.01,
        "normal_mean": X.mean(), "normal_std": X.std(),
    }
    batch = transactions(50, seed=2)
    batch.loc[7, "V5"] = 40
    batch.loc[7, "V1"] = -40
    out = score(bundle, batch)
    assert out.index[0] == 7 and out.iloc[0]["alert"]
    assert "V5" in out.iloc[0]["oddest_features"]
    assert out["suspicion"].between(0, 100).all()
    assert len(FEATURES) == X.shape[1]


def test_scoring_does_not_load_torch(tmp_path):
    """PyTorch next to scikit-learn can crash the dashboard on a Mac."""
    normal = transactions(500)
    X = make_features(normal)
    model = ANOMALY_DETECTORS["Local Outlier Factor"]().fit(X, np.zeros(len(X)))
    bundle = {
        "model": model, "reference_scores": np.sort(model.score(X)), "alert_rate": 0.01,
        "normal_mean": X.mean(), "normal_std": X.std(),
    }
    joblib.dump(bundle, tmp_path / "model.joblib")
    normal.to_csv(tmp_path / "t.csv", index=False)
    code = (
        "import sys, joblib, pandas as pd\n"
        "from apayarix.pipeline import score\n"
        "score(joblib.load(sys.argv[1]), pd.read_csv(sys.argv[2]))\n"
        "assert 'torch' not in sys.modules"
    )
    args = [sys.executable, "-c", code, tmp_path / "model.joblib", tmp_path / "t.csv"]
    subprocess.run(args, check=True)
