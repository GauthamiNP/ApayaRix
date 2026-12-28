"""Download, clean, split and prepare the credit card transactions."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Google's TensorFlow tutorials host this copy of the Kaggle "Credit Card Fraud Detection" data.
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

RAW_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
FEATURES = [*[f"V{i}" for i in range(1, 29)], "log_amount", "hour_sin", "hour_cos"]
LABEL = "Class"


def download(path):
    """Fetch the dataset (about 150 MB) unless a copy is already there."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, partial)
    with open(partial, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        partial.unlink()
        raise RuntimeError("The downloaded file does not match the expected checksum.")
    partial.rename(path)
    return path


def load(path):
    """Read the CSV and drop exact duplicates, which could sit in both train and test."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def make_features(df):
    """Turn raw columns into model inputs. Uses only the row itself, so nothing can leak."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    raw = df[RAW_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(raw.to_numpy(dtype=float)).all(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} row(s) have missing or non-numeric values.")
    if (raw["Amount"] < 0).any():
        raise ValueError("Amount must not be negative.")

    X = raw.drop(columns=["Time", "Amount"]).copy()
    X["log_amount"] = np.log1p(raw["Amount"])
    # Raw Time only counts up, so later data would always look new. Hour of day repeats.
    angle = 2 * np.pi * (raw["Time"] % 86400) / 86400
    X["hour_sin"] = np.sin(angle)
    X["hour_cos"] = np.cos(angle)
    return X[FEATURES]


def split_by_time(df, train=0.6, val=0.2):
    """Oldest rows train, the next tune, the newest test: the way a bank would use it."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    a, b = int(len(df) * train), int(len(df) * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
