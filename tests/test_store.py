import numpy as np
import pandas as pd
import pytest

from apayarix import store
from apayarix.data import RAW_COLUMNS


def transactions(seed):
    return pd.DataFrame(np.random.default_rng(seed).random((5, len(RAW_COLUMNS))), columns=RAW_COLUMNS)


def test_decisions_are_kept_replaced_and_separate():
    assert store.load_decisions("a") == {}
    store.save_decision("a", "TXN-000001", "Under review", "first look")
    store.save_decision("a", "TXN-000001", "Cleared", "it's fine")
    store.save_decision("b", "TXN-000001", "Confirmed fraud")
    assert store.load_decisions("a")["TXN-000001"]["status"] == "Cleared"
    assert store.load_decisions("a")["TXN-000001"]["note"] == "it's fine"
    assert store.load_decisions("b")["TXN-000001"]["status"] == "Confirmed fraud"


def test_unknown_status_is_rejected():
    with pytest.raises(ValueError, match="Status must be one of"):
        store.save_decision("a", "TXN-000001", "Maybe")


def test_fingerprint_follows_the_contents(tmp_path):
    one, two = transactions(1), transactions(2)
    assert store.fingerprint(one) != store.fingerprint(two)
    one.to_csv(tmp_path / "renamed.csv", index=False)
    assert store.fingerprint(pd.read_csv(tmp_path / "renamed.csv", float_precision="round_trip")) == store.fingerprint(one)
    assert store.fingerprint(one.assign(extra="x")) == store.fingerprint(one)
