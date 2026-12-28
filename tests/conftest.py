import pytest


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Tests must never touch real decisions."""
    monkeypatch.setenv("APAYARIX_DB", str(tmp_path / "decisions.db"))
