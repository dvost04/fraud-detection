from pathlib import Path

import pandas as pd
import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# A transaction with no risk signals at all; tests change one field at a time.
CLEAN_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


@pytest.fixture
def real_inputs():
    """The project's real CSV files: (accounts, transactions, chargebacks)."""
    return (
        pd.read_csv(DATA_DIR / "accounts.csv"),
        pd.read_csv(DATA_DIR / "transactions.csv"),
        pd.read_csv(DATA_DIR / "chargebacks.csv"),
    )
