"""Tests for joining transactions to accounts and the derived feature columns."""
import pandas as pd
import pytest

from features import build_model_frame


def make_transactions(**overrides):
    data = {
        "transaction_id": [1, 2, 3],
        "account_id": [10, 10, 20],
        "amount_usd": [999.99, 1000.0, 50.0],
        "failed_logins_24h": [0, 2, 3],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def make_accounts():
    return pd.DataFrame({"account_id": [10, 20], "prior_chargebacks": [0, 2]})


def test_keeps_one_row_per_transaction():
    df = build_model_frame(make_transactions(), make_accounts())
    assert len(df) == 3
    assert df["transaction_id"].tolist() == [1, 2, 3]


def test_attaches_account_history():
    df = build_model_frame(make_transactions(), make_accounts())
    assert df["prior_chargebacks"].tolist() == [0, 0, 2]


def test_duplicate_accounts_are_rejected():
    # A repeated account would silently copy its transactions and inflate every metric.
    accounts = pd.concat([make_accounts(), make_accounts().iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate account_id"):
        build_model_frame(make_transactions(), accounts)


def test_missing_account_keeps_transaction_with_blank_history():
    transactions = make_transactions(account_id=[10, 10, 99])
    df = build_model_frame(transactions, make_accounts())
    assert len(df) == 3
    assert pd.isna(df.loc[2, "prior_chargebacks"])


def test_is_large_amount_starts_at_1000():
    df = build_model_frame(make_transactions(), make_accounts())
    assert df["is_large_amount"].tolist() == [0, 1, 0]


def test_login_pressure_buckets():
    transactions = make_transactions(
        transaction_id=[1, 2, 3, 4, 5],
        account_id=[10] * 5,
        amount_usd=[1.0] * 5,
        failed_logins_24h=[0, 1, 2, 3, 100],
    )
    df = build_model_frame(transactions, make_accounts())
    assert df["login_pressure"].astype(str).tolist() == ["none", "low", "low", "high", "high"]


def test_inputs_are_not_modified():
    transactions, accounts = make_transactions(), make_accounts()
    before_tx, before_acc = transactions.copy(), accounts.copy()
    build_model_frame(transactions, accounts)
    pd.testing.assert_frame_equal(transactions, before_tx)
    pd.testing.assert_frame_equal(accounts, before_acc)
