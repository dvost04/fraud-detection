"""Checks on the real data files and the full report.

The expected numbers below were worked out from data/*.csv. If the data or the
scoring rules change on purpose, update them; if they change by accident, these
tests catch it.
"""
import pandas as pd
import pytest

import analyze_fraud
from analyze_fraud import data_quality_warnings, score_transactions, summarize_results


# ---------- Data contract: the input files are what the code assumes ----------

def test_input_files_have_required_columns(real_inputs):
    accounts, transactions, chargebacks = real_inputs
    assert {"account_id", "prior_chargebacks"} <= set(accounts.columns)
    assert {
        "transaction_id", "account_id", "amount_usd", "device_risk_score", "is_international",
        "velocity_24h", "failed_logins_24h",
    } <= set(transactions.columns)
    assert {"transaction_id", "loss_amount_usd"} <= set(chargebacks.columns)


def test_ids_are_unique(real_inputs):
    accounts, transactions, chargebacks = real_inputs
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique
    assert chargebacks["transaction_id"].is_unique


def test_values_are_in_valid_ranges(real_inputs):
    _, transactions, chargebacks = real_inputs
    assert (transactions["amount_usd"] > 0).all()
    assert transactions["device_risk_score"].between(0, 100).all()
    assert transactions["is_international"].isin([0, 1]).all()
    assert (transactions[["velocity_24h", "failed_logins_24h"]] >= 0).all().all()
    assert (chargebacks["loss_amount_usd"] > 0).all()


def test_real_data_has_no_quality_warnings(real_inputs):
    accounts, transactions, chargebacks = real_inputs
    assert data_quality_warnings(transactions, accounts, chargebacks) == []


def test_chargeback_flag_agrees_with_chargebacks_file(real_inputs):
    _, transactions, chargebacks = real_inputs
    in_file = transactions["transaction_id"].isin(chargebacks["transaction_id"]).astype(int)
    assert (in_file == transactions["chargeback_within_60d"]).all()


# ---------- Scoring on the real data ----------

@pytest.fixture
def scored(real_inputs):
    accounts, transactions, _ = real_inputs
    return score_transactions(transactions, accounts)


def test_every_transaction_scored_once(real_inputs, scored):
    _, transactions, _ = real_inputs
    assert len(scored) == len(transactions)
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"high", "medium", "low"}


def test_scoring_does_not_use_the_fraud_outcome(real_inputs):
    """The answer column must not influence the score (that would fake good results)."""
    accounts, transactions, _ = real_inputs
    flipped = transactions.assign(chargeback_within_60d=1 - transactions["chargeback_within_60d"])
    pd.testing.assert_series_equal(
        score_transactions(transactions, accounts)["risk_score"],
        score_transactions(flipped, accounts)["risk_score"],
    )


# Worked out by hand from the rules in risk_rules.py and the rows in data/*.csv.
EXPECTED_SCORES = {
    50001: 0, 50002: 25, 50003: 100, 50004: 20, 50005: 35,
    50006: 100, 50007: 5, 50008: 50, 50009: 20, 50010: 25,
    50011: 100, 50012: 0, 50013: 80, 50014: 100, 50015: 80,
    50016: 5, 50017: 30, 50018: 35, 50019: 85, 50020: 0,
}


def test_every_transaction_has_expected_score(scored):
    actual = dict(zip(scored["transaction_id"], scored["risk_score"]))
    assert actual == EXPECTED_SCORES


def test_confirmed_fraud_is_never_labeled_low(real_inputs, scored):
    _, _, chargebacks = real_inputs
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert len(fraud) == 8
    assert (fraud["risk_label"] != "low").all()


def test_no_legitimate_transaction_is_labeled_high(real_inputs, scored):
    _, _, chargebacks = real_inputs
    legit = scored[~scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert (legit["risk_label"] != "high").all()


# ---------- The business summary on the real data ----------

def test_risk_summary_matches_expected_values(real_inputs, scored):
    _, _, chargebacks = real_inputs
    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    expected = pd.DataFrame(
        {
            "transactions": [7, 4, 9],
            "chargebacks": [7, 1, 0],
            "fraud_loss_usd": [4234.98, 620.00, 0.00],
        },
        index=pd.Index(["high", "medium", "low"], name="risk_label"),
    )
    pd.testing.assert_frame_equal(
        summary[expected.columns], expected, check_dtype=False, check_exact=False, atol=0.005
    )
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_main_prints_report(capsys):
    analyze_fraud.main()
    output = capsys.readouterr().out
    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
    assert "fraud_loss_usd" in output
    assert "WARNING" not in output
