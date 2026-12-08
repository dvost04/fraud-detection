import pandas as pd
import pytest

from analyze_fraud import data_quality_warnings, summarize_results


def make_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "amount_usd": [100.0, 200.0, 300.0, 400.0],
            "risk_label": ["low", "low", "medium", "medium"],
        }
    )


def make_chargebacks(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_duplicate_chargeback_records_count_once():
    chargebacks = make_chargebacks([(1, 60.0), (1, 40.0), (3, 300.0)])
    summary = summarize_results(make_scored(), chargebacks)

    low = row(summary, "low")
    assert low["transactions"] == 2
    assert low["chargebacks"] == 1
    assert low["chargeback_rate"] == pytest.approx(0.5)
    assert low["fraud_loss_usd"] == pytest.approx(100.0)


def test_fraud_loss_dollars_by_label():
    chargebacks = make_chargebacks([(2, 150.0), (3, 300.0), (4, 400.0)])
    summary = summarize_results(make_scored(), chargebacks)

    assert row(summary, "low")["fraud_loss_usd"] == pytest.approx(150.0)
    assert row(summary, "medium")["fraud_loss_usd"] == pytest.approx(700.0)
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)


def test_every_label_shown_in_risk_order_even_when_empty():
    chargebacks = make_chargebacks([(1, 100.0)])
    summary = summarize_results(make_scored(), chargebacks)

    assert summary["risk_label"].tolist() == ["high", "medium", "low"]
    high = row(summary, "high")
    assert high["transactions"] == 0
    assert high["chargebacks"] == 0
    assert high["fraud_loss_usd"] == 0
    assert high["chargeback_rate"] == 0


def test_no_chargebacks_gives_zero_shares():
    summary = summarize_results(make_scored(), make_chargebacks([]))

    assert summary["chargebacks"].sum() == 0
    assert (summary["share_of_fraud_loss"] == 0).all()


def test_warnings_for_unmatched_chargebacks_and_missing_accounts():
    transactions = pd.DataFrame({"transaction_id": [1, 2], "account_id": [10, 99]})
    accounts = pd.DataFrame({"account_id": [10]})
    chargebacks = make_chargebacks([(1, 50.0), (777, 5000.0)])

    warnings = data_quality_warnings(transactions, accounts, chargebacks)

    assert len(warnings) == 2
    assert "$5,000.00" in warnings[0] and "777" in warnings[0]
    assert "[2]" in warnings[1]


def test_no_warnings_for_clean_data():
    transactions = pd.DataFrame({"transaction_id": [1], "account_id": [10]})
    accounts = pd.DataFrame({"account_id": [10]})
    chargebacks = make_chargebacks([(1, 50.0)])

    assert data_quality_warnings(transactions, accounts, chargebacks) == []
