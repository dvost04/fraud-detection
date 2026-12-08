"""Tests for the risk summary metrics and the data-quality warnings, on small hand-made tables."""
import pandas as pd
import pytest

from analyze_fraud import LABEL_ORDER, SCORING_COLUMNS, data_quality_warnings, summarize_results

EXPECTED_COLUMNS = [
    "risk_label",
    "transactions",
    "total_amount_usd",
    "avg_amount_usd",
    "chargebacks",
    "fraud_loss_usd",
    "chargeback_rate",
    "share_of_fraud_loss",
]


def make_scored():
    # 1 high, 2 medium, 3 low; amounts chosen so every total is easy to check by hand,
    # and so the low average ($40) differs from its median ($20).
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5, 6],
            "amount_usd": [1000.0, 200.0, 400.0, 10.0, 20.0, 90.0],
            "risk_label": ["high", "medium", "medium", "low", "low", "low"],
        }
    )


def make_chargebacks(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


# ---------- Shape of the report ----------

def test_report_columns_and_label_order():
    summary = summarize_results(make_scored(), make_chargebacks([]))
    assert summary.columns.tolist() == EXPECTED_COLUMNS
    assert summary["risk_label"].tolist() == LABEL_ORDER == ["high", "medium", "low"]


def test_empty_label_still_shown_with_zeros():
    scored = make_scored()
    scored = scored[scored["risk_label"] != "high"]
    summary = summarize_results(scored, make_chargebacks([(4, 10.0)]))

    high = row(summary, "high")
    for column in EXPECTED_COLUMNS[1:]:
        assert high[column] == 0, column


def test_no_transactions_at_all():
    summary = summarize_results(make_scored().iloc[:0], make_chargebacks([]))
    assert summary["risk_label"].tolist() == LABEL_ORDER
    assert (summary[EXPECTED_COLUMNS[1:]] == 0).all().all()


# ---------- Each metric, checked against hand-calculated values ----------

def test_volume_metrics_by_label():
    summary = summarize_results(make_scored(), make_chargebacks([]))

    assert row(summary, "high")[["transactions", "total_amount_usd", "avg_amount_usd"]].tolist() == [1, 1000, 1000]
    assert row(summary, "medium")[["transactions", "total_amount_usd", "avg_amount_usd"]].tolist() == [2, 600, 300]
    assert row(summary, "low")[["transactions", "total_amount_usd", "avg_amount_usd"]].tolist() == [3, 120, 40]


def test_fraud_metrics_by_label():
    # Fraud: the high transaction ($1000) and one medium transaction ($200).
    summary = summarize_results(make_scored(), make_chargebacks([(1, 1000.0), (2, 200.0)]))

    high, medium, low = row(summary, "high"), row(summary, "medium"), row(summary, "low")
    assert high["chargebacks"] == 1 and high["chargeback_rate"] == pytest.approx(1.0)
    assert medium["chargebacks"] == 1 and medium["chargeback_rate"] == pytest.approx(0.5)
    assert low["chargebacks"] == 0 and low["chargeback_rate"] == 0

    assert high["fraud_loss_usd"] == pytest.approx(1000.0)
    assert medium["fraud_loss_usd"] == pytest.approx(200.0)
    assert high["share_of_fraud_loss"] == pytest.approx(1000 / 1200)
    assert medium["share_of_fraud_loss"] == pytest.approx(200 / 1200)


def test_no_fraud_gives_zero_rates_and_shares():
    summary = summarize_results(make_scored(), make_chargebacks([]))
    assert (summary["chargeback_rate"] == 0).all()
    assert (summary["share_of_fraud_loss"] == 0).all()


# ---------- Chargeback record quirks ----------

def test_exact_duplicate_chargeback_counts_once_and_loss_is_not_doubled():
    chargebacks = make_chargebacks([(4, 10.0), (4, 10.0)])
    low = row(summarize_results(make_scored(), chargebacks), "low")
    assert low["chargebacks"] == 1
    assert low["fraud_loss_usd"] == pytest.approx(10.0)


def test_partial_chargebacks_count_once_and_losses_add_up():
    chargebacks = make_chargebacks([(3, 150.0), (3, 250.0)])
    medium = row(summarize_results(make_scored(), chargebacks), "medium")
    assert medium["chargebacks"] == 1
    assert medium["fraud_loss_usd"] == pytest.approx(400.0)


def test_chargeback_for_unknown_transaction_is_excluded():
    summary = summarize_results(make_scored(), make_chargebacks([(1, 1000.0), (999, 5000.0)]))
    assert summary["chargebacks"].sum() == 1
    assert summary["fraud_loss_usd"].sum() == pytest.approx(1000.0)


def test_extra_chargeback_columns_do_not_break_dedup():
    chargebacks = pd.DataFrame(
        {
            "transaction_id": [4, 4],
            "chargeback_date": ["2026-03-15", "2026-03-15"],
            "chargeback_reason": ["fraud_claim", "fraud_claim"],
            "loss_amount_usd": [10.0, 10.0],
        }
    )
    assert row(summarize_results(make_scored(), chargebacks), "low")["fraud_loss_usd"] == pytest.approx(10.0)


# ---------- Reconciliation: the report must add up to its inputs ----------

def test_summary_reconciles_to_inputs():
    scored = make_scored()
    chargebacks = make_chargebacks([(1, 1000.0), (3, 400.0), (6, 30.0)])
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)
    assert (summary["chargebacks"] <= summary["transactions"]).all()


def test_inputs_are_not_modified():
    scored, chargebacks = make_scored(), make_chargebacks([(1, 1000.0)])
    before_scored, before_cb = scored.copy(), chargebacks.copy()
    summarize_results(scored, chargebacks)
    pd.testing.assert_frame_equal(scored, before_scored)
    pd.testing.assert_frame_equal(chargebacks, before_cb)


# ---------- Data-quality warnings ----------

def make_transactions(**overrides):
    data = {
        "transaction_id": [1, 2],
        "account_id": [10, 10],
        "amount_usd": [100.0, 50.0],
        "device_risk_score": [10, 20],
        "is_international": [0, 0],
        "velocity_24h": [1, 1],
        "failed_logins_24h": [0, 0],
    }
    data.update(overrides)
    return pd.DataFrame(data)


ACCOUNTS = pd.DataFrame({"account_id": [10]})


def test_no_warnings_for_clean_data():
    assert data_quality_warnings(make_transactions(), ACCOUNTS, make_chargebacks([(1, 100.0)])) == []


def test_warns_on_chargeback_with_no_transaction():
    warnings = data_quality_warnings(make_transactions(), ACCOUNTS, make_chargebacks([(777, 5000.0)]))
    assert len(warnings) == 1
    assert "did not match any transaction" in warnings[0]
    assert "$5,000.00" in warnings[0] and "777" in warnings[0]


def test_warns_on_transaction_with_no_account():
    warnings = data_quality_warnings(make_transactions(account_id=[10, 99]), ACCOUNTS, make_chargebacks([]))
    assert len(warnings) == 1
    assert "no matching account" in warnings[0] and "[2]" in warnings[0]


def test_warns_on_duplicate_transaction_ids():
    warnings = data_quality_warnings(make_transactions(transaction_id=[1, 1]), ACCOUNTS, make_chargebacks([]))
    assert len(warnings) == 1
    assert "more than once" in warnings[0] and "[1]" in warnings[0]


def test_warns_when_loss_exceeds_transaction_amount():
    warnings = data_quality_warnings(make_transactions(), ACCOUNTS, make_chargebacks([(2, 80.0)]))
    assert len(warnings) == 1
    assert "above the transaction amount" in warnings[0] and "[2]" in warnings[0]


def test_loss_equal_to_amount_is_not_a_warning():
    assert data_quality_warnings(make_transactions(), ACCOUNTS, make_chargebacks([(2, 50.0)])) == []


@pytest.mark.parametrize("column", SCORING_COLUMNS)
def test_warns_on_blank_risk_field(column):
    transactions = make_transactions()
    transactions[column] = transactions[column].astype(float)
    transactions.loc[1, column] = None
    warnings = data_quality_warnings(transactions, ACCOUNTS, make_chargebacks([]))
    assert len(warnings) == 1
    assert "blank risk fields" in warnings[0] and "[2]" in warnings[0]


@pytest.mark.parametrize("loss", [0.0, -45.2, None])
def test_warns_on_zero_negative_or_blank_loss(loss):
    warnings = data_quality_warnings(make_transactions(), ACCOUNTS, make_chargebacks([(1, loss)]))
    assert len(warnings) == 1
    assert "zero, negative or blank loss" in warnings[0] and "[1]" in warnings[0]
