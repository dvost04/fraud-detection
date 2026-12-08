from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LABEL_ORDER = ["high", "medium", "low"]
SCORING_COLUMNS = ["device_risk_score", "is_international", "amount_usd", "velocity_24h", "failed_logins_24h"]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    # One row per charged-back transaction, so a transaction with several
    # chargeback records is counted once. Exact duplicate records (the same
    # chargeback entered twice) are dropped first so their loss is not doubled;
    # distinct records for one transaction (e.g. partial losses) are added together.
    losses = chargebacks.drop_duplicates().groupby("transaction_id", as_index=False).agg(
        loss_amount_usd=("loss_amount_usd", "sum")
    )

    df = scored.merge(losses, on="transaction_id", how="left")
    df["is_chargeback"] = df["loss_amount_usd"].notna().astype(int)
    df["loss_amount_usd"] = df["loss_amount_usd"].astype(float).fillna(0)

    summary = (
        df.groupby("risk_label", observed=True)
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("loss_amount_usd", "sum"),
        )
        # Always show every label, highest risk first, even if it is empty.
        .reindex(LABEL_ORDER, fill_value=0)
        .rename_axis("risk_label")
        .reset_index()
    )

    summary["chargeback_rate"] = (summary["chargebacks"] / summary["transactions"]).fillna(0)
    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_loss if total_loss else 0.0
    return summary


def data_quality_warnings(
    transactions: pd.DataFrame, accounts: pd.DataFrame, chargebacks: pd.DataFrame
) -> list[str]:
    """Plain-language warnings about input rows that the report cannot use correctly."""
    warnings = []

    unmatched = chargebacks[~chargebacks["transaction_id"].isin(transactions["transaction_id"])]
    if not unmatched.empty:
        warnings.append(
            f"{len(unmatched)} chargeback(s) did not match any transaction "
            f"(${unmatched['loss_amount_usd'].sum():,.2f} of losses not in the summary): "
            f"{sorted(unmatched['transaction_id'].tolist())}"
        )

    no_account = transactions[~transactions["account_id"].isin(accounts["account_id"])]
    if not no_account.empty:
        warnings.append(
            f"{len(no_account)} transaction(s) have no matching account, so account history "
            f"(e.g. prior chargebacks) was not scored: {sorted(no_account['transaction_id'].tolist())}"
        )

    # A blank value fails every rule check, so it silently scores as "no risk".
    blank = transactions[transactions[SCORING_COLUMNS].isna().any(axis=1)]
    if not blank.empty:
        warnings.append(
            f"{len(blank)} transaction(s) have blank risk fields, which score as no risk: "
            f"{sorted(blank['transaction_id'].tolist())}"
        )

    not_positive = chargebacks[~(chargebacks["loss_amount_usd"] > 0)]
    if not not_positive.empty:
        warnings.append(
            f"{len(not_positive)} chargeback(s) have a zero, negative or blank loss but are still "
            f"counted as fraud: {sorted(not_positive['transaction_id'].tolist())}"
        )

    dup_tx = transactions.loc[transactions["transaction_id"].duplicated(), "transaction_id"]
    if not dup_tx.empty:
        warnings.append(
            f"{dup_tx.nunique()} transaction_id value(s) appear more than once and are counted "
            f"more than once: {sorted(dup_tx.unique().tolist())}"
        )

    cb_losses = chargebacks.drop_duplicates().groupby("transaction_id")["loss_amount_usd"].sum()
    amounts = transactions.drop_duplicates("transaction_id").set_index("transaction_id")["amount_usd"]
    over = cb_losses[cb_losses > amounts.reindex(cb_losses.index)]
    if not over.empty:
        warnings.append(
            f"{len(over)} transaction(s) have recorded losses above the transaction amount: "
            f"{sorted(over.index.tolist())}"
        )

    return warnings


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    for warning in data_quality_warnings(transactions, accounts, chargebacks):
        print(f"WARNING: {warning}")

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))


if __name__ == "__main__":
    main()
