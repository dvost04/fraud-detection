"""Tests for the transaction risk score and the high/medium/low labels."""
import itertools

import pytest
from conftest import CLEAN_TX

from risk_rules import label_risk, score_transaction


def score_with(**changes):
    return score_transaction({**CLEAN_TX, **changes})


# ---------- Labels ----------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),  # medium starts exactly at 30
        (59, "medium"),
        (60, "high"),  # high starts exactly at 60
        (100, "high"),
    ],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# ---------- One rule at a time, including the value just below each cutoff ----------

def test_clean_transaction_scores_zero():
    assert score_with() == 0


@pytest.mark.parametrize(
    "field, value, points",
    [
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("is_international", 1, 15),
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
    ],
)
def test_each_rule_adds_expected_points(field, value, points):
    assert score_with(**{field: value}) == points


def test_rules_add_up():
    # 10 (device 40-69) + 15 (international) + 10 (amount 500-999) + 5 (velocity 3-5)
    # + 10 (logins 2-4) + 5 (one prior chargeback) = 55
    assert score_with(
        device_risk_score=50,
        is_international=1,
        amount_usd=600,
        velocity_24h=4,
        failed_logins_24h=3,
        prior_chargebacks=1,
    ) == 55


# ---------- Safety properties: guard against rules being flipped again ----------

RISK_LEVELS = {
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0, 499.99, 500, 999.99, 1000, 10000],
    "velocity_24h": [0, 2, 3, 5, 6, 50],
    "failed_logins_24h": [0, 1, 2, 4, 5, 50],
    "prior_chargebacks": [0, 1, 2, 10],
}


@pytest.mark.parametrize("field", RISK_LEVELS)
def test_more_of_any_signal_never_lowers_the_score(field):
    """Raising one signal, with everything else held fixed, must never reduce risk."""
    others = {f: RISK_LEVELS[f] for f in RISK_LEVELS if f != field}
    for combo in itertools.product(*others.values()):
        base = dict(zip(others.keys(), combo))
        scores = [score_transaction({**base, field: v}) for v in RISK_LEVELS[field]]
        assert scores == sorted(scores), f"{field} lowered the score with {base}: {scores}"


def test_score_always_between_0_and_100():
    for combo in itertools.product(*RISK_LEVELS.values()):
        score = score_transaction(dict(zip(RISK_LEVELS.keys(), combo)))
        assert 0 <= score <= 100


def test_score_is_capped_at_100():
    assert score_with(
        device_risk_score=99,
        is_international=1,
        amount_usd=5000,
        velocity_24h=20,
        failed_logins_24h=20,
        prior_chargebacks=5,
    ) == 100


# ---------- Realistic business cases ----------

def test_account_takeover_pattern_is_high_risk():
    # Modeled on confirmed fraud transaction 50011.
    tx = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 1,
    }
    assert score_transaction(tx) == 100
    assert label_risk(score_transaction(tx)) == "high"


def test_small_fraud_on_risky_device_is_still_high_risk():
    # Modeled on confirmed fraud 50014: only $49.99, but every other signal is bad.
    tx = {
        "device_risk_score": 72,
        "is_international": 1,
        "amount_usd": 49.99,
        "velocity_24h": 9,
        "failed_logins_24h": 7,
        "prior_chargebacks": 3,
    }
    assert label_risk(score_transaction(tx)) == "high"


def test_large_purchase_alone_is_not_high_risk():
    # A big, clean purchase by a good customer should not be blocked as high risk.
    assert label_risk(score_with(amount_usd=2400)) == "low"
