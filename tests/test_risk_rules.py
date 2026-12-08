from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


BASE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def score_with(**changes):
    return score_transaction({**BASE_TX, **changes})


def test_clean_transaction_scores_zero():
    assert score_with() == 0


def test_high_risk_device_adds_risk():
    assert score_with(device_risk_score=40) == 10
    assert score_with(device_risk_score=70) == 25


def test_international_adds_risk():
    assert score_with(is_international=1) == 15


def test_high_velocity_adds_risk():
    assert score_with(velocity_24h=3) == 5
    assert score_with(velocity_24h=6) == 20


def test_failed_logins_add_risk():
    assert score_with(failed_logins_24h=2) == 10
    assert score_with(failed_logins_24h=5) == 20


def test_prior_chargebacks_add_risk():
    assert score_with(prior_chargebacks=1) == 5
    assert score_with(prior_chargebacks=2) == 20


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


def test_score_is_capped_at_100():
    tx = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 5000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    assert score_transaction(tx) == 100
