"""Example application payloads (BAF schema), shared by the smoke test, the API
tests and the README. Values come from two real month-2 rows of BAF Base
(one legitimate, one fraudulent), rounded. No dependencies on purpose: the
post-deploy smoke test imports this without the ML stack."""

SAMPLE = {
    "application_id": "SMOKE-TEST-1",
    "income": 0.2, "name_email_similarity": 0.919, "prev_address_months_count": -1,
    "current_address_months_count": 30, "customer_age": 40, "days_since_request": 0.009,
    "intended_balcon_amount": 33.2, "payment_type": "AA", "zip_count_4w": 2816, "velocity_6h": 9664.2,
    "velocity_24h": 4455.6, "velocity_4w": 5582.4, "bank_branch_count_8w": 34,
    "date_of_birth_distinct_emails_4w": 12, "employment_status": "CA", "credit_risk_score": 64,
    "email_is_free": 1, "housing_status": "BB", "phone_home_valid": 0, "phone_mobile_valid": 1,
    "bank_months_count": 31, "has_other_cards": 0, "proposed_credit_limit": 200.0, "foreign_request": 0,
    "source": "INTERNET", "session_length_in_minutes": 4.67, "device_os": "other", "keep_alive_session": 1,
    "device_distinct_emails_8w": 1,
}

RISKY = {
    "application_id": "SMOKE-TEST-2",
    "income": 0.9, "name_email_similarity": 0.398, "prev_address_months_count": -1,
    "current_address_months_count": 57, "customer_age": 20, "days_since_request": 0.030,
    "intended_balcon_amount": -0.89, "payment_type": "AB", "zip_count_4w": 1855, "velocity_6h": 4908.4,
    "velocity_24h": 7639.0, "velocity_4w": 5587.8, "bank_branch_count_8w": 1,
    "date_of_birth_distinct_emails_4w": 24, "employment_status": "CA", "credit_risk_score": 158,
    "email_is_free": 0, "housing_status": "BA", "phone_home_valid": 0, "phone_mobile_valid": 1,
    "bank_months_count": 15, "has_other_cards": 0, "proposed_credit_limit": 2000.0, "foreign_request": 0,
    "source": "INTERNET", "session_length_in_minutes": 1.51, "device_os": "windows", "keep_alive_session": 1,
    "device_distinct_emails_8w": 1,
}
