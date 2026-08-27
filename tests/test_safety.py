from bankbrain.capability.schema import ActionType, RiskLevel
from bankbrain.safety.policy import AllowlistPolicy
from bankbrain.safety.redact import (
    redact_balance,
    redact_customer_dict,
    redact_free_text,
    redact_surname,
)
from bankbrain.safety.risk import classify_step


def _policy():
    return AllowlistPolicy.load()


def test_allowed_domain_and_route():
    p = _policy()
    assert p.check_domain("http://127.0.0.1:8000/cust/search.asp")
    assert not p.check_domain("http://evil.example.com/cust/search.asp")
    assert p.check_route("legacycore", "http://127.0.0.1:8000/cust/search.asp")
    assert not p.check_route("legacycore", "http://127.0.0.1:8000/admin/wipe.asp")


def test_route_check_strips_tenant_prefix():
    p = _policy()
    assert p.check_route("legacycore", "http://127.0.0.1:8000/t/bank-b/cust/search.asp")
    assert not p.check_route("legacycore", "http://127.0.0.1:8000/t/bank-b/admin/wipe.asp")


def test_action_allowlist():
    p = _policy()
    assert p.check_action("click")
    assert not p.check_action("execute_shell")


def test_risky_route_and_text_detection():
    p = _policy()
    assert p.is_risky_route("http://127.0.0.1:8000/cust/close.asp?id=1")
    assert not p.is_risky_route("http://127.0.0.1:8000/cust/search.asp")
    assert p.is_risky_text("Close Account")
    assert not p.is_risky_text("Search")


def test_classify_step_navigate_and_read_always_safe():
    p = _policy()
    assert classify_step(ActionType.navigate, "Close Account", "http://x/cust/close.asp", p) == RiskLevel.safe
    assert classify_step(ActionType.read, None, "http://x/cust/close.asp", p) == RiskLevel.safe


def test_classify_step_click_on_risky_route_is_risky():
    p = _policy()
    assert classify_step(ActionType.click, "Flag Dormant", "http://x/cust/dormant.asp", p) == RiskLevel.risky


def test_classify_step_click_with_risky_text_off_risky_route_is_still_risky():
    p = _policy()
    assert classify_step(ActionType.click, "Delete", "http://x/cust/search.asp", p) == RiskLevel.risky


def test_classify_step_ordinary_click_is_safe():
    p = _policy()
    assert classify_step(ActionType.click, "Search", "http://x/cust/search.asp", p) == RiskLevel.safe


def test_redact_surname():
    assert redact_surname("Hargrave") == "H*******"
    assert redact_surname("Wu") == "W***"


def test_redact_balance_rounds():
    assert redact_balance(83807.86) == 84000.0
    assert redact_balance(0) == 0.0


def test_redact_free_text_masks_secrets_and_ids():
    text = "login with password=hunter2 for customer 15634602"
    out = redact_free_text(text)
    assert "hunter2" not in out
    assert "15634602" not in out
    assert "password=<redacted>" in out
    assert "<id-redacted>" in out


def test_redact_customer_dict_masks_surname_and_balance():
    d = redact_customer_dict({"CustomerId": 15634602, "Surname": "Hargrave", "Balance": 83807.86})
    assert d["Surname"] == "H*******"
    assert d["Balance"] == 84000.0
    assert d["CustomerId"] == 15634602  # not PII, left intact
