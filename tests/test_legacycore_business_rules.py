"""Exercises LegacyCore's business-rule surface directly over HTTP (via
Starlette's TestClient), independent of the discovery/replay machinery. These
are the runtime conditions Section 1 of the brief calls out by name; this file
proves the *target application* actually produces them before we ever ask the
replay executor to detect them (test_replay_integration.py does that part,
against a real browser).
"""

from __future__ import annotations

import pandas as pd
import pytest
from starlette.testclient import TestClient

from bankbrain.legacycore.app import create_app
from bankbrain.legacycore.data import CSV_PATH


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV_PATH)


@pytest.fixture()
def client():
    return TestClient(create_app())


def login(client: TestClient, username="teller1", password="demo", tenant=""):
    r = client.post(f"{tenant}/login.asp", data={"txtUser": username, "txtPass": password})
    assert r.status_code in (200, 303)
    return client


def test_login_rejects_bad_credentials(client):
    r = client.post("/login.asp", data={"txtUser": "teller1", "txtPass": "wrong"})
    assert "Invalid teller ID or password" in r.text


def test_unknown_customer_is_not_found_business_outcome(client):
    login(client)
    r = client.get("/cust/search.asp", params={"txtCustNo": "1"})
    assert "No customer record found" in r.text


def test_known_customer_search_succeeds(client):
    login(client)
    r = client.get("/cust/search.asp", params={"txtCustNo": "15634602"})
    assert "Hargrave" in r.text


def test_product_limit_is_ineligible_business_outcome(client, df):
    login(client)
    row = df[(df.NumOfProducts == 4) & (df.IsActiveMember == 1) & (df.Balance > 0)].iloc[0]
    r = client.get("/cust/retain.asp", params={"id": int(row.CustomerId)})
    assert "Ineligible: product limit reached" in r.text


def test_inactive_member_blocks_retention_and_flags_detail(client, df):
    login(client)
    row = df[df.IsActiveMember == 0].iloc[0]
    cid = int(row.CustomerId)
    detail = client.get("/cust/detail.asp", params={"id": cid})
    assert "ACCOUNT INACTIVE" in detail.text
    retain = client.get("/cust/retain.asp", params={"id": cid})
    assert "reactivate before servicing" in retain.text


def test_zero_balance_is_not_applicable(client, df):
    login(client)
    row = df[df.Balance == 0].iloc[0]
    r = client.get("/cust/retain.asp", params={"id": int(row.CustomerId)})
    assert "Not applicable: zero balance" in r.text


def test_fr_teller_denied_on_germany_customer(client, df):
    login(client, username="tellerfr")
    row = df[df.Geography == "Germany"].iloc[0]
    r = client.get("/cust/detail.asp", params={"id": int(row.CustomerId)})
    assert "Access denied: region not authorized" in r.text


def test_us_teller_allowed_on_germany_customer(client, df):
    login(client, username="teller1")
    row = df[df.Geography == "Germany"].iloc[0]
    r = client.get("/cust/detail.asp", params={"id": int(row.CustomerId)})
    assert "Access denied" not in r.text


def test_retention_offer_produces_confirmation_id(client, df):
    login(client)
    row = df[(df.NumOfProducts < 4) & (df.IsActiveMember == 1) & (df.Balance > 0)].iloc[0]
    r = client.post(
        "/cust/retain.asp",
        params={"id": int(row.CustomerId)},
        data={"selOffer": "Loyalty Discount", "txtNote": "test", "txtCallback": "09/01/2026"},
        follow_redirects=True,
    )
    assert "Confirmation ID" in r.text


def test_chaos_interstitial_and_ack_bypass(client):
    login(client)
    r = client.get("/cust/search.asp", params={"chaos": "interstitial"})
    assert "System Maintenance Notice" in r.text
    r2 = client.get("/cust/search.asp", params={"chaos": "interstitial", "chaos_ack": "1"})
    assert "System Maintenance Notice" not in r2.text


def test_chaos_error_is_http_500(client):
    login(client)
    r = client.get("/cust/search.asp", params={"chaos": "error"})
    assert r.status_code == 500
    assert "Application Error" in r.text


def test_chaos_locked_clears_after_one_retry(client, df):
    login(client)
    cid = int(df.iloc[0].CustomerId)
    r1 = client.get("/cust/detail.asp", params={"id": cid, "chaos": "locked"})
    assert "Record locked" in r1.text
    r2 = client.get("/cust/detail.asp", params={"id": cid, "chaos": "locked"})
    assert "Record locked" not in r2.text


def test_chaos_expire_shows_session_expired(client):
    login(client)
    r = client.get("/cust/search.asp", params={"chaos": "expire"})
    assert "SESSION EXPIRED" in r.text


def test_tenant_b_relabels_fields_and_requires_extra_field(client, df):
    login_page = client.get("/t/bank-b/login.asp")
    assert "Meridian Trust Credit Union" in login_page.text  # tenant branding, not bank-a's

    login(client, tenant="/t/bank-b")
    r = client.get("/t/bank-b/cust/search.asp")
    assert "Member #" in r.text  # relabeled from "Customer No." (see config.TENANTS)
    assert 'alt="Find"' in r.text  # relabeled from "Search"

    row = df[(df.NumOfProducts < 4) & (df.IsActiveMember == 1) & (df.Balance > 0)].iloc[1]
    missing = client.post(
        "/t/bank-b/cust/retain.asp",
        params={"id": int(row.CustomerId)},
        data={"selOffer": "Loyalty Discount", "txtNote": "x", "txtCallback": "09/01/2026"},
    )
    assert "Supervisor Initials is required" in missing.text

    ok = client.post(
        "/t/bank-b/cust/retain.asp",
        params={"id": int(row.CustomerId)},
        data={
            "selOffer": "Loyalty Discount",
            "txtNote": "x",
            "txtCallback": "09/01/2026",
            "txtSupervisor": "AB",
        },
        follow_redirects=True,
    )
    assert "Confirmation ID" in ok.text
