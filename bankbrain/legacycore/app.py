"""LegacyCore: the hostile target application.

This is deliberately NOT a nice app. It's a server-rendered, frameset-based,
table-laid-out core banking stand-in with no test ids, cryptic field names, and
inline styling straight out of 2004 -- the "long tail of legacy applications
that have no API at all" the brief's Section 1 describes. Every route here
maps directly onto one of the runtime conditions Section 1 and 3.3 name:
validation errors, "record not found," permission denials, unexpected
confirmation dialogs, session/timeout expiry, transient slowness, app errors,
and (LegacyCore-specific) a record locked by another teller.

Routing/tenancy: every view function takes `tenant_id: str = "bank-a"`. The
same APIRouter is mounted twice in `create_app()` -- once bare (bank-a, the
"canonical" vendor instance) and once under `/t/{tenant_id}` -- so a single
set of handlers serves both tenants; only branding/labels differ
(config.TENANTS). See REPORT.md Section 4 for why this, not a second app, is
the multi-tenant reuse story.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from bankbrain.config import tenant_config, turl
from bankbrain.legacycore import auth, chaos
from bankbrain.legacycore.data import OFFER_TYPES, get_data

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter()


def _ctx(request: Request, tenant_id: str, **extra) -> dict:
    return {"request": request, "tenant": tenant_config(tenant_id), "tid": tenant_id, "turl": turl, **extra}


def _session_or_response(request: Request, tenant_id: str):
    """Returns (session, None) if a valid session exists, or (None, response)
    with the response to send instead (either a redirect to login for a
    fresh/never-logged-in visitor, or a rendered 'Session Expired' page for a
    visitor whose cookie just aged out mid-flow -- these are different UX and
    different replay conditions, so they must not be conflated)."""
    kind = chaos.resolve_kind(request.query_params.get("chaos"))
    raw = request.cookies.get(auth.SESSION_COOKIE)
    if kind == "expire" and chaos.consume_expire():
        return None, HTMLResponse(
            templates.get_template("session_expired.html").render(_ctx(request, tenant_id))
        )
    session = auth.read_session(raw)
    if session is None:
        if raw:
            return None, HTMLResponse(
                templates.get_template("session_expired.html").render(_ctx(request, tenant_id))
            )
        return None, RedirectResponse(url=turl(tenant_id, "/login.asp"))
    return session, None


def _chaos_gate(request: Request, tenant_id: str) -> HTMLResponse | None:
    """Applies request-level chaos (interstitial / slow / app error) common to
    every GET screen, ahead of that screen's own content. Returns a response
    to short-circuit with, or None to proceed normally."""
    kind = chaos.resolve_kind(request.query_params.get("chaos"))
    if kind is None:
        return None
    if kind == "slow":
        chaos.slow_load(4.0 if request.query_params.get("chaos") else None)
        return None
    if kind == "interstitial" and "chaos_ack" not in request.query_params:
        params = dict(request.query_params)
        params["chaos_ack"] = "1"
        ack_url = f"{request.url.path}?{'&'.join(f'{k}={v}' for k, v in params.items())}"
        return HTMLResponse(templates.get_template("interstitial.html").render(_ctx(request, tenant_id, ack_url=ack_url)))
    if kind == "error":
        return HTMLResponse(
            templates.get_template("error_500.html").render(_ctx(request, tenant_id)), status_code=500
        )
    return None


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #


@router.get("/login.asp", response_class=HTMLResponse)
def login_form(request: Request, tenant_id: str = "bank-a"):
    return templates.TemplateResponse(request, "login.html", _ctx(request, tenant_id, error=None))


@router.post("/login.asp", response_class=HTMLResponse)
def login_submit(request: Request, tenant_id: str = "bank-a", txtUser: str = Form(...), txtPass: str = Form(...)):
    teller = auth.authenticate(txtUser, txtPass)
    if not teller:
        return templates.TemplateResponse(request, 
            "login.html", _ctx(request, tenant_id, error="Invalid teller ID or password.")
        )
    cookie = auth.create_session_cookie(txtUser, teller["role"], tenant_id)
    resp = RedirectResponse(url=turl(tenant_id, "/main.asp"), status_code=303)
    resp.set_cookie(auth.SESSION_COOKIE, cookie, httponly=True, max_age=auth.SESSION_TIMEOUT_SECONDS)
    return resp


@router.get("/logout.asp")
def logout(tenant_id: str = "bank-a"):
    resp = RedirectResponse(url=turl(tenant_id, "/login.asp"))
    resp.delete_cookie(auth.SESSION_COOKIE)
    return resp


# --------------------------------------------------------------------------- #
# Frameset shell
# --------------------------------------------------------------------------- #


@router.get("/main.asp", response_class=HTMLResponse)
def main_frameset(request: Request, tenant_id: str = "bank-a"):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    return templates.TemplateResponse(request, "main_frameset.html", _ctx(request, tenant_id))


@router.get("/nav.asp", response_class=HTMLResponse)
def nav_frame(request: Request, tenant_id: str = "bank-a"):
    return templates.TemplateResponse(request, "nav_frame.html", _ctx(request, tenant_id))


@router.get("/banner.asp", response_class=HTMLResponse)
def banner_frame(request: Request, tenant_id: str = "bank-a"):
    session, _ = _session_or_response(request, tenant_id)
    return templates.TemplateResponse(request, "banner_frame.html", _ctx(request, tenant_id, session=session))


@router.get("/welcome.asp", response_class=HTMLResponse)
def welcome_frame(request: Request, tenant_id: str = "bank-a"):
    return templates.TemplateResponse(request, "welcome_frame.html", _ctx(request, tenant_id))


# --------------------------------------------------------------------------- #
# Customer search / detail
# --------------------------------------------------------------------------- #


@router.get("/cust/search.asp", response_class=HTMLResponse)
def cust_search(request: Request, tenant_id: str = "bank-a", txtCustNo: str | None = None):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    gate = _chaos_gate(request, tenant_id)
    if gate:
        return gate

    result = None
    not_found = False
    if txtCustNo:
        try:
            cid = int(txtCustNo.strip())
        except ValueError:
            cid = -1
        result = get_data().get_customer(cid)
        not_found = result is None
    return templates.TemplateResponse(request, 
        "search.html", _ctx(request, tenant_id, result=result, queried=txtCustNo, not_found=not_found)
    )


@router.get("/cust/detail.asp", response_class=HTMLResponse)
def cust_detail(request: Request, tenant_id: str = "bank-a", id: int = 0, tab: str = "profile"):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    gate = _chaos_gate(request, tenant_id)
    if gate:
        return gate

    data = get_data()
    if chaos.resolve_kind(request.query_params.get("chaos")) == "locked" and data.consume_lock(id):
        return templates.TemplateResponse(request, "locked.html", _ctx(request, tenant_id, back_url=turl(tenant_id, "/cust/search.asp")))

    customer = data.get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))

    denied = data.region_permission_denied(customer, session.role)
    return templates.TemplateResponse(request, 
        "detail.html", _ctx(request, tenant_id, c=customer, tab=tab, denied=denied, session=session)
    )


# --------------------------------------------------------------------------- #
# Retention actions
# --------------------------------------------------------------------------- #


@router.get("/cust/retain.asp", response_class=HTMLResponse)
def retain_form(request: Request, tenant_id: str = "bank-a", id: int = 0):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    gate = _chaos_gate(request, tenant_id)
    if gate:
        return gate

    data = get_data()
    customer = data.get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    if data.region_permission_denied(customer, session.role):
        return templates.TemplateResponse(request, "detail.html", _ctx(request, tenant_id, c=customer, tab="profile", denied=True, session=session))

    block = data.retention_block_reason(customer)
    return templates.TemplateResponse(request, 
        "retain.html",
        _ctx(request, tenant_id, c=customer, block=block, offers=OFFER_TYPES, error=None),
    )


@router.post("/cust/retain.asp", response_class=HTMLResponse)
def retain_submit(
    request: Request,
    tenant_id: str = "bank-a",
    id: int = 0,
    selOffer: str = Form(...),
    txtNote: str = Form(""),
    txtCallback: str = Form(""),
    txtSupervisor: str = Form(""),
):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    data = get_data()
    customer = data.get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    if data.region_permission_denied(customer, session.role):
        return templates.TemplateResponse(request, "detail.html", _ctx(request, tenant_id, c=customer, tab="profile", denied=True, session=session))

    block = data.retention_block_reason(customer)
    if block:
        return templates.TemplateResponse(request, 
            "retain.html", _ctx(request, tenant_id, c=customer, block=block, offers=OFFER_TYPES, error=None)
        )
    tenant_cfg = tenant_config(tenant_id)
    if tenant_cfg["extra_retain_field"] and not txtSupervisor.strip():
        return templates.TemplateResponse(request, 
            "retain.html",
            _ctx(
                request, tenant_id, c=customer, block=None, offers=OFFER_TYPES,
                error=f"{tenant_cfg['extra_retain_field']} is required.",
            ),
        )
    confirmation_id = data.record_retention_offer(id, selOffer, txtNote, txtCallback)
    return RedirectResponse(url=turl(tenant_id, f"/cust/confirm.asp?cid={confirmation_id}&id={id}"), status_code=303)


@router.get("/cust/confirm.asp", response_class=HTMLResponse)
def confirm(request: Request, tenant_id: str = "bank-a", cid: str = "", id: int = 0):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    return templates.TemplateResponse(request, "confirm.html", _ctx(request, tenant_id, cid=cid, id=id))


# --------------------------------------------------------------------------- #
# Risky / irreversible actions
# --------------------------------------------------------------------------- #


@router.get("/cust/dormant.asp", response_class=HTMLResponse)
def dormant_form(request: Request, tenant_id: str = "bank-a", id: int = 0):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    customer = get_data().get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    return templates.TemplateResponse(request, "dormant.html", _ctx(request, tenant_id, c=customer, done=customer["_dormant_flagged"]))


@router.post("/cust/dormant.asp", response_class=HTMLResponse)
def dormant_submit(request: Request, tenant_id: str = "bank-a", id: int = 0):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    data = get_data()
    customer = data.get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    data.flag_dormant(id)
    customer = data.get_customer(id)
    return templates.TemplateResponse(request, "dormant.html", _ctx(request, tenant_id, c=customer, done=True))


@router.get("/cust/close.asp", response_class=HTMLResponse)
def close_form(request: Request, tenant_id: str = "bank-a", id: int = 0):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    customer = get_data().get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    return templates.TemplateResponse(request, "close.html", _ctx(request, tenant_id, c=customer, done=customer["_closed"]))


@router.post("/cust/close.asp", response_class=HTMLResponse)
def close_submit(request: Request, tenant_id: str = "bank-a", id: int = 0, chkConfirm: str | None = Form(None)):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    data = get_data()
    customer = data.get_customer(id)
    if customer is None:
        return templates.TemplateResponse(request, "search.html", _ctx(request, tenant_id, result=None, queried=str(id), not_found=True))
    if not chkConfirm:
        return templates.TemplateResponse(request, 
            "close.html", _ctx(request, tenant_id, c=customer, done=False, error="You must check the confirmation box.")
        )
    data.close_account(id)
    customer = data.get_customer(id)
    return templates.TemplateResponse(request, "close.html", _ctx(request, tenant_id, c=customer, done=True))


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


@router.get("/reports/regional.asp", response_class=HTMLResponse)
def regional_report(request: Request, tenant_id: str = "bank-a", region: str = "France"):
    session, resp = _session_or_response(request, tenant_id)
    if resp:
        return resp
    summary = get_data().regional_summary(region)
    return templates.TemplateResponse(request, "regional.html", _ctx(request, tenant_id, summary=summary))


def create_app() -> FastAPI:
    app = FastAPI(title="LegacyCore", docs_url=None, redoc_url=None)
    app.include_router(router)
    app.include_router(router, prefix="/t/{tenant_id}")

    @app.get("/")
    def root():
        return RedirectResponse(url="/login.asp")

    return app


app = create_app()
