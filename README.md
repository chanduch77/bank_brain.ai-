# BankBrain

A computer-use automation system for bank/credit-union back-office
applications: an LLM discovers how to accomplish a goal by driving a real
(deliberately hostile, legacy-style) target application, records what it
learned as a typed, versioned, reviewable **capability**, and that capability
then replays **deterministically** — no LLM in the loop — as the execution
path an AI agent would trigger in production. When a replay can't safely
proceed, a human takes control of the *same live session* and hands it back.

Built for interface.ai's take-home ("Computer-Use Automation System"). See
`/REPORT.md` for the design write-up (architecture, schema, determinism,
heterogeneity, escalation, safety, cuts).

## What's in here

- **LegacyCore** (`bankbrain/legacycore/`) — the target application: a
  server-rendered, frameset-based, table-laid-out core-banking stand-in
  seeded from `data/Churn_Modelling.csv`, with no test ids, cryptic field
  names, `<input type="image">` submit buttons, and a chaos-injection mode
  for producing runtime errors on demand (interstitials, a session timeout,
  a record lock, an HTTP 500) — this is the "long tail of legacy
  applications" the brief's Section 1 describes.
- **The capability artifact schema** (`bankbrain/capability/schema.py`) — the
  focal point. A typed, versioned, `git diff`-able JSON contract: steps,
  fallback locator chains, typed inputs/outputs, a checkpoint, business
  outcomes, recoverable conditions, risk level, approval state, and
  per-tenant overrides.
- **Discovery** (`bankbrain/agent/`) — a real, LLM-driven observe → decide →
  act loop (Claude, vision + tool-calling, screenshot + coordinates — no DOM
  access) that produces a `Capability` from a successful run.
- **Deterministic replay** (`bankbrain/replay/`) — executes a saved
  capability with no LLM involved, using a locator fallback chain,
  condition-based waits, and a four-shape result contract
  (`Success | BusinessOutcome | Recovered | HardFailure`).
- **Safety** (`bankbrain/safety/`) — an explicit allowlist, a risk
  classifier, and redaction applied to every log line and evidence file.
- **Handoff** (`bankbrain/handoff/`) — the human-in-the-loop escalation state
  machine and the mechanism that lets an operator take control of the exact
  live browser session automation was using, then hand it back.
- **Console** (`bankbrain/console/`) — a small FastAPI UI: capability
  catalog (with a direct "invoke" form), the operator queue, and an evidence
  browser.
- **Churn scorer** (`bankbrain/churn/`) — a ~60-line script that scores the
  CSV for churn risk, to make the retention-offer capability's business case
  concrete.

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m playwright install chromium
```

Set an Anthropic API key **only if you want to run discovery** (see below —
replay never needs one):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Optional environment variables (all have sane local defaults — see
`bankbrain/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | required for `bankbrain run` (discovery) only |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-5-20250929` | discovery model |
| `LEGACYCORE_URL` | `http://127.0.0.1:8000` | where LegacyCore is reachable from Console/CLI |
| `LEGACYCORE_TELLER_USERNAME` / `_PASSWORD` | `teller1` / `demo` | the demo service account replay's `relogin` recovery uses — see REPORT.md §6 |
| `LEGACYCORE_CHAOS` | `0` | `1` enables ambient (random) chaos on LegacyCore, on top of the deterministic `?chaos=` query flag |
| `BANKBRAIN_STATE_DIR` | `data/state` | intervention-queue JSON files |
| `BANKBRAIN_EVIDENCE_DIR` | `evidence` | run logs/screenshots |

Run the test suite (spins up a real LegacyCore instance and a real headless
Chromium via pytest fixtures — no mocks in the replay integration tests):

```bash
pytest -q
```

## Run it

Two ways to run the two services. Either works; Docker is provided for
convenience — **the primary, verified-in-this-repo path is the local venv
one** (I don't have a Docker daemon available in the environment I built
this in, so `docker build` here is untested past a syntax review; the local
path below is what every example in this README and `/evidence/` was
actually run against).

**Local:**

```bash
bankbrain serve   # LegacyCore on :8000, Console on :8001
```

**Docker Compose** (untested in this environment — see above):

```bash
docker compose up --build
```

### Run without live services / without an API key

- `bankbrain replay` **never** calls an LLM — it's the deterministic
  production path (brief 3.3), and every capability already checked into
  `/capabilities/` can be replayed with just LegacyCore running, no
  `ANTHROPIC_API_KEY` needed at all.
- `bankbrain run` (discovery) is the one thing that genuinely requires a key
  — the brief is explicit that this can't be simulated. Without a key, `bankbrain run`
  raises immediately with a clear message rather than silently no-op'ing.
- The Console (catalog, queue, evidence browser) and the churn scorer need
  no external service beyond LegacyCore.

## Demo path

Start the target app:

```bash
bankbrain serve &
# or just: uvicorn bankbrain.legacycore.app:app --port 8000 &
```

**1. Discovery (needs `ANTHROPIC_API_KEY`) — the genuine LLM-driven run:**

```bash
bankbrain run \
  --goal "Log in to LegacyCore and look up customer 15634602's account record" \
  --target http://127.0.0.1:8000/login.asp \
  --app-id legacycore \
  --name lookup_customer_profile \
  --param username=teller1 --param password=demo --param customer_id=15634602 \
  --checkpoint-text "Open Record"
```

This drives a real headless Chromium tab, screenshot by screenshot, with
Claude deciding every click/type/navigate. On success it saves
`capabilities/lookup_customer_profile/1.0.0.json` and prints a lint report.
Evidence — every screenshot, the full (redacted) model transcript, and the
final trajectory — lands under `evidence/discovery/<run_id>/`.

**2. Deterministic replay — no LLM, ever:**

```bash
bankbrain replay --capability lookup_customer_profile --input customer_id=15634602
bankbrain replay --capability lookup_customer_profile --input customer_id=1          # -> business_outcome: not_found
bankbrain replay --capability lookup_customer_profile --input customer_id=15634602 \
  --confirm-risky   # harmless here; matters for the two seeded risky capabilities below
```

Two additional capabilities are checked in already
(`scripts/seed_capabilities.py`) so the risky/business-outcome/handoff paths
are demoable without waiting on a second discovery run — see REPORT.md
Section 2 for why hand-authoring these two is a legitimate, separate thing
from the one required discovery run:

```bash
bankbrain replay --capability apply_retention_offer \
  --input customer_id=15792365 --input offer_type="Loyalty Discount" \
  --input note="Called about churn risk" --input callback_date=09/15/2026
# -> pauses for confirmation (risky), drops you into a terminal operator
#    prompt on the SAME live browser session: click X Y | type TEXT |
#    press KEY | navigate URL | done | abort

bankbrain replay --capability close_customer_account --input customer_id=15656148
# -> Germany + inactive: business_outcome "inactive" fires before the risky
#    step is ever reached

bankbrain replay --capability lookup_customer_profile --input customer_id=15634602 --times 10
# -> multi-run stability report (stretch goal), saved to evidence/stability/
```

**3. Chaos / recovery, on demand** (LegacyCore's `?chaos=` query flag —
deterministic, not a coin flip):

```bash
python scripts/chaos_demo.py interstitial   # System Maintenance Notice -> dismissed automatically -> Recovered(Success)
python scripts/chaos_demo.py locked         # record locked by another teller -> retried automatically -> Recovered(Success)
python scripts/chaos_demo.py expire         # forced session timeout -> relogin performed automatically -> Recovered(Success)
python scripts/chaos_demo.py error          # HTTP 500 app error -> NOT recoverable -> HardFailure, with screenshot + DOM snapshot
```

(or just open `http://127.0.0.1:8000/cust/search.asp?chaos=interstitial` in a
browser to see the raw page LegacyCore renders for each chaos kind.)

**4. Console:**

```
http://127.0.0.1:8001/            dashboard
http://127.0.0.1:8001/catalog     capability catalog + lint + "invoke" form
http://127.0.0.1:8001/queue       operator queue (human-in-the-loop escalations)
http://127.0.0.1:8001/evidence    browse every discovery/replay run's log + screenshots
```

## Tenants

`bank-a` is the default, unprefixed tenant. `bank-b` is a second instance of
the same underlying app under `/t/bank-b/...` — relabeled ("Search" →
"Find", "Customer No." → "Member #") with one extra required field on the
retention form — used to demonstrate `Capability.tenant_overrides` (a base
artifact recorded once against bank-a running unmodified against bank-b via
a small override map, not a re-recording). See REPORT.md Section 4.

```bash
bankbrain replay --capability apply_retention_offer --tenant bank-b \
  --input customer_id=15619304 --input offer_type="Fee Waiver"
```

## Project layout

```
bankbrain/
  legacycore/   the target application (Phase 1)
  perception/   Surface protocol + Playwright implementation (Phase 2)
  capability/   the artifact schema, storage, lint (Phase 3, focal point)
  agent/        discovery loop + artifact builder (Phase 4)
  replay/       deterministic executor, detectors, locator, evidence, stability (Phase 5)
  safety/       allowlist, risk classification, redaction (Phase 6)
  handoff/      escalation state machine + live-session control transfer (Phase 7)
  console/      operator-facing FastAPI UI (Phase 8)
  churn/        churn scorer (Phase 9)
  cli.py        bankbrain run | replay | catalog | churn | serve
capabilities/   saved capability artifacts (JSON)
k8s/            illustrative design sketch only -- see k8s/README.md
evidence/       discovery/replay/handoff run logs + screenshots
tests/          schema, result-contract, safety, state-machine, and real
                browser+server integration tests (pytest -q)
```
