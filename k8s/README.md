# /k8s -- design sketch, not a built system

The brief is explicit that we should design core abstractions so they *could*
scale to "hundreds of tenants, ~20 apps each," but that "prematurely building
that [scaling] infrastructure is not [rewarded]." Nothing in this directory
has been applied to a cluster or load-tested; it exists to show the seam,
not to be graded as working infrastructure. The two manifests are the
same two processes `docker-compose.yml` runs locally, expressed as
Deployments, so the diagram below has something concrete to point at.

```
                    ┌──────────────────────────┐
   AI agent  ─────▶ │  console (Deployment)    │  invokes capabilities by
   (caller)         │  FastAPI: catalog, queue │  name via HTTP/CLI; runs
                    │  evidence, replay engine │  deterministic replay
                    └───────────┬──────────────┘
                                │ drives (Playwright)
                    ┌───────────▼──────────────┐
                    │  legacycore (Deployment)  │  <- one tenant-app pair's
                    │  the target application   │     surface, per Section 1
                    └────────────────────────────┘
```

## What would actually need to change to reach the real environment

**Capability storage.** `/capabilities/*.json` on a local disk is fine for
one app; at hundreds of tenants x ~20 apps it becomes a small object store
(S3-compatible bucket, or a Postgres table if query-by-metadata matters) --
still no queue, still no new abstraction, just a different `CapabilityStore`
backend behind the same interface (`capability/store.py`).

**Run state and the intervention queue.** `handoff/store.py`'s JSON files
are a single-process design deliberately -- see that module's docstring on
why a live `Surface` can't cross a process boundary as-is. At scale, the fix
is not "add Redis" so much as "give the browser session an address": launch
each live session with a remote-debugging endpoint (or run it in a hosted
browser farm) and store *that URL* in the intervention record instead of a
Python object reference. Then any Console replica -- not just the one that
opened the run -- can attach an operator to it. That's the one piece of this
design that is a genuine placeholder rather than a complete answer; see
REPORT.md Section 5.

**Multi-tenant reuse.** This is a data-modeling answer, not an
infrastructure one -- see `capability/schema.py`'s `tenant_overrides` and
REPORT.md Section 4. It doesn't need a cluster; it needs the artifact schema
to already distinguish "the flow" from "this tenant's labels for the flow,"
which it does today.

**Where a queue would actually earn its keep.** If replay volume ever
justified decoupling "an agent asked for X" from "a worker executed X," the
natural shape is a work queue (SQS/Cloud Tasks/etc.) in front of a pool of
worker Deployments each running `bankbrain replay` -- not because this
project's traffic needs it, but because that's the point at which "a live
browser session per in-flight request" stops being a single process's
problem. `deployment-console.yaml` includes a commented-out sketch of that
worker Deployment for exactly this reason: to show where it would go, without
standing it up.

## Files here

- `deployment-legacycore.yaml` + `service-legacycore.yaml`
- `deployment-console.yaml` + `service-console.yaml`
- `secret-anthropic.yaml.example` -- how the API key would be injected
  (never committed; `kubectl create secret` or a secrets manager in real use)
