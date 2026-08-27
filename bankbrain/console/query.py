"""A deterministic, pandas-backed query executor over the customer book --
the chatbot's `query_customers` tool. No LLM in this path (same philosophy
as replay/executor.py): the model builds a typed `QueryPlan`, this module
runs it, there is no way for a prompt to smuggle arbitrary code or SQL in --
`Filter.field` and `.op` are both closed, validated vocabularies.

Data source: the same seed CSV LegacyCore itself loads
(legacycore/data.py::CSV_PATH), read once at import time into a DataFrame.
This is the static *starting* book, not LegacyCore's live in-memory overlay
(dormancy flags, closures, retention offers applied this session) -- that
overlay is real per-run state living inside a *separate process*
(LegacyCore is a distinct app with no shared memory, by design -- see
REPORT.md Section 1). A production version would have LegacyCore expose or
persist overlay state somewhere both processes could read; out of scope
here, and worth saying plainly rather than quietly answering from stale
data as if it were live.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from bankbrain.legacycore.data import CSV_PATH
from bankbrain.safety.redact import redact_surname

_DF = pd.read_csv(CSV_PATH)

# The 13 customer-facing columns a query may touch -- RowNumber is an
# internal CSV artifact, not something a teller would ever filter/report on.
ALLOWED_FIELDS = {
    "CustomerId", "Surname", "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited",
}

_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "between"}
_AGG_FNS = {"count", "sum", "mean", "median", "min", "max"}

MAX_LIMIT = 1000
SAMPLE_SIZE = 10


class PlanError(ValueError):
    """Raised for a QueryPlan that fails validation. Message is written to
    be relayed to the user verbatim by the chatbot -- no internal tracebacks."""


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    op: Literal["==", "!=", ">", ">=", "<", "<=", "in", "between"]
    value: object

    @field_validator("field")
    @classmethod
    def _known_field(cls, v: str) -> str:
        if v not in ALLOWED_FIELDS:
            raise ValueError(f"unknown field {v!r} -- valid fields are: {', '.join(sorted(ALLOWED_FIELDS))}")
        return v

    @model_validator(mode="after")
    def _value_shape(self) -> "Filter":
        if self.op == "in" and not isinstance(self.value, list):
            raise ValueError("op 'in' needs a list value")
        if self.op == "between" and not (isinstance(self.value, (list, tuple)) and len(self.value) == 2):
            raise ValueError("op 'between' needs a two-item [low, high] value")
        return self


class Aggregate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fn: Literal["count", "sum", "mean", "median", "min", "max"]
    field: str | None = None  # None only valid for fn == "count"

    @model_validator(mode="after")
    def _field_required_unless_count(self) -> "Aggregate":
        if self.fn != "count" and not self.field:
            raise ValueError(f"aggregate fn={self.fn!r} needs a field")
        if self.field and self.field not in ALLOWED_FIELDS:
            raise ValueError(f"unknown aggregate field {self.field!r}")
        return self


class OrderBy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    desc: bool = False

    @field_validator("field")
    @classmethod
    def _known_field(cls, v: str) -> str:
        if v not in ALLOWED_FIELDS:
            raise ValueError(f"unknown order_by field {v!r}")
        return v


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: list[Filter] = []
    group_by: str | None = None
    aggregate: Aggregate | None = None
    order_by: OrderBy | None = None
    limit: int | None = None
    select: list[str] = []

    @field_validator("group_by")
    @classmethod
    def _known_group(cls, v: str | None) -> str | None:
        if v is not None and v not in ALLOWED_FIELDS:
            raise ValueError(f"unknown group_by field {v!r}")
        return v

    @field_validator("select")
    @classmethod
    def _known_select(cls, v: list[str]) -> list[str]:
        unknown = set(v) - ALLOWED_FIELDS
        if unknown:
            raise ValueError(f"unknown select field(s): {', '.join(sorted(unknown))}")
        return v

    @field_validator("limit")
    @classmethod
    def _limit_bounds(cls, v: int | None) -> int | None:
        if v is not None and (v < 1 or v > MAX_LIMIT):
            raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
        return v


class QueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int
    rows: list[dict] = []
    aggregates: dict | list[dict] | None = None
    truncated: bool = False
    plan_echo: str


def _apply_filter(df: pd.DataFrame, f: Filter) -> pd.DataFrame:
    col = df[f.field]
    if f.op == "==":
        return df[col == f.value]
    if f.op == "!=":
        return df[col != f.value]
    if f.op == ">":
        return df[col > f.value]
    if f.op == ">=":
        return df[col >= f.value]
    if f.op == "<":
        return df[col < f.value]
    if f.op == "<=":
        return df[col <= f.value]
    if f.op == "in":
        return df[col.isin(f.value)]
    if f.op == "between":
        lo, hi = f.value
        return df[col.between(lo, hi)]
    raise PlanError(f"unsupported op {f.op!r}")  # unreachable given the Literal type, kept defensive


def _echo(plan: QueryPlan) -> str:
    parts = [f"{f.field} {f.op} {f.value}" for f in plan.filters]
    echo = " and ".join(parts) if parts else "all customers"
    if plan.group_by:
        echo += f", grouped by {plan.group_by}"
    if plan.aggregate:
        echo += f", {plan.aggregate.fn}({plan.aggregate.field or '*'})"
    return echo


def _redact_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        r = dict(r)
        if "Surname" in r:
            r["Surname"] = redact_surname(str(r["Surname"]))
        out.append(r)
    return out


def execute(plan: QueryPlan) -> QueryResult:
    """Runs a validated QueryPlan against the seed book. Pydantic validation
    on QueryPlan itself catches malformed shapes at construction time (an
    unknown field, a bad op/value pairing); this function still wraps
    pandas-level failures (a group_by/aggregate combination pandas itself
    rejects) into the same PlanError so the chatbot always has one exception
    type to catch and relay in plain language."""
    try:
        df = _DF
        for f in plan.filters:
            df = _apply_filter(df, f)

        if plan.aggregate and plan.group_by:
            grouped = df.groupby(plan.group_by)
            fn = plan.aggregate.fn
            field = plan.aggregate.field
            series = grouped[field].agg(fn) if field else grouped.size()
            aggregates = [{plan.group_by: k, "value": (round(float(v), 4) if fn != "count" else int(v))} for k, v in series.items()]
            return QueryResult(count=int(len(df)), aggregates=aggregates, plan_echo=_echo(plan))

        if plan.aggregate:
            fn, field = plan.aggregate.fn, plan.aggregate.field
            value = int(len(df)) if fn == "count" else round(float(getattr(df[field], fn)()), 4)
            return QueryResult(count=int(len(df)), aggregates={fn: value, "field": field}, plan_echo=_echo(plan))

        if plan.order_by:
            df = df.sort_values(plan.order_by.field, ascending=not plan.order_by.desc)

        total = int(len(df))
        cap = plan.limit or SAMPLE_SIZE
        truncated = total > cap
        cols = plan.select or list(df.columns)
        cols = [c for c in cols if c != "RowNumber"]
        rows = _redact_rows(df[cols].head(cap).to_dict(orient="records"))
        return QueryResult(count=total, rows=rows, truncated=truncated, plan_echo=_echo(plan))
    except PlanError:
        raise
    except Exception as exc:  # noqa: BLE001 -- surfaced to the user as a plain PlanError, not a traceback
        raise PlanError(f"couldn't run that query: {exc}") from exc
