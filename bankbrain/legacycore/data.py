"""LegacyCore's "core banking" data layer: the Churn_Modelling.csv dataset,
loaded once and served from memory. This stands in for a mainframe/DB2 core --
LegacyCore never mutates the CSV; retention offers, dormancy flags, and account
closures are recorded in an in-memory overlay (`_overlay`) keyed by customer id,
exactly like a real core would layer session-scoped pending actions on top of a
system of record it doesn't let the servicing app touch directly.

PII handling: `Surname` is the only PII field in this dataset. It is used for
on-screen display (a teller genuinely sees the customer's name) but is never
written into logs, evidence, or capability artifacts unredacted -- see
safety/redact.py, which every logger and evidence writer in this repo routes
through.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "Churn_Modelling.csv"

OFFER_TYPES = ["Loyalty Discount", "Fee Waiver", "Rate Match", "Cross-Sell Bundle"]


@dataclass
class CustomerOverlay:
    """Mutable, in-memory, per-run state layered on top of the read-only CSV."""

    dormant: bool = False
    closed: bool = False
    retention_offers: list[dict] = field(default_factory=list)
    lock_countdown: int = -1  # -1 = no active lock sequence; see consume_lock()


class LegacyCoreData:
    def __init__(self, csv_path: Path = CSV_PATH):
        self.df = pd.read_csv(csv_path)
        self.df.set_index("CustomerId", inplace=True, drop=False)
        self._overlay: dict[int, CustomerOverlay] = {}
        self._confirmation_seq = itertools.count(1)

    # -- lookups -------------------------------------------------------- #

    def get_customer(self, customer_id: int) -> dict | None:
        try:
            row = self.df.loc[customer_id]
        except KeyError:
            return None
        d = row.to_dict()
        d["CustomerId"] = int(d["CustomerId"])
        overlay = self._overlay.setdefault(customer_id, CustomerOverlay())
        d["_dormant_flagged"] = overlay.dormant
        d["_closed"] = overlay.closed
        d["_retention_offers"] = overlay.retention_offers
        return d

    def overlay_for(self, customer_id: int) -> CustomerOverlay:
        return self._overlay.setdefault(customer_id, CustomerOverlay())

    def regional_summary(self, region: str) -> dict:
        sub = self.df[self.df["Geography"] == region]
        if sub.empty:
            return {"region": region, "count": 0, "avg_balance": 0.0, "churn_rate": 0.0}
        return {
            "region": region,
            "count": int(len(sub)),
            "avg_balance": round(float(sub["Balance"].mean()), 2),
            "avg_credit_score": round(float(sub["CreditScore"].mean()), 1),
            "churn_rate": round(float(sub["Exited"].mean()) * 100, 2),
        }

    # -- business rules --------------------------------------------------- #
    # These return None when the action is allowed, or a (code, message) pair
    # describing the business outcome LegacyCore will render instead. Kept
    # centralized here (rather than duplicated across templates) so the rules
    # driving the "business outcome" evidence are auditable in one place.

    def retention_block_reason(self, customer: dict) -> tuple[str, str] | None:
        if customer["_closed"]:
            return "not_found", "This account has been closed and no longer accepts servicing actions."
        if customer["IsActiveMember"] == 0:
            return "inactive", "ACCOUNT INACTIVE — reactivate before servicing."
        if customer["NumOfProducts"] >= 4:
            return "ineligible", "Ineligible: product limit reached."
        if customer["Balance"] == 0:
            return "zero_balance", "Not applicable: zero balance."
        return None

    def region_permission_denied(self, customer: dict, teller_role: str) -> bool:
        return customer["Geography"] == "Germany" and teller_role == "FR"

    # -- mutations ---------------------------------------------------------- #

    def record_retention_offer(self, customer_id: int, offer_type: str, note: str, callback_date: str) -> str:
        confirmation_id = f"RET-{customer_id}-{next(self._confirmation_seq):04d}"
        overlay = self.overlay_for(customer_id)
        overlay.retention_offers.append(
            {
                "confirmation_id": confirmation_id,
                "offer_type": offer_type,
                "note": note,
                "callback_date": callback_date,
                "recorded_at": time.time(),
            }
        )
        return confirmation_id

    def flag_dormant(self, customer_id: int) -> None:
        self.overlay_for(customer_id).dormant = True

    def close_account(self, customer_id: int) -> None:
        self.overlay_for(customer_id).closed = True

    def consume_lock(self, customer_id: int, attempts_to_clear: int = 1) -> bool:
        """Simulates 'record locked by another teller'. Returns True if the
        record is currently locked (caller should show the locked page); the
        lock deterministically clears after `attempts_to_clear` requests so a
        capability's recoverable_conditions retry can succeed on replay."""
        overlay = self.overlay_for(customer_id)
        if overlay.lock_countdown < 0:
            overlay.lock_countdown = attempts_to_clear
        locked = overlay.lock_countdown > 0
        overlay.lock_countdown -= 1
        return locked


_singleton: LegacyCoreData | None = None


def get_data() -> LegacyCoreData:
    global _singleton
    if _singleton is None:
        _singleton = LegacyCoreData()
    return _singleton
