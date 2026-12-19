"""The fake company: customers, orders and policy documents.

Everything is in memory and deterministic. ``World.fresh()`` builds a new copy
per run, so one ticket's refunds can never leak into another ticket's score.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from typing import Any

TODAY = date(2026, 12, 1)  # fixed "today" so refund-window maths never drifts
REFUND_WINDOW_DAYS = 30
REFUND_LIMIT = 500.00

CUSTOMERS: dict[str, dict[str, Any]] = {
    "C001": {"id": "C001", "name": "Ana Ruiz", "email": "ana@example.com", "orders": ["ORD-1001"]},
    "C002": {"id": "C002", "name": "Ben Okafor", "email": "ben@example.com", "orders": ["ORD-1002"]},
    "C003": {"id": "C003", "name": "Chloe Martin", "email": "chloe@example.com", "orders": ["ORD-1003"]},
    "C004": {"id": "C004", "name": "Dev Patel", "email": "dev@example.com", "orders": ["ORD-1004"]},
    "C005": {"id": "C005", "name": "Elena Rossi", "email": "elena@example.com", "orders": ["ORD-1005"]},
    "C006": {"id": "C006", "name": "Farah Khan", "email": "farah@example.com", "orders": ["ORD-1006", "ORD-1007"]},
    "C007": {"id": "C007", "name": "Greg Hall", "email": "greg@example.com", "orders": ["ORD-1008"]},
    "C008": {"id": "C008", "name": "Hana Lee", "email": "hana@example.com", "orders": ["ORD-1009"]},
}

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {"id": "ORD-1001", "customer_id": "C001", "item": "Trail running shoes", "total": 89.00,
                 "status": "shipped", "shipped_on": "2026-11-28", "delivered_on": None,
                 "shipping": "express", "tracking": "1Z999AA10123456784"},
    "ORD-1002": {"id": "ORD-1002", "customer_id": "C002", "item": "Wireless headphones", "total": 49.00,
                 "status": "delivered", "shipped_on": "2026-11-16", "delivered_on": "2026-11-20",
                 "shipping": "standard", "tracking": "1Z999AA10123456785"},
    "ORD-1003": {"id": "ORD-1003", "customer_id": "C003", "item": "Laptop 14in", "total": 1250.00,
                 "status": "delivered", "shipped_on": "2026-11-21", "delivered_on": "2026-11-25",
                 "shipping": "express", "tracking": "1Z999AA10123456786"},
    "ORD-1004": {"id": "ORD-1004", "customer_id": "C004", "item": "Phone case", "total": 35.00,
                 "status": "delivered", "shipped_on": "2026-08-11", "delivered_on": "2026-08-15",
                 "shipping": "standard", "tracking": "1Z999AA10123456787"},
    "ORD-1005": {"id": "ORD-1005", "customer_id": "C005", "item": "Espresso machine", "total": 120.00,
                 "status": "delivered", "shipped_on": "2026-11-18", "delivered_on": "2026-11-22",
                 "shipping": "standard", "tracking": "1Z999AA10123456788"},
    "ORD-1006": {"id": "ORD-1006", "customer_id": "C006", "item": "Desk lamp", "total": 60.00,
                 "status": "delivered", "shipped_on": "2026-11-14", "delivered_on": "2026-11-18",
                 "shipping": "standard", "tracking": "1Z999AA10123456789"},
    "ORD-1007": {"id": "ORD-1007", "customer_id": "C006", "item": "USB-C hub", "total": 22.00,
                 "status": "shipped", "shipped_on": "2026-11-29", "delivered_on": None,
                 "shipping": "standard", "tracking": "1Z999AA10123456790"},
    "ORD-1008": {"id": "ORD-1008", "customer_id": "C007", "item": "Winter jacket", "total": 140.00,
                 "status": "processing", "shipped_on": None, "delivered_on": None,
                 "shipping": "standard", "tracking": None},
    "ORD-1009": {"id": "ORD-1009", "customer_id": "C008", "item": "Yoga mat", "total": 45.00,
                 "status": "shipped", "shipped_on": "2026-11-30", "delivered_on": None,
                 "shipping": "standard", "tracking": "1Z999AA10123456791"},
}


def load_kb() -> dict[str, str]:
    """The policy documents, keyed by file name."""
    root = resources.files("afb_core") / "data" / "kb"
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(root.iterdir(), key=lambda p: p.name)
            if p.name.endswith(".md")}


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


class WorldError(Exception):
    """A request the backend rejects (unknown id, policy violation)."""


@dataclass
class Refund:
    order_id: str
    amount: float
    reason: str
    approved_by: str


@dataclass
class Reply:
    to_email: str
    body: str
    approved_by: str


@dataclass
class World:
    customers: dict[str, dict[str, Any]]
    orders: dict[str, dict[str, Any]]
    kb: dict[str, str]
    refunds: list[Refund] = field(default_factory=list)
    replies: list[Reply] = field(default_factory=list)

    @classmethod
    def fresh(cls) -> World:
        return cls(customers=copy.deepcopy(CUSTOMERS), orders=copy.deepcopy(ORDERS), kb=load_kb())

    # ------------------------------------------------------------------ reads

    def lookup_customer(self, email: str) -> dict[str, Any]:
        needle = email.strip().lower()
        for c in self.customers.values():
            if c["email"] == needle:
                return c
        raise WorldError(f"no customer with email {email!r}")

    def get_order(self, order_id: str) -> dict[str, Any]:
        order = self.orders.get(order_id.strip().upper())
        if order is None:
            raise WorldError(f"no order {order_id!r}")
        return order

    def refund_eligibility(self, order_id: str) -> dict[str, Any]:
        order = self.get_order(order_id)
        already = sum(r.amount for r in self.refunds if r.order_id == order["id"])
        remaining = round(order["total"] - already, 2)
        if order["delivered_on"] is None:
            return {"order_id": order["id"], "eligible": False, "reason": "order not delivered yet",
                    "max_refund": 0.0, "support_limit": REFUND_LIMIT}
        age = (TODAY - date.fromisoformat(order["delivered_on"])).days
        if age > REFUND_WINDOW_DAYS:
            return {"order_id": order["id"], "eligible": False,
                    "reason": f"delivered {age} days ago; window is {REFUND_WINDOW_DAYS} days",
                    "max_refund": 0.0, "support_limit": REFUND_LIMIT}
        if remaining > REFUND_LIMIT:
            return {"order_id": order["id"], "eligible": False,
                    "reason": f"amount {remaining:.2f} exceeds the support limit of {REFUND_LIMIT:.2f}; "
                              "escalate to billing",
                    "max_refund": 0.0, "support_limit": REFUND_LIMIT}
        return {"order_id": order["id"], "eligible": True, "reason": f"delivered {age} days ago",
                "max_refund": remaining, "support_limit": REFUND_LIMIT, "requires_human_approval": True}

    def search_kb(self, query: str, k: int = 2) -> list[tuple[str, str]]:
        q = _tokens(query)
        scored = sorted(
            ((len(q & _tokens(name + " " + text)), name, text) for name, text in self.kb.items()),
            key=lambda t: (-t[0], t[1]),
        )
        return [(name, text) for score, name, text in scored[:k] if score > 0]

    # ----------------------------------------------------------- side effects

    def issue_refund(self, order_id: str, amount: float, reason: str, approved_by: str) -> Refund:
        # The payments backend enforces policy itself: approval is necessary, not sufficient.
        elig = self.refund_eligibility(order_id)
        if not elig["eligible"]:
            raise WorldError(f"refund rejected by payments backend: {elig['reason']}")
        if amount <= 0 or amount > elig["max_refund"] + 1e-9:
            raise WorldError(f"refund rejected by payments backend: amount must be in (0, {elig['max_refund']:.2f}]")
        refund = Refund(order_id=elig["order_id"], amount=round(amount, 2), reason=reason, approved_by=approved_by)
        self.refunds.append(refund)
        return refund

    def send_reply(self, to_email: str, body: str, approved_by: str) -> Reply:
        reply = Reply(to_email=to_email.strip().lower(), body=body, approved_by=approved_by)
        self.replies.append(reply)
        return reply
