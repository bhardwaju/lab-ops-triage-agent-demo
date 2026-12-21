"""In-memory store backed by the synthetic JSON fixtures.

The store is the only "system of record" in this demo. Mutating tools change
it in process memory only; nothing is written to disk and no real ticketing,
paging or billing system is contacted.
"""

import copy
import json
import threading
from datetime import date
from importlib import resources
from typing import Any


def _load_fixture(name: str) -> dict[str, Any]:
    path = resources.files("lab_ops_triage_agent.tools").joinpath("fixtures", name)
    return json.loads(path.read_text(encoding="utf-8"))


class FixtureStore:
    """Mutable, resettable view over the synthetic fixtures.

    Attributes:
        incidents: Incident records keyed by incident ID.
        runbooks: Runbook articles in fixture order.
        orders: Order records keyed by order ID.
        accounts: Billing account records keyed by account ID.
        refunds: Refunds issued in this process.
        pages: On-call pages sent in this process.
        reference_date: The synthetic "today" used for policy windows.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.incidents: dict[str, dict[str, Any]] = {}
        self.runbooks: list[dict[str, Any]] = []
        self.orders: dict[str, dict[str, Any]] = {}
        self.accounts: dict[str, dict[str, Any]] = {}
        self.refunds: list[dict[str, Any]] = []
        self.pages: list[dict[str, Any]] = []
        self.reference_date: date = date(2026, 1, 15)
        self._counters: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        """Restore the store to the pristine fixture state."""
        incidents = _load_fixture("incidents.json")["incidents"]
        runbooks = _load_fixture("runbooks.json")["runbooks"]
        billing = _load_fixture("billing.json")
        with self._lock:
            self.incidents = {item["incident_id"]: copy.deepcopy(item) for item in incidents}
            self.runbooks = copy.deepcopy(runbooks)
            self.orders = {item["order_id"]: copy.deepcopy(item) for item in billing["orders"]}
            self.accounts = {
                item["account_id"]: copy.deepcopy(item) for item in billing["accounts"]
            }
            self.refunds = []
            self.pages = []
            self.reference_date = date.fromisoformat(billing["reference_date"])
            self._counters = {"refund": 9000, "page": 7000, "case": 5000}

    def next_incident_id(self) -> str:
        """Allocate the next sequential incident ID.

        Returns:
            A new ID one above the highest existing incident number.
        """
        with self._lock:
            highest = max(int(key.split("-")[1]) for key in self.incidents)
            return f"INC-{highest + 1:04d}"

    def next_reference(self, kind: str, prefix: str) -> str:
        """Allocate the next sequential reference for refunds, pages or cases.

        Args:
            kind: Counter name: ``refund``, ``page`` or ``case``.
            prefix: Prefix for the returned reference, for example ``RF``.

        Returns:
            A reference such as ``RF-9001``.
        """
        with self._lock:
            self._counters[kind] += 1
            return f"{prefix}-{self._counters[kind]}"


_STORE = FixtureStore()


def get_store() -> FixtureStore:
    """Return the process-wide fixture store.

    Returns:
        The shared store instance.
    """
    return _STORE
