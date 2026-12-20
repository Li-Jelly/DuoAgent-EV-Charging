"""Message and data structures for the multi-agent architecture experiment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class LocalRequest:
    """A Charger Agent's local observation + power request for its port."""
    port: int
    agent_id: str
    connected: bool
    ev_id: Optional[int] = None
    arrival_step: Optional[int] = None
    departure_step: Optional[int] = None
    current_capacity_kwh: float = 0.0
    battery_capacity_kwh: float = 0.0
    desired_capacity_kwh: float = 0.0
    max_ac_charge_power_kw: float = 0.0
    requested_kw: float = 0.0
    soc: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = float(v)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LocalRequest":
        return cls(
            port=int(d["port"]),
            agent_id=str(d["agent_id"]),
            connected=bool(d["connected"]),
            ev_id=d.get("ev_id"),
            arrival_step=d.get("arrival_step"),
            departure_step=d.get("departure_step"),
            current_capacity_kwh=float(d.get("current_capacity_kwh", 0.0)),
            battery_capacity_kwh=float(d.get("battery_capacity_kwh", 0.0)),
            desired_capacity_kwh=float(d.get("desired_capacity_kwh", 0.0)),
            max_ac_charge_power_kw=float(d.get("max_ac_charge_power_kw", 0.0)),
            requested_kw=float(d.get("requested_kw", 0.0)),
            soc=float(d.get("soc", 0.0)),
        )


@dataclass
class AllocationContext:
    """Public station-level context shared by all agents in an architecture."""
    simulation_length: int
    timescale_min: float
    cs_max_power_kw: float
    transformer_limit_kw: float
    price_schedule: List[float]
    n_ports: int


@dataclass
class AllocationResult:
    actions: List[float]
    budgets_kw: List[float]
    solve_time_s: float
    status: str
    n_vars: int = 0


class MessageBus:
    """In-memory message bus that serialises every message to JSON bytes."""

    def __init__(self) -> None:
        self._mailboxes: Dict[str, List[bytes]] = {}
        self.count_total = 0
        self.bytes_total = 0
        self.by_type: Dict[str, int] = {}
        self.bytes_by_type: Dict[str, int] = {}

    def register(self, agent_id: str) -> None:
        self._mailboxes.setdefault(agent_id, [])

    def send(self, sender: str, recipient: str, msg_type: str, payload: Dict[str, Any], step: int) -> None:
        envelope = {
            "from": sender,
            "to": recipient,
            "type": msg_type,
            "step": int(step),
            "payload": payload,
        }
        data = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._mailboxes.setdefault(recipient, []).append(data)
        self.count_total += 1
        self.bytes_total += len(data)
        self.by_type[msg_type] = self.by_type.get(msg_type, 0) + 1
        self.bytes_by_type[msg_type] = self.bytes_by_type.get(msg_type, 0) + len(data)

    def receive(self, agent_id: str) -> List[Dict[str, Any]]:
        raw = self._mailboxes.get(agent_id, [])
        self._mailboxes[agent_id] = []
        return [json.loads(b.decode("utf-8")) for b in raw]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "count_total": self.count_total,
            "bytes_total": self.bytes_total,
            "by_type": dict(self.by_type),
            "bytes_by_type": dict(self.bytes_by_type),
        }
