"""Agent abstractions and the two multi-agent architectures.

Flat architecture: 5 Charger Agents exchange power requests peer-to-peer
(all-to-all) and each runs the shared allocation kernel on the received request
set, then executes its own grant. No manager exists.

Hierarchical architecture: 5 Charger Agents send local state/power requests to
one Station Manager Agent. The manager runs the same shared allocation kernel
once and sends per-port budget grants back; each Charger Agent executes its
budget locally.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from protocol import AllocationContext, AllocationResult, LocalRequest, MessageBus
from shared_allocator import SharedAllocationKernel


class Agent(ABC):
    """Common Agent interface: identity, mailbox access and message sending."""

    def __init__(self, agent_id: str, bus: MessageBus) -> None:
        self.agent_id = agent_id
        self.bus = bus
        bus.register(agent_id)
        self.decisions = 0

    def send(self, recipient: str, msg_type: str, payload: Dict[str, Any], step: int) -> None:
        self.bus.send(self.agent_id, recipient, msg_type, payload, step)

    def receive(self) -> List[Dict[str, Any]]:
        return self.bus.receive(self.agent_id)

    @abstractmethod
    def reset(self) -> None:
        pass


class ChargerAgent(Agent):
    """Agent responsible for one charging port and its connected vehicle."""

    def __init__(self, agent_id: str, port: int, bus: MessageBus, ctx: AllocationContext) -> None:
        super().__init__(agent_id, bus)
        self.port = int(port)
        self.ctx = ctx
        self.current_request: Optional[LocalRequest] = None
        self.current_budget_kw: float = 0.0
        self.current_action: float = 0.0

    def reset(self) -> None:
        self.current_request = None
        self.current_budget_kw = 0.0
        self.current_action = 0.0
        self.decisions = 0

    def observe(self, env) -> LocalRequest:
        cs = env.charging_stations[0]
        ev = cs.evs_connected[self.port] if self.port < len(cs.evs_connected) else None
        dt_h = env.timescale / 60.0
        if ev is None:
            req = LocalRequest(port=self.port, agent_id=self.agent_id, connected=False)
            self.current_request = req
            return req
        cur = float(ev.current_capacity)
        cap = float(ev.battery_capacity)
        desired = float(ev.desired_capacity)
        remaining = max(0.0, desired - cur)
        max_p = min(float(ev.max_ac_charge_power), float(cs.get_max_power()))
        requested = min(max_p, remaining / dt_h) if remaining > 0 else 0.0
        req = LocalRequest(
            port=self.port,
            agent_id=self.agent_id,
            connected=True,
            ev_id=int(getattr(ev, "id", self.port)),
            arrival_step=int(ev.time_of_arrival),
            departure_step=int(ev.time_of_departure),
            current_capacity_kwh=cur,
            battery_capacity_kwh=cap,
            desired_capacity_kwh=desired,
            max_ac_charge_power_kw=max_p,
            requested_kw=float(requested),
            soc=float(ev.get_soc()),
        )
        self.current_request = req
        return req

    def apply_budget(self, budget_kw: float) -> float:
        """Local scheduling within the received/granted power budget."""
        req = self.current_request
        if req is None or not req.connected:
            self.current_budget_kw = 0.0
            self.current_action = 0.0
            return 0.0
        allowed_kw = max(0.0, min(float(budget_kw), float(req.requested_kw)))
        action = min(1.0, allowed_kw / max(float(self.ctx.cs_max_power_kw), 1e-9))
        self.current_budget_kw = allowed_kw
        self.current_action = action
        self.decisions += 1
        return action


class StationManagerAgent(Agent):
    """Hierarchical architecture only: aggregates reports and allocates budgets."""

    def __init__(self, agent_id: str, bus: MessageBus, ctx: AllocationContext,
                 kernel: SharedAllocationKernel, charger_ids: List[str]) -> None:
        super().__init__(agent_id, bus)
        self.ctx = ctx
        self.kernel = kernel
        self.charger_ids = list(charger_ids)
        self.last_status: str = "idle"
        self.last_n_vars: int = 0

    def reset(self) -> None:
        self.last_status = "idle"
        self.last_n_vars = 0
        self.decisions = 0

    def process_reports(self, step: int) -> AllocationResult:
        messages = self.receive()
        requests: Dict[int, LocalRequest] = {}
        for msg in messages:
            if msg.get("type") != "state_report":
                continue
            req = LocalRequest.from_dict(msg["payload"])
            requests[req.port] = req
        ordered = [requests[p] for p in sorted(requests)]
        result = self.kernel.allocate(ordered, self.ctx, step)
        self.last_status = result.status
        self.last_n_vars = result.n_vars
        for port, cid in enumerate(self.charger_ids):
            self.send(cid, "budget_grant", {
                "port": port,
                "budget_kw": float(result.budgets_kw[port]),
                "action": float(result.actions[port]),
            }, step)
        self.decisions += 1
        return result


class MultiAgentArchitecture(ABC):
    name = "base"
    n_agents = 0

    def __init__(self, ctx: AllocationContext):
        self.ctx = ctx
        self.bus = MessageBus()
        self.kernel = SharedAllocationKernel()

    @abstractmethod
    def decide(self, env) -> np.ndarray:
        pass

    def reset(self) -> None:
        pass


class FlatArchitecture(MultiAgentArchitecture):
    """Flat peer-to-peer architecture: each Charger Agent requests and computes its own grant."""
    name = "flat"
    n_agents = 5

    def __init__(self, ctx: AllocationContext):
        super().__init__(ctx)
        self.n_agents = int(ctx.n_ports)
        self.charger_ids = [f"flat-charger-{i}" for i in range(ctx.n_ports)]
        self.chargers = [ChargerAgent(cid, i, self.bus, ctx) for i, cid in enumerate(self.charger_ids)]

    def reset(self) -> None:
        for a in self.chargers:
            a.reset()

    def decide(self, env) -> np.ndarray:
        step = int(env.current_step)
        actions = np.zeros(int(self.ctx.n_ports))
        # 1) each Charger Agent observes its own port/vehicle and builds a power request
        for agent in self.chargers:
            agent.observe(env)
        # 2) peer-to-peer exchange: every agent sends its request to all other agents
        for agent in self.chargers:
            for peer in self.chargers:
                if peer.agent_id == agent.agent_id:
                    continue
                agent.send(peer.agent_id, "power_request", agent.current_request.to_dict(), step)
        # 3) each agent receives peers' requests, runs the same shared kernel,
        #    and independently applies its own grant
        for agent in self.chargers:
            messages = agent.receive()
            requests: Dict[int, LocalRequest] = {agent.port: agent.current_request}
            for msg in messages:
                if msg.get("type") != "power_request":
                    continue
                req = LocalRequest.from_dict(msg["payload"])
                requests[req.port] = req
            ordered = [requests[p] for p in sorted(requests)]
            result = self.kernel.allocate(ordered, self.ctx, step)
            actions[agent.port] = agent.apply_budget(result.budgets_kw[agent.port])
        return actions


class HierarchicalArchitecture(MultiAgentArchitecture):
    """Hierarchical architecture: Charger Agents -> Station Manager -> budget grants."""
    name = "hierarchical"
    n_agents = 6

    def __init__(self, ctx: AllocationContext):
        super().__init__(ctx)
        self.n_agents = int(ctx.n_ports) + 1
        self.charger_ids = [f"hier-charger-{i}" for i in range(ctx.n_ports)]
        self.manager_id = "hier-manager"
        self.chargers = [ChargerAgent(cid, i, self.bus, ctx) for i, cid in enumerate(self.charger_ids)]
        self.manager = StationManagerAgent(self.manager_id, self.bus, ctx, self.kernel, self.charger_ids)

    def reset(self) -> None:
        for a in self.chargers:
            a.reset()
        self.manager.reset()

    def decide(self, env) -> np.ndarray:
        step = int(env.current_step)
        actions = np.zeros(int(self.ctx.n_ports))
        # 1) local observation + report to Station Manager
        for agent in self.chargers:
            req = agent.observe(env)
            agent.send(self.manager_id, "state_report", req.to_dict(), step)
        # 2) manager aggregates reports, runs the shared kernel once, sends budgets
        self.manager.process_reports(step)
        # 3) each Charger Agent applies its received budget locally
        for agent in self.chargers:
            messages = agent.receive()
            budget_kw = 0.0
            for msg in messages:
                if msg.get("type") == "budget_grant" and int(msg["payload"]["port"]) == agent.port:
                    budget_kw = float(msg["payload"]["budget_kw"])
            actions[agent.port] = agent.apply_budget(budget_kw)
        return actions
