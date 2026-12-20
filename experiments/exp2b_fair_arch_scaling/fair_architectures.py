"""Architecture wrappers for the fair scaling experiment.

- Flat-Naive: existing exp2 FlatArchitecture (N ChargerAgents each solve global LP)
- Hierarchical: existing exp2 HierarchicalArchitecture (Manager solves once)
- Flat-Distributed: local ADMM with ring message passing (distributed_arch.py)
Failure-tolerant subclasses add optional charger/manager failure injection.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Set

import numpy as np

EXP2_DIR = Path(__file__).resolve().parents[1] / "exp2_agent_architecture"
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from agents import FlatArchitecture, HierarchicalArchitecture  # noqa: E402
from protocol import AllocationContext, LocalRequest  # noqa: E402


class FaultTolerantFlatNaive(FlatArchitecture):
    """Existing Flat-Naive, with optional failed ChargerAgent exclusion."""

    def decide(self, env, failed_ports: Set[int] | None = None, manager_failed: bool = False) -> np.ndarray:
        failed_ports = set(failed_ports or [])
        if not failed_ports:
            return super().decide(env)
        step = int(env.current_step)
        actions = np.zeros(int(self.ctx.n_ports))
        active = [ag for ag in self.chargers if ag.port not in failed_ports]
        for ag in self.chargers:
            if ag.port in failed_ports:
                ag.current_request = None
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
        for ag in active:
            ag.observe(env)
        for ag in active:
            for peer in active:
                if peer.agent_id == ag.agent_id:
                    continue
                ag.send(peer.agent_id, "power_request", ag.current_request.to_dict(), step)
        for ag in active:
            messages = ag.receive()
            requests = {ag.port: ag.current_request}
            for msg in messages:
                if msg.get("type") != "power_request":
                    continue
                req = LocalRequest.from_dict(msg["payload"])
                requests[req.port] = req
            ordered = [requests[p] for p in sorted(requests)]
            result = self.kernel.allocate(ordered, self.ctx, step)
            actions[ag.port] = ag.apply_budget(result.budgets_kw[ag.port])
        return actions


class FaultTolerantHierarchical(HierarchicalArchitecture):
    """Existing Hierarchical, with charger failure and manager failure injection."""

    def decide(self, env, failed_ports: Set[int] | None = None, manager_failed: bool = False) -> np.ndarray:
        failed_ports = set(failed_ports or [])
        step = int(env.current_step)
        actions = np.zeros(int(self.ctx.n_ports))
        if not failed_ports and not manager_failed:
            return super().decide(env)

        active = [ag for ag in self.chargers if ag.port not in failed_ports]
        for ag in self.chargers:
            if ag.port in failed_ports:
                ag.current_request = None
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
        if manager_failed:
            # Fail-closed: chargers still report, manager does not allocate; all actions zero.
            for ag in active:
                req = ag.observe(env)
                ag.send(self.manager_id, "state_report", req.to_dict(), step)
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
            return actions

        # Charger failure path: healthy chargers report; manager allocates for them only.
        for ag in active:
            req = ag.observe(env)
            ag.send(self.manager_id, "state_report", req.to_dict(), step)
        messages = self.manager.receive()
        requests = {}
        for msg in messages:
            if msg.get("type") != "state_report":
                continue
            req = LocalRequest.from_dict(msg["payload"])
            requests[req.port] = req
        ordered = [requests[p] for p in sorted(requests)]
        result = self.kernel.allocate(ordered, self.ctx, step)
        # manager sends grants only to healthy chargers
        for ag in active:
            self.manager.send(ag.agent_id, "budget_grant", {
                "port": ag.port,
                "budget_kw": float(result.budgets_kw[ag.port]),
                "action": float(result.actions[ag.port]),
            }, step)
        if not active:
            return actions
        # make sure manager's own receive is done and inboxes cleared; then apply budgets
        for ag in active:
            msgs = ag.receive()
            budget = 0.0
            for msg in msgs:
                if msg.get("type") == "budget_grant" and int(msg["payload"]["port"]) == ag.port:
                    budget = float(msg["payload"]["budget_kw"])
            actions[ag.port] = ag.apply_budget(budget)
        return actions
