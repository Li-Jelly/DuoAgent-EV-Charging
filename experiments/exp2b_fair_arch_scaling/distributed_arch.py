"""Flat-Distributed architecture: local ADMM with peer-to-peer ring consensus.

Each ChargerAgent owns its own future-horizon charging variables x_i and solves
a local convex QP at every ADMM iteration. Agents exchange only messages over
a MessageBus (JSON-serialised); no agent calls the global LP kernel.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

EXP2_DIR = Path(__file__).resolve().parents[1] / "exp2_agent_architecture"
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))

from protocol import AllocationContext, LocalRequest, MessageBus  # noqa: E402
from agents import ChargerAgent  # noqa: E402


def _recv_one(bus: MessageBus, agent_id: str, expected_type: str, step: int):
    msgs = bus.receive(agent_id)
    for m in msgs:
        if m.get("type") == expected_type and int(m.get("step", -1)) == step:
            return m
    raise RuntimeError(f"{agent_id}: expected {expected_type} at step {step}, got {len(msgs)} messages")


class DistributedChargerAgent(ChargerAgent):
    """ChargerAgent with a local convex QP solver for its own horizon variables."""

    def __init__(self, agent_id: str, port: int, bus: MessageBus, ctx: AllocationContext,
                 rho: float, max_iter: int, tol: float) -> None:
        super().__init__(agent_id, port, bus, ctx)
        self.rho = float(rho)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.active = False
        self.T = 0
        self.L = 0
        self.x = np.zeros(0)
        self.y = np.zeros(0)
        self.u = np.zeros(0)
        self.a = np.zeros(0)
        self.residual = 0.0
        self.primal_residual = 0.0
        self.dual_residual = 0.0
        self.n_active = 1
        self._prepare = None
        self.prev_ev_key = None
        self.prev_x = None
        self.prev_u = None

    def reset(self) -> None:
        super().reset()
        self.active = False
        self.T = 0
        self.L = 0
        self.x = self.y = self.u = self.a = np.zeros(0)
        self.residual = 0.0
        self.primal_residual = 0.0
        self.dual_residual = 0.0
        self._prepare = None
        self.prev_ev_key = None
        self.prev_x = None
        self.prev_u = None

    def prepare_problem(self, step: int, T: int) -> bool:
        req = self.current_request
        if req is None or not req.connected:
            self.active = False
            return False
        dep = min(int(req.departure_step), int(self.ctx.simulation_length))
        L = dep - step
        if L <= 0:
            self.active = False
            return False
        need = max(0.0, float(req.desired_capacity_kwh) - float(req.current_capacity_kwh))
        maxp = min(float(req.max_ac_charge_power_kw), float(req.requested_kw), float(self.ctx.cs_max_power_kw))
        if need <= 1e-12 or maxp <= 1e-12:
            self.active = False
            return False
        dt = self.ctx.timescale_min / 60.0
        w = 100.0 + 0.01 / max(1, L)
        ts = np.arange(step, dep)
        prices = np.array([self.ctx.price_schedule[s] for s in ts], dtype=float)
        c = dt * (prices - w)
        self.L = L
        self.T = T
        self.maxp = maxp
        self.need = need
        self.dt = dt
        self.c = c
        ev_key = (int(req.arrival_step), int(req.departure_step))
        warm_x = np.zeros(T)
        warm_u = np.zeros(T)
        if self.prev_ev_key == ev_key and self.prev_x is not None:
            oldx = self.prev_x
            oldu = self.prev_u
            # shift plan left by one time step
            take = min(T, max(0, len(oldx) - 1))
            if take > 0:
                warm_x[:take] = oldx[1:1 + take]
            if oldu is not None:
                take_u = min(T, max(0, len(oldu) - 1))
                if take_u > 0:
                    warm_u[:take_u] = oldu[1:1 + take_u]
        self.x = warm_x
        self.y = warm_x.copy()
        self.u = warm_u
        self.a = np.zeros(T)
        self.residual = 0.0
        self.primal_residual = 0.0
        self.dual_residual = 0.0
        self.prev_ev_key = ev_key
        self.active = True
        return True

    def solve_local(self, target: np.ndarray) -> np.ndarray:
        """Solve min c^T x + rho/2 ||x - target||^2 s.t. box + energy cap."""
        L = self.L
        a = target[:L]
        c = self.c
        dt = self.dt
        maxp = self.maxp
        need = self.need
        rho = self.rho

        def eval_x(mu: float) -> np.ndarray:
            return np.clip(a - (c + mu * dt) / rho, 0.0, maxp)

        x0 = eval_x(0.0)
        if float(np.sum(x0)) * dt <= need + 1e-12:
            x = x0
        else:
            # Find a mu where all x are zero: mu >= max((rho*a - c)/dt)
            hi = float(np.max((rho * a - c) / dt)) if L else 0.0
            hi = max(0.0, hi) + 1e-9
            while float(np.sum(eval_x(hi))) * dt > need + 1e-12 and hi < 1e12:
                hi *= 2.0
            lo = 0.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if float(np.sum(eval_x(mid))) * dt > need:
                    lo = mid
                else:
                    hi = mid
            x = eval_x(hi)
        out = np.zeros(self.T)
        out[:L] = x
        return out

    def update_admm(self, total_a: np.ndarray, bvec: np.ndarray, n_active: int) -> None:
        self.n_active = n_active
        old_y = self.y.copy()
        excess = np.maximum(0.0, total_a - bvec)
        self.y = self.a - excess / max(1, n_active)
        self.u = self.u + self.x - self.y
        primal = float(np.max(np.abs(self.x - self.y))) if self.T else 0.0
        dual = float(self.rho * np.max(np.abs(self.y - old_y))) if self.T else 0.0
        self.primal_residual = primal
        self.dual_residual = dual
        self.residual = max(primal, dual)

    def set_rho(self, new_rho: float) -> None:
        old = self.rho
        if new_rho <= 0 or abs(new_rho - old) < 1e-12:
            return
        self.u = self.u * (old / new_rho)
        self.rho = float(new_rho)

    def finalize_action(self) -> float:
        if not self.active:
            self.current_budget_kw = 0.0
            self.current_action = 0.0
            self.prev_ev_key = None
            self.prev_x = None
            self.prev_u = None
            return 0.0
        budget = max(0.0, float(self.x[0]))
        action = min(1.0, budget / max(float(self.ctx.cs_max_power_kw), 1e-9))
        self.current_budget_kw = budget
        self.current_action = action
        self.prev_x = self.x.copy()
        self.prev_u = self.u.copy()
        self.decisions += 1
        return action


def ring_sum_vector(agents: List[DistributedChargerAgent], bus: MessageBus, step: int,
                    values: Dict[str, np.ndarray], msg_type: str = "admm_sum") -> Dict[str, np.ndarray]:
    """Peer-to-peer ring reduce + broadcast for a vector sum (no central node)."""
    n = len(agents)
    ordered = sorted(agents, key=lambda a: a.port)
    if n == 1:
        aid = ordered[0].agent_id
        return {aid: values[aid].copy()}
    totals: Dict[str, np.ndarray] = {}
    acc = values[ordered[0].agent_id].copy()
    for i in range(1, n):
        sender, recipient = ordered[i - 1], ordered[i]
        bus.send(sender.agent_id, recipient.agent_id, msg_type,
                 {"vec": [round(float(v), 8) for v in acc]}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type, step)
        acc = np.asarray(msg["payload"]["vec"], dtype=float) + values[recipient.agent_id]
    total = acc.copy()
    totals[ordered[-1].agent_id] = total.copy()
    for i in range(n - 1, 0, -1):
        sender, recipient = ordered[i], ordered[i - 1]
        bus.send(sender.agent_id, recipient.agent_id, msg_type + "_total",
                 {"vec": [round(float(v), 8) for v in total]}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type + "_total", step)
        totals[recipient.agent_id] = np.asarray(msg["payload"]["vec"], dtype=float)
    return totals


def ring_max_scalar(agents: List[DistributedChargerAgent], bus: MessageBus, step: int,
                    values: Dict[str, float], msg_type: str = "admm_residual") -> Dict[str, float]:
    n = len(agents)
    ordered = sorted(agents, key=lambda a: a.port)
    if n == 1:
        return {ordered[0].agent_id: float(values[ordered[0].agent_id])}
    totals: Dict[str, float] = {}
    acc = float(values[ordered[0].agent_id])
    for i in range(1, n):
        sender, recipient = ordered[i - 1], ordered[i]
        bus.send(sender.agent_id, recipient.agent_id, msg_type, {"value": acc}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type, step)
        acc = max(float(msg["payload"]["value"]), float(values[recipient.agent_id]))
    total = float(acc)
    totals[ordered[-1].agent_id] = total
    for i in range(n - 1, 0, -1):
        sender, recipient = ordered[i], ordered[i - 1]
        bus.send(sender.agent_id, recipient.agent_id, msg_type + "_total", {"value": total}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type + "_total", step)
        totals[recipient.agent_id] = float(msg["payload"]["value"])
    return totals


def ring_max_pair(agents: List[DistributedChargerAgent], bus: MessageBus, step: int,
                  values: Dict[str, tuple], msg_type: str = "admm_residual") -> Dict[str, tuple]:
    n = len(agents)
    ordered = sorted(agents, key=lambda a: a.port)
    if n == 1:
        return {ordered[0].agent_id: values[ordered[0].agent_id]}
    totals: Dict[str, tuple] = {}
    acc = values[ordered[0].agent_id]
    for i in range(1, n):
        sender, recipient = ordered[i - 1], ordered[i]
        bus.send(sender.agent_id, recipient.agent_id, msg_type,
                 {"p": float(acc[0]), "d": float(acc[1])}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type, step)
        own = values[ordered[i].agent_id]
        acc = (max(float(msg["payload"]["p"]), float(own[0])),
               max(float(msg["payload"]["d"]), float(own[1])))
    total = acc
    totals[ordered[-1].agent_id] = total
    for i in range(n - 1, 0, -1):
        sender, recipient = ordered[i], ordered[i - 1]
        bus.send(sender.agent_id, recipient.agent_id, msg_type + "_total",
                 {"p": float(total[0]), "d": float(total[1])}, step)
        msg = _recv_one(bus, recipient.agent_id, msg_type + "_total", step)
        totals[recipient.agent_id] = (float(msg["payload"]["p"]), float(msg["payload"]["d"]))
    return totals


class FlatDistributedArchitecture:
    """Flat peer-to-peer architecture using local ADMM negotiation (no global LP)."""
    name = "flat-distributed"

    def __init__(self, ctx: AllocationContext, rho: float = 0.5, max_iter: int = 300, tol: float = 1e-4) -> None:
        self.ctx = ctx
        self.bus = MessageBus()
        self.rho = float(rho)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.adaptive_rho = True
        self.rho_min = 0.05
        self.rho_max = 50.0
        self.n_agents = int(ctx.n_ports)
        self.charger_ids = [f"dist-charger-{i}" for i in range(ctx.n_ports)]
        self.chargers = [DistributedChargerAgent(cid, i, self.bus, ctx, self.rho, self.max_iter, self.tol)
                         for i, cid in enumerate(self.charger_ids)]
        self.kernel = None  # no global LP kernel
        self.last_step_stats = {}

    def reset(self) -> None:
        for a in self.chargers:
            a.reset()
        self.last_step_stats = {}

    def decide(self, env, failed_ports: Set[int] | None = None) -> np.ndarray:
        step = int(env.current_step)
        failed_ports = set(failed_ports or [])
        n_ports = int(self.ctx.n_ports)
        actions = np.zeros(n_ports)

        # local observation for healthy agents; failed agents output zero and do not join negotiation
        for ag in self.chargers:
            if ag.port in failed_ports:
                ag.current_request = None
                ag.active = False
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
                continue
            ag.observe(env)

        participants = []
        for ag in self.chargers:
            if ag.port in failed_ports:
                continue
            if ag.current_request is not None and ag.current_request.connected:
                participants.append(ag)

        # only EVs with remaining demand and positive max power participate
        prepared = []
        for ag in participants:
            req = ag.current_request
            dep = min(int(req.departure_step), int(self.ctx.simulation_length))
            need = max(0.0, float(req.desired_capacity_kwh) - float(req.current_capacity_kwh))
            maxp = min(float(req.max_ac_charge_power_kw), float(req.requested_kw), float(self.ctx.cs_max_power_kw))
            if dep > step and need > 1e-12 and maxp > 1e-12:
                prepared.append(ag)
        participants = prepared
        if not participants:
            for ag in self.chargers:
                if ag.port not in failed_ports:
                    ag.current_budget_kw = 0.0
                    ag.current_action = 0.0
            self.last_step_stats = {
                "optimizer_iterations": 0, "admm_converged": True, "final_residual": 0.0,
                "local_compute_time_s": 0.0, "admm_participants": 0,
            }
            return actions

        T = max(min(int(ag.current_request.departure_step), int(self.ctx.simulation_length)) - step
                for ag in participants)
        original_participants = list(participants)
        for ag in participants:
            ag.prepare_problem(step, T)
        participants = [ag for ag in participants if ag.active]
        active_ids = {ag.agent_id for ag in participants}
        for ag in original_participants:
            if ag.agent_id not in active_ids:
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
        if not participants:
            self.last_step_stats = {
                "optimizer_iterations": 0, "admm_converged": True, "final_residual": 0.0,
                "local_compute_time_s": 0.0, "admm_participants": 0,
            }
            return actions

        n_active = len(participants)
        bvec = np.full(T, max(0.0, float(self.ctx.transformer_limit_kw) - 0.01))
        local_time = 0.0
        converged = False
        final_res = float("inf")
        iters = 0
        for it in range(1, self.max_iter + 1):
            iters = it
            for ag in participants:
                t0 = time.perf_counter()
                ag.x = ag.solve_local(ag.y - ag.u)
                local_time += time.perf_counter() - t0
                ag.a = ag.x + ag.u
            vals = {ag.agent_id: ag.a for ag in participants}
            totals = ring_sum_vector(participants, self.bus, step, vals, "admm_sum")
            for ag in participants:
                t0 = time.perf_counter()
                ag.update_admm(totals[ag.agent_id], bvec, n_active)
                local_time += time.perf_counter() - t0
            pair_vals = {ag.agent_id: (ag.primal_residual, ag.dual_residual) for ag in participants}
            max_pair = ring_max_pair(participants, self.bus, step, pair_vals, "admm_residual")
            gp, gd = max_pair[participants[0].agent_id]
            final_res = max(gp, gd)
            if final_res <= self.tol:
                converged = True
                break
            if self.adaptive_rho:
                factor = 1.0
                if gp > 10.0 * gd:
                    factor = 2.0
                elif gd > 10.0 * gp:
                    factor = 0.5
                if factor != 1.0:
                    new_rho = min(self.rho_max, max(self.rho_min, participants[0].rho * factor))
                    for ag in participants:
                        ag.set_rho(new_rho)

        for ag in self.chargers:
            if ag.agent_id not in active_ids:
                ag.current_budget_kw = 0.0
                ag.current_action = 0.0
        for ag in participants:
            actions[ag.port] = ag.finalize_action()
        self.last_step_stats = {
            "optimizer_iterations": iters,
            "admm_converged": bool(converged),
            "final_residual": float(final_res),
            "local_compute_time_s": float(local_time),
            "admm_participants": int(n_active),
            "admm_T": int(T),
        }
        return actions
