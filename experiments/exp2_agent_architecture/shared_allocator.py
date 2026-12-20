"""Shared receding-horizon LP allocation kernel and safety layer.

Both agent architectures call `SharedAllocationKernel.allocate` with the same
local requests and public station context, so the underlying power allocation
algorithm is identical. The kernel is adapted from the exp1 RH-LP baseline,
using only currently connected vehicles (myopic active-EV horizon), because
Charger Agents observe local vehicle/charger state only.
"""
from __future__ import annotations

import math
import time
from typing import Any, List

import numpy as np

from protocol import AllocationContext, AllocationResult, LocalRequest


class SharedAllocationKernel:
    def __init__(self) -> None:
        self.calls = 0
        self.failures = 0
        self.total_solve_time_s = 0.0

    def allocate(self, requests: List[LocalRequest], ctx: AllocationContext, step: int) -> AllocationResult:
        from scipy.optimize import linprog

        t0 = time.perf_counter()
        self.calls += 1
        n_ports = int(ctx.n_ports)
        actions = [0.0] * n_ports
        budgets = [0.0] * n_ports
        dt_h = ctx.timescale_min / 60.0
        limit = max(0.0, float(ctx.transformer_limit_kw) - 0.01)

        active = []
        for req in requests:
            if not req.connected:
                continue
            if req.departure_step is None:
                continue
            dep = min(int(req.departure_step), int(ctx.simulation_length))
            if dep <= step:
                continue
            need = max(0.0, float(req.desired_capacity_kwh) - float(req.current_capacity_kwh))
            if need <= 1e-9:
                continue
            max_p = min(float(req.max_ac_charge_power_kw), float(req.requested_kw), float(ctx.cs_max_power_kw))
            if max_p <= 1e-9:
                continue
            active.append((req, dep, need, max_p))

        n_vars = 0
        status = "no_demand"
        if active:
            var_req = []
            var_step = []
            bounds = []
            c = []
            ev_vars = {}
            for i, (req, dep, need, max_p) in enumerate(active):
                remaining_steps = max(1, dep - step)
                weight = 100.0 + 0.01 / remaining_steps
                for s in range(step, dep):
                    j = len(var_req)
                    var_req.append(i)
                    var_step.append(s)
                    bounds.append((0.0, max_p))
                    price = float(ctx.price_schedule[s]) if s < len(ctx.price_schedule) else 0.0
                    c.append(dt_h * (price - weight))
                    ev_vars.setdefault(i, []).append(j)
            n_vars = len(var_req)
            n_future = int(ctx.simulation_length) - step
            n_rows = n_future + len(active)
            A = np.zeros((n_rows, n_vars))
            b = np.zeros(n_rows)
            for s in range(step, int(ctx.simulation_length)):
                b[s - step] = limit
            for j, s in enumerate(var_step):
                A[s - step, j] = 1.0
            row = n_future
            for i, (req, dep, need, max_p) in enumerate(active):
                for j in ev_vars.get(i, []):
                    A[row, j] = dt_h
                b[row] = need
                row += 1
            res = linprog(c=np.asarray(c), A_ub=A, b_ub=b, bounds=bounds, method="highs")
            if res.success:
                status = "optimal"
                for i, (req, dep, need, max_p) in enumerate(active):
                    js = ev_vars.get(i, [])
                    # current-step variable for this EV
                    j0 = None
                    for j in js:
                        if var_step[j] == step:
                            j0 = j
                            break
                    if j0 is not None:
                        p = max(0.0, float(res.x[j0]))
                        budgets[req.port] = p
                        actions[req.port] = min(1.0, p / max(ctx.cs_max_power_kw, 1e-9))
            else:
                status = f"failed:{res.message}"
                self.failures += 1

        solve_time = time.perf_counter() - t0
        self.total_solve_time_s += solve_time
        return AllocationResult(actions=actions, budgets_kw=budgets, solve_time_s=solve_time,
                                status=status, n_vars=n_vars)


def normalize_actions(actions):
    a = np.asarray(actions, dtype=float).copy()
    total = float(a.sum())
    if total > 1:
        a = a / total
    elif total < -1:
        a = -a / total
    return a


def predict_station_power(env, actions) -> float:
    cs = env.charging_stations[0]
    a = normalize_actions(actions)
    total = 0.0
    dt_h = env.timescale / 60.0
    for i, act in enumerate(a):
        if i >= len(cs.evs_connected):
            break
        ev = cs.evs_connected[i]
        if ev is None or act <= 0:
            continue
        p = float(act) * cs.get_max_power()
        p = min(p, float(ev.max_ac_charge_power))
        rem = max(0.0, float(ev.battery_capacity) - float(ev.current_capacity))
        p = min(p, rem / dt_h)
        total += p
    return float(total)


def transformer_available_kw(env) -> float:
    tr = env.transformers[0]
    s = env.current_step
    return max(0.0, float(tr.max_power[s]) - float(tr.inflexible_load[s]) - float(tr.solar_power[s]))


def apply_power_limit(env, actions):
    raw = np.asarray(actions, dtype=float).reshape(-1).copy()
    if raw.shape[0] != env.number_of_ports:
        raise ValueError(f"Expected {env.number_of_ports} actions, got {raw.shape[0]}")
    raw = normalize_actions(raw)
    raw_power = predict_station_power(env, raw)
    limit = transformer_available_kw(env)
    projected = False
    safe = raw
    if raw_power > limit + 1e-9 and raw_power > 0:
        target = max(0.0, limit - 0.01)
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if predict_station_power(env, raw * mid) <= target:
                lo = mid
            else:
                hi = mid
        safe = raw * lo
        projected = True
    return safe, raw_power, limit, projected
