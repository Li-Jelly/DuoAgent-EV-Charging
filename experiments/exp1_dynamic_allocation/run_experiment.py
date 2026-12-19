#!/usr/bin/env python3
"""Preliminary experiment 1: single-station EV charging scheduling baselines.

Uses the EV2Gym platform (official version) with one charging station (5 ports),
~10 EVs and an 8 kW transformer power limit. Strategies:
  - Round Robin (EV2Gym built-in heuristic)
  - ALAP (EV2Gym ChargeAsLateAsPossible)
  - RH-LP (our receding-horizon linear-programming optimizer, because EV2Gym's
    built-in MPC baselines require one port per charging station and fail here)
A safety layer enforces the 8 kW transformer limit for every strategy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--ev2gym-root", default=os.environ.get("EV2GYM_ROOT", "/home/ljj/sim-validation/EV2Gym"))
    p.add_argument("--config", default=str(here / "config.yaml"))
    p.add_argument("--outdir", default=str(here))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--strategies", default="RoundRobin,ALAP,RH-LP")
    return p.parse_args()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ev_key(ev) -> tuple:
    return (
        int(ev.time_of_arrival),
        int(ev.time_of_departure),
        round(float(ev.battery_capacity_at_arrival), 4),
    )


def normalize_actions(actions: np.ndarray) -> np.ndarray:
    """Mirror EV_Charger.step normalization (per charging station)."""
    a = np.asarray(actions, dtype=float).copy()
    total = float(a.sum())
    if total > 1:
        a = a / total
    elif total < -1:
        a = -a / total
    return a


def predict_station_power(env, actions: np.ndarray) -> float:
    """Predict station power (kW) for normalized actions, respecting EV limits."""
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
        rem_kwh = max(0.0, float(ev.battery_capacity) - float(ev.current_capacity))
        p = min(p, rem_kwh / dt_h)
        total += p
    return float(total)


def transformer_available_kw(env) -> float:
    tr = env.transformers[0]
    s = env.current_step
    return max(0.0, float(tr.max_power[s]) - float(tr.inflexible_load[s]) - float(tr.solar_power[s]))


def apply_power_limit(env, actions: np.ndarray):
    """Safety layer: project station actions so the transformer limit is respected."""
    raw = np.asarray(actions, dtype=float).reshape(-1).copy()
    if raw.shape[0] != env.number_of_ports:
        raise ValueError(f"Expected {env.number_of_ports} actions, got {raw.shape[0]}")
    raw = normalize_actions(raw)
    raw_power = predict_station_power(env, raw)
    limit = transformer_available_kw(env)
    projected = False
    safe = raw
    if raw_power > limit + 1e-9 and raw_power > 0:
        # Bisection on a common scale factor, because EV-level max-power caps
        # make actual power a piecewise-linear (saturating) function of actions.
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


class RHLPController:
    """Receding-horizon LP optimizing energy delivery with urgency weights.

    Variables: p[e, s] (kW) for each EV e and future step s while it is present.
    Constraints: station power <= transformer limit at every step; total energy
    per EV <= its remaining requested energy. Objective: maximize delivered
    energy (urgency-weighted) and prefer lower electricity prices.
    """

    name = "RH-LP"

    def __init__(self, env):
        from scipy.optimize import linprog  # noqa: F401 (verify dependency)

        self.env = env
        self.profiles = list(env.EVs_profiles)
        self.keys = [ev_key(p) for p in self.profiles]
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.cs_max_power = float(env.charging_stations[0].get_max_power())
        self.dt_h = env.timescale / 60.0
        self.total_decision_time = 0.0
        self.solve_calls = 0
        self.lp_failures = 0

    def get_action(self, env) -> np.ndarray:
        from scipy.optimize import linprog

        t_start = time.perf_counter()
        t = int(env.current_step)
        steps = int(env.simulation_length)
        cs = env.charging_stations[0]
        n_ports = int(cs.n_ports)

        spawned = {}
        for ev in env.EVs:
            spawned[ev_key(ev)] = ev

        active_idx = {}
        for port, ev in enumerate(cs.evs_connected):
            if ev is not None:
                idx = self.key_to_idx.get(ev_key(ev))
                if idx is not None:
                    active_idx[port] = idx

        var_e, var_s, bounds, c = [], [], [], []
        ev_vars = {}
        for i, prof in enumerate(self.profiles):
            arr = int(prof.time_of_arrival)
            dep = min(int(prof.time_of_departure), steps)
            if dep <= t:
                continue
            start = max(t, arr)
            if start >= dep:
                continue
            if arr <= t:
                ev = spawned.get(self.keys[i])
                cur = float(ev.current_capacity) if ev is not None else float(prof.battery_capacity_at_arrival)
            else:
                cur = float(prof.battery_capacity_at_arrival)
            need = max(0.0, float(prof.desired_capacity) - cur)
            if need <= 1e-9:
                continue
            max_p = min(float(prof.max_ac_charge_power), self.cs_max_power)
            remaining_steps = max(1, dep - start)
            weight = 100.0 + 0.01 / remaining_steps
            for s in range(start, dep):
                j = len(var_e)
                var_e.append(i)
                var_s.append(s)
                bounds.append((0.0, max_p))
                price = float(env.charge_prices[0, s])
                c.append(self.dt_h * (price - weight))
                ev_vars.setdefault(i, []).append((j, need))

        if not var_e:
            self.total_decision_time += time.perf_counter() - t_start
            return np.zeros(n_ports)

        n_vars = len(var_e)
        n_rows = steps + len(ev_vars)
        A = np.zeros((n_rows, n_vars))
        b = np.zeros(n_rows)
        # station power constraints per future step
        tr = env.transformers[0]
        for s in range(t, steps):
            limit = max(0.0, float(tr.max_power[s]) - float(tr.inflexible_load[s]) - float(tr.solar_power[s]))
            b[s] = max(0.0, limit - 0.01)
        for j, s in enumerate(var_s):
            A[s, j] = 1.0
        # per-EV energy constraints
        row = steps
        for i, pairs in ev_vars.items():
            need = max(pair[1] for pair in pairs)
            for j in [pair[0] for pair in pairs]:
                A[row, j] = self.dt_h
            b[row] = need
            row += 1

        res = linprog(c=np.asarray(c), A_ub=A, b_ub=b, bounds=bounds, method="highs")
        self.solve_calls += 1
        actions = np.zeros(n_ports)
        if not res.success:
            self.lp_failures += 1
        else:
            var_lookup = {(var_e[j], var_s[j]): j for j in range(n_vars)}
            for port, idx in active_idx.items():
                j = var_lookup.get((idx, t))
                if j is not None:
                    actions[port] = max(0.0, float(res.x[j])) / self.cs_max_power
        actions = np.clip(actions, 0.0, 1.0)
        self.total_decision_time += time.perf_counter() - t_start
        return actions


def get_agent(strategy: str, env):
    from ev2gym.baselines.heuristics import ChargeAsLateAsPossible, RoundRobin

    if strategy == "RoundRobin":
        return RoundRobin(env, verbose=False)
    if strategy == "ALAP":
        return ChargeAsLateAsPossible(verbose=False)
    if strategy == "RH-LP":
        return RHLPController(env)
    raise ValueError(f"Unknown strategy {strategy}")


def run_strategy(strategy: str, config_path: Path, ev2gym_root: Path, seed: int):
    from ev2gym.models.ev2gym_env import EV2Gym

    wall0 = time.perf_counter()
    env = EV2Gym(config_file=str(config_path), seed=seed, save_replay=False,
                 save_plots=False, verbose=False)
    state, _ = env.reset(seed=seed)
    cs = env.charging_stations[0]
    tr = env.transformers[0]
    profiles = list(env.EVs_profiles)
    scenario_sig = [(int(e.time_of_arrival), int(e.time_of_departure),
                     round(float(e.battery_capacity_at_arrival), 4)) for e in profiles]

    agent = get_agent(strategy, env)
    rows = []
    total_decision = 0.0
    total_filter = 0.0
    total_step = 0.0
    max_decision = 0.0
    projection_steps = 0
    violation_steps = 0
    peak_power = 0.0
    peak_limit = 0.0
    n_ports = int(cs.n_ports)
    dt_h = env.timescale / 60.0

    for _ in range(env.simulation_length):
        t = int(env.current_step)
        limit = transformer_available_kw(env)
        evs_before = [cs.evs_connected[i] for i in range(n_ports)]
        n_connected = sum(e is not None for e in evs_before)

        t_dec0 = time.perf_counter()
        raw_action = np.asarray(agent.get_action(env), dtype=float).reshape(-1)
        decision_s = time.perf_counter() - t_dec0

        t_f0 = time.perf_counter()
        safe_action, raw_power, limit, projected = apply_power_limit(env, raw_action)
        filter_s = time.perf_counter() - t_f0

        t_s0 = time.perf_counter()
        obs, reward, done, truncated, stats = env.step(safe_action)
        step_s = time.perf_counter() - t_s0

        power = float(cs.current_power_output)
        violation = power > limit + 1e-3
        if violation:
            violation_steps += 1
        if projected:
            projection_steps += 1
        peak_power = max(peak_power, power)
        peak_limit = max(peak_limit, limit)
        n_charging = sum(e is not None and abs(float(e.actual_current)) > 1e-9 for e in evs_before)

        rows.append({
            "strategy": strategy,
            "step": t,
            "n_connected": n_connected,
            "n_charging": n_charging,
            "station_power_kw": round(power, 6),
            "transformer_limit_kw": round(limit, 6),
            "raw_requested_power_kw": round(float(raw_power), 6),
            "safety_projected": int(projected),
            "constraint_violation": int(violation),
            "served_energy_step_kwh": round(power * dt_h, 6),
            "decision_time_ms": round(decision_s * 1000.0, 6),
            "filter_time_ms": round(filter_s * 1000.0, 6),
            "step_time_ms": round(step_s * 1000.0, 6),
        })
        total_decision += decision_s
        total_filter += filter_s
        total_step += step_s
        max_decision = max(max_decision, decision_s)
        if done or truncated:
            break

    # requested and delivered energy
    requested_kwh = sum(max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival)) for p in profiles)
    spawned_by_key = {ev_key(ev): ev for ev in env.EVs}
    delivered_kwh = 0.0
    deltas = []
    for p in profiles:
        ev = spawned_by_key.get(ev_key(p))
        if ev is None:
            deltas.append(0.0)
            continue
        d = max(0.0, float(ev.current_capacity) - float(ev.battery_capacity_at_arrival))
        deltas.append(d)
        delivered_kwh += d
    unmet_kwh = max(0.0, requested_kwh - delivered_kwh)
    satisfaction = delivered_kwh / requested_kwh if requested_kwh > 0 else float("nan")
    # compute fully-satisfied count cleanly
    n_fully = 0
    for i, p in enumerate(profiles):
        req = max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival))
        if deltas[i] >= req - 1e-3:
            n_fully += 1
    port_steps = max(1, len(rows) * n_ports)
    port_charging_util = sum(r["n_charging"] for r in rows) / port_steps
    port_occupancy = sum(r["n_connected"] for r in rows) / port_steps
    total_wall = time.perf_counter() - wall0

    summary = {
        "strategy": strategy,
        "status": "ok",
        "n_ev_profiles": len(profiles),
        "n_ev_spawned": len(env.EVs),
        "n_ev_fully_satisfied": n_fully,
        "requested_energy_kwh": round(requested_kwh, 4),
        "delivered_energy_kwh": round(delivered_kwh, 4),
        "demand_satisfaction_rate": round(satisfaction, 4),
        "unmet_energy_kwh": round(unmet_kwh, 4),
        "peak_power_kw": round(peak_power, 4),
        "transformer_limit_kw": round(peak_limit, 4),
        "port_utilization": round(port_charging_util, 4),
        "port_occupancy_rate": round(port_occupancy, 4),
        "constraint_violation_steps": violation_steps,
        "safety_projection_steps": projection_steps,
        "mean_decision_time_ms": round((total_decision / max(1, len(rows))) * 1000.0, 4),
        "max_decision_time_ms": round(max_decision * 1000.0, 4),
        "total_decision_time_s": round(total_decision, 4),
        "total_filter_time_s": round(total_filter, 4),
        "total_algorithm_time_s": round(total_decision + total_filter, 4),
        "total_env_step_time_s": round(total_step, 4),
        "total_run_time_s": round(total_wall, 4),
        "steps": len(rows),
    }
    if not isinstance(stats, dict):
        stats = {}
    meta = {
        "scenario_signature": scenario_sig,
        "requested_kwh": requested_kwh,
        "delivered_per_ev_kwh": deltas,
        "cs_max_power_kw": float(cs.get_max_power()),
        "n_ports": n_ports,
        "final_stats": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in stats.items()} if isinstance(stats, dict) else {},
    }
    return summary, rows, meta


def attempt_platform_mpc(config_path: Path, seed: int):
    from ev2gym.models.ev2gym_env import EV2Gym

    attempts = []
    classes = []
    try:
        from ev2gym.baselines.mpc.eMPC import eMPC_G2V
        classes.append(("eMPC_G2V", eMPC_G2V))
    except Exception as e:  # pragma: no cover
        attempts.append({"class": "eMPC_G2V", "status": "import_error", "error": f"{type(e).__name__}: {e}"})
    try:
        from ev2gym.baselines.mpc.ocmf_mpc import OCMF_G2V
        classes.append(("OCMF_G2V", OCMF_G2V))
    except Exception as e:  # pragma: no cover
        attempts.append({"class": "OCMF_G2V", "status": "import_error", "error": f"{type(e).__name__}: {e}"})
    env = EV2Gym(config_file=str(config_path), seed=seed, save_replay=False,
                 save_plots=False, verbose=False)
    env.reset(seed=seed)
    for name, cls in classes:
        try:
            cls(env, control_horizon=10, verbose=False)
            attempts.append({"class": name, "status": "init_ok", "error": None})
        except Exception as e:
            attempts.append({"class": name, "status": "failed", "error": f"{type(e).__name__}: {e}"})
    return attempts


def write_plots(summary_rows, raw_rows, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["strategy"] for r in summary_rows]
    metrics = [
        ("demand_satisfaction_rate", "Demand satisfaction rate", "rate", False),
        ("unmet_energy_kwh", "Unmet energy (kWh)", "kWh", False),
        ("peak_power_kw", "Peak station power (kW)", "kW", False),
        ("port_utilization", "Port utilization (charging fraction)", "fraction", False),
        ("constraint_violation_steps", "Power-limit violations (steps)", "steps", False),
        ("total_algorithm_time_s", "Algorithm time (s)", "s", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (key, title, unit, logy) in zip(axes.flat, metrics):
        vals = [float(r[key]) for r in summary_rows]
        bars = ax.bar(names, vals)
        ax.set_title(title)
        ax.set_ylabel(unit)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(1e-4, min(v for v in vals if v > 0) * 0.5) if any(v > 0 for v in vals) else 1e-4)
        if key == "constraint_violation_steps":
            ax.set_ylim(0, max(1.0, max(vals) * 1.2))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3g}", ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Exp1 preliminary: single-station EV charging strategies (EV2Gym, seed=0)")
    fig.tight_layout()
    fig.savefig(outdir / "strategy_comparison.png", dpi=150)
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(10, 5))
    for name in names:
        rows = [r for r in raw_rows if r["strategy"] == name]
        ax.plot([r["step"] for r in rows], [r["station_power_kw"] for r in rows], label=name)
    if raw_rows:
        ax.axhline(raw_rows[0]["transformer_limit_kw"], color="black", linestyle="--", label="Transformer limit")
    ax.set_xlabel("Step (15 min)")
    ax.set_ylabel("Station power (kW)")
    ax.set_title("Station power over time")
    ax.legend()
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(outdir / "power_profile.png", dpi=150)
    plt.close(fig2)


def main():
    args = parse_args()
    ev2gym_root = Path(args.ev2gym_root).resolve()
    config_path = Path(args.config).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(config_path.read_text())
    seed = args.seed if args.seed is not None else int(cfg.get("experiment", {}).get("seed", 0))
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]

    if not ev2gym_root.exists():
        raise SystemExit(f"EV2Gym root not found: {ev2gym_root}")
    os.chdir(ev2gym_root)
    import ev2gym

    print(f"EV2Gym root: {ev2gym_root}; version: {getattr(ev2gym, '__version__', 'unknown')}; seed: {seed}", flush=True)
    attempts = attempt_platform_mpc(config_path, seed)
    print("Platform MPC attempts:", json.dumps(attempts, ensure_ascii=False), flush=True)

    summaries, raw_rows, metas = [], [], {}
    for name in strategies:
        print(f"Running {name} ...", flush=True)
        summary, rows, meta = run_strategy(name, config_path, ev2gym_root, seed)
        print("  ", json.dumps({k: summary[k] for k in ("delivered_energy_kwh", "demand_satisfaction_rate", "unmet_energy_kwh", "peak_power_kw", "port_utilization", "constraint_violation_steps", "total_algorithm_time_s")}, ensure_ascii=False), flush=True)
        summaries.append(summary)
        raw_rows.extend(rows)
        metas[name] = meta

    # validate identical scenario across strategies
    sigs = {name: metas[name]["scenario_signature"] for name in metas}
    if len(set(json.dumps(v) for v in sigs.values())) > 1:
        raise RuntimeError("Scenario mismatch across strategies!")

    raw_fields = list(raw_rows[0].keys())
    with open(outdir / "raw_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields)
        w.writeheader()
        w.writerows(raw_rows)

    summary_fields = list(summaries[0].keys())
    with open(outdir / "metrics_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(summaries)

    write_plots(summaries, raw_rows, outdir)

    # platform / package metadata
    try:
        commit = subprocess.check_output(["git", "-C", str(ev2gym_root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    import numpy, pandas, scipy
    metadata = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "python": sys.version,
        "ev2gym_root": str(ev2gym_root),
        "ev2gym_version": getattr(ev2gym, "__version__", "unknown"),
        "ev2gym_commit": commit,
        "versions": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "gymnasium": __import__("gymnasium").__version__,
        },
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "seed": seed,
        "strategies": strategies,
        "platform_mpc_attempts": attempts,
        "scenario_signature": sigs[strategies[0]],
        "scenario_identical_across_strategies": True,
        "notes": {
            "constraint": "Transformer limit enforced by safety layer for all strategies; violation count after stepping must be 0.",
            "mpc": "EV2Gym built-in MPC baselines require one port per charging station; this scenario uses one station with 5 ports, so they fail at init. RH-LP is the optimization baseline.",
            "afap": "ChargeAsFastAsPossible is not used as a valid constrained baseline.",
        },
        "per_strategy_meta": metas,
    }
    (outdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print("Done. Summary:", json.dumps(summaries, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
