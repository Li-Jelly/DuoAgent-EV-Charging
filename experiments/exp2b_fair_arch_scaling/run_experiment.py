#!/usr/bin/env python3
"""Fair multi-agent architecture comparison across station scales.

Architectures: flat-naive (existing exp2 FlatArchitecture), hierarchical
(existing exp2 HierarchicalArchitecture), flat-distributed (local ADMM with
peer-to-peer ring messaging). Uses scaled versions of the exp1 EV2Gym scenario.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXP2_DIR = HERE.parent / "exp2_agent_architecture"
for p in (str(HERE), str(EXP2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from protocol import AllocationContext  # noqa: E402
from shared_allocator import apply_power_limit, transformer_available_kw  # noqa: E402
from distributed_arch import FlatDistributedArchitecture  # noqa: E402
from fair_architectures import FaultTolerantFlatNaive, FaultTolerantHierarchical  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ev2gym-root", default=os.environ.get("EV2GYM_ROOT", "/home/ljj/sim-validation/EV2Gym"))
    p.add_argument("--base-config", default=str(HERE.parent / "exp1_dynamic_allocation" / "config.yaml"))
    p.add_argument("--outdir", default=str(HERE))
    p.add_argument("--scales", default="5,10,20,40")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--architectures", default="flat-naive,flat-distributed,hierarchical")
    p.add_argument("--experiment", choices=["main", "failure", "both"], default="main")
    p.add_argument("--failure-step", type=int, default=48)
    return p.parse_args()


def ev_key(ev):
    return (int(ev.time_of_arrival), int(ev.time_of_departure), round(float(ev.battery_capacity_at_arrival), 4))


def scenario_signature(env):
    return [[int(e.time_of_arrival), int(e.time_of_departure), round(float(e.battery_capacity_at_arrival), 4)]
            for e in env.EVs_profiles]


def make_scaled_config(base_cfg: dict, n_ports: int) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["number_of_ports_per_cs"] = int(n_ports)
    cfg["transformer"] = {"max_power": 1.6 * n_ports}
    cfg["charging_station"] = dict(cfg["charging_station"], max_charge_current=6.4 * n_ports)
    cfg.setdefault("experiment", {})
    cfg["experiment"] = dict(cfg["experiment"], name=f"exp2b_ports_{n_ports}", n_ports=int(n_ports),
                             transformer_kw=1.6 * n_ports, station_max_current_a=6.4 * n_ports)
    return cfg


def build_context(env) -> AllocationContext:
    return AllocationContext(
        simulation_length=int(env.simulation_length),
        timescale_min=float(env.timescale),
        cs_max_power_kw=float(env.charging_stations[0].get_max_power()),
        # leave 0.04 kW extra headroom so kernel/safety prediction margins absorb EV2Gym rounding
        transformer_limit_kw=float(env.transformers[0].max_power[0]) - 0.04,
        price_schedule=[float(env.charge_prices[0, s]) for s in range(int(env.simulation_length))],
        n_ports=int(env.number_of_ports),
    )


def make_arch(name: str, ctx: AllocationContext):
    if name == "flat-naive":
        return FaultTolerantFlatNaive(ctx)
    if name == "hierarchical":
        return FaultTolerantHierarchical(ctx)
    if name == "flat-distributed":
        return FlatDistributedArchitecture(ctx, rho=1.0, max_iter=300, tol=1e-2)
    raise ValueError(name)


def decode_list(s):
    try:
        return json.loads(s)
    except Exception:
        return []


def call_decide(arch, name, env, failed_ports, manager_failed):
    if name == "hierarchical":
        return arch.decide(env, failed_ports=failed_ports, manager_failed=manager_failed)
    if name == "flat-naive":
        return arch.decide(env, failed_ports=failed_ports)
    # flat-distributed ignores manager failure; manager_failed is N/A
    return arch.decide(env, failed_ports=failed_ports)


def run_one(arch_name: str, seed: int, n_ports: int, config_path: Path, ev2gym_root: Path,
            failure_mode: str = "none", failure_step: int = 48):
    from ev2gym.models.ev2gym_env import EV2Gym

    wall0 = time.perf_counter()
    env = EV2Gym(config_file=str(config_path), seed=seed, save_replay=False,
                 save_plots=False, verbose=False)
    env.reset(seed=seed)
    ctx = build_context(env)
    arch = make_arch(arch_name, ctx)
    profiles = list(env.EVs_profiles)
    sig = scenario_signature(env)
    cs = env.charging_stations[0]
    n_ports_env = int(cs.n_ports)
    dt_h = env.timescale / 60.0

    failed_ports = set()
    failed_port = None
    manager_failed = False
    rows = []
    total_decision = 0.0
    total_local = 0.0
    total_env = 0.0
    total_filter = 0.0
    prev_msgs = 0
    prev_bytes = 0
    prev_kernel_calls = 0
    prev_kernel_time = 0.0
    peak_power = 0.0
    peak_limit = 0.0
    violation_steps = 0
    projection_steps = 0
    total_iters = 0
    admm_iters = 0
    exact_lp_calls_total = 0
    max_iter_hit_steps = 0
    admm_converged_steps = 0
    admm_steps = 0
    final_residuals = []
    action_hash = hashlib.sha256()

    for _ in range(int(env.simulation_length)):
        step = int(env.current_step)
        limit = transformer_available_kw(env)
        evs_before = [cs.evs_connected[i] for i in range(n_ports_env)]
        n_connected = sum(e is not None for e in evs_before)

        if failure_mode == "charger" and step >= failure_step and not failed_ports:
            active_ports = [i for i, e in enumerate(evs_before) if e is not None]
            failed_port = active_ports[0] if active_ports else 0
            failed_ports = {int(failed_port)}
        if failure_mode == "manager" and step >= failure_step:
            manager_failed = True

        prev_kernel_calls = arch.kernel.calls if getattr(arch, "kernel", None) is not None else 0
        prev_kernel_time = arch.kernel.total_solve_time_s if getattr(arch, "kernel", None) is not None else 0.0

        t0 = time.perf_counter()
        raw_actions = np.asarray(call_decide(arch, arch_name, env, failed_ports, manager_failed), dtype=float).reshape(-1)
        decision_s = time.perf_counter() - t0
        action_hash.update(json.dumps([round(float(x), 8) for x in raw_actions], separators=(",", ":")).encode())

        msgs_delta = arch.bus.count_total - prev_msgs
        bytes_delta = arch.bus.bytes_total - prev_bytes
        prev_msgs = arch.bus.count_total
        prev_bytes = arch.bus.bytes_total

        if getattr(arch, "kernel", None) is not None:
            exact_calls = arch.kernel.calls - prev_kernel_calls
            local_time_s = arch.kernel.total_solve_time_s - prev_kernel_time
            optimizer_iters = exact_calls
            admm_it = 0
            converged = True
            final_res = None
            admm_participants = 0
        else:
            st = arch.last_step_stats
            exact_calls = 0
            local_time_s = float(st.get("local_compute_time_s", 0.0))
            admm_it = int(st.get("optimizer_iterations", 0))
            optimizer_iters = admm_it
            converged = bool(st.get("admm_converged", True))
            final_res = float(st.get("final_residual", 0.0))
            admm_participants = int(st.get("admm_participants", 0))
            if admm_participants > 0:
                admm_steps += 1
                if converged:
                    admm_converged_steps += 1
                else:
                    max_iter_hit_steps += 1
                final_residuals.append(final_res)
        total_iters += optimizer_iters
        admm_iters += admm_it
        exact_lp_calls_total += exact_calls

        tf0 = time.perf_counter()
        safe_actions, raw_power, limit, projected = apply_power_limit(env, raw_actions)
        filter_s = time.perf_counter() - tf0

        ts0 = time.perf_counter()
        obs, reward, done, truncated, stats = env.step(safe_actions)
        env_s = time.perf_counter() - ts0

        power = float(cs.current_power_output)
        violation = power > limit + 1e-3
        if violation:
            violation_steps += 1
        if projected:
            projection_steps += 1
        peak_power = max(peak_power, power)
        peak_limit = max(peak_limit, limit)
        n_charging = sum(e is not None and abs(float(e.actual_current)) > 1e-9 for e in evs_before)

        port_requests = []
        port_budgets = []
        port_socs = []
        for i in range(n_ports_env):
            ag = arch.chargers[i]
            req = ag.current_request
            port_requests.append(round(float(req.requested_kw), 6) if req is not None and req.connected else 0.0)
            port_budgets.append(round(float(ag.current_budget_kw), 6))
            port_socs.append(round(float(req.soc), 6) if req is not None and req.connected else None)
        port_actions = [round(float(x), 8) for x in raw_actions]
        port_safe_actions = [round(float(x), 8) for x in safe_actions]

        rows.append({
            "architecture": arch_name,
            "scale_ports": n_ports,
            "seed": seed,
            "step": step,
            "n_agents": int(getattr(arch, "n_agents", n_ports_env + 1)),
            "n_connected": int(n_connected),
            "n_charging": int(n_charging),
            "station_power_kw": round(power, 6),
            "transformer_limit_kw": round(limit, 6),
            "raw_requested_power_kw": round(float(raw_power), 6),
            "safety_projected": int(projected),
            "constraint_violation": int(violation),
            "served_energy_step_kwh": round(power * dt_h, 6),
            "messages_sent": int(msgs_delta),
            "bytes_sent": int(bytes_delta),
            "exact_lp_calls": int(exact_calls),
            "optimizer_iterations": int(optimizer_iters),
            "admm_iterations": int(admm_it),
            "admm_converged": int(converged),
            "admm_participants": int(admm_participants),
            "final_residual": round(float(final_res), 8) if final_res is not None else None,
            "local_compute_time_ms": round(local_time_s * 1000.0, 6),
            "coordination_time_ms": round(max(0.0, decision_s - local_time_s) * 1000.0, 6),
            "decision_time_ms": round(decision_s * 1000.0, 6),
            "filter_time_ms": round(filter_s * 1000.0, 6),
            "env_step_time_ms": round(env_s * 1000.0, 6),
            "failed_ports": json.dumps(sorted(failed_ports)),
            "manager_failed": int(manager_failed),
            "port_requests_kw": json.dumps(port_requests, separators=(",", ":")),
            "port_budgets_kw": json.dumps(port_budgets, separators=(",", ":")),
            "port_actions": json.dumps(port_actions, separators=(",", ":")),
            "port_safe_actions": json.dumps(port_safe_actions, separators=(",", ":")),
            "port_socs": json.dumps(port_socs, separators=(",", ":")),
        })
        total_decision += decision_s
        total_local += local_time_s
        total_filter += filter_s
        total_env += env_s
        if done or truncated:
            break

    requested = sum(max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival)) for p in profiles)
    spawned = {ev_key(ev): ev for ev in env.EVs}
    delivered_per_ev = []
    for p in profiles:
        ev = spawned.get(ev_key(p))
        if ev is None:
            delivered_per_ev.append(0.0)
        else:
            delivered_per_ev.append(max(0.0, float(ev.current_capacity) - float(ev.battery_capacity_at_arrival)))
    delivered = float(sum(delivered_per_ev))
    unmet = max(0.0, requested - delivered)
    sat = delivered / requested if requested > 0 else float("nan")
    n_fully = 0
    fairness_ratios = []
    for i, p in enumerate(profiles):
        req_i = max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival))
        ratio = min(1.0, delivered_per_ev[i] / req_i) if req_i > 1e-9 else 1.0
        fairness_ratios.append(ratio)
        if delivered_per_ev[i] >= req_i - 1e-3:
            n_fully += 1
    if fairness_ratios:
        r = np.asarray(fairness_ratios)
        fairness_jain = float((r.sum() ** 2) / (len(r) * (r ** 2).sum())) if (r ** 2).sum() > 0 else 0.0
        fairness_min = float(r.min())
    else:
        fairness_jain, fairness_min = float("nan"), float("nan")
    steps = len(rows)
    port_steps = max(1, steps * n_ports_env)
    port_util = sum(r["n_charging"] for r in rows) / port_steps
    port_occ = sum(r["n_connected"] for r in rows) / port_steps
    dec_ms = [r["decision_time_ms"] for r in rows]
    local_ms = [r["local_compute_time_ms"] for r in rows]
    coord_ms = [r["coordination_time_ms"] for r in rows]

    def _mean(xs):
        return round(float(np.mean(xs)), 4) if xs else 0.0
    def _p95(xs):
        if not xs:
            return 0.0
        s = sorted(xs)
        return round(float(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]), 4)

    summary = {
        "experiment": "failure" if failure_mode != "none" else "main",
        "failure_mode": failure_mode,
        "failure_step": failure_step if failure_mode != "none" else None,
        "architecture": arch_name,
        "scale_ports": n_ports,
        "seed": seed,
        "n_agents": int(getattr(arch, "n_agents", n_ports_env + 1)),
        "n_ports": n_ports_env,
        "steps": steps,
        "n_ev_profiles": len(profiles),
        "n_ev_spawned": len(env.EVs),
        "n_ev_fully_satisfied": n_fully,
        "fully_satisfied_rate": round(n_fully / len(profiles), 4) if profiles else float("nan"),
        "requested_energy_kwh": round(requested, 4),
        "delivered_energy_kwh": round(delivered, 4),
        "demand_satisfaction_rate": round(sat, 4),
        "unmet_energy_kwh": round(unmet, 4),
        "fairness_jains_index": round(fairness_jain, 4),
        "fairness_min_satisfaction": round(fairness_min, 4),
        "peak_power_kw": round(peak_power, 4),
        "transformer_limit_kw": round(peak_limit, 4),
        "port_utilization": round(port_util, 4),
        "port_occupancy_rate": round(port_occ, 4),
        "constraint_violation_steps": int(violation_steps),
        "safety_projection_steps": int(projection_steps),
        "messages_total": int(arch.bus.count_total),
        "messages_per_step": round(arch.bus.count_total / max(1, steps), 3),
        "bytes_total": int(arch.bus.bytes_total),
        "bytes_per_step": round(arch.bus.bytes_total / max(1, steps), 2),
        "exact_lp_calls_total": int(exact_lp_calls_total),
        "optimizer_iterations_total": int(total_iters),
        "optimizer_iterations_per_step": round(total_iters / max(1, steps), 3),
        "admm_iterations_total": int(admm_iters),
        "admm_iterations_mean": round(admm_iters / max(1, admm_steps), 3) if admm_steps else 0.0,
        "admm_iterations_max": int(max([r["admm_iterations"] for r in rows])) if rows else 0,
        "admm_converged_rate": round(admm_converged_steps / max(1, admm_steps), 4) if admm_steps else None,
        "admm_max_iter_hit_steps": int(max_iter_hit_steps),
        "admm_final_residual_mean": round(float(np.mean(final_residuals)), 6) if final_residuals else None,
        "admm_final_residual_max": round(float(np.max(final_residuals)), 6) if final_residuals else None,
        "mean_decision_time_ms": _mean(dec_ms),
        "median_decision_time_ms": round(float(np.median(dec_ms)), 4) if dec_ms else 0.0,
        "p95_decision_time_ms": _p95(dec_ms),
        "max_decision_time_ms": round(float(max(dec_ms)), 4) if dec_ms else 0.0,
        "mean_decision_latency_ms": _mean(dec_ms),
        "total_decision_time_s": round(sum(dec_ms) / 1000.0, 4),
        "mean_local_compute_time_ms": _mean(local_ms),
        "total_local_compute_time_s": round(sum(local_ms) / 1000.0, 4),
        "mean_coordination_time_ms": _mean(coord_ms),
        "total_coordination_time_s": round(sum(coord_ms) / 1000.0, 4),
        "total_filter_time_s": round(total_filter, 4),
        "total_env_step_time_s": round(total_env, 4),
        "simulation_wall_time_s": round(time.perf_counter() - wall0, 4),
        "failed_port": failed_port,
        "manager_failed": int(manager_failed),
    }
    meta = {
        "scenario_signature": sig,
        "requested_kwh": requested,
        "delivered_per_ev_kwh": delivered_per_ev,
        "fairness_ratios": fairness_ratios,
    }
    return summary, rows, meta


def write_csv(path: Path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def aggregate_scales(summaries, scales, architectures):
    keys = [
        "demand_satisfaction_rate", "unmet_energy_kwh", "fully_satisfied_rate",
        "fairness_jains_index", "fairness_min_satisfaction", "constraint_violation_steps",
        "peak_power_kw", "port_utilization", "messages_per_step", "bytes_per_step",
        "optimizer_iterations_per_step", "admm_iterations_mean", "mean_decision_time_ms",
        "total_decision_time_s", "mean_local_compute_time_ms", "total_local_compute_time_s",
        "mean_coordination_time_ms", "total_coordination_time_s", "total_env_step_time_s",
        "simulation_wall_time_s", "n_ev_profiles", "n_agents",
    ]
    out = []
    for scale in scales:
        for arch in architectures:
            vals = [s for s in summaries if s["scale_ports"] == scale and s["architecture"] == arch
                    and s.get("failure_mode", "none") == "none"]
            if not vals:
                continue
            row = {"scale_ports": scale, "architecture": arch, "n_seeds": len(vals)}
            for k in keys:
                xs = [float(s[k]) for s in vals if s.get(k) is not None]
                row[f"{k}_mean"] = round(float(np.mean(xs)), 6) if xs else None
                row[f"{k}_std"] = round(float(np.std(xs, ddof=1)), 6) if len(xs) > 1 else 0.0
            out.append(row)
    return out


def plot_scaling(agg_rows, plots_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    archs = ["flat-naive", "flat-distributed", "hierarchical"]
    labels = {"flat-naive": "Flat-Naive", "flat-distributed": "Flat-Distributed", "hierarchical": "Hierarchical"}
    colors = {"flat-naive": "#4C72B0", "flat-distributed": "#55A868", "hierarchical": "#DD8452"}
    scales = sorted(set(r["scale_ports"] for r in agg_rows))

    def get(arch, scale, key, stat="mean"):
        r = next((x for x in agg_rows if x["architecture"] == arch and x["scale_ports"] == scale), None)
        return float(r[f"{key}_{stat}"]) if r and r.get(f"{key}_{stat}") is not None else np.nan

    panels1 = [
        ("demand_satisfaction_rate", "Demand satisfaction rate", "rate"),
        ("unmet_energy_kwh", "Unmet energy (kWh)", "kWh"),
        ("fully_satisfied_rate", "Fully satisfied vehicle rate", "fraction"),
        ("fairness_jains_index", "Fairness (Jain index)", "index"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, title, ylab) in zip(axes.flat, panels1):
        for arch in archs:
            ys = [get(arch, s, key, "mean") for s in scales]
            errs = [get(arch, s, key, "std") for s in scales]
            ax.errorbar(scales, ys, yerr=errs, marker="o", capsize=3, label=labels[arch], color=colors[arch])
        ax.set_title(title); ax.set_xlabel("Number of charging ports"); ax.set_ylabel(ylab)
        ax.set_xticks(scales); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Scheduling quality vs scale (mean ± std across seeds)")
    fig.tight_layout(); fig.savefig(plots_dir / "scaling_scheduling.png", dpi=150); plt.close(fig)

    panels2 = [
        ("mean_decision_time_ms", "Mean decision time per step (ms)", "ms"),
        ("mean_local_compute_time_ms", "Mean local/optimization time per step (ms)", "ms"),
        ("mean_coordination_time_ms", "Mean coordination time per step (ms)", "ms"),
        ("optimizer_iterations_per_step", "Optimization iterations / LP calls per step", "iterations/calls"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (key, title, ylab) in zip(axes.flat, panels2):
        for arch in archs:
            ys = [get(arch, s, key, "mean") for s in scales]
            errs = [get(arch, s, key, "std") for s in scales]
            ax.errorbar(scales, ys, yerr=errs, marker="o", capsize=3, label=labels[arch], color=colors[arch])
        ax.set_title(title); ax.set_xlabel("Number of charging ports"); ax.set_ylabel(ylab)
        ax.set_xticks(scales); ax.set_yscale("symlog"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Computation and coordination cost vs scale (log y; mean ± std)")
    fig.tight_layout(); fig.savefig(plots_dir / "scaling_latency.png", dpi=150); plt.close(fig)

    panels3 = [
        ("messages_per_step", "Messages per step", "messages"),
        ("bytes_per_step", "Communication bytes per step", "bytes"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, title, ylab) in zip(axes.flat, panels3):
        for arch in archs:
            ys = [get(arch, s, key, "mean") for s in scales]
            errs = [get(arch, s, key, "std") for s in scales]
            ax.errorbar(scales, ys, yerr=errs, marker="o", capsize=3, label=labels[arch], color=colors[arch])
        ax.set_title(title); ax.set_xlabel("Number of charging ports"); ax.set_ylabel(ylab)
        ax.set_xticks(scales); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Communication overhead vs scale (log y; mean ± std)")
    fig.tight_layout(); fig.savefig(plots_dir / "scaling_communication.png", dpi=150); plt.close(fig)


def main():
    args = parse_args()
    ev2gym_root = Path(args.ev2gym_root).resolve()
    base_cfg_path = Path(args.base_config).resolve()
    outdir = Path(args.outdir).resolve()
    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    architectures = [x.strip() for x in args.architectures.split(",") if x.strip()]
    if not ev2gym_root.exists():
        raise SystemExit(f"EV2Gym root not found: {ev2gym_root}")
    os.chdir(ev2gym_root)
    import ev2gym

    configs_dir = outdir / "configs"
    results_dir = outdir / "results"
    plots_dir = outdir / "plots"
    configs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load(base_cfg_path.read_text())
    config_paths = {}
    for n in scales:
        cfg = make_scaled_config(base_cfg, n)
        p = configs_dir / f"scenario_ports_{n}.yaml"
        p.write_text("# Scaled EV2Gym scenario for fair architecture comparison\n" +
                     yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        config_paths[n] = p

    modes = ["main", "failure"] if args.experiment == "both" else [args.experiment]
    for mode in modes:
        print(f"=== experiment mode: {mode} ===", flush=True)
        if mode == "main":
            summaries, all_rows = [], []
            paired = {}
            metas = {}
            for n in scales:
                for seed in seeds:
                    seed_metas = {}
                    for arch in architectures:
                        print(f"[main] scale={n} seed={seed} arch={arch} ...", flush=True)
                        summary, rows, meta = run_one(arch, seed, n, config_paths[n], ev2gym_root, "none", args.failure_step)
                        summaries.append(summary); all_rows.extend(rows)
                        seed_metas[arch] = meta
                        print("   ", {k: summary[k] for k in ("demand_satisfaction_rate", "unmet_energy_kwh",
                              "fairness_jains_index", "constraint_violation_steps", "mean_decision_time_ms",
                              "messages_per_step", "bytes_per_step", "optimizer_iterations_per_step")}, flush=True)
                    # paired checks scenario identical
                    sigs = {a: json.dumps(seed_metas[a]["scenario_signature"]) for a in architectures}
                    paired[f"{n}_{seed}"] = {
                        "same_scenario": len(set(sigs.values())) == 1,
                        "n_ev_profiles": len(seed_metas[architectures[0]]["scenario_signature"]),
                    }
                metas[str(n)] = {str(seed): {a: seed_metas[a]["scenario_signature"] for a in architectures} for seed in seeds}
            write_csv(results_dir / "main_raw_results.csv", all_rows)
            write_csv(results_dir / "main_metrics_summary.csv", summaries)
            agg = aggregate_scales(summaries, scales, architectures)
            write_csv(results_dir / "main_metrics_by_scale.csv", agg)
            plot_scaling(agg, plots_dir)

            import numpy, pandas, scipy
            try:
                commit = subprocess.check_output(["git", "-C", str(ev2gym_root), "rev-parse", "HEAD"], text=True).strip()
            except Exception:
                commit = None
            metadata = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "host": platform.node(),
                "python": sys.version,
                "ev2gym_root": str(ev2gym_root),
                "ev2gym_commit": commit,
                "versions": {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__},
                "base_config": str(base_cfg_path),
                "base_config_sha256": hashlib.sha256(base_cfg_path.read_bytes()).hexdigest(),
                "scales": scales,
                "seeds": seeds,
                "architectures": architectures,
                "scaled_configs": {str(n): str(config_paths[n]) for n in scales},
                "admm": {"rho_init": 1.0, "rho_min": 0.05, "rho_max": 50.0, "adaptive_rho": True,
                         "tol": 1e-2, "max_iter": 300, "warm_start": True},
                "paired_checks": paired,
                "timing_definitions": {
                    "decision_time": "wall-clock for architecture.decide",
                    "local_compute_time": "kernel/LP time (flat-naive sum over N calls, hierarchical 1 call, flat-distributed sum of local QP solves and updates)",
                    "coordination_time": "decision_time - local_compute_time (observation, message serialization/deserialization, coordination logic)",
                    "env_step_time": "EV2Gym env.step separately",
                },
                "optimizer_iterations_note": "flat-naive/hierarchical report exact LP kernel calls; flat-distributed reports ADMM iterations",
                "per_scale_seed_scenario": metas,
            }
            (results_dir / "main_run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

        if mode == "failure":
            fsummaries, frows = [], []
            # Reuse main no-failure baseline if available (keeps baseline identical and saves reruns)
            main_summary_path = results_dir / "main_metrics_summary.csv"
            baseline_available = main_summary_path.exists()
            if baseline_available:
                with open(main_summary_path, newline="") as f:
                    for row in csv.DictReader(f):
                        if int(row["scale_ports"]) not in scales or int(row["seed"]) not in seeds:
                            continue
                        row2 = dict(row)
                        row2["failure_mode"] = "none"
                        fsummaries.append(row2)
            for n in scales:
                for seed in seeds:
                    if not baseline_available:
                        for arch in architectures:
                            print(f"[failure-baseline] scale={n} seed={seed} arch={arch} ...", flush=True)
                            s, r, _ = run_one(arch, seed, n, config_paths[n], ev2gym_root, "none", args.failure_step)
                            s["failure_mode"] = "none"
                            fsummaries.append(s); frows.extend(r)
                    # charger failure for all architectures
                    for arch in architectures:
                        print(f"[failure-charger] scale={n} seed={seed} arch={arch} ...", flush=True)
                        s, r, _ = run_one(arch, seed, n, config_paths[n], ev2gym_root, "charger", args.failure_step)
                        fsummaries.append(s); frows.extend(r)
                    # manager failure only for hierarchical (flat has no manager)
                    print(f"[failure-manager] scale={n} seed={seed} arch=hierarchical ...", flush=True)
                    s, r, _ = run_one("hierarchical", seed, n, config_paths[n], ev2gym_root, "manager", args.failure_step)
                    fsummaries.append(s); frows.extend(r)
            write_csv(results_dir / "failure_raw_results.csv", frows)
            write_csv(results_dir / "failure_metrics_summary.csv", fsummaries)
            # aggregate failures by scale/arch/mode
            fagg = []
            keys = ["demand_satisfaction_rate", "unmet_energy_kwh", "fully_satisfied_rate",
                    "fairness_jains_index", "constraint_violation_steps", "mean_decision_time_ms",
                    "messages_per_step", "bytes_per_step", "total_decision_time_s"]
            for n in scales:
                for fm in ["none", "charger", "manager"]:
                    for arch in (architectures if fm != "manager" else ["hierarchical"]):
                        vals = [x for x in fsummaries if int(x["scale_ports"]) == n and x["architecture"] == arch
                                and x.get("failure_mode") == fm]
                        if not vals:
                            continue
                        row = {"scale_ports": n, "architecture": arch, "failure_mode": fm, "n_seeds": len(vals)}
                        for k in keys:
                            xs = [float(x[k]) for x in vals]
                            row[f"{k}_mean"] = round(float(np.mean(xs)), 6)
                            row[f"{k}_std"] = round(float(np.std(xs, ddof=1)), 6) if len(xs) > 1 else 0.0
                        fagg.append(row)
            write_csv(results_dir / "failure_metrics_by_scale.csv", fagg)
            # failure plot: satisfaction and violations by scale/arch/mode
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            labels = {"flat-naive": "Flat-Naive", "flat-distributed": "Flat-Distributed", "hierarchical": "Hierarchical"}
            modes_color = {"none": "#4C72B0", "charger": "#C44E52", "manager": "#8172B2"}
            for ax, key, title in zip(axes, ["demand_satisfaction_rate", "constraint_violation_steps"],
                                      ["Demand satisfaction rate", "Constraint violation steps"]):
                width = 0.25
                xt = []
                for si, n in enumerate(scales):
                    for ai, arch in enumerate(architectures):
                        for mi, fm in enumerate(["none", "charger"]):
                            r = next((x for x in fagg if int(x["scale_ports"]) == n and x["architecture"] == arch
                                      and x["failure_mode"] == fm), None)
                            if r is None:
                                continue
                            x = si * (len(architectures) * len(["none", "charger"]) + 1) + ai * 2 + mi
                            ax.bar(x, float(r[f"{key}_mean"]), width=0.8, color=modes_color[fm],
                                   alpha=0.55 + 0.35 * ai / max(1, len(architectures) - 1))
                            xt.append((x, f"{labels[arch][:5]}\n{fm}"))
                    # manager failure for hierarchical
                    r = next((x for x in fagg if int(x["scale_ports"]) == n and x["architecture"] == "hierarchical"
                              and x["failure_mode"] == "manager"), None)
                    if r is not None:
                        x = si * (len(architectures) * 2 + 1) + len(architectures) * 2
                        ax.bar(x, float(r[f"{key}_mean"]), width=0.8, color=modes_color["manager"], alpha=0.9)
                        xt.append((x, "Hier.\nmanager"))
                ax.set_xticks([t[0] for t in xt])
                ax.set_xticklabels([t[1] for t in xt], rotation=70, fontsize=6)
                ax.set_title(title + " under failure"); ax.grid(axis="y", alpha=0.3)
            fig.suptitle("Failure robustness (charger failure at step 48; manager failure for hierarchical)")
            fig.tight_layout(); fig.savefig(plots_dir / "failure_comparison.png", dpi=150); plt.close(fig)
            (results_dir / "failure_run_metadata.json").write_text(json.dumps({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "scales": scales, "seeds": seeds, "architectures": architectures,
                "failure_step": args.failure_step,
                "failure_modes": {"none": "no failure", "charger": "one active charger agent fails at failure_step",
                                   "manager": "hierarchical Station Manager fails at failure_step (fail-closed: zero actions)"},
                "base_config": str(base_cfg_path), "configs": {str(n): str(config_paths[n]) for n in scales},
            }, indent=2, ensure_ascii=False))

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
