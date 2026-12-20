#!/usr/bin/env python3
"""Experiment 2: Flat vs Hierarchical multi-agent EV charging architecture.

Both architectures use the same EV2Gym scenario/config (reused from exp1), the
same shared receding-horizon LP allocation kernel, and the same transformer
power safety layer. Seeds 0..9 are paired across architectures.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from protocol import AllocationContext  # noqa: E402
from agents import FlatArchitecture, HierarchicalArchitecture  # noqa: E402
from shared_allocator import apply_power_limit, transformer_available_kw  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ev2gym-root", default=os.environ.get("EV2GYM_ROOT", "/home/ljj/sim-validation/EV2Gym"))
    p.add_argument("--config", default=str(HERE.parent / "exp1_dynamic_allocation" / "config.yaml"))
    p.add_argument("--outdir", default=str(HERE))
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--architectures", default="flat,hierarchical")
    return p.parse_args()


def ev_key(ev) -> tuple:
    return (
        int(ev.time_of_arrival),
        int(ev.time_of_departure),
        round(float(ev.battery_capacity_at_arrival), 4),
    )


def scenario_signature(env) -> list:
    return [
        [int(e.time_of_arrival), int(e.time_of_departure), round(float(e.battery_capacity_at_arrival), 4)]
        for e in env.EVs_profiles
    ]


def build_context(env) -> AllocationContext:
    return AllocationContext(
        simulation_length=int(env.simulation_length),
        timescale_min=float(env.timescale),
        cs_max_power_kw=float(env.charging_stations[0].get_max_power()),
        transformer_limit_kw=float(env.transformers[0].max_power[0]),
        price_schedule=[float(env.charge_prices[0, s]) for s in range(int(env.simulation_length))],
        n_ports=int(env.number_of_ports),
    )


def make_architecture(name: str, ctx: AllocationContext):
    if name == "flat":
        return FlatArchitecture(ctx)
    if name == "hierarchical":
        return HierarchicalArchitecture(ctx)
    raise ValueError(f"Unknown architecture {name}")


def run_one(arch_name: str, seed: int, config_path: Path, ev2gym_root: Path):
    from ev2gym.models.ev2gym_env import EV2Gym

    wall0 = time.perf_counter()
    env = EV2Gym(config_file=str(config_path), seed=seed, save_replay=False,
                 save_plots=False, verbose=False)
    state, _ = env.reset(seed=seed)
    ctx = build_context(env)
    arch = make_architecture(arch_name, ctx)
    profiles = list(env.EVs_profiles)
    sig = scenario_signature(env)
    cs = env.charging_stations[0]
    tr = env.transformers[0]
    n_ports = int(cs.n_ports)
    dt_h = env.timescale / 60.0

    rows = []
    total_decision = 0.0
    total_kernel = 0.0
    total_filter = 0.0
    total_env = 0.0
    prev_msgs = 0
    prev_bytes = 0
    prev_kernel_calls = 0
    prev_kernel_time = 0.0
    peak_power = 0.0
    peak_limit = 0.0
    violation_steps = 0
    projection_steps = 0
    action_trace = []

    for _ in range(int(env.simulation_length)):
        t = int(env.current_step)
        limit = transformer_available_kw(env)
        evs_before = [cs.evs_connected[i] for i in range(n_ports)]
        n_connected = sum(e is not None for e in evs_before)

        t0 = time.perf_counter()
        raw_actions = np.asarray(arch.decide(env), dtype=float).reshape(-1)
        decision_s = time.perf_counter() - t0

        kernel_calls_delta = arch.kernel.calls - prev_kernel_calls
        kernel_time_delta = arch.kernel.total_solve_time_s - prev_kernel_time
        prev_kernel_calls = arch.kernel.calls
        prev_kernel_time = arch.kernel.total_solve_time_s

        msgs_delta = arch.bus.count_total - prev_msgs
        bytes_delta = arch.bus.bytes_total - prev_bytes
        prev_msgs = arch.bus.count_total
        prev_bytes = arch.bus.bytes_total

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

        # per-port state/decision records
        port_requests = []
        port_budgets = []
        port_socs = []
        port_states = []
        for i in range(n_ports):
            ag = arch.chargers[i]
            req = ag.current_request
            port_requests.append(round(float(req.requested_kw), 6) if req is not None and req.connected else 0.0)
            port_budgets.append(round(float(ag.current_budget_kw), 6))
            port_socs.append(round(float(req.soc), 6) if req is not None and req.connected else None)
            port_states.append(req.to_dict() if req is not None else {"connected": False})
        port_actions = [round(float(x), 8) for x in raw_actions]
        port_safe_actions = [round(float(x), 8) for x in safe_actions]
        action_trace.append(port_actions)

        rows.append({
            "architecture": arch_name,
            "seed": seed,
            "step": t,
            "n_agents": int(arch.n_agents),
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
            "kernel_calls": int(kernel_calls_delta),
            "kernel_time_ms": round(kernel_time_delta * 1000.0, 6),
            "decision_time_ms": round(decision_s * 1000.0, 6),
            "coordination_time_ms": round((decision_s - kernel_time_delta) * 1000.0, 6),
            "filter_time_ms": round(filter_s * 1000.0, 6),
            "env_step_time_ms": round(env_s * 1000.0, 6),
            "port_requests_kw": json.dumps(port_requests, separators=(",", ":")),
            "port_budgets_kw": json.dumps(port_budgets, separators=(",", ":")),
            "port_actions": json.dumps(port_actions, separators=(",", ":")),
            "port_safe_actions": json.dumps(port_safe_actions, separators=(",", ":")),
            "port_socs": json.dumps(port_socs, separators=(",", ":")),
            "port_states": json.dumps(port_states, separators=(",", ":"), sort_keys=True),
        })
        total_decision += decision_s
        total_kernel += kernel_time_delta
        total_filter += filter_s
        total_env += env_s
        if done or truncated:
            break

    # energy metrics
    requested = sum(max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival)) for p in profiles)
    spawned = {ev_key(ev): ev for ev in env.EVs}
    delivered = 0.0
    deltas = []
    for p in profiles:
        ev = spawned.get(ev_key(p))
        if ev is None:
            deltas.append(0.0)
            continue
        d = max(0.0, float(ev.current_capacity) - float(ev.battery_capacity_at_arrival))
        deltas.append(d)
        delivered += d
    unmet = max(0.0, requested - delivered)
    sat = delivered / requested if requested > 0 else float("nan")
    n_fully = 0
    for i, p in enumerate(profiles):
        req = max(0.0, float(p.desired_capacity) - float(p.battery_capacity_at_arrival))
        if deltas[i] >= req - 1e-3:
            n_fully += 1
    fully_rate = n_fully / len(profiles) if profiles else float("nan")
    steps = len(rows)
    port_steps = max(1, steps * n_ports)
    port_util = sum(r["n_charging"] for r in rows) / port_steps
    port_occ = sum(r["n_connected"] for r in rows) / port_steps
    dec_ms = [r["decision_time_ms"] for r in rows]
    dec_ms_sorted = sorted(dec_ms)
    p95 = dec_ms_sorted[min(len(dec_ms_sorted) - 1, int(round(0.95 * (len(dec_ms_sorted) - 1))))] if dec_ms else 0.0
    mean_dec = float(np.mean(dec_ms)) if dec_ms else 0.0
    total_decision_s = float(sum(dec_ms) / 1000.0)
    total_kernel_s = float(total_kernel)
    coord_time_s = max(0.0, total_decision_s - total_kernel_s)
    bus = arch.bus
    kernel = arch.kernel
    if isinstance(stats, dict) is False:
        stats = {}
    summary = {
        "architecture": arch_name,
        "seed": seed,
        "n_agents": int(arch.n_agents),
        "n_ports": n_ports,
        "steps": steps,
        "n_ev_profiles": len(profiles),
        "n_ev_spawned": len(env.EVs),
        "n_ev_fully_satisfied": n_fully,
        "fully_satisfied_rate": round(fully_rate, 4),
        "requested_energy_kwh": round(requested, 4),
        "delivered_energy_kwh": round(delivered, 4),
        "demand_satisfaction_rate": round(sat, 4),
        "unmet_energy_kwh": round(unmet, 4),
        "avg_user_satisfaction": round(float(stats.get("average_user_satisfaction", 0.0)), 4) if isinstance(stats, dict) else None,
        "peak_power_kw": round(peak_power, 4),
        "transformer_limit_kw": round(peak_limit, 4),
        "port_utilization": round(port_util, 4),
        "port_occupancy_rate": round(port_occ, 4),
        "constraint_violation_steps": int(violation_steps),
        "safety_projection_steps": int(projection_steps),
        "messages_total": int(bus.count_total),
        "messages_per_step": round(bus.count_total / max(1, steps), 3),
        "bytes_total": int(bus.bytes_total),
        "bytes_per_step": round(bus.bytes_total / max(1, steps), 2),
        "request_messages_total": int(bus.by_type.get("power_request", 0)),
        "report_messages_total": int(bus.by_type.get("state_report", 0)),
        "grant_messages_total": int(bus.by_type.get("budget_grant", 0)),
        "kernel_calls_total": int(kernel.calls),
        "kernel_calls_per_step": round(kernel.calls / max(1, steps), 3),
        "mean_decision_time_ms": round(mean_dec, 4),
        "median_decision_time_ms": round(float(np.median(dec_ms)) if dec_ms else 0.0, 4),
        "p95_decision_time_ms": round(float(p95), 4),
        "max_decision_time_ms": round(float(max(dec_ms)) if dec_ms else 0.0, 4),
        "mean_decision_latency_ms": round(mean_dec, 4),
        "total_decision_time_s": round(total_decision_s, 4),
        "mean_kernel_time_ms": round(float(np.mean([r["kernel_time_ms"] for r in rows])) if rows else 0.0, 4),
        "total_kernel_time_s": round(total_kernel_s, 4),
        "mean_coordination_time_ms": round(float(np.mean([r["coordination_time_ms"] for r in rows])) if rows else 0.0, 4),
        "total_coordination_time_s": round(coord_time_s, 4),
        "total_filter_time_s": round(total_filter, 4),
        "total_env_step_time_s": round(total_env, 4),
        "simulation_wall_time_s": round(time.perf_counter() - wall0, 4),
    }
    meta = {
        "scenario_signature": sig,
        "requested_kwh": requested,
        "delivered_per_ev_kwh": deltas,
        "actions_hash": hashlib.sha256(json.dumps(action_trace, separators=(",", ":")).encode()).hexdigest(),
        "action_trace": action_trace,
        "bus": bus.snapshot(),
        "kernel_calls": kernel.calls,
        "kernel_failures": kernel.failures,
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


def aggregate(summaries, architectures):
    numeric_keys = [
        "n_agents", "demand_satisfaction_rate", "unmet_energy_kwh", "fully_satisfied_rate",
        "port_utilization", "port_occupancy_rate", "peak_power_kw", "constraint_violation_steps",
        "safety_projection_steps", "messages_total", "messages_per_step", "bytes_total", "bytes_per_step",
        "kernel_calls_total", "kernel_calls_per_step", "mean_decision_time_ms", "median_decision_time_ms",
        "p95_decision_time_ms", "max_decision_time_ms", "mean_decision_latency_ms", "total_decision_time_s",
        "mean_kernel_time_ms", "total_kernel_time_s", "mean_coordination_time_ms", "total_coordination_time_s",
        "total_env_step_time_s", "simulation_wall_time_s",
    ]
    rows = []
    for key in numeric_keys:
        row = {"metric": key}
        for arch in architectures:
            vals = [float(s[key]) for s in summaries if s["architecture"] == arch]
            row[f"{arch}_mean"] = round(float(np.mean(vals)), 6) if vals else None
            row[f"{arch}_std"] = round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0
        if all(row.get(f"{a}_mean") is not None for a in architectures) and len(architectures) == 2:
            row["mean_diff_flat_minus_hier"] = round(row[f"{architectures[0]}_mean"] - row[f"{architectures[1]}_mean"], 6)
        rows.append(row)
    return rows


def plot_comparison(summaries, areas, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    archs = ["flat", "hierarchical"]
    labels = ["Flat (5 Charger Agents)", "Hierarchical (Manager + 5 Chargers)"]
    colors = ["#4C72B0", "#DD8452"]
    metrics = [
        ("demand_satisfaction_rate", "Demand satisfaction rate", "rate"),
        ("unmet_energy_kwh", "Unmet energy (kWh)", "kWh"),
        ("fully_satisfied_rate", "Fully satisfied vehicles", "fraction"),
        ("port_utilization", "Port utilization", "fraction"),
        ("mean_decision_time_ms", "Mean decision time / step (ms)", "ms"),
        ("bytes_per_step", "Communication volume (bytes/step)", "bytes"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        means, stds = [], []
        for a in archs:
            vals = [float(s[key]) for s in summaries if s["architecture"] == a]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.4g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Exp2: Flat vs Hierarchical multi-agent architecture (EV2Gym, 10 seeds)")
    fig.tight_layout()
    fig.savefig(outdir / "architecture_comparison.png", dpi=150)
    plt.close(fig)

    eff_metrics = [
        ("total_decision_time_s", "Total decision time (s)", "s"),
        ("total_kernel_time_s", "Total kernel time (s)", "s"),
        ("total_coordination_time_s", "Total coordination time (s)", "s"),
        ("messages_per_step", "Messages per step", "messages"),
        ("bytes_per_step", "Bytes per step", "bytes"),
        ("kernel_calls_per_step", "Kernel calls per step", "calls"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (key, title, unit) in zip(axes.flat, eff_metrics):
        means, stds = [], []
        for a in archs:
            vals = [float(s[key]) for s in summaries if s["architecture"] == a]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.4g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Exp2: Efficiency and communication overhead (mean ± std over 10 seeds)")
    fig.tight_layout()
    fig.savefig(outdir / "efficiency_comparison.png", dpi=150)
    plt.close(fig)


def draw_architecture_diagram(outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#E8F0FE", ec="#333333", fs=8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)

    def arrow(ax, x1, y1, x2, y2, color="#333333", style="-|>", lw=1.2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=10, linewidth=lw, color=color, linestyle=ls))

    # ---- Flat ----
    ax = axes[0]
    ax.set_title("Architecture A: Flat multi-agent (peer-to-peer)", fontsize=11)
    xs = [0.5, 2.5, 4.5, 6.5, 8.5]
    for i, x in enumerate(xs):
        box(ax, x, 5.4, 1.3, 1.0, f"Charger\nAgent {i}\n(port {i})")
    # peer-to-peer arrows (top arcs / lines)
    ax.text(5, 7.35, "all-to-all power_request messages (5×4 = 20/step)", ha="center", fontsize=8)
    for i in range(5):
        for j in range(5):
            if i < j:
                arrow(ax, xs[i] + 0.65, 6.55, xs[j] + 0.65, 6.55, color="#7B8DB0", lw=0.8, style="<|-|>")
    box(ax, 0.4, 2.2, 8.8, 1.2, "Each Charger Agent runs the\nsame shared allocation kernel\non the 5 received requests", fc="#FFF2CC")
    for x in xs:
        arrow(ax, x + 0.65, 5.4, x + 0.65, 3.4, color="#555555")
        arrow(ax, x + 0.65, 3.4, x + 0.65, 5.4, color="#555555", style="<|-", ls="--")
        ax.text(x + 0.72, 4.35, "own\ngrant", fontsize=6, color="#555555")
    box(ax, 0.4, 0.3, 8.8, 1.0, "5 local actions -> same 8 kW safety layer -> EV2Gym", fc="#E2F0D9")
    arrow(ax, 5.0, 2.2, 5.0, 1.3, color="#555555")

    # ---- Hierarchical ----
    ax = axes[1]
    ax.set_title("Architecture B: Hierarchical (Manager + Charger Agents)", fontsize=11)
    box(ax, 3.0, 5.9, 4.0, 1.2, "Station Manager Agent\naggregates reports, calls shared\nallocation kernel once, sends budgets", fc="#FCE4D6")
    for i, x in enumerate(xs):
        box(ax, x, 1.6, 1.3, 1.0, f"Charger\nAgent {i}\n(port {i})")
    ax.text(5, 5.45, "state_report  (5 messages/step)", ha="center", fontsize=8, color="#8B4513")
    ax.text(5, 4.75, "budget_grant  (5 messages/step)", ha="center", fontsize=8, color="#2E75B6")
    for i, x in enumerate(xs):
        arrow(ax, x + 0.65, 2.6, 5.0, 5.9, color="#C55A11", style="-|>", lw=1.0)
        arrow(ax, 5.0, 5.9, x + 0.65, 2.6, color="#2E75B6", style="-|>", lw=1.0, ls="--")
    box(ax, 0.4, 0.25, 8.8, 0.75, "5 local actions -> same 8 kW safety layer -> EV2Gym", fc="#E2F0D9")
    for x in xs:
        arrow(ax, x + 0.65, 1.6, x + 0.65, 1.05, color="#555555", lw=0.8)

    fig.suptitle("Exp2 multi-agent architectures (same local policy, shared allocation kernel, same safety layer)", fontsize=12)
    fig.tight_layout()
    fig.savefig(outdir / "architecture_diagram.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    ev2gym_root = Path(args.ev2gym_root).resolve()
    config_path = Path(args.config).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    architectures = [x.strip() for x in args.architectures.split(",") if x.strip()]

    if not ev2gym_root.exists():
        raise SystemExit(f"EV2Gym root not found: {ev2gym_root}")
    os.chdir(ev2gym_root)
    import ev2gym

    print(f"EV2Gym root={ev2gym_root}, seeds={seeds}, architectures={architectures}", flush=True)
    all_summaries = []
    all_rows = []
    metas = {}
    logs = {}
    for a in architectures:
        (outdir / a).mkdir(parents=True, exist_ok=True)
        logs[a] = open(outdir / a / "run.log", "w")
        logs[a].write(f"EV2Gym root: {ev2gym_root}\nconfig: {config_path}\nseeds: {seeds}\n")
        logs[a].flush()

    for seed in seeds:
        seed_metas = {}
        for arch_name in architectures:
            print(f"seed {seed} architecture {arch_name} ...", flush=True)
            summary, rows, meta = run_one(arch_name, seed, config_path, ev2gym_root)
            all_summaries.append(summary)
            all_rows.extend(rows)
            metas.setdefault(seed, {})[arch_name] = meta
            logs[arch_name].write(f"seed={seed} " + json.dumps({k: summary[k] for k in (
                "demand_satisfaction_rate", "unmet_energy_kwh", "fully_satisfied_rate", "port_utilization",
                "constraint_violation_steps", "mean_decision_time_ms", "total_decision_time_s",
                "messages_total", "bytes_total", "kernel_calls_total")}, ensure_ascii=False) + "\n")
            logs[arch_name].flush()
            print("  ", {k: summary[k] for k in ("delivered_energy_kwh", "demand_satisfaction_rate",
                  "unmet_energy_kwh", "constraint_violation_steps", "mean_decision_time_ms",
                  "messages_per_step", "bytes_per_step", "kernel_calls_per_step")}, flush=True)
        # paired checks
        if len(architectures) == 2:
            a0, a1 = architectures[0], architectures[1]
            m0, m1 = metas[seed][a0], metas[seed][a1]
            same_scenario = m0["scenario_signature"] == m1["scenario_signature"]
            same_actions = m0["actions_hash"] == m1["actions_hash"]
            max_diff = 0.0
            if not same_actions:
                for t0, t1 in zip(m0["action_trace"], m1["action_trace"]):
                    for x, y in zip(t0, t1):
                        max_diff = max(max_diff, abs(float(x) - float(y)))
            print(f"seed {seed} paired checks: same_scenario={same_scenario} same_actions={same_actions} max_action_diff={max_diff:.3g}", flush=True)

    write_csv(outdir / "raw_results.csv", all_rows)
    write_csv(outdir / "metrics_summary.csv", all_summaries)
    for a in architectures:
        arch_summaries = [s for s in all_summaries if s["architecture"] == a]
        arch_rows = [r for r in all_rows if r["architecture"] == a]
        write_csv(outdir / a / "raw_results.csv", arch_rows)
        write_csv(outdir / a / "metrics_summary.csv", arch_summaries)
        logs[a].close()

    agg_rows = aggregate(all_summaries, architectures)
    write_csv(outdir / "metrics_aggregate.csv", agg_rows)
    plot_comparison(all_summaries, architectures, outdir)
    draw_architecture_diagram(outdir)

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
        "ev2gym_commit": commit,
        "versions": {"numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
                     "gymnasium": __import__("gymnasium").__version__},
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "seeds": seeds,
        "architectures": architectures,
        "timing_definitions": {
            "decision_time": "wall-clock from start of architecture.decide(env) to return of all port actions; includes observation, message serialization/deserialization, kernel calls and local budget application",
            "kernel_time": "sum of SharedAllocationKernel.allocate wall-clock inside decision",
            "coordination_time": "decision_time - kernel_time (observation + messaging + local scheduling)",
            "env_step_time": "EV2Gym.env.step wall-clock, measured separately and excluded from decision time",
            "simulation_wall_time": "whole run wall-clock including environment init, decision, safety filter and stepping",
            "mean_decision_latency_ms": "same measurement as mean decision time: observation start to final action ready (per-step mean)",
        },
        "message_definitions": {
            "flat": "power_request sent peer-to-peer from every Charger Agent to all 4 others: 20 messages/step",
            "hierarchical": "state_report from 5 Charger Agents to Manager + budget_grant from Manager to 5 Charger Agents: 10 messages/step",
        },
        "agent_counts": {"flat": 5, "hierarchical": 6},
        "paired_checks": {
            str(seed): {
                "same_scenario": metas[seed].get("flat", {}).get("scenario_signature") == metas[seed].get("hierarchical", {}).get("scenario_signature"),
                "same_actions_hash": metas[seed].get("flat", {}).get("actions_hash") == metas[seed].get("hierarchical", {}).get("actions_hash"),
            } for seed in seeds if "flat" in metas.get(seed, {}) and "hierarchical" in metas.get(seed, {})
        },
        "per_seed_meta": {
            str(seed): {
                a: {
                    "scenario_signature": metas[seed][a]["scenario_signature"],
                    "actions_hash": metas[seed][a]["actions_hash"],
                    "bus": metas[seed][a]["bus"],
                    "kernel_calls": metas[seed][a]["kernel_calls"],
                    "kernel_failures": metas[seed][a]["kernel_failures"],
                    "delivered_per_ev_kwh": metas[seed][a]["delivered_per_ev_kwh"],
                } for a in architectures
            } for seed in seeds
        },
    }
    (outdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print("Done. aggregate rows:", len(agg_rows), "summaries:", len(all_summaries), flush=True)


if __name__ == "__main__":
    main()
