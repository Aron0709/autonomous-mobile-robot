"""Benchmark the three edge cases (glass, crowds, kidnapping) over many seeds.

Seeds 0-19 were used for development and tuning; reported numbers use
held-out seeds starting at 1000.

Examples:
    python scripts/eval_edge_cases.py glass --n 100
    python scripts/eval_edge_cases.py crowd --n 50
    python scripts/eval_edge_cases.py kidnap --n 50
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from amr.crowd import make_crowd_world, run_crowd_episode  # noqa: E402
from amr.glass import make_glass_world, run_glass_episode  # noqa: E402
from amr.kidnap import run_kidnap_episode  # noqa: E402
from amr.world import make_maze  # noqa: E402

OUT = Path("results/edge_cases")
SKIP = {"frames", "errors"}


def _row(res: Any) -> dict[str, Any]:
    return {k: v for k, v in asdict(res).items() if k not in SKIP}


def glass_job(a: tuple[int, str, bool]) -> dict[str, Any]:
    seed, method, with_glass = a
    return _row(run_glass_episode(make_glass_world(seed), method,  # type: ignore[arg-type]
                                  with_glass=with_glass))


def crowd_job(a: tuple[int, str, int, float]) -> dict[str, Any]:
    seed, planner, n_peds, gain = a
    row = _row(run_crowd_episode(make_crowd_world(seed, n_peds), planner,  # type: ignore[arg-type]
                                 ped_robot_gain=gain))
    row["ped_robot_gain"] = gain
    return row


def kidnap_job(a: tuple[int, str]) -> dict[str, Any]:
    seed, method = a
    return _row(run_kidnap_episode(make_maze(seed), method))  # type: ignore[arg-type]


def _f(x: Any) -> float:
    return float(np.nan) if x is None else float(x)


def _stats(vals: list[float]) -> dict[str, float]:
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return {"median": float("nan"), "mean": float("nan"), "p90": float("nan")}
    return {"median": float(np.median(v)), "mean": float(np.mean(v)),
            "p90": float(np.percentile(v, 90))}


def summarise_glass(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for glass in (True, False):
        for m in ("baseline", "inconsistency", "sonar", "glass_aware"):
            R = [r for r in rows if r["method"] == m and r["glass"] == glass]
            if not R:
                continue
            ok = [r for r in R if r["reached"]]
            out.append({
                "glass": glass, "method": m, "episodes": len(R),
                "reached": sum(r["reached"] for r in R),
                "episodes_with_collision": sum(r["collisions"] > 0 for r in R),
                "episodes_with_glass_collision": sum(r["glass_collisions"] > 0 for r in R),
                "collisions_mean": float(np.mean([r["collisions"] for r in R])),
                "time_to_goal": _stats([r["sim_time"] for r in ok]),
                "length_ratio": _stats([r["driven_length"] / r["optimal_length"] for r in ok]),
                "false_glass_cells_mean": float(np.mean([r["false_glass_cells"] for r in R])),
            })
    return out


def summarise_crowd(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["ped_robot_gain"], r["n_peds"]) for r in rows}, reverse=True)
    for gain, n in keys:
        for p in ("static", "dwa_static", "dwa_cv"):
            R = [r for r in rows if r["planner"] == p and r["n_peds"] == n
                 and r["ped_robot_gain"] == gain]
            if not R:
                continue
            ok = [r for r in R if r["reached"]]
            out.append({
                "pedestrians_react_to_robot": gain > 0, "n_peds": n, "planner": p,
                "episodes": len(R), "reached": len(ok),
                "episodes_with_collision": sum(r["collisions"] > 0 for r in R),
                "collisions_mean": float(np.mean([r["collisions"] for r in R])),
                "robot_fault_collisions_mean":
                    float(np.mean([r["collisions_moving"] for r in R])),
                "time_to_goal": _stats([r["sim_time"] for r in ok]),
                "freeze_time_mean": float(np.mean([r["freeze_time"] for r in R])),
                "freeze_fraction_mean":
                    float(np.mean([r["freeze_time"] / max(r["sim_time"], 0.1) for r in R])),
            })
    return out


def summarise_kidnap(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in ("mcl", "mcl_uniform", "augmented"):
        R = [r for r in rows if r["method"] == m]
        if not R:
            continue
        out.append({
            "method": m, "episodes": len(R), "recovered": sum(r["recovered"] for r in R),
            "recovery_time": _stats([_f(r["recovery_time"]) for r in R]),
            "pre_kidnap_rmse": _stats([r["pre_kidnap_rmse"] for r in R]),
            "episodes_with_injection_before_kidnap":
                sum(r["injected_before_kidnap"] > 0 for r in R),
            "final_error": _stats([r["final_error"] for r in R]),
        })
    return out


def run(name: str, job: Callable[[Any], dict[str, Any]], jobs: list[Any],
        summarise: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
        workers: int) -> None:
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(job, jobs, chunksize=4))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["glass", "crowd", "kidnap"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    seeds = range(a.seed0, a.seed0 + a.n)
    if a.case == "glass":
        jobs: list[Any] = [(s, m, True) for s in seeds
                           for m in ("baseline", "inconsistency", "sonar", "glass_aware")]
        jobs += [(s, m, False) for s in seeds for m in ("baseline", "glass_aware")]
        run("glass", glass_job, jobs, summarise_glass, a.workers)
    elif a.case == "crowd":
        jobs = [(s, p, n, 5.0) for n in (8, 16, 24, 32) for s in seeds
                for p in ("static", "dwa_static", "dwa_cv")]
        jobs += [(s, p, n, 0.0) for n in (16,) for s in seeds
                 for p in ("static", "dwa_static", "dwa_cv")]
        run("crowd", crowd_job, jobs, summarise_crowd, a.workers)
    else:
        jobs = [(s, m) for s in seeds for m in ("mcl", "mcl_uniform", "augmented")]
        run("kidnap", kidnap_job, jobs, summarise_kidnap, a.workers)


if __name__ == "__main__":
    main()
