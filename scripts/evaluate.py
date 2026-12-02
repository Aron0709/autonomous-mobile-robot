"""Benchmark the navigation stack on N random seeded mazes.

Example:
    python scripts/evaluate.py --n 50 --localization truth --out results/truth
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from amr.sim import EpisodeResult, SimConfig, run_episode  # noqa: E402
from amr.world import make_maze  # noqa: E402

FIELDS = ["seed", "localization", "surprise", "reached", "sim_time", "driven_length",
          "optimal_length", "length_ratio", "collisions", "replans", "fallbacks",
          "map_accuracy", "map_coverage", "occ_precision", "loc_rmse", "loc_final_err",
          "wall_time"]


def _run(args: tuple[int, str, bool]) -> dict[str, object]:
    seed, loc, surprise = args
    res: EpisodeResult = run_episode(make_maze(seed),
                                     SimConfig(localization=loc,  # type: ignore[arg-type]
                                               surprise_obstacle=surprise))
    row = {k: v for k, v in asdict(res).items() if k != "frames"}
    row["length_ratio"] = res.length_ratio
    return row


def summarise(rows: list[dict[str, object]]) -> dict[str, float]:
    def col(name: str, only_success: bool = False) -> np.ndarray:
        return np.array([float(r[name]) for r in rows  # type: ignore[arg-type]
                         if (r["reached"] or not only_success)])

    def stat(fn: object, a: np.ndarray) -> float:
        return float(fn(a)) if len(a) else float("nan")  # type: ignore[operator]

    ok = col("reached").astype(bool)
    return {
        "episodes": len(rows),
        "goal_reached_rate": float(ok.mean()),
        "episodes_with_collision": int((col("collisions") > 0).sum()),
        "collisions_total": int(col("collisions").sum()),
        "length_ratio_median": stat(np.median, col("length_ratio", True)),
        "length_ratio_mean": stat(np.mean, col("length_ratio", True)),
        "length_ratio_p90": stat(lambda a: np.percentile(a, 90), col("length_ratio", True)),
        "time_to_goal_median_s": stat(np.median, col("sim_time", True)),
        "time_to_goal_mean_s": stat(np.mean, col("sim_time", True)),
        "map_accuracy_mean": float(np.mean(col("map_accuracy"))),
        "occ_precision_mean": float(np.mean(col("occ_precision"))),
        "map_coverage_mean": float(np.mean(col("map_coverage"))),
        "replans_mean": float(np.mean(col("replans"))),
        "fallback_episodes": int((col("fallbacks") > 0).sum()),
        "loc_rmse_mean_m": float(np.mean(col("loc_rmse"))),
        "loc_rmse_max_m": float(np.max(col("loc_rmse"))),
        "loc_final_err_mean_m": float(np.mean(col("loc_final_err"))),
        "wall_time_per_episode_s": float(np.mean(col("wall_time"))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--localization", choices=["truth", "odom", "pf"], default="truth")
    ap.add_argument("--surprise", action="store_true", help="drop a box on the route mid-run")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True, help="output prefix (no extension)")
    a = ap.parse_args()
    seeds = range(a.first_seed, a.first_seed + a.n)
    jobs = [(s, a.localization, a.surprise) for s in seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_run, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r[k] for k in FIELDS})
    summary = summarise(rows)
    summary_out = {"localization": a.localization, "surprise": a.surprise,
                   "seeds": f"{a.first_seed}..{a.first_seed + a.n - 1}", **summary}
    a.out.with_suffix(".json").write_text(json.dumps(summary_out, indent=2))
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
