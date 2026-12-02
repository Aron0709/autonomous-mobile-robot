# Autonomous Mobile Robot: lidar mapping, A* planning and pure pursuit in random mazes

**A simulated differential-drive robot that starts with an empty map, builds an occupancy grid from a noisy 2-D lidar while it drives, plans with A\* on an inflated costmap, tracks the plan with pure pursuit, and re-plans whenever it discovers a wall or an obstacle that was not there before.** Every algorithm is written from scratch in NumPy.

![demo](media/demo.gif)

*Left: ground-truth maze, simulated lidar rays (yellow) and hits (red). Right: what the robot actually knows. That is the log-odds occupancy grid (white = free, black = occupied, grey = unknown), the current A\* plan (orange) and the driven trajectory (blue). Halfway through this run a 0.7 m box is dropped onto the planned route (the large square near the top right), and the robot re-plans around it. Seed 7, 58.2 s of simulated time, 20.96 m driven vs 19.30 m optimal (the optimal length is computed on the map before the box was added).*

## Architecture

```mermaid
flowchart LR
    subgraph World["Simulator (ground truth)"]
        MAZE["Seeded maze + boxes<br/>world.py"]
        ROBOT["Diff-drive kinematics<br/>slip + encoder noise<br/>robot.py"]
        LIDAR["180-beam lidar<br/>exact grid ray casting<br/>lidar.py"]
    end
    subgraph Stack["Navigation stack"]
        LOC["Pose source<br/>truth / odometry / particle filter<br/>localization.py"]
        MAP["Log-odds occupancy grid<br/>mapping.py"]
        COST["Inflated costmap<br/>distance field"]
        PLAN["A* + gradient smoothing<br/>planning.py"]
        CTRL["Pure pursuit<br/>control.py"]
    end
    MAZE --> LIDAR
    ROBOT -- true pose --> LIDAR
    LIDAR -- ranges --> MAP
    LIDAR -- ranges --> LOC
    ROBOT -- wheel odometry --> LOC
    LOC -- pose estimate --> MAP
    MAP --> COST --> PLAN
    COST -- "path blocked?" --> PLAN
    PLAN -- path --> CTRL
    LOC -- pose estimate --> CTRL
    CTRL -- "(v, w)" --> ROBOT
```

The loop runs at 10 Hz (`sim.py`): **sense, then localize, then map, then check the path, re-planning if needed, then control, then act.**

## How it works

### Simulator
* **Maze** (`world.py`). An 8×8 cell maze (1.2 m cells, 0.1 m grid, 9.7 m × 9.7 m) carved by a recursive back-tracker. 12 % of the remaining interior walls are then knocked down so there are loops and alternative routes. Up to 6 square boxes (0.3 m or 0.5 m) are dropped in random cells. A box is rejected if start and goal would no longer be connected for a robot 0.15 m *fatter* than the real one. Start and goal are opposite corners, and the start heading is random. Everything comes from a single seed.
* **Robot** (`robot.py`). A differential drive (radius 0.2 m, wheel base 0.3 m) integrated exactly along circular arcs. The commanded wheel speeds get 2 % multiplicative slip. The encoders see the true wheel speeds with 3 % noise and a ±1 % systematic wheel-radius error, so dead-reckoning drifts the way a real robot's does.
* **Lidar** (`lidar.py`). 180 beams, 4 m range, σ = 2 cm Gaussian range noise, 1 % dropouts. Rays are cast with the Amanatides–Woo grid traversal, vectorised over beams. Each ray steps to the next cell boundary it crosses, so it can never skip the corner of a cell, and the hit distance is exact.

### Mapping: log-odds occupancy grid (`mapping.py`)
Each cell stores $l = \log\frac{p}{1-p}$. Assume a static world and independent cells. Bayes' rule then becomes a sum, $l_t = l_{t-1} + \text{inverse\_sensor\_model}(z_t) - l_0$, with prior $l_0 = 0$. For each beam, every cell it passes through gets $l_\text{free} = -0.4$, and the end-point cell gets $l_\text{occ} = +0.9$ unless the beam returned max range. The log-odds are clamped to $[-4, 4]$ so the map can still change its mind when an obstacle appears. Before the end-point is marked, it is pushed 0.3 cells further along the beam, because walls are one cell thick (see *what failed* below).

### Costmap (`planning.Costmap`)
From the occupied cells I compute a Euclidean distance field $d$ (exact up to 0.6 m, by dilating with disc offsets sorted by length). A cell is *lethal* when the robot disc would overlap an obstacle cell, $d < r_\text{robot} + \tfrac{1}{2}\text{res}$. Outside the lethal zone the traversal cost decays with clearance:

$$c(d) = 1 + w\, e^{-k\,(d - r_\text{lethal})}, \qquad w = 8,\ k = 8\ \text{m}^{-1},\ d \le 0.6\ \text{m}$$

This keeps the planner in the middle of corridors without forbidding tight gaps.

### Global planner: A\* + smoothing (`planning.py`)
* **A\*** runs on an 8-connected grid. The edge cost is $\lVert\Delta\rVert \cdot \tfrac{1}{2}(c_i + c_j)$. The heuristic is the Euclidean distance, which is admissible because $c \ge 1$. Diagonal moves may not cut past lethal corners. Unknown space is treated **optimistically as free**: the robot plans straight through unexplored territory and re-plans when the lidar shows a wall there.
* **Smoothing.** The path is resampled every 0.1 m and then smoothed by gradient descent on
  $\sum_i \alpha\lVert y_i - x_i\rVert^2 + \beta\lVert y_{i-1} - 2y_i + y_{i+1}\rVert^2$
  ($\alpha = 0.1$, $\beta = 0.3$, endpoints fixed). The update is $y_i \leftarrow y_i + \alpha(x_i - y_i) + \beta(y_{i-1} + y_{i+1} - 2y_i)$. Any step that would move a point into a lethal cell is rejected.
* **Re-planning triggers.** Any remaining way-point becomes lethal in the current costmap (a new wall or a dropped box). Or the robot is more than 0.5 m from its path. Or it moved less than 0.15 m in 6 s. If A\* finds no path, it retries on a costmap built only from *strongly* supported obstacles ($l > 2$). That filters out isolated spurious hits.

### Local controller: pure pursuit (`control.py`)
The look-ahead point is the first path point at least $L = 0.45$ m away. In the robot frame it has bearing $\alpha$. The arc through the robot and that point has curvature $\kappa = 2\sin\alpha / L$. The controller commands $\omega = v\kappa$ with $v = v_\max / (1 + 0.6|\kappa|)$, slows down near the goal, and turns on the spot when $|\alpha| > 70°$. A bumper model stops the robot on contact, counts a collision and backs it off for 0.5 s.

### Localization (stretch goal): particle filter against the map being built (`localization.py`)
The filter is Monte-Carlo localization with 300 particles.
* **Predict.** The odometry increment is decomposed into $(\delta_{rot1}, \delta_{trans}, \delta_{rot2})$, and each particle applies a noisy copy (Thrun et al., *Probabilistic Robotics*, Table 5.6).
* **Correct.** This uses a likelihood field. For 45 beams, the end-point is projected from each particle and $d_k$ is its distance to the nearest occupied cell of the **current** map. Then $\log w \mathrel{+}= \sum_k \log\big(e^{-d_k^2/2\sigma^2} + z_\text{rand}\big)$ with $\sigma = 0.08$ m. End-points in never-observed space carry no information.
* **Resample.** Low-variance resampling runs when $N_\text{eff} = 1/\sum w^2 < N/2$.

The weighted-mean pose is fed to both the mapper and the controller, so the map is built from *estimated* poses. That makes this a simple single-map SLAM, not localization against a known map.

**Status: implemented, but it does NOT work at full scale yet.** It passes the end-to-end test on a small 4×4 maze (150 particles, position RMSE < 0.2 m, goal reached). On the 20-map benchmark (full 8×8 mazes, seeds 1000–1019) it **reached the goal in 0/20 episodes**. The mean position RMSE was 2.66 m (median 2.61 m) and the occupied-cell precision of the resulting map was only 17 %. The filter drifts, the drifted pose smears walls into the map, the smeared map pulls the filter further off, and the planner ends up boxed in by phantom walls (hundreds of fallback re-plans per episode). This is the classic failure of localizing against a map built from your own estimates without loop closure. See *Next steps*. Raw data: [`results/pf.csv`](results/pf.csv).

## Results

All numbers below come from `scripts/evaluate.py` on **held-out seeds** (development and tuning used seeds 0–19). Each map is a fresh random 8×8 maze with boxes, and the robot starts with an **empty map**. An episode times out after 240 s of simulated time. Raw per-episode data is in [`results/`](results).

| Scenario | Maps | Goal reached | Path length / optimal (median · mean · p90) | Time to goal (median) | Episodes with a wall contact | Map accuracy* | Occupied-cell precision | Map coverage |
|---|---|---|---|---|---|---|---|---|
| Ground-truth pose | 50 (seeds 1000–1049) | **50/50 (100 %)** | 1.35 · 1.44 · 1.89 | 73.0 s | 4/50 (155 contact events, 125 of them in one episode) | 98.4 % | 98.7 % | 80.9 % |
| Ground-truth pose + surprise box dropped on route | 25 (seeds 1000–1024) | **25/25 (100 %)** | 1.36 · 1.50 · 2.00 | 74.6 s | 2/25 (3 contact events) | 98.0 % | 98.5 % | 82.6 % |

| Particle-filter pose (stretch goal) | 20 (seeds 1000–1019) | **0/20 (0 %)** | n/a | n/a | 7/20 | 83.3 % | 17.4 % | n/a |

\* *Map accuracy* is the fraction of cells the robot considers known ($|l| > 0.6$) whose occupied/free label matches ground truth. *Coverage* is the fraction of all grid cells that are known at the end. The robot drives to the goal and does not explore the whole maze. The median optimal path is 17.4 m and the median driven distance is 24.7 m. The length ratio above 1 is mostly the price of not knowing the maze in advance: with unknown space treated as free, the robot drives into dead ends it can only see from close up. Wall time per episode was ~26 s, but the machine was heavily shared during the runs (load average around 200). On an idle laptop an episode took 1–3 s.

**Not yet fixed: wall contacts.** 4 of 50 ground-truth episodes had at least one bumper contact. One of them (seed 1027) accounted for 125 of the 155 contact events: the robot repeatedly backed off and drove into the same spot before it found its way and still reached the goal. I have not yet diagnosed the cause. My first suspect is pure pursuit cutting the inside of a tight corner around a wall end, but I have not confirmed it. A collision-aware local controller (DWA/MPC) or a lethal-zone check on the look-ahead arc is the next thing to try.

**Surprise box caveat.** The box is dropped 1.5–3 m ahead on the current plan after 6 s, but only if a placement exists that keeps the goal reachable with 0.15 m spare clearance. I did not log how many of the 25 episodes actually got a box, so treat this row as "re-planning under a possible blockage", not 25 confirmed blockages.


## What failed and how I fixed it

These are real bugs from the development log, found on development seeds 0–19. The evaluation above uses held-out seeds 1000–1049.

1. **Phantom walls at exactly 4 m.** The first runs had only ~70 % precision on occupied cells, and seed 1 failed with "no path". I plotted the lethal costmap next to the ground truth and found a straight line of occupied cells 0.2 m *beside* a real wall. The cause was that Gaussian noise was being added to *max-range* (no-echo) readings. A no-echo beam at 4.00 m became a "hit" at 3.97 m, which painted arcs of fake obstacles at the edge of the sensor range. Fix: noise is only added to real echoes, and real echoes are clipped just below max range. There is a regression test for this (`test_lidar_noise_never_creates_phantom_hits`).
2. **Half the wall hits landed in front of the wall.** Walls are one grid cell (10 cm) thick. With σ = 2 cm range noise plus ray-marching overshoot, a large share of end-points fell into the free cell in front of the wall. That grew the walls and narrowed corridors in the costmap. Fix: the end-point is pushed a fraction of a cell along the beam before it is marked occupied, the usual "obstacle thickness" term of the inverse sensor model. I first used 0.5 cells, which caused end-points at wall *ends* to leak into the cell beyond, so I reduced it to 0.3. Together with fix 1, occupied-cell precision on the dev seeds went from ~0.70 to ~0.98.
3. **Ray marching skipped cell corners.** I compared my fixed-step ray marcher (0.05 m coarse plus fine refinement) against a 1 mm brute-force march. About 0.5 % of beams went straight through the corner of a wall end, and the error was up to 3 m. I replaced it with exact Amanatides–Woo grid traversal, vectorised over all 180 beams (unit test: >99 % of beams within 3 mm of the 1 mm march).
4. **Boxes created bottlenecks only a perfect map could pass.** Seed 8 failed because a random box left a gap that fit the robot with about a centimetre to spare. One spurious occupied cell then closed it completely. That is a test of the generator, not of navigation. Boxes (and the mid-run surprise box) are now only accepted if a robot 0.15 m wider could still reach the goal. As a second line of defence, the planner falls back to a costmap built only from strongly supported cells ($l > 2$).
5. **Surprise obstacle made an unsolvable episode.** The first version of the "drop a box on the route" scenario checked reachability with the bare robot radius, and seed 7 then spun in place until timeout. Now it uses the same clearance rule as fix 4.

6. **Particle-filter SLAM diverges (not fixed).** See the localization section. It works on small mazes and fails on full-size ones. Things I would try next, in order: lower the motion-noise $\alpha$s and increase particles (the filter may be over-dispersing), only add cells to the map once the particle cloud is tight, and properly a Rao-Blackwellised filter (one map per particle) or scan matching plus a pose graph with loop closure.
7. **The evaluation script crashed when no episode succeeded** (median of an empty array). Found on the PF run, and fixed by returning NaN for success-only statistics.

## Shortcuts and limitations (honest list)
* The world is a 2-D grid. Walls are axis-aligned and one cell thick, and the lidar is a perfect ray caster plus Gaussian noise. There are no reflections, no motion blur from the scan and no dynamic agents apart from the one dropped box.
* Collisions are checked against the ground-truth grid with a disc model. On contact the robot stops instead of bouncing.
* The "optimal" path is A\* with zero clearance penalty on the ground-truth configuration space, then string-pulled (approximately any-angle). It uses the *full* map, so the length ratio includes the unavoidable cost of exploring an unknown maze. In the surprise scenario the reference is computed *before* the box is dropped.
* The particle filter localizes against the map it is building, with no loop closure. In a larger world the drift would eventually corrupt the map. A Rao-Blackwellised (FastSLAM-style) filter or a pose-graph back end would be the proper fix.
* The parameters were tuned on dev seeds 0–19 and reported on seeds 1000–1049.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 13 tests, a few seconds
python scripts/make_gif.py --seed 7 --surprise --out media/demo.gif
python scripts/evaluate.py --n 50 --localization truth --out results/truth
python scripts/evaluate.py --n 50 --localization truth --surprise --out results/truth_surprise
python scripts/evaluate.py --n 20 --localization pf --out results/pf   # stretch goal: currently fails, see above
```

Each evaluation writes a per-episode CSV and a JSON summary to `results/`.

## Project layout

```
src/amr/        world.py  robot.py  lidar.py  mapping.py  planning.py
                control.py  localization.py  sim.py  render.py  grid.py
scripts/        evaluate.py  make_gif.py
tests/          unit tests + end-to-end episode tests
results/        CSV + JSON from the benchmark runs quoted above
media/          demo GIF and a still frame
```

## Next steps
* Frontier-based exploration for full map coverage, not only goal-directed driving.
* Replace pure pursuit with DWA or MPC so the local controller reasons about obstacles itself, not only about the global path.
* Hybrid A\* with a kinematic motion primitive set (useful for car-like robots).
* Loop closure: scan matching plus a pose graph, or a Rao-Blackwellised particle filter.
* Port the pipeline to ROS 2 / Gazebo nodes with the same interfaces.

## Credits
The algorithms follow *Probabilistic Robotics* (Thrun, Burgard, Fox) and Amanatides & Woo (1987). I used [AtsushiSakai/PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) as a reference for the classic formulations. All code here is my own implementation.

## License
MIT. See [LICENSE](LICENSE).
