# Autonomous Mobile Robot: lidar mapping, A* planning and pure pursuit in random mazes

**A simulated differential-drive robot that starts with an empty map, builds an occupancy grid from a noisy 2-D lidar while it drives, plans with A\* on an inflated costmap, tracks the plan with pure pursuit, and re-plans whenever it discovers a wall or an obstacle that was not there before.** Every algorithm is written from scratch in NumPy.

![demo](media/demo.gif)

*Left: ground-truth maze, simulated lidar rays (yellow) and hits (red). Right: what the robot actually knows. That is the log-odds occupancy grid (white = free, black = occupied, grey = unknown), the current A\* plan (orange) and the driven trajectory (blue). Halfway through this run a 0.7 m box is dropped onto the planned route (the large square near the top right), and the robot re-plans around it. Seed 7, 58.2 s of simulated time, 20.96 m driven vs 19.30 m optimal (the optimal length is computed on the map before the box was added).*

**Edge cases (MuJoCo 3-D):** [glass walls invisible to lidar, crowds and the freezing robot problem, and the kidnapped robot](#edge-cases-in-3-d-mujoco-glass-walls-crowds-kidnapping). Each one gets a baseline-vs-fix GIF and a held-out multi-seed benchmark.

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

## Edge cases in 3-D MuJoCo: glass walls, crowds, kidnapping

The base stack works in a clean, static maze. This section breaks it on purpose with three failure modes that real delivery and service robots run into, then fixes each one and measures the fix over many held-out seeds.

**MuJoCo setup** (`mj_scene.py`, `mj_render.py`). The occupancy grid is extruded into a MuJoCo model. Wall cells are merged into as few boxes as possible, glass panes are translucent boxes in their own geom group, and the robot and pedestrians are mocap bodies. For the glass and crowd scenarios the **lidar and sonar are MuJoCo ray casts** (`mj_multiRay`). A unit test checks that the MuJoCo lidar agrees with the 2-D Amanatides–Woo caster to within 1 cm on more than 97 % of beams. The robot itself is kinematic: the navigation stack outputs `(v, w)` and the same diff-drive model with wheel slip as before integrates it, so MuJoCo is used for sensing and rendering, not for contact dynamics. Collisions are checked against the ground-truth grid with the disc model as before. The kidnapping scenario uses the existing 2-D lidar and is only *rendered* in MuJoCo.

Development and tuning used seeds 0–19. Every number below comes from `scripts/eval_edge_cases.py` on **held-out seeds starting at 1000**. Raw per-episode CSVs and JSON summaries are in [`results/edge_cases/`](results/edge_cases).

### 1. Glass walls the lidar cannot see

![glass](media/glass_mujoco.gif)

*Seed 1 (a development seed). Left: the stock stack. The lidar map (rays in yellow) has a hole where the glass pane is, A\* routes straight through it, and the robot bumps the pane again and again until it times out. Right: the glass-aware map. Detected glass cells are drawn in red. The robot detours through the gap at the end of the shelter and reaches the goal without touching the glass.*

**Problem.** In March 2026 a Serve Robotics delivery robot drove into a glass bus shelter. A time-of-flight lidar only gets an echo from glass when the beam hits the pane close to its normal (specular reflection). At other angles the pulse goes through, or reflects away, and the lidar reports whatever is behind the pane. The log-odds mapper then does what it is designed to do: every beam that passes through a cell is evidence that the cell is free. The glass gets *erased* from the map, even where a near-normal beam once hit it.

**Scenario** (`glass.py`). A 10 m × 7 m plaza. A vertical glass pane runs from one side wall to within 1.3–1.8 m of the other and ends in a 0.2 m opaque post. Half of the worlds also get a glass side panel 1.0–1.6 m long, which makes an L-shaped shelter. Two opaque boxes are added, the start is on the left and the goal on the right. Lidar glass model: a glass hit replaces the diffuse return only when the incidence angle is below 10° (with probability 0.9). This is computed from the hit normal that `mj_multiRay` returns.

**Fix** (`GlassAwareMap`), two cheap cues fused into the grid:
1. **Range inconsistency across viewpoints.** A cell that returned an echo in at least 25 % of the scans that observed it, but was passed through by others, is not explained by a static opaque world. Such a cell becomes a *sticky* obstacle that pass-through beams cannot clear.
2. **Ultrasonic cones.** Five cheap sonars (25° cones, 2.5 m range) hear glass like any other wall. If a sonar echo is at least 0.25 m *shorter* than every lidar beam inside its cone, something invisible to the lidar is on the arc at that range. The arc cells gain evidence in a separate log-odds layer, and the cone interior loses evidence. This is the classic sonar inverse sensor model: as the robot moves, the wide arc narrows down to the pane. The planner plans on the lidar map ∪ both glass layers.

**Results** (100 held-out worlds, seeds 1000–1099, 120 s timeout):

| Map | Goal reached | Episodes with a glass collision | Collision events / episode | Time to goal (median, successes) | Path / optimal (median) | False glass cells (mean) |
|---|---|---|---|---|---|---|
| Baseline (lidar only) | 8/100 | **93/100** | 95.9 | 20.5 s | 1.01 | 0 |
| + inconsistency cue only | 11/100 | 94/100 | 95.7 | 22.1 s | 1.02 | 0 |
| + sonar cue only | 100/100 | 0/100 | 0 | 34.6 s | 1.22 | 35.7 |
| **Glass-aware (both)** | **100/100** | **0/100** | **0** | 34.2 s | 1.20 | 36.4 |
| *Control: same worlds, glass removed* | | | | | | |
| Baseline | 100/100 | 0/100 | 0 | 18.0 s | 0.99 | 0 |
| Glass-aware | 100/100 | 0/100 | 0 | 18.4 s | 0.99 | 0 |

The 7 baseline episodes that reached the goal without a collision are worlds where the route never had to cross the glass. The fix costs about 20 % extra path length when glass is present. This is the price of finding the pane late, at sonar range, and then detouring. With no glass in the world it costs nothing: no phantom glass cells and the same time to goal. "False glass cells" are detected cells more than one cell away from any real glass or wall. They are the sonar arcs that were not fully carved away, mostly behind the pane where the robot never drives.

### 2. Crowds and the freezing robot problem

![crowd](media/crowd_mujoco.gif)

*Seed 1 (development), 24 pedestrians. Left: people treated as static obstacles. The plan is blocked over and over and the safety stop keeps the robot frozen (counter in the subtitle). Right: DWA with constant-velocity predictions keeps moving and threads between people.*

**Scenario** (`crowd.py`). A 12 m × 8 m hall with two crossing pedestrian flows (left–right and up–down) at 0.7–1.3 m/s, which is faster than the robot's 0.6 m/s. Pedestrians follow a social-force model (Helbing & Molnar): they steer to their goal, avoid each other, and **by default treat the robot like another pedestrian**. A stress-test variant makes them **oblivious** to the robot. Perception shortcut, stated plainly: the robot gets each person's position within 6 m with 5 cm noise and known identity. It *estimates* velocities with an alpha-beta filter.

**Planners compared on the same episodes:**
* `static`: the stock stack. People are stamped into the costmap, A\* re-plans every 0.5 s, pure pursuit tracks the path, and a safety stop halts the robot when a person is within 0.6 m in front.
* `dwa_static`: a dynamic window approach. It samples `(v, w)` in the acceleration window, rolls each pair out for 3 s and scores clearance to people **where they are now**.
* `dwa_cv` (the fix): the same DWA, but each person is propagated as `p + t·v̂`. Rollouts with a time-to-collision below 0.8 s are rejected, and the cost includes `1/ttc`. If every rollout is rejected, the robot takes the one with the largest time-to-collision (it backs off or turns away) instead of freezing.

"Freezing" = time with translational speed below 0.05 m/s. A "robot-fault" collision is a contact while the robot was driving towards the person.

**Results** (50 held-out hall layouts per row, seeds 1000–1049, 90 s timeout):

| People | Pedestrians | Planner | Reached | Episodes with contact | Contacts / ep (robot-fault) | Time to goal median (p90) | **Frozen time / ep** |
|---|---|---|---|---|---|---|---|
| react to robot | 8 | static | 50/50 | 0 | 0 (0) | **27.8 s** (34.2) | 3.7 s |
| | | dwa_static | 50/50 | 0 | 0 (0) | 33.5 s (39.7) | 6.1 s |
| | | dwa_cv | 50/50 | 0 | 0 (0) | 36.7 s (44.8) | 4.5 s |
| react to robot | 16 | static | 50/50 | 1 | 0.02 (0) | 36.7 s (45.0) | 9.0 s |
| | | dwa_static | 50/50 | 0 | 0 (0) | 36.9 s (47.9) | 7.7 s |
| | | dwa_cv | 50/50 | 0 | 0 (0) | 40.7 s (54.4) | **3.2 s** |
| react to robot | 24 | static | 50/50 | 1 | 0.02 (0) | 45.2 s (56.2) | 14.2 s |
| | | dwa_static | 50/50 | 0 | 0 (0) | **42.1 s** (52.4) | 9.0 s |
| | | dwa_cv | 49/50 | 1 | 0.02 (0.02) | 48.4 s (64.7) | **3.2 s** |
| react to robot | 32 | static | 50/50 | 7 | 0.18 (0) | 58.4 s (75.4) | 24.9 s |
| | | dwa_static | 50/50 | 3 | 0.06 (0) | **48.9 s** (59.7) | 12.2 s |
| | | dwa_cv | 48/50 | 5 | 0.10 (0.08) | 56.9 s (75.8) | **3.7 s** |
| **oblivious** | 16 | static | 50/50 | 50 | 7.14 (0.56) | 42.0 s (50.4) | 12.0 s |
| | | dwa_static | 45/50 | 50 | 8.06 (0.36) | 50.3 s (76.2) | 6.7 s |
| | | dwa_cv | 48/50 | 47 | **4.74** (1.20) | 51.9 s (76.5) | **3.5 s** |

**What this shows, honestly:**
* **Freezing is solved.** With prediction, frozen time stays at 3–4 s per episode at every density. Treating people as static obstacles freezes for 14 s at 24 people and 25 s at 32 (40 % of the episode).
* **Time to goal is *not* better.** With cooperative pedestrians, `dwa_cv` keeps moving but takes wider, more cautious detours. Its median time to goal is higher than `dwa_static` at every density, and higher than the static stack at 8–24 people (it is only slightly faster at 32). It also failed to reach the goal in 3 of 200 cooperative episodes, where the other two planners reached it every time. I tried a shorter prediction horizon for people and different speed and clearance weights on the dev seeds, and none of them changed this beyond noise (see *What failed*).
* **With oblivious pedestrians nobody is safe.** People who walk faster than the robot and ignore it will walk into it. Prediction cuts total contacts by a third (4.7 vs 7.1–8.1 per episode). But the robot is at fault more often (1.2 vs 0.4–0.6), because it keeps driving where the others stop. Stopping is not safe either: for the static baseline only 0.56 of its 7.1 contacts per episode were the robot driving towards someone. The rest were people walking into it.

### 3. Kidnapped robot

![kidnap](media/kidnap_mujoco.gif)

*Seed 1 (development). Green dots: particles. Magenta: the filter's pose estimate. Both robots are teleported at t = 20 s. Standard MCL keeps its tight cloud at the old location and stays confidently wrong. Augmented MCL notices that the scans no longer fit, sprays random particles over the free space, and re-converges on the true pose.*

**Scenario** (`kidnap.py`). MCL on the **known** 8×8 maze map (the same likelihood field and odometry motion model as before, 1000 particles). The robot drives between random goals, steered with its true pose so that only the localizer is under test. At t = 20 s it is moved to a random maze cell at least 3 m away with a random heading, and the odometry does not notice. "Recovered" means the position error stays below 0.5 m (with heading error < 0.3 rad) for 3 s, within 60 s of the kidnap.

**Fix: Augmented MCL** (Thrun et al., *Probabilistic Robotics*, table 8.3). The filter tracks two exponential averages of the mean per-beam measurement likelihood, `w_slow` (α = 0.01) and `w_fast` (α = 0.3). After each update it replaces each particle with a uniformly random free-space pose with probability `max(0, 1 − w_fast / w_slow)`. During normal tracking the two averages agree and nothing is injected. After a kidnap, `w_fast` drops at once and triggers global re-localization.

**Results** (50 held-out mazes, seeds 1000–1049):

| Method | Recovered | Recovery time median (mean, p90) | Tracking RMSE before the kidnap (median) | Episodes with any injection before the kidnap |
|---|---|---|---|---|
| Standard MCL | **0/50** | never | 0.035 m | 0 |
| MCL + always 5 % random particles | 35/50 | 21.2 s (21.3, 49.9) | 0.212 m | 50 |
| **Augmented MCL** | **43/50** | **7.1 s** (11.9, 21.2) | 0.035 m | 14 (tracking RMSE unaffected) |

The constant-injection heuristic recovers, but it pays for it all the time: the 5 % random particles drag the pose estimate off, and tracking error before the kidnap is 6× worse. Augmented MCL keeps tracking exactly as accurate as plain MCL. Its 7 failures are all **perceptual aliasing**: the filter re-converges, but onto a different maze corridor that looks the same as the true one (in several the error sits at 1.5 m, my sentinel value for "heading wrong"). The wrong hypothesis explains the scans well enough that `w_fast` recovers and injection stops. On the dev seeds 2000 particles recovered 19/20 instead of 18/20. Proper fixes are more particles while injecting, or to keep a slow trickle of injection until the cloud has been unimodal for a while.

### What failed and how I fixed it (edge cases)

1. **The "range inconsistency" glass cue alone barely works** (11/100 vs 8/100). I expected glass cells to show a mix of hits and pass-throughs that opaque walls do not have. The cue is real, but the specular patch only exists within ±10° of the pane normal. A robot approaching obliquely, or one that is already committed to a path through the hole, never builds up enough hits before it touches the glass. The sonar does the work. I kept the cue because it is free and it catches panes the robot faces head-on.
2. **Sonar arcs sealed off the only gap.** In the first sonar version, dev seed 12 never reached the goal. There were no collisions, but A\* had no path: sonar echoes off the glass side panel, heard from 2–3 m away, painted 1.3 m-wide arcs across the 1.4 m gap next to the shelter. Two fixes: (a) mark only the directions inside the cone where the current lidar scan *saw past* the echo, since directions where a lidar beam stopped near the echo range are explained by an opaque object such as the door post; (b) only fuse echoes closer than 2.0 m, where the arc is narrow. I tried 1.5 m first: it also gave 20/20, but the path-length ratio rose from 1.24 to 1.54 because the glass was found too late.
3. **DWA drove straight into an oncoming person.** My first head-on unit test failed. With constant `(v, w)` rollouts over 3 s, every swerving arc curls back and scores badly on progress, and the straight arc that meets the person at t ≈ 1.0 s still passed the 0.8 s time-to-collision gate. Adding a contact penalty did not change the chosen command and did not help on the crowd dev runs, so I removed it. The test was the wrong test: in closed loop, the DWA with prediction dodges a head-on oblivious walker (clearance > 0), and the DWA without prediction collides. That is now the test (`test_dwa_needs_prediction_to_dodge_an_oncoming_person`).
4. **The first pedestrian model was too forgiving to measure anything and too aggressive to be realistic.** With weak social forces (A = 2), people overlapped each other and ran into a standing robot, so every planner had about 3–8 contacts per episode at 12–24 people. I set the ped–ped and ped–robot repulsion to the same strength (A = 5, B = 0.3), so the robot is treated as one more pedestrian. I kept the oblivious variant as an explicit stress test instead of tuning it away.
5. **The known-map particle filter drifted 0.8 m before any kidnapping.** On dev seeds, *plain* MCL had a pre-kidnap RMSE of up to 0.84 m against the perfect map. Two causes. (a) The motion-noise α for "rotation from translation" was 0.01. The robot's ±1 % wheel-radius bias turns it about 0.003 rad per step, but the particle spread was about 0.0005 rad per step, so the cloud could not follow the real heading drift. I raised it to 0.2. (b) The likelihood field measured distance to the obstacle *cell centre*, so a perfectly placed end-point on the wall face scored 0.1 m. It now measures distance to the cell *surface*. Together these brought the RMSE to about 0.035 m (median over the held-out seeds; plain MCL and augmented MCL are identical here). The original SLAM particle filter (`localization.py`) uses the same small α, which may be part of why it diverges. I have not re-run that benchmark, so this is untested.
6. **The glass GIF first showed different timestamps in the two panels.** Extra frames were recorded at every collision, so the baseline panel ran ahead in time. Frames are now recorded on a fixed clock, with a "collided since last frame" flag.


## What failed and how I fixed it (base stack)

These are real bugs from the development log, found on development seeds 0–19. The evaluation above uses held-out seeds 1000–1049.

1. **Phantom walls at exactly 4 m.** The first runs had only ~70 % precision on occupied cells, and seed 1 failed with "no path". I plotted the lethal costmap next to the ground truth and found a straight line of occupied cells 0.2 m *beside* a real wall. The cause was that Gaussian noise was being added to *max-range* (no-echo) readings. A no-echo beam at 4.00 m became a "hit" at 3.97 m, which painted arcs of fake obstacles at the edge of the sensor range. Fix: noise is only added to real echoes, and real echoes are clipped just below max range. There is a regression test for this (`test_lidar_noise_never_creates_phantom_hits`).
2. **Half the wall hits landed in front of the wall.** Walls are one grid cell (10 cm) thick. With σ = 2 cm range noise plus ray-marching overshoot, a large share of end-points fell into the free cell in front of the wall. That grew the walls and narrowed corridors in the costmap. Fix: the end-point is pushed a fraction of a cell along the beam before it is marked occupied, the usual "obstacle thickness" term of the inverse sensor model. I first used 0.5 cells, which caused end-points at wall *ends* to leak into the cell beyond, so I reduced it to 0.3. Together with fix 1, occupied-cell precision on the dev seeds went from ~0.70 to ~0.98.
3. **Ray marching skipped cell corners.** I compared my fixed-step ray marcher (0.05 m coarse plus fine refinement) against a 1 mm brute-force march. About 0.5 % of beams went straight through the corner of a wall end, and the error was up to 3 m. I replaced it with exact Amanatides–Woo grid traversal, vectorised over all 180 beams (unit test: >99 % of beams within 3 mm of the 1 mm march).
4. **Boxes created bottlenecks only a perfect map could pass.** Seed 8 failed because a random box left a gap that fit the robot with about a centimetre to spare. One spurious occupied cell then closed it completely. That is a test of the generator, not of navigation. Boxes (and the mid-run surprise box) are now only accepted if a robot 0.15 m wider could still reach the goal. As a second line of defence, the planner falls back to a costmap built only from strongly supported cells ($l > 2$).
5. **Surprise obstacle made an unsolvable episode.** The first version of the "drop a box on the route" scenario checked reachability with the bare robot radius, and seed 7 then spun in place until timeout. Now it uses the same clearance rule as fix 4.

6. **Particle-filter SLAM diverges (not fixed).** See the localization section. It works on small mazes and fails on full-size ones. Things I would try next, in order: lower the motion-noise $\alpha$s and increase particles (the filter may be over-dispersing), only add cells to the map once the particle cloud is tight, and properly a Rao-Blackwellised filter (one map per particle) or scan matching plus a pose graph with loop closure.
7. **The evaluation script crashed when no episode succeeded** (median of an empty array). Found on the PF run, and fixed by returning NaN for success-only statistics.

## Shortcuts and limitations (honest list)
* The world is a 2-D grid. Walls are axis-aligned and one cell thick, and the lidar is a perfect ray caster plus Gaussian noise. In the base benchmark there are no reflections, no motion blur from the scan and no dynamic agents apart from the one dropped box. The edge-case section adds glass (specular-only lidar returns) and pedestrians.
* Collisions are checked against the ground-truth grid with a disc model. On contact the robot stops instead of bouncing.
* The "optimal" path is A\* with zero clearance penalty on the ground-truth configuration space, then string-pulled (approximately any-angle). It uses the *full* map, so the length ratio includes the unavoidable cost of exploring an unknown maze. In the surprise scenario the reference is computed *before* the box is dropped.
* The particle filter localizes against the map it is building, with no loop closure. In a larger world the drift would eventually corrupt the map. A Rao-Blackwellised (FastSLAM-style) filter or a pose-graph back end would be the proper fix.
* The parameters were tuned on dev seeds 0–19 and reported on seeds 1000–1049 (edge cases: 1000–1099 for glass).
* Edge cases: the robot is a kinematic mocap body in MuJoCo (no wheel–ground contact dynamics); the glass model is a binary specular cone, not a physical reflectance model; pedestrian tracking gets known identities (no data association); the kidnap scenario steers with the true pose, so only the localizer is tested, not the closed loop.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 26 tests, ~15 s
python scripts/make_gif.py --seed 7 --surprise --out media/demo.gif
python scripts/evaluate.py --n 50 --localization truth --out results/truth
python scripts/evaluate.py --n 50 --localization truth --surprise --out results/truth_surprise
python scripts/evaluate.py --n 20 --localization pf --out results/pf   # stretch goal: currently fails, see above
# edge cases (MuJoCo): benchmarks and side-by-side GIFs
python scripts/eval_edge_cases.py glass --n 100    # ~6 min on 2 cores
python scripts/eval_edge_cases.py crowd --n 50     # ~5 min
python scripts/eval_edge_cases.py kidnap --n 50    # ~4 min
python scripts/make_edge_gifs.py glass --seed 1
python scripts/make_edge_gifs.py crowd --seed 1
python scripts/make_edge_gifs.py kidnap --seed 1
```

Each evaluation writes a per-episode CSV and a JSON summary to `results/`.

## Project layout

```
src/amr/        world.py  robot.py  lidar.py  mapping.py  planning.py
                control.py  localization.py  sim.py  render.py  grid.py
                mj_scene.py  mj_render.py        MuJoCo scene, ray-cast lidar/sonar, rendering
                glass.py  crowd.py  kidnap.py    the three edge cases
scripts/        evaluate.py  make_gif.py  eval_edge_cases.py  make_edge_gifs.py
tests/          unit tests + end-to-end episode tests
results/        CSV + JSON from the benchmark runs quoted above
media/          demo GIF, a still frame, and the three MuJoCo edge-case GIFs
```

## Next steps
* Frontier-based exploration for full map coverage, not only goal-directed driving.
* Use the crowd DWA as the local controller in the maze too, so it reasons about obstacles itself, not only about the global path.
* Crowds: make `dwa_cv` as fast as `dwa_static` while keeping its low freezing time (uncertainty-aware predictions, or interaction-aware prediction instead of constant velocity).
* Glass: replace the binary specular cone with an intensity model, and detect glass from lidar intensity peaks.
* Kidnapping: handle perceptual aliasing (more particles while injecting, or require a unimodal cloud before injection stops).
* Hybrid A\* with a kinematic motion primitive set (useful for car-like robots).
* Loop closure: scan matching plus a pose graph, or a Rao-Blackwellised particle filter.
* Port the pipeline to ROS 2 / Gazebo nodes with the same interfaces.

## Credits
The algorithms follow *Probabilistic Robotics* (Thrun, Burgard, Fox) and Amanatides & Woo (1987). I used [AtsushiSakai/PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) as a reference for the classic formulations. All code here is my own implementation.

## License
MIT. See [LICENSE](LICENSE).
