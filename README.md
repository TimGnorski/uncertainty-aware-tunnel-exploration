# Uncertainty-aware tunnel exploration (EECE 5650)

Run `python3 experiments.py` (about 2 minutes, writes `results/all_runs.csv`), then `python3 figures.py` (writes `figures/`). Needs numpy, networkx, pandas, matplotlib.

The interactive demo is in `demo/`. Open `demo/index.html` through a local server (`python3 -m http.server` inside `demo/`, then visit localhost:8000), or use the published link. `demo/demo_backup.mp4` is a recording for when the live demo can't run.

## Model

- **Networks:** 100 junctions on a 10 m grid with ±2 m jitter. A depth-first maze gives a tree with long corridors; loops are added by putting back a fraction ρ of the missing grid tunnels. The chain is one unbranched tunnel.
- **Drift:** driving a tunnel of length L for the first time gives an odometry measurement with variance qL per axis. Default q = 0.05 m²/m.
- **Back-end:** translation-only pose graph solved with the weighted graph Laplacian. A junction's variance is the effective resistance to the entrance with each tunnel a resistor of qL (Barooah & Hespanha). A loop is a parallel resistor; a tree can't be corrected.
- **Loop closure:** only by driving an unmeasured tunnel between two mapped junctions. Re-driving a measured tunnel adds no information.
- **Data-association gate:** a closure is accepted only if sqrt(R_eff(a,b) + qL) ≤ 3 m.
- **Our policy:** frontier score 1 − λ·travel; loop score γ·(exact drop in total map variance) − λ·travel, computed in O(n²) with a Sherman–Morrison rank-one update; travel from Dijkstra over known junctions. Default γ = 0.1, λ = 0.02. γ = 0 is nearest frontier.
- **Baselines:** nearest frontier (Yamauchi 1997); periodic return home every 200 m; threshold closing, which drives to the nearest acceptable loop once robot variance exceeds a trigger (in the spirit of Stachniss et al. 2004).
- **Metric:** RMS junction position error against ground truth at full coverage. Every policy sees the same odometry noise on the same network.

## Results

All October numbers reproduce exactly (rerun matches the original CSV to 1e-11).

1. **Topology (fig 3).** Chain and tree: every policy gives an identical map, so the method reduces to the baseline. Error drops 6% at 8 loops per 100 junctions, 28% at 20, 56% at 40, and 60% on grid-like networks, for 7–30% extra distance (+34% on grid-like).
2. **Loop density × drift (fig 7, new).** The October drift sweep used ρ = 0.25 only and showed the benefit collapsing at high drift. The full grid shows that collapse belongs to sparse networks. On grid-like networks ours removes 61%, 68%, and 67% of error at q = 0.05, 0.1, and 0.2.
3. **Why it collapses on sparse networks (fig 7 annotations, new).** A policy-independent bound: the share of loop tunnels whose shortest loop could pass the gate even under the best exploration order (q × perimeter ≤ 9 m²). At ρ = 0.25 and q = 0.2 it is 27%. On grid-like networks it is 98%. When loops are longer than the robot can recognize, no exploration order fixes it.
4. **Against threshold closing (fig 8, new).** Every setting of each knob, at three loop densities:
   - 20 loops/100: tied, about 30% error reduction at +22–25% distance for both.
   - 40 loops/100: ours reaches 54% at +28%. Threshold's best is 59% and costs +50%.
   - 81 loops/100: ours reaches 60% at +27%. Threshold reaches 49% at +36%, and its best (70%) costs +104%.
   - Threshold wins only on the lowest error achievable at any cost, by a few points, at roughly double the driving. Its knob is also non-monotonic (a higher trigger can give *more* distance *and* more error).
5. **Lookahead extension (v2): negative result.** v2 adds a one-step lookahead that values a frontier adjacent to two mapped junctions by the loop it would create (gate test and variance drop computed exactly before moving, as a series resistor). Its trade-off curve is indistinguishable from v1's at every density (fig 8). Reason: v1 already closes that loop on the very next decision once the robot is at the new junction, so lookahead only shifts timing by one tunnel. On chains and trees it is exactly v1.

## Complexity

V junctions, E tunnels, n ≤ V mapped so far, C loop candidates, N ≈ V decisions per run (116 measured for V = 100).

| Step | Each time | Times per run | Per run |
|---|---|---|---|
| Dijkstra | O(E log V) | N | O(V·E log V) |
| Score C loops (two columns of Σ each) | O(C·n) | N | O(V³) |
| Update Σ: new junction appends a row/column; closure is a rank-one Sherman–Morrison update | O(n²) | ≈ V | O(V³) |
| **Total** | | | **O(V³)**, memory O(V²) |

The first version re-inverted Σ after every map change, O(n³) each, O(V⁴) per run. The incremental update gives the same Σ to 1e-13 and identical results on all 9,000 experiment runs. Measured full runs: 34.8 s → 1.94 s at V = 784; fitted growth V^3.1 → V^2.3.

## Limitations to state

- The robot is assumed to see which junction each tunnel leads to (topological sensing). Real frontiers don't come with that; GBPlanner's version estimates loop candidates geometrically instead (see `gbplanner_closure_aware`).
- Closures are deterministic past the gate. Probabilistic and false closures are the stated extension.
- Holonomic robot, scalar isotropic drift, translation only (no heading error).
- `estimate()` (the map, used only for the error metric) still does a full O(n³) solve; it is not part of the decision.

## Files

| File | What |
|---|---|
| `sim.py` | Networks, simulator, pose-graph back-end, all policies including `utility_lookahead` (v2) |
| `experiments.py` | All sweeps: topology, drift, trade-off, loop density × drift grid, trade-off at three densities |
| `figures.py` | Figures 1–8, including the closable-loop bound |
| `demo/core.js` | Browser port of `sim.py`. `node demo/verify.js` checks it against Python: 288 of 288 runs identical |
| `demo/index.html` | Interactive side-by-side demo |

Code written with AI assistance (Claude).
