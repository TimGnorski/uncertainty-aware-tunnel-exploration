"""Run the sweeps and save results as CSV in results/."""
import os, itertools
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sim import make_graph, cycles_per_100, run, POLICIES

SEEDS = range(60)
Q = 0.05            # drift: variance per metre driven (m^2/m) -> ~1.6 m std after 50 m... see README
GATE = 3.0          # data-association gate, metres (1 sigma of relative uncertainty)
DEFAULT_KW = {"Threshold closure": {"var_trigger": 2.0},
              "Uncertainty-aware (ours)": {"gamma": 0.1, "lam": 0.02},
              "Lookahead (ours, v2)": {"gamma": 0.1, "lam": 0.02},
              "Periodic return": {"D_return": 200.0},
              "Nearest frontier": {}}
TOPOLOGIES = [("Chain", "chain", 0.0), ("Tree", "maze", 0.0), ("Sparse loops", "maze", 0.1),
              ("Some loops", "maze", 0.25), ("Many loops", "maze", 0.5), ("Grid-like", "maze", 1.0)]
os.makedirs("results", exist_ok=True)


def job(args):
    tag, label, kind, rho, seed, q, policy, kw = args
    G, s = make_graph(kind, rho=rho, seed=seed)
    sim = run(G, s, POLICIES[policy], q=q, gate_sigma=GATE, noise_seed=1000 + seed, **kw)
    return dict(exp=tag, topology=label, rho=rho, seed=seed, q=q, policy=policy,
                param=str(kw), cycles=cycles_per_100(G), err=sim.map_error(), dist=sim.dist,
                ok=sim.closures_ok, rejected=sim.closures_rejected)


def jobs():
    J = []
    for (label, kind, rho), seed, pol in itertools.product(TOPOLOGIES, SEEDS, POLICIES):
        J.append(("topology", label, kind, rho, seed, Q, pol, DEFAULT_KW[pol]))
    for q, seed, pol in itertools.product([0.01, 0.02, 0.05, 0.1, 0.2], SEEDS, POLICIES):
        J.append(("drift", "Some loops", "maze", 0.25, seed, q, pol, DEFAULT_KW[pol]))
    for seed in SEEDS:
        for g in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
            J.append(("pareto", "Some loops", "maze", 0.25, seed, Q, "Uncertainty-aware (ours)",
                      {"gamma": g, "lam": 0.02}))
        for t in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
            J.append(("pareto", "Some loops", "maze", 0.25, seed, Q, "Threshold closure",
                      {"var_trigger": t}))
        for D in [100.0, 200.0, 400.0, 800.0]:
            J.append(("pareto", "Some loops", "maze", 0.25, seed, Q, "Periodic return",
                      {"D_return": D}))
    # loop density x drift grid (heatmap). The October drift sweep used only rho = 0.25.
    for rho, q, seed in itertools.product([0.1, 0.25, 0.5, 1.0], [0.01, 0.02, 0.05, 0.1, 0.2], range(30)):
        for pol in ["Nearest frontier", "Threshold closure", "Uncertainty-aware (ours)", "Lookahead (ours, v2)"]:
            J.append(("heat", f"rho={rho}", "maze", rho, seed, q, pol, DEFAULT_KW[pol]))
    # trade-off curves at three loop densities
    for rho, seed in itertools.product([0.25, 0.5, 1.0], range(30)):
        J.append(("pareto3", f"rho={rho}", "maze", rho, seed, Q, "Nearest frontier", {}))
        for g in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
            for pol in ["Uncertainty-aware (ours)", "Lookahead (ours, v2)"]:
                J.append(("pareto3", f"rho={rho}", "maze", rho, seed, Q, pol, {"gamma": g, "lam": 0.02}))
        for t in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
            J.append(("pareto3", f"rho={rho}", "maze", rho, seed, Q, "Threshold closure", {"var_trigger": t}))
    return J


if __name__ == "__main__":
    J = jobs()
    with Pool(os.cpu_count()) as p:
        rows = p.map(job, J, chunksize=20)
    df = pd.DataFrame(rows)
    df.to_csv("results/all_runs.csv", index=False)
    print(len(df), "runs")
    t = df[df.exp == "topology"].groupby(["topology", "policy"], sort=False)[["cycles", "err", "dist", "ok", "rejected"]].mean()
    print(t.round(2))
