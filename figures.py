"""Slide figures from results/all_runs.csv plus one illustrative run. Output: figures/*.png"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sim import make_graph, run, POLICIES, cycles_per_100
from experiments import DEFAULT_KW, Q, GATE

os.makedirs("figures", exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"Uncertainty-aware (ours)": "#2a78d6", "Nearest frontier": "#eb6834",
       "Threshold closure": "#1baf7a", "Periodic return": "#eda100",
       "Lookahead (ours, v2)": "#8b5cc7"}
ORDER = ["Uncertainty-aware (ours)", "Nearest frontier", "Threshold closure", "Periodic return"]
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 15,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "lines.linewidth": 2.2,
    "legend.frameon": False})

df = pd.read_csv("results/all_runs.csv")


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def mean_ci(x):
    x = np.asarray(x)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center",
                color=INK, fontsize=12, fontweight="bold" if "ours" in text else None)


# ------------------------------------------------------------ 1. side-by-side maps
def draw_map(ax, G, sim, title, vmax):
    est = sim.estimate()
    root = sim.root
    off = G.nodes[root]["pos"]
    true = {n: G.nodes[n]["pos"] for n in G}
    E = {n: est[n] + off for n in G}
    err = {n: np.linalg.norm(est[n] - sim.pos[n]) for n in G}
    ax.add_collection(LineCollection([[true[a], true[b]] for a, b in G.edges],
                                     colors="#c9c8c2", linewidths=5, zorder=1, capstyle="round"))
    ax.add_collection(LineCollection([[E[a], E[b]] for a, b in G.edges],
                                     colors=INK2, linewidths=1.3, zorder=2))
    if sim.closure_edges:
        ax.add_collection(LineCollection([[E[a], E[b]] for a, b in sim.closure_edges],
                                         colors=COL["Uncertainty-aware (ours)"], linewidths=2.4, zorder=3))
    xy = np.array([E[n] for n in G])
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=[err[n] for n in G], cmap="Oranges", vmin=0, vmax=vmax,
                    s=46, edgecolors=SURF, linewidths=1.2, zorder=4)
    ax.scatter(*true[root], marker="s", s=120, color=INK, zorder=5)
    ax.annotate("entrance", true[root], xytext=(-6, -16), textcoords="offset points",
                fontsize=11, color=INK, ha="left")
    ax.set_title(title, loc="left", pad=26)
    ax.set_aspect("equal"); ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    return sc


def fig_maps():
    t = df[(df.exp == "topology") & (df.topology == "Some loops")]
    p = t.pivot(index="seed", columns="policy", values="err")
    ratio = p["Uncertainty-aware (ours)"] / p["Nearest frontier"]
    seed = int((ratio - ratio.median()).abs().round(9).sort_index().idxmin())  # typical run, not the best (ties -> lowest seed)
    G, s = make_graph("maze", rho=0.25, seed=seed)
    sims = {k: run(G, s, POLICIES[k], q=Q, gate_sigma=GATE, noise_seed=1000 + seed,
                   log_error=True, **DEFAULT_KW[k]) for k in ORDER}
    vmax = max(np.linalg.norm(sims["Nearest frontier"].estimate()[n] - sims["Nearest frontier"].pos[n]) for n in G)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))
    fig.subplots_adjust(wspace=0.08)
    for ax, k, name in zip(axes, ["Nearest frontier", "Uncertainty-aware (ours)"],
                           ["Nearest frontier", "Uncertainty-aware (ours)"]):
        sm = sims[k]
        sc = draw_map(ax, G, sm, name, vmax)
        ax.text(0, 1.0, f"map error {sm.map_error():.1f} m RMS  ·  path {sm.dist:,.0f} m  ·  {sm.closures_ok} loops closed",
                transform=ax.transAxes, fontsize=12, color=INK2, va="bottom")
    cb = fig.colorbar(sc, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label("junction position error (m)"); cb.outline.set_visible(False)
    fig.text(0.13, 0.04, "Thick gray: true tunnels.  Thin dark: the robot's map.  Blue: loop closures accepted.  "
             f"Same network and same odometry noise for both (seed {seed}, typical run).",
             fontsize=11, color=INK2)
    save(fig, "fig1_maps_side_by_side")
    return G, s, sims, seed


# ------------------------------------------------------------ 2. error over the run
def fig_error_vs_distance(sims, seed):
    """Mean map error as coverage grows, 60 'Some loops' networks."""
    grid = np.linspace(0.05, 1.0, 40)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for k in ["Nearest frontier", "Threshold closure", "Uncertainty-aware (ours)"]:
        curves = []
        for sd in range(60):
            G, s = make_graph("maze", rho=0.25, seed=sd)
            sm = run(G, s, POLICIES[k], q=Q, gate_sigma=GATE, noise_seed=1000 + sd,
                     log_error=True, **DEFAULT_KW[k])
            lg = pd.DataFrame(sm.log).groupby("coverage").rms.last()
            curves.append(np.interp(grid, lg.index.values, lg.values))
        m = np.mean(curves, axis=0)
        ax.plot(100 * grid, m, color=COL[k], lw=2.6 if "ours" in k else 2)
        label_end(ax, 100, m[-1], k, COL[k], dy={"Uncertainty-aware (ours)": 9, "Threshold closure": -9}.get(k, 0))
    ax.set_xlabel("junctions mapped (%)")
    ax.set_ylabel("map error, RMS (m)")
    ax.set_title("Error builds as the robot goes deeper; closing loops early holds it down", loc="left")
    ax.set_xlim(0, 135); ax.set_ylim(0, None)
    fig.text(0.07, -0.03, "Mean over 60 ‘Some loops’ networks (20 loops per 100 junctions), drift q = 0.05 m²/m.",
             fontsize=11, color=INK2)
    save(fig, "fig2_error_vs_coverage")


# ------------------------------------------------------------ 3. topology sweep
TOP = ["Chain", "Tree", "Sparse loops", "Some loops", "Many loops", "Grid-like"]


def fig_topology():
    t = df[df.exp == "topology"]
    cyc = t.groupby("topology").cycles.mean()
    xt = ["chain", "tree"] + [f"{cyc[k]:.0f}" for k in TOP[2:]]
    x = np.arange(len(TOP))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    nf = t[t.policy == "Nearest frontier"].set_index(["topology", "seed"])
    for k in ORDER:
        sub = t[t.policy == k].set_index(["topology", "seed"])
        m, c = zip(*[mean_ci(sub.loc[tp].err) for tp in TOP])
        m, c = np.array(m), np.array(c)
        a1.plot(x, m, color=COL[k], marker="o", ms=8, lw=2.6 if "ours" in k else 2,
                markeredgecolor=SURF, markeredgewidth=1.5)
        a1.fill_between(x, m - c, m + c, color=COL[k], alpha=0.12, lw=0)
        rel = [100 * (sub.loc[tp].dist.mean() / nf.loc[tp].dist.mean() - 1) for tp in TOP]
        a2.plot(x, rel, color=COL[k], marker="o", ms=8, lw=2.6 if "ours" in k else 2,
                markeredgecolor=SURF, markeredgewidth=1.5)
        label_end(a1, x[-1], m[-1], k, COL[k], dy={"Uncertainty-aware (ours)": 7, "Threshold closure": -7}.get(k, 0))
        label_end(a2, x[-1], rel[-1], k, COL[k])
    for a in (a1, a2):
        a.set_xticks(x, xt, fontsize=12)
        a.set_xlabel("independent loops per 100 junctions")
        a.set_xlim(-0.3, len(TOP) + 1.6)
    a1.set_ylim(0, None)
    a1.set_ylabel("final map error, RMS (m)")
    a1.set_title("Map error vs. loop density", loc="left")
    a2.set_ylabel("extra distance vs. nearest frontier (%)")
    a2.set_title("Extra distance driven", loc="left")
    a2.axhline(0, color=INK2, lw=1)
    a2.set_ylim(-10, 210)
    fig.subplots_adjust(wspace=0.3)
    a2.annotate("periodic return on a chain: +408% (off scale)", (0.3, 203), fontsize=11,
                color=INK2, ha="left", va="top")
    fig.text(0.07, -0.04, "Mean of 60 random networks per point; shaded band = 95% CI. Drift q = 0.05 m²/m, gate 3 m.",
             fontsize=11, color=INK2)
    save(fig, "fig3_topology_sweep")


# ------------------------------------------------------------ 4. drift sweep
def fig_drift():
    d = df[df.exp == "drift"]
    qs = sorted(d.q.unique())
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for k in ORDER:
        if k == "Nearest frontier":
            continue
        red = []
        for q in qs:
            a = d[(d.q == q) & (d.policy == k)].err.mean()
            b = d[(d.q == q) & (d.policy == "Nearest frontier")].err.mean()
            red.append(100 * (1 - a / b))
        ax.plot(qs, red, color=COL[k], marker="o", ms=8, lw=2.6 if "ours" in k else 2,
                markeredgecolor=SURF, markeredgewidth=1.5)
        label_end(ax, qs[-1], red[-1], k, COL[k])
    ax.set_xscale("log")
    ax.set_xticks(qs, [f"{q:g}" for q in qs])
    ax.minorticks_off()
    ax.set_xlim(qs[0] * 0.8, qs[-1] * 4)
    ax.set_xlabel("drift rate q (m² of position variance per m driven)")
    ax.set_ylabel("map error reduction vs. nearest frontier (%)")
    ax.set_title("At 20 loops per 100 junctions, the benefit fades at high drift", loc="left", fontsize=14)
    fig.text(0.07, -0.03, "Loop fraction 0.25 only. Fig 7 shows this is a property of the network: most of its loops are too "
             "long to recognize at high drift.", fontsize=11, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    save(fig, "fig4_drift_sweep")


# ------------------------------------------------------------ 5. trade-off curve
def fig_tradeoff():
    p = df[df.exp == "pareto"]
    nf = df[(df.exp == "topology") & (df.topology == "Some loops") & (df.policy == "Nearest frontier")]
    e0, d0 = nf.err.mean(), nf.dist.mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in ["Uncertainty-aware (ours)", "Threshold closure", "Periodic return"]:
        g = p[p.policy == k].groupby("param", sort=False)[["err", "dist"]].mean()
        xs, ys = 100 * (g.dist / d0 - 1), 100 * (1 - g.err / e0)
        ax.scatter(xs, ys, color=COL[k], s=90 if "ours" in k else 70, zorder=4,
                   edgecolors=SURF, linewidths=1.5, label=k)
    ax.legend(loc="lower right", fontsize=12)
    ax.annotate("ours, low closure weight:\n−20% error for +9% distance", (9, 20.4), xytext=(14, -6),
                textcoords="offset points", fontsize=11, color=INK, va="top")
    ax.scatter([0], [0], color=COL["Nearest frontier"], s=90, zorder=5, edgecolors=SURF, linewidths=2)
    ax.annotate("Nearest frontier", (0, 0), xytext=(8, -14), textcoords="offset points", fontsize=12)
    ax.set_xlabel("extra distance driven vs. nearest frontier (%)")
    ax.set_ylabel("map error reduction (%)")
    ax.set_title("Error removed vs. extra distance (each dot = one parameter setting)", loc="left")
    ax.set_ylim(-3, 35)
    ax.set_xlim(-8, 160)
    save(fig, "fig5_tradeoff")


# ------------------------------------------------------------ 6. the test networks
def fig_networks():
    specs = [("Chain", "chain", 0.0), ("Tree", "maze", 0.0), ("Some loops", "maze", 0.25),
             ("Grid-like", "maze", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (name, kind, rho) in zip(axes, specs):
        G, s = make_graph(kind, rho=rho, seed=3)
        P = {n: G.nodes[n]["pos"] for n in G}
        ax.add_collection(LineCollection([[P[a], P[b]] for a, b in G.edges], colors=INK2,
                                         linewidths=2.2, capstyle="round"))
        xy = np.array([P[n] for n in G])
        ax.scatter(xy[:, 0], xy[:, 1], s=14, color=COL["Uncertainty-aware (ours)"], zorder=3)
        ax.scatter(*P[s], marker="s", s=90, color=INK, zorder=4)
        ax.set_title(f"{name}\n{cycles_per_100(G):.0f} independent loops", loc="left", fontsize=13)
        ax.set_aspect("equal"); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        ax.autoscale()
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.01, 0.0, "100 junctions on a 10 m grid with ±2 m jitter. Black square = entrance. "
             "Depth-first maze for long corridors, then a fraction of extra tunnels added as loops.",
             fontsize=11, color=INK2)
    save(fig, "fig6_test_networks")


# ------------------------------------------------------------ 7. loop density x drift heatmap
import networkx as nx


def closable_fraction(rho, q, seeds=range(30)):
    """Upper bound, independent of policy: share of loop tunnels whose shortest loop is short
    enough to pass the gate even if every other tunnel on it is measured by odometry first
    (q * perimeter <= gate^2). Bridges (tunnels on no loop) are excluded."""
    ok = tot = 0
    for sd in seeds:
        G, _ = make_graph("maze", rho=rho, seed=sd)
        for a, b, d in G.edges(data=True):
            H = G.copy(); H.remove_edge(a, b)
            try:
                P = nx.shortest_path_length(H, a, b, weight="length") + d["length"]
            except nx.NetworkXNoPath:
                continue
            tot += 1; ok += q * P <= GATE ** 2
    return ok / tot if tot else np.nan


def fig_heatmap():
    h = df[df.exp == "heat"]
    rhos, qs = sorted(h.rho.unique()), sorted(h.q.unique())
    g = h.groupby(["rho", "q", "policy"])[["err", "dist"]].mean()
    def rel(pol, col):
        return np.array([[100 * (g.loc[(r, q, pol), col] / g.loc[(r, q, "Nearest frontier"), col] - 1)
                          for q in qs] for r in rhos])
    E, D = -rel("Uncertainty-aware (ours)", "err"), rel("Uncertainty-aware (ours)", "dist")
    B = np.array([[100 * closable_fraction(r, q) for q in qs] for r in rhos])
    cyc = [cycles_per_100(make_graph("maze", rho=r, seed=0)[0]) for r in rhos]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, M, cmap, ttl, vmax in [(a1, E, "Blues", "Map error removed vs. nearest frontier", 75),
                                   (a2, D, "Oranges", "Extra distance driven", 120)]:
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, origin="lower", aspect="auto")
        for i in range(len(rhos)):
            for j in range(len(qs)):
                dark = M[i, j] > 0.55 * vmax
                ax.text(j, i + (0.12 if ax is a1 else 0), f"{M[i, j]:+.0f}%" if ax is a2 else f"{M[i, j]:.0f}%",
                        ha="center", va="center", fontsize=13, fontweight="bold",
                        color=SURF if dark else INK)
                if ax is a1:
                    ax.text(j, i - 0.22, f"{B[i, j]:.0f}% closable", ha="center", va="center", fontsize=9.5,
                            color=SURF if dark else INK2)
        ax.set_xticks(range(len(qs)), [f"{q:g}" for q in qs])
        ax.set_yticks(range(len(rhos)), [f"{c:.0f}" for c in cyc])
        ax.set_xlabel("drift rate q (m²/m)")
        ax.set_ylabel("independent loops per 100 junctions")
        ax.set_title(ttl, loc="left"); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.07, -0.05, "Ours, γ = 0.1. Mean of 30 networks per cell, same noise for both policies. "
             "\"closable\": share of loop tunnels whose shortest loop can pass the 3 m gate under the best possible "
             "exploration order,\na bound no policy can beat. The high-drift drop happens where loops are too long, "
             "not where the policy fails.", fontsize=11, color=INK2)
    save(fig, "fig7_density_drift_heatmap")
    return E, D, B, rhos, qs


# ------------------------------------------------------------ 8. trade-off at three densities
def fig_tradeoff3():
    p = df[df.exp == "pareto3"]
    rhos = sorted(p.rho.unique())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharey=True)
    for ax, r in zip(axes, rhos):
        s = p[p.rho == r]
        nf = s[s.policy == "Nearest frontier"].set_index("seed")
        e0, d0 = nf.err.mean(), nf.dist.mean()
        for k, mk in [("Threshold closure", "s"), ("Lookahead (ours, v2)", "D"), ("Uncertainty-aware (ours)", "o")]:
            gg = s[s.policy == k].groupby("param", sort=False)[["err", "dist"]].mean()
            xs, ys = 100 * (gg.dist / d0 - 1), 100 * (1 - gg.err / e0)
            o = np.argsort(xs.values)
            ax.plot(xs.values[o], ys.values[o], color=COL[k], marker=mk, ms=8 if "ours)" in k else 7,
                    lw=2.4 if k == "Uncertainty-aware (ours)" else 1.4, alpha=1 if "ours" in k else 0.9,
                    markeredgecolor=SURF, markeredgewidth=1.3, label=k, zorder=4 if "ours)" in k else 3)
        ax.scatter([0], [0], color=COL["Nearest frontier"], s=90, zorder=5, edgecolors=SURF, linewidths=2)
        cyc = cycles_per_100(make_graph("maze", rho=r, seed=0)[0])
        ax.set_title(f"{cyc:.0f} loops per 100 junctions", loc="left")
        ax.set_xlabel("extra distance vs. nearest frontier (%)")
        ax.set_xlim(-8, 130)
    axes[0].set_ylabel("map error reduction (%)")
    axes[0].legend(loc="lower right", fontsize=11)
    fig.text(0.07, -0.04, "Each marker is one parameter setting (γ for ours, variance trigger for threshold), mean of "
             "30 networks, drift q = 0.05. Up and to the left is better. Orange dot = nearest frontier.",
             fontsize=11, color=INK2)
    save(fig, "fig8_tradeoff_by_density")


if __name__ == "__main__":
    E, D, B, rhos, qs = fig_heatmap()
    print("heat err removed\n", np.round(E), "\ndist\n", np.round(D), "\nclosable\n", np.round(B))
    fig_tradeoff3()
    G, s, sims, seed = fig_maps()
    fig_error_vs_distance(sims, seed)
    fig_topology()
    fig_drift()
    fig_tradeoff()
    fig_networks()
    print("seed used for maps:", seed)
    for k, sm in sims.items():
        print(f"  {k:26s} err {sm.map_error():.2f} dist {sm.dist:.0f} ok {sm.closures_ok} rej {sm.closures_rejected}")
