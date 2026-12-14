"""Export preset networks and their odometry noise from the Python simulator for the browser demo."""
import sys, json; sys.path.insert(0, '.')
import numpy as np
from sim import make_graph, Sim
SETS = [("chain", "Chain", "chain", 0.0), ("tree", "Tree", "maze", 0.0), ("sparse", "Sparse loops", "maze", 0.1),
        ("some", "Some loops", "maze", 0.25), ("many", "Many loops", "maze", 0.5), ("grid", "Grid-like", "maze", 1.0)]
out = {"sets": []}
for key, label, kind, rho in SETS:
    seeds = [22, 0, 1, 2, 3, 4, 5, 6] if key == "some" else list(range(8))
    maps = []
    for sd in seeds:
        G, s = make_graph(kind, rho=rho, seed=sd)
        sim = Sim(G, s, noise_seed=1000 + sd, log_error=False)
        nodes = list(G.nodes)
        assert nodes == list(range(len(nodes)))
        maps.append({
            "seed": sd, "root": s,
            "pos": [[float(c) for c in G.nodes[n]["pos"]] for n in nodes],
            "adj": [list(G[n]) for n in nodes],
            "edges": [[a, b, sim.L[(a, b)], float(sim.znorm[(a, b)][0]), float(sim.znorm[(a, b)][1])]
                      for (a, b) in sorted(sim.L)],
        })
    out["sets"].append({"key": key, "label": label, "rho": rho, "maps": maps})
json.dump(out, open("demo/maps.json", "w"), separators=(",", ":"))
