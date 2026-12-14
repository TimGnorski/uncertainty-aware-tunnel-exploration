"""
Uncertainty-aware exploration of GPS-denied tunnel networks (EECE 5650 prototype).

Model
-----
* Environment: topological graph. Nodes = junctions (true 2D positions), edges = tunnels.
  The robot starts at a fixed entrance (the map origin, known exactly).
* Sensing: at a visited junction the robot sees every tunnel leaving it and which junction
  it leads to (topology), but metric information only comes from driving a tunnel.
* Drift: driving an edge of length L the first time yields an odometry measurement of the
  displacement with Gaussian noise of variance q*L per axis (random-walk drift).
* Back-end: translation-only pose graph. Least-squares estimate = solve the weighted graph
  Laplacian system. Node covariance = inverse of the reduced Laplacian, so a node's variance
  is the effective resistance between it and the entrance (edge resistance = q*L).
* Loop closure: driving an unmeasured tunnel between two visited junctions. The constraint is
  accepted only if the relative uncertainty passes a data-association gate
  (sqrt(R_eff(a,b) + qL) <= gate_sigma). Re-driving a measured tunnel only relocalizes the
  robot in its own map and adds no information, so a tree (or chain) can never be corrected.
"""
import heapq
import numpy as np
import networkx as nx


# ---------------------------------------------------------------- environments
def make_graph(kind="maze", W=10, H=10, rho=0.0, seed=0, spacing=10.0, jitter=2.0):
    """kind='chain': one unbranched tunnel snaking through the grid.
    kind='maze': random depth-first maze (a tree with long corridors) plus a fraction
    rho of the remaining grid edges added back as loops."""
    rng = np.random.default_rng(seed)
    cells = [(x, y) for x in range(W) for y in range(H)]
    pos = {c: np.array([c[0] * spacing, c[1] * spacing]) + rng.uniform(-jitter, jitter, 2)
           for c in cells}
    if kind == "chain":
        order = []
        for y in range(H):
            xs = range(W) if y % 2 == 0 else range(W - 1, -1, -1)
            order += [(x, y) for x in xs]
        edges = list(zip(order[:-1], order[1:]))
    else:
        start = (0, 0)
        seen, stack, edges = {start}, [start], []
        while stack:
            x, y = stack[-1]
            nb = [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                  if 0 <= x + dx < W and 0 <= y + dy < H and (x + dx, y + dy) not in seen]
            if nb:
                n = nb[rng.integers(len(nb))]
                seen.add(n); edges.append(((x, y), n)); stack.append(n)
            else:
                stack.pop()
        tree = {frozenset(e) for e in edges}
        grid = [((x, y), (x + 1, y)) for x in range(W - 1) for y in range(H)] + \
               [((x, y), (x, y + 1)) for x in range(W) for y in range(H - 1)]
        extra = [e for e in grid if frozenset(e) not in tree]
        k = int(round(rho * len(extra)))
        if k:
            for i in rng.choice(len(extra), size=k, replace=False):
                edges.append(extra[i])
    idx = {c: i for i, c in enumerate(cells)}
    G = nx.Graph()
    for c in cells:
        G.add_node(idx[c], pos=pos[c])
    for a, b in edges:
        G.add_edge(idx[a], idx[b], length=float(np.linalg.norm(pos[a] - pos[b])))
    return G, idx[(0, 0)]


def cycles_per_100(G):
    return 100.0 * (G.number_of_edges() - G.number_of_nodes() + 1) / G.number_of_nodes()


# ---------------------------------------------------------------- simulator
class Sim:
    def __init__(self, G, start, q=0.05, gate_sigma=3.0, noise_seed=0, log_error=True):
        self.G, self.root, self.q = G, start, q
        self.gate2 = gate_sigma ** 2
        self.log_error = log_error
        self.pos = {n: G.nodes[n]["pos"] - G.nodes[start]["pos"] for n in G}  # truth, root at 0
        self.L = {self._k(a, b): d["length"] for a, b, d in G.edges(data=True)}
        rng = np.random.default_rng(noise_seed)
        # common random numbers: the same standard-normal draw per tunnel for every policy
        self.znorm = {e: rng.standard_normal(2) for e in sorted(self.L)}
        self.robot = start
        self.visited = {start}
        self.measured = set()          # accepted odometry / loop constraints (canonical edges)
        self.candidates = set()        # unmeasured tunnels between visited junctions
        self.dist = 0.0
        self.new_dist_since_home = 0.0
        self.closures_ok = 0
        self.closures_rejected = 0
        self.closure_edges = []        # accepted loop closures (for drawing)
        # covariance kept current incrementally: rows in visit order, O(n^2) per map change
        self._ix = {}
        self._S = np.zeros((0, 0))
        self.log = []
        self._record()

    @staticmethod
    def _k(a, b):
        return (a, b) if a < b else (b, a)

    # ---- back-end -------------------------------------------------------
    def _index(self):
        nodes = sorted(self.visited - {self.root})
        return nodes, {n: i for i, n in enumerate(nodes)}

    def _laplacian(self):
        nodes, ix = self._index()
        n = len(nodes)
        Lap = np.zeros((n, n))
        for (a, b) in self.measured:
            w = 1.0 / (self.q * self.L[(a, b)])
            for u in (a, b):
                if u in ix:
                    Lap[ix[u], ix[u]] += w
            if a in ix and b in ix:
                Lap[ix[a], ix[b]] -= w
                Lap[ix[b], ix[a]] -= w
        return nodes, ix, Lap

    def cov(self):
        """Covariance of the mapped junctions (inverse of the reduced Laplacian), kept current
        by O(n^2) updates instead of an O(n^3) re-inversion after every map change."""
        return self._ix, self._S

    def _cov_add_junction(self, u, v):
        """New junction v reached from u by one odometry edge of variance r = qL.
        v = u + noise, so cov(v, x) = cov(u, x) and var(v) = var(u) + r: append one row and
        column (exact Schur-complement update of the Laplacian inverse). O(n^2) for the copy."""
        n, ix, S = len(self._ix), self._ix, self._S
        r = self.q * self.L[self._k(u, v)]
        col = S[:, ix[u]] if u in ix else np.zeros(n)
        vu = S[ix[u], ix[u]] if u in ix else 0.0
        T = np.empty((n + 1, n + 1))
        T[:n, :n] = S
        T[:n, n] = col
        T[n, :n] = col
        T[n, n] = vu + r
        ix[v] = n
        self._S = T

    def _cov_add_closure(self, a, b):
        """Accepted loop closure (a, b): rank-one Sherman-Morrison downdate, O(n^2)."""
        ix, S = self._ix, self._S
        w = 1.0 / (self.q * self.L[self._k(a, b)])
        s = (S[:, ix[a]] if a in ix else 0.0) - (S[:, ix[b]] if b in ix else 0.0)
        uSu = (s[ix[a]] if a in ix else 0.0) - (s[ix[b]] if b in ix else 0.0)
        self._S = S - (w / (1.0 + w * uSu)) * np.outer(s, s)

    def var(self, n):
        ix, S = self.cov()
        return 0.0 if n not in ix else S[ix[n], ix[n]]

    def _uvec(self, a, b):
        ix, S = self.cov()
        u = np.zeros(len(ix))
        if a in ix: u[ix[a]] += 1
        if b in ix: u[ix[b]] -= 1
        return u

    def _Su(self, a, b):
        """S u for u = e_a - e_b, from two columns of S: O(n), not a dense O(n^2) product."""
        ix, S = self.cov()
        s = np.zeros(len(ix))
        if a in ix: s = s + S[:, ix[a]]
        if b in ix: s = s - S[:, ix[b]]
        uSu = (s[ix[a]] if a in ix else 0.0) - (s[ix[b]] if b in ix else 0.0)
        return s, float(uSu)

    def reff(self, a, b):
        return self._Su(a, b)[1]

    def closure_gain(self, a, b):
        """Exact drop in total map variance if tunnel (a,b) is added (Sherman-Morrison). O(n)."""
        s, uSu = self._Su(a, b)
        w = 1.0 / (self.q * self.L[self._k(a, b)])
        return float(w * (s @ s) / (1.0 + w * uSu))

    def passes_gate(self, a, b):
        return self.reff(a, b) + self.q * self.L[self._k(a, b)] <= self.gate2

    def estimate(self):
        nodes, ix, Lap = self._laplacian()
        rhs = np.zeros((len(nodes), 2))
        for (a, b) in self.measured:
            w = 1.0 / (self.q * self.L[(a, b)])
            z = self.pos[b] - self.pos[a] + np.sqrt(self.q * self.L[(a, b)]) * self.znorm[(a, b)]
            if b in ix: rhs[ix[b]] += w * z
            if a in ix: rhs[ix[a]] -= w * z
        X = np.linalg.solve(Lap, rhs) if nodes else np.zeros((0, 2))
        est = {self.root: np.zeros(2)}
        for n in nodes:
            est[n] = X[ix[n]]
        return est

    def map_error(self):
        est = self.estimate()
        e = [np.sum((est[n] - self.pos[n]) ** 2) for n in self.visited]
        return float(np.sqrt(np.mean(e)))

    def total_var(self):
        ix, S = self.cov()
        return float(np.trace(S))

    def _record(self):
        self.log.append(dict(
            dist=self.dist, coverage=len(self.visited) / self.G.number_of_nodes(),
            robot_var=self.var(self.robot), mean_var=self.total_var() / len(self.visited),
            rms=self.map_error() if self.log_error else np.nan,
            closures=self.closures_ok))

    # ---- world interaction ---------------------------------------------
    def frontiers(self):
        return {f for v in self.visited for f in self.G[v] if f not in self.visited}

    def done(self):
        return len(self.visited) == self.G.number_of_nodes()

    def move(self, v):
        u = self.robot
        e = self._k(u, v)
        Ld = self.L[e]
        self.dist += Ld
        if e in self.measured:
            pass                                   # relocalize in own map, no new information
        elif v not in self.visited:                # new junction: odometry constraint
            self.measured.add(e)
            self.visited.add(v)
            self.new_dist_since_home += Ld
            for w in self.G[v]:
                k = self._k(v, w)
                if w in self.visited and k not in self.measured:
                    self.candidates.add(k)
            self._cov_add_junction(u, v)
        else:                                      # loop-closure attempt
            if self.passes_gate(u, v):
                self.measured.add(e)
                self.candidates.discard(e)
                self.closures_ok += 1
                self.closure_edges.append(e)
                self._cov_add_closure(u, v)
            else:
                self.closures_rejected += 1
        self.robot = v
        self._record()

    def nav(self):
        """Dijkstra over visited junctions only (the part of the network the robot knows)."""
        dist, pred = {self.robot: 0.0}, {self.robot: None}
        pq = [(0.0, self.robot)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for w in self.G[u]:
                if w not in self.visited:
                    continue
                nd = d + self.L[self._k(u, w)]
                if nd < dist.get(w, np.inf):
                    dist[w], pred[w] = nd, u
                    heapq.heappush(pq, (nd, w))
        return dist, pred

    @staticmethod
    def path_to(pred, t):
        p = []
        while t is not None:
            p.append(t); t = pred[t]
        return p[::-1]

    def follow(self, path):
        for v in path[1:]:
            self.move(v)


# ---------------------------------------------------------------- policies
def _best_frontier(sim, dist):
    best = None
    for v, dv in dist.items():
        for f in sim.G[v]:
            if f in sim.visited:
                continue
            c = dv + sim.L[sim._k(v, f)]
            if best is None or c < best[0]:
                best = (c, v, f)
    return best  # (cost, via, frontier)


def _closure_options(sim, dist, only_passing=True):
    opts = []
    for (a, b) in sim.candidates:
        if only_passing and not sim.passes_gate(a, b):
            continue
        for s, t in ((a, b), (b, a)):
            if s in dist:
                opts.append((dist[s] + sim.L[(a, b) if a < b else (b, a)], s, t))
    return opts


def nearest_frontier(sim, **_):
    dist, pred = sim.nav()
    c, v, f = _best_frontier(sim, dist)
    return Sim.path_to(pred, v) + [f]


def return_home(sim, D_return=200.0, **_):
    """Naive periodic return: after D_return metres of new tunnel, drive back to the entrance."""
    dist, pred = sim.nav()
    if sim.new_dist_since_home >= D_return and sim.robot != sim.root:
        sim.new_dist_since_home = 0.0
        return Sim.path_to(pred, sim.root)
    c, v, f = _best_frontier(sim, dist)
    return Sim.path_to(pred, v) + [f]


def threshold_closure(sim, var_trigger=4.0, **_):
    """Threshold-triggered active loop closing: when the robot's variance exceeds a trigger,
    drive to the nearest loop closure that would be accepted; otherwise nearest frontier."""
    dist, pred = sim.nav()
    if sim.var(sim.robot) > var_trigger:
        opts = _closure_options(sim, dist)
        if opts:
            c, s, t = min(opts)
            return Sim.path_to(pred, s) + [t]
    c, v, f = _best_frontier(sim, dist)
    return Sim.path_to(pred, v) + [f]


def utility(sim, gamma=0.1, lam=0.02, **_):
    """Uncertainty-aware utility. Frontier: score = 1 (one new junction) - lam * travel.
    Loop closure: score = gamma * (exact drop in total map variance) - lam * travel.
    Only closures that would pass the data-association gate are considered."""
    dist, pred = sim.nav()
    c, v, f = _best_frontier(sim, dist)
    best_score, best_path = 1.0 - lam * c, (v, f)
    for cc, s, t in _closure_options(sim, dist):
        sc = gamma * sim.closure_gain(s, t) - lam * cc
        if sc > best_score:
            best_score, best_path = sc, (s, t)
    s, t = best_path
    return Sim.path_to(pred, s) + [t]


def lookahead_options(sim, dist):
    """Frontiers that would create a closable loop the moment they are visited.

    The robot sees which junction each tunnel at a visited junction leads to, so it knows
    when an unvisited junction f is adjacent to two visited junctions v and w. Visiting f
    via v and then driving f->w closes a loop. In the pose graph that pair of new
    measurements acts like one resistor of q*(L_vf + L_fw) in series between v and w, so
    the gate test and the variance drop are exact and computable before the robot moves:
        gate:  R_eff(v, w) + q*(L_vf + L_fw) <= gate^2
        gain:  Sherman-Morrison drop in total variance for that series resistor
    Returns (travel to f, travel incl. the closing tunnel, gain, via, f).
    A tree has no such frontier, so on chains and trees this adds nothing.
    """
    out = []
    for v, dv in dist.items():
        for f in sim.G[v]:
            if f in sim.visited:
                continue
            Lvf = sim.L[sim._k(v, f)]
            for w in sim.G[f]:
                if w == v or w not in sim.visited:
                    continue
                Lfw = sim.L[sim._k(f, w)]
                R = sim.q * (Lvf + Lfw)
                if sim.reff(v, w) + R > sim.gate2:
                    continue
                ix, S = sim.cov()
                u = sim._uvec(v, w)
                s = S @ u
                gain = float((s @ s) / (R + u @ s))
                out.append((dv + Lvf, dv + Lvf + Lfw, gain, v, f))
    return out


def utility_lookahead(sim, gamma=0.1, lam=0.02, **_):
    """Our policy, v2. Same scores as v1, plus a one-step lookahead option:
    frontier that opens a closable loop: score = 1 + gamma*gain - lam*(travel incl. closing tunnel).
    Closing the loop on the next decision is then handled by the v1 closure scoring.
    With no lookahead options (chain, tree) this is exactly v1, and v1 on a chain or tree is
    exactly nearest frontier."""
    dist, pred = sim.nav()
    c, v, f = _best_frontier(sim, dist)
    best_score, best_path = 1.0 - lam * c, (v, f)
    for cc, s, t in _closure_options(sim, dist):
        sc = gamma * sim.closure_gain(s, t) - lam * cc
        if sc > best_score:
            best_score, best_path = sc, (s, t)
    for c_f, c_tot, gain, via, fr in lookahead_options(sim, dist):
        sc = 1.0 + gamma * gain - lam * c_tot
        if sc > best_score:
            best_score, best_path = sc, (via, fr)
    s, t = best_path
    return Sim.path_to(pred, s) + [t]


POLICIES = {
    "Nearest frontier": nearest_frontier,
    "Periodic return": return_home,
    "Threshold closure": threshold_closure,
    "Uncertainty-aware (ours)": utility,
    "Lookahead (ours, v2)": utility_lookahead,
}


def run(G, start, policy, q=0.05, gate_sigma=3.0, noise_seed=0, log_error=False, **kw):
    sim = Sim(G, start, q=q, gate_sigma=gate_sigma, noise_seed=noise_seed, log_error=log_error)
    steps = 0
    while not sim.done():
        sim.follow(policy(sim, **kw))
        steps += 1
        if steps > 5000:
            raise RuntimeError("policy did not terminate")
    return sim
