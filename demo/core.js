/* Tunnel exploration simulator: a line-by-line port of tunnel_explore/sim.py (EECE 5650).
   Same pose-graph back-end, gate, Dijkstra, and policies, so the demo runs the same rules
   as the Python that produced the report figures. Checked against Python by verify.js. */
(function () {
  "use strict";

  // ---------- small dense linear algebra (n <= 99) ----------
  function cholesky(A, n) {               // A: Float64Array n*n, SPD. Returns lower L.
    const L = new Float64Array(n * n);
    for (let j = 0; j < n; j++) {
      let s = A[j * n + j];
      for (let k = 0; k < j; k++) s -= L[j * n + k] * L[j * n + k];
      const d = Math.sqrt(s);
      L[j * n + j] = d;
      for (let i = j + 1; i < n; i++) {
        let t = A[i * n + j];
        for (let k = 0; k < j; k++) t -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = t / d;
      }
    }
    return L;
  }
  function cholSolve(L, n, b) {            // solve L L^T x = b, b: Float64Array n
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k];
      y[i] = s / L[i * n + i];
    }
    const x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
      x[i] = s / L[i * n + i];
    }
    return x;
  }
  function inverse(A, n) {
    const L = cholesky(A, n), S = new Float64Array(n * n), e = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      e.fill(0); e[j] = 1;
      const c = cholSolve(L, n, e);
      for (let i = 0; i < n; i++) S[i * n + j] = c[i];
    }
    return S;
  }

  // ---------- binary heap ordered like Python heapq on (d, u) ----------
  function Heap() { this.a = []; }
  Heap.prototype.less = function (x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); };
  Heap.prototype.push = function (x) {
    const a = this.a; a.push(x); let i = a.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (this.less(a[i], a[p])) { [a[i], a[p]] = [a[p], a[i]]; i = p; } else break; }
  };
  Heap.prototype.pop = function () {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last; let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < a.length && this.less(a[l], a[m])) m = l;
        if (r < a.length && this.less(a[r], a[m])) m = r;
        if (m === i) break; [a[i], a[m]] = [a[m], a[i]]; i = m;
      }
    }
    return top;
  };

  const key = (a, b) => (a < b ? a + "," + b : b + "," + a);

  // ---------- simulator ----------
  function Sim(map, opt) {
    opt = opt || {};
    this.map = map;
    this.q = opt.q != null ? opt.q : 0.05;
    this.gate2 = Math.pow(opt.gate != null ? opt.gate : 3.0, 2);
    this.root = map.root;
    this.N = map.pos.length;
    this.adj = map.adj;
    const p0 = map.pos[map.root];
    this.pos = map.pos.map(p => [p[0] - p0[0], p[1] - p0[1]]);   // truth, entrance at 0
    this.L = new Map(); this.z = new Map();
    for (const [a, b, len, z0, z1] of map.edges) { this.L.set(key(a, b), len); this.z.set(key(a, b), [z0, z1]); }
    this.robot = this.root;
    this.visited = new Set([this.root]);
    this.measured = new Set();
    this.measuredList = [];            // insertion order, for drawing
    this.candidates = new Set();       // insertion order like Python set is NOT guaranteed; see verify.js
    this.dist = 0;
    this.closuresOk = 0; this.closuresRejected = 0;
    this.closureEdges = [];
    this._ix = new Map(); this._n = 0; this._S = new Float64Array(0);   // covariance, rows in visit order
    this._est = null;
    this.log = [];
    this.path = [];
    this.decision = null;
    this._record();
  }

  Sim.prototype.len = function (a, b) { return this.L.get(key(a, b)); };

  Sim.prototype._index = function () {
    const nodes = [...this.visited].filter(n => n !== this.root).sort((x, y) => x - y);
    const ix = new Map(); nodes.forEach((n, i) => ix.set(n, i));
    return { nodes, ix };
  };
  Sim.prototype._laplacian = function () {
    const { nodes, ix } = this._index(), n = nodes.length, Lap = new Float64Array(n * n);
    for (const k of this.measured) {
      const [a, b] = k.split(",").map(Number), w = 1 / (this.q * this.L.get(k));
      for (const u of [a, b]) if (ix.has(u)) Lap[ix.get(u) * n + ix.get(u)] += w;
      if (ix.has(a) && ix.has(b)) { Lap[ix.get(a) * n + ix.get(b)] -= w; Lap[ix.get(b) * n + ix.get(a)] -= w; }
    }
    return { nodes, ix, n, Lap };
  };
  // Covariance kept current with O(n^2) updates instead of an O(n^3) re-inversion (matches sim.py)
  Sim.prototype.cov = function () { return { ix: this._ix, n: this._n, S: this._S }; };
  Sim.prototype._covAddJunction = function (u, v) {      // append row/column: var(v) = var(u) + qL
    const n = this._n, S = this._S, ix = this._ix, T = new Float64Array((n + 1) * (n + 1));
    const iu = ix.has(u) ? ix.get(u) : -1, r = this.q * this.len(u, v);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) T[i * (n + 1) + j] = S[i * n + j];
      const c = iu >= 0 ? S[i * n + iu] : 0;
      T[i * (n + 1) + n] = c; T[n * (n + 1) + i] = c;
    }
    T[n * (n + 1) + n] = (iu >= 0 ? S[iu * n + iu] : 0) + r;
    ix.set(v, n); this._n = n + 1; this._S = T;
  };
  Sim.prototype._covAddClosure = function (a, b) {       // rank-one Sherman-Morrison downdate
    const [s, uSu] = this._Su(a, b), n = this._n, S = this._S, w = 1 / (this.q * this.len(a, b)), f = w / (1 + w * uSu);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S[i * n + j] -= f * s[i] * s[j];
  };
  Sim.prototype.varOf = function (v) {
    const { ix, n, S } = this.cov();
    return ix.has(v) ? S[ix.get(v) * n + ix.get(v)] : 0;
  };
  Sim.prototype._Su = function (a, b) {          // returns [S u, u.S.u] for u = e_a - e_b
    const { ix, n, S } = this.cov(), s = new Float64Array(n);
    const ia = ix.has(a) ? ix.get(a) : -1, ib = ix.has(b) ? ix.get(b) : -1;
    for (let i = 0; i < n; i++) s[i] = (ia >= 0 ? S[i * n + ia] : 0) - (ib >= 0 ? S[i * n + ib] : 0);
    const uSu = (ia >= 0 ? s[ia] : 0) - (ib >= 0 ? s[ib] : 0);
    return [s, uSu];
  };
  Sim.prototype.reff = function (a, b) { return this._Su(a, b)[1]; };
  Sim.prototype.closureGain = function (a, b) {   // exact drop in total variance (Sherman-Morrison)
    const [s, uSu] = this._Su(a, b), w = 1 / (this.q * this.len(a, b));
    let ss = 0; for (let i = 0; i < s.length; i++) ss += s[i] * s[i];
    return w * ss / (1 + w * uSu);
  };
  Sim.prototype.passesGate = function (a, b) { return this.reff(a, b) + this.q * this.len(a, b) <= this.gate2; };

  Sim.prototype.estimate = function () {
    if (this._est) return this._est;
    const { nodes, ix, n, Lap } = this._laplacian();
    const rx = new Float64Array(n), ry = new Float64Array(n);
    for (const k of this.measured) {
      const [a, b] = k.split(",").map(Number), Lk = this.L.get(k), w = 1 / (this.q * Lk), z = this.z.get(k), sd = Math.sqrt(this.q * Lk);
      const zx = this.pos[b][0] - this.pos[a][0] + sd * z[0], zy = this.pos[b][1] - this.pos[a][1] + sd * z[1];
      if (ix.has(b)) { rx[ix.get(b)] += w * zx; ry[ix.get(b)] += w * zy; }
      if (ix.has(a)) { rx[ix.get(a)] -= w * zx; ry[ix.get(a)] -= w * zy; }
    }
    const est = new Map([[this.root, [0, 0]]]);
    if (n) {
      const Lc = cholesky(Lap, n), X = cholSolve(Lc, n, rx), Y = cholSolve(Lc, n, ry);
      nodes.forEach((v, i) => est.set(v, [X[i], Y[i]]));
    }
    return (this._est = est);
  };
  Sim.prototype.mapError = function () {
    const est = this.estimate(); let s = 0;
    for (const v of this.visited) { const e = est.get(v), p = this.pos[v]; s += (e[0] - p[0]) ** 2 + (e[1] - p[1]) ** 2; }
    return Math.sqrt(s / this.visited.size);
  };
  Sim.prototype._record = function () {
    this.log.push({ dist: this.dist, coverage: this.visited.size / this.N, rms: this.mapError(), closures: this.closuresOk });
  };
  Sim.prototype.done = function () { return this.visited.size === this.N; };

  // returns an event describing what happened, for the renderer
  Sim.prototype.move = function (v) {
    const u = this.robot, k = key(u, v), Ld = this.L.get(k);
    this.dist += Ld;
    let ev;
    if (this.measured.has(k)) ev = { type: "reloc" };
    else if (!this.visited.has(v)) {
      this.measured.add(k); this.measuredList.push([u, v]); this.visited.add(v);
      for (const w of this.adj[v]) { const kk = key(v, w); if (this.visited.has(w) && !this.measured.has(kk)) this.candidates.add(kk); }
      this._covAddJunction(u, v); this._est = null; ev = { type: "new" };
    } else if (this.passesGate(u, v)) {
      this.measured.add(k); this.measuredList.push([u, v]); this.candidates.delete(k);
      this.closuresOk++; this.closureEdges.push([u, v]);
      this._covAddClosure(u, v); this._est = null; ev = { type: "close" };
    } else { this.closuresRejected++; ev = { type: "reject" }; }
    this.robot = v; this._record();
    ev.u = u; ev.v = v; ev.len = Ld;
    return ev;
  };

  Sim.prototype.nav = function () {                 // Dijkstra over visited junctions only
    const dist = new Map([[this.robot, 0]]), pred = new Map([[this.robot, null]]), pq = new Heap();
    pq.push([0, this.robot]);
    while (pq.a.length) {
      const [d, u] = pq.pop();
      if (d > dist.get(u)) continue;
      for (const w of this.adj[u]) {
        if (!this.visited.has(w)) continue;
        const nd = d + this.len(u, w);
        if (nd < (dist.has(w) ? dist.get(w) : Infinity)) { dist.set(w, nd); pred.set(w, u); pq.push([nd, w]); }
      }
    }
    return { dist, pred };
  };
  function pathTo(pred, t) { const p = []; while (t !== null) { p.push(t); t = pred.get(t); } return p.reverse(); }

  function bestFrontier(sim, dist) {
    let best = null;
    for (const [v, dv] of dist) for (const f of sim.adj[v]) {
      if (sim.visited.has(f)) continue;
      const c = dv + sim.len(v, f);
      if (best === null || c < best[0]) best = [c, v, f];
    }
    return best;
  }
  function closureOptions(sim, dist) {
    const opts = [];
    for (const k of sim.candidates) {
      const [a, b] = k.split(",").map(Number);
      if (!sim.passesGate(a, b)) continue;
      for (const [s, t] of [[a, b], [b, a]]) if (dist.has(s)) opts.push([dist.get(s) + sim.len(a, b), s, t]);
    }
    return opts;
  }

  const POLICIES = {
    nearest(sim) {
      const { dist, pred } = sim.nav(), [c, v, f] = bestFrontier(sim, dist);
      return { path: pathTo(pred, v).concat([f]), kind: "frontier", target: f, travel: c };
    },
    threshold(sim, p) {
      const trig = p.varTrigger != null ? p.varTrigger : 2.0;
      const { dist, pred } = sim.nav();
      if (sim.varOf(sim.robot) > trig) {
        const opts = closureOptions(sim, dist);
        if (opts.length) {
          opts.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
          const [c, s, t] = opts[0];
          return { path: pathTo(pred, s).concat([t]), kind: "closure", target: t, via: s, travel: c };
        }
      }
      const [c, v, f] = bestFrontier(sim, dist);
      return { path: pathTo(pred, v).concat([f]), kind: "frontier", target: f, travel: c };
    },
    ours(sim, p) {
      const gamma = p.gamma != null ? p.gamma : 0.1, lam = p.lam != null ? p.lam : 0.02;
      const { dist, pred } = sim.nav(), [c, v, f] = bestFrontier(sim, dist);
      let best = { score: 1 - lam * c, s: v, t: f, kind: "frontier", travel: c, gain: 0 };
      const loops = new Set();
      for (const [cc, s, t] of closureOptions(sim, dist)) {
        loops.add(key(s, t));
        const g = sim.closureGain(s, t), sc = gamma * g - lam * cc;
        if (sc > best.score) best = { score: sc, s, t, kind: "closure", travel: cc, gain: g };
      }
      return { path: pathTo(pred, best.s).concat([best.t]), kind: best.kind, target: best.t, via: best.s,
               travel: best.travel, gain: best.gain, score: best.score, frontierScore: 1 - lam * c, options: loops.size };
    },
  };

  // Advance one tunnel. Plans a new route when the previous one is used up.
  Sim.prototype.step = function (policy, params) {
    if (this.done()) return null;
    if (this.path.length < 2) {
      this.decision = POLICIES[policy](this, params || {});
      this.path = this.decision.path.slice();
      if (this.path[0] !== this.robot) throw new Error("path does not start at robot");
    }
    this.path.shift();
    return this.move(this.path[0]);
  };

  Sim.prototype.runToEnd = function (policy, params) {
    let guard = 0;
    while (!this.done()) { this.step(policy, params); if (++guard > 200000) throw new Error("no termination"); }
    return this;
  };

  const API = { Sim, POLICIES, key };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else window.TunnelSim = API;
})();
