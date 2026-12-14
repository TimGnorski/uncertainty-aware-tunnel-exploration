// Runs the browser core on every preset and compares to the Python simulator's results.
const fs = require("fs"), path = require("path");
const { Sim } = require(path.join(__dirname, "core.js"));
const maps = JSON.parse(fs.readFileSync(path.join(__dirname, "maps.json")));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "py_ref.json")));
const P = { nearest: {}, threshold: { varTrigger: 2.0 }, ours: { gamma: 0.1, lam: 0.02 } };
let n = 0, exact = 0, worst = 0; const bad = [];
for (const r of ref) {
  const set = maps.sets.find(s => s.key === r.set), m = set.maps.find(x => x.seed === r.seed);
  const sim = new Sim(m, { q: r.q }).runToEnd(r.pol, P[r.pol]);
  const de = Math.abs(sim.mapError() - r.err), dd = Math.abs(sim.dist - r.dist);
  n++; worst = Math.max(worst, de);
  if (de < 1e-6 && dd < 1e-6 && sim.closuresOk === r.ok && sim.closuresRejected === r.rej) exact++;
  else bad.push([r.set, r.seed, r.q, r.pol, r.err.toFixed(3), sim.mapError().toFixed(3), r.dist.toFixed(1), sim.dist.toFixed(1)]);
}
console.log(`${exact}/${n} runs identical to Python (error, distance, closures accepted and rejected)`);
if (bad.length) console.log("mismatches:", bad);
