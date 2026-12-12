"""Generate paper/paper.tex from results_swe/phase7 (all numbers come from the run files)."""
import json, glob, numpy as np
from scipy import stats
R = "results_swe/phase7/"
S = json.load(open(R + "summary.json")); B = json.load(open(R + "benchmark.json"))
KINDS = ["fno", "mlp", "quantum", "quantum_noent", "matched"]
NAME = {"fno": "FNO", "mlp": "FNO+MLP", "quantum": "FNO+Qiskit", "quantum_noent": "FNO+Qiskit, no CNOT", "matched": "FNO+matched"}
runs = {k: {} for k in KINDS}
for f in glob.glob(R + "runs/*.json"):
    r = json.load(open(f)); runs[r["kind"]][r["seed"]] = r
seeds = sorted(runs["fno"]); n = len(seeds)
assert all(sorted(runs[k]) == seeds for k in KINDS)
arr = lambda k, f: np.array([f(runs[k][s]) for s in seeds])
one = lambda r: 100 * r["scores"]["test"]["one_step"]["rel_l2_all"]
tc = stats.t.ppf(0.975, n - 1)
def ci(x): h = tc * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - h, x.mean() + h

acc = []
for k in KINDS:
    v = arr(k, one); m, lo, hi = ci(v)
    g = lambda var, key: arr(k, lambda r: r["scores"]["test"]["one_step"][var][key]).mean()
    mass = arr(k, lambda r: r["scores"]["test"]["rollout_mass_error"]).mean()
    acc.append(f"{NAME[k]} & {runs[k][seeds[0]]['parameters']:,} & {runs[k][seeds[0]]['core_parameters']} & {m:.3f} & {v.std(ddof=1):.3f} & [{lo:.3f}, {hi:.3f}] & {g('h - 1','rmse')*1e4:.2f} & {mass*1e4:.2f} \\\\")
cmpr = []
for key, lab in [("fno", "FNO"), ("matched", "FNO+matched"), ("quantum_noent", "FNO+Qiskit, no CNOT"), ("mlp", "FNO+MLP (secondary)")]:
    c = S["comparisons"][key]
    cmpr.append(f"{lab} & {c['rel'][0]:+.1f} & [{c['rel'][1]:+.1f}, {c['rel'][2]:+.1f}] & {c['wins']}/{n} & {c['t_p']:.3f} & " + (f"{c['holm']:.3f}" if 'holm' in c else "--") + f" & {c['w_p']:.3f} \\\\")
roll = []
for k in KINDS:
    a = np.array([runs[k][s]["scores"]["test"]["rollout_rel_l2"] for s in seeds]) * 100
    roll.append(NAME[k] + " & " + " & ".join(f"{a[:, j].mean():.2f}" for j in range(5)) + " \\\\")
GN = {"bigger_bumps": "Taller bumps", "faster_flow": "Faster flow", "narrower_bumps": "Narrower bumps", "more_bumps": "More bumps",
      "gravity_1.5": "Gravity $g=1.5$", "resolution_32": "Grid $32^2$", "resolution_128": "Grid $128^2$", "test": "In-distribution test"}
gen = []
for key, v in S["generalisation"].items():
    m = v["means"]; q = v["quantum_vs_fno"]
    gen.append(f"{GN.get(key, key)} & {m['fno']:.3f} & {m['quantum']:.3f} & {m['matched']:.3f} & {q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}] \\\\")
cost = []
for k in KINDS:
    tm = arr(k, lambda r: r["train_seconds"]).mean() / 60
    b = B[k]
    circ = (runs[k][seeds[0]].get("circuit_stats_training") or {}).get("circuits", 0)
    cost.append(f"{NAME[k]} & {tm:.1f} & {b['train_step_ms']:.0f} & {b['infer_1_ms']:.1f} & {b['infer_20_ms']:.0f} & {circ:,} \\\\")
ref = S["generalisation"]["test"]["reference"]
c0 = S["comparisons"]["fno"]
T = open("paper/template.tex").read()
for key, val in {"@@ACC@@": "\n".join(acc), "@@CMP@@": "\n".join(cmpr), "@@ROLL@@": "\n".join(roll), "@@GEN@@": "\n".join(gen),
                 "@@COST@@": "\n".join(cost), "@@NSEEDS@@": str(n), "@@NOCHANGE@@": f"{ref['no change']:.1f}", "@@LINWAVE@@": f"{ref['linear wave']:.2f}",
                 "@@QFNO@@": f"{c0['rel'][0]:+.1f}", "@@QFNOLO@@": f"{c0['rel'][1]:+.1f}", "@@QFNOHI@@": f"{c0['rel'][2]:+.1f}",
                 "@@OUTCOME@@": S["outcome"].replace("+-", "$\\pm$").replace("%", "\\%"), "@@QMEAN@@": f"{arr('quantum', one).mean():.3f}", "@@FMEAN@@": f"{arr('fno', one).mean():.3f}",
                 "@@RATIO@@": f"{B['quantum']['train_step_ms']/B['fno']['train_step_ms']:.1f}"}.items():
    T = T.replace(key, val)
open("paper/paper.tex", "w").write(T)
print("ok", S["outcome"])
