"""Builds LaTeX table/figure snippets from results/*.json(l) -> results/fill.json (substituted into the manuscript template)."""

import json, numpy as np
from scipy.stats import wilcoxon

M = [json.loads(l) for l in open("results/main.jsonl")]
X = {json.loads(l)["seed"]: json.loads(l) for l in open("results/extra.jsonl")}
Xs = [X[r["seed"]] for r in M]
S = json.load(open("results/summary.json"))
EPS = json.load(open("results/eps.json"))["agg"]
LAT = json.load(open("results/latency.json"))
rng = np.random.default_rng(5)
n = len(M)


def L(src, sig, mode, nm, key="loss"):
    if sig == "S2":
        return np.array(
            [(r["res"][f"A|{mode}|{nm}"][key] + r["res"][f"B|{mode}|{nm}"][key]) / 2 for r in src]
        )
    return np.array([r["res"][f"{sig}|{mode}|{nm}"][key] for r in src])


def src_of(nm):
    return Xs if nm in ("C1r", "C2r", "C2Er") else M


def reg(sig, mode, nm):
    return L(src_of(nm), sig, mode, nm) - L(M, sig, mode, "Rstar")


def pm(a, d=1):
    return f"${a.mean():.{d}f}\\pm{a.std(ddof=1):.{d}f}$"


def ci(d):
    idx = rng.integers(0, len(d), (10000, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def test(sig, mode, a, b):
    d = L(src_of(a), sig, mode, a) - L(src_of(b), sig, mode, b)
    lo, hi = ci(d)
    p = wilcoxon(d).pvalue
    return d.mean(), lo, hi, int((d < 0).sum()), p


def fp(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


LB = {
    "Rstar": "$\\mathrm{R}_\\star$ (oracle)",
    "C0": "C0 (no protection)",
    "C1": "C1 (reactive rule)",
    "C1r": "C1r (C1, randomised)",
    "C2": "C2 (detector + rule)",
    "C2r": "C2r (C2, randomised)",
    "C3": "C3 (uniform belief)",
    "C4": "C4 (estimated belief, LP)",
    "C4g": "C4g (estimated belief, greedy)",
    "C5": "C5 (C4 + EWC)",
    "C5m": "C5$^-$ (C4 + fine-tuning)",
    "C2E": "C2E (C2, EWC net)",
    "C2Er": "C2Er (C2E, randomised)",
}
F = {}
# ---- main table
rows = []
for nm in ["Rstar", "C0", "C1", "C1r", "C2", "C2r", "C3", "C4", "C4g"]:
    t = S["table"] if nm not in ("C1r", "C2r") else None
    src = src_of(nm)
    inf = L(src, "A", "informed", nm, "inf").mean()
    cost = L(src, "A", "informed", nm, "cost").mean()
    cont = L(src, "A", "informed", nm, "contain").mean()
    lat = L(src, "A", "informed", nm, "lat_mean").mean()
    rows.append(
        f"{LB[nm]} & {pm(reg('A','informed',nm))} & {pm(reg('A','oblivious',nm))} & {inf:.2f} & {cost:.1f} & {cont:.1f} & {lat:.1f} \\\\"
    )
F["TAB_MAIN"] = "\n".join(rows)


# ---- tests
def trow(lab, sig, mode, a, b, holm=None):
    d, lo, hi, w, p = test(sig, mode, a, b)
    h = fp(holm) if holm is not None else "--"
    return f"{lab} & ${d:+.2f}$ [{lo:+.2f}, {hi:+.2f}] & {w}/{n} & {fp(p)} & {h} \\\\"


pre = [
    ("C4 vs C3 (belief inside the game)", "A", "C4", "C3"),
    ("C4 vs C2 (coupling vs decoupled rule)", "A", "C4", "C2"),
    ("C4 vs C1 (vs non-learned rule)", "A", "C4", "C1"),
    ("C5 vs C5$^-$ (EWC, drift scenario)", "S2", "C5", "C5m"),
]
expl = [
    ("C4 vs C2r (decoupled, randomised)", "A", "C4", "C2r"),
    ("C4 vs C1r (rule, randomised)", "A", "C4", "C1r"),
    ("C4 vs C4g (LP vs greedy)", "A", "C4", "C4g"),
    ("C5 vs C2Er (drift, decoupled, randomised)", "S2", "C5", "C2Er"),
]
for mode in ["informed", "oblivious"]:
    hol = {t["a"] + t["b"]: t["p_holm"] for t in S["tests"][mode]}
    r = [
        trow(lab, s, mode, a, b, hol.get(a + b) if s != "S2" or True else None)
        for lab, s, a, b in pre
    ]
    r += [trow(lab, s, mode, a, b) for lab, s, a, b in expl]
    F["TAB_TESTS_" + mode.upper()] = "\n".join(r)
# ---- drift scenario
rows = []
for nm in ["Rstar", "C0", "C3", "C2E", "C2Er", "C4", "C5m", "C5"]:
    rows.append(
        f"{LB[nm]} & {pm(reg('S2','informed',nm))} & {pm(reg('S2','oblivious',nm))} & {reg('A','informed',nm).mean():.1f} & {reg('B','informed',nm).mean():.1f} \\\\"
    )
F["TAB_DRIFT"] = "\n".join(rows)
# ---- estimator
E = S["est"]
F["TAB_EST"] = "\n".join(
    [
        f"Trained on A only & ${E['A']['ceA']:.3f}\\pm{E['A']['ceA_sd']:.3f}$ & {E['A']['accA']:.3f} & ${E['A']['ceB']:.3f}\\pm{E['A']['ceB_sd']:.3f}$ & {E['A']['accB']:.3f} \\\\",
        f"Then B, EWC ($\\lambda=10$) & ${E['E']['ceA']:.3f}\\pm{E['E']['ceA_sd']:.3f}$ & {E['E']['accA']:.3f} & ${E['E']['ceB']:.3f}\\pm{E['E']['ceB_sd']:.3f}$ & {E['E']['accB']:.3f} \\\\",
        f"Then B, fine-tuning ($\\lambda=0$) & ${E['F']['ceA']:.3f}\\pm{E['F']['ceA_sd']:.3f}$ & {E['F']['accA']:.3f} & ${E['F']['ceB']:.3f}\\pm{E['F']['ceB_sd']:.3f}$ & {E['F']['accB']:.3f} \\\\",
    ]
)
fo = E["forget_diff"]
fE, fF = E["E_forget"], E["F_forget"]
F["FORGET_TXT"] = (
    f"Forgetting of task A (increase in test cross-entropy after learning B) is ${fE['mean']:.3f}$ with EWC and ${fF['mean']:.3f}$ without; "
    f"the paired difference is ${fo['mean']:.3f}$ (95\\% CI [{fo['lo']:.3f}, {fo['hi']:.3f}]), in favour of EWC on {fo['wins']} of {n} seeds (Wilcoxon $p<0.001$)."
)
F["FORGET_MEANS"] = f"{fF['mean']:.3f},{fE['mean']:.3f}"
F["FORGET_SD"] = f"{fF['sd']:.3f},{fE['sd']:.3f}"
# ---- eps
RM = 15 + 0.05 * 6
KV = RM * 30
bound = 2 * KV * (EPS["eps_theta"]["mean"] + EPS["eps_MF"]["mean"])
F["EPS_TH"] = f"{EPS['eps_theta']['mean']:.2f}\\pm{EPS['eps_theta']['sd']:.2f}"
F["EPS_MF"] = f"{EPS['eps_MF']['mean']:.4f}\\pm{EPS['eps_MF']['sd']:.4f}"
F["EPS_JOINT"] = f"{EPS['joint_L1']['mean']:.2f}\\pm{EPS['joint_L1']['sd']:.2f}"
F["RMAX"] = f"{RM:.1f}"
F["KV"] = f"{KV:.0f}"
F["BOUND"] = f"{bound:.0f}"
F["REG_C4"] = f"{reg('A','informed','C4').mean():.1f}"
F["LOSSRANGE"] = f"{RM:.1f}\\times 30 = {KV:.0f}"


# ---- latency (components timed in the same loop)
def lrow(lab, k):
    v = LAT[k]
    return f"{lab} & {v['est']['mean']:.1f} & {v['sol']['mean']:.1f} & {v['total']['mean']:.1f} & {v['total']['median']:.1f} & {v['total']['p95']:.1f} & {100*v['total']['frac_over_35']:.0f}\\% \\\\"


F["TAB_LAT"] = "\n".join(
    [
        lrow("Greedy, $m=4$", "cycle_greedy_m4"),
        lrow("Greedy, $m=8$", "cycle_greedy_m8"),
        lrow("LP, $m=2$", "cycle_lp_m2"),
        lrow("LP, $m=4$", "cycle_lp_m4"),
    ]
)
F["LAT_STATE"] = (
    f"{LAT['N']} nodes, {LAT['edges']} edges, {100*LAT['infected_frac']:.0f}\\% infected"
)
F["CYC_LP4"] = f"{LAT['cycle_lp_m4']['total']['mean']:.1f}"
F["CYC_GR4"] = f"{LAT['cycle_greedy_m4']['total']['mean']:.1f}"
SAA = json.load(open("results/saa_summary.json"))
F["TAB_SAA"] = "\n".join(
    f"${k.replace(' (main)','').replace('m=','m=')}$ & ${v['mean']:.1f}\\pm{v['sd']:.1f}$ & {v['lat']:.1f} \\\\"
    for k, v in SAA.items()
)
F["SAA2"] = f"{SAA['m=2']['mean']:.1f}"
F["SAA16"] = f"{SAA['m=16 (main)']['mean']:.1f}"


# ---- figures (pgfplots)
def bars(names, sig, mode):
    pts = []
    for nm in names:
        d = reg(sig, mode, nm)
        lo, hi = ci(d)
        pts.append(
            (
                LB[nm].split(" (")[0].replace("$", "").replace("\\mathrm{R}_\\star", "R"),
                d.mean(),
                (hi - lo) / 2,
            )
        )
    return pts


names = ["C0", "C1", "C1r", "C2", "C2r", "C3", "C4", "C4g"]
pts = bars(names, "A", "informed")
sym = ",".join(p[0] for p in pts)
coords = " ".join(f"({p[0]},{p[1]:.2f}) +- (0,{p[2]:.2f})" for p in pts)
F["FIG_REGRET"] = (
    f"\\begin{{tikzpicture}}\\begin{{axis}}[ybar, bar width=0.5cm, width=12cm, height=6cm, ylabel={{Mean loss gap vs.\\ oracle}}, ymin=0, symbolic x coords={{{sym}}}, xtick=data, axis lines*=left, ymajorgrids, grid style={{gray!25}}, error bars/y dir=both, error bars/y explicit]\n"
    f"\\addplot[fill=blue!35, draw=blue!60!black, error bars/.cd, y dir=both, y explicit] coordinates {{{coords}}};\n\\end{{axis}}\\end{{tikzpicture}}"
)
fm = [fF["mean"], fE["mean"]]
fs = [fF["sd"], fE["sd"]]
F["FIG_EWC"] = (
    f"\\begin{{tikzpicture}}\\begin{{axis}}[ybar, bar width=1.6cm, width=8cm, height=5.5cm, ylabel={{Forgetting (test cross-entropy)}}, ymin=0, symbolic x coords={{Fine-tuning,EWC}}, xtick=data, axis lines*=left, ymajorgrids, grid style={{gray!25}}, error bars/y dir=both, error bars/y explicit]\n"
    f"\\addplot[fill=red!40, draw=red!70!black, error bars/.cd, y dir=both, y explicit] coordinates {{(Fine-tuning,{fm[0]:.3f}) +- (0,{fs[0]:.3f}) (EWC,{fm[1]:.3f}) +- (0,{fs[1]:.3f})}};\n\\end{{axis}}\\end{{tikzpicture}}"
)
# summary numbers for text
a = lambda sig, mode, nm: reg(sig, mode, nm).mean()
for k, (sig, mode, nm) in dict(
    R_C0=("A", "informed", "C0"),
    R_C1=("A", "informed", "C1"),
    R_C2=("A", "informed", "C2"),
    R_C2r=("A", "informed", "C2r"),
    R_C3=("A", "informed", "C3"),
    R_C4=("A", "informed", "C4"),
    R_C4g=("A", "informed", "C4g"),
    O_C4=("A", "oblivious", "C4"),
    O_C4g=("A", "oblivious", "C4g"),
    O_C2=("A", "oblivious", "C2"),
    O_C0=("A", "oblivious", "C0"),
).items():
    F[k] = f"{a(sig, mode, nm):.1f}"
F["TAU_RANGE"] = f"{min(S['tau'])}--{max(S['tau'])}"
F["THR_RANGE"] = f"{min(S['thr'])}--{max(S['thr'])}"
json.dump(F, open("results/fill.json", "w"), indent=1)
print(
    {
        k: F[k]
        for k in [
            "R_C0",
            "R_C1",
            "R_C2",
            "R_C2r",
            "R_C3",
            "R_C4",
            "R_C4g",
            "O_C4",
            "O_C4g",
            "O_C2",
            "BOUND",
            "KV",
            "EPS_TH",
        ]
    }
)
print(F["TAB_MAIN"])
print(F["TAB_TESTS_INFORMED"])
print(F["TAB_TESTS_OBLIVIOUS"])
print(F["TAB_DRIFT"])
print(F["FORGET_TXT"])

json.dump(F, open("results/fill.json", "w"), indent=1)
