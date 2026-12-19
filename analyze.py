import json, numpy as np
from scipy.stats import wilcoxon

R = [json.loads(l) for l in open("results/main.jsonl")]
n = len(R)
rng = np.random.default_rng(0)


def get(sig, mode, name, key="loss"):
    if sig == "S2":
        return np.array(
            [(r["res"][f"A|{mode}|{name}"][key] + r["res"][f"B|{mode}|{name}"][key]) / 2 for r in R]
        )
    return np.array([r["res"][f"{sig}|{mode}|{name}"][key] for r in R])


def boot(d, B=10000):
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def cmp(sig, mode, a, b):
    d = get(sig, mode, a) - get(sig, mode, b)
    lo, hi = boot(d)
    try:
        p = wilcoxon(d).pvalue
    except Exception:
        p = 1.0
    return dict(
        a=a,
        b=b,
        mean_diff=float(d.mean()),
        lo=float(lo),
        hi=float(hi),
        p=float(p),
        wins=int((d < 0).sum()),
    )


def holm(ps):
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1, run)
    return adj


out = dict(n=n, table={}, tests={}, est={}, tau=[r["tau"] for r in R], thr=[r["thr"] for r in R])
names = ["Rstar", "C0", "C1", "C2", "C2E", "C3", "C4", "C4g", "C5", "C5m"]
for sig in ["A", "B", "S2"]:
    for mode in ["informed", "oblivious"]:
        ref = get(sig, mode, "Rstar")
        for nm in names:
            L = get(sig, mode, nm)
            g = lambda k: get(sig, mode, nm, k)
            out["table"][f"{sig}|{mode}|{nm}"] = dict(
                loss=float(L.mean()),
                loss_sd=float(L.std(ddof=1)),
                regret=float((L - ref).mean()),
                regret_sd=float((L - ref).std(ddof=1)),
                inf=float(g("inf").mean()),
                cost=float(g("cost").mean()),
                contain=float(g("contain").mean()),
                lat=float(g("lat_mean").mean()),
                p95=float(g("lat_p95").mean()),
            )
# pre-specified comparisons (primary attacker: informed) + same on oblivious as robustness
pre = [("A", "C4", "C3"), ("A", "C4", "C2"), ("A", "C4", "C1"), ("S2", "C5", "C5m")]
for mode in ["informed", "oblivious"]:
    ts = [cmp(s, mode, a, b) for s, a, b in pre]
    adj = holm([t["p"] for t in ts])
    for t, s_, (s, a, b) in zip(ts, adj, pre):
        t["p_holm"] = float(s_)
        t["sig"] = s
    out["tests"][mode] = ts
    ex = [cmp("S2", mode, "C5", "C2E"), cmp("A", mode, "C4", "C4g"), cmp("S2", mode, "C5", "C4")]
    out["tests"][mode + "_exploratory"] = ex
for k in ["A", "E", "F"]:
    ceA = np.array([r["est"][k]["A"][0] for r in R])
    ceB = np.array([r["est"][k]["B"][0] for r in R])
    accA = np.array([r["est"][k]["A"][1] for r in R])
    accB = np.array([r["est"][k]["B"][1] for r in R])
    out["est"][k] = dict(
        ceA=ceA.mean(),
        ceA_sd=ceA.std(ddof=1),
        ceB=ceB.mean(),
        ceB_sd=ceB.std(ddof=1),
        accA=accA.mean(),
        accB=accB.mean(),
    )
ceA0 = np.array([r["est"]["A"]["A"][0] for r in R])
for k in ["E", "F"]:
    f = np.array([r["est"][k]["A"][0] for r in R]) - ceA0
    out["est"][k + "_forget"] = dict(
        mean=float(f.mean()), sd=float(f.std(ddof=1)), lo=float(boot(f)[0]), hi=float(boot(f)[1])
    )
fd = np.array([r["est"]["F"]["A"][0] - r["est"]["E"]["A"][0] for r in R])
out["est"]["forget_diff"] = dict(
    mean=float(fd.mean()),
    lo=float(boot(fd)[0]),
    hi=float(boot(fd)[1]),
    wins=int((fd > 0).sum()),
    p=float(wilcoxon(fd).pvalue),
)
json.dump(out, open("results/summary.json", "w"), indent=1, default=float)
for mode in ["informed", "oblivious"]:
    print("==", mode)
    for sig in ["A", "S2"]:
        print(
            " ", sig, {nm: round(out["table"][f"{sig}|{mode}|{nm}"]["regret"], 2) for nm in names}
        )
    for t in out["tests"][mode] + out["tests"][mode + "_exploratory"]:
        print(
            "   ",
            t["sig"] if "sig" in t else "",
            t["a"],
            "vs",
            t["b"],
            f"diff {t['mean_diff']:.2f} [{t['lo']:.2f},{t['hi']:.2f}] p={t['p']:.4f}",
            f"holm={t.get('p_holm','-')}",
            "wins",
            t["wins"],
            "/",
            n,
        )
print(out["est"])
