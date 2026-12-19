"""Main comparison (Sec. Comparative Evaluation). Usage: python run_main.py SEED [SEED ...]
Appends one JSON line per seed to results/main.jsonl (skips seeds already done)."""

import sys, json, os, time
from sim import *

P = P0
LAM = 10.0
M_LP = 16
M_GR = 8
N_EVAL_G, N_EVAL_E = 5, 2
LP = lambda *a: solve_lp(*a)
GR = lambda *a: solve_greedy(*a)
done = set()
if os.path.exists("results/main.jsonl"):
    done = {json.loads(l)["seed"] for l in open("results/main.jsonl")}
for seed in map(int, sys.argv[1:]):
    if seed in done:
        continue
    t0 = time.time()
    rng = np.random.default_rng(seed)
    XA, yA = simulate_data(P, rng, "A", 100, 6)
    XB, yB = simulate_data(P, rng, "B", 100, 6)
    TA = simulate_data(P, rng, "A", 15, 2)
    TB = simulate_data(P, rng, "B", 15, 2)
    netA = MLP(XA.shape[1], P["hidden"], rng)
    train(netA, XA, yA, rng, epochs=15)
    F = netA.fisher(XA, yA)
    star = {k: v.copy() for k, v in netA.p.items()}
    netE = netA.copy()
    train(netE, XB, yB, rng, epochs=15, lam=LAM, fisher=F, star=star)
    netF = netA.copy()
    train(netF, XB, yB, rng, epochs=15, lam=0.0)
    est = {
        n: dict(A=ce_acc(m, *TA), B=ce_acc(m, *TB))
        for n, m in [("A", netA), ("E", netE), ("F", netF)]
    }
    # tune C1 / C2 thresholds on validation episodes (signature A, informed attacker)
    val = []
    for _ in range(4):
        G = make_graph(P["N"], rng, P)
        val += [(G, make_episode(G, P, rng, "A")) for _ in range(3)]

    def vloss(pf):
        return np.mean([run_episode(G, P, pf, ep, "informed")["loss"] for G, ep in val])

    tau = min([0.2, 0.3, 0.4, 0.5, 0.6], key=lambda x: vloss(pol_reactive(P, x)))
    thr = min([0.3, 0.4, 0.5, 0.6, 0.7], key=lambda x: vloss(pol_decoupled(P, netA, x)))
    thrE = thr
    pols = {m: {} for m in ["informed", "oblivious"]}
    for mode in pols:
        pols[mode] = {
            "Rstar": pol_oracle(P, mode),
            "C0": pol_none(None, P),
            "C1": pol_reactive(P, tau),
            "C2": pol_decoupled(P, netA, thr),
            "C2E": pol_decoupled(P, netE, thr),
            "C3": pol_uniform(P, M_LP),
            "C4": pol_belief(P, netA, M_LP, LP, seed),
            "C4g": pol_belief(P, netA, M_GR, GR, seed),
            "C5": pol_belief(P, netE, M_LP, LP, seed),
            "C5m": pol_belief(P, netF, M_LP, LP, seed),
        }
    res = {}
    for sig in ["A", "B"]:
        eps = []
        for _ in range(N_EVAL_G):
            G = make_graph(P["N"], rng, P)
            eps += [(G, make_episode(G, P, rng, sig)) for _ in range(N_EVAL_E)]
        for mode in pols:
            for name, pf in pols[mode].items():
                rr = [run_episode(G, P, pf, ep, mode) for G, ep in eps]
                lat = np.concatenate([r["lat"] for r in rr]) * 1000
                res[f"{sig}|{mode}|{name}"] = dict(
                    loss=np.mean([r["loss"] for r in rr]),
                    inf=np.mean([r["inf"] for r in rr]),
                    cost=np.mean([r["cost"] for r in rr]),
                    contain=np.mean([r["contain"] for r in rr]),
                    lat_mean=lat.mean(),
                    lat_p95=np.percentile(lat, 95),
                )
    rec = dict(
        seed=seed,
        tau=tau,
        thr=thr,
        est={k: {s: list(map(float, v)) for s, v in d.items()} for k, d in est.items()},
        res={k: {a: float(b) for a, b in v.items()} for k, v in res.items()},
        secs=time.time() - t0,
    )
    open("results/main.jsonl", "a").write(json.dumps(rec) + "\n")
    print("seed", seed, "done in", round(rec["secs"]), "s", flush=True)
