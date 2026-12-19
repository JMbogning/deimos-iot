"""Measure eps_theta and eps_MF on 6-node graphs with an EXACT Bayes filter (3^6=729 states). Writes results/eps.json"""

import json, itertools
from sim import *

P6 = dict(P0, N=6, h=1, T=20)
rng = np.random.default_rng(31)
X, y = simulate_data(P6, rng, "A", 150, 6)
net = MLP(X.shape[1], P6["hidden"], rng)
train(net, X, y, rng, epochs=15)
Xv, yv = simulate_data(P6, rng, "A", 20, 2)
print("6-node estimator CE/acc", ce_acc(net, Xv, yv))
ALL = np.array(list(itertools.product(range(3), repeat=6)))
NS = len(ALL)
mu = SIG["A"]
sg = P6["sigma"]


def trans_matrix(G, q):
    Tm = np.zeros((NS, NS))
    for i, s in enumerate(ALL):
        M = br_matching(G, s, q)
        nxt = np.zeros((6, 3))
        nxt[s == S_, 0] = 1
        nxt[s == I_] = [0, 1 - P6["rho"], P6["rho"]]
        nxt[s == R_, 2] = 1
        for e in M:
            u, v = G["E"][e]
            tgt = u if s[u] == S_ else v
            pe = G["p"][e] - G["d"][e] * q[e]
            nxt[tgt] = [1 - pe, pe, 0]
        Tm[:, i] = np.prod(nxt[np.arange(6), ALL], axis=1)  # P(omega'=ALL[j] | omega=ALL[i])
    return Tm


def loglik(o):
    return -((o[:, None, :] - mu[None]) ** 2).sum(-1) / (2 * sg**2)  # (6,3)


res = []
for g in range(20):
    G = make_graph(6, rng, P6)
    nE = len(G["E"])
    Tms = [trans_matrix(G, np.eye(nE)[e]) for e in range(nE)]
    eth, emf, ejoint = [], [], []
    for _ in range(10):
        ep = make_episode(G, P6, rng, "A")
        s = ep["s0"].copy()
        O = np.zeros((P6["T"] + 1, 6, 2))
        O[0] = observe(ep, P6, 0, s)
        prior = np.array([float((a == I_).sum() == 1 and (a != R_).all()) for a in ALL])
        prior /= prior.sum()
        b = None
        for t in range(P6["T"]):
            ll = loglik(O[t])
            lw = ll[np.arange(6), ALL].sum(1)
            bj = (prior if t == 0 else bj_next) * np.exp(lw - lw.max())
            bj /= bj.sum()
            marg = np.stack([np.bincount(ALL[:, u], weights=bj, minlength=3) for u in range(6)])
            mf = np.prod(marg[np.arange(6), ALL], axis=1)
            bth = net.predict(feats(O, t, G, P6["W"]))
            mth = np.prod(bth[np.arange(6), ALL], axis=1)
            emf.append(np.abs(bj - mf).sum())
            eth.append(np.abs(bth - marg).sum())
            ejoint.append(np.abs(bj - mth).sum())
            e = rng.integers(nE)
            q = np.eye(nE)[e]
            H = systematic(q, ep["Uh"][t], ep["perm"][t])
            bj_next = Tms[e] @ bj
            s, _ = transition(G, P6, s, H, q, ep, t)
            O[t + 1] = observe(ep, P6, t + 1, s)
    res.append(
        dict(
            eps_theta=float(np.mean(eth)),
            eps_MF=float(np.mean(emf)),
            joint_L1=float(np.mean(ejoint)),
        )
    )
    print(g, res[-1], flush=True)
agg = {
    k: dict(mean=float(np.mean([r[k] for r in res])), sd=float(np.std([r[k] for r in res], ddof=1)))
    for k in res[0]
}
agg["triangle_ok"] = bool(all(r["joint_L1"] <= r["eps_theta"] + r["eps_MF"] + 1e-9 for r in res))
agg["graphs"] = len(res)
json.dump(dict(agg=agg, per_graph=res), open("results/eps.json", "w"), indent=1)
print(agg)
