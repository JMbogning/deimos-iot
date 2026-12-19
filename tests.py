"""Independent correctness checks of the components behind the reported numbers. Run: python tests.py"""

import itertools, numpy as np
from sim import *

rng = np.random.default_rng(0)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info)


P = dict(P0, N=9, h=2)


def brute_W(G, s, q):
    idx, src, dst = is_edges(G, s)
    w = G["p"][idx] - G["d"][idx] * q[idx]
    best = 0.0
    for r in range(len(idx) + 1):
        for c in itertools.combinations(range(len(idx)), r):
            nodes = [x for i in c for x in (src[i], dst[i])]
            if len(set(nodes)) == len(nodes):
                best = max(best, w[list(c)].sum())
    return best


# T1: attacker best response is a maximum-weight matching (vs brute force)
bad = 0
for _ in range(60):
    G = make_graph(9, rng, P)
    s = rng.integers(0, 3, 9)
    q = rng.random(len(G["E"]))
    M = br_matching(G, s, q)
    w = (G["p"][M] - G["d"][M] * q[M]).sum()
    nodes = G["E"][M].ravel()
    valid = len(set(nodes)) == len(nodes)
    bad += (abs(w - brute_W(G, s, q)) > 1e-9) or (not valid)
check("T1 best response = max-weight matching (60 random cases)", bad == 0, f"violations={bad}")


# T2: LP optimum equals J_hat at its q and is <= J_hat of random feasible q and of the greedy top-h q (sample-average objective)
def Jhat(G, P, Ss, q):
    return P["ell"] * np.mean([brute_W(G, s, q) for s in Ss]) + P["cD"] * q.sum()


bad = 0
worst = 0
for t in range(12):
    G = make_graph(9, rng, P)
    b = rng.dirichlet(np.ones(3), 9)
    m = 6
    q, obj = solve_lp(G, P, b, m, np.random.default_rng(t), return_obj=True)
    Ss = sample_states(b, m, np.random.default_rng(t))
    j = Jhat(G, P, Ss, q)
    worst = max(worst, abs(j - obj))
    feas = q.sum() <= P["h"] + 1e-7 and q.min() >= -1e-9 and q.max() <= 1 + 1e-9
    cands = []
    for _ in range(40):
        z = np.zeros(len(q))
        z[rng.choice(len(q), P["h"], replace=False)] = 1.0
        cands.append(z)
        cands.append(rng.dirichlet(np.ones(len(q))) * P["h"] * rng.random())
    cands = [np.minimum(c, 1) for c in cands]
    cands = [c for c in cands if c.sum() <= P["h"] + 1e-9]
    bad += (not feas) or any(Jhat(G, P, Ss, c) < obj - 1e-7 for c in cands)
check(
    "T2 LP value = sample-average J at its solution; no feasible competitor is better",
    bad == 0 and worst < 1e-6,
    f"violations={bad}, max |J-obj|={worst:.1e}",
)
# T3: systematic sampling preserves marginals and the budget
G = make_graph(9, rng, P)
nE = len(G["E"])
q = rng.random(nE)
q *= P["h"] / q.sum() * 0.9
q = np.minimum(q, 1)
cnt = np.zeros(nE)
sizes = []
for _ in range(20000):
    H = systematic(q, rng.random(), rng.permutation(nE))
    cnt += H
    sizes.append(H.sum())
check(
    "T3 systematic sampling: marginals and |H|<=h",
    np.abs(cnt / 20000 - q).max() < 0.02 and max(sizes) <= P["h"],
    f"max marginal err={np.abs(cnt/20000-q).max():.3f}, max|H|={max(sizes)}",
)
# T4: MLP analytic gradient vs finite differences
net = MLP(21, 8, rng)
X = rng.standard_normal((32, 21))
y = rng.integers(0, 3, 32)


def lossf(n):
    pr = n.predict(X)
    return -np.log(pr[np.arange(32), y]).mean()


g = net.grads(X, y)
err = 0
for k in net.p:
    it = np.nditer(net.p[k], flags=["multi_index"])
    for _ in range(min(6, net.p[k].size)):
        i = it.multi_index
        old = net.p[k][i]
        net.p[k][i] = old + 1e-6
        lp = lossf(net)
        net.p[k][i] = old - 1e-6
        lm = lossf(net)
        net.p[k][i] = old
        err = max(err, abs((lp - lm) / 2e-6 - g[k][i]))
        it.iternext()
check("T4 MLP gradient matches finite differences", err < 1e-5, f"max err={err:.1e}")
# T5: Fisher diagonal equals the mean of squared per-sample gradients
F = net.fisher(X, y)
acc = {k: np.zeros_like(v) for k, v in net.p.items()}
for i in range(32):
    gi = net.grads(X[i : i + 1], y[i : i + 1])
    for k in acc:
        acc[k] += gi[k] ** 2 / 32
check(
    "T5 Fisher = mean squared per-sample gradients",
    all(np.abs(F[k] - acc[k]).max() < 1e-10 for k in F),
    "",
)
# T6: infection probability on a protected / unprotected edge
G1 = dict(
    N=2,
    E=np.array([[0, 1]]),
    p=np.array([0.6]),
    pH=np.array([0.06]),
    d=np.array([0.54]),
    A=np.ones((2, 2)),
    An=np.ones((2, 2)) / 2,
    deg=np.ones(2),
)
Pt = dict(P0, rho=0.0)
res = {}
for prot in (False, True):
    c = 0
    for k in range(40000):
        ep = dict(Uinf=rng.random((1, 2)), Urec=np.ones((1, 2)))
        s2, new = transition(
            G1, Pt, np.array([I_, S_]), np.array([prot]), np.array([float(prot)]), ep, 0
        )
        c += new
    res[prot] = c / 40000
check(
    "T6 transmission probability p_e / p_e^H",
    abs(res[False] - 0.6) < 0.01 and abs(res[True] - 0.06) < 0.01,
    f"unprotected={res[False]:.3f}, protected={res[True]:.3f}",
)
# T7: common random numbers make an episode exactly reproducible
G = make_graph(30, rng, P0)
ep = make_episode(G, P0, rng, "A")
a = run_episode(G, P0, pol_none(G, P0), ep, "informed")
b = run_episode(G, P0, pol_none(G, P0), ep, "informed")
check(
    "T7 episode reproducible given the same random numbers",
    a["loss"] == b["loss"] and a["inf"] == b["inf"],
)
# T8: expected loss formula: mean new infections under random draws equals sum_e (p_e - d_e q_e) over the attacker's matching
Gq = make_graph(30, rng, P0)
s = np.zeros(30, int)
s[:4] = I_
q = rng.random(len(Gq["E"])) * 0.3
M = br_matching(Gq, s, q)
pred = (Gq["p"][M] - Gq["d"][M] * q[M]).sum()
tot = 0
n = 6000
for _ in range(n):
    ep = dict(Uinf=rng.random((1, 30)), Urec=np.ones((1, 30)))
    H = systematic(q, rng.random(), rng.permutation(len(q)))
    tot += transition(Gq, P0, s, H, q, ep, 0)[1]
check(
    "T8 expected new infections matches sum_e (p_e - delta_e q_e)",
    abs(tot / n - pred) < 0.08,
    f"simulated={tot/n:.3f}, formula={pred:.3f}",
)
print("ALL PASS" if ok else "SOME TESTS FAILED")
