"""DEIMOS-IoT v4 reference implementation (numpy/scipy only).
Simulator, attacker best response, one-step Stackelberg solvers (LP and greedy),
per-node neural belief estimator with EWC. Deterministic given seeds."""

import numpy as np, time
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix
import networkx as nx

S_, I_, R_ = 0, 1, 2
SIG = {
    "A": np.array([[0.0, 0.0], [1.0, 0.8], [0.3, 0.1]]),  # mean observation per state, signature A
    "B": np.array([[0.0, 0.0], [0.3, 1.0], [0.3, 0.1]]),
}  # signature B (drifted attack)
P0 = dict(
    N=30,
    ba_m=2,
    p_lo=0.4,
    p_hi=0.8,
    pH_fac=0.1,
    rho=0.1,
    h=6,
    cD=0.05,
    ell=1.0,
    T=30,
    n_init=1,
    sigma=0.35,
    W=5,
    hidden=32,
)


# ------------------------------------------------------------------ graph / dynamics
def make_graph(N, rng, P):
    g = nx.barabasi_albert_graph(N, P["ba_m"], seed=int(rng.integers(1 << 31)))
    E = np.array(g.edges(), dtype=int)
    p = rng.uniform(P["p_lo"], P["p_hi"], len(E))
    A = np.zeros((N, N))
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    return dict(
        N=N,
        E=E,
        p=p,
        pH=P["pH_fac"] * p,
        d=p * (1 - P["pH_fac"]),
        A=A,
        An=A / np.maximum(A.sum(1, keepdims=True), 1),
        deg=A.sum(1),
    )


def is_edges(G, s):
    a, b = G["E"][:, 0], G["E"][:, 1]
    m1 = (s[a] == I_) & (s[b] == S_)
    m2 = (s[a] == S_) & (s[b] == I_)
    idx = np.where(m1 | m2)[0]
    src = np.where(m1[idx], a[idx], b[idx])
    dst = np.where(m1[idx], b[idx], a[idx])
    return idx, src, dst


def br_matching(G, s, q):
    """Attacker best response to protection marginals q: max-weight matching on I-S edges."""
    idx, src, dst = is_edges(G, s)
    if len(idx) == 0:
        return idx
    w = G["p"][idx] - G["d"][idx] * q[idx]
    iu, ii = np.unique(src, return_inverse=True)
    su, ji = np.unique(dst, return_inverse=True)
    Wm = np.zeros((len(iu), len(su)))
    Wm[ii, ji] = w
    Mi = np.full((len(iu), len(su)), -1)
    Mi[ii, ji] = np.arange(len(idx))
    r, c = linear_sum_assignment(Wm, maximize=True)
    sel = Mi[r, c]
    return idx[sel[sel >= 0]]


def systematic(q, u, perm):
    qq = q[perm]
    cs = np.cumsum(qq)
    pick = np.floor(cs - u) > np.floor(cs - qq - u)
    H = np.zeros(len(q), bool)
    H[perm[pick]] = True
    return H


def make_episode(G, P, rng, sig):
    N, nE, T = G["N"], len(G["E"]), P["T"]
    s0 = np.zeros(N, int)
    s0[rng.choice(N, P["n_init"], replace=False)] = I_
    return dict(
        s0=s0,
        sig=sig,
        Uinf=rng.random((T, N)),
        Urec=rng.random((T, N)),
        Uh=rng.random(T),
        perm=np.stack([rng.permutation(nE) for _ in range(T)]),
        noise=rng.standard_normal((T + 1, N, 2)),
    )


def observe(ep, P, t, s):
    return SIG[ep["sig"]][s] + P["sigma"] * ep["noise"][t]


def transition(G, P, s, H, attq, ep, t):
    M = br_matching(G, s, attq)
    e = G["E"][M]
    tgt = np.where(s[e[:, 0]] == S_, e[:, 0], e[:, 1]) if len(M) else np.array([], int)
    pe = np.where(H[M], G["pH"][M], G["p"][M])
    new = tgt[ep["Uinf"][t][tgt] < pe] if len(M) else tgt
    s2 = s.copy()
    s2[(s == I_) & (ep["Urec"][t] < P["rho"])] = R_
    s2[new] = I_
    return s2, len(new)


def run_episode(G, P, policy, ep, mode="informed"):
    """policy(t, Ohist, s, G) -> q (marginals). mode: attacker informed of q (G1) or oblivious (q=0)."""
    s = ep["s0"].copy()
    T = P["T"]
    O = np.zeros((T + 1, G["N"], 2))
    O[0] = observe(ep, P, 0, s)
    loss = 0.0
    ever = s == I_
    cost = 0.0
    contain = T
    lat = []
    for t in range(T):
        t0 = time.perf_counter()
        q = policy(t, O, s, G)
        lat.append(time.perf_counter() - t0)
        H = systematic(q, ep["Uh"][t], ep["perm"][t])
        s, new = transition(G, P, s, H, q if mode == "informed" else np.zeros_like(q), ep, t)
        loss += P["ell"] * new + P["cD"] * H.sum()
        cost += H.sum()
        ever |= s == I_
        O[t + 1] = observe(ep, P, t + 1, s)
        if contain == T and not (s == I_).any():
            contain = t + 1
    return dict(loss=loss, inf=ever.mean(), cost=cost, contain=contain, lat=lat)


# ------------------------------------------------------------------ solvers
def sample_states(b, m, rng):
    cum = np.cumsum(b, 1)[:, :2]
    u = rng.random((m, b.shape[0], 1))
    return (u > cum[None]).sum(-1)


def solve_lp(G, P, b, m, rng, return_obj=False):
    """Exact one-step Stackelberg step (Proposition 1), sample-average LP."""
    N, nE = G["N"], len(G["E"])
    Ss = sample_states(b, m, rng)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for k in range(m):
        idx, src, dst = is_edges(G, Ss[k])
        n = len(idx)
        if n == 0:
            continue
        rr = np.arange(r, r + n)
        rows += [rr, rr, rr]
        cols += [nE + k * N + src, nE + k * N + dst, idx]
        vals += [-np.ones(n), -np.ones(n), -G["d"][idx]]
        rhs.append(-G["p"][idx])
        r += n
    nv = nE + m * N
    c = np.concatenate([np.full(nE, P["cD"]), np.full(m * N, P["ell"] / m)])
    brow = np.concatenate([np.full(nE, 1.0), np.zeros(m * N)])
    if r == 0:
        return (np.zeros(nE), 0.0) if return_obj else np.zeros(nE)
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nv)
    ).tocsr()
    from scipy.sparse import vstack, csr_matrix

    A = vstack([A, csr_matrix(brow[None])]).tocsr()
    bub = np.concatenate([np.concatenate(rhs), [P["h"]]])
    res = linprog(c, A_ub=A, b_ub=bub, bounds=[(0, 1)] * nE + [(0, None)] * (m * N), method="highs")
    q = np.clip(res.x[:nE], 0, 1) if res.status == 0 else np.zeros(nE)
    return (q, res.fun) if return_obj else q


def solve_greedy(G, P, b, m, rng):
    """Frozen-attacker step (Proposition 2): top-h edges by l*pi_A(e)*delta_e - cD, attacker = BR to q=0."""
    nE = len(G["E"])
    Ss = sample_states(b, m, rng)
    piA = np.zeros(nE)
    z = np.zeros(nE)
    for k in range(m):
        piA[br_matching(G, Ss[k], z)] += 1.0 / m
    w = P["ell"] * piA * G["d"] - P["cD"]
    q = np.zeros(nE)
    top = np.argsort(-w)[: P["h"]]
    top = top[w[top] > 0]
    q[top] = 1.0
    return q


# ------------------------------------------------------------------ estimator
def feats(O, t, G, W):
    idx = np.clip(np.arange(t - W + 1, t + 1), 0, None)
    X = O[idx].transpose(1, 0, 2).reshape(G["N"], -1)
    return np.concatenate([X, G["An"] @ X, G["deg"][:, None] / 10.0], 1)


def simulate_data(P, rng, sig, n_graphs, eps_per_graph, N=None):
    """Training/validation data under a random-protection behaviour policy, informed attacker."""
    Xs, ys = [], []
    N = N or P["N"]
    for _ in range(n_graphs):
        G = make_graph(N, rng, P)
        for _ in range(eps_per_graph):
            ep = make_episode(G, P, rng, sig)
            s = ep["s0"].copy()
            O = np.zeros((P["T"] + 1, N, 2))
            O[0] = observe(ep, P, 0, s)
            for t in range(P["T"]):
                Xs.append(feats(O, t, G, P["W"]))
                ys.append(s.copy())
                q = np.zeros(len(G["E"]))
                q[rng.choice(len(q), P["h"], replace=False)] = 1.0
                H = systematic(q, ep["Uh"][t], ep["perm"][t])
                s, _ = transition(G, P, s, H, q, ep, t)
                O[t + 1] = observe(ep, P, t + 1, s)
    return np.concatenate(Xs), np.concatenate(ys)


class MLP:
    def __init__(s, din, H, rng):
        s.p = dict(
            W1=rng.standard_normal((din, H)) * np.sqrt(2 / din),
            b1=np.zeros(H),
            W2=rng.standard_normal((H, 3)) * np.sqrt(2 / H),
            b2=np.zeros(3),
        )

    def copy(s):
        m = MLP.__new__(MLP)
        m.p = {k: v.copy() for k, v in s.p.items()}
        return m

    def fwd(s, X):
        z1 = X @ s.p["W1"] + s.p["b1"]
        h = np.maximum(z1, 0)
        z2 = h @ s.p["W2"] + s.p["b2"]
        z2 -= z2.max(1, keepdims=True)
        e = np.exp(z2)
        return z1, h, e / e.sum(1, keepdims=True)

    def predict(s, X):
        return s.fwd(X)[2]

    def grads(s, X, y):
        z1, h, pr = s.fwd(X)
        n = len(X)
        d2 = pr.copy()
        d2[np.arange(n), y] -= 1
        d2 /= n
        d1 = (d2 @ s.p["W2"].T) * (z1 > 0)
        return dict(W1=X.T @ d1, b1=d1.sum(0), W2=h.T @ d2, b2=d2.sum(0))

    def fisher(s, X, y):
        """Diagonal empirical Fisher via exact per-sample gradient squares."""
        z1, h, pr = s.fwd(X)
        n = len(X)
        d2 = pr.copy()
        d2[np.arange(n), y] -= 1
        d1 = (d2 @ s.p["W2"].T) * (z1 > 0)
        return dict(
            W1=(X**2).T @ (d1**2) / n,
            b1=(d1**2).mean(0),
            W2=(h**2).T @ (d2**2) / n,
            b2=(d2**2).mean(0),
        )


def ce_acc(net, X, y):
    pr = net.predict(X)
    return -np.log(pr[np.arange(len(y)), y] + 1e-12).mean(), (pr.argmax(1) == y).mean()


def train(net, X, y, rng, epochs=12, lr=0.05, bs=256, lam=0.0, fisher=None, star=None):
    n = len(X)
    fmax = max(f.max() for f in fisher.values()) if lam > 0 else 0.0
    for ep in range(epochs):
        order = rng.permutation(n)
        step_lr = lr / (1 + 0.15 * ep)
        if lam > 0:
            step_lr = min(step_lr, 1.0 / (1.0 + lam * fmax))  # eta <= 1/L_lambda (Theorem 3)
        for i in range(0, n, bs):
            j = order[i : i + bs]
            g = net.grads(X[j], y[j])
            for k in net.p:
                gk = g[k] + (lam * fisher[k] * (net.p[k] - star[k]) if lam > 0 else 0)
                net.p[k] -= step_lr * gk
    return net


# ------------------------------------------------------------------ policies
def pol_none(G, P):
    return lambda t, O, s, G_: np.zeros(len(G_["E"]))


def pol_oracle(P, mode, m_lp=1):
    def f(t, O, s, G):
        b = np.eye(3)[s]
        rng = np.random.default_rng(t)
        return solve_lp(G, P, b, 1, rng) if mode == "informed" else solve_greedy(G, P, b, 1, rng)

    return f


def pol_reactive(P, tau):
    """C1: raw-observation threshold; protect the h highest-p_e edges that join a flagged node to an unflagged one."""

    def f(t, O, s, G):
        sc = O[max(0, t - 1) : t + 1].mean((0, 2))
        return rank_response(G, P, sc > tau)

    return f


def rank_response(G, P, flagged):
    a, b = G["E"][:, 0], G["E"][:, 1]
    cand = np.where(flagged[a] ^ flagged[b])[0]
    q = np.zeros(len(a))
    top = cand[np.argsort(-G["p"][cand])[: P["h"]]]
    q[top] = 1.0
    return q


def pol_decoupled(P, net, thr):
    """C2: same network, hard flag P(I)>thr, classical response."""

    def f(t, O, s, G):
        return rank_response(G, P, net.predict(feats(O, t, G, P["W"]))[:, I_] > thr)

    return f


def pol_belief(P, net, m, solver, seed=0):
    """C4/C5: Stackelberg step on the estimated mean-field belief."""

    def f(t, O, s, G):
        b = net.predict(feats(O, t, G, P["W"]))
        rng = np.random.default_rng(seed * 1000 + t)
        return solver(G, P, b, m, rng)

    return f


def pol_uniform(P, m):
    def f(t, O, s, G):
        b = np.full((G["N"], 3), 1 / 3)
        return solve_lp(G, P, b, m, np.random.default_rng(t))

    return f


# ---- randomised decoupled responses (control for the effect of randomisation, C1r / C2r)
def rank_response_rand(G, P, flagged):
    a, b = G["E"][:, 0], G["E"][:, 1]
    cand = np.where(flagged[a] ^ flagged[b])[0]
    q = np.zeros(len(a))
    if len(cand) == 0:
        return q
    pc = G["p"][cand]
    if len(cand) <= P["h"]:
        q[cand] = 1.0
        return q
    lo, hi = 0.0, 1e3 / pc.min()
    for _ in range(60):
        c = (lo + hi) / 2
        if np.minimum(1.0, c * pc).sum() > P["h"]:
            hi = c
        else:
            lo = c
    q[cand] = np.minimum(1.0, lo * pc)
    return q


def pol_reactive_r(P, tau):
    return lambda t, O, s, G: rank_response_rand(G, P, O[max(0, t - 1) : t + 1].mean((0, 2)) > tau)


def pol_decoupled_r(P, net, thr):
    return lambda t, O, s, G: rank_response_rand(
        G, P, net.predict(feats(O, t, G, P["W"]))[:, I_] > thr
    )
