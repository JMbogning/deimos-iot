"""Decision-cycle latency at N=1000 (estimator + solver). Single thread. Writes results/latency.json"""

import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json, platform, subprocess
from sim import *

P = dict(P0, N=1000)
rng = np.random.default_rng(2024)
X, y = simulate_data(P0, rng, "A", 100, 6)
net = MLP(X.shape[1], P0["hidden"], rng)
train(net, X, y, rng, epochs=15)
G = make_graph(1000, rng, P)
ep = make_episode(G, P, rng, "A")
ep["s0"][:] = 0
ep["s0"][rng.choice(1000, 20, replace=False)] = I_
# representative mid-epidemic state: run undefended until ~15% infected
s = ep["s0"].copy()
O = np.zeros((P["T"] + 1, 1000, 2))
O[0] = observe(ep, P, 0, s)
t = 0
while (s == I_).mean() < 0.15 and t < P["T"] - 1:
    s, _ = transition(G, P, s, np.zeros(len(G["E"]), bool), np.zeros(len(G["E"])), ep, t)
    t += 1
    O[t] = observe(ep, P, t, s)
print("state: t=%d infected=%.2f edges=%d" % (t, (s == I_).mean(), len(G["E"])))


def timeit(fn, n):
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts[3:])
    return dict(
        mean=ts.mean(),
        median=float(np.median(ts)),
        p95=float(np.percentile(ts, 95)),
        p99=float(np.percentile(ts, 99)),
        frac_over_35=float((ts > 35).mean()),
        n=len(ts),
    )


out = dict(N=1000, edges=len(G["E"]), infected_frac=float((s == I_).mean()))


def cycle(solver, m, n=120, warm=5):
    """Time estimator and solver inside the SAME loop iteration, plus the whole cycle; components therefore add up."""
    te, ts, tt = [], [], []
    for i in range(n):
        a = time.perf_counter()
        b = net.predict(feats(O, t, G, P["W"]))
        c = time.perf_counter()
        solver(G, P, b, m, np.random.default_rng(i))
        d = time.perf_counter()
        te.append((c - a) * 1000)
        ts.append((d - c) * 1000)
        tt.append((d - a) * 1000)
    f = lambda x: dict(
        mean=float(np.mean(x[warm:])),
        median=float(np.median(x[warm:])),
        p95=float(np.percentile(x[warm:], 95)),
        p99=float(np.percentile(x[warm:], 99)),
        frac_over_35=float((np.array(x[warm:]) > 35).mean()),
        n=n - warm,
    )
    return dict(est=f(te), sol=f(ts), total=f(tt))


LPf = lambda *a: solve_lp(*a)
GRf = lambda *a: solve_greedy(*a)
out["cycle_greedy_m4"] = cycle(GRf, 4)
out["cycle_greedy_m8"] = cycle(GRf, 8)
out["cycle_lp_m2"] = cycle(LPf, 2)
out["cycle_lp_m4"] = cycle(LPf, 4)
out["hw"] = dict(
    machine=platform.machine(),
    py=platform.python_version(),
    cpu=[
        l
        for l in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()
        if "Model name" in l
    ],
    numpy=np.__version__,
    threads=1,
)
json.dump(out, open("results/latency.json", "w"), indent=1)
for k in ["cycle_greedy_m4", "cycle_greedy_m8", "cycle_lp_m2", "cycle_lp_m4"]:
    v = out[k]
    print(
        f"{k:16s} est {v['est']['mean']:5.1f} + solver {v['sol']['mean']:5.1f} = {v['est']['mean']+v['sol']['mean']:5.1f} | cycle mean {v['total']['mean']:5.1f} median {v['total']['median']:5.1f} p95 {v['total']['p95']:5.1f} p99 {v['total']['p99']:5.1f} >35ms {100*v['total']['frac_over_35']:.0f}%"
    )
