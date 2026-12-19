# DEIMOS-IoT v4: code and results

Repository: https://github.com/JMbogning/deimos-iot (create it with this name, push this folder, tag v4.0).

Pure Python (NumPy, SciPy, NetworkX; pandas/scikit-learn/matplotlib are not needed). No GPU, no external data.
Tested with Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, NetworkX 3.7, one CPU core.

| File | Role |
|------|------|
| `sim.py` | Simulator, informed/oblivious attacker, LP and greedy one-step solvers, per-node MLP estimator, EWC, policies |
| `run_main.py SEED...` | Main comparison (C0-C5, oracle) -> `results/main.jsonl` (about 40 s per seed) |
| `run_extra.py SEED...` | Randomised decoupled baselines on identical episodes -> `results/extra.jsonl` (about 20 s per seed) |
| `run_latency.py` | Decision-cycle latency at 1000 nodes -> `results/latency.json` |
| `run_eps.py` | eps_theta, eps_MF with an exact 6-node Bayes filter -> `results/eps.json` |
| `analyze.py` | Paired bootstrap, Wilcoxon, Holm -> `results/summary.json` |
| `make_tables.py`, `build_paper.py` | LaTeX tables/figures from results; fills `template_v4.tex` -> `deimos_v4.tex` |

Reproduce everything:
```
python run_main.py $(seq 100 119)
python run_extra.py $(seq 100 119)
python run_latency.py
python run_eps.py
python analyze.py && python make_tables.py && python build_paper.py
```
Pilot seeds 900-902 were used only to choose the EWC weight (lambda=10) and are not part of the evaluation.
Latency numbers depend on the machine; rerun `run_latency.py` on the target hardware.
