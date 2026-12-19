import re, json

t = open("template_v4.tex").read()
missing = []


def rep(old, new, count=1):
    global t
    if old not in t:
        missing.append(old[:80])
        return
    t = t.replace(old, new) if count == 0 else t.replace(old, new, count)


rep("Belief-Aware Stackelberg Defense for IoT", "Belief-Aware Stackelberg Defence for IoT")
rep("Stackelberg game, POSG, belief estimation", "Stackelberg game, belief estimation")
a = t.index("\\begin{abstract}")
b = t.index("\\end{abstract}")
abstract = r"""\begin{abstract}
Multi-vector attacks that combine several entry points, lateral movement and exfiltration pose a major threat to IoT networks. Existing defences either ignore the attacker's strategic behaviour or do not connect it formally to the learning components that must support it in real time. We propose DEIMOS-IoT, the decision core of a closed-loop network-control function: a one-step Stackelberg game under partial observation whose defender policy is a function of a neural estimate of the hidden network state, kept current by continual learning with Elastic Weight Consolidation (EWC). We give a conditional regret bound that relates belief-estimation error to strategic loss, and a stationary-convergence result for SGD on the EWC-regularised loss. In a simulated SIR environment (20 seeds; an attacker that best-responds to the defender's protection marginals), the defender using the estimated belief has a loss gap to an oracle that knows the state of @@R_C4@@, against @@R_C3@@ for a uniform belief and @@R_C2@@ for a detector followed by a classical rule. Against the same decoupled pipelines with randomised responses (@@R_C2r@@) the difference is not statistically significant, so the benefit of coupling is established only against deterministic decoupled rules. The one-step game is solved by a linear program on sampled states, whose quality depends on the number of samples. EWC reduces forgetting from @@F_FORGET_NO@@ to @@F_FORGET_EWC@@ (test cross-entropy). At 1000 nodes the estimator and solver take @@CYC_LP4@@\,ms (linear program, four samples) or @@CYC_GR4@@\,ms (greedy solver) per decision on one CPU thread, excluding telemetry collection and rule enforcement. All results are simulated; evaluation on real telemetry is open.
"""
t = t[:a] + abstract + t[b:]
rep(
    "We show that its exact solution is a linear program (Proposition~\\ref{prop:lp})",
    "We show that its sample-average approximation is a linear program (Proposition~\\ref{prop:lp})",
)
rep(
    "Federated aggregation and adversarial-perturbation detection are discussed as extensions",
    "Figure~\\ref{fig:contributions_chain} shows the information flow and Table~\\ref{tab:notation} lists the notation. Federated aggregation and adversarial-perturbation detection are discussed as extensions",
)
rep(
    "Beyond regret, a theoretical quantity, we report",
    "Beyond the loss gap to the oracle (Section~\\ref{subsec:setup}), we report",
)
rep(
    "the LP solver (``exact'') and a greedy solver",
    "the LP solver, which is exact for the sample-average problem on $m$ sampled states (``LP'') but not for the full Bayesian problem, and a greedy solver",
)
rep("its effect on regret is large when", "its effect on the loss gap is large when")
rep(
    "is solved, either exactly (Proposition~\\ref{prop:lp}) or by the greedy rule",
    "is solved, either by the LP on $m$ sampled states (Proposition~\\ref{prop:lp}) or by the greedy rule",
)
rep(
    "through $\\epsilon_{opt}=\\epsilon_{greedy}+\\epsilon_{hor}$, where $\\epsilon_{hor}$,",
    "through $\\epsilon_{opt}=\\epsilon_{greedy}+\\epsilon_{hor}$ (for the LP, $\\epsilon_{greedy}$ is read as the sampling error of the sample-average approximation, not bounded here but measured in Section~\\ref{subsec:latency}), where $\\epsilon_{hor}$,",
)
rep(
    "With the mean-field belief $b_t^\\theta$, samples are drawn node by node, so $m$ is a tunable accuracy--cost parameter. The optimal $q$ is in general fractional, which is why the leader randomises.",
    "The program is exact for the sampled problem; it is an approximation of Equation~\\eqref{eq:myopic}, with an error that depends on $m$ and is not bounded here. With the mean-field belief $b_t^\\theta$, samples are drawn node by node, so $m$ is a tunable accuracy--cost parameter (Section~\\ref{subsec:latency}). The optimal $q$ is in general fractional, which is why the leader randomises.",
)
a = t.index("The defender maintains $b_t(\\omega)")
b = t.index("\\subsection{Infinite-Horizon Objective")
filt = r"""The defender maintains $b_t(\omega):=\Prob(\omega_t=\omega\mid o_{0:t},\mathcal{H}_{0:t-1})$. The controller installs the protections itself, so the realised sets $\mathcal{H}_{0:t-1}$ are known to it, whereas the attacker's action is not observed and is marginalised using its best response to the committed marginals:
\begin{equation}
b_{t+1}(\omega')\;\propto\;O(o_{t+1}\mid\omega')\sum_{\omega}\Big[\sum_{a}\sigma_A(a\mid\omega,q_t)\,T(\omega'\mid\omega,a,\mathcal{H}_t)\Big]\,b_t(\omega),
\end{equation}
where $\sigma_A(\cdot\mid\omega,q)$ is the deterministic best response (the maximiser returned by the assignment solver, a fixed tie-breaking rule). There is no circularity: $q_t$ is computed from $b_t$ \emph{before} the update, $\mathcal{H}_t$ is then drawn, and the update uses the attacker's response to that same $q_t$ and the realised $\mathcal{H}_t$. Exact filtering is intractable ($|\Omega|=3^{|\mathcal{V}|}$) and is carried out only on 6-node graphs (Section~\ref{subsec:eps}), with the same convention; Section~\ref{sec:estimator} estimates $b_t$ under a mean-field factorisation whose gap is bounded in Section~\ref{sec:theory}.

"""
t = t[:a] + filt + t[b:]
rep(
    "K_V=\\frac{R_{\\max}}{1-\\gamma}.\n\\end{equation}\n\\end{lemma}",
    "K_V=\\frac{R_{\\max}}{1-\\gamma}\\ \\text{(discounted)}\\quad\\text{or}\\quad K_V=R_{\\max}T\\ \\text{(horizon $T$, undiscounted)}.\n\\end{equation}\n\\end{lemma}",
)
rep(
    "For a finite horizon $T$ without discounting, as in the experiments, the same argument gives $K_V=R_{\\max}T$. The constant is a worst-case value and is loose in practice (Section~\\ref{subsec:eps}).",
    "The experiments use the finite-horizon form ($T=30$, no discounting): the proof of Lemma~\\ref{lem:lip} uses only $|V^\\pi(\\omega)|\\le K_V$, so Theorem~\\ref{thm:regret} holds unchanged with $K_V=R_{\\max}T$ and $V$ the expected cumulated reward over the horizon, which is the form used in Section~\\ref{subsec:eps}. The constant is a worst-case value and is loose in practice.",
)
rep(
    "the experiments enforce this by capping the step at $1/(1+\\lambda F_{\\max})$, without which runs with $\\lambda\\ge1000$ diverged in preliminary tests.",
    "the smoothness constant $L$ of the network loss is not known, so the experiments use the heuristic cap $\\eta\\le1/(1+\\lambda F_{\\max})$, which corresponds to $L\\approx1$ and has not been verified; the theorem's guarantee is therefore not claimed for the trained network. The cap was needed in practice: without it, runs with $\\lambda\\ge1000$ diverged in preliminary tests.",
)
rep(
    "step capped at $1/(1+\\lambda F_{\\max})$ \\\\",
    "step capped at $1/(1+\\lambda F_{\\max})$ (heuristic) \\\\",
)
rep(
    "it is a reference, and regret is the mean episode loss minus that of $\\mathrm{R}_\\star$ on the same episodes.",
    "it is a reference, not the optimum $V^*$ of Equation~\\eqref{eq:stackelberg}. We call the \\emph{loss gap} the mean episode loss of a configuration minus that of $\\mathrm{R}_\\star$ on the same episodes; this experimental quantity is distinct from the regret of Theorem~\\ref{thm:regret}, which is defined against $V^*(b_t^*)$.",
)
rep(
    "Regret is relative to $\\mathrm{R}_\\star$; infected fraction",
    "Loss gap is relative to $\\mathrm{R}_\\star$; infected fraction",
)
rep("\\multicolumn{2}{c}{Regret} & Infected", "\\multicolumn{2}{c}{Loss gap} & Infected")
rep("\\caption{Regret against the oracle in S1", "\\caption{Loss gap to the oracle in S1")
rep("& $\\Delta$ regret [95\\% CI] &", "& $\\Delta$ loss gap [95\\% CI] &", 0)
rep("C4 has a regret of @@R_C4@@", "C4 has a loss gap of @@R_C4@@")
rep("their regret falls to @@R_C2r@@ for C2r", "their loss gap falls to @@R_C2r@@ for C2r")
rep(
    "Second, the exact solver matters. With the same belief, the greedy solver C4g has a regret of @@R_C4g@@ against @@R_C4@@ for the LP:",
    "Second, the solver matters. With the same belief, the greedy solver C4g has a loss gap of @@R_C4g@@ against @@R_C4@@ for the LP (with $m=16$):",
)
rep(
    "C4 is outperformed by C2 (regret @@O_C4@@ against @@O_C2@@)",
    "C4 is outperformed by C2 (loss gap @@O_C4@@ against @@O_C2@@)",
)
rep(
    "regret relative to $\\mathrm{R}_\\star$, mean $\\pm$ std over 20 seeds; last two columns split the informed-attacker regret by signature.",
    "loss gap relative to $\\mathrm{R}_\\star$, mean $\\pm$ std over 20 seeds; last two columns split the informed-attacker loss gap by signature.",
)
rep("\\multicolumn{2}{c}{Regret S2}", "\\multicolumn{2}{c}{Loss gap S2}")
rep(
    "against an observed regret of @@REG_C4@@ for C4",
    "against an observed loss gap of @@REG_C4@@ for C4",
)
rep(
    "the estimated belief gives a regret of @@R_C4@@ against the oracle",
    "the estimated belief gives a loss gap of @@R_C4@@ to the oracle",
)
rep(
    "whose exact solution is a linear program, driven by",
    "whose sample-average approximation is a linear program, driven by",
)
rep(
    "The exact solver is essential against a reacting attacker (greedy: @@R_C4g@@)",
    "The LP solver is essential against a reacting attacker (greedy: @@R_C4g@@)",
)
rep(
    "The decision cycle takes @@CYC_LP2@@\\,ms (exact, $m=2$) or @@CYC_GR4@@\\,ms (greedy) at 1000 nodes on one thread, for one state.",
    "Estimation and solving take @@CYC_LP4@@\\,ms (LP, $m=4$) or @@CYC_GR4@@\\,ms (greedy) per decision at 1000 nodes on one thread, for one state; telemetry collection and rule enforcement are not measured, and $m=4$ is a coarser approximation than the $m=16$ used at 30 nodes.",
)
rep(
    "(exact for the informed attacker, greedy for the oblivious one)",
    "(the LP solver on the true state for the informed attacker, the greedy solver for the oblivious one)",
)
rep(
    "(marginals proportional to $p_e$, capped at 1)",
    "(if more than $h$ candidate edges exist, $q_e=\\min(1,c\\,p_e)$ with $c$ found by bisection so that $\\sum_e q_e=h$; otherwise $q_e=1$ on every candidate)",
)
rep(
    "(systematic sampling, which preserves the marginals);",
    "(systematic sampling, which preserves the marginals: with a random edge order, cumulate the $q_e$, draw $u\\sim U[0,1)$, and select the edges at which $\\lfloor\\text{cumulative sum}-u\\rfloor$ increases, which gives $|\\mathcal{H}_t|\\le\\lceil\\sum_e q_e\\rceil\\le h$);",
)
a = t.index("\\subsection{Real-Time Latency}")
b = t.index("\\subsection{Threats to Validity}")
lat = r"""\subsection{Sample Size of the LP and Real-Time Latency}\label{subsec:latency}

\textbf{Sample size.} The LP solves the problem on $m$ sampled states, so $m$ trades quality for time. Table~\ref{tab:saa} reports C4 at 30 nodes for several $m$ in S1 (informed attacker, same 20 seeds and episodes; the $m=16$ row is the main experiment). The loss gap falls from @@SAA2@@ at $m=2$ to @@SAA16@@ at $m=16$, with no clear further gain given the seed-to-seed spread. Results obtained with very few samples, in particular $m=2$, are therefore not representative of the quality of the LP defender.

\begin{table}[htbp]
\tbl{C4 with the LP on $m$ sampled states (30 nodes, S1, informed attacker, 20 seeds, mean $\pm$ std).}
{\small
\begin{tabular}{@{}lcc@{}}
\toprule
$m$ & Loss gap & Decision time (ms) \\
\midrule
@@TAB_SAA@@
\bottomrule
\end{tabular}}
\label{tab:saa}
\end{table}

\textbf{Latency.} We measured the estimator and the solver at 1000 nodes on a single machine (one Intel Xeon core at 2.3\,GHz, Linux, Python 3.12, NumPy 2.5, one thread) in a representative mid-epidemic state (@@LAT_STATE@@). Within each iteration of a loop of 120 runs (the first five discarded as warm-up), the estimator, the solver and the whole cycle are timed with the same clock, so the components add up; the solvers use different random samples at each run. This measures $t_{\mathrm{est}}+t_{\mathrm{sol}}$ only, not telemetry collection nor rule enforcement (Section~\ref{sec:control}). No run exceeded the 35\,ms illustrative budget. The numbers are for one state and one machine: the cost of the LP grows with the number of infected nodes and with $m$, the $m=16$ used at 30 nodes was not timed at 1000 nodes, and a different CPU will give different times.

\begin{table}[htbp]
\tbl{Decision cycle at 1000 nodes (ms): estimator and solver measured in the same runs.}
{\small
\begin{tabular}{@{}lcccccc@{}}
\toprule
Solver & Estim. & Solver & Cycle mean & Median & 95th pct. & $>$35\,ms \\
\midrule
@@TAB_LAT@@
\bottomrule
\end{tabular}}
\label{tab:latency}
\end{table}

"""
t = t[:a] + lat + t[b:]
rep(
    "(vii) the latency comes from one machine and one state;",
    "(vii) the latency comes from one machine and one state and excludes collection and enforcement, and the LP is an approximation on sampled states whose error is measured (Table~\\ref{tab:saa}) but not bounded;",
)
a = t.index("\\section*{Disclosure statement}")
b = t.index(
    "% =========================================================================\n% References"
)
decl = r"""\section*{Statements and Declarations}

\subsection*{Competing interests}
The authors declare no conflict of interest.

\subsection*{Funding}
Not applicable.

\subsection*{Ethics approval, consent and materials}
Ethics approval and consent to participate, consent for publication, and materials availability: not applicable.

\subsection*{Data availability}
All data are generated by the simulator in the implementation repository (seeds 100--119 and the pilot seeds 900--902); no external dataset is used. Result files and the scripts that produce every table and figure are included.

\subsection*{Code availability}
The implementation (simulator, attacker, LP and greedy solvers, belief estimator, EWC training, exact 6-node filter, latency and analysis scripts, and a test suite \texttt{tests.py} that checks the attacker, the LP, the sampling, the gradients and the dynamics) is available at \todo{repository URL / DOI, commit or release tag}. It requires only Python, NumPy, SciPy and NetworkX.

\subsection*{Author contributions}
All authors contributed to the conception, theoretical development and writing of this work. Junior Mbogning Tchoffo and Paul Dayang contributed equally.

\subsection*{Use of generative AI tools}
Portions of the implementation, empirical validation and drafting of this manuscript were carried out with the assistance of an AI language model (Claude, Anthropic), under the direction and supervision of the authors, who take full responsibility for the content, correctness and integrity of the final work. The experimental code of this version was written with the assistance of the model. \todo{authors: confirm, before submission, that the code has been independently reviewed and the tables reproduced by an author; then delete this note}

"""
t = t[:a] + decl + t[b:]
a = t.index("\\begin{thebibliography}")
head, bib = t[:a], t[a:]
for o, n in [("behavior", "behaviour"), ("neighbor", "neighbour")]:
    head = head.replace(o, n)
t = head + bib
open("template_v4.tex", "w").write(t)
print("MISSING replacements:", missing)
for i, l in enumerate(t.split("\n"), 1):
    if re.search("regret", l, re.I) and not re.search(
        r"thm:regret|Regret bound|Conditional Regret|Regret\(|regret bound|Regret Bound|regret of Theorem",
        l,
    ):
        print("regret left:", i, l[:140])
