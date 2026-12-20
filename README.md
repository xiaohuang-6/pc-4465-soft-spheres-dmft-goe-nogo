# PC-4465 — Partial Analytical Results on Infinite-Dimensional Soft-Sphere Gradient Descent

This package presents three rigorous **partial results** toward Physics Commons problem **PC-4465** (*Analytical asymptotic energy and jamming threshold of gradient descent in infinite-dimensional soft spheres*). It does **not** derive the closed-form jammed energy $e_\infty(\widehat{\varphi})$ or the exact jamming threshold $\widehat{\varphi}_J$, which remain open.

## Summary of Results

1. **Theorem 1 (Mesoscopic dilute scaling limit & absorbing GOE reduction):**
   - Documents the non-commutativity $\lim_{t\to\infty}\lim_{\widehat{\varphi}_{\mathrm{MB}}\to 0^+} c(t)/(\widehat{\varphi}_{\mathrm{MB}}/2) = 1$ versus the asymptotic contact-breaking regime on the mesoscopic timescale $s = \sqrt{\widehat{\varphi}_{\mathrm{MB}}}\,t$, correcting the attribution in `arXiv:2201.01161v3` Fig. 4 and `arXiv:2304.11100v1` Sec. IV.A.
   - Derives the closed, parameter-free DMFT scaling system $(\gamma(s), \tilde K(s,s'), C_\xi(s,s'))$, eliminates $h_0$ analytically via $M_+(s) = \sup_{0\le u\le s}\max(0, W(u))$, solves the no-breaking Wishart benchmark exactly ($\tilde K(s,s') = \sqrt{2}I_1(\sqrt{2}(s-s'))/(s-s')$, $C_\xi(s,s') = \tilde K(s+s',0)$), and proves the two-time Sheppard bound $\gamma_\infty \le \frac{1}{4} + \frac{\arcsin\rho}{2\pi}$.
   - Proves rigorous convergence in law (at fixed $m$, $\varphi = m/d \to 0^+$, fixed finite $S$) of the large-$d$ RLG dynamics to the absorbing hollow-Wigner/GOE linear ODE $\dot x_i = \sum_{j \in A(s)} W_{ij} x_j$, $A(s) = \{i : \inf_{0\le r\le s} x_i(r) > 0\}$.

2. **Theorem 2 (Terminal Perron–Frobenius structure, non-universality, and certified bound $\gamma_\infty(\mathbf{e}_0) < 1/2$):**
   - Proves finite-$m$ stabilization to a non-empty terminal set $A_\infty$ with strictly positive top eigenvector $\mathbf{v}_1(W_{A_\infty,A_\infty}) \in \mathbb{R}_{>0}^{|A_\infty|}$ (a.e. $W, x(0)$) and $\lambda_1(W_{A_\infty,A_\infty}) \le \lambda^+_{\mathrm{NPCA}}(W) \to \sqrt{2}$ (Montanari & Richard, `arXiv:1406.4775v1`, Thm. 2).
   - Proves $\lim_{\sigma\to\infty}\mathbb{E}[|A_\infty|/m]$ for $\mathrm{LogNormal}(0,\sigma^2)$ equals the single-spike limit $\mathbf{e}_0$ at each fixed $m$, and certifies in 256-bit `flint.arb` (via a Duhamel–Minkowski constant-$M$ bootstrap at $s_0 = 10^{-5}$, $\alpha = 2$, $L = 2.01$, $\eta = 10^{-18}$) that for all sufficiently large $m$ with probability $1 - o_m(1)$,
     $$\frac{|A_\infty^{(\mathbf{e}_0)}|}{m} \le 0.4999997081 < \frac{1}{2} \qquad (\text{margin} \ge 0.0000002919).$$
   - Distinguishes clearly the **non-rigorous numerical diagnostics**: $\mathrm{GOE}(250)$ gives $0.4413 \pm 0.0076$ for $\mathrm{Exp}(1)$ (matching Bartlett–Wishart $0.4360 \pm 0.0050$ at $\varphi = 10^{-4}$ and full large-$d$ RLG $0.4500 \pm 0.0117$ at $\varphi = 1.0$, consistent with the MK observation $0.425$–$0.432$ in `arXiv:2304.11100v1`), $0.4848 \pm 0.0056$ for $\delta_1$, and $0.3215 \pm 0.0061$ for $\mathbf{e}_0$.

3. **Theorem 3 (Exact DMFT identities, No-Go Theorem for the $T = 0$ memory-less RS closure, and certified Monasson RS benchmark):**
   - Records exact one-time identities $\mathcal{M}_C(t,t) = 2e(t)$, $\kappa(t) = c(t) - p(t)$, $p(t)^2 \le 2c(t)e(t)$, and $-\dot e(t) = 2\widehat{\zeta}_{\mathrm{MB}}\partial_t\partial_{t'}\mathcal{C}(t,t')|_{t'=t} \ge 0$.
   - Proves by exact integration by parts that the soft-sphere analog of Urbani's $T = 0$ memory-less RS closure (`arXiv:2201.01161v3` App. A.3) forces $\kappa_\infty - \mathcal{M}_R^\infty(s=0) \equiv 0 \neq \widehat{\chi} = 1/(2\chi)$ whenever $\mathbb{E}_Z[e^{-Z}] < \infty$ and $\int_{-\infty}^0 e^{h+2\chi\bar v'(h)}\bar v''(h)^2\,dh < \infty$ (e.g., harmonic $\alpha = 2$ and all power-law potentials $\alpha > 3/2$), and $\kappa_\infty = \mathcal{M}_R^\infty(s=0) = +\infty$ otherwise (e.g., $\alpha \in (1, 3/2]$ or $\mathbb{E}_Z[e^{-Z}] = +\infty$), for every $\widehat{\varphi}_{\mathrm{MB}} > 0$, $\chi \in (0,\infty)$, $\Delta_r^\infty \ge 0$, and arbitrary noise $Z \perp h_0$ (contrasting sharply with the perceptron, where $\tilde\nu_\infty - M_R^\infty(s=0) \equiv 1/\chi$ holds identically and the branch sign matches $\mathrm{sgn}(\sigma)$). Also rules out $\chi = \infty, c_\infty > 1$.
   - Certifies in 256-bit `flint.arb` outward brackets for the $T = 0$ Monasson RS benchmark (`arXiv:2201.01161v3` App. D, where $\widehat{\varphi}_{\mathrm{th}}^{\mathrm{RS, MB}} \approx 6.26$ was recalled from prior replica work): $\widehat{\varphi}_{\mathrm{th}}^{\mathrm{RS, MB}} \in [6.258122065347, 6.258122065348]$ (quadratic onset $A_{\mathrm{th}}^{\mathrm{MB}} \in [0.007722220975, 0.007722220976]$) and re-entrant marginal turning point $\widehat{\varphi}_{\mathrm{turn}}^{\mathrm{MB}} \in [9.862998095186, 9.862998095187]$, $e_{\mathrm{turn}} \in [0.014189083499, 0.014189083500]$.

## Files

- `proof.md` — full proofs, exact scoping, open gaps, and verified references.
- `verify.py` — self-contained verification script (`flint.arb`, `sympy`, `numpy`, `scipy`).
- `verify.sh` — deterministic runner (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).
- `check_output.txt` — exact stdout of `sh verify.sh` (exit `0`, `"status": "PASS"`).
- `log.md` — concise research log.
- `candidate.json` — structured submission metadata.

## Reproducing

```sh
sh verify.sh
```

Requires Python 3 with `python-flint`, `sympy`, `numpy`, and `scipy` (runtime ~38 s on 1 CPU core).

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
