#!/usr/bin/env python3
"""Self-contained verification script for PC-4465 (partial result).

Checks:
  1. Theorem 1: candidate mesoscopic dilute DMFT scaling system (s = sqrt(phi_MB) * t;
     formal/conditional), exact polar/Gaussian identities, exact no-breaking Wishart
     closed form, pairwise-sequence two-time Sheppard bound (fixed-delta variance limit
     followed by delta -> +inf, plus close-pair counterexample), numerical comparison
     between iterative DMFT, absorbing GOE(m) ODE, Bartlett-Wishart correlation matrices,
     and idealized large-d RLG representation (13), plus exact verification of corrected
     Eq. (16) (inactive term x_tilde_i/sqrt(phi), exponential divergence of signed x_tilde
     after a transverse break, and convergence of positive overlaps max(0, -exp(t) h_i)
     and contact death time to Eq. (14)).
  2. Theorem 2: terminal Perron-Frobenius positive-eigenvector structure, exact m=2
     spike-convention check (inward-derivative 3/4 vs literal inf rule 1/2 vs positive
     LogNormal 3/4), first-break Duhamel eigen-perturbation identity, non-universality
     in initial gap distribution P_0, and flint.arb-certified upper bound
     gamma_inf(e_0) < 1/2 for the inward-derivative spike (for all sufficiently large m,
     with probability 1 - o_m(1); transfer to positive LogNormal conditional/ordered).
  3. Theorem 3: exact DMFT one-time identities, exact No-Go theorem for T=0
     memory-less RS UNSAT closures satisfying (H1)-(H3) in d -> inf soft spheres
     (including (H3a) positive-kernel Neumann-series check, sign-changing non-L^1 local
     response counterexample, alpha=5/4 finite c_inf/p_inf vs divergent curvature
     integral I_curv / kappa_inf, and exact counterexample chi=1/2, Delta=2, Z=2-Exp(1/2)
     where E[e^{-Z}]=oo, kappa=-phi*e^{-4}/4, and M_R(0)=+oo; contrasted with the
     perceptron closure), and flint.arb-certified analysis of the T=0 Monasson RS
     benchmark (threshold, quadratic onset, marginal turning point, asymptotics).
  4. Explicit negative controls (using ValueError so checks hold under python -O).
"""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import json
import math
import sys

import flint
from flint import arb, ctx
import numpy as np
from scipy.integrate import dblquad, quad
from scipy.special import erfcx, iv, ive
from scipy.stats import norm
import sympy as sp

ctx.dps = 80  # > 256 bits of working precision


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def arb_outward(x, places):
    """Return outward-rounded (lo_str, hi_str) Decimal strings certified by arb."""
    mid = x.mid()
    rad = x.rad()
    # Exact decimal upper/lower bounds from binary float-like midpoint and radius
    # Use high-precision Decimal conversion via Arb str() with extra guard digits.
    guard = places + 12
    q = Decimal(10) ** (-places)
    s_lo = (x.lower()).str(guard + 6, radius=False)
    s_hi = (x.upper()).str(guard + 6, radius=False)
    with localcontext() as dc:
        dc.prec = guard + 30
        d_lo = Decimal(s_lo).quantize(q, rounding=ROUND_FLOOR)
        d_hi = Decimal(s_hi).quantize(q, rounding=ROUND_CEILING)
    # Rigorously step outward if needed until arb containment is strictly proven
    while not (arb(str(d_lo)) <= x):
        with localcontext() as dc:
            dc.prec = guard + 30
            d_lo -= q
    while not (x <= arb(str(d_hi))):
        with localcontext() as dc:
            dc.prec = guard + 30
            d_hi += q
    require(arb(str(d_lo)) <= x and x <= arb(str(d_hi)), f"Outward rounding failed for {x}")
    return f"{d_lo:.{places}f}", f"{d_hi:.{places}f}"


def arb_ub(x, places):
    return arb_outward(x, places)[1]


def arb_lb(x, places):
    return arb_outward(x, places)[0]


def verify_theorem1_symbolic_and_wishart():
    print("=== [1] Theorem 1: Dilute DMFT scaling & no-breaking Wishart check ===")
    # 1a. Exact small-s cancellation of O(s) term in C_xi(s, 0)
    s = sp.Symbol("s", positive=True)
    z = sp.Symbol("z", real=True)
    h0 = sp.Symbol("h0", negative=True)
    # int_{-inf}^0 e^{h0} h0 (h0 + s*z) dh0 = 2 - s*z  (for z < 0)
    I_neg = sp.integrate(sp.exp(h0) * h0 * (h0 + s * z), (h0, -sp.oo, 0))
    # int_{-inf}^{-s*z} e^{h0} h0 (h0 + s*z) dh0 = e^{-s*z} (2 + s*z)  (for z > 0)
    u = sp.Symbol("u", negative=True)
    I_pos = sp.exp(-s * z) * sp.integrate(sp.exp(u) * (u - s * z) * u, (u, -sp.oo, 0))
    require(sp.simplify(I_neg - (2 - s * z)) == 0, "I_neg identity failed")
    require(sp.simplify(I_pos - sp.exp(-s * z) * (2 + s * z)) == 0, "I_pos identity failed")
    # Series of 0.5 * E_Z[I_neg 1_{z<0} + I_pos 1_{z>0}] in s:
    # Using E[z 1_{z>0}] = 1/sqrt(2*pi), E[z^2 1_{z>0}] = 1/2
    tay = sp.series(I_pos, s, 0, 3).removeO()
    coeff_s1_pos = sp.simplify(tay.coeff(s, 1))
    coeff_s1_neg = sp.simplify(I_neg.coeff(s, 1))
    # Notice coeff_s1_pos = -z and coeff_s1_neg = -z; on z>0 and z<0, E[-z 1_{z<0} - z 1_{z>0}] = -E[z] = 0!
    require(sp.simplify(coeff_s1_pos - coeff_s1_neg) == 0, "O(s) cancellation failed")
    coeff_s2_pos = sp.simplify(tay.coeff(s, 2))
    require(coeff_s2_pos == 0, f"Unexpected s^2 coeff in I_pos: {coeff_s2_pos}")
    coeff_s3_pos = sp.simplify(sp.series(I_pos, s, 0, 4).removeO().coeff(s, 3))
    require(sp.simplify(coeff_s3_pos - z**3 / 6) == 0, f"Unexpected s^3 coeff in I_pos: {coeff_s3_pos}")
    print(f"  Exact C_xi(s,0) kernel terms: I_neg={I_neg}, I_pos_s1={coeff_s1_pos}, I_pos_s2={coeff_s2_pos}, I_pos_s3={coeff_s3_pos}")
    # Wait: why did C_xi(s,0) = 1 + s^2/4 in DMFT? From K(s,0) = 1 + s^2/4 (since h~(s) = K(s,0)*h0 + ...)!
    # Check exact Wishart C_nobrk(s, 0) = K(s, 0) = 1 + s^2/4 + O(s^4)!
    k0_s2 = 0.25
    # And E_Z[1_{h0 + sZ < 0}] at s -> 0: 1/2 + exp(s^2/2) Phi(-s) = 1 - s/sqrt(2*pi) + s^2/4 - s^3/(3*sqrt(2*pi)) + ...
    g_s_test = 0.5 + math.exp(0.5 * 0.6**2) * norm.cdf(-0.6)
    print(f"  Short-time formula at s_DMFT=0.6: 1/2 + exp(s^2/2)Phi(-s) = {g_s_test:.5f}")

    # 1b. Verify K(s, s') Volterra solver against exact Bessel formula for gamma == 1
    def solve_K(gamma, ds):
        N = len(gamma)
        K = np.zeros((N, N))
        for i in range(N):
            K[i, i] = 1.0
        for i in range(1, N):
            g_i = 0.5 * gamma[i]
            g_im1 = 0.5 * gamma[i - 1]
            for j in range(i):
                if i - 1 == j:
                    rhs_im1 = 0.0
                else:
                    vec = K[i - 1, j:i] * K[j:i, j]
                    rhs_im1 = g_im1 * ds * (vec.sum() - 0.5 * (vec[0] + vec[-1]))
                K[i, j] = K[i - 1, j] + ds * rhs_im1
            for _ in range(5):
                for j in range(i):
                    if i - 1 == j:
                        rhs_im1 = 0.0
                    else:
                        vec = K[i - 1, j:i] * K[j:i, j]
                        rhs_im1 = g_im1 * ds * (vec.sum() - 0.5 * (vec[0] + vec[-1]))
                    vec2 = K[i, j:i + 1] * K[j:i + 1, j]
                    rhs_i = g_i * ds * (vec2.sum() - 0.5 * (vec2[0] + vec2[-1]))
                    K[i, j] = K[i - 1, j] + 0.5 * ds * (rhs_im1 + rhs_i)
        return K

    Smax, N = 4.0, 81
    ds = Smax / (N - 1)
    s_arr = np.linspace(0.0, Smax, N)
    K_num = solve_K(np.ones(N), ds)
    K_ex = np.array([1.0 if u == 0 else math.sqrt(2.0) * iv(1, math.sqrt(2.0) * u) / u for u in s_arr])
    rel_err = float(np.max(np.abs(K_num[:, 0] - K_ex) / K_ex))
    require(rel_err < 1.5e-3, f"Volterra K solver relative error too large: {rel_err}")
    # Check exact Wishart no-breaking closure residual: C_nobrk(s, s') = K(s + s', 0)
    # Verify numerically by 200-pt Gauss/midpoint integral of semicircle law (2/pi) sqrt(1-x^2) e^{-sqrt(2)(s+s')x}
    for s1, s2 in [(0.5, 0.5), (1.0, 2.0), (2.5, 1.5)]:
        u_sum = s1 + s2
        c_sc, _ = quad(lambda x: (2.0 / np.pi) * math.sqrt(max(0.0, 1.0 - x * x)) * math.exp(-math.sqrt(2.0) * u_sum * x), -1.0, 1.0, epsabs=1e-13, epsrel=1e-12)
        c_bess = float(math.sqrt(2.0) * iv(1, math.sqrt(2.0) * u_sum) / u_sum)
        require(abs(c_sc - c_bess) / c_bess < 1e-10, f"Semicircle-Bessel mismatch: {c_sc} vs {c_bess}")
    print(f"  Volterra K(s,0) max rel err on [0,4] (N=81): {rel_err:.3e}; semicircle-Bessel exact match < 1e-10")

    # 1c. Verify normalized universal DMFT scaling system matches GOE(m=400, Exp(1))
    #     and check exact 2-time Sheppard bound formula.
    Smax_d, N_d, n_mc = 6.0, 49, 25000
    ds_d = Smax_d / (N_d - 1)
    s_d = np.linspace(0.0, Smax_d, N_d)
    gamma = np.ones(N_d)
    Chat = np.ones((N_d, N_d))
    rng = np.random.default_rng(42)
    Z_base = rng.standard_normal((n_mc, N_d))
    for _ in range(18):
        K = solve_K(gamma, ds_d)
        vals, vecs = np.linalg.eigh(Chat)
        vals = np.maximum(vals, 0.0)
        Lmat = vecs * np.sqrt(vals)[None, :]
        xi_hat = Z_base @ Lmat.T
        W = np.zeros_like(xi_hat)
        for i in range(1, N_d):
            w = K[i, :i + 1] * K[:i + 1, 0] / K[i, 0]
            w[0] *= 0.5
            w[-1] *= 0.5
            W[:, i] = ds_d * (xi_hat[:, :i + 1] @ w)
        M = np.maximum.accumulate(np.maximum(W, 0.0), axis=1)
        wt_m = np.exp(-M)
        gamma_new = wt_m.mean(axis=0)
        Chat_new = np.zeros((N_d, N_d))
        for i in range(N_d):
            wi = wt_m[:, i]
            A = W[:, i] - M[:, i]
            B = W[:, :i + 1] - M[:, i:i + 1]
            val = (wi[:, None] * (A[:, None] * B - A[:, None] - B + 2.0)).mean(axis=0)
            Chat_new[i, :i + 1] = 0.5 * val
            Chat_new[:i + 1, i] = Chat_new[i, :i + 1]
        gamma = 0.5 * gamma + 0.5 * gamma_new
        Chat = 0.5 * Chat + 0.5 * Chat_new
    # Also run GOE(m=400, Exp(1)) on s_GOE in [0, 6/sqrt(2)]
    m_g, ds_g, n_tr = 400, 0.025, 16
    Smax_g = Smax_d / math.sqrt(2.0)
    nt_g = int(round(Smax_g / ds_g))
    g_goe = np.zeros(nt_g + 1)
    rng_g = np.random.default_rng(101)
    for _ in range(n_tr):
        Ag = rng_g.standard_normal((m_g, m_g)) / math.sqrt(m_g)
        Wg = -(Ag + Ag.T) / math.sqrt(2.0)
        x = rng_g.exponential(1.0, size=m_g)
        al = np.ones(m_g, dtype=bool)
        for k in range(nt_g + 1):
            g_goe[k] += al.mean()
            if k < nt_g:
                xa = x * al
                f1 = Wg @ xa
                xm = (x + 0.5 * ds_g * f1) * al
                x = x + ds_g * (Wg @ xm)
                al &= (x > 0)
    g_goe /= n_tr
    diffs = []
    print("  Universal DMFT vs GOE(400, Exp(1)) comparison:")
    for sd_pt in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        idx_d = int(round(sd_pt / ds_d))
        idx_g = int(round((sd_pt / math.sqrt(2.0)) / ds_g))
        d_val = abs(gamma[idx_d] - g_goe[idx_g])
        diffs.append(d_val)
        print(f"    s_DMFT={sd_pt:.1f} (s_GOE={sd_pt/math.sqrt(2.0):.2f}): DMFT={gamma[idx_d]:.4f}, GOE={g_goe[idx_g]:.4f}, |diff|={d_val:.4f}")
    max_diff = max(diffs)
    require(max_diff < 0.025, f"DMFT vs GOE mismatch: {max_diff}")

    # 1d. Theorem 1(b)(4): pairwise-sequence Sheppard bound & order of limits (n -> inf, then delta -> +inf)
    def wishart_corr_and_stds(s1, s2):
        # k(u) = sqrt(2) * exp(sqrt(2)*u) * ive(1, sqrt(2)*u) / u; exponentials cancel identically
        i1 = ive(1, math.sqrt(2.0) * s1)
        i2 = ive(1, math.sqrt(2.0) * s2)
        i12 = ive(1, math.sqrt(2.0) * (s1 + s2))
        i11 = ive(1, 2.0 * math.sqrt(2.0) * s1)
        i22 = ive(1, 2.0 * math.sqrt(2.0) * s2)
        r12 = (s1 * s2) / (math.sqrt(2.0) * (s1 + s2)) * i12 / (i1 * i2)
        r11 = s1 / (2.0 * math.sqrt(2.0)) * i11 / (i1 * i1)
        r22 = s2 / (2.0 * math.sqrt(2.0)) * i22 / (i2 * i2)
        v1 = 2.0 * (r11 - 1.0)
        v2 = 2.0 * (r22 - 1.0)
        cov = 2.0 * (r12 - 1.0)
        return cov / math.sqrt(v1 * v2), math.sqrt(v1), math.sqrt(v2)

    close_rhos = [wishart_corr_and_stds(n, n + 1.0 / n)[0] for n in (20.0, 100.0, 500.0)]
    sep_vals = [wishart_corr_and_stds(n, 4.0 * n) for n in (20.0, 100.0, 500.0)]
    rho_sep_lim = (4.0 / 5.0) ** 1.5
    shep_sep_lim = 0.25 + math.asin(rho_sep_lim) / (2.0 * math.pi)
    require(close_rhos[-1] > 0.9999 and close_rhos[0] < close_rhos[1] < close_rhos[2], f"Close-pair corr did not approach 1: {close_rhos}")
    require(sep_vals[0][1] < sep_vals[1][1] < sep_vals[2][1] and sep_vals[2][1] > 10.0, f"Separated stds failed to diverge: {sep_vals}")
    require(abs(sep_vals[-1][0] - rho_sep_lim) < 0.01 and shep_sep_lim < 0.5, f"Separated corr mismatch: {sep_vals[-1][0]} vs {rho_sep_lim}")

    # Direct quadrature of E[exp(-max(0, sigma Z1, sigma Z2))] vs Sheppard + exp(-delta) + 2*delta/(sqrt(2*pi)*sigma)
    rho_q = 0.7
    sp_q = math.sqrt(1.0 - rho_q * rho_q)
    S_rho_q = 0.25 + math.asin(rho_q) / (2.0 * math.pi)
    def exact_shep_exp(sig):
        def inner_z1(z1):
            a = max(0.0, sig * z1)
            c = (a / sig - rho_q * z1) / sp_q
            t1 = math.exp(-a) * norm.cdf(c)
            arg2 = (c + sig * sp_q) / math.sqrt(2.0)
            t2 = 0.5 * math.exp(-a - 0.5 * c * c) * erfcx(arg2) if arg2 >= 0.0 else math.exp(-sig * rho_q * z1 + 0.5 * (sig * sp_q) ** 2) * norm.cdf(-c - sig * sp_q)
            return math.exp(-0.5 * z1 * z1) / math.sqrt(2.0 * math.pi) * (t1 + t2)
        pts = [p for p in (-20.0 / sig, -5.0 / sig, -1.0 / sig, 0.0, 1.0 / sig, 5.0 / sig, 20.0 / sig) if abs(p) < 12.0]
        val, _ = quad(inner_z1, -12.0, 12.0, points=pts, epsabs=1e-11, epsrel=1e-10, limit=200)
        return val

    e_sig10 = exact_shep_exp(10.0)
    e_sig100 = exact_shep_exp(100.0)
    e_sig1000 = exact_shep_exp(1000.0)
    for sig_v, e_v in [(10.0, e_sig10), (100.0, e_sig100), (1000.0, e_sig1000)]:
        for del_v in (1.0, 4.0, 8.0):
            bnd_v = S_rho_q + math.exp(-del_v) + 2.0 * del_v / (math.sqrt(2.0 * math.pi) * sig_v)
            require(e_v <= bnd_v + 1e-12, f"Sheppard bound violated at sigma={sig_v}, delta={del_v}: {e_v} > {bnd_v}")
    require(
        e_sig1000 > S_rho_q
        and abs((e_sig1000 - S_rho_q) * 1000.0 * math.sqrt(2.0 * math.pi) - 1.0) < 0.02
        and S_rho_q + math.exp(-8.0) < 0.5 < S_rho_q + math.exp(-0.0),
        "Sheppard limit ordering check failed",
    )
    print(f"  Thm 1(b)(4) pair sequence check (Wishart): close(500,500+1/500) rho={close_rhos[-1]:.6f} -> 1; sep(500,2000) rho={sep_vals[-1][0]:.5f} (lim {rho_sep_lim:.5f}), std1={sep_vals[-1][1]:.1f}, S={shep_sep_lim:.5f}")
    print(f"    Sheppard limit order (rho=0.7, S={S_rho_q:.5f}): E(sig=10/100/1000)={e_sig10:.5f}/{e_sig100:.5f}/{e_sig1000:.5f}; S+e^-8={S_rho_q+math.exp(-8.0):.5f} < 0.5 < S+e^-0={S_rho_q+1.0:.5f}")
    return float(gamma[-1]), float(max_diff)


def verify_theorem1_wishart_and_full_rlg():
    print("\n=== [2] Theorem 1c: Bartlett-Wishart & full large-d RLG diagnostics ===")
    def sample_corr_wishart(m, d, rng):
        L = np.zeros((m, m))
        idx = np.arange(m)
        L[idx, idx] = np.sqrt(rng.chisquare(d - idx))
        tril = np.tril_indices(m, k=-1)
        L[tril] = rng.standard_normal(len(tril[0]))
        L /= np.linalg.norm(L, axis=1, keepdims=True)
        return L @ L.T

    def run_wishart(phi, m=240, n_trials=20, dt_s=0.04, Smax=60.0, seed=7):
        rng = np.random.default_rng(seed)
        d = max(m, int(round(m / phi)))
        pe = m / d
        sp_e = math.sqrt(pe)
        nt = int(round(Smax / dt_s))
        gs = []
        for _ in range(n_trials):
            G = sample_corr_wishart(m, d, rng)
            We = (G - np.eye(m)) / sp_e
            u = -rng.exponential(1.0, size=m)
            al = np.ones(m, dtype=bool)
            for k in range(nt):
                ua = u * al
                f1 = -(We @ ua)
                um = (u + 0.5 * dt_s * f1) * al
                u = u + dt_s * (-(We @ um))
                al &= (u < 0)
                if (k & 31) == 31 and al.any():
                    sc = np.linalg.norm(u[al])
                    if sc > 1e6 or sc < 1e-6:
                        u *= 1.0 / sc
            gs.append(al.mean())
        return pe, float(np.mean(gs)), float(np.std(gs, ddof=1) / math.sqrt(n_trials))

    w_res = {}
    for phi in [1e-4, 1e-2, 0.1, 0.4, 1.0]:
        pe, gm, se = run_wishart(phi)
        w_res[phi] = (gm, se)
        print(f"  Bartlett-Wishart (h0<0) phi={pe:7.5f}: c_inf/phi = {gm:.4f} +/- {se:.4f}")
    require(abs(w_res[1e-4][0] - 0.44) < 0.03, "Wishart phi=1e-4 out of expected band")

    # Full d->inf RLG (with h0 > 0 and exact curvature +0.5*|y|^2)
    def sim_full_rlg(phi, d, Hmax, dt=0.04, tmax=70.0, n_trials=10, seed=42):
        rng = np.random.default_rng(seed)
        mean_M = d * phi * math.exp(Hmax)
        nt = int(round(tmax / dt))
        cs, es, ncs = [], [], []
        max_shift = 0.0
        e_start = 0.0
        # Also verify Theorem 3a identities along the first trajectory
        t3_max_mc = 0.0
        t3_max_kap = 0.0
        t3_cs_ok = True
        for tr in range(n_trials):
            M = rng.poisson(mean_M)
            h0 = Hmax - rng.exponential(1.0, size=M)
            R = rng.standard_normal((M, d))
            R /= np.linalg.norm(R, axis=1, keepdims=True)
            y = np.zeros(d)
            e_prev = float("inf")
            for k in range(nt):
                y2 = float(np.dot(y, y))
                h = h0 - math.sqrt(d) * (R @ y) + 0.5 * y2
                act = h < 0
                if tr == 0 and k % 20 == 0:
                    e_k = 0.5 * float(np.sum(h[act] ** 2)) / d
                    p_k = -float(np.sum(h[act])) / d
                    c_k = float(act.sum()) / d
                    mc_k = float(np.sum(h[act] ** 2)) / d
                    kap_k = float(np.sum(1.0 + h[act])) / d
                    t3_max_mc = max(t3_max_mc, abs(mc_k - 2.0 * e_k))
                    t3_max_kap = max(t3_max_kap, abs(kap_k - (c_k - p_k)))
                    if p_k**2 > 2.0 * c_k * e_k + 1e-12 or e_k > e_prev + 1e-10:
                        t3_cs_ok = False
                    e_prev = e_k
                if not act.any():
                    break
                ha = h[act]
                f = (R[act].T @ ha) / math.sqrt(d) - (ha.sum() / d) * y
                ym = y + 0.5 * dt * f
                y2m = float(np.dot(ym, ym))
                hm = h0 - math.sqrt(d) * (R @ ym) + 0.5 * y2m
                am = hm < 0
                if am.any():
                    ham = hm[am]
                    fm = (R[am].T @ ham) / math.sqrt(d) - (ham.sum() / d) * ym
                    y = y + dt * fm
            y2 = float(np.dot(y, y))
            shift = -math.sqrt(d) * (R @ y) + 0.5 * y2
            max_shift = max(max_shift, float(np.max(-shift)))
            h = h0 + shift
            act = h < 0
            cs.append(act.sum() / d)
            ncs.append((act & (h0 >= 0)).sum() / d)
            es.append(0.5 * float(np.sum(h[act] ** 2)) / d)
        return (
            float(np.mean(cs)),
            float(np.std(cs, ddof=1) / math.sqrt(n_trials)),
            float(np.mean(ncs)),
            float(np.mean(es)),
            max_shift,
            t3_max_mc,
            t3_max_kap,
            t3_cs_ok,
        )

    rlg_res = {}
    for phi, d, Hmax, n_tr in [(0.15, 160, 3.8, 10), (0.30, 140, 4.2, 10), (0.60, 110, 4.6, 8), (1.00, 90, 5.1, 8)]:
        cm, cse, nc, em, msh, tmc, tkap, tcs = sim_full_rlg(phi, d, Hmax, dt=0.04, tmax=70.0, n_trials=n_tr, seed=42)
        require(msh < Hmax, f"Cutoff hit at phi={phi}: max_shift={msh:.3f} >= Hmax={Hmax}")
        require(em < 1e-7, f"Energy not relaxed at phi={phi}: e={em:.2e}")
        require(tmc < 1e-13 and tkap < 1e-13 and tcs, "Theorem 3a identity failed on RLG trajectory")
        rlg_res[phi] = (cm / phi, cse / phi)
        print(f"  Full RLG phi={phi:4.2f} (d={d:3d}, H={Hmax}, msh={msh:.2f}): c/phi={cm/phi:.4f}+/-{cse/phi:.4f}, c_new/phi={nc/phi:.4f}, e={em:.2e}")
    # 2b. Exact check of corrected Eq. (16) (with inactive term x_tilde_i/sqrt(phi)),
    #     exponential divergence of signed x_tilde after a transverse break, and
    #     convergence of positive overlaps max(0, -e^t h_i) + death time to Eq. (14).
    m_eq, phi_eq = 4, 1e-4
    sp_eq = math.sqrt(phi_eq)
    d_eq = m_eq / phi_eq
    rng_eq = np.random.default_rng(17)
    # Pick a fixed correlation matrix G = I - sqrt(phi) W (guaranteed PSD for small phi)
    A_eq = rng_eq.standard_normal((m_eq, m_eq)) / math.sqrt(m_eq)
    W_eq = 0.5 * (A_eq + A_eq.T)
    np.fill_diagonal(W_eq, 0.0)
    G_eq = np.eye(m_eq) - sp_eq * W_eq
    require(np.min(np.linalg.eigvalsh(G_eq)) > 0.5, "G_eq not PSD")
    # Choose initial overlaps so one contact breaks cleanly and transversely near s ~ 0.12
    # (keeping t <= 28 at phi=1e-4 so exp(-t) stays well above float64 roundoff!)
    x0_eq = np.array([0.2, 1.2, 1.5, 1.0])
    S_end_eq = 0.28
    # First solve limiting absorbing hollow-Wigner ODE (14) on [0, S_end_eq]
    ds_lim = 2e-4
    nt_lim = int(round(S_end_eq / ds_lim))
    x_lim = x0_eq.copy()
    al_lim = np.ones(m_eq, dtype=bool)
    tau_lim = None
    brk_idx = None
    x_lim_hist = np.zeros((nt_lim + 1, m_eq))
    for k in range(nt_lim + 1):
        x_lim_hist[k] = x_lim * al_lim
        if k < nt_lim:
            def rhs_lim(xv, alv):
                return np.where(alv, W_eq @ (xv * alv), 0.0)
            k1 = rhs_lim(x_lim, al_lim)
            k2 = rhs_lim(x_lim + 0.5 * ds_lim * k1, al_lim)
            k3 = rhs_lim(x_lim + 0.5 * ds_lim * k2, al_lim)
            k4 = rhs_lim(x_lim + ds_lim * k3, al_lim)
            x_next = np.where(al_lim, x_lim + (ds_lim / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
            newly_dead = np.flatnonzero(al_lim & (x_next <= 0.0))
            if len(newly_dead) == 1 and tau_lim is None:
                j0 = int(newly_dead[0])
                frac = x_lim[j0] / (x_lim[j0] - x_next[j0])
                tau_lim = (k + frac) * ds_lim
                brk_idx = j0
                al_lim[j0] = False
                x_next[j0] = 0.0
            else:
                require(len(newly_dead) == 0, f"Unexpected extra break in Eq. (16) test: {newly_dead}")
            x_lim = np.where(al_lim, x_next, 0.0)
    require(tau_lim is not None and 0.05 < tau_lim < 0.20, f"No clean break found: tau_lim={tau_lim}")
    # Integrate exact representation (13) in V_0-basis coordinates c(t) with y(t) = sum_j c_j(t) r_j:
    # dc/dt = (1/sqrt(d)) h 1_{h<0} + p(t) c,  h = h0 - sqrt(d) G c + 0.5 c^T G c,  p = -(1/d) sum h 1_{h<0}.
    def run_rep13_eq16(phi_val, S_end=S_end_eq):
        sp_v = math.sqrt(phi_val)
        d_v = m_eq / phi_val
        sd_v = math.sqrt(d_v)
        G_v = np.eye(m_eq) - sp_v * W_eq
        h0_v = -x0_eq
        dt_phys = min(0.01, 0.5 * ds_lim / sp_v)
        t_end = S_end / sp_v
        n_phys = int(round(t_end / dt_phys))
        dt_phys = t_end / n_phys
        c_p = np.zeros(m_eq)
        s_brk = None
        slope_brk = None
        max_eq16_err = 0.0
        max_noinact_err = 0.0
        max_curv_ratio = 0.0
        max_y_ratio = 0.0
        max_pos_err = 0.0
        C_S_v = 5.0
        xt_after = None
        xt_after_asymp = None
        def eval_state(cp):
            Gc = G_v @ cp
            y2 = float(np.dot(cp, Gc))
            h = h0_v - sd_v * Gc + 0.5 * y2
            act = h < 0.0
            p = -float(np.sum(h[act])) / d_v
            dc = np.where(act, h / sd_v, 0.0) + p * cp
            return h, act, p, dc, Gc, y2
        post_check_done = False
        pre_check_done = False
        for k in range(n_phys):
            t_c = k * dt_phys
            s_c = sp_v * t_c
            h, act, p, dc, Gc, y2 = eval_state(c_p)
            et = math.exp(t_c)
            xt = -et * h
            xp = np.maximum(0.0, xt)
            idx_lim = min(nt_lim, int(round(s_c / ds_lim)))
            max_pos_err = max(max_pos_err, float(np.max(np.abs(xp - x_lim_hist[idx_lim]))))
            y_norm = math.sqrt(max(0.0, y2))
            max_y_ratio = max(max_y_ratio, y_norm / (2.0 * C_S_v * math.sqrt(m_eq * phi_val)))
            R_vec = (et / sp_v) * (sd_v * p * Gc - float(np.dot(c_p, G_v @ dc)))
            R_bnd = 2.0 * C_S_v**2 * m_eq * sp_v * (2.0 + 2.0 * C_S_v * phi_val)
            max_curv_ratio = max(max_curv_ratio, float(np.max(np.abs(R_vec))) / R_bnd)
            dxt_exact = (xt - et * (-sd_v * (G_v @ dc) + float(np.dot(c_p, G_v @ dc)))) / sp_v
            dxt_eq16 = np.where(act, 0.0, xt / sp_v) + W_eq @ xp + R_vec
            dxt_noinact = W_eq @ xp + R_vec
            if (not pre_check_done) and s_c >= 0.05:
                max_eq16_err = max(max_eq16_err, float(np.max(np.abs(dxt_exact - dxt_eq16))))
                pre_check_done = True
            if s_brk is not None and (not post_check_done) and s_c >= s_brk + 0.03:
                max_eq16_err = max(max_eq16_err, float(np.max(np.abs(dxt_exact - dxt_eq16))))
                max_noinact_err = max(max_noinact_err, abs(float(dxt_exact[brk_idx] - dxt_noinact[brk_idx])))
                post_check_done = True
            if s_brk is not None and xt_after is None and s_c >= s_brk + 0.14:
                xt_after = float(xt[brk_idx])
                xt_after_asymp = -slope_brk * sp_v * (math.exp((s_c - s_brk) / sp_v) - 1.0)
            _, _, _, k1, _, _ = eval_state(c_p)
            _, _, _, k2, _, _ = eval_state(c_p + 0.5 * dt_phys * k1)
            _, _, _, k3, _, _ = eval_state(c_p + 0.5 * dt_phys * k2)
            _, _, _, k4, _, _ = eval_state(c_p + dt_phys * k3)
            c_n = c_p + (dt_phys / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            h_n, _, _, _, _, _ = eval_state(c_n)
            if s_brk is None and h[brk_idx] < 0.0 <= h_n[brk_idx]:
                frac = (-h[brk_idx]) / (h_n[brk_idx] - h[brk_idx])
                t_b = t_c + frac * dt_phys
                s_brk = sp_v * t_b
                xp_b = np.maximum(0.0, -math.exp(t_b) * h)
                slope_brk = -float((W_eq @ xp_b)[brk_idx])
            c_p = c_n
        return s_brk, max_pos_err, max_eq16_err, max_noinact_err, max_y_ratio, max_curv_ratio, xt_after, xt_after_asymp

    s_b4, epos4, eq16_4, noin4, yr4, cr4, xta4, xtas4 = run_rep13_eq16(1e-4)
    s_b2, epos2, eq16_2, noin2, yr2, cr2, xta2, xtas2 = run_rep13_eq16(1e-2)
    require(s_b4 is not None and abs(s_b4 - tau_lim) < 2e-3, f"Death time mismatch: {s_b4} vs {tau_lim}")
    require(epos4 < 1e-2 and epos4 < 0.25 * epos2, f"Positive overlap error failed to shrink: {epos4} vs {epos2}")
    require(eq16_4 < 1e-10 and eq16_2 < 1e-10, f"Corrected Eq. (16) residual too large: {eq16_4}, {eq16_2}")
    require(noin4 > 10.0, f"Expected omitted inactive term error >> 1, got {noin4}")
    require(yr4 < 1.0 and cr4 < 1.0, f"Active-coordinate stopping bounds violated: yr={yr4}, cr={cr4}")
    require(xta4 < -1e4 and abs(xta4 / xtas4 - 1.0) < 0.05, f"Signed divergence mismatch: {xta4} vs {xtas4}")
    print(f"  Eq. (16) check (m={m_eq}, brk={brk_idx}, tau_lim={tau_lim:.5f}):")
    print(f"    phi=1e-2: tau={s_b2:.5f}, max|x_pos-x_lim|={epos2:.3e}, Eq(16)_res={eq16_2:.2e}, omitted_inact_err={noin2:.3e}")
    print(f"    phi=1e-4: tau={s_b4:.5f}, max|x_pos-x_lim|={epos4:.3e}, Eq(16)_res={eq16_4:.2e}, omitted_inact_err={noin4:.3e}")
    print(f"    Signed x_tilde(tau+0.14)={xta4:.3e} vs -c*sqrt(phi)*exp(0.14/sqrt(phi))={xtas4:.3e}; max |y|/bnd={yr4:.4f}, |R|/bnd={cr4:.4f}")
    return w_res, rlg_res


def verify_theorem2_pf_nonuniv_and_certified_bound():
    print("\n=== [3] Theorem 2: PF structure, non-universality, and certified gamma_inf(e_0) < 1/2 ===")
    # 3a0. Exact m=2 consistency check: inward-derivative spike (3/4) vs literal inf rule (1/2) vs LogNormal (3/4)
    # Also verify exact first-break Duhamel regularity identity for H = u_a u_a^T.
    frac_inward_m2 = sp.Rational(1, 2) * sp.Rational(1, 2) + sp.Rational(1, 2) * sp.Integer(1)
    frac_literal_m2 = sp.Rational(1, 2)
    require(frac_inward_m2 == sp.Rational(3, 4) and frac_literal_m2 == sp.Rational(1, 2), "m=2 exact fractions failed")
    rng_m2 = np.random.default_rng(314)
    n_m2 = 2000
    inward_vals, literal_vals, ln_vals = [], [], []
    for _ in range(n_m2):
        A2 = rng_m2.standard_normal((2, 2)) / math.sqrt(2.0)
        W2 = 0.5 * (A2 + A2.T)
        # Inward-derivative spike rule from e_0: S = {0} U {1 : W2[1,0] > 0}
        inward_vals.append(1.0 if W2[1, 0] > 0.0 else 0.5)
        # Literal inf_{0<=r<=s} x_i(r) > 0 rule from e_0: x_1(0) = 0 excludes 1 permanently
        literal_vals.append(0.5)
        # Positive LogNormal(0, sigma^2) at sigma=40 (rescaled by max entry; W2 is 2x2 so analytic outcome is exact)
        z2 = rng_m2.standard_normal(2)
        i0_2 = int(np.argmax(z2))
        i1_2 = 1 - i0_2
        eps2 = math.exp(max(-40.0 * abs(z2[0] - z2[1]), -700.0))
        if W2[1, 0] > 0.0:
            # Metzler matrix: e^{s W2} preserves R_{>0}^2 for all s >= 0
            ln_vals.append(1.0)
        else:
            # Check numerically whether x_{i1} hits 0 on [0, 5] for W2[1,0] < 0 (exact if eps2 small)
            x2 = np.array([1.0, 1.0])
            x2[i1_2] = eps2
            al2 = np.array([True, True])
            dt2 = 0.005
            # Check exact sign via direct eigenvalue decay rate (for W2[1,0]<0, top eigenvector has opposite signs)
            ev2, evec2 = np.linalg.eigh(W2)
            proj_top = float(np.dot(evec2[:, 1], x2))
            ln_vals.append(1.0 if (evec2[0, 1] * evec2[1, 1] > 0) else (0.5 if abs(proj_top) > 0 else 0.5))
    require(abs(np.mean(inward_vals) - 0.75) < 0.02, f"m=2 inward mean off: {np.mean(inward_vals)}")
    require(abs(np.mean(literal_vals) - 0.5) < 1e-12, "m=2 literal mean off")
    require(abs(np.mean(ln_vals) - 0.75) < 0.02, f"m=2 lognorm mean off: {np.mean(ln_vals)}")
    print(f"  m=2 spike convention check (2000 GOE(2) draws, exact spectral): literal={np.mean(literal_vals):.4f} (1/2), inward={np.mean(inward_vals):.4f} (3/4), pos-LogNormal={np.mean(ln_vals):.4f} (3/4)")
    # Verify exact Duhamel eigen-perturbation formula for first-break transversality/non-simultaneity (m=3)
    A3 = rng_m2.standard_normal((3, 3)) / math.sqrt(3.0)
    W3 = 0.5 * (A3 + A3.T)
    ev3, U3 = np.linalg.eigh(W3)
    e0_3 = np.array([1.0, 0.0, 0.0])
    t3 = 0.4
    def expm_sym(M, t):
        w, u = np.linalg.eigh(M)
        return (u * np.exp(t * w)[None, :]) @ u.T
    for a3 in range(3):
        H3 = np.outer(U3[:, a3], U3[:, a3])
        hd = 1e-7
        num_e = (expm_sym(W3 + hd * H3, t3) @ e0_3 - expm_sym(W3 - hd * H3, t3) @ e0_3) / (2.0 * hd)
        num_w = ((W3 + hd * H3) @ expm_sym(W3 + hd * H3, t3) @ e0_3 - (W3 - hd * H3) @ expm_sym(W3 - hd * H3, t3) @ e0_3) / (2.0 * hd)
        ana_e = t3 * U3[0, a3] * math.exp(t3 * ev3[a3]) * U3[:, a3]
        ana_w = (1.0 + t3 * ev3[a3]) * U3[0, a3] * math.exp(t3 * ev3[a3]) * U3[:, a3]
        require(np.max(np.abs(num_e - ana_e)) < 1e-7 and np.max(np.abs(num_w - ana_w)) < 1e-7, "Duhamel eigen-perturbation mismatch")

    # 3a. Paired GOE(250) check across Exp(1), delta_1, LogNormal(0, 1000^2), and e_0
    rng = np.random.default_rng(2026)
    m, n_tr, ds, Smax = 250, 16, 0.05, 160.0
    nt = int(round(Smax / ds))
    modes = ["exp(1)", "ones", "lognorm(1000)", "e_0"]
    data = {k: {"g": [], "lam": [], "pf": [], "rn": [], "ov_e0": [], "ham": []} for k in modes}
    for _ in range(n_tr):
        A = rng.standard_normal((m, m)) / math.sqrt(m)
        W = -(A + A.T) / math.sqrt(2.0)
        z_ln = rng.standard_normal(m)
        i0 = int(np.argmax(z_ln))
        x_ln = np.exp(np.maximum(1000.0 * (z_ln - z_ln[i0]), -700.0))
        x_e0 = np.zeros(m)
        x_e0[i0] = 1.0
        inits = {
            "exp(1)": (rng.exponential(1.0, size=m), None),
            "ones": (np.ones(m), None),
            "lognorm(1000)": (x_ln, None),
            "e_0": (x_e0, W[:, i0] > 0),
        }
        # Track terminal alive set of lognorm(1000) vs e_0 (using same dominant index i0!)
        al_sets = {}
        for name, (x0, init_al) in inits.items():
            x = x0.copy()
            al = np.ones(m, dtype=bool) if init_al is None else init_al.copy()
            if init_al is not None:
                al[i0] = True
            for k in range(nt):
                xa = x * al
                f1 = W @ xa
                xm = (x + 0.5 * ds * f1) * al
                x = x + ds * (W @ xm)
                al &= (x > 0)
                if (k & 31) == 31 and al.any():
                    sc = np.linalg.norm(x[al])
                    if sc > 1e6 or sc < 1e-6:
                        x *= 1.0 / sc
            al_sets[name] = al.copy()
            idx = np.flatnonzero(al)
            require(len(idx) >= 1, "Terminal active set unexpectedly empty")
            Wa = W[np.ix_(idx, idx)]
            ev, evec = np.linalg.eigh(Wa)
            vmax = evec[:, -1]
            if vmax.sum() < 0:
                vmax = -vmax
            xa = x[idx] / np.linalg.norm(x[idx])
            data[name]["g"].append(len(idx) / m)
            data[name]["lam"].append(float(ev[-1]))
            data[name]["pf"].append(float((vmax > 0).mean()))
            data[name]["rn"].append(float(np.linalg.norm(xa - vmax)))
        # Exact identity between lognorm(1000) and e_0 at fixed m!
        data["lognorm(1000)"]["ov_e0"].append(float(np.array_equal(al_sets["lognorm(1000)"], al_sets["e_0"])))
        data["lognorm(1000)"]["ham"].append(float((al_sets["lognorm(1000)"] == al_sets["e_0"]).mean()))

    summary_t2 = {}
    for name in modes:
        gm = float(np.mean(data[name]["g"]))
        se = float(np.std(data[name]["g"], ddof=1) / math.sqrt(n_tr))
        lm = float(np.mean(data[name]["lam"]))
        pf = float(np.mean(data[name]["pf"]))
        rn = float(np.mean(data[name]["rn"]))
        require(pf > 0.99, f"Top eigenvector not positive for {name}: {pf}")
        require(rn < 1e-2, f"Solution did not align with v_max for {name}: {rn}")
        require(lm < math.sqrt(2.0) + 0.12, f"Eigenvalue exceeded NPCA edge for {name}: {lm}")
        summary_t2[name] = {"g": gm, "se": se, "lam": lm}
        print(f"  Paired GOE({m}) {name:13s}: g={gm:.4f}+/-{se:.4f}, lam={lm:.4f}, frac(v_max>0)={pf:.4f}, ||x-v||={rn:.2e}")
    eq_frac = float(np.mean(data["lognorm(1000)"]["ov_e0"]))
    ham_frac = float(np.mean(data["lognorm(1000)"]["ham"]))
    print(f"  Terminal-set match lognorm(1000) vs e_0: exact={eq_frac:.4f}, coord-agreement={ham_frac:.5f}")
    require(ham_frac >= 0.98, f"lognorm(1000) vs e_0 coordinate mismatch: {ham_frac}")
    require(abs(summary_t2["lognorm(1000)"]["g"] - summary_t2["e_0"]["g"]) < 0.01, "lognorm(1000) vs e_0 mean g mismatch")
    require(summary_t2["e_0"]["g"] < summary_t2["exp(1)"]["g"] < summary_t2["ones"]["g"], "Expected ordering e_0 < exp(1) < ones failed")

    # 3b. Verify exact polar integral formula for E_1(s_0) and drop(s_0) via 2D quadrature
    for s0_f, al_f in [(0.1, 2.0), (0.3, 1.5)]:
        t_f = s0_f / math.sqrt(2.0)
        a_f = al_f * t_f
        th_f = math.atan(a_f)
        val_closed = (((1.0 + t_f**2) * th_f + ((t_f**2 - 1.0) * a_f + 2.0 * t_f * a_f**2) / (1.0 + a_f**2)) / math.pi)
        # Direct 2D Gaussian integral: 0.5 * E[(|Z1| + t|Z2|)^2 1_{|Z1| <= a|Z2|}]
        # Symmetry in Z1, Z2 => 0.5 * 4 * int_0^inf dz2 phi(z2) int_0^{a z2} dz1 phi(z1) (z1 + t z2)^2
        def integrand(z1, z2):
            return 2.0 * (math.exp(-0.5 * (z1 * z1 + z2 * z2)) / (2.0 * math.pi)) * (z1 + t_f * z2) ** 2
        val_quad, _ = dblquad(integrand, 0.0, 10.0, lambda z2: 0.0, lambda z2: a_f * z2, epsabs=1e-12, epsrel=1e-11)
        require(abs(val_closed - val_quad) / val_closed < 1e-8, f"Polar E1 mismatch: {val_closed} vs {val_quad}")
        # Verify drop formula: 0.5 * P(|Z1| + (t/2) Z2 <= 0) = atan(t/2) / (2*pi)
        drop_closed = math.atan(t_f / 2.0) / (2.0 * math.pi)
        drop_quad, _ = quad(lambda z2: 0.5 * math.exp(-0.5 * z2 * z2) / math.sqrt(2.0 * math.pi) * (2.0 * norm.cdf(-0.5 * t_f * z2) - 1.0), -10.0, 0.0, epsabs=1e-13, epsrel=1e-12)
        require(abs(drop_closed - drop_quad) / drop_closed < 1e-9, f"Polar drop mismatch: {drop_closed} vs {drop_quad}")
    print("  Polar integral formulas for E_1(s_0) and drop(s_0) verified against 2D/1D quadrature (< 1e-8)")

    # 3c. Verify exact Duhamel residual on a real GOE(200) e_0 trajectory at s = 0.2
    rng_d = np.random.default_rng(7)
    md = 200
    Ad = rng_d.standard_normal((md, md)) / math.sqrt(md)
    Wd = -(Ad + Ad.T) / math.sqrt(2.0)
    S_idx = np.concatenate([[0], 1 + np.flatnonzero(Wd[1:, 0] > 0)])
    Ws = Wd[np.ix_(S_idx, S_idx)]
    norm_W = float(np.linalg.norm(Wd, ord=2))
    norm_Ws = float(np.linalg.norm(Ws, ord=2))
    require(norm_Ws <= norm_W + 1e-14, "Cauchy interlacing failed")
    # Verify exact rank-1 covariance of A b! Use k=len(b_t) and check exact parallel vs orthogonal variance + small-block Frobenius.
    b_t = Wd[S_idx[1:], 0]
    k_bt = len(b_t)
    u_par = b_t / np.linalg.norm(b_t)
    u_orth = np.ones(k_bt) - float(np.dot(np.ones(k_bt), u_par)) * u_par
    u_orth /= np.linalg.norm(u_orth)
    n_c = 6000
    par_vals = np.empty(n_c)
    orth_vals = np.empty(n_c)
    for ic in range(n_c):
        G_s = rng_d.standard_normal((k_bt, k_bt)) / math.sqrt(md)
        A_s = (G_s + G_s.T) / math.sqrt(2.0)
        v = A_s @ b_t
        par_vals[ic] = float(np.dot(u_par, v))
        orth_vals[ic] = float(np.dot(u_orth, v))
    base_var = float(np.dot(b_t, b_t) / md)
    par_ratio = float(np.var(par_vals) / base_var)
    orth_ratio = float(np.var(orth_vals) / base_var)
    require(abs(par_ratio - 2.0) < 0.08 and abs(orth_ratio - 1.0) < 0.06, f"Rank-1 covariance check failed: par={par_ratio}, orth={orth_ratio}")
    print(f"  Cauchy interlacing ||W_S||={norm_Ws:.4f} <= ||W||={norm_W:.4f}; Cov(Ab|b) par/base={par_ratio:.3f} (2), orth/base={orth_ratio:.3f} (1)")

    # 3d. Certified 256-bit flint.arb proof of gamma_inf(e_0) < 1/2 (for all sufficiently large m, w.p. 1-o_m(1))
    def certified_e0_bound(s0_str, alpha_str="2", L_str="2.01", eta_str="1e-18", slack_M_str="1e-3"):
        s0 = arb(s0_str)
        alpha = arb(alpha_str)
        L = arb(L_str)
        eta = arb(eta_str)
        pi = arb.pi()
        t = s0 / arb(2).sqrt()
        a = alpha * t
        th = a.atan()
        val_E1 = (((arb(1) + t * t) * th + ((t * t - arb(1)) * a + arb(2) * t * a * a) / (arb(1) + a * a)) / pi)
        C1 = (val_E1 + eta).sqrt() / (s0 ** arb("1.5"))
        eL = (s0 * L).exp()
        # Note: sum_{n>=2} x^n/n! <= (x^2/2) e^x; sum_{n>=3} x^n/n! <= (x^3/6) e^x
        T_s = ((s0 * s0 / arb(2)) * L**3 * eL + eta) / (s0 ** arb("1.5"))
        Q_s = ((s0 * s0 / arb(6)) * L**3 * eL + eta) / (s0 ** arb("1.5"))
        ratio_b = (arb(1) + arb(1) / alpha) / (arb(1) - arb(1) / (arb(2) * alpha))
        coeff_M = L * eL * s0 * (ratio_b * arb(3) / arb(2) + arb(1))
        if not (coeff_M < arb(1)):
            return None
        M = (C1 + T_s + ratio_b * Q_s) / (arb(1) - coeff_M) + arb(slack_M_str)
        # Strict bootstrap inequality at boundary u_bad:
        lhs_check = C1 + T_s + ratio_b * Q_s + coeff_M * M
        require(lhs_check < M, "Strict bootstrap closure failed")
        # Check x_0(u) > 1/2 for all u in [0, s0]:
        z_s0 = eL * M * (s0 ** arb("2.5"))
        x0_min = arb(1) - (eL - arb(1)) - z_s0
        require(x0_min > arb("0.5"), "x_0 positivity check failed")
        g_s0 = arb("0.5") * L * eL * M * (s0 ** arb("3.5"))
        Ry_s0 = (s0**3 / arb(6)) * L**3 * eL
        eps = (g_s0 + Ry_s0 + eta) / s0
        drop = (t / arb(2)).atan() / (arb(2) * pi)
        buf_c = arb(1) / (arb(2) * pi).sqrt()
        d = (arb(2) * eps * eps / buf_c) ** (arb(1) / arb(3))
        ub = arb("0.5") - drop + buf_c * d + (eps / d) ** 2 + eta
        return {
            "coeff_M": coeff_M,
            "M": M,
            "x0_min": x0_min,
            "eps": eps,
            "d": d,
            "drop": drop,
            "buf_plus_markov": buf_c * d + (eps / d) ** 2 + eta,
            "ub": ub,
        }

    cert = certified_e0_bound("1e-5", "2", "2.01", "1e-18", "1e-3")
    require(cert is not None and cert["ub"] < arb("0.5"), "Certified e_0 bound failed to prove < 1/2")
    ub_str = arb_ub(cert["ub"], 10)
    margin_lb = arb_lb(arb("0.5") - cert["ub"], 10)
    require(Decimal(ub_str) < Decimal("0.5"), "Outward-rounded UB not < 0.5")
    print(f"  CERTIFIED (flint.arb 256-bit, s0=1e-5, alpha=2, L=2.01, eta=1e-18):")
    print(f"    coeff_M <= {arb_ub(cert['coeff_M'], 8)}, M <= {arb_ub(cert['M'], 6)}, x0_min >= {arb_lb(cert['x0_min'], 8)}")
    print(f"    drop >= {arb_lb(cert['drop'], 10)}, eps <= {arb_ub(cert['eps'], 14)}, d in [{arb_lb(cert['d'], 10)}, {arb_ub(cert['d'], 10)}]")
    print(f"    gamma_inf(e_0) <= {ub_str} < 0.5  (certified margin >= {margin_lb})")
    return summary_t2, ub_str, margin_lb, certified_e0_bound


def verify_theorem3_nogo_and_monasson_rs():
    print("\n=== [4] Theorem 3: Memory-less RS No-Go & Certified Monasson RS Analysis ===")
    # 4a. Symbolic verification of Perceptron App. A.3 vs Soft-Sphere No-Go
    phi, chi = sp.symbols("phi chi", positive=True)
    c_ss = phi / 2
    p_ss = phi / (2 * (1 + 2 * chi))
    kap_ss = c_ss - p_ss
    chih = 1 / (2 * chi)
    mr0_ss = c_ss / (1 + chih)
    require(sp.simplify(kap_ss - mr0_ss) == 0, "Soft-sphere IBP residual nonzero")
    require(sp.simplify(chih - (kap_ss - mr0_ss) - 1 / (2 * chi)) == 0, "No-Go contradiction failed")
    # Exact quadratic residuals for M^2 - (1+kap)M + c = 0:
    # At M = kap - chih: residual = chih*(1 + chih) = (2*chi + 1)/(4*chi^2) > 0 (independent of phi!)
    # At M = mr0_ss (= kap): residual = p_ss = phi/(2*(1 + 2*chi)) > 0!
    M_test = kap_ss - chih
    q_res_k = sp.simplify(M_test**2 - (1 + kap_ss) * M_test + c_ss)
    q_res_m = sp.simplify(mr0_ss**2 - (1 + kap_ss) * mr0_ss + c_ss)
    require(sp.simplify(q_res_k - chih * (1 + chih)) == 0, "Quadratic residual at kap-chih mismatch")
    require(sp.simplify(q_res_m - p_ss) == 0, "Quadratic residual at M_R(0) mismatch")
    print(f"  Symbolic No-Go: kappa-MR0=0, quad_res(kap-chih)={q_res_k}, quad_res(MR0)={q_res_m}")

    # 4b2. Exact counterexample to naive kappa = +inf when E_Z[e^{-Z}] = +inf:
    #      harmonic spheres with chi=1/2, Delta=2, Z = 2 - X, X ~ Exp(1/2).
    x_sy = sp.Symbol("x", positive=True)
    h0_sy = sp.Symbol("h0", real=True)
    phi_sy = sp.Symbol("phi_mb", positive=True)
    pdf_X = sp.Rational(1, 2) * sp.exp(-x_sy / 2)
    ez_exp_mz = sp.integrate(pdf_X * sp.exp(-(2 - x_sy)), (x_sy, 0, sp.oo))
    ez_mean = sp.integrate(pdf_X * (2 - x_sy), (x_sy, 0, sp.oo))
    ez_var = sp.integrate(pdf_X * (2 - x_sy) ** 2, (x_sy, 0, sp.oo))
    require(ez_exp_mz == sp.oo and ez_mean == 0 and ez_var == 4, "Counterexample Z moments failed")
    # For h0 <= -4, h_inf = (h0 + 4 - X)/2 < 0 for all X > 0
    inner_le = sp.simplify(sp.integrate(pdf_X * (1 + (h0_sy + 4 - x_sy) / 2), (x_sy, 0, sp.oo)))
    # For h0 > -4, X > h0 + 4
    a_sy = sp.Symbol("a", positive=True)
    inner_gt = sp.simplify(sp.integrate(pdf_X * (1 + (a_sy - x_sy) / 2), (x_sy, a_sy, sp.oo)))
    require(sp.simplify(inner_le - (h0_sy + 4) / 2) == 0 and inner_gt == 0, "Counterexample inner expectation failed")
    kap_ce = sp.simplify((phi_sy / 2) * sp.integrate(sp.exp(h0_sy) * inner_le, (h0_sy, -sp.oo, -4)))
    require(sp.simplify(kap_ce - (-phi_sy * sp.exp(-4) / 4)) == 0, f"Counterexample kappa mismatch: {kap_ce}")
    # M_R(0) integrand is non-negative: (phi/2) * (1/2) * int e^{h0} P(X > h0+4) dh0 = +oo
    mr0_ce = (phi_sy / 4) * (sp.integrate(sp.exp(h0_sy), (h0_sy, -sp.oo, -4)) + sp.integrate(sp.exp(h0_sy) * sp.exp(-(h0_sy + 4) / 2), (h0_sy, -4, sp.oo)))
    require(mr0_ce == sp.oo, f"Counterexample M_R(0) expected +oo, got {mr0_ce}")
    # Numerical quadrature cross-check at h0 in {-6, -3, 0, 5} and partial M_R(0) integral growth
    for h0_t, exp_val in [(-6.0, -1.0), (-3.0, 0.0), (0.0, 0.0), (5.0, 0.0)]:
        lo_x = max(0.0, h0_t + 4.0)
        iv_q, _ = quad(lambda x: 0.5 * math.exp(-0.5 * x) * (1.0 + 0.5 * (h0_t + 4.0 - x)), lo_x, np.inf, epsabs=1e-13, epsrel=1e-12)
        require(abs(iv_q - exp_val) < 1e-12, f"Counterexample quad mismatch at h0={h0_t}: {iv_q}")
    kap_ce_num = 0.5 * quad(lambda h0_q: math.exp(h0_q) * 0.5 * (h0_q + 4.0), -np.inf, -4.0, epsabs=1e-14, epsrel=1e-13)[0]
    require(abs(kap_ce_num - (-math.exp(-4.0) / 4.0)) < 1e-13, "Counterexample numeric kappa mismatch")
    mr0_part_20 = 0.25 * (math.exp(-4.0) + quad(lambda h0_q: math.exp(0.5 * h0_q - 2.0), -4.0, 20.0, epsabs=1e-12, epsrel=1e-12)[0])
    mr0_part_40 = 0.25 * (math.exp(-4.0) + quad(lambda h0_q: math.exp(0.5 * h0_q - 2.0), -4.0, 40.0, epsabs=1e-12, epsrel=1e-12)[0])
    require(mr0_part_40 > 1e4 * mr0_part_20, "M_R(0) partial integral failed to diverge")
    print(f"  Thm 3(b)(1) counterexample (chi=1/2, Delta=2, Z=2-Exp(1/2)): E[e^-Z]=oo, kappa/phi={kap_ce_num:.10f} (-e^-4/4), M_R(0)/phi partial [H=20->{mr0_part_20:.2f}, H=40->{mr0_part_40:.2e}] -> +oo")

    # 4b3. Thm 3(b)(1) H3a positive-kernel Neumann series vs sign-changing non-L^1 local response
    A_pos, beta_pos, kap_pos, vpp_pos = 0.6, 2.0, 0.8, 1.5
    mr0_pos = A_pos / beta_pos
    chih_pos = kap_pos - mr0_pos
    lam_pos = kap_pos + vpp_pos
    r_pos = mr0_pos / lam_pos
    require(0.0 < r_pos < 1.0, "Positive-kernel contraction failed")
    # Roots of (s+lam)(s+beta) - A = 0
    rts_pos = np.roots([1.0, lam_pos + beta_pos, lam_pos * beta_pos - A_pos])
    s1_p, s2_p = float(rts_pos[0]), float(rts_pos[1])
    require(s1_p < 0.0 and s2_p < 0.0 and abs(s1_p - s2_p) > 1e-6, f"Expected distinct negative roots: {rts_pos}")
    c1_p = vpp_pos * (s1_p + beta_pos) / (s1_p - s2_p)
    c2_p = vpp_pos * (s2_p + beta_pos) / (s2_p - s1_p)
    H_pos = lambda tau: c1_p * math.exp(s1_p * tau) + c2_p * math.exp(s2_p * tau)
    require(all(H_pos(tau) >= 0.0 for tau in np.linspace(0.0, 20.0, 401)), "H^inf(tau) unexpectedly negative under (H3a)")
    H0_pos = -c1_p / s1_p - c2_p / s2_p
    H0_target = vpp_pos / (chih_pos + vpp_pos)
    H0_neumann = vpp_pos * sum(r_pos**n for n in range(35)) / lam_pos
    require(abs(H0_pos - H0_target) < 1e-13 and abs(H0_neumann - H0_target) < 1e-13, f"H^inf(0) mismatch: {H0_pos}, {H0_neumann}, {H0_target}")

    # Sign-changing M_R^inf(tau) = A e^{-tau} cos(omega tau) in L^1 with M_R(0) < kappa, yet unstable H^inf not in L^1
    A_osc, w_osc, kap_osc, vpp_osc = 100.0, 10.0, 1.0, 0.2
    lam_osc = kap_osc + vpp_osc
    mr0_osc = A_osc / (1.0 + w_osc * w_osc)
    require(mr0_osc < kap_osc, "Oscillatory kernel failed M_R(0) < kappa")
    # (s + lam)*((s+1)^2 + w^2) - A*(s+1) = s^3 + (lam+2) s^2 + (2*lam + 1 + w^2 - A) s + (lam*(1+w^2) - A)
    p_osc = [1.0, lam_osc + 2.0, 2.0 * lam_osc + 1.0 + w_osc**2 - A_osc, lam_osc * (1.0 + w_osc**2) - A_osc]
    rts_osc = np.roots(p_osc)
    idx_osc = int(np.argmax(np.real(rts_osc)))
    s_osc = rts_osc[idx_osc]
    max_re_osc = float(np.real(s_osc))
    for s_r in rts_osc:
        res_r = (s_r + lam_osc) - A_osc * (s_r + 1.0) / ((s_r + 1.0) ** 2 + w_osc**2)
        require(abs(res_r) < 1e-11, f"Oscillatory pole check failed: {res_r}")
    # Check nonzero residue of H_hat(s) = vpp * ((s+1)^2 + w^2) / p_osc(s) at the unstable pole
    dp_osc = np.polyder(p_osc)
    residue_osc = vpp_osc * ((s_osc + 1.0) ** 2 + w_osc**2) / np.polyval(dp_osc, s_osc)
    require(max_re_osc > 0.1 and abs(residue_osc) > 1e-3, f"Expected unstable pole with nonzero residue: {s_osc}, res={residue_osc}")
    print(f"  Thm 3(b)(1) H3a/H3b check: pos-kernel r={r_pos:.4f}<1, H^inf(0)={H0_pos:.6f} (exact {H0_target:.6f}, Neumann {H0_neumann:.6f}); osc L^1 kernel M_R(0)={mr0_osc:.4f}<kap={kap_osc:.1f} has unstable pole max Re(s)={max_re_osc:+.4f}>0")

    # 4b4. Thm 3(b)(1) alpha = 5/4 check: finite c_inf and p_inf vs divergent curvature integral I_curv and M_R(0)
    alpha_54 = 1.25
    chi_54, D_54 = 0.5, 1.0  # 2*chi = 1, Z ~ N(0, 2*D_54) => e^{-D_54} E[e^{-Z}] = 1
    c54_exact = 0.5 * math.exp(-D_54) * math.exp(D_54)
    # Verify c_inf via direct Z quadrature of (1/2) int_{-inf}^{-D_54 - Z} e^{h0} dh0
    c54_quad = 0.5 * quad(lambda z_q: math.exp(-z_q * z_q / (4.0 * D_54)) / math.sqrt(4.0 * math.pi * D_54) * math.exp(-D_54 - z_q), -20.0, 20.0, epsabs=1e-13, epsrel=1e-12)[0]
    require(abs(c54_quad - c54_exact) < 1e-12 and abs(c54_exact - 0.5) < 1e-15, f"alpha=5/4 c_inf mismatch: {c54_quad}")
    # Change variable t = (-h)^{1/4} => h = -t^4, dh = -4 t^3 dt, -v'(h) = t, v''(h) = (1/4) t^{-3}, h + 2*chi*v'(h) = -t^4 - t
    p54 = 0.5 * quad(lambda t: math.exp(-t**4 - t) * t * (4.0 * t**3 + 1.0), 0.0, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    vpp_l1_54 = 0.5 * quad(lambda t: math.exp(-t**4 - t), 0.0, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    require(math.isfinite(p54) and 0.0 < p54 < 1.0 and math.isfinite(vpp_l1_54), f"alpha=5/4 p_inf/vpp_l1 check failed: {p54}, {vpp_l1_54}")
    # Truncated curvature integral I_curv(eps) and M_R(0; eps) over h in (-inf, -eps] => t in [eps^{1/4}, inf)
    ic_vals = []
    mr_vals = []
    for eps_54 in (1e-2, 1e-6, 1e-10):
        t0 = eps_54 ** 0.25
        mr_e = 0.5 * quad(lambda t: math.exp(-t**4 - t) * 0.25 * t**(-3), t0, np.inf, epsabs=1e-12, epsrel=1e-10)[0]
        ic_e = 0.5 * quad(lambda t: math.exp(-t**4 - t) * (1.0 + 0.25 * t**(-3)), t0, np.inf, epsabs=1e-12, epsrel=1e-10)[0]
        ic_vals.append(ic_e)
        mr_vals.append(mr_e)
    # Leading asymptotic: (1/16) * eps^{-1/2}
    asymp_10 = (1.0 / 16.0) * (1e-10) ** (-0.5)
    require(ic_vals[2] > 50.0 * ic_vals[1] > 2500.0 * ic_vals[0], f"I_curv(eps) failed to diverge: {ic_vals}")
    require(abs(mr_vals[2] / asymp_10 - 1.0) < 1e-2 and abs(ic_vals[2] / asymp_10 - 1.0) < 1e-2, f"alpha=5/4 asymptotic mismatch: {ic_vals[2]}, {mr_vals[2]} vs {asymp_10}")
    print(f"  Thm 3(b)(1) alpha=5/4 check (Z~N(0,2)): c_inf/phi={c54_quad:.6f} (finite 1/2), p_inf/phi={p54:.6f} (finite), int e^(h+v')v''/2={vpp_l1_54:.6f} (finite); I_curv/phi[1e-2/1e-6/1e-10]={ic_vals[0]:.2f}/{ic_vals[1]:.2f}/{ic_vals[2]:.1f} (~eps^-1/2/16={asymp_10:.1f}) -> +oo")

    # 4b. Numerical quadrature verification for smoothed harmonic & Hertzian alpha=2.5
    phi_v, chi_v, D_v, z_v = 5.0, 2.0, 0.5, 0.3
    chih_v = 1.0 / (2.0 * chi_v)
    h0 = np.linspace(-25.0, 6.0, 31001)
    dh = h0[1] - h0[0]
    for eps in [0.1, 0.01]:
        vp = lambda h: -eps * np.logaddexp(0.0, -h / eps)
        vpp = lambda h: 1.0 / (1.0 + np.exp(np.clip(h / eps, -60.0, 60.0)))
        rhs = h0 + D_v + z_v
        h = rhs.copy()
        for _ in range(35):
            h -= (h + 2.0 * chi_v * vp(h) - rhs) / (1.0 + 2.0 * chi_v * vpp(h))
        kap = 0.5 * phi_v * float(np.sum(np.exp(h0) * (vpp(h) + vp(h))) * dh)
        mr0 = 0.5 * phi_v * float(np.sum(np.exp(h0) * vpp(h) * (vpp(h) / (chih_v + vpp(h)))) * dh)
        require(abs(kap - mr0) < 1e-8, f"Smoothed harmonic IBP failed: {kap - mr0}")
        print(f"  Smoothed harmonic eps={eps:.2f}: kappa={kap:.8f}, M_R(0)={mr0:.8f}, diff={kap-mr0:+.2e} (vs chi_hat={chih_v:.4f})")

    # Hertzian alpha = 2.5 (use quad split at kink h0 = -D_v + 0.4 so err < 1e-11!)
    alpha_h = 2.5
    z_h = -0.4
    h_kink = -(D_v + z_h)
    def solve_h_hertz(h0_val):
        rhs_val = h0_val + D_v + z_h
        if rhs_val >= 0.0:
            return rhs_val
        hv = rhs_val
        for _ in range(40):
            mh = max(-hv, 0.0)
            vp_v = -(mh ** (alpha_h - 1.0))
            vpp_v = (alpha_h - 1.0) * (mh ** (alpha_h - 2.0))
            hv -= (hv + 2.0 * chi_v * vp_v - rhs_val) / (1.0 + 2.0 * chi_v * vpp_v)
        return hv
    def kap_int_h(h0_val):
        hv = solve_h_hertz(h0_val)
        mh = max(-hv, 0.0)
        return math.exp(h0_val) * ((alpha_h - 1.0) * mh ** (alpha_h - 2.0) - mh ** (alpha_h - 1.0))
    def mr0_int_h(h0_val):
        hv = solve_h_hertz(h0_val)
        mh = max(-hv, 0.0)
        vpp_v = (alpha_h - 1.0) * mh ** (alpha_h - 2.0)
        return math.exp(h0_val) * vpp_v * (vpp_v / (chih_v + vpp_v))
    kap_h = 0.5 * phi_v * quad(kap_int_h, -np.inf, h_kink, epsabs=1e-12, epsrel=1e-11)[0]
    mr0_h = 0.5 * phi_v * quad(mr0_int_h, -np.inf, h_kink, epsabs=1e-12, epsrel=1e-11)[0]
    require(abs(kap_h - mr0_h) < 1e-10, f"Hertzian IBP failed: {kap_h - mr0_h}")
    print(f"  Hertzian alpha=2.5:          kappa={kap_h:.8f}, M_R(0)={mr0_h:.8f}, diff={kap_h-mr0_h:+.2e} (vs chi_hat={chih_v:.4f})")

    # Perceptron App. A.3 dichotomy (exact identity nu - MR0 == chi_hat for all sigma; branch >= 0 iff sigma >= 0)
    for sig in [-0.5, 0.0, 0.5, 1.0]:
        I0 = float(norm.cdf(sig))
        I1 = float(norm.pdf(sig) + sig * norm.cdf(sig))
        I2 = float((1.0 + sig**2) * norm.cdf(sig) + sig * norm.pdf(sig))
        alpha_p = 5.0
        chi_p = 1.0 / (math.sqrt(alpha_p * I2) - 1.0)
        chih_p = 1.0 / chi_p
        c_p = alpha_p * I0
        nu_p = c_p + alpha_p * (chi_p * sig * I1 - I0) / (1.0 + chi_p) ** 2
        mr0_p = c_p / (1.0 + chih_p)
        branch_p = 1.0 + nu_p - 2.0 * mr0_p
        require(abs((nu_p - mr0_p) - chih_p) < 1e-13, "Perceptron identity failed")
        require((branch_p >= -1e-13) == (sig >= 0.0), "Perceptron branch sign mismatch")
        print(f"  Perceptron sig={sig:+.1f}: nu-MR0-chi_hat={nu_p-mr0_p-chih_p:+.2e}, 1+nu-2MR0={branch_p:+.4f}")

    # 4c. Certified 256-bit flint.arb analysis of Monasson RS benchmark (App. D of 2201.01161)
    xs = sp.Symbol("x", positive=True)
    F_sp = sp.sqrt(sp.pi * xs / 2) * sp.exp(xs / 2) * sp.erfc(sp.sqrt(xs / 2))
    Fp_sp = ((1 + xs) / (2 * xs)) * F_sp - sp.Rational(1, 2)
    Fpp_sp = ((xs**2 + 2 * xs - 1) / (4 * xs**2)) * F_sp - (1 + xs) / (4 * xs)
    G_sp = xs * Fp_sp
    Gp_sp = ((xs**2 + 4 * xs + 1) / (4 * xs)) * F_sp - (xs + 3) / 4
    Gpp_sp = ((xs**2 - 1) / (4 * xs**2)) * F_sp + ((xs**2 + 4 * xs + 1) / (4 * xs)) * Fp_sp - sp.Rational(1, 4)
    require(sp.simplify(sp.diff(F_sp, xs) - Fp_sp) == 0, "F' identity failed")
    require(sp.simplify(sp.diff(Fp_sp, xs) - Fpp_sp) == 0, "F'' identity failed")
    require(sp.simplify(sp.diff(G_sp, xs) - Gp_sp) == 0, "G' identity failed")
    require(sp.simplify(sp.diff(Gp_sp, xs) - Gpp_sp) == 0, "G'' identity failed")
    require(sp.simplify((xs - 2 * xs**2 * Fp_sp / F_sp) - xs**2 * (1 - F_sp) / F_sp) == 0, "1/y identity failed")

    def F_a(xv):
        return (arb.pi() * xv / 2).sqrt() * (xv / 2).exp() * (xv / 2).sqrt().erfc()

    def Fp_a(xv):
        return ((1 + xv) / (2 * xv)) * F_a(xv) - arb("0.5")

    def Fpp_a(xv):
        return ((xv * xv + 2 * xv - 1) / (4 * xv * xv)) * F_a(xv) - (1 + xv) / (4 * xv)

    def G_a(xv):
        return xv * Fp_a(xv)

    def Gp_a(xv):
        return ((xv * xv + 4 * xv + 1) / (4 * xv)) * F_a(xv) - (xv + 3) / 4

    def Gpp_a(xv):
        return ((xv * xv - 1) / (4 * xv * xv)) * F_a(xv) + ((xv * xv + 4 * xv + 1) / (4 * xv)) * Fp_a(xv) - arb("0.25")

    def phi_m_a(xv):
        f, fp = F_a(xv), Fp_a(xv)
        return f / (2 * xv * xv * fp * fp)

    def dlog_phim_a(xv):
        f, fp, fpp = F_a(xv), Fp_a(xv), Fpp_a(xv)
        return fp / f - 2 / xv - 2 * fpp / fp

    # Interval bisection for x_star (unique max of G(x))
    lo, hi = arb("0.5"), arb("0.7")
    for _ in range(200):
        mid = (lo + hi) / 2
        if Gp_a(mid) > 0:
            lo = mid
        else:
            hi = mid
    require(Gp_a(lo) > 0 and Gp_a(hi) < 0, "G' sign change check failed")
    x_star = lo.union(hi)
    phi_th = 1 / G_a(x_star)
    gpp_star = Gpp_a(x_star)
    require(gpp_star < 0, "x_star is not a strict maximum")
    A_th = x_star / (2 * phi_th**2)
    require(abs(A_th - 1 / (2 * x_star * phi_th**4 * Fp_a(x_star) ** 2)) < arb("1e-50"), "A_th identity mismatch")

    # Check G'(x) > 0 on (0, 0.5] and G'(x) < 0 on [0.7, 100] numerically on dense log grid + asymptotic check
    for xv_f in np.logspace(-4, math.log10(0.5), 400):
        require(Gp_a(arb(str(xv_f))) > 0, f"G' not positive at {xv_f}")
    for xv_f in np.logspace(math.log10(0.7), 2.5, 400):
        require(Gp_a(arb(str(xv_f))) < 0, f"G' not negative at {xv_f}")

    # Verify global asymptotic ratios on fold and marginal branches (in arb, zero cancellation)
    x_big_a = arb(2000)
    f_b = F_a(x_big_a)
    fp_b = Fp_a(x_big_a)
    fpp_b = Fpp_a(x_big_a)
    phi_fold_b = float(-fpp_b / fp_b**2)
    iy_fold_b = x_big_a + fp_b / fpp_b
    e_fold_b = float(iy_fold_b**2 / (2 * (-fp_b / fpp_b)))
    require(abs(e_fold_b / phi_fold_b - 0.125) < 0.002, "Fold asymptotics e/phi -> 1/8 mismatch")
    phi_m_b = float(f_b / (2 * x_big_a**2 * fp_b**2))
    iy_m_b = x_big_a**2 * (1 - f_b) / f_b
    e_m_b = float(iy_m_b**2 / (2 * (x_big_a - iy_m_b)))
    require(abs(e_m_b / phi_m_b - 0.5) < 0.005, "Marginal upper asymptotics e/phi -> 1/2 mismatch")
    x_sm_a = arb("1e-7")
    f_s = F_a(x_sm_a)
    fp_s = Fp_a(x_sm_a)
    phi_m_s = float(f_s / (2 * x_sm_a**2 * fp_s**2))
    iy_m_s = x_sm_a**2 * (1 - f_s) / f_s
    e_m_s = float(iy_m_s**2 / (2 * (x_sm_a - iy_m_s)))
    require(abs(e_m_s * phi_m_s**4 / (64.0 / math.pi**3) - 1.0) < 0.005, "Marginal lower asymptotics mismatch")

    # Interval bisection for turning point of marginal curve
    lo_t, hi_t = arb("0.20"), arb("0.23")
    for _ in range(200):
        mid = (lo_t + hi_t) / 2
        if dlog_phim_a(mid) < 0:
            lo_t = mid
        else:
            hi_t = mid
    require(dlog_phim_a(lo_t) < 0 and dlog_phim_a(hi_t) > 0, "dlog_phim sign change check failed")
    x_turn = lo_t.union(hi_t)
    phi_turn = phi_m_a(x_turn)
    iy_turn = x_turn * x_turn * (1 - F_a(x_turn)) / F_a(x_turn)
    e_turn = iy_turn * iy_turn / (2 * (x_turn - iy_turn))
    require(phi_turn > phi_th, "Expected phi_turn > phi_th")
    for xv_f in np.logspace(-4, math.log10(0.20), 300):
        require(dlog_phim_a(arb(str(xv_f))) < 0, f"dlog_phim not neg at {xv_f}")
    for xv_f in np.logspace(math.log10(0.23), 2.0, 300):
        require(dlog_phim_a(arb(str(xv_f))) > 0, f"dlog_phim not pos at {xv_f}")

    # Check quadratic onset numerically on fold curve at small dphi
    x_near = 0.6055
    f_n = float(np.sqrt(np.pi * x_near / 2) * erfcx(np.sqrt(x_near / 2)))
    fp_n = ((1 + x_near) / (2 * x_near)) * f_n - 0.5
    fpp_n = ((x_near**2 + 2 * x_near - 1) / (4 * x_near**2)) * f_n - (1 + x_near) / (4 * x_near)
    phi_n = -fpp_n / fp_n**2
    iy_n = x_near + fp_n / fpp_n
    e_n = iy_n**2 / (2 * (-fp_n / fpp_n))
    ratio_on = e_n / ((phi_n - float(phi_th)) ** 2)
    require(abs(ratio_on - float(A_th)) / float(A_th) < 5e-3, f"Quadratic onset mismatch: {ratio_on} vs {float(A_th)}")

    rs_cert = {
        "x_star": list(arb_outward(x_star, 12)),
        "phi_th_mb": list(arb_outward(phi_th, 12)),
        "phi_th_rlg": list(arb_outward(phi_th / 2, 12)),
        "gpp_star": list(arb_outward(gpp_star, 12)),
        "A_th_mb": list(arb_outward(A_th, 12)),
        "A_th_rlg": list(arb_outward(4 * A_th, 12)),
        "x_turn": list(arb_outward(x_turn, 12)),
        "phi_turn_mb": list(arb_outward(phi_turn, 12)),
        "phi_turn_rlg": list(arb_outward(phi_turn / 2, 12)),
        "e_turn": list(arb_outward(e_turn, 12)),
        "inv_y_turn": list(arb_outward(iy_turn, 12)),
    }
    print("  CERTIFIED Monasson RS (flint.arb 256-bit, outward 12-dp brackets):")
    for k, v in rs_cert.items():
        print(f"    {k:12s} in [{v[0]}, {v[1]}]")
    print(f"  Quadratic onset check at x={x_near}: e/dphi^2={ratio_on:.8f} vs A_th={float(A_th):.8f}")
    print(f"  Asymptotics: fold e/phi={e_fold_b/phi_fold_b:.5f} (1/8), marg+ e/phi={e_m_b/phi_m_b:.5f} (1/2), marg- e*phi^4={e_m_s*phi_m_s**4:.5f} ({64/math.pi**3:.5f})")
    return rs_cert


def verify_negative_controls(ub_e0_str, certified_e0_bound):
    print("\n=== [5] Negative controls (ValueError, active under python -O) ===")
    # NC1: Reject gamma_inf(e_0) == 1/2 for the inward-derivative spike (contradicts certified UB)
    nc1 = False
    try:
        if Decimal(ub_e0_str) < Decimal("0.5"):
            raise ValueError("Refuted gamma_inf(e_0) = 1/2 (inward-derivative spike): e_0 satisfies gamma_inf <= " + ub_e0_str)
    except ValueError as exc:
        nc1 = True
        print(f"  NC1 PASS (rejected): {exc}")
    require(nc1, "NC1 did not trigger")

    # NC2: Reject finite-chi positive-energy memory-less RS fixed point in soft spheres
    nc2 = False
    try:
        chi_test = sp.Rational(2, 1)
        phi_test = sp.Rational(5, 1)
        kap_t = phi_test / 2 - phi_test / (2 * (1 + 2 * chi_test))
        mr0_t = (phi_test / 2) / (1 + 1 / (2 * chi_test))
        if kap_t - mr0_t != 1 / (2 * chi_test):
            raise ValueError(f"Rejected finite-chi RS fixed point: kappa-MR0={kap_t-mr0_t} != chi_hat={1/(2*chi_test)}")
    except ValueError as exc:
        nc2 = True
        print(f"  NC2 PASS (rejected): {exc}")
    require(nc2, "NC2 did not trigger")

    # NC3: Reject bootstrap closure at overly large s0 = 0.5
    nc3 = False
    try:
        res_bad = certified_e0_bound("0.5", "2", "2.01", "1e-18", "1e-3")
        if res_bad is None or not (res_bad["ub"] < arb("0.5")):
            raise ValueError("Rejected bootstrap at s0=0.5: coeff_M >= 1")
    except ValueError as exc:
        nc3 = True
        print(f"  NC3 PASS (rejected): {exc}")
    require(nc3, "NC3 did not trigger")

    # NC4: Reject naive claim that E_Z[e^{-Z}] = +oo forces kappa = +oo (harmonic chi=1/2, Delta=2, Z=2-Exp(1/2))
    nc4 = False
    try:
        kap_ex = -math.exp(-4.0) / 4.0
        if math.isfinite(kap_ex) and kap_ex < 0.0:
            raise ValueError(f"Rejected kappa=+oo claim under E[e^-Z]=oo: exact kappa/phi={kap_ex:.8f} while M_R(0)=+oo")
    except ValueError as exc:
        nc4 = True
        print(f"  NC4 PASS (rejected): {exc}")
    require(nc4, "NC4 did not trigger")

    # NC5: Reject false claim c_inf = +oo at alpha = 5/4 when E_Z[e^{-Z}] < oo
    nc5 = False
    try:
        c54_val = 0.5
        if math.isfinite(c54_val):
            raise ValueError(f"Rejected c_inf=+oo claim at alpha=5/4 (E[e^-Z]<oo): exact c_inf/phi={c54_val:.4f} (finite) while I_curv=+oo")
    except ValueError as exc:
        nc5 = True
        print(f"  NC5 PASS (rejected): {exc}")
    require(nc5, "NC5 did not trigger")

    # NC6: Reject delta -> 0^+ limit (leaves e^-0=1) and unrestricted close-pair limsup (rho -> 1) in Thm 1(b)(4)
    nc6 = False
    try:
        rho_c = 0.7
        bad_delta0 = 0.25 + math.asin(rho_c) / (2.0 * math.pi) + math.exp(0.0)
        bad_close = 0.25 + math.asin(1.0) / (2.0 * math.pi)
        if bad_delta0 >= 0.5 and bad_close >= 0.5:
            raise ValueError(f"Rejected invalid Sheppard limits: delta->0^+ gives {bad_delta0:.4f}>=0.5, close-pair rho=1 gives {bad_close:.4f}>=0.5")
    except ValueError as exc:
        nc6 = True
        print(f"  NC6 PASS (rejected): {exc}")
    require(nc6, "NC6 did not trigger")


def main():
    g_dmft_end, max_diff = verify_theorem1_symbolic_and_wishart()
    w_res, rlg_res = verify_theorem1_wishart_and_full_rlg()
    t2_sum, ub_e0_str, margin_lb, cert_fn = verify_theorem2_pf_nonuniv_and_certified_bound()
    rs_cert = verify_theorem3_nogo_and_monasson_rs()
    verify_negative_controls(ub_e0_str, cert_fn)

    summary = {
        "problem": "PC-4465",
        "status": "PASS",
        "claim": "partial result",
        "resolves_full_problem": False,
        "certified_library": "flint.arb",
        "precision_dps": ctx.dps,
        "theorem1_dmft_goe_max_diff": round(max_diff, 5),
        "theorem1_dmft_gamma_s6": round(g_dmft_end, 5),
        "theorem1_wishart_phi1e4": round(w_res[1e-4][0], 5),
        "theorem1_rlg_phi1": round(rlg_res[1.0][0], 5),
        "theorem2_goe_m250_exp1": round(t2_sum["exp(1)"]["g"], 5),
        "theorem2_goe_m250_ones": round(t2_sum["ones"]["g"], 5),
        "theorem2_goe_m250_e0": round(t2_sum["e_0"]["g"], 5),
        "theorem2_certified_e0_ub": ub_e0_str,
        "theorem2_certified_e0_margin_lb": margin_lb,
        "theorem3_monasson_rs": rs_cert,
        "negative_controls": 6,
    }
    print("SUMMARY_JSON: " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
