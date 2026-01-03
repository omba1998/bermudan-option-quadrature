# -*- coding: utf-8 -*-
"""
quad_appendixA.py
Approche 3 (Appendix A) — F·(v∘w) en n'utilisant que 2m éléments (1ère/dernière ligne),
en évitant les multiplications par ~0. S'utilise SANS modifier ton script original.

Exports:
- bermudan_PTBS_appendixA(...)
- build_ptbs_approach3_impact_xlsx(...)
"""

import math
import time
import numpy as np
import pandas as pd

try:
    from scipy import sparse  # uniquement pour indiquer le backend dans l'xlsx de comparaison
    _HAVE_SPARSE = True
except Exception:
    sparse = None
    _HAVE_SPARSE = False


# ------------------------------- utilitaires internes --------------------------------

def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

def _build_first_last_lines(
    s: np.ndarray, r: float, sigma: float, delta: float, dt: float, thresh: float = 1e-10
):
    """
    Build vfirst = F[1,:] and vlast = F[m,:].
    Returns BOTH:
      - nzfirst_idx (1-based index of last non-zero in vfirst)
      - nzlast_idx  (1-based index of first non-zero in vlast)
      - count_first, count_last (non-zero counts for first/last rows)
      - f11
      - cbeg, cend (1-based) for middle rows using the *counts* as in the paper.
    """
    m  = len(s)
    sd = math.sqrt((sigma * sigma) * dt)
    inv_norm = 1.0 / (math.sqrt(2.0 * math.pi) * sd)
    drift = (r - delta - 0.5 * sigma * sigma) * dt

    # row i = 1
    mu1    = s[0] + drift
    vfirst = np.exp(-0.5 * ((s - mu1) / sd)**2) * inv_norm
    vfirst[vfirst < thresh] = 0.0

    # row i = m
    mum   = s[-1] + drift
    vlast = np.exp(-0.5 * ((s - mum) / sd)**2) * inv_norm
    vlast[vlast < thresh] = 0.0

    # --- indices (1-based) for first/last line loops
    nzfirst_idx = int(np.max(np.flatnonzero(vfirst)) + 1) if np.any(vfirst > 0) else 1
    nzlast_idx  = int(np.min(np.flatnonzero(vlast))  + 1) if np.any(vlast  > 0) else m

    # --- counts for band widths (for cbeg/cend)
    count_first = nzfirst_idx                         # number of nonzeros in first row
    count_last  = m - nzlast_idx + 1                 # number of nonzeros in last row

    # safety
    count_first = max(count_first, 1)
    count_last  = max(count_last, 1)

    f11 = float(vfirst[0])

    # cbeg(i) = max(i - count_last + 1, 1)
    # cend(i) = min(i + count_first - 1, m)
    cbeg = np.empty(m, dtype=int)  # 1-based
    cend = np.empty(m, dtype=int)  # 1-based
    for i1 in range(1, m + 1):
        cbeg[i1 - 1] = max(i1 - count_last + 1, 1)
        cend[i1 - 1] = min(i1 + count_first - 1, m)

    return vfirst, vlast, nzfirst_idx, nzlast_idx, count_first, count_last, f11, cbeg, cend


def _appendixA_F_times_v(
    v_hadamard: np.ndarray,           # v := V_{t+h} ∘ w  (Simpson already applied)
    vfirst: np.ndarray, vlast: np.ndarray,
    nzfirst_idx: int, nzlast_idx: int,  # 1-based INDICES for first/last-line loops
    f11: float,
    cbeg_1b: np.ndarray, cend_1b: np.ndarray
) -> np.ndarray:
    """
    u = F * v (Appendix A) using:
      - first-line loop j = 1..nzfirst_idx
      - last-line  loop j = nzlast_idx..m
      - middle rows with cbeg/cend (1-based)
    """
    m = len(v_hadamard)
    u = np.zeros(m, dtype=float)

    # ----- first line (i=1): j = 1..nzfirst_idx
    j_end0 = nzfirst_idx - 1  # 0-based
    if j_end0 >= 0:
        u[0] = float(np.dot(vfirst[:nzfirst_idx], v_hadamard[:nzfirst_idx]))

    # ----- middle lines (i = 2..m-1)
    for i1 in range(2, m):
        i0 = i1 - 1

        # left band: j = cbeg(i)..i-1
        j_start0 = cbeg_1b[i0] - 1
        j_end0   = i0 - 1
        if j_start0 <= j_end0:
            js = np.arange(j_start0, j_end0 + 1)
            # vlast(m - i + j) in 1-based -> 0-based: vlast[(m - i1) + (j1 - 1)]
            idx_vlast = (m - i1) + js
            u[i0] += float(np.dot(vlast[idx_vlast], v_hadamard[js]))

        # diagonal
        u[i0] += f11 * v_hadamard[i0]

        # right band: j = i+1..cend(i)
        j_start0 = i0 + 1
        j_end0   = cend_1b[i0] - 1
        if j_start0 <= j_end0:
            js = np.arange(j_start0, j_end0 + 1)
            idx_vfirst = (js - i0)  # (j - i + 1) in 1-based -> (j0 - i0) in 0-based
            u[i0] += float(np.dot(vfirst[idx_vfirst], v_hadamard[js]))

    # ----- last line (i=m): j = nzlast_idx..m
    j0 = nzlast_idx - 1  # 0-based start column for last row
    if j0 < m:
        u[-1] = float(np.dot(vlast[j0:], v_hadamard[j0:]))

    return u


# ------------------------------- API exportée --------------------------------

def bermudan_PTBS_appendixA(
    S0, K, r, sigma, T, delta, m, n_steps,
    build_log_grid, simpson_weights, bs_put_price,
    thresh: float = 1e-10
) -> float:
    """
    AM_PTBS avec multiplication Appendix A (sans stocker F entière).
    Nécessite build_log_grid, simpson_weights, bs_put_price fournis par le script original.
    """
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S  = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)

    (vfirst, vlast,
     nzfirst_idx, nzlast_idx,
     count_first, count_last,
     f11, cbeg_1b, cend_1b) = _build_first_last_lines(s, r, sigma, delta, dt, thresh=thresh)

    # PTBS (pénultième): init avec BS(h)
    V = np.maximum(
        payoff,
        np.array([bs_put_price(float(Si), K, r, sigma, dt, q=delta) for Si in S])
    )

    for _ in range(n_steps - 1):
        v_hadamard = V * wS                     # v = V_{t+h} ∘ w   (IMPORTANT)
        u = _appendixA_F_times_v(
            v_hadamard, vfirst, vlast,
            nzfirst_idx, nzlast_idx,  # indices (NOT counts)
            f11, cbeg_1b, cend_1b
        )
        cont = math.exp(-r * dt) * u            # actualisation
        V = np.maximum(payoff, cont)

    return float(np.interp(math.log(S0), s, V))


def build_ptbs_approach3_impact_xlsx(
    S0=50.0, K=50.0, sigma=0.30, r=0.05, delta=0.02,
    n_values=(60, 180, 365),
    m_values=(301, 401, 501, 601, 701, 801),
    xlsx_name="ptbs_approach3_impact.xlsx",
    repeats=3,
    # helpers du script original:
    build_log_grid=None, simpson_weights=None, bs_put_price=None,
    bermudan_PTBS_with_M=None,
):
    """
    Compare Approche 3 (Appendix A) vs Approche 1 (Dense) et Approche 2 (Dense+Sparse).
    Ne modifie pas la structure de ton code original (helpers passés en paramètres).
    """
    assert build_log_grid and simpson_weights and bs_put_price and bermudan_PTBS_with_M, \
        "Passe: build_log_grid, simpson_weights, bs_put_price, bermudan_PTBS_with_M"

    def timed(fn, repeats=3):
        best = float("inf"); out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            dt = time.perf_counter() - t0
            if dt < best: best = dt
        return out, best

    rows_vs_dense, rows_vs_sparse = [], []

    for n_steps in n_values:
        T = n_steps / 365.0
        for m in m_values:
            # Dense (Approche 1)
            am_dense, t_dense = timed(
                lambda: bermudan_PTBS_with_M(S0, K, r, sigma, T, delta, m, n_steps, use_sparse=False),
                repeats=repeats
            )
            # Dense+Sparse (Approche 2)
            am_sparse, t_sprs = timed(
                lambda: bermudan_PTBS_with_M(S0, K, r, sigma, T, delta, m, n_steps, use_sparse=True),
                repeats=repeats
            )
            # Appendix A (Approche 3)
            am_appA, t_appA = timed(
                lambda: bermudan_PTBS_appendixA(
                    S0, K, r, sigma, T, delta, m, n_steps,
                    build_log_grid, simpson_weights, bs_put_price
                ),
                repeats=repeats
            )

            rows_vs_dense.append({
                "n": n_steps, "m": m,
                "PTBS_dense": am_dense,
                "PTBS_appendixA": am_appA,
                "diff_AppA_minus_Dense": am_appA - am_dense,
                "rel_AppA_vs_Dense": (am_appA - am_dense) / max(abs(am_dense), 1e-12),
                "time_dense_s": t_dense,
                "time_appendixA_s": t_appA,
                "speedup_AppA_over_Dense": t_dense / t_appA if t_appA > 0 else float("inf"),
            })

            rows_vs_sparse.append({
                "n": n_steps, "m": m,
                "PTBS_sparse": am_sparse,
                "PTBS_appendixA": am_appA,
                "diff_AppA_minus_Sparse": am_appA - am_sparse,
                "rel_AppA_vs_Sparse": (am_appA - am_sparse) / max(abs(am_sparse), 1e-12),
                "time_sparse_s": t_sprs,
                "time_appendixA_s": t_appA,
                "speedup_AppA_over_Sparse": t_sprs / t_appA if t_appA > 0 else float("inf"),
                "sparse_backend": ("csr" if (_HAVE_SPARSE and sparse is not None) else "dense_fallback")
            })

    df_vs_dense  = pd.DataFrame(rows_vs_dense).round(10)
    df_vs_sparse = pd.DataFrame(rows_vs_sparse).round(10)

    with pd.ExcelWriter(xlsx_name, engine="xlsxwriter") as writer:
        legend = [
            ["LÉGENDE — Section III (Simonato, 2016) — Approche 3 (Appendix A)"],
            ["Appendix A: n'utilise que 2m éléments (1ère/dernière ligne de F), évite les zéros"],
            ["Comparaisons: AM_PTBS(App.3) vs AM_PTBS(Dense) et vs AM_PTBS(Dense+Sparse)"],
            [f"Chaque temps = meilleur sur {repeats} runs"],
        ]
        pd.DataFrame(legend).to_excel(writer, sheet_name="Légende", header=False, index=False)

        df_vs_dense.to_excel(writer,  sheet_name="PTBS_vs_Dense_Approach3", index=False)
        df_vs_sparse.to_excel(writer, sheet_name="PTBS_vs_Sparse_Approach3", index=False)

        for sn in ["PTBS_vs_Dense_Approach3", "PTBS_vs_Sparse_Approach3"]:
            ws = writer.sheets[sn]
            try: ws.autofit()
            except Exception: pass

    print(f"✅ '{xlsx_name}' écrit : Légende, PTBS_vs_Dense_Approach3, PTBS_vs_Sparse_Approach3")
