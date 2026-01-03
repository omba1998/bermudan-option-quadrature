# -*- coding: utf-8 -*-
"""
Quadrature (Simpson) — Put européen & bermudan
Comparaisons NAÏF vs PTBS (Penultimate Time Step Black–Scholes)
+ Implémentations efficaces (Section III) : Approche 1 (dense), 2 (sparse), 3 (Appendix A)

Auteur : Raymond Omba Loseke Lokika
Dépendances : numpy, pandas, (optionnel) scipy.sparse, xlsxwriter
Sorties :
- quadrature_put_convergence.xlsx
- ptbs_impact.xlsx                 (PTBS original vs Approche 1/2)
- ptbs_approach3_impact.xlsx       (Approche 3 vs Approche 1/2)

PLAN (correspondance code ↔ questions du devoir)
------------------------------------------------
[Item 1] Bases/notation (Section II) : build_log_grid, simpson_weights, normal_pdf, bs_put_price
[Item 2] Réplication Table 1 (K=50 ; n=60 & 365) : run_suite_to_excel (feuilles n=60 et n=365)
[Item 3] Implémentation naïve (sans PTBS) : price_put_euro_bermudan_naive + continuation_values
[Item 4] PTBS (penultimate) & impact : price_put_euro_bermudan_ptbs ; comparaison dans XLS
[Item 5] Suggestions 1 & 2 (Section III) : build_dense_M / build_sparse_M / bermudan_PTBS_with_M
[Item 6] Suggestion 3 (Appendix A) : module quad_appendixA.py + build_ptbs_approach3_impact_xlsx (appelé dans __main__)
[Item 8] Figure 1 (fait dans ton script de figure séparé, non inclus ici)
[Item 9] Discussion dans le rapport à partir des XLS générés
"""

from __future__ import annotations
import math
import time
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

# [Item 6] Approche 3 (Appendix A) importée sans modifier l’original
from quad_appendixA import build_ptbs_approach3_impact_xlsx

# SciPy est optionnelle : si absente, on retombe en dense
try:
    from scipy import sparse  # type: ignore
    _HAVE_SPARSE = True
except Exception:
    sparse = None
    _HAVE_SPARSE = False


# =============================================================================
# [Item 1] Utilitaires de base (grille, Simpson, densité normale, Black–Scholes)
# =============================================================================

def simpson_weights(m: int, ds: float) -> np.ndarray:
    """
    [Item 1] Poids de Simpson sur une grille uniforme de m points (m doit être impair).
    Renvoie un vecteur de taille m dont la somme ~ longueur d’intervalle,
    compatible avec une intégration vectorisée.
    """
    if m % 2 == 0:
        raise ValueError("Simpson requiert m impair.")
    w = np.ones(m)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w * (ds / 3.0)


def build_log_grid(S0: float, sigma: float, T: float, n_steps: int, m: int) -> Tuple[np.ndarray, float]:
    """
    [Item 1] Grille uniforme en s = ln(S) centrée sur ln(S0), bornée à ±10*σ_{T-h}.
    Paramètres : S0 (spot), sigma (vol), T (maturité), n_steps (h=T/n), m (impair).
    Retour : (s, ds)
    """
    if m % 2 == 0:
        raise ValueError("m doit être impair.")
    s0 = math.log(S0)
    h = T / n_steps
    sigma_T_h = sigma * math.sqrt(max(n_steps - 1, 1) * h)
    half = 10.0 * sigma_T_h
    s = np.linspace(s0 - half, s0 + half, m)
    ds = float(s[1] - s[0])
    return s, ds


def normal_pdf(x: np.ndarray) -> np.ndarray:
    """ [Item 1] Densité de N(0,1) évaluée en x (vectorisée). """
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def N(x: float) -> float:
    """ [Item 1] Fonction de répartition N(0,1) scalaire (pour Black–Scholes). """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_put_price(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """
    [Item 1] Put européen Black–Scholes (dividende continu q).
    [Utilisé à l’Item 4] pour le lissage PTBS au pas pénultième (h = T/n_steps).
    """
    if T <= 0:
        return max(K - S, 0.0)
    vsqrt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt
    d2 = d1 - vsqrt
    return K * math.exp(-r * T) * N(-d2) - S * math.exp(-q * T) * N(-d1)


# =============================================================================
# [Items 2–3–4] Continuation par quadrature — Version originale (reconstruit F à chaque pas)
# =============================================================================

def continuation_values(V_next: np.ndarray,
                        s: np.ndarray,
                        wS: np.ndarray,
                        r: float,
                        sigma: float,
                        delta: float,
                        dt: float) -> np.ndarray:
    """
    [Item 3] c_t = e^{-r dt} * ∫ V_{t+dt}(s') f(s'|s) ds' via Simpson.
    Implémentation 'naïve' : reconstruit la matrice de transition F à chaque pas.
    Sert à la fois pour l’européen et le bermudan.
    """
    mu = s + (r - delta - 0.5 * sigma * sigma) * dt
    sd = math.sqrt((sigma * sigma) * dt)
    Z = (s[np.newaxis, :] - mu[:, np.newaxis]) / sd               # (m, m)
    F = normal_pdf(Z) / sd                                        # densités
    F[F < 1e-10] = 0.0                                            # seuillage
    return math.exp(-r * dt) * (F @ (wS * V_next))


# =============================================================================
# [Items 2–3] Prix EU/AM — NAÏF ; [Item 4] Variante PTBS (penultimate)
# =============================================================================

def price_put_euro_bermudan_naive(S0: float, K: float, r: float, sigma: float,
                                  T: float, delta: float, m: int, n_steps: int) -> Tuple[float, float]:
    """
    [Items 2–3] Renvoie (EU_NAIVE, AM_NAIVE).
    - Européenne : backward pur avec continuation_values
    - Bermudane : backward + max(payoff, continuation)
    """
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)

    # Européenne
    V_eur = payoff.copy()
    for _ in range(n_steps):
        V_eur = continuation_values(V_eur, s, wS, r, sigma, delta, dt)

    # Bermudane
    V_berm = payoff.copy()
    for _ in range(n_steps):
        cont = continuation_values(V_berm, s, wS, r, sigma, delta, dt)
        V_berm = np.maximum(payoff, cont)

    s0 = math.log(S0)
    return float(np.interp(s0, s, V_eur)), float(np.interp(s0, s, V_berm))


def price_put_euro_bermudan_ptbs(S0: float, K: float, r: float, sigma: float,
                                 T: float, delta: float, m: int, n_steps: int) -> Tuple[float, float]:
    """
    [Item 4] Variante PTBS : au pas pénultième (h = T/n_steps),
    v_{T-h} = max(payoff, BS_put(h)), puis induction arrière.
    Renvoie (EU_PTBS, AM_PTBS) pour comparaison d’impact.
    """
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)

    # Étape pénultième : européens BS(h)
    V_eur = np.array([bs_put_price(Si, K, r, sigma, dt, q=delta) for Si in S])
    V_berm = np.maximum(payoff, V_eur)

    for _ in range(n_steps - 1):
        V_eur = continuation_values(V_eur, s, wS, r, sigma, delta, dt)
        contB = continuation_values(V_berm, s, wS, r, sigma, delta, dt)
        V_berm = np.maximum(payoff, contB)

    s0 = math.log(S0)
    return float(np.interp(s0, s, V_eur)), float(np.interp(s0, s, V_berm))


# =============================================================================
# [Item 5] Section III — Implémentations efficaces
#   - Approche 1 : M dense (pré-calculée)
#   - Approche 2 : M sparse (CSR) si SciPy dispo
#   (Approche 3 est fournie dans quad_appendixA.py et appelée depuis __main__)
# =============================================================================

def build_dense_M(s: np.ndarray, wS: np.ndarray,
                  r: float, sigma: float, delta: float, dt: float,
                  thresh: float = 1e-10) -> np.ndarray:
    """
    [Item 5 — Suggestion 1] Construit M = e^{-r h} * F * diag(w), en dense, seuillée < thresh.
    Utilisation : c = M @ V (évite de reconstruire F à chaque pas).
    """
    mu = s + (r - delta - 0.5 * sigma * sigma) * dt
    sd = math.sqrt((sigma * sigma) * dt)
    Z = (s[np.newaxis, :] - mu[:, np.newaxis]) / sd
    # 1/(sqrt(2π) * sd) * exp(-z^2/2)
    F = np.exp(-0.5 * Z * Z) / (math.sqrt(2.0 * math.pi) * sd)
    F[F < thresh] = 0.0
    return math.exp(-r * dt) * (F * wS[np.newaxis, :])


def build_sparse_M(s: np.ndarray, wS: np.ndarray,
                   r: float, sigma: float, delta: float, dt: float,
                   thresh: float = 1e-10):
    """
    [Item 5 — Suggestion 2] Version sparse (CSR) si SciPy dispo,
    sinon renvoie la dense. Élimine les ~0 via 'thresh'.
    """
    M_dense = build_dense_M(s, wS, r, sigma, delta, dt, thresh=thresh)
    if _HAVE_SPARSE:
        return sparse.csr_matrix(M_dense)  # type: ignore
    return M_dense


def bermudan_PTBS_with_M(S0: float, K: float, r: float, sigma: float, T: float, delta: float,
                         m: int, n_steps: int, use_sparse: bool = False) -> float:
    """
    [Item 5] AM_PTBS avec M pré-calculée (dense ou sparse).
    Même prix que l’original (Item 4), mais calcule c = M @ V au lieu de reconstruire F.
    Sert aux comparaisons de temps (speedup) Approches 1 & 2.
    """
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)

    M = build_sparse_M(s, wS, r, sigma, delta, dt) if use_sparse else build_dense_M(s, wS, r, sigma, delta, dt)

    # PTBS (pénultième)
    V = np.maximum(payoff, np.array([bs_put_price(float(Si), K, r, sigma, dt, q=delta) for Si in S]))
    steps = n_steps - 1

    if _HAVE_SPARSE and use_sparse and sparse.issparse(M):  # type: ignore
        for _ in range(steps):
            cont = M.dot(V)          # (m,) = (m,m)·(m,)
            V = np.maximum(payoff, cont)
    else:
        for _ in range(steps):
            cont = M @ V
            V = np.maximum(payoff, cont)

    s0 = math.log(S0)
    return float(np.interp(s0, s, V))


# =============================================================================
# [Items 2–5–6] Générateurs de sorties Excel (inchangé + comparaisons Section III)
# =============================================================================

def run_suite_to_excel(S0: float = 50.0, K: float = 50.0, sigma: float = 0.30,
                       r: float = 0.05, delta: float = 0.02,
                       filename: str = "quadrature_put_convergence.xlsx") -> None:
    """
    [Items 2–4] Garde EXACTEMENT la structure/sortie originale.
    Feuilles : Légende, n=60, n=180, n=365.
    - Compare NAÏF vs PTBS pour EU/AM (servira à l’Item 2 + discussion Item 4).
    """
    n_values = [60, 180, 365]
    m_values = [201, 301, 401, 501, 601, 701, 801]

    with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
        # LÉGENDE (utile aussi pour [Item 1] dans le rapport)
        legend = [
            ["LÉGENDE (Explication des colonnes)"],
            [""],
            ["n", "Nombre de pas temporels (plus grand → meilleure précision)."],
            ["m", "Nombre de points sur la grille log(S)."],
            ["BS_EU", "Prix Black–Scholes exact (put européen)."],
            ["EU_NAIVE / PTBS", "Prix européen quadrature (naïf ou lissé PTBS)."],
            ["AM_NAIVE / PTBS", "Prix Bermudan quadrature (naïf ou PTBS)."],
            ["RelErr_*", "Erreur relative vs BS (pour le put européen)."],
            [""],
            [f"Paramètres fixes : S₀={S0}, K={K}, σ={sigma}, r={r}, δ={delta}, h=1/365"],
            ["Troncature densité : < 1e-10"],
        ]
        pd.DataFrame(legend).to_excel(writer, sheet_name="Légende", header=False, index=False)

        # Feuilles par n (dont n=60 et n=365 pour [Item 2])
        for n_steps in n_values:
            T = n_steps / 365.0
            bs = bs_put_price(S0, K, r, sigma, T, q=delta)

            rows = []
            for m in m_values:
                euN, amN = price_put_euro_bermudan_naive(S0, K, r, sigma, T, delta, m, n_steps)  # [Item 3]
                euP, amP = price_put_euro_bermudan_ptbs (S0, K, r, sigma, T, delta, m, n_steps)  # [Item 4]
                rows.append({
                    "n": n_steps, "m": m,
                    "BS_EU": bs,
                    "EU_NAIVE": euN, "EU_PTBS": euP,
                    "AM_NAIVE": amN, "AM_PTBS": amP,
                    "RelErr_EU_NAIVE": (euN - bs) / bs,
                    "RelErr_EU_PTBS": (euP - bs) / bs
                })

            df = pd.DataFrame(rows).round(6)
            df.to_excel(writer, sheet_name=f"n={n_steps}", index=False)
            try:
                writer.sheets[f"n={n_steps}"].autofit()  # type: ignore
            except Exception:
                pass

    print(f"✅ '{filename}' écrit : Légende, n=60, n=180, n=365")


def build_ptbs_impact_xlsx(S0: float = 50.0, K: float = 50.0, sigma: float = 0.30,
                           r: float = 0.05, delta: float = 0.02,
                           n_values: Iterable[int] = (60, 180, 365),
                           m_values: Iterable[int] = (301, 401, 501, 601, 701, 801),
                           xlsx_name: str = "ptbs_impact.xlsx") -> None:
    """
    [Item 5] Produit deux feuilles :
      - PTBS_vs_Dense          : PTBS original vs PTBS(Approche 1 Dense)
      - PTBS_vs_Dense+Sparse   : PTBS original vs PTBS(Approche 2 Dense+Sparse)
    + temps & speedup pour commenter séparément S1 et S2 dans le rapport.
    """
    rows_dense: list[dict] = []
    rows_sparse: list[dict] = []

    for n_steps in n_values:
        T = n_steps / 365.0

        for m in m_values:
            # PTBS original (reconstruit à chaque pas) — référence
            t0 = time.perf_counter()
            am_ptbs_orig = price_put_euro_bermudan_ptbs(S0, K, r, sigma, T, delta, m, n_steps)[1]
            t1 = time.perf_counter()

            # Approche 1 : Dense
            t2 = time.perf_counter()
            am_ptbs_dense = bermudan_PTBS_with_M(S0, K, r, sigma, T, delta, m, n_steps, use_sparse=False)
            t3 = time.perf_counter()

            # Approche 2 : Sparse (CSR) si dispo
            t4 = time.perf_counter()
            am_ptbs_sparse = bermudan_PTBS_with_M(S0, K, r, sigma, T, delta, m, n_steps, use_sparse=True)
            t5 = time.perf_counter()

            rows_dense.append({
                "n": n_steps, "m": m,
                "PTBS_original": am_ptbs_orig,
                "PTBS_dense": am_ptbs_dense,
                "diff_dense_minus_orig": am_ptbs_dense - am_ptbs_orig,
                "rel_dense_vs_orig": (am_ptbs_dense - am_ptbs_orig) / max(abs(am_ptbs_orig), 1e-12),
                "time_PTBS_original_s": t1 - t0,
                "time_PTBS_dense_s": t3 - t2,
                "speedup_dense": (t1 - t0) / (t3 - t2) if (t3 - t2) > 0 else float("inf"),
            })

            rows_sparse.append({
                "n": n_steps, "m": m,
                "PTBS_original": am_ptbs_orig,
                "PTBS_dense_sparse": am_ptbs_sparse,
                "diff_(dense+spr)_minus_orig": am_ptbs_sparse - am_ptbs_orig,
                "rel_(dense+spr)_vs_orig": (am_ptbs_sparse - am_ptbs_orig) / max(abs(am_ptbs_orig), 1e-12),
                "time_PTBS_original_s": t1 - t0,
                "time_PTBS_dense_sparse_s": t5 - t4,
                "speedup_dense_sparse": (t1 - t0) / (t5 - t4) if (t5 - t4) > 0 else float("inf"),
                "sparse_backend": ("csr" if (_HAVE_SPARSE and sparse is not None) else "dense_fallback")
            })

    df_dense  = pd.DataFrame(rows_dense).round(10)
    df_sparse = pd.DataFrame(rows_sparse).round(10)

    with pd.ExcelWriter(xlsx_name, engine="xlsxwriter") as writer:
        legend = [
            ["LÉGENDE — Section III (Simonato, 2016)"],
            ["Approche 1 (Dense): ct = e^{-rh} F (v_{t+h} ∘ w), F pré-calculée puis réutilisée"],
            ["Approche 2 (Sparse): seuillage < 1e-10 + stockage CSR (si SciPy), multiplie uniquement les non-nuls"],
            [""],
            ["Feuille PTBS_vs_Dense: AM_PTBS original vs AM_PTBS(Dense) + temps + speedup"],
            ["Feuille PTBS_vs_Dense+Sparse: AM_PTBS original vs AM_PTBS(Dense+Sparse) + temps + speedup"],
        ]
        pd.DataFrame(legend).to_excel(writer, sheet_name="Légende", header=False, index=False)

        df_dense.to_excel(writer,   sheet_name="PTBS_vs_Dense", index=False)
        df_sparse.to_excel(writer,  sheet_name="PTBS_vs_Dense+Sparse", index=False)

        for sn in ["PTBS_vs_Dense", "PTBS_vs_Dense+Sparse"]:
            try:
                writer.sheets[sn].autofit()  # type: ignore
            except Exception:
                pass

    print(f"✅ '{xlsx_name}' écrit : Légende, PTBS_vs_Dense, PTBS_vs_Dense+Sparse")


def _bermudan_PTBS_with_M_wrapper(*args, **kwargs) -> float:
    """ [Item 6] Petit wrapper pour passer la fonction à l’outil Approche 3. """
    return bermudan_PTBS_with_M(*args, **kwargs)


# =============================================================================
# [Item 2] + [Item 4] + [Item 5] + [Item 6] Point d’entrée — Instance prête à exécuter
# =============================================================================

if __name__ == "__main__":
    # -------------------------------
    # Paramètres DÉMO (instance concrète exigée par l’énoncé)
    # -------------------------------
    S0    = 50.0
    K     = 50.0
    sigma = 0.30
    r     = 0.05
    delta = 0.02

    # [Items 2–4] Prix EU/AM — NAÏF vs PTBS pour n∈{60,180,365}, m∈{201..801}
    # => génère 'quadrature_put_convergence.xlsx' (inclure n=60 et n=365 dans le rapport)
    run_suite_to_excel(S0=S0, K=K, sigma=sigma, r=r, delta=delta,
                       filename="quadrature_put_convergence.xlsx")

    # [Item 5] Comparaisons Section III — Approches 1 (dense) et 2 (sparse)
    # => génère 'ptbs_impact.xlsx' (prix identiques, timings & speedups pour discussion séparée)
    build_ptbs_impact_xlsx(
        S0=S0, K=K, sigma=sigma, r=r, delta=delta,
        n_values=(60, 180, 365),
        m_values=(301, 401, 501, 601, 701, 801),
        xlsx_name="ptbs_impact.xlsx"
    )

    # [Item 6] Comparaisons Section III — Approche 3 (Appendix A) vs Approches 1 & 2
    # utilise les helpers locaux + l’implémentation Appendix A importée
    # => génère 'ptbs_approach3_impact.xlsx' (prix, timings, speedups)
    build_ptbs_approach3_impact_xlsx(
        S0=S0, K=K, sigma=sigma, r=r, delta=delta,
        n_values=(60, 180, 365),
        m_values=(301, 401, 501, 601, 701, 801),
        xlsx_name="ptbs_approach3_impact.xlsx",
        repeats=3,
        build_log_grid=build_log_grid,
        simpson_weights=simpson_weights,
        bs_put_price=bs_put_price,
        bermudan_PTBS_with_M=_bermudan_PTBS_with_M_wrapper,
    )
