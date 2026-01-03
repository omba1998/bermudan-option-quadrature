# -*- coding: utf-8 -*-
"""
Figure 1 — Prix de l'option de vente bermudienne avec quadrature simplifiée
Reproduction fidèle (noir & blanc), version multi-K.

Paramètres :
    S0=50, K∈[50,52,55], σ=0.40, r=0.05, δ=0.02,
    T=30 jours (n=30, h=1/365)
    Densités < 1e-10 mises à zéro.

Sortie :
    - figure1_prix_bermudienne_K=<K>.png   (un fichier par valeur de K)
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ===================== Paramètres de référence =====================
S0      = 50.0
SIGMA   = 0.40
R       = 0.05
DELTA   = 0.02
H       = 1.0 / 365.0
N_STEPS = 30
T       = N_STEPS * H
DENSITY_THRESH = 1e-10

# Grilles à tester (selon article)
M_LIST = list(range(121, 371, 2))   # m impairs : 121, 123, ..., 369
K_LIST = [50.0, 52.0, 55.0]         # valeurs d’exercice à comparer

# ===================== Style noir & blanc (article) =====================
plt.rcParams.update({
    "figure.dpi": 300,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "lines.linewidth": 1.0,
    "grid.alpha": 0.25,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
})

# ===================== Fonctions utilitaires =====================
def simpson_weights(m: int, ds: float) -> np.ndarray:
    """Poids de Simpson pour m points (m impair)."""
    if m % 2 == 0:
        raise ValueError("Simpson requiert m impair.")
    w = np.ones(m)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w * (ds / 3.0)

def build_log_grid(S0: float, sigma: float, T: float, n_steps: int, m: int):
    """Grille uniforme en s=ln(S) couvrant ±10·σ_{T-h}."""
    s0 = math.log(S0)
    h = T / n_steps
    sigma_T_h = sigma * math.sqrt(max(n_steps - 1, 1) * h)
    half = 10.0 * sigma_T_h
    s = np.linspace(s0 - half, s0 + half, m)
    ds = s[1] - s[0]
    return s, ds

def normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def continuation_values(V_next, s, wS, r, sigma, delta, dt):
    """Valeurs de continuation : e^{-r dt} Σ_j V_{t+dt}(s_j) f(s_j|s_i) w_j."""
    mu = s + (r - delta - 0.5 * sigma * sigma) * dt
    sd = math.sqrt((sigma * sigma) * dt)
    Z = (s[np.newaxis, :] - mu[:, np.newaxis]) / sd
    K = normal_pdf(Z) / sd
    K[K < DENSITY_THRESH] = 0.0
    return math.exp(-r * dt) * (K @ (wS * V_next))

def N(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_put_price(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """Prix européen Black–Scholes pour un put."""
    if T <= 0:
        return max(K - S, 0.0)
    vsqrt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt
    d2 = d1 - vsqrt
    return K * math.exp(-r * T) * N(-d2) - S * math.exp(-q * T) * N(-d1)

def _center_price(V: np.ndarray) -> float:
    """Prix au point central de la grille."""
    return float(V[(len(V) - 1) // 2])

# ===================== Méthodes de pricing =====================
def bermudan_naive(S0, K, r, sigma, T, delta, m, n_steps):
    """Méthode naïve (sans lissage PTBS)."""
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)
    V = payoff.copy()
    for _ in range(n_steps):
        cont = continuation_values(V, s, wS, r, sigma, delta, dt)
        V = np.maximum(payoff, cont)
    return _center_price(V)

def bermudan_ptbs(S0, K, r, sigma, T, delta, m, n_steps):
    """Méthode PTBS (avec lissage Black–Scholes au pas pénultième)."""
    dt = T / n_steps
    s, ds = build_log_grid(S0, sigma, T, n_steps, m)
    S = np.exp(s)
    wS = simpson_weights(m, ds)
    payoff = np.maximum(K - S, 0.0)
    # Initialisation à T-h : prix BS
    V = np.maximum(payoff, np.array([bs_put_price(Si, K, r, sigma, dt, q=delta) for Si in S]))
    for _ in range(n_steps - 1):
        cont = continuation_values(V, s, wS, r, sigma, delta, dt)
        V = np.maximum(payoff, cont)
    return _center_price(V)

# ===================== Routine principale (multi-K) =====================
if __name__ == "__main__":
    for K in K_LIST:
        am_naive, am_ptbs = [], []
        for m in M_LIST:
            am_naive.append(bermudan_naive(S0, K, R, SIGMA, T, DELTA, m, N_STEPS))
            am_ptbs.append(bermudan_ptbs(S0, K, R, SIGMA, T, DELTA, m, N_STEPS))

        plt.figure()
        plt.plot(M_LIST, am_naive, color="black", linestyle="-",  label="Sans prix analytiques (naïf)")
        plt.plot(M_LIST, am_ptbs,  color="black", linestyle="--", label="Avec prix analytiques (PTBS)")
        plt.xlabel("Nombre de points sur la grille (m)")
        plt.ylabel("Prix de l’option de vente bermudienne")
        plt.title(f"Convergence du prix Bermudan — K = {K:.0f}")
        plt.xlim(100, 400)
        if abs(K - 52.0) < 1e-12:
            plt.ylim(3.386, 3.400)
        plt.legend(loc="upper right", frameon=False)
        plt.grid(False)
        plt.tight_layout()
        plt.savefig(f"figure1_prix_bermudienne_K={K:.0f}.png", dpi=300)
        plt.close()

    print("✅ Figures PNG sauvegardées pour tous les K :", K_LIST)
