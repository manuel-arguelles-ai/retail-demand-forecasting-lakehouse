"""Jerarquía agrupada tienda × producto y reconciliación (bottom-up, top-down por proporciones históricas, MinT con encogimiento).

Niveles: total · región · tienda · categoría · producto · región×categoría · tienda×categoría · región×producto · tienda×producto (base, 720).
`S` (nodos × base) suma las series base en cada nodo: todo pronóstico coherente es `S @ b`.

Los pronósticos de demanda no pueden ser negativos y MinT no lo garantiza: tras reconciliar se recortan las series base a >= 0 y los
agregados se recalculan como suma de las bases recortadas. Así la coherencia (la suma de las tiendas es el total) es exacta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NIVELES = ["total", "region", "tienda", "categoria", "producto", "region_categoria", "tienda_categoria", "region_producto", "base"]


def matriz_suma(series: pd.DataFrame):
    """series: columnas store_id, sku_id, region, categoria (una fila por serie base, en el orden del panel)."""
    s = series.reset_index(drop=True)
    claves = {
        "total": lambda r: "total",
        "region": lambda r: r.region,
        "tienda": lambda r: r.store_id,
        "categoria": lambda r: r.categoria,
        "producto": lambda r: r.sku_id,
        "region_categoria": lambda r: f"{r.region}|{r.categoria}",
        "tienda_categoria": lambda r: f"{r.store_id}|{r.categoria}",
        "region_producto": lambda r: f"{r.region}|{r.sku_id}",
        "base": lambda r: f"{r.store_id}|{r.sku_id}",
    }
    filas, nombres, niveles = [], [], []
    n = len(s)
    for nivel in NIVELES:
        k = [claves[nivel](r) for r in s.itertuples()]
        for nombre in dict.fromkeys(k):
            fila = np.zeros(n)
            fila[[i for i, x in enumerate(k) if x == nombre]] = 1.0
            filas.append(fila); nombres.append(nombre); niveles.append(nivel)
    return np.vstack(filas), nombres, np.array(niveles)


def covarianza_encogida(R: np.ndarray) -> np.ndarray:
    """Covarianza de residuos (T × n) encogida hacia su diagonal (Schäfer-Strimmer, como MinT-shrink de Wickramasuriya et al. 2019).

    λ = Σ_{i≠j} Var(r_ij) / Σ_{i≠j} r_ij², con r_ij la correlación muestral. Var(r_ij) se calcula exacta con
    Σ_t (z_i z_j - r_ij)² = Σ_t z_i² z_j² - T r_ij²  (sin materializar el tensor T × n × n).
    """
    T, n = R.shape
    R = R - R.mean(axis=0)
    cov = R.T @ R / T
    sd = np.sqrt(np.diag(cov))
    Z = R / np.where(sd > 0, sd, 1.0)
    corr = Z.T @ Z / T
    var_r = np.maximum((Z ** 2).T @ (Z ** 2) - T * corr ** 2, 0) / (T * (T - 1))
    off = ~np.eye(n, dtype=bool)
    lam = float(np.clip(var_r[off].sum() / max((corr[off] ** 2).sum(), 1e-12), 0, 1))
    W = (1 - lam) * cov + lam * np.diag(np.diag(cov))
    return W + np.eye(n) * 1e-9 * np.trace(W) / n


def reconciliar_mint(base: np.ndarray, S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """base: nodos × H pronósticos independientes. Devuelve las bases reconciliadas (base × H): G = (S'W⁻¹S)⁻¹ S'W⁻¹."""
    Wi_S = np.linalg.solve(W, S)
    G = np.linalg.solve(S.T @ Wi_S, Wi_S.T)
    return G @ base


def bottom_up(base: np.ndarray, niveles: np.ndarray) -> np.ndarray:
    return base[niveles == "base"]


def top_down(base: np.ndarray, niveles: np.ndarray, proporciones: np.ndarray) -> np.ndarray:
    """Reparte el pronóstico del total entre las series base con proporciones históricas (suman 1)."""
    return proporciones[:, None] * base[niveles == "total"][0][None, :]


def coherente(b: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Todos los nodos a partir de las bases no negativas: coherencia exacta."""
    return S @ np.clip(b, 0, None)
