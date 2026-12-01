"""Métricas de pronóstico para demanda intermitente, y bootstrap por bloques temporales.

Por qué NO MAPE ni sMAPE con demanda intermitente:
  * MAPE = mean(|e| / y): con y = 0 (25 % de las filas de este dataset) divide por cero; las series intermitentes quedan sin métrica
    o con una métrica dominada por los pocos días de venta.
  * sMAPE = mean(2|e| / (|y| + |f|)): se define cuando y = f = 0 solo por convención, y con y = 0 y cualquier f > 0 vale siempre 2 (máximo),
    sin importar si f es 0,1 o 100: premia pronosticar 0 y no distingue un buen pronóstico fraccionario de uno malo.
  Se usan en su lugar MASE (escalada), WAPE, sesgo y RMSE normalizado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def escala_mase(y_train: np.ndarray, m: int = 7) -> float:
    """MAE dentro de la muestra del pronóstico ingenuo estacional (y_t - y_{t-m}); ignora huecos (NaN). 0 si no hay variación."""
    y = np.asarray(y_train, dtype=float)
    if len(y) <= m:
        return np.nan
    d = np.abs(y[m:] - y[:-m])
    d = d[~np.isnan(d)]
    return float(d.mean()) if len(d) else np.nan


def mase(y, f, escala) -> float:
    """MASE agregada: media de |error| / escala de cada serie. Puntos con escala nula o NaN se descartan (se informan aparte)."""
    y, f, escala = (np.asarray(a, dtype=float) for a in (y, f, escala))
    ok = np.isfinite(escala) & (escala > 0) & np.isfinite(y) & np.isfinite(f)
    return float(np.mean(np.abs(y[ok] - f[ok]) / escala[ok]))


def wape(y, f) -> float:
    """Σ|e| / Σ|y|: error ponderado por volumen; robusta a ceros mientras el total no sea 0."""
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(np.abs(y - f).sum() / np.abs(y).sum())


def sesgo(y, f) -> float:
    """Error medio con signo (f - y) relativo a la demanda media: > 0 sobrestima. En fracción de la media de y."""
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float((f - y).sum() / y.sum())


def rmse(y, f) -> float:
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(np.sqrt(np.mean((f - y) ** 2)))


def nmae(y, f) -> float:
    """MAE dividido por la demanda media (equivale a WAPE cuando se promedia sobre todo el panel; se mantiene por nombre convencional)."""
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(np.abs(y - f).mean() / y.mean())


def pinball(y, q_pred, tau: float) -> float:
    """Pérdida de pinball (cuantil) para el nivel tau: tau·max(y-q,0) + (1-tau)·max(q-y,0)."""
    y, q = np.asarray(y, dtype=float), np.asarray(q_pred, dtype=float)
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def cobertura(y, lo, hi) -> float:
    """Fracción de observaciones dentro de [lo, hi]."""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def bootstrap_bloques(por_bloque: pd.DataFrame, estadistico, n: int = 2000, semilla: int = 42, nivel: float = 0.95):
    """Intervalo por bootstrap de bloques temporales.

    `por_bloque`: una fila por bloque (p. ej. semana calendario) con SUMAS aditivas. Se remuestrean bloques completos con reemplazo
    (los días de una misma semana no son independientes) y `estadistico(sumas)` convierte las sumas remuestreadas en la métrica.
    Devuelve (bajo, alto).
    """
    rng = np.random.default_rng(semilla)
    m = len(por_bloque)
    idx = rng.integers(0, m, size=(n, m))
    vals = por_bloque.to_numpy(dtype=float)
    est = np.array([estadistico(vals[i].sum(axis=0)) for i in idx])
    a = (1 - nivel) / 2
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))
