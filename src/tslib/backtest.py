"""Validación de origen móvil (rolling-origin): en cada origen se reentrena TODO con los datos hasta ese día y se pronostican los 28 siguientes.

Nunca hay una sola partición: la escalera de modelos se evalúa en decenas de orígenes y los intervalos de las métricas salen de un
bootstrap de bloques semanales. Horizontes reportados: 1, 7 y 28 días (el horizonte h agrupa los pasos 1…h del origen).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as mt
from . import modelos as M
from .panel import Panel

MODELOS = ["ingenuo", "ingenuo_estacional", "ets", "tsb", "global"]
CUANTILES = (0.1, 0.5, 0.9)


def un_origen(P: Panel, A: M.Acumulados, tau: int, H: int = 28, n_jobs: int = 1, con_cuantiles: bool = True):
    """Reentrena todo con datos hasta `tau` y pronostica H días. Devuelve (filas del modelo global con sus cuantiles, matrices estadísticas)."""
    est = M.pronosticos_estadisticos(P, tau, H, n_jobs=n_jobs)
    train = M.conjunto_entrenamiento(P, A, tau)
    modelo = M.entrenar_global(train)
    te = M.caracteristicas(P, A, tau, list(range(1, H + 1)))
    te = te[te.y.notna()].copy()
    te["global"] = np.clip(modelo.predict(te[M.FEATURES]), 0, None)
    if con_cuantiles:
        for q in CUANTILES:
            te[f"q{int(q * 100)}"] = M.entrenar_global(train, "quantile", q).predict(te[M.FEATURES])
        te[["q10", "q50", "q90"]] = np.maximum.accumulate(np.clip(te[["q10", "q50", "q90"]].to_numpy(), 0, None), axis=1)  # evita cuantiles cruzados
    return te, est


def correr(P: Panel, origenes: list[int], H: int = 28, n_jobs: int = 1, con_cuantiles: bool = True, progreso=print) -> pd.DataFrame:
    A = M.Acumulados(P)
    out = []
    for k, tau in enumerate(origenes, 1):
        te, est = un_origen(P, A, tau, H, n_jobs, con_cuantiles)
        activos = np.flatnonzero(P.series.lanzamiento_idx.to_numpy() <= tau)   # series con historia al origen: las que los modelos estadísticos pronostican
        for nombre, mat in est.items():
            pos = {sid: i for i, sid in enumerate(activos)}
            te[nombre] = [mat[pos[s], h - 1] if s in pos else np.nan for s, h in zip(te.sid, te.h)]
        esc = np.array([mt.escala_mase(P.Y[s, :tau + 1], 7) for s in range(P.n_series)])
        te["escala"] = esc[te.sid]
        te["origen"] = P.fechas[tau]
        out.append(te)
        progreso(f"origen {k}/{len(origenes)} {P.fechas[tau].date()} filas={len(te)}")
    return pd.concat(out, ignore_index=True)


def metricas_por_horizonte(bt: pd.DataFrame, modelos=MODELOS, horizontes=(1, 7, 28), base_comun: bool = True) -> pd.DataFrame:
    """MASE, WAPE, sesgo y RMSE por modelo y horizonte, sobre las mismas filas (las que todos los modelos pueden pronosticar)."""
    filas = []
    for h in horizontes:
        g = bt[bt.h <= h]
        if base_comun:
            g = g.dropna(subset=list(modelos))
        for m in modelos:
            filas.append(dict(horizonte=h, modelo=m, n=len(g), mase=mt.mase(g.y, g[m], g.escala), wape=mt.wape(g.y, g[m]),
                              sesgo=mt.sesgo(g.y, g[m]), rmse=mt.rmse(g.y, g[m])))
    return pd.DataFrame(filas)


def ic_mase_por_semana(bt: pd.DataFrame, modelo: str, horizonte: int, n: int = 2000):
    """Bootstrap de bloques: la unidad es la semana calendario del día objetivo."""
    g = bt[(bt.h <= horizonte)].dropna(subset=[modelo, "escala"])
    g = g[g.escala > 0]
    g = g.assign(sem=g.d // 7)                      # d = índice de día del objetivo: 7 días consecutivos forman un bloque
    g["err"] = (g[modelo] - g.y).abs() / g.escala
    por = g.groupby("sem").agg(s=("err", "sum"), n=("err", "size"))
    return mt.bootstrap_bloques(por, lambda v: v[0] / v[1], n=n)


def ic_diferencia_mase(bt: pd.DataFrame, a: str, b: str, horizonte: int, n: int = 2000, semilla: int = 42):
    """Diferencia de MASE (a − b) con IC95 por bootstrap de semanas; negativa = `a` se equivoca menos. Pareada: mismas filas, mismos bloques."""
    g = bt[bt.h <= horizonte].dropna(subset=[a, b, "escala"])
    g = g[g.escala > 0]
    d = ((g[a] - g.y).abs() - (g[b] - g.y).abs()) / g.escala
    por = g.assign(d_=d, sem=g.d // 7).groupby("sem").d_.agg(["sum", "size"])
    lo, hi = mt.bootstrap_bloques(por, lambda v: v[0] / v[1], n=n, semilla=semilla)
    return float(d.mean()), lo, hi
