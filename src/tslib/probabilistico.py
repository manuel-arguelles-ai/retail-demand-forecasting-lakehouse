"""Pronóstico probabilístico: cuantiles por regresión (LightGBM, en backtest.py) y *conformal prediction* de residuos normalizados.

Conformal (split, con calibración móvil): en el origen `o` solo se usan residuos de orígenes ANTERIORES cuyo objetivo ya se había observado
(día objetivo <= o). El residuo con signo se normaliza por la escala de la serie (MAE del ingenuo estacional en muestra): así series de
volumen muy distinto comparten un mismo cuantil. El intervalo del origen `o` es  f + q_tau · escala  con q_tau el cuantil empírico de esos residuos,
por tramo de horizonte (la incertidumbre crece con el horizonte). La garantía de cobertura es marginal y aproximada: con demanda discreta
e intermitente puede quedar algo por encima o por debajo del nominal, y por eso se mide en vez de suponerse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as mt

TRAMOS = [(1, 1), (2, 7), (8, 28)]
TAUS = (0.1, 0.5, 0.9)


def tramo(h: np.ndarray) -> np.ndarray:
    out = np.zeros(len(h), dtype=int)
    for i, (a, b) in enumerate(TRAMOS):
        out[(h >= a) & (h <= b)] = i
    return out


def conformal_movil(bt: pd.DataFrame, modelo: str = "global", min_origenes: int = 4, ventana_origenes: int | None = None) -> pd.DataFrame:
    """Agrega las columnas c10, c50, c90 (cuantiles conformales). Las filas sin suficiente calibración quedan en NaN."""
    bt = bt.sort_values(["origen", "sid", "h"]).reset_index(drop=True).copy()
    bt["r"] = (bt.y - bt[modelo]) / bt.escala.where(bt.escala > 0)
    bt["tr"] = tramo(bt.h.to_numpy())
    for t in TAUS:
        bt[f"c{int(t * 100)}"] = np.nan
    origenes = sorted(bt.origen.unique())
    for k, o in enumerate(origenes):
        idx_o = bt.index[bt.origen == o]
        tau_o = int(bt.loc[idx_o, "d"].min()) - int(bt.loc[idx_o, "h"].min())   # índice del último día observado en este origen
        previos = [p for p in origenes[:k]]
        if ventana_origenes:
            previos = previos[-ventana_origenes:]
        cal = bt[bt.origen.isin(previos) & (bt.d <= tau_o) & bt.r.notna()]
        if cal.origen.nunique() < min_origenes:
            continue
        for tr_ in range(len(TRAMOS)):
            c = cal.r[cal.tr == tr_].to_numpy()
            if len(c) < 200:
                continue
            filas = idx_o[bt.loc[idx_o, "tr"].to_numpy() == tr_]
            esc = bt.loc[filas, "escala"].to_numpy()
            f = bt.loc[filas, modelo].to_numpy()
            for t in TAUS:
                bt.loc[filas, f"c{int(t * 100)}"] = np.clip(f + np.quantile(c, t) * np.where(esc > 0, esc, 0), 0, None)
    cols = ["c10", "c50", "c90"]
    bt[cols] = np.maximum.accumulate(bt[cols].to_numpy(), axis=1)
    return bt.drop(columns=["r", "tr"])


def evaluar_intervalos(bt: pd.DataFrame, lo: str, hi: str, mediana: str, nominal: float = 0.8) -> dict:
    g = bt.dropna(subset=[lo, hi, mediana])
    return {"n": int(len(g)), "cobertura": mt.cobertura(g.y, g[lo], g[hi]), "nominal": nominal,
            "pinball_p10": mt.pinball(g.y, g[lo], 0.1), "pinball_p50": mt.pinball(g.y, g[mediana], 0.5), "pinball_p90": mt.pinball(g.y, g[hi], 0.9),
            "ancho_medio": float((g[hi] - g[lo]).mean())}
