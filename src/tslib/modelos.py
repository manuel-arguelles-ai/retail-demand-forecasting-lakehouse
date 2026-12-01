"""Escalera de modelos: ingenuo -> ingenuo estacional -> suavizamiento exponencial (ETS) / TSB -> modelo global (LightGBM).

Convenciones: un origen `tau` es el índice del último día OBSERVADO; se pronostican los días tau+1 … tau+H.
Nada de lo que usa un pronóstico puede venir de después de `tau`, salvo lo que se conoce de antemano (calendario y promociones planificadas).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Panel

HORIZONTES_ENTRENAMIENTO = [1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 21, 25, 28]
FEATURES = ["h", "m7", "m28", "m91", "sd28", "z28", "ultima", "recencia", "promo28", "tendencia", "mismo_dow", "anual", "dow", "feriado", "promo",
            "doy_sin", "doy_cos", "edad", "store", "cat", "reg"]


class Acumulados:
    """Sumas acumuladas por serie que permiten medias, desviaciones y proporciones de ceros en ventanas, sin recorrer los datos."""

    def __init__(self, P: Panel):
        Y = P.Y
        obs = ~np.isnan(Y)
        V = np.where(obs, Y, 0.0)
        self.C, self.C2, self.N = (np.cumsum(a, axis=1) for a in (V, V ** 2, obs.astype(float)))
        self.Z = np.cumsum(obs & (Y == 0), axis=1).astype(float)
        self.PR = np.cumsum(P.promo, axis=1)
        idx = np.arange(Y.shape[1])[None, :]
        pos = np.where(obs & (Y > 0), idx, -1)
        self.ultima_venta = np.maximum.accumulate(pos, axis=1)
        ult = np.where(obs, idx, -1)
        ult = np.maximum.accumulate(ult, axis=1)
        self.ultimo_valor = np.where(ult >= 0, np.take_along_axis(np.where(obs, Y, 0.0), np.maximum(ult, 0), axis=1), np.nan)

    def ventana(self, A, tau: int, w: int):
        lo = max(tau - w, -1)
        base = A[:, lo] if lo >= 0 else 0.0
        return A[:, tau] - base


def _media_nan(M: np.ndarray) -> np.ndarray:
    n = (~np.isnan(M)).sum(axis=1)
    s = np.nansum(M, axis=1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def caracteristicas(P: Panel, A: Acumulados, tau: int, horizontes, con_objetivo: bool = True) -> pd.DataFrame:
    S = P.n_series
    m = {}
    for w in (7, 28, 91):
        n = A.ventana(A.N, tau, w)
        m[w] = np.where(n > 0, A.ventana(A.C, tau, w) / np.maximum(n, 1), np.nan)
    n28 = A.ventana(A.N, tau, 28)
    var28 = np.where(n28 > 1, A.ventana(A.C2, tau, 28) / np.maximum(n28, 1) - m[28] ** 2, np.nan)
    sd28 = np.sqrt(np.maximum(var28, 0))
    z28 = np.where(n28 > 0, A.ventana(A.Z, tau, 28) / np.maximum(n28, 1), np.nan)
    recencia = np.where(A.ultima_venta[:, tau] >= 0, tau - A.ultima_venta[:, tau], 999)
    promo28 = A.ventana(A.PR, tau, 28) / 28.0
    tend = m[7] / np.where(m[91] > 0, m[91], np.nan)
    lanz = P.series.lanzamiento_idx.to_numpy()
    ultimo = A.ultimo_valor[:, tau]
    bloques = []
    for h in horizontes:
        d = tau + h
        if d >= P.Y.shape[1]:
            continue
        k0 = int(np.ceil(h / 7))
        cols = [d - 7 * k for k in range(k0, k0 + 4) if d - 7 * k >= 0]
        mismo = _media_nan(P.Y[:, cols]) if cols else np.full(S, np.nan)
        if d - 364 - 1 >= 0:
            anual = _media_nan(P.Y[:, d - 365:d - 362])
        else:
            anual = np.full(S, np.nan)
        doy = P.fechas[d].dayofyear
        df = pd.DataFrame({"h": h, "m7": m[7], "m28": m[28], "m91": m[91], "sd28": sd28, "z28": z28, "ultima": ultimo, "recencia": recencia,
                           "promo28": promo28, "tendencia": tend, "mismo_dow": mismo, "anual": anual, "dow": P.dow[d], "feriado": int(P.feriado[d]),
                           "promo": P.promo[:, d], "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                           "edad": d - lanz, "store": P.series.store_code.to_numpy(), "cat": P.series.cat_code.to_numpy(),
                           "reg": P.series.reg_code.to_numpy()})
        df["sid"], df["d"] = np.arange(S), d
        if con_objetivo:
            df["y"] = P.Y[:, d]
        bloques.append(df)
    return pd.concat(bloques, ignore_index=True)


def conjunto_entrenamiento(P: Panel, A: Acumulados, tau_corte: int, paso: int = 7, dias_minimos: int = 120) -> pd.DataFrame:
    """Filas (serie, origen τ, horizonte h) con objetivo observado hasta `tau_corte`. Orígenes semanales alineados al corte."""
    partes = []
    for tau in range(tau_corte - paso * 130, tau_corte, paso):
        if tau < dias_minimos:
            continue
        hs = [h for h in HORIZONTES_ENTRENAMIENTO if tau + h <= tau_corte]
        if hs:
            partes.append(caracteristicas(P, A, tau, hs))
    df = pd.concat(partes, ignore_index=True)
    df = df[df.y.notna() & (df.edad >= 0)]
    return df


TWEEDIE_P = 1.3
PARAMS = dict(n_estimators=250, learning_rate=0.06, num_leaves=63, min_child_samples=60, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=-1, random_state=42)


def entrenar_global(train: pd.DataFrame, objetivo: str = "tweedie", alpha: float | None = None):
    import lightgbm as lgb
    p = dict(PARAMS)
    if objetivo == "tweedie":
        p.update(objective="tweedie", tweedie_variance_power=TWEEDIE_P)
    else:
        p.update(objective="quantile", alpha=alpha)
    return lgb.LGBMRegressor(**p).fit(train[FEATURES], train.y, categorical_feature=["store", "cat", "reg"])


def rellenar_huecos(Y: np.ndarray) -> np.ndarray:
    """Para los modelos estadísticos (que no admiten NaN): un hueco se rellena con el mismo día de la semana anterior (o 0)."""
    Y = Y.copy()
    for d in range(7, Y.shape[1]):
        m = np.isnan(Y[:, d])
        Y[m, d] = Y[m, d - 7]
    return np.nan_to_num(Y)


def pronosticos_estadisticos(P: Panel, tau: int, H: int, n_jobs: int = 1) -> dict[str, np.ndarray]:
    """Ingenuo, ingenuo estacional (7), AutoETS (estacional 7) y TSB: cada uno devuelve una matriz S × H."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, Naive, SeasonalNaive, TSB
    Y = rellenar_huecos(P.Y[:, :tau + 1])
    lanz = P.series.lanzamiento_idx.to_numpy()
    df = pd.concat([pd.DataFrame({"unique_id": s, "ds": P.fechas[lanz[s]:tau + 1], "y": Y[s, lanz[s]:]}) for s in range(P.n_series)])
    sf = StatsForecast(models=[Naive(), SeasonalNaive(season_length=7), AutoETS(season_length=7), TSB(alpha_d=0.2, alpha_p=0.2)], freq="D", n_jobs=n_jobs)
    f = sf.forecast(df=df, h=H)
    out = {}
    for col, nombre in (("Naive", "ingenuo"), ("SeasonalNaive", "ingenuo_estacional"), ("AutoETS", "ets"), ("TSB", "tsb")):
        out[nombre] = np.clip(f.pivot(index="unique_id", columns="ds", values=col).to_numpy(), 0, None)
    return out
