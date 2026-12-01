"""Experimento de reconciliación jerárquica sobre los 1.072 nodos (tienda × producto y todos sus agregados).

Pronóstico base = ETS independiente en CADA nodo (por eso incoherente: la suma de las tiendas no es el total). Se comparan:
  base (incoherente) · bottom-up · top-down (proporciones de los últimos 28 días) · MinT-shrink · y la suma de las bases del modelo global.
Los cierres de tienda cuentan como demanda 0 (una tienda cerrada no vende): los agregados son sumas de ventas reales.
Prophet se evalúa solo en los niveles agregados (total, región, categoría), donde la demanda es suave y con calendario claro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import jerarquia as J
from . import metrics as mt
from .panel import Panel


def _ets_nodos(Yn: np.ndarray, fechas: pd.DatetimeIndex, tau: int, H: int, n_jobs: int) -> np.ndarray:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    df = pd.concat([pd.DataFrame({"unique_id": i, "ds": fechas[:tau + 1], "y": Yn[i, :tau + 1]}) for i in range(Yn.shape[0]) if Yn[i, :tau + 1].any()])
    f = StatsForecast(models=[AutoETS(season_length=7)], freq="D", n_jobs=n_jobs).forecast(df=df, h=H)
    out = np.zeros((Yn.shape[0], H))
    piv = f.pivot(index="unique_id", columns="ds", values="AutoETS")
    out[piv.index.to_numpy()] = np.clip(piv.to_numpy(), 0, None)
    return out


def prophet_nodo(y: np.ndarray, fechas: pd.DatetimeIndex, tau: int, H: int, feriados: pd.DataFrame | None) -> np.ndarray:
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    from prophet import Prophet
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False, holidays=feriados)
    m.fit(pd.DataFrame({"ds": fechas[:tau + 1], "y": y[:tau + 1]}))
    f = m.predict(pd.DataFrame({"ds": fechas[tau + 1:tau + 1 + H]}))
    return np.clip(f.yhat.to_numpy(), 0, None)


def evaluar(P: Panel, origenes: list[int], H: int, n_jobs: int, residuos_dias: int = 91, global_bt: pd.DataFrame | None = None,
            feriados: pd.DataFrame | None = None, niveles_prophet=("total", "region", "categoria"), progreso=print) -> pd.DataFrame:
    S, nombres, niv = J.matriz_suma(P.series)
    Yb = np.nan_to_num(P.Y)
    Yn = S @ Yb                                              # ventas reales de los 1.072 nodos
    filas = []
    for k, tau in enumerate(origenes, 1):
        real = Yn[:, tau + 1:tau + 1 + H]
        base = _ets_nodos(Yn, P.fechas, tau, H, n_jobs)
        tr = Yn[:, :tau + 1]
        R = (tr[:, 7:] - tr[:, :-7])[:, -residuos_dias:].T    # residuos del ingenuo estacional como proxy de los errores de ajuste
        W = J.covarianza_encogida(R)
        props = Yb[:, tau - 27:tau + 1].sum(axis=1)
        props = props / props.sum()
        metodos = {"base_ets": base,
                   "bottom_up": J.coherente(J.bottom_up(base, niv), S),
                   "top_down": J.coherente(J.top_down(base, niv, props), S),
                   "mint_shrink": J.coherente(J.reconciliar_mint(base, S, W), S)}
        if global_bt is not None:
            g = global_bt[global_bt.origen == P.fechas[tau]]
            Gb = np.zeros((P.n_series, H))
            Gb[g.sid.to_numpy(), g.h.to_numpy() - 1] = g["global"].to_numpy()
            metodos["global_bottom_up"] = S @ Gb
        if feriados is not None or niveles_prophet:
            pro = base.copy()
            for i in np.flatnonzero(np.isin(niv, list(niveles_prophet))):
                pro[i] = prophet_nodo(Yn[i], P.fechas, tau, H, feriados)
            metodos["prophet_agregado"] = pro
        esc = np.array([mt.escala_mase(Yn[i, :tau + 1], 7) for i in range(len(nombres))])
        for nombre, F in metodos.items():
            for nivel in dict.fromkeys(niv):
                m = niv == nivel
                if nombre == "prophet_agregado" and nivel not in niveles_prophet:
                    continue
                for h in (7, 28):
                    e = np.abs(F[m][:, :h] - real[m][:, :h]) / np.where(esc[m] > 0, esc[m], np.nan)[:, None]
                    filas.append(dict(origen=P.fechas[tau], metodo=nombre, nivel=nivel, horizonte=h, mase=float(np.nanmean(e)), n_nodos=int(m.sum())))
        coh = np.abs(metodos["mint_shrink"][niv == "total"][0] - metodos["mint_shrink"][niv == "base"].sum(axis=0)).max()
        filas.append(dict(origen=P.fechas[tau], metodo="coherencia_mint_max_dif", nivel="total", horizonte=H, mase=float(coh), n_nodos=1))
        progreso(f"jerarquía origen {k}/{len(origenes)} {P.fechas[tau].date()}")
    return pd.DataFrame(filas)
