"""MLOps de series de tiempo: un modelo CONGELADO (como uno puesto en producción y no tocado) frente al reentrenado cada semana.

El backtest ya reentrena en cada origen; para medir qué pasa si NO se reentrena se entrena una sola vez en `tau0` y se evalúa en los orígenes
siguientes con las mismas características (que usan datos hasta cada origen). La degradación del congelado frente al reentrenado, por región, es la
señal que la regla de `monitoreo.regla_reentrenamiento` debe detectar; el PSI de las entradas es la señal temprana.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as mt
from . import modelos as M
from . import monitoreo as Mo
from .panel import Panel


def congelado_vs_reentrenado(P: Panel, bt: pd.DataFrame, tau0: int, H: int, horizonte_eval: int = 7) -> pd.DataFrame:
    A = M.Acumulados(P)
    modelo = M.entrenar_global(M.conjunto_entrenamiento(P, A, tau0))
    ref_m28 = M.caracteristicas(P, A, tau0, [1], con_objetivo=False).m28.to_numpy()
    reg = P.series.region.to_numpy()
    # referencia por región: error de VALIDACIÓN (modelo reentrenado, orígenes hasta tau0), antes de que el modelo congelado entrara en servicio
    val = bt[(bt.origen <= P.fechas[tau0]) & (bt.h <= horizonte_eval) & (bt.escala > 0)].copy()
    val["region"] = reg[val.sid.to_numpy()]
    ref_val = {g: mt.mase(x.y, x["global"], x.escala) for g, x in val.groupby("region")}
    filas = []
    for o in sorted(bt.origen.unique()):
        tau = P.idx(o)
        if tau <= tau0:
            continue
        te = M.caracteristicas(P, A, tau, list(range(1, horizonte_eval + 1)))
        te = te[te.y.notna()].copy()
        te["congelado"] = np.clip(modelo.predict(te[M.FEATURES]), 0, None)
        r = bt[(bt.origen == o) & (bt.h <= horizonte_eval)][["sid", "d", "global", "escala"]].rename(columns={"global": "reentrenado"})
        te = te.merge(r, on=["sid", "d"])
        te = te[te.escala > 0]
        psi_reg = {g: Mo.psi(ref_m28[reg == g], M.caracteristicas(P, A, tau, [1], con_objetivo=False).m28.to_numpy()[reg == g]) for g in np.unique(reg)}
        for g in np.unique(reg):
            m = reg[te.sid.to_numpy()] == g
            filas.append(dict(origen=o, region=g, mase_congelado=mt.mase(te.y[m], te.congelado[m], te.escala[m]),
                              mase_reentrenado=mt.mase(te.y[m], te.reentrenado[m], te.escala[m]), psi_m28=psi_reg[g], mase_referencia_validacion=ref_val[g]))
    return pd.DataFrame(filas)
