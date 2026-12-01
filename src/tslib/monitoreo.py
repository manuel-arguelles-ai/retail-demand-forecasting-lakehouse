"""Monitoreo de modelos de series de tiempo: deriva de entradas (PSI), degradación del error en el tiempo y regla de reentrenamiento.

Regla de reentrenamiento (umbrales declarados y evaluados contra el quiebre inyectado en `docs/DISENO.md`):
  reentrenar SI  (MASE móvil de 4 orígenes > 1,15 × MASE de validación previo al despliegue, 2 orígenes consecutivos)
              O  (PSI de alguna variable monitoreada > 0,25, 2 orígenes consecutivos)
              O  (MASE del modelo en servicio > 1,15 × MASE de un challenger reentrenado, 2 orígenes consecutivos).
  Por qué tres señales (medido contra el quiebre inyectado, ver docs/DISENO.md): el error mide el daño pero llega con retraso (hay que esperar a que ocurra el día pronosticado); el PSI de las entradas
  avisa antes pero también salta ante cambios que no dañan al modelo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(ref: np.ndarray, act: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Índice de estabilidad de la población con cortes por cuantiles de la referencia. < 0,1 estable · 0,1–0,25 moderado · > 0,25 significativo."""
    ref, act = np.asarray(ref, dtype=float), np.asarray(act, dtype=float)
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if len(cortes) == 0:
        return 0.0
    p = np.bincount(np.searchsorted(cortes, ref, side="right"), minlength=len(cortes) + 1) / len(ref)
    q = np.bincount(np.searchsorted(cortes, act, side="right"), minlength=len(cortes) + 1) / len(act)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def regla_reentrenamiento(serie: pd.DataFrame, mase_col: str = "mase", psi_col: str | None = "psi", ref_origenes: int = 6, referencia: float | None = None, challenger_col: str | None = None, factor_challenger: float = 1.15,
                          factor: float = 1.15, psi_umbral: float = 0.25, consecutivos: int = 2, ventana: int = 4) -> pd.DataFrame:
    """`serie`: una fila por origen (ordenada) con el MASE de ese origen y, opcionalmente, un PSI. Devuelve las señales y la decisión por origen."""
    s = serie.sort_values("origen").reset_index(drop=True).copy()
    # La referencia correcta es el error de VALIDACIÓN previo al despliegue (`referencia`); si no se da, se usan los primeros orígenes monitoreados,
    # que solo sirve cuando todavía no hay degradación.
    ref = referencia if referencia is not None else s[mase_col].iloc[:ref_origenes].median()
    s["mase_movil"] = s[mase_col].rolling(ventana, min_periods=2).mean()
    s["sen_error"] = (s.mase_movil > factor * ref).fillna(False)
    s["sen_psi"] = (s[psi_col] > psi_umbral) if psi_col and psi_col in s else False
    # Señal de challenger: el modelo en servicio frente a uno reentrenado en sombra con los mismos datos. Es la más sensible, porque el error
    # absoluto puede seguir «aceptable» mientras un reentrenado lo hace claramente mejor.
    s["sen_challenger"] = (s[mase_col] > factor_challenger * s[challenger_col]) if challenger_col else False
    for c in ("sen_error", "sen_psi", "sen_challenger"):
        s[c + "_consec"] = s[c].astype(int).rolling(consecutivos).sum().fillna(0) >= consecutivos
    s["reentrenar"] = s.sen_error_consec | s.sen_psi_consec | s.sen_challenger_consec
    s["mase_referencia"] = ref
    return s
