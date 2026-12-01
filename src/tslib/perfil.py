"""Perfilamiento específico de series de tiempo: huecos, ceros, clasificación de la demanda (ADI/CV²), estacionariedad, descomposición STL y ACF."""
from __future__ import annotations

import numpy as np
import pandas as pd

ADI_CORTE, CV2_CORTE = 1.32, 0.49    # Syntetos-Boylan (2005); config/parametros.yaml los sobrescribe
CLASES = {(False, False): "suave", (False, True): "erratica", (True, False): "intermitente", (True, True): "grumos"}


def clasificar_adi_cv2(Y: np.ndarray, hasta: int | None = None) -> pd.DataFrame:
    """ADI = días observados / días con venta; CV² = (desv/media)² de los tamaños de venta > 0. Usa solo columnas < `hasta` si se indica."""
    Yv = Y if hasta is None else Y[:, :hasta]
    filas = []
    for s in range(Yv.shape[0]):
        y = Yv[s][~np.isnan(Yv[s])]
        nz = y[y > 0]
        if len(nz) < 2:
            filas.append((np.nan, np.nan, "sin_datos", len(y), float((y == 0).mean()) if len(y) else np.nan)); continue
        adi, cv2 = len(y) / len(nz), (nz.std() / nz.mean()) ** 2
        filas.append((adi, cv2, CLASES[(adi >= ADI_CORTE, cv2 >= CV2_CORTE)], len(y), float((y == 0).mean())))
    return pd.DataFrame(filas, columns=["adi", "cv2", "clase", "n_dias", "prop_ceros"])


def huecos(Y: np.ndarray, lanzamiento_idx: np.ndarray) -> pd.DataFrame:
    """Por serie: días esperados (desde el lanzamiento), días sin fila y la racha más larga de días sin fila (cierres)."""
    filas = []
    for s in range(Y.shape[0]):
        y = np.isnan(Y[s, int(lanzamiento_idx[s]):])
        racha = mx = 0
        for v in y:
            racha = racha + 1 if v else 0
            mx = max(mx, racha)
        filas.append((len(y), int(y.sum()), mx))
    return pd.DataFrame(filas, columns=["dias_esperados", "dias_sin_fila", "racha_max_sin_fila"])


def estacionariedad(y: np.ndarray) -> dict:
    """ADF (H0: raíz unitaria) y KPSS (H0: estacionaria): se reportan ambos porque se contradicen a menudo y la conclusión surge de leerlos juntos."""
    from statsmodels.tsa.stattools import adfuller, kpss
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    adf = adfuller(y, autolag="AIC")
    kp = kpss(y, regression="c", nlags="auto")
    p_adf, p_kpss = float(adf[1]), float(kp[1])
    concl = ("estacionaria" if p_adf < 0.05 and p_kpss >= 0.05 else "no estacionaria (tendencia / raíz unitaria)" if p_adf >= 0.05 and p_kpss < 0.05
             else "diferencia-estacionaria o contradictoria" )
    return {"adf_p": p_adf, "kpss_p": p_kpss, "conclusion": concl}


def descomposicion_stl(y: np.ndarray, periodo: int = 7):
    from statsmodels.tsa.seasonal import STL
    return STL(pd.Series(y), period=periodo, robust=True).fit()


def fuerza_estacional_y_tendencia(res) -> tuple[float, float]:
    """Fuerza (Hyndman): 1 - Var(resto) / Var(resto + componente). 0 = ninguna, 1 = total."""
    resto = res.resid
    return (max(0.0, 1 - resto.var() / (resto + res.seasonal).var()), max(0.0, 1 - resto.var() / (resto + res.trend).var()))


def acf(y: np.ndarray, nlags: int = 35) -> np.ndarray:
    from statsmodels.tsa.stattools import acf as _acf
    y = np.asarray(y, dtype=float)
    return _acf(y[~np.isnan(y)], nlags=nlags, fft=True)
