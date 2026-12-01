"""Las métricas se verifican contra cálculos hechos a mano, no contra otra implementación de la misma fórmula."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tslib import metrics as m  # noqa: E402


def test_mase_a_mano():
    # serie de entrenamiento 1,3,2,4 con m=1: diferencias 2,1,2 -> escala 5/3
    esc = m.escala_mase(np.array([1, 3, 2, 4]), m=1)
    assert esc == pytest.approx(5 / 3)
    # errores absolutos 1 y 3 -> MASE = (1/esc + 3/esc) / 2 = 2 / esc = 1,2
    assert m.mase([10, 10], [11, 7], [esc, esc]) == pytest.approx(1.2)


def test_mase_de_la_ingenua_estacional_es_uno_en_muestra():
    y = np.array([5, 7, 6, 9, 5, 8, 4, 6, 5, 8, 7, 5, 6, 8, 4, 9, 6, 7, 5, 8, 3.0])
    esc = m.escala_mase(y, m=7)
    err = np.abs(y[7:] - y[:-7])
    assert m.mase(y[7:], y[:-7], np.full(len(err), esc)) == pytest.approx(1.0)


def test_mase_ignora_huecos_y_series_constantes():
    assert m.escala_mase(np.array([np.nan, 2, 2, np.nan, 2, 2, 2, 2, 2, 2]), m=1) == 0.0
    assert np.isnan(m.escala_mase(np.array([1, 2, 3]), m=7))
    assert m.mase([1, 2], [1, 5], [0.0, 1.0]) == pytest.approx(3.0)  # el punto con escala 0 se descarta


def test_wape_sesgo_rmse_a_mano():
    y, f = np.array([0, 4, 6, 0]), np.array([1, 3, 9, 0])
    assert m.wape(y, f) == pytest.approx((1 + 1 + 3 + 0) / 10)
    assert m.sesgo(y, f) == pytest.approx((1 - 1 + 3 + 0) / 10)
    assert m.rmse(y, f) == pytest.approx(np.sqrt((1 + 1 + 9 + 0) / 4))


def test_pinball_a_mano_y_asimetria():
    # y=10, q=8, tau=0,9 -> 0,9*2 = 1,8 ; q=12 -> 0,1*2 = 0,2: subestimar un cuantil alto cuesta más
    assert m.pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert m.pinball([10], [12], 0.9) == pytest.approx(0.2)
    assert m.pinball([10], [10], 0.5) == 0.0


def test_cobertura_a_mano():
    assert m.cobertura([1, 5, 9, 12], [0, 0, 0, 0], [10, 4, 9, 11]) == pytest.approx(0.5)


def test_mape_y_smape_se_rompen_con_ceros_que_las_metricas_elegidas_resuelven():
    """Demuestra el argumento del módulo: con y=0 el sMAPE vale 2 para CUALQUIER pronóstico positivo."""
    y = np.array([0.0])
    smape = lambda f: 2 * abs(f - 0) / (abs(0) + abs(f))
    assert smape(0.1) == smape(100.0) == 2.0
    assert m.wape(np.array([0.0, 10.0]), np.array([0.1, 10.0])) < m.wape(np.array([0.0, 10.0]), np.array([100.0, 10.0]))


def test_bootstrap_bloques_cubre_la_media_verdadera_y_es_reproducible():
    rng = np.random.default_rng(0)
    semanas = pd.DataFrame({"sa": rng.normal(10, 1, 40) * 7, "n": 7.0})
    est = lambda s: s[0] / s[1]
    lo, hi = m.bootstrap_bloques(semanas, est, n=500)
    assert lo < 10 < hi and hi - lo < 1.0
    assert (lo, hi) == m.bootstrap_bloques(semanas, est, n=500)
