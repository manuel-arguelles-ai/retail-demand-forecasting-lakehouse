"""La conformal logra la cobertura nominal en datos con cobertura conocida y no mira el futuro."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tslib import probabilistico as pr  # noqa: E402


def _bt(n_orig=12, n_series=60, H=28, sesgo=0.0, semilla=1):
    rng = np.random.default_rng(semilla)
    filas = []
    for k in range(n_orig):
        tau = 100 + 7 * k
        for s in range(n_series):
            f = rng.uniform(5, 20)
            for h in range(1, H + 1):
                filas.append((pd.Timestamp("2025-01-01") + pd.Timedelta(days=tau), s, tau + h, h, f + sesgo + rng.normal(0, 3), f, 3.0))
    return pd.DataFrame(filas, columns=["origen", "sid", "d", "h", "y", "global", "escala"])


def test_cobertura_cercana_a_la_nominal_con_ruido_gaussiano():
    out = pr.conformal_movil(_bt())
    g = out.dropna(subset=["c10", "c90"])
    assert len(g) > 5000
    cob = ((g.y >= g.c10) & (g.y <= g.c90)).mean()
    assert abs(cob - 0.8) < 0.03, cob


def test_los_primeros_origenes_sin_calibracion_quedan_vacios():
    out = pr.conformal_movil(_bt(), min_origenes=4)
    primeros = sorted(out.origen.unique())[:4]
    assert out[out.origen.isin(primeros)].c90.isna().all()


def test_no_usa_residuos_cuyo_objetivo_aun_no_ocurre():
    """Si se alteran los y de un origen FUTURO, los intervalos de un origen anterior no cambian."""
    base = _bt()
    a = pr.conformal_movil(base)
    alterado = base.copy()
    ultimo = alterado.origen.max()
    alterado.loc[alterado.origen == ultimo, "y"] += 1000
    b = pr.conformal_movil(alterado)
    previos = a.origen < ultimo
    pd.testing.assert_series_equal(a.loc[previos, "c90"], b.loc[previos, "c90"])


def test_el_intervalo_se_adapta_al_sesgo_del_modelo():
    out = pr.conformal_movil(_bt(sesgo=4.0))   # el modelo subestima 4 unidades: el intervalo debe subir para cubrir igual
    g = out.dropna(subset=["c10", "c90"])
    assert abs(((g.y >= g.c10) & (g.y <= g.c90)).mean() - 0.8) < 0.03
