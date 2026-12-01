"""Detección de anomalías y cambios de régimen, y reglas de monitoreo, sobre casos con respuesta conocida."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tslib import anomalias as A, monitoreo as Mo  # noqa: E402


def test_detecta_picos_inyectados_en_una_serie_poisson():
    rng = np.random.default_rng(0)
    Y = rng.poisson(10, (30, 400)).astype(float)
    verdad = np.zeros_like(Y, dtype=bool)
    for s, d in zip(rng.integers(0, 30, 40), rng.integers(80, 400, 40)):
        Y[s, d] *= 6; verdad[s, d] = True
    det = A.detectar(Y, umbral=6)
    m = A.pr_f1(det, verdad, np.arange(400)[None, :] >= 70)
    assert m["recall"] > 0.9 and m["precision"] > 0.9


def test_el_piso_poisson_evita_falsas_alarmas_en_series_casi_vacias():
    rng = np.random.default_rng(1)
    Y = rng.poisson(0.2, (40, 500)).astype(float)       # intermitente: mediana 0 y MAD 0
    det = A.detectar(Y, umbral=6)
    assert det[:, 70:].mean() < 0.01


def test_huecos_nan_no_rompen_el_detector():
    Y = np.random.default_rng(2).poisson(8, (5, 200)).astype(float)
    Y[:, 100:130] = np.nan
    assert np.isfinite(A.puntaje_z(Y)[:, 150:]).all()


def test_segmentacion_encuentra_un_salto_y_no_inventa_cortes_en_ruido():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(1.0, 0.03, 60), rng.normal(0.7, 0.03, 40)]
    c = A.segmentacion_binaria(x, penalizacion=12)
    assert len(c) == 1 and abs(c[0] - 60) <= 2
    assert A.segmentacion_binaria(rng.normal(1.0, 0.03, 100), penalizacion=12) == []


def test_cusum_en_linea_alarma_despues_del_salto():
    rng = np.random.default_rng(4)
    x = np.r_[rng.normal(1, 0.03, 60), rng.normal(0.7, 0.03, 20)]
    i = A.cusum_en_linea(x, n_ref=40)
    assert i is not None and 60 <= i <= 64
    assert A.cusum_en_linea(rng.normal(1, 0.03, 100), n_ref=40) is None


def test_razon_vs_resto_cancela_la_estacionalidad_comun_y_ve_el_salto_propio():
    rng = np.random.default_rng(5)
    D = 7 * 80
    est = 1 + 0.4 * np.sin(2 * np.pi * np.arange(D) / 365)
    Y = np.tile(rng.uniform(5, 15, (20, 1)), (1, D)) * est[None, :]
    grupo = np.zeros(20, dtype=bool); grupo[:5] = True
    Y[grupo, 7 * 50:] *= 0.7
    x = A.razon_vs_resto(Y, grupo)
    assert x[:50].mean() / x[50:].mean() > 1.35 and np.std(x[:50]) < 0.01


def test_psi_cero_si_no_hay_cambio_y_alto_si_la_distribucion_se_mueve():
    rng = np.random.default_rng(6)
    ref = rng.normal(0, 1, 5000)
    assert Mo.psi(ref, rng.normal(0, 1, 5000)) < 0.05
    assert Mo.psi(ref, rng.normal(1.5, 1, 5000)) > 0.25


def test_la_regla_dispara_con_degradacion_sostenida_y_no_con_un_pico_aislado():
    base = [1.0, 1.02, 0.98, 1.0, 1.01, 0.99] + [1.0] * 6
    ok = pd.DataFrame({"origen": range(12), "mase": base})
    assert not Mo.regla_reentrenamiento(ok, psi_col=None).reentrenar.any()
    pico = ok.copy(); pico.loc[8, "mase"] = 1.8                       # un solo origen malo
    degrada = ok.copy(); degrada.loc[7:, "mase"] = 1.4                 # degradación sostenida
    assert Mo.regla_reentrenamiento(degrada, psi_col=None).reentrenar.any()
    r = Mo.regla_reentrenamiento(pico, psi_col=None)
    assert r.reentrenar.sum() <= 3   # la media móvil de 4 orígenes puede arrastrar un pico, pero no sostenerlo


def test_detectar_regimen_distingue_caida_propia_de_alza_composicional():
    rng = np.random.default_rng(7)
    D, base = 7 * 90, np.tile(rng.uniform(8, 12, (24, 1)), (1, 7 * 90)) * (1 + 0.3 * np.sin(2 * np.pi * np.arange(7 * 90) / 365))[None, :]
    Y = base * rng.normal(1, 0.02, base.shape)
    Y[:6, 7 * 60:] *= 0.7                                           # el grupo A cae 30 % en la semana 60
    grupos = {"A": np.arange(0, 6), "B": np.arange(6, 12), "C": np.arange(12, 18), "D": np.arange(18, 24)}
    r = A.detectar_regimen(Y, grupos, penalizacion=25)
    assert r.loc["A", "veredicto"] == "caida" and abs(r.loc["A", "semana_corte"] - 60) <= 2
    assert (r.drop("A").veredicto != "caida").all()                 # los demás suben en términos relativos pero NO son una caída
