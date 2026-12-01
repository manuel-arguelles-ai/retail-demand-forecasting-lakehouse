"""Reconciliación: la matriz de suma suma bien, MinT devuelve pronósticos coherentes y mejora cuando el ruido es independiente por nodo."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tslib import jerarquia as J  # noqa: E402


def _series(nt=4, nk=6):
    reg = {f"T{i:02d}": ["Norte", "Centro", "Sur"][i % 3] for i in range(nt)}
    cat = {f"P{j:02d}": f"C{j % 3}" for j in range(nk)}
    return pd.DataFrame([(t, p, reg[t], cat[p]) for t in reg for p in cat], columns=["store_id", "sku_id", "region", "categoria"])


def test_matriz_suma_tiene_el_numero_de_nodos_esperado_y_suma_bien():
    s = _series()
    S, nombres, niv = J.matriz_suma(s)
    # 1 + 3 + 4 + 3 + 6 + 9 + 12 + 18 + 24
    assert S.shape == (1 + 3 + 4 + 3 + 6 + 9 + 12 + 18 + 24, 24)
    assert (S[niv == "total"].sum(axis=1) == 24).all()
    b = np.arange(24, dtype=float)
    assert (S @ b)[0] == b.sum()
    reg = (S @ b)[niv == "region"]
    esperado = [b[(s.region == r).to_numpy()].sum() for r in ["Norte", "Centro", "Sur"]]
    assert sorted(reg) == sorted(esperado) or set(reg) == set(esperado)
    assert (S[niv == "base"] == np.eye(24)).all()


def test_mint_devuelve_pronosticos_coherentes_y_es_identidad_si_ya_son_coherentes():
    s = _series()
    S, _, niv = J.matriz_suma(s)
    rng = np.random.default_rng(0)
    W = np.diag(rng.uniform(1, 3, S.shape[0]))
    b = rng.uniform(5, 15, (24, 5))
    coh = S @ b
    assert np.allclose(J.reconciliar_mint(coh, S, W), b)                  # ya coherente: no cambia
    ruidoso = coh + rng.normal(0, 2, coh.shape)
    bt = J.reconciliar_mint(ruidoso, S, W)
    todo = S @ bt
    assert np.allclose(todo[niv == "total"][0], bt.sum(axis=0))              # el total es la suma de las bases


def test_mint_mejora_el_error_con_ruido_independiente_por_nodo():
    s = _series()
    S, _, niv = J.matriz_suma(s)
    rng = np.random.default_rng(1)
    err_base, err_mint = [], []
    W = np.eye(S.shape[0])
    for _ in range(200):
        b = rng.uniform(5, 15, (24, 1))
        verdad = S @ b
        base = verdad + rng.normal(0, 1.5, verdad.shape)                      # ruido independiente en cada nodo, incluidos los agregados
        rec = S @ J.reconciliar_mint(base, S, W)
        err_base.append(np.mean((base - verdad) ** 2)); err_mint.append(np.mean((rec - verdad) ** 2))
    assert np.mean(err_mint) < np.mean(err_base)


def test_coherente_recorta_negativos_y_mantiene_la_suma_exacta():
    s = _series()
    S, _, niv = J.matriz_suma(s)
    b = np.random.default_rng(2).normal(2, 3, (24, 4))
    todo = J.coherente(b, S)
    assert (todo >= 0).all()
    assert np.allclose(todo[niv == "total"][0], np.clip(b, 0, None).sum(axis=0))


def test_top_down_y_bottom_up():
    s = _series(); S, _, niv = J.matriz_suma(s)
    base = np.vstack([np.full(3, 24.0)] + [np.zeros(3)] * (S.shape[0] - 1))
    prop = np.full(24, 1 / 24)
    assert np.allclose(J.top_down(base, niv, prop), 1.0)
    assert J.bottom_up(base, niv).shape == (24, 3)


def test_covarianza_encogida_es_simetrica_definida_positiva():
    R = np.random.default_rng(3).normal(size=(60, 30)) @ np.random.default_rng(4).normal(size=(30, 30))
    W = J.covarianza_encogida(R)
    assert np.allclose(W, W.T) and np.linalg.eigvalsh(W).min() > 0
