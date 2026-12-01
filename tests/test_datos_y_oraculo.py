"""El generador es reproducible y el oráculo reproduce la verdad inyectada, sin necesitar un workspace."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qa"))
sys.path.insert(0, str(ROOT / "data"))
import generar  # noqa: E402
import oraculo  # noqa: E402

ESPERADO = json.loads((ROOT / "qa" / "esperado.json").read_text())
VERDAD = json.loads((ROOT / "qa" / "verdad.json").read_text())


def test_el_oraculo_reproduce_las_cifras_guardadas():
    assert oraculo.cifras() == ESPERADO


def test_la_segunda_pasada_del_merge_no_cambia_nada():
    inc = ESPERADO["lote_incremental"]
    assert inc["segunda_pasada_insertadas"] == 0 and inc["segunda_pasada_actualizadas"] == 0
    assert inc["merge_insertadas"] > 0 and inc["merge_actualizadas"] > 0


def test_cada_fila_cruda_esta_contabilizada():
    """entrada = silver + cuarentena + duplicados exactos, en cada lote; nada se pierde en silencio."""
    i = ESPERADO["lote_inicial"]
    assert i["filas_crudas"] == i["silver"] + sum(i["cuarentena"].values()) + i["duplicados_exactos"]


def test_la_suciedad_inyectada_es_lo_que_el_oraculo_encuentra():
    ini = VERDAD["suciedad_lote_inicial"]
    q = ESPERADO["lote_inicial"]["cuarentena"]
    assert q["tienda_desconocida"] == ini["tienda_desconocida"]
    # nulas y negativas se inyectan sobre filas distintas o la misma: el oráculo nunca encuentra MÁS de lo inyectado
    assert q["unidades_nulas"] <= ini["unidades_nulas"] and q["unidades_negativas"] <= ini["unidades_negativas"]
    assert ESPERADO["lote_inicial"]["duplicados_exactos"] <= ini["duplicados_exactos"] + 1


def test_el_generador_es_reproducible(tmp_path):
    _, _, _, _, v1, _, o1 = generar.generar()
    _, _, _, _, v2, _, o2 = generar.generar()
    pd.testing.assert_frame_equal(v1, v2)
    assert o1 == o2


def test_el_quiebre_estructural_esta_en_los_datos_y_solo_en_el_sur():
    v = pd.read_csv(ROOT / "qa" / "ventas_verdad.csv.gz", parse_dates=["sale_date"])
    reg = pd.read_csv(ROOT / "data" / "landing" / "initial" / "stores" / "stores.csv").set_index("store_id").region
    v["region"] = v.store_id.map(reg)
    f = pd.Timestamp(VERDAD["quiebre_estructural"]["fecha"])
    antes = v[(v.sale_date >= f - pd.Timedelta(days=120)) & (v.sale_date < f)].groupby(["region"]).units.mean()
    despues = v[(v.sale_date >= f) & (v.sale_date < f + pd.Timedelta(days=120))].groupby(["region"]).units.mean()
    razon = despues / antes
    assert razon["Sur"] < 0.85 * razon["Centro"]   # cae en el Sur frente al resto (la estacionalidad afecta a todas)


def test_las_clases_de_demanda_coinciden_con_los_perfiles_generados():
    tiendas = set(oraculo.leer(oraculo.L / "initial/stores/stores.csv").store_id)
    ok, _, _ = oraculo.limpiar(oraculo.leer(oraculo.L / "initial" / "sales" / "sales_initial.csv"), tiendas)
    c = oraculo.clasificar(ok).merge(pd.read_csv(ROOT / "data/landing/initial/products/products.csv")[["sku_id", "perfil"]], on="sku_id")
    acuerdo = (c.clase == c.perfil).mean()
    assert acuerdo > 0.9, acuerdo
