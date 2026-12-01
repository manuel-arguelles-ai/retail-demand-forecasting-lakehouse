"""Los contratos de datos son válidos y los cumple lo que produce el oráculo; un dato corrupto sí los viola."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qa"))
import contratos  # noqa: E402
import oraculo  # noqa: E402

CONTRATOS = {c["table"]: c for c in contratos.cargar()}


def test_hay_un_contrato_por_tabla_clave():
    assert set(CONTRATOS) == {"silver.sales", "silver.stores", "silver.products", "gold.fact_demand_daily"}


def test_la_estructura_de_cada_contrato_es_valida():
    assert [e for c in CONTRATOS.values() for e in contratos.errores_de_estructura(c)] == []


@pytest.fixture(scope="module")
def datos():
    L = oraculo.L
    tiendas = pd.read_csv(L / "initial/stores/stores.csv")
    productos = pd.read_csv(L / "initial/products/products.csv", parse_dates=["lanzamiento"])
    ids = set(tiendas.store_id)
    s1, _, _ = oraculo.limpiar(oraculo.leer(L / "initial" / "sales" / "sales_initial.csv"), ids)
    s2, _, _ = oraculo.limpiar(oraculo.leer(L / "incremental" / "sales" / "sales_incremental.csv"), ids)
    sales, _, _ = oraculo.merge(s1, s2)
    fer = set(pd.to_datetime(pd.read_csv(L / "initial/holidays/holidays.csv").fecha))
    gold = (sales.merge(tiendas[["store_id", "region"]], on="store_id").merge(productos[["sku_id", "categoria", "lanzamiento"]], on="sku_id")
            .assign(dow=lambda d: d.sale_date.dt.dayofweek, es_feriado=lambda d: d.sale_date.isin(fer),
                    dias_desde_lanzamiento=lambda d: (d.sale_date - d.lanzamiento).dt.days))
    return {"silver.sales": sales, "silver.stores": tiendas, "silver.products": productos, "gold.fact_demand_daily": gold}


def test_los_datos_limpios_cumplen_cada_contrato(datos):
    refs = {"silver.stores.store_id": datos["silver.stores"].store_id, "silver.products.sku_id": datos["silver.products"].sku_id}
    for tabla, c in CONTRATOS.items():
        malas = [r for r in contratos.evaluar(c, datos[tabla], refs) if r["violan"]]
        assert malas == [], f"{tabla}: {malas}"


def test_un_dato_malo_si_viola_el_contrato(datos):
    """El evaluador no es un sello de goma: con datos corrompidos tiene que fallar."""
    c = CONTRATOS["silver.sales"]
    refs = {"silver.stores.store_id": datos["silver.stores"].store_id, "silver.products.sku_id": datos["silver.products"].sku_id}
    malo = datos["silver.sales"].head(10).copy()
    malo.loc[malo.index[0], "units"] = -3
    malo.loc[malo.index[1], "promo_flag"] = 2
    malo.loc[malo.index[2], "store_id"] = "T99"
    malo.loc[malo.index[3], "units"] = None
    malo = pd.concat([malo, malo.head(1)])  # llave duplicada
    viol = {r["regla"]: r["violan"] for r in contratos.evaluar(c, malo, refs) if r["violan"]}
    assert {"units:min_0", "promo_flag:valores_permitidos", "units:no_nulo", "llave_primaria_unica"} <= set(viol)
    assert any(k.startswith("store_id:referencia") for k in viol)


def test_el_hecho_gold_detecta_una_venta_anterior_al_lanzamiento(datos):
    malo = datos["gold.fact_demand_daily"].head(5).copy()
    malo.loc[malo.index[0], "dias_desde_lanzamiento"] = -4
    refs = {"silver.stores.store_id": datos["silver.stores"].store_id, "silver.products.sku_id": datos["silver.products"].sku_id}
    viol = {r["regla"] for r in contratos.evaluar(CONTRATOS["gold.fact_demand_daily"], malo, refs) if r["violan"]}
    assert "ninguna_venta_antes_del_lanzamiento" in viol
