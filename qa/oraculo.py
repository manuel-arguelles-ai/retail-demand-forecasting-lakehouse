"""Oráculo independiente: recalcula las cifras de control SOLO con pandas, leyendo los CSV crudos.

No comparte código con los notebooks. Si ambos coinciden, la lógica de Spark está bien; si difieren, el job de
validación (notebook 98) falla.  Uso:  python qa/oraculo.py > qa/esperado.json

Reglas de limpieza (idénticas a docs/DISENO.md):
  1. Duplicado exacto de fila cruda     -> se elimina (cuenta en `duplicados_exactos`).
  2. store_id fuera del maestro         -> cuarentena `tienda_desconocida`.
  3. fecha ilegible (2 formatos)        -> cuarentena `fecha_invalida`.
  4. unidades nulas                     -> cuarentena `unidades_nulas`.
  5. unidades negativas                 -> cuarentena `unidades_negativas`.
  6. MERGE por (sale_date, store_id, sku_id): misma llave = actualiza si cambió alguna columna.
Clasificación de la demanda (Syntetos-Boylan): ADI = intervalo medio entre ventas > 0; CV² = (desv/media)² de los tamaños
de venta > 0.  Cortes: ADI 1,32 y CV² 0,49  ->  suave / errática / intermitente / a grumos.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "data" / "landing"
ADI_CORTE, CV2_CORTE = 1.32, 0.49
NOMBRE_CLASE = {(False, False): "suave", (False, True): "erratica", (True, False): "intermitente", (True, True): "grumos"}


def leer(ruta: Path) -> pd.DataFrame:
    return pd.read_csv(ruta, dtype=str, keep_default_na=False)


def parse_fecha(s: pd.Series) -> pd.Series:
    a = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    b = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return a.fillna(b)


def limpiar(raw: pd.DataFrame, tiendas: set[str]):
    n0 = len(raw)
    raw = raw.drop_duplicates()
    dup = n0 - len(raw)
    raw = raw.copy()
    raw["fecha"] = parse_fecha(raw.sale_date)
    raw["u"] = pd.to_numeric(raw.units.replace("", np.nan), errors="coerce")
    motivo = pd.Series("", index=raw.index)
    motivo[~raw.store_id.isin(tiendas)] = "tienda_desconocida"
    motivo[(motivo == "") & raw.fecha.isna()] = "fecha_invalida"
    motivo[(motivo == "") & raw.u.isna()] = "unidades_nulas"
    motivo[(motivo == "") & (raw.u < 0)] = "unidades_negativas"
    q = {k: int(v) for k, v in motivo[motivo != ""].value_counts().items()}
    ok = raw[motivo == ""].copy()
    ok = ok.assign(sale_date=ok.fecha, units=ok.u.astype(int), price=ok.price.astype(float), promo_flag=ok.promo_flag.astype(int))
    ok = ok[["sale_date", "store_id", "sku_id", "units", "price", "promo_flag"]]
    return ok.drop_duplicates(["sale_date", "store_id", "sku_id"], keep="last"), q, dup


def merge(silver: pd.DataFrame, lote: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """MERGE por llave; devuelve (silver nuevo, insertadas, actualizadas). Actualiza solo si algo cambió."""
    k = ["sale_date", "store_id", "sku_id"]
    j = lote.merge(silver, on=k, how="left", suffixes=("", "_s"), indicator=True)
    nuevas = j[j._merge == "left_only"]
    ex = j[j._merge == "both"]
    cambia = ex[(ex.units != ex.units_s) | (ex.price != ex.price_s) | (ex.promo_flag != ex.promo_flag_s)]
    base = silver.set_index(k)
    if len(cambia):
        base.loc[cambia.set_index(k).index, ["units", "price", "promo_flag"]] = cambia.set_index(k)[["units", "price", "promo_flag"]].to_numpy()
    out = pd.concat([base.reset_index(), nuevas[silver.columns]], ignore_index=True)
    return out, len(nuevas), len(cambia)


def clasificar(silver: pd.DataFrame) -> pd.DataFrame:
    """ADI, CV² y clase por serie (tienda × producto). Los días sin fila (tienda cerrada, producto no lanzado) no cuentan."""
    filas = []
    for (s, p), g in silver.sort_values("sale_date").groupby(["store_id", "sku_id"]):
        u = g.units.to_numpy()
        nz = u[u > 0]
        if len(nz) < 2:
            filas.append((s, p, np.nan, np.nan, "sin_datos", len(u), float((u == 0).mean()))); continue
        adi = len(u) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        filas.append((s, p, adi, cv2, NOMBRE_CLASE[(adi >= ADI_CORTE, cv2 >= CV2_CORTE)], len(u), float((u == 0).mean())))
    return pd.DataFrame(filas, columns=["store_id", "sku_id", "adi", "cv2", "clase", "n_dias", "prop_ceros"])


def cifras() -> dict:
    tiendas = leer(L / "initial" / "stores" / "stores.csv")
    productos = leer(L / "initial" / "products" / "products.csv")
    ids = set(tiendas.store_id)
    ok_i, q_i, dup_i = limpiar(leer(L / "initial" / "sales" / "sales_initial.csv"), ids)
    ok_n, q_n, dup_n = limpiar(leer(L / "incremental" / "sales" / "sales_incremental.csv"), ids)
    silver_i = ok_i
    silver_f, ins, upd = merge(silver_i, ok_n)
    _, ins2, upd2 = merge(silver_f, ok_n)        # segunda pasada del mismo lote: debe dar 0 y 0
    cls = clasificar(silver_f)
    reg = tiendas.set_index("store_id").region
    cat = productos.set_index("sku_id").categoria
    s = silver_f.assign(region=silver_f.store_id.map(reg), categoria=silver_f.sku_id.map(cat))
    return {
        "lote_inicial": {"filas_crudas": int(len(leer(L / "initial" / "sales" / "sales_initial.csv"))), "duplicados_exactos": dup_i,
                         "cuarentena": q_i, "silver": int(len(silver_i)), "unidades": int(silver_i.units.sum())},
        "lote_incremental": {"filas_crudas": int(len(leer(L / "incremental" / "sales" / "sales_incremental.csv"))), "duplicados_exactos": dup_n,
                             "cuarentena": q_n, "merge_insertadas": int(ins), "merge_actualizadas": int(upd),
                             "segunda_pasada_insertadas": int(ins2), "segunda_pasada_actualizadas": int(upd2)},
        "silver_final": {"filas": int(len(silver_f)), "unidades": int(silver_f.units.sum()), "series": int(len(cls)),
                         "fecha_min": str(silver_f.sale_date.min().date()), "fecha_max": str(silver_f.sale_date.max().date()),
                         "prop_ceros": round(float((silver_f.units == 0).mean()), 6)},
        "unidades_por_region": {k: int(v) for k, v in s.groupby("region").units.sum().items()},
        "unidades_por_categoria": {k: int(v) for k, v in s.groupby("categoria").units.sum().items()},
        "clasificacion_series": {k: int(v) for k, v in cls.clase.value_counts().sort_index().items()},
    }


if __name__ == "__main__":
    print(json.dumps(cifras(), indent=2, ensure_ascii=False, sort_keys=True))
