"""Panel denso de series de tiempo: matriz series × días con NaN donde no hay fila (tienda cerrada o producto no lanzado).

Un día sin fila NO es un cero: se conserva como NaN para que los rezagos y promedios no se contaminen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Panel:
    fechas: pd.DatetimeIndex
    series: pd.DataFrame          # una fila por serie: store_id, sku_id, region, categoria, lanzamiento_idx, store_code, cat_code, reg_code
    Y: np.ndarray                 # S × D (NaN = sin dato)
    promo: np.ndarray             # S × D (0/1; conocida a futuro: las promociones se planifican)
    feriado: np.ndarray           # D (bool)
    dow: np.ndarray               # D

    @property
    def n_series(self) -> int:
        return self.Y.shape[0]

    def idx(self, fecha) -> int:
        return int(self.fechas.get_loc(pd.Timestamp(fecha)))


def construir(ventas: pd.DataFrame, tiendas: pd.DataFrame, productos: pd.DataFrame, feriados: pd.Series,
              inicio: str, fin: str) -> Panel:
    fechas = pd.date_range(inicio, fin, freq="D")
    ventas = ventas.copy()
    ventas["sale_date"] = pd.to_datetime(ventas.sale_date)
    claves = ventas[["store_id", "sku_id"]].drop_duplicates().sort_values(["store_id", "sku_id"]).reset_index(drop=True)
    claves = claves.merge(tiendas[["store_id", "region"]], on="store_id").merge(productos[["sku_id", "categoria", "lanzamiento"]], on="sku_id")
    claves["sid"] = np.arange(len(claves))
    v = ventas.merge(claves[["store_id", "sku_id", "sid"]], on=["store_id", "sku_id"])
    di = (v.sale_date - fechas[0]).dt.days.to_numpy()
    Y = np.full((len(claves), len(fechas)), np.nan)
    P = np.zeros_like(Y)
    Y[v.sid.to_numpy(), di] = v.units.to_numpy()
    P[v.sid.to_numpy(), di] = v.promo_flag.to_numpy()
    claves["lanzamiento_idx"] = (pd.to_datetime(claves.lanzamiento) - fechas[0]).dt.days.clip(lower=0).to_numpy()
    for col, cod in (("store_id", "store_code"), ("categoria", "cat_code"), ("region", "reg_code")):
        claves[cod] = claves[col].astype("category").cat.codes
    fer = fechas.isin(pd.to_datetime(feriados))
    return Panel(fechas, claves.drop(columns=["lanzamiento", "sid"]), Y, P, np.asarray(fer), fechas.dayofweek.to_numpy())


def cargar_local(raiz, hasta: str | None = None) -> Panel:
    """Lee la verdad limpia (qa/ventas_verdad.csv.gz) o, si no existe, aplica el oráculo a los CSV crudos. Solo para pruebas locales."""
    from pathlib import Path
    raiz = Path(raiz)
    L = raiz / "data" / "landing"
    tiendas, productos = pd.read_csv(L / "initial/stores/stores.csv"), pd.read_csv(L / "initial/products/products.csv")
    fer = pd.read_csv(L / "initial/holidays/holidays.csv").fecha
    import sys
    sys.path.insert(0, str(raiz / "qa"))
    import oraculo
    ids = set(tiendas.store_id)
    s1, _, _ = oraculo.limpiar(oraculo.leer(L / "initial" / "sales" / "sales_initial.csv"), ids)
    s2, _, _ = oraculo.limpiar(oraculo.leer(L / "incremental" / "sales" / "sales_incremental.csv"), ids)
    silver, _, _ = oraculo.merge(s1, s2)
    return construir(silver, tiendas, productos, fer, "2023-01-01", hasta or "2025-12-31")
