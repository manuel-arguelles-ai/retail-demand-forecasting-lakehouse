"""Generador sintético de demanda diaria tienda × producto, con verdad conocida (semilla fija).

Produce, en data/landing/:
  initial/{stores,products,holidays}/*.csv
  initial/sales/sales_initial.csv    1-ene-2023 → 31-oct-2025 (crudo, con suciedad)
  incremental/sales/sales_incremental.csv  1-nov → 31-dic-2025 + datos tardíos + correcciones de fechas ya cargadas
y en qa/verdad.json la verdad de cada fenómeno inyectado (para medir qué detecta cada método).

Fenómenos inyectados: tendencia, estacionalidad semanal y anual, feriados (uno móvil: Semana Santa), promociones con
efecto conocido, cuatro perfiles de demanda (suave, errática, intermitente, a grumos), atípicos, un quiebre estructural
de nivel en la región Sur, huecos por tiendas cerradas, productos nuevos (cold start) y datos que llegan tarde.

Uso:  python data/generar.py
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LANDING = ROOT / "data" / "landing"
SEED = 20251201
INICIO, FIN = date(2023, 1, 1), date(2025, 12, 31)
CORTE_INICIAL = date(2025, 10, 31)       # el lote inicial llega hasta aquí
QUIEBRE = date(2025, 9, 1)               # una competidora abre en la región Sur: el nivel cae
FACTOR_QUIEBRE = 0.70
LIFT_PROMO = 1.6
CATEGORIAS = ["Lácteos", "Panadería", "Bebidas", "Limpieza", "Snacks", "Cuidado personal"]
REGIONES = {"Norte": ["T01", "T02", "T03", "T04"], "Centro": ["T05", "T06", "T07", "T08"], "Sur": ["T09", "T10", "T11", "T12"]}
PERFILES = ["suave"] * 26 + ["erratica"] * 12 + ["intermitente"] * 12 + ["grumos"] * 10  # 60 productos


def pascua(anio: int) -> date:
    """Domingo de Pascua (algoritmo gregoriano anónimo): feriado móvil."""
    a, b, c = anio % 19, anio // 100, anio % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes, dia = divmod(h + l - 7 * m + 114, 31)
    return date(anio, mes, dia + 1)


def feriados() -> pd.DataFrame:
    filas = []
    for a in range(INICIO.year, FIN.year + 1):
        p = pascua(a)
        filas += [(p - timedelta(days=3), "Jueves Santo"), (p - timedelta(days=2), "Viernes Santo"),
                  (date(a, 1, 1), "Año Nuevo"), (date(a, 5, 1), "Día del Trabajo"), (date(a, 7, 28), "Fiestas Patrias"),
                  (date(a, 7, 29), "Fiestas Patrias"), (date(a, 12, 25), "Navidad"), (date(a, 12, 24), "Nochebuena")]
    return pd.DataFrame(filas, columns=["fecha", "nombre"]).sort_values("fecha").reset_index(drop=True)


def maestros(rng: np.random.Generator):
    tiendas = pd.DataFrame([(t, r) for r, ts in REGIONES.items() for t in ts], columns=["store_id", "region"])
    tiendas["escala"] = np.round(rng.uniform(0.7, 1.4, len(tiendas)), 3)
    productos = pd.DataFrame({"sku_id": [f"P{i:03d}" for i in range(1, 61)],
                              "categoria": [CATEGORIAS[i // 10] for i in range(60)]})
    perfil = rng.permutation(PERFILES)
    productos["perfil"] = perfil
    base = {"suave": (6, 18), "erratica": (4, 12), "intermitente": (0.15, 0.6), "grumos": (0.2, 0.8)}
    productos["tasa_base"] = [round(float(rng.uniform(*base[p])), 3) for p in perfil]
    productos["tendencia_anual"] = np.round(rng.uniform(-0.05, 0.15, 60), 3)
    productos["amp_anual"] = np.round(rng.uniform(0.05, 0.35, 60), 3)
    # 8 productos nuevos (cold start): arrancan entre mar-2024 y sep-2025
    nuevos = rng.choice(60, 8, replace=False)
    inicio = {int(i): (date(2024, 3, 1) + timedelta(days=int(d))).isoformat() for i, d in zip(nuevos, rng.integers(0, 570, 8))}
    productos["lanzamiento"] = [inicio.get(i, INICIO.isoformat()) for i in range(60)]
    return tiendas, productos


def generar():
    rng = np.random.default_rng(SEED)
    tiendas, productos = maestros(rng)
    fechas = pd.date_range(INICIO, FIN, freq="D")
    nt = len(fechas)
    t = np.arange(nt) / 365.25
    dow = fechas.dayofweek.to_numpy()
    fer = feriados()
    es_fer = np.asarray(fechas.isin(pd.to_datetime(fer.fecha)))
    fac_semana = {c: np.array([0.85, 0.88, 0.92, 0.97, 1.12, 1.25, 1.00]) * rng.uniform(0.95, 1.05, 7) for c in CATEGORIAS}

    # cierres de tienda (huecos): 4 tiendas, 14-35 días cada una
    cierres = []
    for s in rng.choice(tiendas.store_id.to_numpy(), 4, replace=False):
        ini = fechas[int(rng.integers(60, nt - 80))]
        dur = int(rng.integers(14, 36))
        cierres.append({"store_id": str(s), "desde": ini.date().isoformat(), "hasta": (ini + pd.Timedelta(days=dur - 1)).date().isoformat()})

    bloques, outliers, promos_n = [], [], 0
    for _, tienda in tiendas.iterrows():
        for _, prod in productos.iterrows():
            lanz = pd.Timestamp(prod.lanzamiento)
            mask = fechas >= lanz
            mu = prod.tasa_base * tienda.escala * (1 + prod.tendencia_anual * t) \
                * (1 + prod.amp_anual * np.sin(2 * np.pi * (fechas.dayofyear.to_numpy() - 60) / 365.25)) \
                * fac_semana[prod.categoria][dow] * np.where(es_fer, 1.35, 1.0)
            if tienda.region == "Sur":
                mu = mu * np.where(fechas >= pd.Timestamp(QUIEBRE), FACTOR_QUIEBRE, 1.0)
            # promociones: 3-6 ventanas de 7 días por serie
            promo = np.zeros(nt, dtype=bool)
            for ini in rng.integers(0, nt - 7, int(rng.integers(3, 7))):
                promo[ini:ini + 7] = True
            mu = mu * np.where(promo, LIFT_PROMO, 1.0)
            if prod.perfil == "suave":
                y = rng.poisson(mu)
            elif prod.perfil == "erratica":
                y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))           # sobredispersión fuerte
            elif prod.perfil == "intermitente":
                y = rng.poisson(mu)                                        # tasa baja: muchos ceros, tamaño ~1
            else:  # grumos: casi siempre 0 y, cuando hay venta, un pedido grande
                tam = np.ceil(rng.lognormal(1.4, 1.0, nt))                       # tamaños de pedido muy dispares (CV² alto)
                y = np.where(rng.random(nt) < np.minimum(mu * 0.45, 0.6), tam, 0)
            y = y.astype(float)
            # atípicos puntuales (0,25 %): picos × 5-9, solo donde hay venta o tasa decente
            k = rng.random(nt) < 0.0025
            k &= mask
            for i in np.flatnonzero(k):
                y[i] = max(y[i], 1) * rng.integers(5, 10)
                outliers.append({"store_id": tienda.store_id, "sku_id": prod.sku_id, "fecha": fechas[i].date().isoformat()})
            abierta = np.ones(nt, dtype=bool)
            for c in cierres:
                if c["store_id"] == tienda.store_id:
                    abierta &= ~((fechas >= pd.Timestamp(c["desde"])) & (fechas <= pd.Timestamp(c["hasta"])))
            keep = mask & abierta
            precio = round(float(rng.uniform(2, 15)), 2)
            bloques.append(pd.DataFrame({"sale_date": fechas[keep], "store_id": tienda.store_id, "sku_id": prod.sku_id,
                                         "units": y[keep].astype(int), "price": np.round(precio * np.where(promo[keep], 0.85, 1.0), 2),
                                         "promo_flag": promo[keep].astype(int)}))
            promos_n += int(promo[keep].sum())
    ventas = pd.concat(bloques, ignore_index=True)
    return rng, tiendas, productos, fer, ventas, cierres, outliers


def ensuciar(df: pd.DataFrame, rng: np.random.Generator, tiendas_validas: list[str]) -> tuple[pd.DataFrame, dict]:
    """Convierte el lote limpio en crudo: todo texto, 2 formatos de fecha, duplicados, tienda desconocida, unidades nulas o negativas."""
    df = df.copy()
    n = len(df)
    inyect = {}
    fmt = rng.random(n) < 0.12
    f1 = df.sale_date.dt.strftime("%Y-%m-%d")
    f2 = df.sale_date.dt.strftime("%d/%m/%Y")
    df["sale_date"] = np.where(fmt, f2, f1)
    inyect["fechas_formato_dmy"] = int(fmt.sum())
    df["units"] = df.units.astype(object)
    for nombre, frac, col, valor in [
        ("tienda_desconocida", 0.002, "store_id", lambda: "T99"),
        ("unidades_nulas", 0.003, "units", lambda: None),
        ("unidades_negativas", 0.002, "units", lambda: -int(rng.integers(1, 6))),
    ]:
        idx = rng.choice(n, int(n * frac), replace=False)
        for i in idx:
            df.iat[i, df.columns.get_loc(col)] = valor()
        inyect[nombre] = len(idx)
    dup = df.sample(int(n * 0.004), random_state=SEED)
    inyect["duplicados_exactos"] = len(dup)
    df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df.astype(str).replace({"None": ""}), inyect


def main():
    rng, tiendas, productos, fer, ventas, cierres, outliers = generar()
    corte = pd.Timestamp(CORTE_INICIAL)
    inicial = ventas[ventas.sale_date <= corte].copy()
    inc = ventas[ventas.sale_date > corte].copy()

    # datos tardíos: 1,5 % de las filas del lote inicial no llegaron y aparecen en el incremental;
    # correcciones: 0,5 % de las filas del inicial vuelven con otras unidades (MERGE las actualiza)
    idx = rng.permutation(len(inicial))
    n_tard, n_corr = int(len(inicial) * 0.015), int(len(inicial) * 0.005)
    tardias = inicial.iloc[idx[:n_tard]].copy()
    correc = inicial.iloc[idx[n_tard:n_tard + n_corr]].copy()
    inicial = inicial.drop(inicial.index[idx[:n_tard]])
    correc["units"] = correc.units + rng.integers(1, 4, len(correc))
    # la verdad después de las correcciones: el valor corregido es el vigente
    ventas_final = pd.concat([inicial, tardias, inc]).set_index(["sale_date", "store_id", "sku_id"])
    corr_idx = correc.set_index(["sale_date", "store_id", "sku_id"])
    ventas_final.loc[corr_idx.index, "units"] = corr_idx.units
    ventas_final = ventas_final.reset_index().sort_values(["store_id", "sku_id", "sale_date"])

    for sub in ("initial/sales", "initial/stores", "initial/products", "initial/holidays", "incremental/sales"):
        (LANDING / sub).mkdir(parents=True, exist_ok=True)
    tiendas_validas = tiendas.store_id.tolist()
    raw_i, inj_i = ensuciar(inicial, rng, tiendas_validas)
    raw_n, inj_n = ensuciar(pd.concat([inc, tardias, correc], ignore_index=True), rng, tiendas_validas)
    raw_i.to_csv(LANDING / "initial" / "sales" / "sales_initial.csv", index=False)
    raw_n.to_csv(LANDING / "incremental" / "sales" / "sales_incremental.csv", index=False)
    tiendas.to_csv(LANDING / "initial" / "stores" / "stores.csv", index=False)
    productos.to_csv(LANDING / "initial" / "products" / "products.csv", index=False)
    fer.to_csv(LANDING / "initial" / "holidays" / "holidays.csv", index=False)
    ventas_final.assign(sale_date=ventas_final.sale_date.dt.strftime("%Y-%m-%d")).to_csv(ROOT / "qa" / "ventas_verdad.csv.gz", index=False)

    verdad = {
        "semilla": SEED, "inicio": INICIO.isoformat(), "fin": FIN.isoformat(), "corte_lote_inicial": CORTE_INICIAL.isoformat(),
        "quiebre_estructural": {"fecha": QUIEBRE.isoformat(), "region": "Sur", "factor": FACTOR_QUIEBRE},
        "lift_promocion": LIFT_PROMO, "cierres_tienda": cierres,
        "atipicos": sorted(outliers, key=lambda o: (o["fecha"], o["store_id"], o["sku_id"])),
        "productos_nuevos": {r.sku_id: r.lanzamiento for r in productos.itertuples() if r.lanzamiento != INICIO.isoformat()},
        "perfiles": dict(zip(productos.sku_id, productos.perfil)),
        "tardios": len(tardias), "correcciones": len(correc),
        "suciedad_lote_inicial": inj_i, "suciedad_lote_incremental": inj_n,
        "filas": {"verdad_final": int(len(ventas_final)), "crudas_inicial": int(len(raw_i)), "crudas_incremental": int(len(raw_n))},
    }
    (ROOT / "qa" / "verdad.json").write_text(json.dumps(verdad, indent=2, ensure_ascii=False))
    print(json.dumps(verdad["filas"]), "| atípicos:", len(outliers), "| cierres:", len(cierres))


if __name__ == "__main__":
    main()
