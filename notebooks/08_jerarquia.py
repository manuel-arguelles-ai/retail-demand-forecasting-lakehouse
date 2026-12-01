# Databricks notebook source
# MAGIC %md
# MAGIC ## 08 · Reconciliación jerárquica (1.072 nodos) y Prophet en niveles agregados
# MAGIC Jerarquía agrupada: total · región · tienda · categoría · producto · región×categoría · tienda×categoría · región×producto · tienda×producto.
# MAGIC Pronóstico base = ETS independiente en cada nodo (incoherente: la suma de las tiendas no es el total). Se comparan **bottom-up**, **top-down** (proporciones de 28 días), **MinT-shrink** y la **suma de las bases del modelo global**.
# MAGIC Tras reconciliar se recortan las bases a ≥ 0 y los agregados se recalculan como suma: la coherencia es exacta. **Prophet** se evalúa solo en total, región y categoría (donde la demanda es suave).
# MAGIC Los cierres de tienda cuentan como demanda 0. Se evalúa en `jerarquia.origenes_evaluados` orígenes repartidos del backtest.

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import os, numpy as np, pandas as pd
from tslib import experimento_jerarquia as E
from tslib.panel import construir

fh = spark.table(f"{catalog}.gold.fact_demand_daily").toPandas()
fer = spark.table(f"{catalog}.silver.holidays").toPandas()
P = construir(fh, spark.table(f"{catalog}.silver.stores").toPandas(), spark.table(f"{catalog}.silver.products").toPandas(), fer.fecha,
              str(fh.sale_date.min())[:10], cfg["backtest"]["fin_datos"])
bt = spark.table(f"{catalog}.gold.forecast_backtest").toPandas()
orig = sorted(bt.origen.unique())
paso = max(1, len(orig) // cfg["jerarquia"]["origenes_evaluados"])
taus = [P.idx(o) for o in orig[::paso][:cfg["jerarquia"]["origenes_evaluados"]]]
feriados = fer.rename(columns={"fecha": "ds", "nombre": "holiday"}).assign(ds=lambda d: pd.to_datetime(d.ds))
r = E.evaluar(P, taus, cfg["backtest"]["horizonte"], n_jobs=os.cpu_count() or 1, residuos_dias=cfg["jerarquia"]["residuos_dias"],
              global_bt=bt, feriados=feriados, niveles_prophet=tuple(cfg["prophet"]["niveles"]))
spark.createDataFrame(r.assign(origen=r.origen.astype("datetime64[ns]"))).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_jerarquia")
resumen = r[r.metodo != "coherencia_mint_max_dif"].groupby(["nivel", "metodo", "horizonte"]).mase.mean().unstack("metodo").round(3)
display(resumen.reset_index())
print("coherencia MinT (dif. máx. entre el total y la suma de las bases):", float(r[r.metodo == "coherencia_mint_max_dif"].mase.max()))
