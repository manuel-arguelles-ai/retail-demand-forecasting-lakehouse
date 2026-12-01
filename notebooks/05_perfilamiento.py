# Databricks notebook source
# MAGIC %md
# MAGIC ## 05 · Perfilamiento específico de series de tiempo
# MAGIC Lo que un perfil de columnas no ve: **frecuencia y huecos** (un día sin fila no es un cero), **proporción de ceros**, **clasificación de la demanda** (suave / errática / intermitente / a grumos por ADI y CV², Syntetos-Boylan),
# MAGIC **estacionariedad** (ADF y KPSS, que se leen juntos), **descomposición STL** (tendencia, estacionalidad semanal, resto) y **autocorrelación**.
# MAGIC Resultados en `gold.ts_perfil_series` (una fila por serie) y `gold.ts_perfil_total` (la cadena completa).

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
import numpy as np, pandas as pd
from tslib import perfil
from tslib.panel import construir

fh = spark.table(f"{catalog}.gold.fact_demand_daily").toPandas()
tiendas = spark.table(f"{catalog}.silver.stores").toPandas()
productos = spark.table(f"{catalog}.silver.products").toPandas()
fer = spark.table(f"{catalog}.silver.holidays").toPandas().fecha
P = construir(fh, tiendas, productos, fer, str(fh.sale_date.min())[:10], str(fh.sale_date.max())[:10])
print("panel:", P.Y.shape, "| NaN:", round(float(np.isnan(P.Y).mean()), 4))

# COMMAND ----------
cls = perfil.clasificar_adi_cv2(P.Y)
hue = perfil.huecos(P.Y, P.series.lanzamiento_idx.to_numpy())
ser = pd.concat([P.series[["store_id", "sku_id", "region", "categoria", "lanzamiento_idx"]].reset_index(drop=True), cls, hue], axis=1)
spark.createDataFrame(ser).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_perfil_series")
print(ser.clase.value_counts().to_dict())

# COMMAND ----------
total = np.nansum(P.Y, axis=0)
est = perfil.estacionariedad(total)
dif = perfil.estacionariedad(np.diff(total, n=1))
stl = perfil.descomposicion_stl(total, cfg["perfil"]["periodo_stl"])
f_est, f_tend = perfil.fuerza_estacional_y_tendencia(stl)
a = perfil.acf(total, cfg["perfil"]["nlags_acf"])
fila = dict(adf_p=float(est["adf_p"]), kpss_p=float(est["kpss_p"]), conclusion=str(est["conclusion"]), adf_p_diff1=float(dif["adf_p"]), kpss_p_diff1=float(dif["kpss_p"]),
            fuerza_estacional=float(f_est), fuerza_tendencia=float(f_tend), acf_lag7=float(a[7]), acf_lag14=float(a[14]), acf_lag1=float(a[1]),
            dias=int(len(total)), prop_ceros_panel=float((P.Y == 0).sum() / np.sum(~np.isnan(P.Y))))
spark.createDataFrame([fila]).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_perfil_total")
comp = pd.DataFrame({"fecha": P.fechas, "observado": total, "tendencia": stl.trend.to_numpy(), "estacional": stl.seasonal.to_numpy(), "resto": stl.resid.to_numpy()})
spark.createDataFrame(comp).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.ts_descomposicion_total")
print(fila)
