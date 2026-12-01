# Databricks notebook source
# MAGIC %md
# MAGIC ## 98 · Validación contra el oráculo y contra los umbrales declarados
# MAGIC Compara lo que produjo el pipeline con `qa/esperado.json` (calculado por `qa/oraculo.py` solo con pandas, sin compartir código con estos notebooks) y exige las condiciones de calidad de las series de tiempo (`config/parametros.yaml → validacion`).
# MAGIC **El job falla si alguna comprobación no se cumple.** Fases: `tras_initial` (cifras del lote inicial, constraints de Delta) y `tras_incremental` (todo lo demás).

# COMMAND ----------
# MAGIC %run ./_cfg

# COMMAND ----------
dbutils.widgets.dropdown("fase", "tras_initial", ["tras_initial", "tras_incremental"], "Fase")
fase = dbutils.widgets.get("fase")
import json
import pandas as pd
ESP = json.loads((RAIZ / "qa" / "esperado.json").read_text())
vcfg = cfg["validacion"]
filas = []
def comprobar(nombre, esperado, obtenido, ok=None):
    ok = (esperado == obtenido) if ok is None else ok
    filas.append(dict(fase=fase, comprobacion=nombre, esperado=str(esperado), obtenido=str(obtenido), ok=bool(ok)))
q = lambda sql: spark.sql(sql).first()[0]
T = lambda t: f"{catalog}.{t}"

# COMMAND ----------
if fase == "tras_initial":
    e = ESP["lote_inicial"]
    comprobar("silver.sales filas (lote inicial)", e["silver"], q(f"SELECT count(*) FROM {T('silver.sales')}"))
    comprobar("silver.sales unidades (lote inicial)", e["unidades"], q(f"SELECT sum(units) FROM {T('silver.sales')}"))
    cu = {r.motivo: r.n for r in spark.table(T("silver.sales_quarantine")).filter("load_mode = 'initial'").groupBy("motivo").count().withColumnRenamed("count", "n").collect()}
    for m, n in e["cuarentena"].items():
        comprobar(f"cuarentena inicial · {m}", n, cu.get(m, 0))
    raw = spark.table(T("bronze.staging_sales")).select("sale_date", "store_id", "sku_id", "units", "price", "promo_flag")
    comprobar("duplicados exactos del lote inicial", e["duplicados_exactos"], raw.count() - raw.dropDuplicates().count())
    comprobar("entrada = silver + cuarentena + duplicados", e["filas_crudas"], q(f"SELECT count(*) FROM {T('silver.sales')}") + sum(cu.values()) + e["duplicados_exactos"])
    # el motor rechaza una escritura inválida: un constraint que no se prueba no sirve
    try:
        spark.sql(f"INSERT INTO {T('silver.sales')} VALUES (DATE'2030-01-01', 'T01', 'P001', -5, 3.0, 0)")
        rechazo = "NO rechazó la fila inválida"
    except Exception as ex:
        rechazo = "rechazada por constraint" if "CHECK" in str(ex).upper() or "CONSTRAINT" in str(ex).upper() else f"error distinto: {str(ex)[:80]}"
    comprobar("Delta rechaza unidades negativas por constraint", "rechazada por constraint", rechazo)
    comprobar("la fila inválida no dejó rastro", 0, q(f"SELECT count(*) FROM {T('silver.sales')} WHERE sale_date = DATE'2030-01-01'"))

# COMMAND ----------
if fase == "tras_incremental":
    s, i = ESP["silver_final"], ESP["lote_incremental"]
    comprobar("silver.sales filas (final)", s["filas"], q(f"SELECT count(*) FROM {T('silver.sales')}"))
    comprobar("silver.sales unidades (final)", s["unidades"], q(f"SELECT sum(units) FROM {T('silver.sales')}"))
    comprobar("series", s["series"], q(f"SELECT count(*) FROM (SELECT DISTINCT store_id, sku_id FROM {T('silver.sales')})"))
    comprobar("fecha máxima", s["fecha_max"], str(q(f"SELECT max(sale_date) FROM {T('silver.sales')}")))
    reg = {r.region: int(r.u) for r in spark.table(T("gold.fact_demand_daily")).groupBy("region").sum("units").withColumnRenamed("sum(units)", "u").collect()}
    comprobar("unidades por región", ESP["unidades_por_region"], reg)
    cat = {r.categoria: int(r.u) for r in spark.table(T("gold.fact_demand_daily")).groupBy("categoria").sum("units").withColumnRenamed("sum(units)", "u").collect()}
    comprobar("unidades por categoría", ESP["unidades_por_categoria"], cat)
    ll = spark.table(T("gold.load_log")).filter("tabla = 'silver.sales' AND modo = 'incremental'").orderBy("momento").collect()
    comprobar("MERGE incremental · insertadas (datos tardíos y nuevos)", i["merge_insertadas"], int(ll[0].insertadas))
    comprobar("MERGE incremental · actualizadas (correcciones)", i["merge_actualizadas"], int(ll[0].actualizadas))
    comprobar("2.ª pasada del mismo lote · insertadas", 0, int(ll[-1].insertadas), ok=len(ll) >= 2 and int(ll[-1].insertadas) == 0)
    comprobar("2.ª pasada del mismo lote · actualizadas", 0, int(ll[-1].actualizadas), ok=len(ll) >= 2 and int(ll[-1].actualizadas) == 0)
    cls = {r["clase"]: int(r["n"]) for r in spark.table(T("gold.ts_perfil_series")).groupBy("clase").count().withColumnRenamed("count", "n").collect()}
    comprobar("clasificación ADI/CV² de las series", ESP["clasificacion_series"], cls)
    comprobar("prop. de ceros (silver final)", s["prop_ceros"], round(float(q(f"SELECT avg(CASE WHEN units = 0 THEN CAST(1 AS DOUBLE) ELSE CAST(0 AS DOUBLE) END) FROM {T('silver.sales')}")), 6))

    # ── series de tiempo ──
    for r in spark.table(T("gold.ts_escalera")).filter("a = 'global' AND b = 'ets'").collect():
        comprobar(f"global mejora a ETS · h={r.horizonte} (IC95 de la diferencia de MASE < {vcfg['mejora_minima_global_vs_ets']})", f"< {vcfg['mejora_minima_global_vs_ets']}",
                  f"[{r.ic95_bajo:.3f}, {r.ic95_alto:.3f}]", ok=r.ic95_alto < vcfg["mejora_minima_global_vs_ets"])
    tol, nom = cfg["probabilistico"]["tolerancia_cobertura"], cfg["probabilistico"]["nivel_nominal"]
    for r in spark.table(T("gold.ts_intervalos")).filter("metodo = 'cuantiles_lightgbm'").collect():
        comprobar(f"cobertura de [p10, p90] · h={r.horizonte} (nominal {nom} ± {tol})", nom, round(r.cobertura, 3), ok=abs(r.cobertura - nom) <= tol)
    comprobar("coherencia de MinT (dif. máx. total vs suma de tiendas)", 0.0, float(q(f"SELECT max(mase) FROM {T('gold.ts_jerarquia')} WHERE metodo = 'coherencia_mint_max_dif'")),
              ok=float(q(f"SELECT max(mase) FROM {T('gold.ts_jerarquia')} WHERE metodo = 'coherencia_mint_max_dif'")) < 1e-6)
    f1 = float(q(f"SELECT f1 FROM {T('gold.ts_anomalias')} WHERE clase = 'suave'"))
    comprobar("F1 de anomalías en demanda suave", f">= {vcfg['f1_minimo_anomalias_suave']}", round(f1, 3), ok=f1 >= vcfg["f1_minimo_anomalias_suave"])
    rg = spark.table(T("gold.ts_regimen")).filter("nivel = 'tienda'").first()
    comprobar("cambio de régimen (tienda) · precisión", f">= {vcfg['precision_minima_regimen']}", round(rg.precision, 3), ok=rg.precision >= vcfg["precision_minima_regimen"])
    comprobar("cambio de régimen (tienda) · recall", f">= {vcfg['recall_minimo_regimen']}", round(rg.recall, 3), ok=rg.recall >= vcfg["recall_minimo_regimen"])
    mon = spark.table(T("gold.ts_monitoreo")).filter("reentrenar").groupBy("region").min("dias_desde_quiebre").collect()
    disparos = {r.region: int(r["min(dias_desde_quiebre)"]) for r in mon}
    comprobar("la regla de reentrenamiento se dispara solo en la región afectada", ["Sur"], sorted(disparos), ok=sorted(disparos) == ["Sur"])
    comprobar("…y dentro de los 30 días del quiebre", "<= 30", disparos.get("Sur"), ok=disparos.get("Sur") is not None and disparos["Sur"] <= 30)
    from mlflow import MlflowClient
    import mlflow; mlflow.set_registry_uri("databricks-uc")
    mv = MlflowClient().get_model_version_by_alias(f"{catalog}.ml.demand_global_h28", "champion")
    comprobar("modelo registrado en Unity Catalog con alias champion", "existe", f"versión {mv.version}", ok=True)

# COMMAND ----------
res = pd.DataFrame(filas)
spark.sql(f"""CREATE TABLE IF NOT EXISTS {catalog}.gold.validacion_resultados (fase STRING, comprobacion STRING, esperado STRING, obtenido STRING, ok BOOLEAN)""")
spark.sql(f"DELETE FROM {catalog}.gold.validacion_resultados WHERE fase = '{fase}'")
spark.createDataFrame(res).write.mode("append").saveAsTable(f"{catalog}.gold.validacion_resultados")
display(res)
mal = res[~res.ok]
salida = dict(fase=fase, comprobaciones=len(res), ok=int(res.ok.sum()), fallan=len(mal))
print(salida)
if len(mal):
    raise AssertionError(f"{len(mal)} comprobaciones fallan: " + "; ".join(f"{r.comprobacion} (esperado {r.esperado}, obtenido {r.obtenido})" for r in mal.itertuples()))
dbutils.notebook.exit(json.dumps(salida))
