# Databricks notebook source
# MAGIC %md
# MAGIC ## 00 · Setup — catálogo, esquemas y Volume
# MAGIC Crea (si no existen) el catálogo con sus capas **landing → bronze → silver → gold** más `ml`, y el Volume donde se depositan los CSV. Es idempotente.

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
dbutils.widgets.text("managed_location", "", "abfss:// del catálogo (opcional)")
dbutils.widgets.text("landing_url", "", "abfss:// del landing, volumen externo (opcional)")
managed, landing_url = dbutils.widgets.get("managed_location"), dbutils.widgets.get("landing_url")

spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}" + (f" MANAGED LOCATION '{managed}'" if managed else ""))
for s in ["landing", "bronze", "silver", "gold", "ml"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{s}")
# Con landing_url el Volume es EXTERNO: ADF deposita los archivos directamente en el contenedor.
spark.sql(f"CREATE {'EXTERNAL ' if landing_url else ''}VOLUME IF NOT EXISTS {catalog}.landing.raw" + (f" LOCATION '{landing_url}'" if landing_url else ""))
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.gold.exports")
spark.sql(f"USE CATALOG {catalog}")
display(spark.sql(f"SHOW SCHEMAS IN {catalog}"))
