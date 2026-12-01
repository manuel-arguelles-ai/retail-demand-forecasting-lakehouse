# Databricks notebook source
# MAGIC %md
# MAGIC ## 01 · Bronze — ingesta cruda con Auto Loader
# MAGIC Lee los CSV del Volume y los guarda como Delta **tal cual llegan** (todo texto: Bronze no interpreta), con metadata de ingesta.
# MAGIC - `source` = `sales` · `stores` · `products` · `holidays`. `load_mode` = `initial` (histórico) o `incremental` (lote nuevo, con datos tardíos y correcciones).
# MAGIC
# MAGIC Auto Loader **recuerda qué archivos ya cargó** (checkpoint): repetirlo no duplica nada. `staging_<source>` guarda «todo lo que Bronze tiene de este modo»; Silver lo procesa con `MERGE`, que es idempotente.

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
dbutils.widgets.dropdown("source", "sales", ["sales", "stores", "products", "holidays"], "Fuente")
dbutils.widgets.dropdown("load_mode", "initial", ["initial", "incremental"], "Modo de carga")
source, load_mode = dbutils.widgets.get("source"), dbutils.widgets.get("load_mode")
from pyspark.sql import functions as F

SCHEMAS = {  # todo STRING: fechas en 2 formatos, centinelas y valores sucios se conservan para auditar
    "sales": "sale_date STRING, store_id STRING, sku_id STRING, units STRING, price STRING, promo_flag STRING",
    "stores": "store_id STRING, region STRING, escala STRING",
    "products": "sku_id STRING, categoria STRING, perfil STRING, tasa_base STRING, tendencia_anual STRING, amp_anual STRING, lanzamiento STRING",
    "holidays": "fecha STRING, nombre STRING",
}
path = f"{landing_root}/{load_mode}/{source}/"
ckpt = f"{landing_root}/_checkpoints/bronze_{load_mode}_{source}"
bronze, staging = f"{catalog}.bronze.{source}", f"{catalog}.bronze.staging_{source}"
print(path, "->", bronze)

# COMMAND ----------
df = (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv").option("header", True)
      .option("rescuedDataColumn", "_rescued_data").schema(SCHEMAS[source]).load(path)
      .withColumn("read_timestamp", F.current_timestamp()).withColumn("load_mode", F.lit(load_mode))
      .select("*", "_metadata.file_name", "_metadata.file_size"))
(df.writeStream.option("checkpointLocation", ckpt).trigger(availableNow=True).toTable(bronze)).awaitTermination()

# COMMAND ----------
spark.sql(f"CREATE OR REPLACE TABLE {staging} AS SELECT * FROM {bronze} WHERE load_mode = '{load_mode}'")
print(f"bronze.{source}: {spark.table(bronze).count()} filas | staging ({load_mode}): {spark.table(staging).count()} filas")
