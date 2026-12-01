# Databricks notebook source
# MAGIC %md
# MAGIC ## 04 · Gold — hecho de demanda diaria con jerarquías y calendario
# MAGIC `gold.fact_demand_daily`: una fila por cada fila de `silver.sales`, enriquecida con región, categoría, día de la semana, feriado y días desde el lanzamiento (para identificar el arranque en frío).
# MAGIC Se reconstruye completo: a ~710 mil filas es inmediato y evita arrastrar un estado intermedio inconsistente tras las correcciones.

# COMMAND ----------
# MAGIC %run ./utilities

# COMMAND ----------
spark.sql(f"""
CREATE OR REPLACE TABLE {catalog}.gold.fact_demand_daily AS
SELECT s.sale_date, s.store_id, s.sku_id, t.region, p.categoria, s.units, s.price, s.promo_flag,
       weekday(s.sale_date) AS dow, h.fecha IS NOT NULL AS es_feriado, datediff(s.sale_date, p.lanzamiento) AS dias_desde_lanzamiento
FROM {catalog}.silver.sales s
JOIN {catalog}.silver.stores t USING (store_id)
JOIN {catalog}.silver.products p USING (sku_id)
LEFT JOIN {catalog}.silver.holidays h ON h.fecha = s.sale_date""")
spark.sql(f"OPTIMIZE {catalog}.gold.fact_demand_daily")
r = spark.sql(f"SELECT count(*) filas, sum(units) unidades, min(sale_date) desde, max(sale_date) hasta, count(DISTINCT store_id, sku_id) series FROM {catalog}.gold.fact_demand_daily").first()
print(r)
