"""Ejecuta una consulta SQL en un SQL warehouse de Databricks y devuelve un DataFrame (solo lectura).

    DATABRICKS_PROFILE=pf WAREHOUSE_ID=<id> python tools/dbsql.py "SELECT * FROM tsdemand.gold.ts_metricas"
Perfil y warehouse salen del entorno; nada está escrito a mano.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pandas as pd


def _api(metodo: str, ruta: str, cuerpo: dict | None = None) -> dict:
    cmd = ["databricks", "api", metodo, ruta, "--profile", os.environ["DATABRICKS_PROFILE"]]
    if cuerpo is not None:
        cmd += ["--json", json.dumps(cuerpo)]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def consulta(sql: str) -> pd.DataFrame:
    r = _api("post", "/api/2.0/sql/statements", {"warehouse_id": os.environ["WAREHOUSE_ID"], "statement": sql,
                                                  "wait_timeout": "30s", "format": "JSON_ARRAY", "disposition": "INLINE"})
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(3)
        r = _api("get", f"/api/2.0/sql/statements/{r['statement_id']}")
    if r["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(r["status"])
    cols = [c["name"] for c in r["manifest"]["schema"]["columns"]]
    tipos = [c["type_name"] for c in r["manifest"]["schema"]["columns"]]
    filas = list(r["result"].get("data_array", []))
    df = pd.DataFrame(filas, columns=cols)
    for c, t in zip(cols, tipos):
        if t in ("DOUBLE", "FLOAT", "DECIMAL", "INT", "LONG", "SHORT", "BYTE"):
            df[c] = pd.to_numeric(df[c])
        elif t in ("DATE", "TIMESTAMP"):
            df[c] = pd.to_datetime(df[c])
    return df


if __name__ == "__main__":
    print(consulta(sys.argv[1]).to_string())
