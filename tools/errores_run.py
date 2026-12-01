"""Recorre un run del orquestador (Run Job → job hijo → notebook) y muestra el error de cada tarea hoja que falló. Uso: python tools/errores_run.py <run_id> [perfil]"""
import json
import subprocess
import sys

PERFIL = sys.argv[2] if len(sys.argv) > 2 else "pf"


def cli(*a):
    return json.loads(subprocess.check_output(["databricks", "--profile", PERFIL, *a, "-o", "json"], stderr=subprocess.DEVNULL))


def recorrer(run_id, nivel=0):
    r = cli("jobs", "get-run", str(run_id))
    for t in r.get("tasks", []):
        res = t["state"].get("result_state")
        if res in ("FAILED", "TIMEDOUT", "CANCELED"):
            if "run_job_task" in t:
                hijo = cli("jobs", "get-run-output", str(t["run_id"])).get("run_job_output", {}).get("run_id")
                print("  " * nivel + f"{t['task_key']} → job hijo {hijo}")
                if hijo:
                    recorrer(hijo, nivel + 1)
            else:
                o = cli("jobs", "get-run-output", str(t["run_id"]))
                print("  " * nivel + f"✗ {t['task_key']}: {(o.get('error') or '')[:900]}")


recorrer(sys.argv[1])
