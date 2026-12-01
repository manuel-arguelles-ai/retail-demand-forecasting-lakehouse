"""El bundle y los notebooks son coherentes sin necesitar un workspace (`bundle validate` exige uno)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
B = yaml.safe_load((ROOT / "databricks.yml").read_text())
JOBS = B["resources"]["jobs"]
PADRE = JOBS["ts_orchestrator"]
HIJOS = {k: v for k, v in JOBS.items() if k != "ts_orchestrator"}


def test_las_rutas_de_notebook_existen():
    for nombre, job in HIJOS.items():
        for t in job["tasks"]:
            assert (ROOT / t["notebook_task"]["notebook_path"]).is_file(), f"{nombre}/{t['task_key']}"


def test_las_dependencias_apuntan_a_tareas_previas():
    for nombre, job in JOBS.items():
        vistas = set()
        for t in job["tasks"]:
            for d in t.get("depends_on", []):
                assert d["task_key"] in vistas, f"{nombre}: {t['task_key']} depende de {d['task_key']}, que aún no existe"
            vistas.add(t["task_key"])


def test_el_padre_solo_llama_a_hijos_existentes_y_usa_todos():
    usados = set()
    for t in PADRE["tasks"]:
        ref = t["run_job_task"]["job_id"]
        assert ref.startswith("${resources.jobs.") and ref.endswith(".id}"), ref
        usados.add(ref[len("${resources.jobs."):-len(".id}")])
    assert usados == set(HIJOS)


def test_la_validacion_final_cierra_el_orquestador_y_la_calidad_precede_a_cada_validacion():
    por = {t["task_key"]: t for t in PADRE["tasks"]}
    assert PADRE["tasks"][-1]["task_key"] == "e10_validacion_final"
    assert {d["task_key"] for d in por["e10_validacion_final"]["depends_on"]} == {"e5_calidad_final", "e8_jerarquia", "e9_regimen_mlops"}
    assert [d["task_key"] for d in por["e3_validacion_inicial"]["depends_on"]] == ["e2_calidad_inicial"]
    fases = [t["run_job_task"]["job_parameters"]["fase"] for t in PADRE["tasks"] if "job_parameters" in t["run_job_task"]]
    assert fases == ["tras_initial", "tras_initial", "tras_incremental", "tras_incremental"]


def test_el_incremental_repite_el_lote_para_probar_la_idempotencia():
    tareas = [t["task_key"] for t in JOBS["ts_ingesta_incremental"]["tasks"]]
    assert tareas.count("t03_ventas") == 1 and "t03_ventas_repeticion" in tareas
    modos = {t["notebook_task"]["base_parameters"]["load_mode"] for t in JOBS["ts_ingesta_incremental"]["tasks"] if t["task_key"].startswith("t03")}
    assert modos == {"incremental"}


def test_todo_valor_configurable_es_una_variable_del_bundle():
    for nombre, job in JOBS.items():
        for p in job.get("parameters", []):
            assert str(p["default"]).startswith("${var.") or p["name"] == "fase", f"{nombre}.{p['name']} tiene un valor fijo"


def test_el_orquestador_avisa_si_falla_sin_publicar_correos_reales():
    assert PADRE["email_notifications"]["on_failure"] == ["${var.alert_email}"]
    assert B["variables"]["alert_email"]["default"].endswith("@example.com")


def test_los_trabajos_que_modelan_declaran_sus_dependencias_fijadas():
    for nombre in ("ts_modelado", "ts_jerarquia", "ts_regimen_mlops", "ts_perfilamiento", "ts_validacion"):
        deps = JOBS[nombre]["environments"][0]["spec"]["dependencies"]
        assert all("==" in d for d in deps), f"{nombre}: dependencias sin versión fijada"
