"""Carga de `config/parametros.yaml` con sobrescrituras `seccion.clave=valor` (widgets de Databricks, variables del bundle o la línea de comandos)."""
from __future__ import annotations

from pathlib import Path

import yaml


def cargar(raiz: Path | str, sobrescribir: str = "") -> dict:
    cfg = yaml.safe_load((Path(raiz) / "config" / "parametros.yaml").read_text())
    for par in filter(None, (p.strip() for p in sobrescribir.split(";"))):
        clave, valor = par.split("=", 1)
        seccion, nombre = clave.strip().split(".", 1)
        if seccion not in cfg or nombre not in cfg[seccion]:
            raise KeyError(f"parámetro desconocido: {clave}")
        cfg[seccion][nombre] = yaml.safe_load(valor)        # conserva el tipo (número, lista, texto)
    return cfg


def aplicar(cfg: dict) -> dict:
    """Vuelca la configuración en los módulos de `tslib` (hiperparámetros del modelo global, cortes ADI/CV², cuantiles). Devuelve `cfg`."""
    from . import modelos, perfil, probabilistico
    g = cfg["modelo_global"]
    modelos.PARAMS.update(n_estimators=g["n_estimators"], learning_rate=g["learning_rate"], num_leaves=g["num_leaves"],
                          min_child_samples=g["min_child_samples"], random_state=g["semilla"])
    modelos.TWEEDIE_P = g["tweedie_variance_power"]
    perfil.ADI_CORTE, perfil.CV2_CORTE = cfg["perfil"]["adi_corte"], cfg["perfil"]["cv2_corte"]
    probabilistico.TAUS = tuple(cfg["probabilistico"]["cuantiles"])
    return cfg
