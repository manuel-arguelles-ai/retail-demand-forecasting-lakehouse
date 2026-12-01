"""Los parámetros están en un solo lugar, se pueden sobrescribir y los notebooks los usan en vez de fijar constantes."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tslib import config  # noqa: E402


def test_sobrescritura_conserva_tipos_y_rechaza_claves_desconocidas():
    c = config.cargar(ROOT, "backtest.n_origenes=8; probabilistico.cuantiles=[0.05, 0.95]")
    assert c["backtest"]["n_origenes"] == 8 and c["probabilistico"]["cuantiles"] == [0.05, 0.95]
    with pytest.raises(KeyError):
        config.cargar(ROOT, "backtest.no_existe=1")


def test_toda_seccion_de_la_configuracion_se_usa_en_algun_notebook():
    texto = "\n".join(p.read_text() for p in (ROOT / "notebooks").glob("*.py"))
    cfg = config.cargar(ROOT)
    sin_uso = [s for s in cfg if not re.search(rf"cfg\[['\"]{s}['\"]\]", texto)]
    assert sin_uso == [], f"secciones de config sin usar en notebooks: {sin_uso}"
