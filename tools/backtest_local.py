"""Backtest completo en local (pandas + statsforecast + LightGBM), para validar la lógica antes de gastar cómputo en el clúster.
Uso:  python tools/backtest_local.py [n_origenes]      Guarda cache/backtest.parquet
"""
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))


def main():
    from tslib import backtest as B
    from tslib.panel import cargar_local
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 26
    P = cargar_local(RAIZ)
    ultimo = P.idx("2025-12-31") - 28
    origenes = [ultimo - 7 * k for k in range(n - 1, -1, -1)]
    t = time.time()
    bt = B.correr(P, origenes, H=28, n_jobs=8)
    (RAIZ / "cache").mkdir(exist_ok=True)
    bt.to_parquet(RAIZ / "cache" / "backtest.parquet")
    print("listo", len(bt), "filas", round((time.time() - t) / 60, 1), "min")
    print(B.metricas_por_horizonte(bt).round(3).to_string())


if __name__ == "__main__":
    main()
