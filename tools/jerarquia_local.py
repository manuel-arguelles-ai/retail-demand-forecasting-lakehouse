"""Prueba local del experimento de reconciliación (6 orígenes del backtest). Uso: python tools/jerarquia_local.py"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))


def main():
    from tslib import experimento_jerarquia as E
    from tslib.panel import cargar_local
    P = cargar_local(RAIZ)
    bt = pd.read_parquet(RAIZ / "cache" / "backtest.parquet")
    orig = sorted(bt.origen.unique())[::4][:6]
    taus = [P.idx(o) for o in orig]
    fer = pd.read_csv(RAIZ / "data/landing/initial/holidays/holidays.csv").rename(columns={"fecha": "ds", "nombre": "holiday"})
    fer["ds"] = pd.to_datetime(fer.ds)
    r = E.evaluar(P, taus, 28, n_jobs=8, global_bt=bt, feriados=fer)
    r.to_parquet(RAIZ / "cache" / "jerarquia.parquet")
    t = r[r.metodo != "coherencia_mint_max_dif"].groupby(["nivel", "metodo", "horizonte"]).mase.mean().unstack("metodo").round(3)
    print(t.to_string())
    print("coherencia MinT (dif máx total vs suma bases):", r[r.metodo == "coherencia_mint_max_dif"].mase.max())


if __name__ == "__main__":
    main()
