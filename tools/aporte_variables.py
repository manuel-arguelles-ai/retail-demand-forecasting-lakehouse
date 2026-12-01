"""Aporte de cada variable al modelo global (LightGBM): importancia por ganancia, contribución SHAP y ablación por grupo.

La importancia dice qué usa el modelo; la ablación dice cuánto se pierde SIN ese grupo (se reentrena sin él y se mide en los mismos orígenes).
Son dos preguntas distintas: una variable puede tener mucha ganancia y aportar poco si otra la sustituye.
Uso:  python tools/aporte_variables.py [n_origenes]   (por defecto 4; 13 para el README)   Escribe qa/evidencia/aporte_variables.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

GRUPOS = {
    "nivel reciente": ["m7", "m28", "m91", "ultima", "tendencia"],
    "intermitencia y variabilidad": ["sd28", "z28", "recencia"],
    "estacionalidad semanal": ["mismo_dow", "dow"],
    "estacionalidad anual": ["anual", "doy_sin", "doy_cos"],
    "feriados": ["feriado"],
    "promociones": ["promo", "promo28"],
    "identidad (tienda, categoría, región)": ["store", "cat", "reg"],
    "ciclo de vida del producto": ["edad"],
}


def main():
    from tslib import metrics as mt
    from tslib import modelos as M
    from tslib.panel import cargar_local
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    P = cargar_local(RAIZ)
    ultimo = P.idx("2025-12-31") - 28
    todos = [ultimo - 7 * k for k in range(25, -1, -1)]
    origenes = [todos[i] for i in np.linspace(0, 25, n).round().astype(int)]
    A = M.Acumulados(P)
    imp_gan, imp_shap, filas = [], [], []
    t0 = time.time()
    for tau in origenes:
        train = M.conjunto_entrenamiento(P, A, tau)
        te = M.caracteristicas(P, A, tau, list(range(1, 29)))
        te = te[te.y.notna()].copy()
        esc = np.array([mt.escala_mase(P.Y[s, :tau + 1], 7) for s in range(P.n_series)])[te.sid.to_numpy()]
        completo = M.entrenar_global(train)
        imp_gan.append(pd.Series(completo.booster_.feature_importance("gain"), index=M.FEATURES))
        muestra = te.sample(min(20000, len(te)), random_state=0)
        contrib = completo.booster_.predict(muestra[M.FEATURES], pred_contrib=True)[:, :-1]
        imp_shap.append(pd.Series(np.abs(contrib).mean(axis=0), index=M.FEATURES))

        def medir(modelo, cols):
            p = np.clip(modelo.predict(te[cols]), 0, None)
            return {f"h{h}": dict(mase=float(mt.mase(g.y, g.p, g.escala)), wape=float(mt.wape(g.y, g.p)))
                    for h in (1, 7, 28) for g in [te.assign(p=p, escala=esc)[te.h <= h]]}

        base = medir(completo, M.FEATURES)
        for nombre, quitar in GRUPOS.items():
            cols = [c for c in M.FEATURES if c not in quitar]
            cat = [c for c in ("store", "cat", "reg") if c in cols]
            import lightgbm as lgb
            p = dict(M.PARAMS, objective="tweedie", tweedie_variance_power=M.TWEEDIE_P)
            m = lgb.LGBMRegressor(**p).fit(train[cols], train.y, categorical_feature=cat)
            r = medir(m, cols)
            for h in ("h1", "h7", "h28"):
                filas.append(dict(origen=str(P.fechas[tau].date()), grupo=nombre, horizonte=h,
                                  d_mase=r[h]["mase"] - base[h]["mase"], d_wape=r[h]["wape"] - base[h]["wape"]))
        print(f"origen {P.fechas[tau].date()} listo ({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(filas)
    ab = df.groupby(["grupo", "horizonte"]).agg(d_mase=("d_mase", "mean"), ee_mase=("d_mase", "sem"), d_wape=("d_wape", "mean")).reset_index()
    g = pd.concat(imp_gan, axis=1).mean(axis=1)
    s = pd.concat(imp_shap, axis=1).mean(axis=1)
    out = dict(origenes=[str(P.fechas[t].date()) for t in origenes],
               ganancia_pct=(100 * g / g.sum()).round(2).sort_values(ascending=False).to_dict(),
               shap_medio_abs=s.round(4).sort_values(ascending=False).to_dict(),
               ablacion=ab.round(4).to_dict(orient="records"), grupos=GRUPOS)
    ruta = RAIZ / "qa" / "evidencia"
    ruta.mkdir(parents=True, exist_ok=True)
    (ruta / "aporte_variables.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(ab.pivot(index="grupo", columns="horizonte", values="d_mase").round(4).to_string())
    print((100 * g / g.sum()).round(1).sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
