"""Gráficos del README a partir de la evidencia de la corrida oficial (qa/evidencia/*.csv) y del panel de datos.

    python tools/graficos.py        Escribe docs/img/*.png

Paleta categórica fija (mismo orden en todos los gráficos); una sola escala por gráfico; el color nunca es el único canal (hay etiquetas directas).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
EV, IMG = RAIZ / "qa" / "evidencia", RAIZ / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)

AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
TXT, TXT2, GRIS, ROJO = "#191919", "#666666", "#e3e3e3", "#ec4647"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIS,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 160, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlecolor": TXT, "axes.titlelocation": "left"})
QUIEBRE = pd.Timestamp("2025-09-01")
from matplotlib.ticker import FuncFormatter

COMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def coma(v, n=3):
    """Número con coma decimal."""
    return f"{v:.{n}f}".replace(".", ",")


def guardar(fig, nombre):
    fig.savefig(IMG / nombre, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("ok", nombre)


def quitar_tz(s):
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


def descomposicion():
    d = pd.read_csv(EV / "ts_descomposicion_total.csv")
    d["fecha"] = quitar_tz(d.fecha)
    d = d.sort_values("fecha")
    fig, ax = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3, 1, 1]})
    for a, (col, tit, c) in zip(ax, [("observado", "Unidades diarias de toda la cadena", AZUL), ("tendencia", "Tendencia (STL)", NARANJA),
                                      ("estacional", "Estacionalidad semanal (STL, periodo 7)", AQUA), ("resto", "Resto", TXT2)]):
        a.plot(d.fecha, d[col], color=c, lw=1 if col != "tendencia" else 1.8)
        a.set_title(tit, loc="left")
    ax[0].axvline(QUIEBRE, color=ROJO, lw=1, ls="--")
    ax[0].text(QUIEBRE, ax[0].get_ylim()[1], " quiebre en el Sur (1-sep-2025)", color=ROJO, va="top", fontsize=8.5)
    fig.tight_layout()
    guardar(fig, "ts-descomposicion.png")


def escalera():
    m = pd.read_csv(EV / "ts_metricas.csv")
    orden = ["ingenuo", "ingenuo_estacional", "ets", "tsb", "global"]
    nombres = {"ingenuo": "Ingenuo", "ingenuo_estacional": "Ingenuo estacional", "ets": "ETS", "tsb": "TSB", "global": "LightGBM global"}
    cols = {"ingenuo": "#9c9c9c", "ingenuo_estacional": "#c4c4c4", "ets": NARANJA, "tsb": AMARILLO, "global": AZUL}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for a, h in zip(ax, (1, 7, 28)):
        g = m[m.horizonte == h].set_index("modelo").loc[orden]
        y = np.arange(len(orden))[::-1]
        a.barh(y, g.mase, color=[cols[o] for o in orden], height=0.62)
        a.errorbar(g.mase, y, xerr=[g.mase - g.mase_ic95_bajo, g.mase_ic95_alto - g.mase], fmt="none", ecolor=TXT, lw=1, capsize=3)
        for yy, v, hi in zip(y, g.mase, g.mase_ic95_alto):
            a.text(hi + 0.02, yy, coma(v), va="center", fontsize=8.5, color=TXT)
        a.xaxis.set_major_formatter(COMA)
        a.set_yticks(y)
        a.set_yticklabels([nombres[o] for o in orden])
        a.set_xlim(0, 1.25)
        a.set_title(f"Horizonte h = {h}", loc="left")
        a.axvline(1, color=TXT2, lw=0.8, ls=":")
        a.grid(axis="y", visible=False)
        a.set_xlabel("MASE (menor es mejor)")
    fig.suptitle("Escalera de modelos: MASE con IC95 (bootstrap por semanas) · 26 orígenes · 720 series", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    guardar(fig, "ts-escalera.png")


def pronostico():
    sid = int(open(RAIZ / "cache" / "sid.txt").read())
    from tslib.panel import cargar_local
    P = cargar_local(RAIZ)
    f = pd.read_csv(EV / "ejemplo_pronostico.csv")
    f["origen"] = quitar_tz(f.origen)
    ultimo = f.origen.max()
    g = f[f.origen == ultimo].copy()
    g["fecha"] = [P.fechas[int(d)] for d in g.d]
    hist = pd.Series(P.Y[sid], index=P.fechas)
    s = P.series.iloc[sid]
    fig, ax = plt.subplots(figsize=(10, 4))
    h = hist[ultimo - pd.Timedelta(days=84):ultimo]
    ax.plot(h.index, h.values, color=TXT2, lw=1, label="historia")
    ax.fill_between(g.fecha, g.q10, g.q90, color=AZUL, alpha=0.18, lw=0, label="intervalo p10–p90 (cuantiles LightGBM)")
    ax.fill_between(g.fecha, g.c10, g.c90, facecolor="none", edgecolor=NARANJA, lw=0.9, ls="--", label="intervalo p10–p90 (conformal)")
    ax.plot(g.fecha, g.q50, color=AZUL, lw=1.6, label="mediana")
    ax.plot(g.fecha, g.y, color=TXT, lw=1, marker="o", ms=3, label="real (no visto)")
    ax.axvline(ultimo, color=TXT2, lw=0.8, ls=":")
    ax.set_ylabel("unidades por día")
    ax.set_title(f"Pronóstico a 28 días con incertidumbre · {s.store_id} × {s.sku_id} ({s.categoria}) · origen {ultimo.date()}")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    guardar(fig, "ts-pronostico-intervalos.png")


def cobertura():
    c = pd.read_csv(EV / "ts_intervalos.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ancho = 0.35
    x = np.arange(3)
    for i, (met, nom, col) in enumerate([("cuantiles_lightgbm", "Cuantiles LightGBM", AZUL), ("conformal", "Conformal", NARANJA)]):
        g = c[c.metodo == met].sort_values("horizonte")
        b = ax.bar(x + (i - 0.5) * ancho, g.cobertura, width=ancho - 0.04, color=col, label=nom)
        for xx, v in zip(x + (i - 0.5) * ancho, g.cobertura):
            ax.text(xx, v + 0.004, coma(v), ha="center", fontsize=8.5)
    ax.axhline(0.8, color=TXT, lw=1, ls="--")
    ax.text(2.55, 0.802, "nominal 0,80", ha="right", va="bottom", fontsize=8.5)
    ax.axhspan(0.75, 0.85, color=GRIS, alpha=0.5, lw=0, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(["h = 1", "h = 7", "h = 28"])
    ax.set_ylim(0.7, 0.9)
    ax.yaxis.set_major_formatter(COMA)
    ax.set_ylabel("cobertura empírica de [p10, p90]")
    ax.set_title("Cobertura de los intervalos (banda gris = tolerancia ±0,05)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    guardar(fig, "ts-cobertura.png")


def jerarquia():
    j = pd.read_csv(EV / "ts_jerarquia.csv")
    j = j[j.metodo.isin(["base_ets", "bottom_up", "top_down", "mint_shrink", "global_bottom_up"])]
    t = j.groupby(["nivel", "metodo"]).mase.mean().unstack()
    niveles = ["total", "region", "categoria", "tienda", "producto", "region_categoria", "region_producto", "tienda_categoria", "base"]
    t = t.loc[niveles]
    cfg = [("base_ets", "ETS sin reconciliar", NARANJA), ("bottom_up", "Bottom-up (ETS)", AMARILLO), ("top_down", "Top-down (ETS)", MAGENTA),
           ("mint_shrink", "MinT-shrink (ETS)", VERDE), ("global_bottom_up", "Bottom-up del LightGBM global", AZUL)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(niveles))[::-1]
    for key, nom, col in cfg:
        ax.scatter(t[key], y, s=46, color=col, label=nom, zorder=3, edgecolor="white", linewidth=1)
    for yy, n in zip(y, niveles):
        ax.hlines(yy, t.loc[n].min(), t.loc[n].max(), color=GRIS, lw=2, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("_", " × ") for n in niveles])
    ax.xaxis.set_major_formatter(COMA)
    ax.set_xlabel("MASE medio (menor es mejor)")
    ax.set_title("Reconciliación jerárquica por nivel: 1.072 series, 6 orígenes, horizontes 7 y 28")
    ax.axvline(1, color=TXT2, lw=0.8, ls=":")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    guardar(fig, "ts-jerarquia.png")


def regimen():
    from tslib.panel import cargar_local
    P = cargar_local(RAIZ)
    reg = P.series.region.to_numpy()
    sem = pd.Series(P.fechas).dt.to_period("W").astype(str)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for r, c in (("Norte", AZUL), ("Centro", AQUA), ("Sur", NARANJA)):
        v = np.nansum(P.Y[reg == r], axis=0)
        s = pd.Series(v, index=P.fechas).resample("W").sum()
        s = s.iloc[1:-1]
        ax[0].plot(s.index, s.values / s.values[:30].mean() * 100, color=c, lw=1.5)
        ax[0].text(s.index[-1], s.values[-1] / s.values[:30].mean() * 100, f" {r}", color=c, va="center", fontsize=9)
    ax[0].axvline(QUIEBRE, color=ROJO, lw=1, ls="--")
    ax[0].text(QUIEBRE - pd.Timedelta(days=8), ax[0].get_ylim()[0] + 1, "quiebre inyectado: 1-sep-2025 (Sur × 0,70) ", color=ROJO, fontsize=8.5, va="bottom", ha="right")
    ax[0].set_ylabel("índice (primeras 30 semanas = 100)")
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].set_title("Unidades semanales por región")
    a = pd.read_csv(EV / "ts_anomalias.csv")
    a = a[a.clase.isin(["suave", "intermitente", "erratica", "grumos"])].set_index("clase").loc[["suave", "intermitente", "erratica", "grumos"]]
    y = np.arange(4)[::-1]
    ax[1].barh(y + 0.18, a.precision, height=0.34, color=AZUL, label="precisión")
    ax[1].barh(y - 0.18, a.recall, height=0.34, color=NARANJA, label="recall")
    for yy, p, r in zip(y, a.precision, a.recall):
        ax[1].text(p + 0.01, yy + 0.18, coma(p, 2), va="center", fontsize=8.5)
        ax[1].text(r + 0.01, yy - 0.18, coma(r, 2), va="center", fontsize=8.5)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(["suave", "intermitente", "errática", "a grumos"])
    ax[1].set_xlim(0, 1.15)
    ax[1].set_title("Anomalías inyectadas: precisión y recall (2025)")
    ax[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    guardar(fig, "ts-regimen-anomalias.png")


def monitoreo():
    m = pd.read_csv(EV / "ts_monitoreo.csv")
    m["origen"] = quitar_tz(m.origen)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, (reg, tit) in zip(ax, (("Sur", "Sur (región con el quiebre)"), ("Norte", "Norte (control)"))):
        g = m[m.region == reg].sort_values("origen")
        a.plot(g.origen, g.mase, color=AZUL, lw=1.6, marker="o", ms=3.5, label="modelo congelado en la validación")
        a.plot(g.origen, g.mase_reentrenado, color=NARANJA, lw=1.6, marker="o", ms=3.5, label="modelo reentrenado en cada origen")
        a.axvline(QUIEBRE, color=ROJO, lw=1, ls="--")
        a.set_title(tit)
        a.set_ylabel("MASE a 28 días")
        a.tick_params(axis="x", rotation=30)
        if reg == "Sur":
            r = g[g.reentrenar == True]
            if len(r):
                a.axvspan(r.origen.min(), g.origen.max(), color=ROJO, alpha=0.07, lw=0)
                a.text(r.origen.min(), a.get_ylim()[1], " regla de reentrenamiento activa", color=ROJO, fontsize=8.5, va="top")
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1, 0.93))
    for a in ax:
        a.yaxis.set_major_formatter(COMA)
    fig.tight_layout()
    guardar(fig, "ts-monitoreo.png")


def variables():
    j = json.load(open(EV / "aporte_variables.json"))
    ab = pd.DataFrame(j["ablacion"])
    t = ab.pivot(index="grupo", columns="horizonte", values="d_mase")[["h1", "h7", "h28"]]
    ee = ab.pivot(index="grupo", columns="horizonte", values="ee_mase")[["h1", "h7", "h28"]]
    t = t.loc[t.mean(axis=1).sort_values().index]
    ee = ee.loc[t.index]
    gan = pd.Series(j["ganancia_pct"]).head(10)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(t))
    for desp, col, colr, nom in ((0.27, "h1", AQUA, "h = 1"), (0, "h7", AZUL, "h = 7"), (-0.27, "h28", NARANJA, "h = 28")):
        ax[0].barh(y + desp, t[col], height=0.26, color=colr, label=nom, xerr=1.96 * ee[col], error_kw=dict(ecolor=TXT, lw=0.8, capsize=2))
    ax[0].xaxis.set_major_formatter(COMA)
    ax[0].axvline(0, color=TXT, lw=0.8)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(t.index)
    ax[0].set_xlabel("empeoramiento del MASE al quitar el grupo (> 0 = el grupo ayuda); barras = IC95 entre orígenes")
    ax[0].set_title("Ablación: reentrenar sin cada grupo de variables")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[0].grid(axis="y", visible=False)
    ax[1].barh(np.arange(len(gan)), gan.values, color=AZUL, height=0.62)
    for i, v in enumerate(gan.values):
        ax[1].text(v + 0.8, i, f"{coma(v, 1)} %", va="center", fontsize=8.5)
    ax[1].set_yticks(np.arange(len(gan)))
    ax[1].set_yticklabels(gan.index)
    ax[1].set_xlim(0, gan.max() * 1.18)
    ax[1].set_xlabel("% de la ganancia total de los árboles")
    ax[1].set_title("Importancia por ganancia (10 primeras)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    guardar(fig, "ts-aporte-variables.png")


if __name__ == "__main__":
    for f in (descomposicion, escalera, pronostico, cobertura, jerarquia, regimen, monitoreo, variables):
        f()
