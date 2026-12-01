"""Detección de anomalías puntuales (residuos robustos) y de cambios de régimen (razón contra el resto de la cadena + segmentación binaria / CUSUM).

Precisión y recall SÍ aplican aquí (a diferencia del pronóstico puntual): son clasificación de eventos y el generador conoce los eventos inyectados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ───────────────────────── anomalías puntuales ─────────────────────────

def esperado_robusto(Y: np.ndarray, semanas: int = 8):
    """Esperado = mediana del mismo día de la semana en las `semanas` previas (ignora huecos). Escala robusta = 1,4826·MAD de esos mismos valores."""
    S, D = Y.shape
    pila = np.full((semanas, S, D), np.nan)
    for k in range(1, semanas + 1):
        pila[k - 1, :, 7 * k:] = Y[:, :D - 7 * k]
    with np.errstate(all="ignore"):
        med = np.nanmedian(pila, axis=0)
        mad = np.nanmedian(np.abs(pila - med[None]), axis=0)
    return med, 1.4826 * mad


def puntaje_z(Y: np.ndarray, semanas: int = 8, piso: float = 1.0) -> np.ndarray:
    """z robusto = (y - mediana) / max(escala MAD, sqrt(mediana + piso)). El piso de Poisson evita z gigantes en series con MAD = 0 (intermitentes)."""
    med, esc = esperado_robusto(Y, semanas)
    sigma = np.maximum(esc, np.sqrt(np.maximum(med, 0) + piso))
    return (Y - med) / sigma


def detectar(Y: np.ndarray, umbral: float, semanas: int = 8) -> np.ndarray:
    z = puntaje_z(Y, semanas)
    return np.nan_to_num(z, nan=0.0) > umbral        # solo picos al alza: es lo que el negocio llama atípico de venta


def pr_f1(detectado: np.ndarray, verdad: np.ndarray, mascara: np.ndarray | None = None) -> dict:
    d, v = detectado.astype(bool), verdad.astype(bool)
    if mascara is not None:
        d, v = d & mascara, v & mascara
    tp, fp, fn = int((d & v).sum()), int((d & ~v).sum()), int((~d & v).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def elegir_umbral(Y, verdad, mascara_calibracion, candidatos=(3, 4, 5, 6, 8, 10, 12, 15)) -> tuple[float, pd.DataFrame]:
    """Elige el umbral con mejor F1 SOLO en el periodo de calibración (2023-2024); se evalúa después en 2025."""
    z = np.nan_to_num(puntaje_z(Y), nan=0.0)
    filas = [dict(umbral=u, **pr_f1(z > u, verdad, mascara_calibracion)) for u in candidatos]
    t = pd.DataFrame(filas)
    return float(t.loc[t.f1.idxmax(), "umbral"]), t

# ───────────────────────── cambios de régimen ─────────────────────────

def razon_vs_resto(Y: np.ndarray, grupo: np.ndarray, dias_por_bloque: int = 7, completitud_minima: float = 0.95) -> np.ndarray:
    """Ventas semanales del grupo ÷ ventas semanales del resto de la cadena. La estacionalidad y la tendencia comunes se cancelan; un cambio
    propio del grupo (una competidora, una reforma) queda como un salto de nivel.

    Completitud: una semana cuenta si se observó al menos `completitud_minima` de las celdas esperadas (series ACTIVAS × 7 días; un producto aún no
    lanzado no es un hueco). Los huecos dispersos por filas en cuarentena (~1 %) se toleran y se corrigen escalando por la fracción observada;
    un cierre de tienda (semanas con la mayoría de las celdas ausentes) deja la semana en NaN."""
    S, D = Y.shape
    nb = D // dias_por_bloque
    Yb = Y[:, :nb * dias_por_bloque].reshape(S, nb, dias_por_bloque)
    n_obs = (~np.isnan(Yb[grupo])).sum(axis=2)                   # días observados por serie y semana
    activas = n_obs > 0
    esperadas = activas.sum(axis=0) * dias_por_bloque
    frac = np.where(esperadas > 0, n_obs.sum(axis=0) / np.maximum(esperadas, 1), 0.0)
    g = np.nansum(Yb[grupo], axis=(0, 2)) / np.where(frac > 0, frac, 1)
    r = np.nansum(Yb[~grupo], axis=(0, 2))
    return np.where((frac >= completitud_minima) & (r > 0), g / np.where(r > 0, r, 1), np.nan)


def segmentacion_binaria(x: np.ndarray, penalizacion: float, minimo: int = 6, maximo_cortes: int = 3) -> list[int]:
    """Cambios de media por segmentación binaria con costo L2. Devuelve los índices de corte (primer elemento del nuevo segmento).
    `penalizacion` está en unidades de varianza: se acepta un corte si reduce el costo más que penalizacion·σ²."""
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    idx = np.flatnonzero(ok)
    v = x[ok]
    if len(v) < 2 * minimo:
        return []
    sigma2 = max((np.median(np.abs(np.diff(v))) * 1.4826 / np.sqrt(2)) ** 2, 1e-12)   # σ robusto desde las diferencias (insensible a los saltos)
    cortes = []

    def mejor(a, b):
        seg = v[a:b]
        n = len(seg)
        if n < 2 * minimo:
            return None
        cs, cs2 = np.cumsum(seg), np.cumsum(seg ** 2)
        mejor_k, mejor_gan = None, 0.0
        total = cs2[-1] - cs[-1] ** 2 / n
        for k in range(minimo, n - minimo + 1):
            izq = cs2[k - 1] - cs[k - 1] ** 2 / k
            der = (cs2[-1] - cs2[k - 1]) - (cs[-1] - cs[k - 1]) ** 2 / (n - k)
            gan = total - izq - der
            if gan > mejor_gan:
                mejor_k, mejor_gan = k, gan
        return (a + mejor_k, mejor_gan) if mejor_k is not None and mejor_gan > penalizacion * sigma2 else None

    segmentos = [(0, len(v))]
    while segmentos and len(cortes) < maximo_cortes:
        cand = [(s, mejor(*s)) for s in segmentos]
        cand = [(s, c) for s, c in cand if c]
        if not cand:
            break
        s, (k, _) = max(cand, key=lambda t: t[1][1])
        cortes.append(int(idx[k])); segmentos.remove(s); segmentos += [(s[0], k), (k, s[1])]
    return sorted(cortes)


def cusum_en_linea(x: np.ndarray, n_ref: int = 26, k: float = 0.5, h: float = 10.0) -> int | None:
    """CUSUM unilateral hacia abajo y hacia arriba sobre la serie estandarizada con las primeras `n_ref` semanas: índice de la primera alarma
    (o None). Es la versión «en línea»: mide con cuánto retraso se habría enterado un monitor que ve los datos semana a semana."""
    x = np.asarray(x, dtype=float)
    ref = x[:n_ref][~np.isnan(x[:n_ref])]
    mu, sd = ref.mean(), max(ref.std(), 1e-9)
    z = (x - mu) / sd
    sp = sn = 0.0
    for i in range(n_ref, len(z)):
        if np.isnan(z[i]):
            continue
        sp, sn = max(0.0, sp + z[i] - k), max(0.0, sn - z[i] - k)
        if sp > h or sn > h:
            return i
    return None


def elegir_umbral_por_clase(Y, verdad, clases: np.ndarray, mascara_calibracion, candidatos=(3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50)) -> pd.DataFrame:
    """Umbral por clase de demanda (suave / errática / intermitente / a grumos) con mejor F1 en el periodo de calibración.
    La clase se calcula con datos ANTERIORES al periodo de evaluación. Devuelve una fila por clase con el umbral y las métricas de calibración."""
    z = np.nan_to_num(puntaje_z(Y), nan=0.0)
    filas = []
    for c in sorted(set(clases)):
        m = mascara_calibracion & (clases == c)[:, None]
        mejores = [dict(clase=c, umbral=u, **pr_f1(z > u, verdad, m)) for u in candidatos]
        filas.append(max(mejores, key=lambda r: (r["f1"], -r["umbral"])))
    return pd.DataFrame(filas)


def detectar_regimen(Y: np.ndarray, grupos: dict, penalizacion: float, desde: int = 0, umbral_cambio: float = 0.15) -> pd.DataFrame:
    """Cambios de régimen por grupo: segmentación binaria sobre la razón «grupo ÷ resto de la cadena».

    Una caída propia de un grupo encoge el «resto» y hace que los grupos sanos parezcan SUBIR (efecto composicional: aquí +7 a +11 %). Se probó
    excluir de la referencia a los grupos ya detectados y se descartó: los cierres de tienda crean saltos espurios en la referencia y el resultado
    empeoraba. La regla es más simple: solo una CAÍDA relativa de al menos `umbral_cambio` es un cambio de régimen; un alza relativa se informa
    como `alza_relativa` (compensación), no como cambio.
    Devuelve una fila por grupo: semana_corte, cambio_relativo (después ÷ antes − 1) y veredicto."""
    S = Y.shape[0]
    filas = {}
    for k, idx in grupos.items():
        g = np.zeros(S, dtype=bool); g[idx] = True
        x = razon_vs_resto(Y, g)[desde:]
        c = segmentacion_binaria(x, penalizacion, maximo_cortes=1)
        if not c:
            filas[k] = (np.nan, np.nan, "sin_cambio"); continue
        cambio = np.nanmean(x[c[0]:]) / np.nanmean(x[:c[0]]) - 1
        filas[k] = (desde + c[0], cambio, "caida" if cambio <= -umbral_cambio else "alza_relativa" if cambio >= umbral_cambio else "sin_cambio")
    return pd.DataFrame(filas, index=["semana_corte", "cambio_relativo", "veredicto"]).T
