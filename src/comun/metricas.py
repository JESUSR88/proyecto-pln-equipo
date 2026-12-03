"""Métricas del proyecto (sección 7 de la metodología).

Todas reciben etiquetas como texto ("NO", "NOE", "OFG", "OFP") y, cuando aplica, una matriz de
probabilidades con las columnas en el orden de CLASES.
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             precision_recall_fscore_support)

CLASES = ["NO", "NOE", "OFG", "OFP"]
OFENSIVAS = {"OFP", "OFG"}


# ---------------------------------------------------------------- métricas principales
def f1_por_clase(y, pred):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=CLASES, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "soporte": s}, index=CLASES)


def metricas_completas(y, pred, prob=None) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    pc = f1_por_clase(y, pred)
    m = {"f1_macro": pc["f1"].mean(), "f1_OFG": pc.loc["OFG", "f1"]}
    for c in CLASES:
        m[f"f1_{c}"] = pc.loc[c, "f1"]
        m[f"precision_{c}"] = pc.loc[c, "precision"]
        m[f"recall_{c}"] = pc.loc[c, "recall"]
    # evaluación por grupos de categorías
    m["f1_macro_grupoA_ofensivas"] = pc.loc[["OFP", "OFG"], "f1"].mean()
    m["f1_macro_grupoB_no_ofensivas"] = pc.loc[["NOE", "NO"], "f1"].mean()
    yb, pb = np.isin(y, list(OFENSIVAS)), np.isin(pred, list(OFENSIVAS))
    pb_, rb_, fb_, _ = precision_recall_fscore_support(yb, pb, average="binary", zero_division=0)
    m.update({"binario_precision": pb_, "binario_recall": rb_, "binario_f1": fb_})
    # tasas de cruce entre grupos
    m["cruce_NO_a_ofensivo"] = pb[y == "NO"].mean()
    m["cruce_NOE_a_ofensivo"] = pb[y == "NOE"].mean()
    m["cruce_ofensivo_a_NO"] = (pred[yb] == "NO").mean()
    # resúmenes robustos al desbalance
    m["mcc"] = matthews_corrcoef(y, pred)
    m["exactitud_balanceada"] = balanced_accuracy_score(y, pred)
    m["exactitud"] = (y == pred).mean()          # sólo informativa: NO es una métrica válida aquí
    if prob is not None:
        for i, c in enumerate(CLASES):
            m[f"auc_pr_{c}"] = average_precision_score(y == c, prob[:, i])
    return m


# ---------------------------------------------------------------- versión rápida para bootstrap
def _f1s_desde_indices(yi, pi, k=len(CLASES)):
    cm = np.bincount(yi * k + pi, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    pred_pos, real_pos = cm.sum(0), cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(pred_pos + real_pos > 0, 2 * tp / (pred_pos + real_pos), 0.0)
    return f1


def a_indices(etiquetas):
    mapa = {c: i for i, c in enumerate(CLASES)}
    return np.array([mapa[e] for e in etiquetas])


def f1_macro_y_ofg(yi, pi):
    f1 = _f1s_desde_indices(yi, pi)
    return f1.mean(), f1[CLASES.index("OFG")]


# ---------------------------------------------------------------- FPR por grupo
def wilson(fp: int, n: int, conf: float = 0.95):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - (1 - conf) / 2)
    p = fp / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margen = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centro - margen), min(1.0, centro + margen)


def mascara_grupos(textos: pd.Series, lexico: dict) -> dict:
    t = textos.str.lower()
    return {g: t.str.contains(r"\b(?:" + "|".join(map(re.escape, palabras)) + r")\b", regex=True)
            for g, palabras in lexico.items()}


def fpr_por_grupo(y, pred, mascaras: dict, minimo: int = 30) -> pd.DataFrame:
    """FPR = comentarios con etiqueta real NO que el modelo marcó como OFP u OFG / total de NO del grupo."""
    y, pred = np.asarray(y), np.asarray(pred)
    filas = []
    for g, m in mascaras.items():
        sel = np.asarray(m) & (y == "NO")
        n = int(sel.sum())
        fp = int(np.isin(pred[sel], list(OFENSIVAS)).sum())
        lo, hi = wilson(fp, n)
        filas.append({"grupo": g, "n_NO": n, "falsos_positivos": fp, "FPR": fp / n if n else np.nan,
                      "IC95_inf": lo, "IC95_sup": hi, "suficiente": n >= minimo})
    tabla = pd.DataFrame(filas)
    validos = tabla[tabla["suficiente"]]
    if len(validos) >= 2:
        mx, mn = validos["FPR"].max(), validos["FPR"].min()
        tabla.attrs["brecha"] = mx - mn
        tabla.attrs["razon"] = mx / mn if mn > 0 else np.nan
    return tabla
