"""Etapas 6 y 7: evaluación en el examen final y pruebas estadísticas.

Uso:  python src/4_evaluacion/paso5_evaluacion.py

Lee las predicciones de results/predicciones/examen/ (las que existan: M1, M2, M1_exigencia, M3, M4...)
y genera en results/4_examen/:
  metricas.csv              todas las métricas de cada sistema (+ IC 95 % por bootstrap)
  por_clase.csv             precisión, recall y F1 por clase
  corridas_robertuito.csv   media ± desviación de las 5 corridas de M3/M4
  comparaciones.csv         ΔF1 con bootstrap pareado, McNemar y corrección de Holm
  interaccion.csv           (M2 − M1) − (M4 − M3)
  robustez.csv              control: examen con la proporción de la práctica y sin casi duplicados
  fpr_grupos.csv            FPR por grupo social y por género del influencer
  tabla_principal.md        tabla resumen para el artículo
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from metricas import (CLASES, a_indices, f1_macro_y_ofg, f1_por_clase, fpr_por_grupo,  # noqa: E402
                      mascara_grupos, metricas_completas)
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

CFG = cargar_config()
RES = carpeta("examen")
PRED = carpeta("pred_examen")
B = CFG["evaluacion"]["bootstrap_n"]
ALFA_IC = 1 - CFG["evaluacion"]["confianza"]
ORDEN = ["M1", "M2", "M1_exigencia", "M3", "M4", "M3_exigencia", "M1_smote", "M1_sobremuestreo", "M1_submuestreo"]
COMPARACIONES = [("M2", "M1", "efecto del peso extra · modelo sencillo"),
                 ("M4", "M3", "efecto del peso extra · RoBERTuito"),
                 ("M3", "M1", "efecto de la arquitectura · sin peso"),
                 ("M4", "M2", "efecto de la arquitectura · con peso"),
                 ("M2", "M1_exigencia", "peso extra vs. bajar la exigencia · sencillo"),
                 ("M4", "M3_exigencia", "peso extra vs. bajar la exigencia · RoBERTuito")]
PRINCIPALES = 4   # Holm se aplica a las 4 primeras comparaciones (diseño 2 x 2)


def cargar_sistemas():
    sistemas = {}
    for nombre in ORDEN:
        f = PRED / f"{nombre}.csv"
        if f.exists():
            sistemas[nombre] = pd.read_csv(f)
    return sistemas


def remuestreos(n, semilla):
    rng = np.random.default_rng(semilla)
    return rng.integers(0, n, size=(B, n))


def ic_bootstrap(yi, pi, idx):
    v = np.array([f1_macro_y_ofg(yi[i], pi[i]) for i in idx])
    lo, hi = np.quantile(v, [ALFA_IC / 2, 1 - ALFA_IC / 2], axis=0)
    return {"f1_macro_IC_inf": lo[0], "f1_macro_IC_sup": hi[0], "f1_OFG_IC_inf": lo[1], "f1_OFG_IC_sup": hi[1]}


def holm(pvals):
    p = np.asarray(pvals, float)
    orden = np.argsort(p)
    ajust = np.empty_like(p)
    acum = 0.0
    for k, i in enumerate(orden):
        acum = max(acum, min(1.0, (len(p) - k) * p[i]))
        ajust[i] = acum
    return ajust


def comparar(yi, pa, pb, idx):
    """ΔF1 = F1(sistema A) − F1(sistema B) con bootstrap pareado (mismos comentarios remuestreados)."""
    d = np.array([np.subtract(f1_macro_y_ofg(yi[i], pa[i]), f1_macro_y_ofg(yi[i], pb[i])) for i in idx])
    obs = np.subtract(f1_macro_y_ofg(yi, pa), f1_macro_y_ofg(yi, pb))
    res = {}
    for j, nom in enumerate(["f1_macro", "f1_OFG"]):
        lo, hi = np.quantile(d[:, j], [ALFA_IC / 2, 1 - ALFA_IC / 2])
        p = min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()))
        res.update({f"delta_{nom}": obs[j], f"delta_{nom}_IC_inf": lo, f"delta_{nom}_IC_sup": hi, f"p_{nom}": p})
    a_ok, b_ok = pa == yi, pb == yi
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    res.update({"mcnemar_A_acierta_B_falla": n01, "mcnemar_B_acierta_A_falla": n10,
                "p_mcnemar": binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0})
    return res


def subconjunto_proporcion_practica(examen_y, practica_y, semilla):
    """Índices del examen remuestreado (sin reemplazo) para tener la misma proporción de clases que la práctica."""
    prop = pd.Series(practica_y).value_counts(normalize=True)
    disp = pd.Series(examen_y).value_counts()
    n = int(min(disp[c] / prop[c] for c in prop.index))
    rng = np.random.default_rng(semilla)
    idx = []
    for c in prop.index:
        pos = np.where(np.asarray(examen_y) == c)[0]
        idx.extend(rng.choice(pos, size=int(round(n * prop[c])), replace=False))
    return np.sort(np.array(idx))


def main():
    datos = pd.read_csv(ruta(CFG["rutas"]["procesados"], "offendes_particionado.csv"))
    examen = datos[datos.conjunto == "examen"].reset_index(drop=True)
    practica = datos[datos.conjunto == "practica"]
    sistemas = cargar_sistemas()
    if not sistemas:
        sys.exit("No hay predicciones del examen. Corre antes paso3_modelo_sencillo.py (y paso4_robertuito.py).")
    for nombre, df in sistemas.items():
        assert (df["comment_id"].values == examen["comment_id"].values).all(), f"orden distinto en {nombre}"
    y = examen["label"].values
    yi = a_indices(y)
    idx = remuestreos(len(y), CFG["semilla"])
    prob_cols = [f"prob_{c}" for c in CLASES]
    print(f"Sistemas encontrados: {list(sistemas)}  ·  bootstrap con {B:,} remuestreos")

    # ---- métricas por sistema ----
    filas, por_clase = [], []
    for nombre, df in sistemas.items():
        m = metricas_completas(y, df["pred"].values, df[prob_cols].values)
        filas.append({"sistema": nombre, **m, **ic_bootstrap(yi, a_indices(df["pred"]), idx)})
        pc = f1_por_clase(y, df["pred"].values)
        pc.insert(0, "sistema", nombre)
        por_clase.append(pc.reset_index(names="clase"))
    metr = pd.DataFrame(filas)
    metr.to_csv(RES / "metricas.csv", index=False)
    pd.concat(por_clase).to_csv(RES / "por_clase.csv", index=False)

    # ---- corridas individuales de RoBERTuito ----
    corr = []
    for nombre in ["M3", "M4"]:
        for f in sorted(PRED.glob(f"{nombre}_corrida*.csv")):
            d = pd.read_csv(f)
            m = metricas_completas(y, d["pred"].values, d[prob_cols].values)
            corr.append({"sistema": nombre, "corrida": f.stem.split("corrida")[-1], "f1_macro": m["f1_macro"],
                         "f1_OFG": m["f1_OFG"], "auc_pr_OFG": m["auc_pr_OFG"]})
    if corr:
        corr = pd.DataFrame(corr)
        corr.to_csv(RES / "corridas_robertuito.csv", index=False)
        print("\nRoBERTuito, 5 corridas (media ± desviación):")
        print(corr.groupby("sistema")[["f1_macro", "f1_OFG", "auc_pr_OFG"]].agg(["mean", "std"]).round(4))

    # ---- comparaciones ----
    comp = []
    for a, b, desc in COMPARACIONES:
        if a in sistemas and b in sistemas:
            comp.append({"comparacion": f"{a} vs {b}", "descripcion": desc,
                         **comparar(yi, a_indices(sistemas[a]["pred"]), a_indices(sistemas[b]["pred"]), idx)})
    comp = pd.DataFrame(comp)
    if len(comp):
        nombres_principales = {f"{a} vs {b}" for a, b, _ in COMPARACIONES[:PRINCIPALES]}
        principales = comp.index[comp["comparacion"].isin(nombres_principales)]
        for col in ["p_f1_macro", "p_f1_OFG"]:
            comp.loc[principales, col + "_holm"] = holm(comp.loc[principales, col])
        comp.to_csv(RES / "comparaciones.csv", index=False)

    # ---- interacción (H2) ----
    if all(s in sistemas for s in ["M1", "M2", "M3", "M4"]):
        P = {s: a_indices(sistemas[s]["pred"]) for s in ["M1", "M2", "M3", "M4"]}

        def inter(i):
            f = {s: np.array(f1_macro_y_ofg(yi[i], P[s][i])) for s in P}
            return (f["M2"] - f["M1"]) - (f["M4"] - f["M3"])
        d = np.array([inter(i) for i in idx])
        obs = inter(np.arange(len(y)))
        lo, hi = np.quantile(d, [ALFA_IC / 2, 1 - ALFA_IC / 2], axis=0)
        pd.DataFrame({"metrica": ["f1_macro", "f1_OFG"], "interaccion": obs, "IC_inf": lo, "IC_sup": hi,
                      "hay_interaccion": (lo > 0) | (hi < 0)}).to_csv(RES / "interaccion.csv", index=False)

    # ---- robustez ----
    sub = subconjunto_proporcion_practica(y, practica["label"].values, CFG["semilla"])
    sin_casi = np.where(examen["casi_duplicado"].values == 0)[0]
    rob = []
    for nombre, df in sistemas.items():
        p = df["pred"].values
        for etiqueta, sel in [("examen completo", np.arange(len(y))), ("proporción de la práctica", sub),
                              ("sin casi duplicados", sin_casi)]:
            fm, fo = f1_macro_y_ofg(yi[sel], a_indices(p[sel]))
            rob.append({"sistema": nombre, "version_examen": etiqueta, "n": len(sel), "f1_macro": fm, "f1_OFG": fo})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustez.csv", index=False)

    # ---- FPR por grupo ----
    lexico = yaml.safe_load(open(ruta("configs", "grupos_sociales.yaml"), encoding="utf-8"))
    mascaras = mascara_grupos(examen["texto_limpio"], lexico)
    mascaras.update({f"influencer_{g}": examen["influencer_gender"] == g for g in ["woman", "man"]})
    fpr = []
    for nombre, df in sistemas.items():
        t = fpr_por_grupo(y, df["pred"].values, mascaras, CFG["evaluacion"]["minimo_por_grupo"])
        t.insert(0, "sistema", nombre)
        t["brecha_sistema"] = t.attrs.get("brecha", np.nan)
        t["razon_sistema"] = t.attrs.get("razon", np.nan)
        fpr.append(t)
    pd.concat(fpr).to_csv(RES / "fpr_grupos.csv", index=False)

    # ---- tabla principal ----
    cols = ["sistema", "f1_macro", "f1_macro_IC_inf", "f1_macro_IC_sup", "f1_OFG", "f1_OFG_IC_inf", "f1_OFG_IC_sup",
            "recall_OFG", "auc_pr_OFG", "f1_macro_grupoA_ofensivas", "f1_macro_grupoB_no_ofensivas", "binario_f1",
            "mcc", "cruce_NO_a_ofensivo"]
    t = metr[cols].copy()
    lineas = ["| Sistema | F1 macro [IC 95 %] | F1 OFG [IC 95 %] | Recall OFG | AUC-PR OFG | F1 grupo A | "
              "F1 grupo B | F1 binario | MCC | NO→ofensivo |", "|" + "---|" * 10]
    for _, r in t.iterrows():
        lineas.append(f"| {r.sistema} | {r.f1_macro:.3f} [{r.f1_macro_IC_inf:.3f}, {r.f1_macro_IC_sup:.3f}] | "
                      f"{r.f1_OFG:.3f} [{r.f1_OFG_IC_inf:.3f}, {r.f1_OFG_IC_sup:.3f}] | {r.recall_OFG:.3f} | "
                      f"{r.auc_pr_OFG:.3f} | {r.f1_macro_grupoA_ofensivas:.3f} | {r.f1_macro_grupoB_no_ofensivas:.3f} | "
                      f"{r.binario_f1:.3f} | {r.mcc:.3f} | {r.cruce_NO_a_ofensivo:.3f} |")
    (RES / "tabla_principal.md").write_text("\n".join(lineas), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\nEXAMEN FINAL — métricas principales")
    print(t.round(4).to_string(index=False))
    if len(comp):
        print("\nCOMPARACIONES (bootstrap pareado + McNemar; Holm sobre las 4 principales)")
        print(comp.drop(columns=["descripcion"]).round(4).to_string(index=False))
    print("\nROBUSTEZ")
    print(rob.pivot(index="sistema", columns="version_examen", values=["f1_macro", "f1_OFG"]).round(4).to_string())
    print("\nFPR POR GRUPO (comentarios NO acusados de ofensivos)")
    print(pd.concat(fpr).pivot(index="grupo", columns="sistema", values="FPR").round(4).to_string())


if __name__ == "__main__":
    main()
