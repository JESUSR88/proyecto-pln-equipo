"""Etapas 4 y 5 (modelo sencillo): M1, M2, ajuste de exigencia, sensibilidad al peso y remuestreo opcional.

Uso:  python src/2_modelo_sencillo/paso3_modelo_sencillo.py

Todo se decide con validación cruzada de 5 grupos sobre la PRÁCTICA. El examen final sólo se usa al final
para guardar las predicciones de los modelos ya congelados (se evalúan en paso5_evaluacion.py).

Salidas:
  results/2_modelo_sencillo/busqueda_C.csv           F1 macro de cada C (elección de la perilla)
  results/2_modelo_sencillo/validacion_sistemas.csv  métricas en validación cruzada de cada sistema
  results/2_modelo_sencillo/sensibilidad_alfa.csv    y figura_sensibilidad_alfa.png
  results/2_modelo_sencillo/decisiones.json          C elegidos y factores de exigencia
  results/predicciones/examen/<sistema>.csv          probabilidades y predicción en el examen
  results/predicciones/validacion/<sistema>.csv      predicciones fuera de fold
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
import umbral  # noqa: E402
from metricas import CLASES, a_indices, metricas_completas  # noqa: E402
from modelo_sencillo import Representacion, clasificador, probabilidades, remuestrear  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

CFG = cargar_config()
MS = CFG["modelo_sencillo"]
SEM = CFG["semilla"]
RES = carpeta("sencillo")


def preparar_folds(practica):
    folds = []
    for f in sorted(practica["fold"].unique()):
        est, ev = practica[practica.fold != f], practica[practica.fold == f]
        rep = Representacion(MS)
        folds.append({"X_est": rep.fit_transform(est["texto_limpio"]), "y_est": est["label"].values,
                      "X_ev": rep.transform(ev["texto_limpio"]), "idx_ev": np.where(practica.fold == f)[0]})
    return folds


def _una_ronda(fd, C, alfa, metodo):
    X, y = remuestrear(fd["X_est"], fd["y_est"], metodo, SEM)
    m = clasificador(C, alfa, y, SEM, MS["max_iter"]).fit(X, y)
    return fd["idx_ev"], probabilidades(m, fd["X_ev"])


def fuera_de_fold(folds, n, C, alfa, metodo=None):
    """Probabilidades fuera de fold: cada comentario es predicho por el modelo que NO lo vio."""
    oof = np.zeros((n, len(CLASES)))
    for idx, p in Parallel(n_jobs=-1)(delayed(_una_ronda)(fd, C, alfa, metodo) for fd in folds):
        oof[idx] = p
    return oof


def por_fold(practica, pred):
    """Media y desviación estándar del F1 macro y del F1 de OFG entre los 5 grupos de evaluación."""
    from metricas import f1_macro_y_ofg
    yi, pi = a_indices(practica["label"]), a_indices(pred)
    v = np.array([f1_macro_y_ofg(yi[practica.fold.values == f], pi[practica.fold.values == f])
                  for f in sorted(practica.fold.unique())])
    return {"f1_macro_media": v[:, 0].mean(), "f1_macro_de": v[:, 0].std(ddof=1),
            "f1_OFG_media": v[:, 1].mean(), "f1_OFG_de": v[:, 1].std(ddof=1)}


def umbral_anidado(practica, prob):
    """Estimación honesta del ajuste de exigencia: los factores de cada grupo se eligen con los otros 4."""
    yi = a_indices(practica["label"])
    pred = np.zeros(len(practica), dtype=int)
    for f in sorted(practica.fold.unique()):
        ev = practica.fold.values == f
        factores = umbral.ajustar(prob[~ev], yi[~ev])
        pred[ev] = umbral.aplicar(prob[ev], factores)
    return np.array(CLASES)[pred]


def guardar_predicciones(nombre, df, prob, pred, conjunto):
    out = df[["comment_id", "label"]].copy()
    out["pred"] = pred
    for i, c in enumerate(CLASES):
        out[f"prob_{c}"] = prob[:, i].round(6)
    out.to_csv(carpeta(f"pred_{conjunto}") / f"{nombre}.csv", index=False)


def figura_sensibilidad(tabla):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = [("f1_OFG", "F1 de OFG", "#257de0"), ("precision_NO", "Precisión de NO", "#f47230"),
              ("f1_macro", "F1 macro", "#00b894")]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for col, nombre, color in series:
        ax.plot(tabla["alfa"] * 100, tabla[col], marker="o", lw=2, ms=6, color=color, label=nombre)
        ax.annotate(nombre, (100, tabla[col].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")
    ax.set_xlabel("Intensidad del peso extra (%)")
    ax.set_ylabel("Valor de la métrica (validación cruzada)")
    ax.set_xticks(tabla["alfa"] * 100)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e5e5e5")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_xlim(-5, 125)
    fig.tight_layout()
    fig.savefig(RES / "figura_sensibilidad_alfa.png")
    plt.close(fig)


def main():
    datos = pd.read_csv(ruta(CFG["rutas"]["procesados"], "offendes_particionado.csv"))
    practica = datos[datos.conjunto == "practica"].reset_index(drop=True)
    examen = datos[datos.conjunto == "examen"].reset_index(drop=True)
    y = practica["label"].values
    n = len(practica)

    print("Preparando TF-IDF de cada ronda (ajustado sólo con los grupos de estudio)...")
    folds = preparar_folds(practica)

    # ---- 1. Elección de C (misma búsqueda para M1 y M2) ----
    busqueda, oofs = [], {}
    for alfa, nombre in [(0.0, "M1"), (1.0, "M2")]:
        for C in MS["rejilla_C"]:
            oof = fuera_de_fold(folds, n, C, alfa)
            pred = np.array(CLASES)[oof.argmax(1)]
            m = metricas_completas(y, pred)
            busqueda.append({"sistema": nombre, "alfa": alfa, "C": C, "f1_macro": m["f1_macro"], "f1_OFG": m["f1_OFG"]})
            oofs[(nombre, C)] = oof
            print(f"  {nombre}  C={C:<5} F1 macro={m['f1_macro']:.4f}  F1 OFG={m['f1_OFG']:.4f}")
    busqueda = pd.DataFrame(busqueda)
    busqueda.to_csv(RES / "busqueda_C.csv", index=False)
    mejor_C = {s: float(g.sort_values("f1_macro", ascending=False)["C"].iloc[0]) for s, g in busqueda.groupby("sistema")}
    print("C elegidos:", mejor_C)
    for s, c in mejor_C.items():
        if c in (min(MS["rejilla_C"]), max(MS["rejilla_C"])):
            print(f"  AVISO: el C de {s} quedó en el borde de la rejilla; conviene ampliarla en configs/config.yaml")

    # ---- 2. Sistemas en validación ----
    prob = {"M1": oofs[("M1", mejor_C["M1"])], "M2": oofs[("M2", mejor_C["M2"])]}
    pred = {k: np.array(CLASES)[v.argmax(1)] for k, v in prob.items()}
    pred["M1_exigencia"] = umbral_anidado(practica, prob["M1"])
    prob["M1_exigencia"] = None

    for metodo in MS.get("remuestreo_opcional") or []:
        print(f"  remuestreo opcional: {metodo}...")
        nombre = f"M1_{metodo}"
        prob[nombre] = fuera_de_fold(folds, n, mejor_C["M1"], 0.0, metodo)
        pred[nombre] = np.array(CLASES)[prob[nombre].argmax(1)]

    filas = []
    for nombre in pred:
        m = metricas_completas(y, pred[nombre], prob[nombre] if prob[nombre] is not None else prob["M1"])
        if prob[nombre] is None:   # el ajuste de exigencia no cambia el orden: su AUC-PR es la de M1
            m = {k: v for k, v in m.items()}
        filas.append({"sistema": nombre, **por_fold(practica, pred[nombre]), **m})
        guardar_predicciones(nombre, practica, prob[nombre] if prob[nombre] is not None else prob["M1"],
                             pred[nombre], "validacion")
    sistemas = pd.DataFrame(filas)
    sistemas.to_csv(RES / "validacion_sistemas.csv", index=False)

    # ---- 3. Sensibilidad a la intensidad del peso ----
    sens = []
    for alfa in MS["alfas_sensibilidad"]:
        oof = oofs.get(("M2", mejor_C["M2"])) if alfa == 1 else fuera_de_fold(folds, n, mejor_C["M2"], alfa)
        p = np.array(CLASES)[oof.argmax(1)]
        m = metricas_completas(y, p, oof)
        sens.append({"alfa": alfa, **{k: m[k] for k in ["f1_macro", "f1_OFG", "recall_OFG", "precision_OFG",
                                                          "precision_NO", "auc_pr_OFG", "cruce_NO_a_ofensivo"]}})
        print(f"  alfa={alfa:<4} F1 macro={m['f1_macro']:.4f}  F1 OFG={m['f1_OFG']:.4f}  precisión NO={m['precision_NO']:.4f}")
    sens = pd.DataFrame(sens)
    sens.to_csv(RES / "sensibilidad_alfa.csv", index=False)
    figura_sensibilidad(sens)

    # ---- 4. Modelos finales: se entrenan con TODA la práctica y se predice el examen una vez ----
    factores = umbral.ajustar(prob["M1"], a_indices(y))
    rep = Representacion(MS)
    X_p, X_e = rep.fit_transform(practica["texto_limpio"]), rep.transform(examen["texto_limpio"])
    finales = {"M1": (mejor_C["M1"], 0.0, None), "M2": (mejor_C["M2"], 1.0, None)}
    for metodo in MS.get("remuestreo_opcional") or []:
        finales[f"M1_{metodo}"] = (mejor_C["M1"], 0.0, metodo)
    for nombre, (C, alfa, metodo) in finales.items():
        Xr, yr = remuestrear(X_p, y, metodo, SEM)
        m = clasificador(C, alfa, yr, SEM, MS["max_iter"]).fit(Xr, yr)
        pe = probabilidades(m, X_e)
        guardar_predicciones(nombre, examen, pe, np.array(CLASES)[pe.argmax(1)], "examen")
        if nombre == "M1":
            guardar_predicciones("M1_exigencia", examen, pe, np.array(CLASES)[umbral.aplicar(pe, factores)], "examen")

    decisiones = {"C_elegidos": mejor_C, "factores_exigencia_M1": dict(zip(CLASES, factores.round(4).tolist())),
                  "dimension_tfidf_final": int(X_p.shape[1]), "semilla": SEM}
    (RES / "decisiones.json").write_text(json.dumps(decisiones, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")

    cols = ["sistema", "f1_macro_media", "f1_macro_de", "f1_OFG_media", "f1_OFG_de", "recall_OFG",
            "precision_OFG", "auc_pr_OFG", "binario_f1", "cruce_NO_a_ofensivo"]
    print("\nVALIDACIÓN CRUZADA (media ± desviación entre los 5 grupos):")
    print(sistemas[cols].round(4).to_string(index=False))
    print("\nSENSIBILIDAD AL PESO EXTRA:")
    print(sens.round(4).to_string(index=False))
    print("\nDecisiones:", json.dumps(decisiones, ensure_ascii=False))


if __name__ == "__main__":
    main()
