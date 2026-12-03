"""Etapa 3 de la metodología: separar práctica (5 grupos) y examen final.

Uso:  python src/1_datos/paso2_particiones.py

Entrada : data/processed/offendes_limpio.csv           (salida de paso1_limpieza.py)
Salidas : data/processed/offendes_particionado.csv     (agrega las columnas fold y casi_duplicado)
          data/splits/folds.csv                         (comment_id -> fold, para congelar las particiones)
          results/1_datos/reporte_particiones.txt

* La práctica se divide en 5 grupos estratificados por clase x influencer (semilla fija).
* El examen no recibe grupo (fold = -1) y no se modifica.
* Se marca qué comentarios del examen son casi idénticos a alguno de la práctica (similitud >= 0.9);
  sirve para un control de robustez en la evaluación, no para quitarlos.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from limpieza import clave_duplicado  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

UMBRAL_CASI_DUPLICADO = 0.9


def estratos(df: pd.DataFrame, col_lab: str, k: int) -> pd.Series:
    """Estrato = clase|influencer. Los estratos con menos de k ejemplos se agrupan por clase y, si aún son
    pequeños, se unen al estrato más grande de su clase."""
    e = df[col_lab] + "|" + df["influencer"]
    raros = e.map(e.value_counts()) < k
    e[raros] = df.loc[raros, col_lab] + "|otros"
    for s, n in e.value_counts().items():
        if n < k:
            clase = s.split("|")[0]
            mayor = e[e.str.startswith(clase + "|") & (e != s)].value_counts().idxmax()
            e[e == s] = mayor
    return e


def marcar_casi_duplicados(practica: pd.DataFrame, examen: pd.DataFrame) -> np.ndarray:
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    v.fit(pd.concat([practica["texto_limpio"], examen["texto_limpio"]]).str.lower())
    A = v.transform(practica["texto_limpio"].str.lower())
    B = v.transform(examen["texto_limpio"].str.lower())
    mejor = np.zeros(B.shape[0])
    for i in range(0, B.shape[0], 2000):
        mejor[i:i + 2000] = (B[i:i + 2000] @ A.T).max(axis=1).toarray().ravel()
    return mejor


def main():
    cfg = cargar_config()
    col_lab = cfg["datos"]["columna_etiqueta"]
    k = cfg["particiones"]["n_folds"]
    semilla = cfg["semilla"]

    datos = pd.read_csv(ruta(cfg["rutas"]["procesados"], "offendes_limpio.csv"))
    practica = datos[datos["conjunto"] == "practica"].reset_index(drop=True)
    examen = datos[datos["conjunto"] == "examen"].reset_index(drop=True)

    practica["fold"] = -1
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    for f, (_, idx) in enumerate(skf.split(practica, estratos(practica, col_lab, k))):
        practica.loc[idx, "fold"] = f
    examen["fold"] = -1

    sim = marcar_casi_duplicados(practica, examen)
    examen["similitud_max_practica"] = sim.round(4)
    examen["casi_duplicado"] = (sim >= UMBRAL_CASI_DUPLICADO).astype(int)
    practica["similitud_max_practica"] = np.nan
    practica["casi_duplicado"] = 0

    final = pd.concat([practica, examen], ignore_index=True)
    final.to_csv(ruta(cfg["rutas"]["procesados"], "offendes_particionado.csv"), index=False, encoding="utf-8")
    sp = ruta(cfg["rutas"]["particiones"])
    sp.mkdir(parents=True, exist_ok=True)
    final[["comment_id", "conjunto", "fold"]].to_csv(sp / "folds.csv", index=False)

    # ---------- Verificaciones ----------
    clave_p = practica["texto_limpio"].map(clave_duplicado)
    clave_e = examen["texto_limpio"].map(clave_duplicado)
    textos_en_varios_folds = int((practica.assign(c=clave_p).groupby("c")["fold"].nunique() > 1).sum())
    total = len(final)
    clases = cfg["datos"]["clases"]

    filas = []
    for f in range(k):
        est, ev = practica[practica.fold != f], practica[practica.fold == f]
        filas.append({"ronda": f + 1, "estudio": len(est), "% estudio": round(len(est) / total * 100, 2),
                      "evaluacion": len(ev), "% evaluacion": round(len(ev) / total * 100, 2),
                      "OFG estudio": int((est[col_lab] == "OFG").sum()),
                      "OFG evaluacion": int((ev[col_lab] == "OFG").sum())})
    rondas = pd.DataFrame(filas)
    dist_fold = pd.crosstab(practica["fold"], practica[col_lab], normalize="index").mul(100).round(2)[clases]
    dif_infl = (pd.crosstab(practica["fold"], practica["influencer"], normalize="index") * 100)
    dif_infl = float((dif_infl.max() - dif_infl.min()).max())

    lineas = [
        "ETAPA 3 · PARTICIONES",
        "=" * 60,
        f"Total: {total:,} = práctica {len(practica):,} ({len(practica) / total:.1%}) "
        f"+ examen {len(examen):,} ({len(examen) / total:.1%})",
        f"Práctica dividida en {k} grupos estratificados por clase x influencer (semilla {semilla}).",
        "",
        "Reparto en cada ronda:",
        rondas.to_string(index=False),
        "",
        "Distribución de clases por grupo (%):",
        dist_fold.to_string(),
        "",
        f"Máxima diferencia en % de un influencer entre grupos: {dif_infl:.2f} puntos porcentuales",
        "",
        "Verificación de fuga:",
        f"  ids compartidos práctica-examen    : {len(set(practica.comment_id) & set(examen.comment_id))}",
        f"  textos compartidos práctica-examen : {len(set(clave_p) & set(clave_e))}",
        f"  textos repetidos entre grupos       : {textos_en_varios_folds}",
        "",
        f"Comentarios del examen casi idénticos a uno de la práctica (similitud >= {UMBRAL_CASI_DUPLICADO}): "
        f"{int(examen.casi_duplicado.sum())} ({examen.casi_duplicado.mean():.2%})",
        "  por clase: " + str(examen[examen.casi_duplicado == 1][col_lab].value_counts().to_dict()),
        "  (no se quitan; la etapa de evaluación repite las métricas sin ellos como control)",
    ]
    reporte = "\n".join(lineas)
    (carpeta("datos") / "reporte_particiones.txt").write_text(reporte, encoding="utf-8")
    print(reporte)


if __name__ == "__main__":
    main()
