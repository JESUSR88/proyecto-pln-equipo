"""Etapa 8: análisis de errores y sesgos.

Uso:  python src/4_evaluacion/paso6_errores.py [--sistema M4]

Si no se indica sistema, se usa el de mayor F1 macro en el examen. Genera en results/5_errores/:
  matriz_confusion_<sistema>.csv       matriz de confusión en el examen
  errores_para_revisar_<sistema>.csv   >= 40 errores elegidos al azar (semilla fija), repartidos por tipo de
                                       confusión, con la columna `tipo_error` VACÍA para clasificarlos a mano
  cambios_por_peso_<A>_a_<B>.csv       comentarios que el peso extra arregló o estropeó (M1->M2 y M3->M4)
  pistas_automaticas_<sistema>.csv     resumen de rasgos de los errores (groserías, menciones a grupos, longitud)

Taxonomía sugerida para `tipo_error` (sección 5, paso 8):
  blanco_ambiguo         no queda claro si el ataque es a una persona o a un grupo (OFP <-> OFG)
  groseria_no_ofensiva   lenguaje soez sin intención de ofender (NOE <-> OFP)
  ironia_sarcasmo
  ofensa_implicita       ofensa sin groserías
  depende_del_contexto   sólo se entiende viendo el video o la conversación
  posible_error_etiqueta la etiqueta del corpus parece incorrecta
  otro
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from metricas import CLASES, mascara_grupos  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

CFG = cargar_config()
SAL = carpeta("errores")
PRED = carpeta("pred_examen")
GROSERIAS = r"\b(?:puta|puto|put[oa]s|mierda|joder|coño|cabr[oó]n|gilipollas|hostia|polla|verga|pendej[oa]|imb[eé]cil|idiota|subnormal|estúpid[oa])\b"
N_MIN = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sistema", default=None)
    args = ap.parse_args()

    datos = pd.read_csv(ruta(CFG["rutas"]["procesados"], "offendes_particionado.csv"))
    examen = datos[datos.conjunto == "examen"].reset_index(drop=True)
    metr = pd.read_csv(carpeta("examen") / "metricas.csv")
    sistema = args.sistema or metr.sort_values("f1_macro", ascending=False)["sistema"].iloc[0]
    pred = pd.read_csv(PRED / f"{sistema}.csv")
    print(f"Sistema analizado: {sistema}")

    df = examen[["comment_id", "comment", "texto_limpio", "label", "influencer", "influencer_gender", "media"]].copy()
    df["pred"] = pred["pred"].values
    df["confianza"] = pred[[f"prob_{c}" for c in CLASES]].max(axis=1).values

    cm = pd.crosstab(df["label"], df["pred"], rownames=["real"], colnames=["predicho"]).reindex(
        index=CLASES, columns=CLASES, fill_value=0)
    cm.to_csv(SAL / f"matriz_confusion_{sistema}.csv")

    errores = df[df["label"] != df["pred"]].copy()
    errores["confusion"] = errores["label"] + " -> " + errores["pred"]
    # muestra repartida por tipo de confusión (al menos 3 de cada tipo, si existen), total >= N_MIN
    rng = np.random.default_rng(CFG["semilla"])
    partes = []
    for _, g in errores.groupby("confusion"):
        k = min(len(g), max(3, int(round(N_MIN * len(g) / len(errores)))))
        partes.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    muestra = pd.concat(partes)
    muestra["contiene_groseria"] = muestra["texto_limpio"].str.contains(GROSERIAS, case=False, regex=True)
    muestra["n_palabras"] = muestra["texto_limpio"].str.split().str.len()
    muestra["tipo_error"] = ""
    muestra["comentario_del_equipo"] = ""
    muestra.sort_values("confusion").to_csv(SAL / f"errores_para_revisar_{sistema}.csv", index=False,
                                            encoding="utf-8-sig")

    # pistas automáticas sobre TODOS los errores
    lexico = yaml.safe_load(open(ruta("configs", "grupos_sociales.yaml"), encoding="utf-8"))
    menciona = pd.DataFrame(mascara_grupos(errores["texto_limpio"], lexico)).any(axis=1)
    pistas = errores.assign(groseria=errores["texto_limpio"].str.contains(GROSERIAS, case=False, regex=True),
                            menciona_grupo=menciona,
                            n_palabras=errores["texto_limpio"].str.split().str.len())
    resumen = pistas.groupby("confusion").agg(n=("comment_id", "size"), con_groseria=("groseria", "mean"),
                                              menciona_grupo=("menciona_grupo", "mean"),
                                              palabras_mediana=("n_palabras", "median")).sort_values("n", ascending=False)
    resumen.to_csv(SAL / f"pistas_automaticas_{sistema}.csv")

    # qué arregló y qué estropeó el peso extra
    for a, b in [("M1", "M2"), ("M3", "M4")]:
        if (PRED / f"{a}.csv").exists() and (PRED / f"{b}.csv").exists():
            pa = pd.read_csv(PRED / f"{a}.csv")["pred"].values
            pb = pd.read_csv(PRED / f"{b}.csv")["pred"].values
            y = df["label"].values
            cambio = np.where((pa != y) & (pb == y), "arreglado", np.where((pa == y) & (pb != y), "estropeado", ""))
            c = df.assign(pred_sin_peso=pa, pred_con_peso=pb, cambio=cambio)
            c = c[c["cambio"] != ""]
            c.to_csv(SAL / f"cambios_por_peso_{a}_a_{b}.csv", index=False, encoding="utf-8-sig")
            print(f"\nPeso extra {a} -> {b}: arregló {int((c.cambio == 'arreglado').sum())}, "
                  f"estropeó {int((c.cambio == 'estropeado').sum())}")
            print(pd.crosstab(c["label"], c["cambio"]).to_string())

    print(f"\nMatriz de confusión ({sistema}; filas = real, columnas = predicho):\n{cm.to_string()}")
    print(f"\nErrores totales: {len(errores):,} · muestra para revisar a mano: {len(muestra)}")
    print(resumen.round(3).to_string())


if __name__ == "__main__":
    main()
