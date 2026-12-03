"""Etapas 1 y 2: limpieza y deduplicación.

Uso (desde la raíz del proyecto):
    python src/1_datos/paso1_limpieza.py

Entradas : data/raw/offendes_{train,validation,test}.csv
Salidas  : data/processed/offendes_limpio.csv      (todos los comentarios conservados)
           data/processed/eliminados.csv           (comentarios quitados y el motivo)
           results/1_datos/reporte_limpieza.txt    (resumen de la etapa)

Reglas (metodología, pasos 1 y 2):
  * Práctica = train + validation oficiales. Examen = test oficial, que NO se modifica.
  * Se quita de la práctica todo comentario cuyo id o cuyo texto también esté en el examen (fuga).
  * Duplicados dentro de la práctica: si todas las copias tienen la misma etiqueta se conserva una;
    si tienen etiquetas distintas se quitan todas (no sabemos cuál es la correcta).
  * Los duplicados internos del examen sólo se reportan.
"""
import sys
from pathlib import Path

import emoji
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from limpieza import clave_duplicado, limpiar  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402


def main():
    cfg = cargar_config()
    crudos = ruta(cfg["rutas"]["crudos"])
    col_txt, col_lab = cfg["datos"]["columna_texto"], cfg["datos"]["columna_etiqueta"]

    partes = []
    for nombre in ["train", "validation", "test"]:
        df = pd.read_csv(crudos / f"offendes_{nombre}.csv")
        df["particion_oficial"] = nombre
        partes.append(df)
    datos = pd.concat(partes, ignore_index=True)
    n_original = datos["particion_oficial"].value_counts().reindex(["train", "validation", "test"])

    # ---------- Etapa 1: limpieza ----------
    datos["texto_limpio"] = datos[col_txt].map(limpiar)
    datos["clave"] = datos["texto_limpio"].map(clave_duplicado)
    datos["conjunto"] = datos["particion_oficial"].map(
        {"train": "practica", "validation": "practica", "test": "examen"})
    datos["label_binaria"] = datos[col_lab].isin(cfg["datos"]["clases_ofensivas"]).astype(int)

    practica = datos[datos["conjunto"] == "practica"].copy()
    examen = datos[datos["conjunto"] == "examen"].copy()

    # ---------- Etapa 2: deduplicación ----------
    eliminados = []

    fuga = practica["comment_id"].isin(examen["comment_id"]) | practica["clave"].isin(set(examen["clave"]))
    eliminados.append(practica[fuga].assign(motivo="también está en el examen (fuga)"))
    practica = practica[~fuga]

    n_etiquetas = practica.groupby("clave")[col_lab].transform("nunique")
    conflicto = n_etiquetas > 1
    eliminados.append(practica[conflicto].assign(motivo="duplicado con etiquetas distintas"))
    practica = practica[~conflicto]

    repetido = practica.duplicated("clave", keep="first")
    eliminados.append(practica[repetido].assign(motivo="duplicado con la misma etiqueta (se conserva una copia)"))
    practica = practica[~repetido]

    eliminados = pd.concat(eliminados, ignore_index=True)
    dup_examen = int(examen.duplicated("clave", keep="first").sum())

    columnas = ["comment_id", "particion_oficial", "conjunto", col_txt, "texto_limpio", col_lab, "label_binaria",
                "influencer", "influencer_gender", "media"]
    final = pd.concat([practica, examen], ignore_index=True)[columnas]

    salida = ruta(cfg["rutas"]["procesados"])
    salida.mkdir(parents=True, exist_ok=True)
    final.to_csv(salida / "offendes_limpio.csv", index=False, encoding="utf-8")
    eliminados[["comment_id", "particion_oficial", col_lab, col_txt, "motivo"]].to_csv(
        salida / "eliminados.csv", index=False, encoding="utf-8")

    # ---------- Reporte ----------
    txt = datos[col_txt]
    n_usuarios = int(txt.str.contains(r"@[\w.]+", regex=True).sum())
    n_urls = int(txt.str.contains(r"https?://|www\.", case=False, regex=True).sum())
    n_emojis = int(txt.map(lambda s: any(c in emoji.EMOJI_DATA for c in s)).sum())
    n_risas = int(txt.str.contains(r"\b(?:[jh][aeiou]){2,}[jh]?\b", case=False, regex=True).sum())
    total_original = int(n_original.sum())
    lineas = [
        "ETAPAS 1 Y 2 · LIMPIEZA Y DEDUPLICACIÓN",
        "=" * 60,
        "Comentarios originales: " + ", ".join(f"{k} {v:,}" for k, v in n_original.items())
        + f"  (total {total_original:,})",
        "",
        "Limpieza (comentarios modificados por cada regla):",
        f"  usuarios -> @usuario : {n_usuarios:,}",
        f"  enlaces  -> url      : {n_urls:,}",
        f"  emojis   -> palabras : {n_emojis:,}",
        f"  risas    -> jaja     : {n_risas:,}",
        "",
        "Deduplicación (sólo se quitan comentarios de la PRÁCTICA):",
    ]
    for motivo, n in eliminados["motivo"].value_counts().items():
        lineas.append(f"  {n:>4}  {motivo}")
    lineas += [
        f"  Total quitados de la práctica: {len(eliminados)}",
        f"  Duplicados internos del examen (NO se quitan, sólo se reportan): {dup_examen}",
        "",
        "Resultado:",
        f"  Práctica : {len(practica):,} comentarios",
        f"  Examen   : {len(examen):,} comentarios (intacto)",
        f"  Total    : {len(final):,}",
        "",
        "Verificación de fuga entre práctica y examen:",
        f"  ids compartidos   : {len(set(practica['comment_id']) & set(examen['comment_id']))}",
        f"  textos compartidos: {len(set(practica['clave']) & set(examen['clave']))}",
        "",
        "Distribución de clases (%):",
        pd.concat({"práctica": practica[col_lab].value_counts(normalize=True) * 100,
                   "examen": examen[col_lab].value_counts(normalize=True) * 100}, axis=1)
        .round(2).reindex(cfg["datos"]["clases"]).to_string(),
        "",
        "Conteo de clases:",
        pd.concat({"práctica": practica[col_lab].value_counts(), "examen": examen[col_lab].value_counts()}, axis=1)
        .reindex(cfg["datos"]["clases"]).to_string(),
    ]
    reporte = "\n".join(lineas)
    (carpeta("datos") / "reporte_limpieza.txt").write_text(reporte, encoding="utf-8")
    print(reporte)

    print("\nEjemplos de limpieza:")
    interesantes = datos[col_txt].str.contains(r"@|https?://|(?:[jh][aeiou]){3,}", case=False, regex=True) | \
        datos[col_txt].map(lambda s: any(c in emoji.EMOJI_DATA for c in s))
    muestra = datos[interesantes].sample(6, random_state=cfg["semilla"])
    for _, r in muestra.iterrows():
        print(f"  ORIGINAL: {r[col_txt][:100]}\n  LIMPIO  : {r['texto_limpio'][:100]}\n")


if __name__ == "__main__":
    main()
