"""Etapas 4 y 5 (modelo avanzado): M3 (RoBERTuito sin peso) y M4 (RoBERTuito con peso extra).

Uso (en Google Colab con GPU):  python src/3_robertuito/paso4_robertuito.py [--fase busqueda|corridas|sensibilidad|todo]

Fases:
  busqueda      elige la tasa de aprendizaje de cada sistema con el grupo 0 (misma búsqueda para M3 y M4)
  corridas      5 corridas por sistema: en la corrida f, el grupo f detiene el entrenamiento y la semilla es 42+f
  sensibilidad  peso extra al 25, 50 y 75 % en el grupo 0
  todo          las tres fases en orden (predeterminado)

Se puede interrumpir y volver a lanzar: cada corrida terminada se guarda y no se repite
(útil si Colab se desconecta). Salidas en results/3_robertuito/ y results/predicciones/.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from metricas import CLASES, metricas_completas  # noqa: E402
from modelo_sencillo import pesos_de_clase  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

CFG = cargar_config()
R = CFG["robertuito"]
DEC = carpeta("robertuito")              # decisiones y sensibilidad
CORR = carpeta("corridas_robertuito")    # probabilidades de cada corrida (.npz)


def cargar():
    datos = pd.read_csv(ruta(CFG["rutas"]["procesados"], "offendes_particionado.csv"))
    return (datos[datos.conjunto == "practica"].reset_index(drop=True),
            datos[datos.conjunto == "examen"].reset_index(drop=True))


def corrida(practica, examen, nombre, alfa, fold, lr, etiqueta):
    """Una corrida: entrena con los 4 grupos de estudio y detiene con el grupo `fold`."""
    from modelo_robertuito import entrenar_y_predecir
    archivo = CORR / f"{etiqueta}_fold{fold}.npz"
    if archivo.exists():
        print(f"  [ya existe] {archivo.name}")
        return np.load(archivo)
    est, ev = practica[practica.fold != fold], practica[practica.fold == fold]
    pesos = None if alfa == 0 else [pesos_de_clase(est["label"], alfa)[c] for c in CLASES]
    semilla = CFG["semilla"] + fold
    t = time.time()
    # los puntos de control (~500 MB) van al disco LOCAL, no a Drive; se borran al terminar la corrida
    carpeta = Path(tempfile.gettempdir()) / "robertuito_tmp" / f"{etiqueta}_fold{fold}"
    p_ev, p_ex, epocas = entrenar_y_predecir(R, est, ev, examen, pesos, semilla, lr, carpeta)
    shutil.rmtree(carpeta, ignore_errors=True)
    m = metricas_completas(ev["label"].values, np.array(CLASES)[p_ev.argmax(1)], p_ev)
    np.savez(archivo, prob_validacion=p_ev, prob_examen=p_ex, idx_validacion=ev.index.values,
             f1_macro_validacion=m["f1_macro"], f1_OFG_validacion=m["f1_OFG"], epocas=epocas,
             segundos=time.time() - t, lr=lr, alfa=alfa, semilla=semilla)
    print(f"  {etiqueta} fold {fold}: F1 macro val={m['f1_macro']:.4f}  F1 OFG val={m['f1_OFG']:.4f}  "
          f"épocas={epocas:.1f}  {time.time() - t:.0f}s")
    return np.load(archivo)


def fase_busqueda(practica, examen):
    elegidas = {}
    for nombre, alfa in R["sistemas"].items():
        res = {lr: float(corrida(practica, examen, nombre, alfa, 0, lr, f"busqueda_{nombre}_lr{lr}")["f1_macro_validacion"])
               for lr in R["rejilla_lr"]}
        elegidas[nombre] = max(res, key=res.get)
        print(f"{nombre}: {res} -> lr elegida {elegidas[nombre]}")
    (DEC / "lr_elegidas.json").write_text(json.dumps(elegidas, indent=2), encoding="utf-8")
    return elegidas


def lr_elegidas():
    f = DEC / "lr_elegidas.json"
    if f.exists():
        return {k: float(v) for k, v in json.loads(f.read_text(encoding="utf-8")).items()}
    print("Aviso: no hay búsqueda previa; se usa la primera tasa de la rejilla para todos los sistemas.")
    return {n: R["rejilla_lr"][0] for n in R["sistemas"]}


def fase_corridas(practica, examen):
    lrs = lr_elegidas()
    for nombre, alfa in R["sistemas"].items():
        for fold in range(CFG["particiones"]["n_folds"]):
            # la corrida del grupo 0 con la lr elegida ya se hizo en la búsqueda: se reutiliza
            previa = CORR / f"busqueda_{nombre}_lr{lrs[nombre]}_fold0.npz"
            destino = CORR / f"{nombre}_fold{fold}.npz"
            if fold == 0 and previa.exists() and not destino.exists():
                shutil.copy(previa, destino)
            corrida(practica, examen, nombre, alfa, fold, lrs[nombre], nombre)
    exportar_predicciones(practica, examen)


def fase_sensibilidad(practica, examen):
    lr = lr_elegidas()[list(R["sistemas"])[-1]]
    filas = []
    for alfa in R["alfas_sensibilidad"]:
        r = corrida(practica, examen, "sens", alfa, 0, lr, f"sensibilidad_alfa{alfa}")
        ev = practica[practica.fold == 0]
        p = r["prob_validacion"]
        m = metricas_completas(ev["label"].values, np.array(CLASES)[p.argmax(1)], p)
        filas.append({"alfa": alfa, **{k: m[k] for k in ["f1_macro", "f1_OFG", "recall_OFG", "precision_NO", "auc_pr_OFG"]}})
    pd.DataFrame(filas).to_csv(DEC / "sensibilidad_alfa.csv", index=False)


def exportar_predicciones(practica, examen):
    """Guarda, por sistema: las 5 corridas en el examen y el promedio de probabilidades (para las pruebas)."""
    for nombre in R["sistemas"]:  # noqa
        archivos = [CORR / f"{nombre}_fold{f}.npz" for f in range(CFG["particiones"]["n_folds"])]
        if not all(a.exists() for a in archivos):
            continue
        rs = [np.load(a) for a in archivos]
        oof = np.zeros((len(practica), len(CLASES)))
        for r in rs:
            oof[r["idx_validacion"]] = r["prob_validacion"]
        for etiqueta, df, prob in [("validacion", practica, oof),
                                   ("examen", examen, np.mean([r["prob_examen"] for r in rs], axis=0))]:
            out = df[["comment_id", "label"]].copy()
            out["pred"] = np.array(CLASES)[prob.argmax(1)]
            for i, c in enumerate(CLASES):
                out[f"prob_{c}"] = prob[:, i].round(6)
            out.to_csv(carpeta(f"pred_{etiqueta}") / f"{nombre}.csv", index=False)
        if R["sistemas"][nombre] == 0:   # control de la H3: ajuste de exigencia elegido con la práctica
            import umbral
            from metricas import a_indices
            factores = umbral.ajustar(oof, a_indices(practica["label"]))
            p_ex = np.mean([r["prob_examen"] for r in rs], axis=0)
            out = examen[["comment_id", "label"]].copy()
            out["pred"] = np.array(CLASES)[umbral.aplicar(p_ex, factores)]
            for i, c in enumerate(CLASES):
                out[f"prob_{c}"] = p_ex[:, i].round(6)
            out.to_csv(carpeta("pred_examen") / f"{nombre}_exigencia.csv", index=False)
            (DEC / f"factores_exigencia_{nombre}.json").write_text(
                json.dumps(dict(zip(CLASES, factores.round(4).tolist())), indent=2), encoding="utf-8")
        for i, r in enumerate(rs):   # cada corrida por separado, para media ± desviación en el examen
            out = examen[["comment_id", "label"]].copy()
            out["pred"] = np.array(CLASES)[r["prob_examen"].argmax(1)]
            for j, c in enumerate(CLASES):
                out[f"prob_{c}"] = r["prob_examen"][:, j].round(6)
            out.to_csv(carpeta("pred_examen") / f"{nombre}_corrida{i}.csv", index=False)
        print(f"Predicciones de {nombre} exportadas.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="todo", choices=["busqueda", "corridas", "sensibilidad", "todo"])
    fase = ap.parse_args().fase
    import torch
    if not torch.cuda.is_available():
        print("AVISO: no hay GPU. RoBERTuito tardaría muchas horas en CPU. En Colab: Entorno de ejecución -> "
              "Cambiar tipo de entorno de ejecución -> GPU T4.")
    from modelo_robertuito import preprocesar
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "ninguna")
    print("Prueba de preprocesamiento:", preprocesar(["@juanito JAJAJAJA eres un payasooo 🤡 http://t.co/x"]))
    practica, examen = cargar()
    if fase in ("busqueda", "todo"):
        fase_busqueda(practica, examen)
    if fase in ("corridas", "todo"):
        fase_corridas(practica, examen)
    if fase in ("sensibilidad", "todo"):
        fase_sensibilidad(practica, examen)


if __name__ == "__main__":
    main()
