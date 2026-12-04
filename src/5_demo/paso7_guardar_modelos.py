"""Guarda los modelos finales para la demostración en vivo (demo.py).

Uso:
    python src/5_demo/paso7_guardar_modelos.py               # M1, M1 con exigencia y M2 (segundos, CPU)
    python src/5_demo/paso7_guardar_modelos.py --robertuito  # además M4 (≈ 10-15 min, GPU)

Salidas en models/:
  modelo_sencillo/modelo_sencillo.joblib   TF-IDF + regresiones logísticas M1 y M2 (+ factores de exigencia de M1)
  robertuito_M4/           RoBERTuito con peso extra, entrenado igual que la corrida 0 (grupo 0 para detenerse,
                           semilla 42, tasa elegida en la búsqueda). Ocupa ≈ 500 MB.

Los modelos usan exactamente las decisiones tomadas en la validación (C, tasas, factores), que se leen de
results/2_modelo_sencillo/decisiones.json y results/3_robertuito/lr_elegidas.json.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from metricas import CLASES  # noqa: E402
from modelo_sencillo import Representacion, clasificador, pesos_de_clase  # noqa: E402
from utilidades import cargar_config, carpeta, ruta  # noqa: E402

CFG = cargar_config()
MODELOS = ruta(CFG["rutas"]["modelos"])


def guardar_sencillo(practica):
    dec = json.loads((carpeta("sencillo") / "decisiones.json").read_text(encoding="utf-8"))
    ms = CFG["modelo_sencillo"]
    rep = Representacion(ms)
    X = rep.fit_transform(practica["texto_limpio"])
    y = practica["label"].values
    m1 = clasificador(dec["C_elegidos"]["M1"], 0.0, y, CFG["semilla"], ms["max_iter"]).fit(X, y)
    m2 = clasificador(dec["C_elegidos"]["M2"], 1.0, y, CFG["semilla"], ms["max_iter"]).fit(X, y)
    factores = np.array([dec["factores_exigencia_M1"][c] for c in CLASES])
    (MODELOS / "modelo_sencillo").mkdir(parents=True, exist_ok=True)
    joblib.dump({"representacion": rep, "M1": m1, "M2": m2, "factores_exigencia_M1": factores, "clases": CLASES},
                MODELOS / "modelo_sencillo" / "modelo_sencillo.joblib", compress=3)
    print("Guardado models/modelo_sencillo/modelo_sencillo.joblib (M1, M1 con exigencia, M2)")


def entrenar_y_guardar_m4(cfg_r, est, ev, pesos, semilla, lr, carpeta_tmp, destino):
    """Igual que una corrida de paso4 (mismas piezas de modelo_robertuito.py), pero guarda el modelo final."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback)

    from modelo_robertuito import (ETIQUETA_A_ID, Conjunto, EntrenadorPonderado, _argumentos,
                                   _metricas_validacion)
    tok = AutoTokenizer.from_pretrained(cfg_r["nombre"])
    modelo = AutoModelForSequenceClassification.from_pretrained(
        cfg_r["nombre"], num_labels=len(CLASES), id2label=dict(enumerate(CLASES)), label2id=ETIQUETA_A_ID)
    entrenador = EntrenadorPonderado(
        model=modelo, args=_argumentos(cfg_r, carpeta_tmp, semilla, lr),
        train_dataset=Conjunto(est["comment"], est["label"], tok, cfg_r["max_len"]),
        eval_dataset=Conjunto(ev["comment"], ev["label"], tok, cfg_r["max_len"]),
        data_collator=DataCollatorWithPadding(tok), compute_metrics=_metricas_validacion, pesos=pesos,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg_r["paciencia"])])
    entrenador.train()
    print("Validación del modelo guardado:", entrenador.evaluate())
    destino.mkdir(parents=True, exist_ok=True)
    entrenador.model.save_pretrained(destino)
    tok.save_pretrained(destino)
    torch.cuda.empty_cache()


def guardar_m4(practica):
    import tempfile
    lrs_f = carpeta("robertuito") / "lr_elegidas.json"
    lr = json.loads(lrs_f.read_text())["M4"] if lrs_f.exists() else CFG["robertuito"]["rejilla_lr"][0]
    est, ev = practica[practica.fold != 0], practica[practica.fold == 0]
    pesos = [pesos_de_clase(est["label"], 1.0)[c] for c in CLASES]
    destino = MODELOS / "robertuito_M4"
    entrenar_y_guardar_m4(CFG["robertuito"], est, ev, pesos, CFG["semilla"], float(lr),
                                  Path(tempfile.gettempdir()) / "m4_final", destino)
    print(f"Guardado {destino} (lr={lr})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robertuito", action="store_true")
    args = ap.parse_args()
    datos = pd.read_csv(ruta(CFG["rutas"]["procesados"], "offendes_particionado.csv"))
    practica = datos[datos.conjunto == "practica"].reset_index(drop=True)
    guardar_sencillo(practica)
    if args.robertuito:
        guardar_m4(practica)


if __name__ == "__main__":
    main()
