"""Demostración en vivo: clasifica comentarios nuevos con los modelos guardados.

Uso:
    python demo.py "los policías son unos delincuentes"     # uno o varios comentarios entre comillas
    python demo.py                                           # modo interactivo (escribe y presiona Enter)

Requiere haber corrido antes:  python src/5_demo/paso7_guardar_modelos.py   (y --robertuito para incluir M4).
Si models/robertuito_M4 no existe o no hay torch/transformers instalados, se muestran sólo M1, M1 con exigencia y M2.
"""
import sys
from pathlib import Path

import joblib
import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src" / "comun"))
from utilidades import activar_codigo  # noqa: E402
activar_codigo()
from limpieza import limpiar  # noqa: E402

CLASES = ["NO", "NOE", "OFG", "OFP"]
NOMBRES = {"NO": "No ofensivo", "NOE": "Grosería sin ofender", "OFG": "Ofensivo contra un GRUPO",
           "OFP": "Ofensivo contra una PERSONA"}


def cargar():
    sencillo = joblib.load(RAIZ / "models" / "modelo_sencillo" / "modelo_sencillo.joblib")
    m4 = None
    M4 = RAIZ / "models" / "robertuito_M4"
    if (M4 / "config.json").exists():
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(M4)
            mod = AutoModelForSequenceClassification.from_pretrained(M4).eval()
            m4 = (tok, mod, torch)
        except Exception as e:  # sin torch/transformers: la demo sigue con el modelo sencillo
            print(f"(M4 no disponible: {type(e).__name__}; se muestran sólo los modelos sencillos)")
    return sencillo, m4


def probabilidades_sencillo(s, texto):
    X = s["representacion"].transform([limpiar(texto)])
    salida = {}
    for nombre in ["M1", "M2"]:
        m = s[nombre]
        p = m.predict_proba(X)[0]
        salida[nombre] = p[[list(m.classes_).index(c) for c in CLASES]]
    return salida


def probabilidades_m4(m4, texto):
    from modelo_robertuito import preprocesar
    tok, mod, torch = m4
    enc = tok(preprocesar([texto]), truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = mod(**enc).logits[0].numpy()
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    orden = [mod.config.label2id[c] for c in CLASES]
    return p[orden]


def mostrar(texto, sencillo, m4):
    print("\n" + "=" * 78)
    print(f"Comentario: {texto}")
    print(f"Limpio    : {limpiar(texto)}")
    print("-" * 78)
    print(f"{'Modelo':<22}{'Predicción':<32}" + "".join(f"{c:>6}" for c in CLASES))
    ps = probabilidades_sencillo(sencillo, texto)
    filas = [("M1 sin peso", ps["M1"], ps["M1"].argmax()),
             ("M1 con exigencia", ps["M1"], (ps["M1"] * sencillo["factores_exigencia_M1"]).argmax()),
             ("M2 con peso extra", ps["M2"], ps["M2"].argmax())]
    if m4 is not None:
        p4 = probabilidades_m4(m4, texto)
        filas.append(("M4 RoBERTuito + peso", p4, p4.argmax()))
    for nombre, p, k in filas:
        pred = f"{CLASES[k]} · {NOMBRES[CLASES[k]]}"
        print(f"{nombre:<22}{pred:<32}" + "".join(f"{v:>6.2f}" for v in p))
    print("(las columnas son las probabilidades de cada categoría)")


def main():
    sencillo, m4 = cargar()
    textos = sys.argv[1:]
    if textos:
        for t in textos:
            mostrar(t, sencillo, m4)
        return
    print("Escribe un comentario y presiona Enter (línea vacía para salir).")
    while True:
        t = input("\n> ").strip()
        if not t:
            break
        mostrar(t, sencillo, m4)


if __name__ == "__main__":
    main()
