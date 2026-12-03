"""Ajuste de exigencia (umbral) por clase.

Se multiplica la probabilidad de cada clase por un factor y se elige la clase con el valor más alto.
Los factores se eligen para maximizar el F1 macro en predicciones FUERA DE FOLD (nunca con el examen).
La clase NO se deja con factor 1 como referencia.
"""
import numpy as np

from metricas import CLASES, _f1s_desde_indices

REJILLA = np.geomspace(0.25, 64, 33)


def aplicar(prob: np.ndarray, factores: np.ndarray) -> np.ndarray:
    return (prob * factores).argmax(axis=1)


def ajustar(prob: np.ndarray, y_idx: np.ndarray, rondas: int = 3) -> np.ndarray:
    factores = np.ones(prob.shape[1])
    mejor = _f1s_desde_indices(y_idx, aplicar(prob, factores)).mean()
    for _ in range(rondas):
        for c in range(prob.shape[1]):
            if CLASES[c] == "NO":
                continue
            for v in REJILLA:
                prueba = factores.copy()
                prueba[c] = v
                f = _f1s_desde_indices(y_idx, aplicar(prob, prueba)).mean()
                if f > mejor + 1e-9:
                    mejor, factores = f, prueba
    return factores
