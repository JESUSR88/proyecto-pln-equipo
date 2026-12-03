"""Modelo sencillo: TF-IDF (palabras 1-2 + caracteres 2-5) + regresión logística multiclase.

Piezas (Figura 5 de la metodología):
  Limpiar (texto_limpio) -> Contar palabras (TF-IDF) -> [remuestreo opcional] -> Sumar puntos (regresión
  logística, con peso extra opcional) -> Probabilidades -> Decidir (con ajuste de exigencia opcional).
"""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from metricas import CLASES


class Representacion:
    """TF-IDF de palabras y de fragmentos de caracteres. Se ajusta SÓLO con los comentarios de estudio."""

    def __init__(self, cfg: dict):
        self.pal = TfidfVectorizer(lowercase=True, ngram_range=tuple(cfg["ngramas_palabras"]),
                                   min_df=cfg["min_df"], sublinear_tf=True)
        self.car = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=tuple(cfg["ngramas_caracteres"]),
                                   min_df=cfg["min_df"], sublinear_tf=True)
        self.usar_caracteres = cfg.get("usar_caracteres", True)

    def fit_transform(self, textos):
        X = self.pal.fit_transform(textos)
        return hstack([X, self.car.fit_transform(textos)]).tocsr() if self.usar_caracteres else X

    def transform(self, textos):
        X = self.pal.transform(textos)
        return hstack([X, self.car.transform(textos)]).tocsr() if self.usar_caracteres else X


def pesos_de_clase(y, alfa: float) -> dict:
    """Peso extra: w_c = (N / (K * n_c)) ** alfa.  alfa = 0 -> sin peso; alfa = 1 -> 'balanced'."""
    y = np.asarray(y)
    n, k = len(y), len(CLASES)
    return {c: (n / (k * max((y == c).sum(), 1))) ** alfa for c in CLASES}


def clasificador(C: float, alfa: float, y, semilla: int, max_iter: int) -> LogisticRegression:
    pesos = None if alfa == 0 else pesos_de_clase(y, alfa)
    return LogisticRegression(C=C, class_weight=pesos, max_iter=max_iter, random_state=semilla)


def remuestrear(X, y, metodo: str, semilla: int):
    """Remuestreo OPCIONAL (sección 6). Se aplica sólo a los comentarios de estudio de cada ronda."""
    if metodo in (None, "ninguno"):
        return X, y
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    muestreador = {"smote": SMOTE(random_state=semilla, k_neighbors=5),
                   "sobremuestreo": RandomOverSampler(random_state=semilla),
                   "submuestreo": RandomUnderSampler(random_state=semilla)}[metodo]
    return muestreador.fit_resample(X, y)


def probabilidades(modelo: LogisticRegression, X) -> np.ndarray:
    """Probabilidades con las columnas en el orden fijo de CLASES."""
    p = modelo.predict_proba(X)
    orden = [list(modelo.classes_).index(c) for c in CLASES]
    return p[:, orden]
