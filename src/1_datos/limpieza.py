"""Limpieza del texto (paso 1 de la metodología).

Se aplica igual a todos los comentarios. Produce `texto_limpio`, que usa el modelo sencillo (TF-IDF).
RoBERTuito NO usa esta columna: recibe el texto original y aplica su propio preprocesamiento
(pysentimiento.preprocessing.preprocess_tweet).
"""
import re

import emoji

RE_USUARIO = re.compile(r"@[\w.]+")
RE_URL = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
RE_RISA = re.compile(r"\b(?:[jh][aeiou]){2,}[jh]?\b", flags=re.IGNORECASE)   # jajaja, jejeje, hahaha, jajaj
RE_REPETIDOS = re.compile(r"(\w)\1{2,}")                                      # tequieroooo -> tequieroo
RE_ESPACIOS = re.compile(r"\s+")


def emojis_a_palabras(texto: str) -> str:
    """🤡 -> ' cara de payaso '. Conserva la información del emoji como palabras en español."""
    t = emoji.demojize(texto, language="es", delimiters=(" ", " "))
    # los nombres de emoji vienen con guiones bajos: cara_de_payaso -> cara de payaso
    return re.sub(r"(?<=\w)_(?=\w)", " ", t)


def limpiar(texto: str) -> str:
    t = str(texto)
    t = RE_URL.sub(" url ", t)
    t = RE_USUARIO.sub(" @usuario ", t)
    t = emojis_a_palabras(t)
    t = RE_RISA.sub(" jaja ", t)
    t = RE_REPETIDOS.sub(r"\1\1", t)
    return RE_ESPACIOS.sub(" ", t).strip()


def clave_duplicado(texto_limpio: str) -> str:
    """Clave para detectar duplicados: minúsculas, sin signos de puntuación y espacios normalizados."""
    t = texto_limpio.lower()
    t = re.sub(r"[^\w\s@]", " ", t)
    return RE_ESPACIOS.sub(" ", t).strip()
