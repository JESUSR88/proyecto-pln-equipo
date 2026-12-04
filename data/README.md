# Ficha de datos · OffendES

## Fuente
- **Corpus:** OffendES (Plaza-del-Arco et al., RANLP 2021), usado en la tarea MeOffendEs de IberLEF 2021.
- **Contenido:** comentarios en español de YouTube, Instagram y Twitter dirigidos a 12 influencers de España.
- **Archivos que espera el proyecto** en `data/raw/`: `offendes_train.csv`, `offendes_validation.csv`,
  `offendes_test.csv`, con las columnas `comment_id, comment, influencer, influencer_gender, media, label`.

## Licencia y uso
- Uso exclusivamente académico. **Verificar los términos de uso del corpus** en la publicación original o con sus
  autores antes de redistribuirlo. Por precaución, este repositorio **no incluye** los CSV originales ni los
  procesados (que contienen el texto de los comentarios); se regeneran con `run_all.py`.

## Etiquetas
| Etiqueta | Significado |
|---|---|
| NO | No ofensivo |
| NOE | No ofensivo, con lenguaje soez |
| OFP | Ofensivo dirigido a una persona |
| OFG | Ofensivo dirigido a un grupo |

Los archivos usados no contienen la categoría OFO (ofensivo hacia otro objetivo) descrita en el artículo del corpus.

## Tamaño y distribución
| Archivo original | Comentarios | NO | NOE | OFP | OFG |
|---|---|---|---|---|---|
| train | 16,710 | 79.07 % | 7.39 % | 12.27 % | 1.27 % (212) |
| validation | 100 | 64.0 % | 10.0 % | 22.0 % | 4.0 % (4) |
| test | 13,606 | 70.93 % | 10.32 % | 17.20 % | 1.55 % (211) |

Tras la limpieza y la deduplicación (`results/1_datos/reporte_limpieza.txt`):

| Conjunto | Comentarios | NO | NOE | OFP | OFG |
|---|---|---|---|---|---|
| Práctica (train + validation) | 16,728 | 79.28 % | 7.36 % | 12.07 % | 1.29 % (215) |
| Examen (test oficial, intacto) | 13,606 | 70.93 % | 10.32 % | 17.20 % | 1.55 % (211) |

## Tratamiento de datos personales
- Las menciones a usuarios (`@nombre`) se reemplazan por `@usuario` y los enlaces por `url`.
- El nombre del influencer y su género (`influencer`, `influencer_gender`) se conservan sólo para estratificar las
  particiones y para el análisis de sesgo; no se usan como entrada de los modelos.

- El modelo guardado `models/modelo_sencillo/modelo_sencillo.joblib` conserva el vocabulario del TF-IDF (unigramas y
  bigramas de palabras y fragmentos de 2 a 5 caracteres), no los comentarios completos. Si se prefiere no distribuirlo,
  se regenera con `python src/5_demo/paso7_guardar_modelos.py`.

## Decisiones de preparación
- **Limpieza** (`src/1_datos/limpieza.py`): usuarios → `@usuario`; enlaces → `url`; emojis → palabras en español
  (librería `emoji`); risas → `jaja`; letras repetidas → máximo 2; espacios normalizados.
- **Deduplicación** (`src/1_datos/paso1_limpieza.py`): sólo se quitan comentarios de la práctica (82 en total):
  59 también estaban en el examen, 21 repetidos con la misma etiqueta y 2 repetidos con etiquetas distintas.
  Los 23 duplicados internos del examen se reportan y no se quitan. Lista completa en `data/processed/eliminados.csv`.
- **Particiones** (`src/1_datos/paso2_particiones.py`): la práctica se divide en 5 grupos estratificados por
  clase × influencer (semilla 42); el examen se usa una sola vez. Los identificadores quedan congelados en
  `data/splits/folds.csv`.
- **Casi duplicados:** 111 comentarios del examen (0.82 %; ninguno OFG) se parecen ≥ 0.9 a uno de la práctica.
  No se quitan: la evaluación repite las métricas sin ellos como control.
