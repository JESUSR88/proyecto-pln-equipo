# ¿Cómo detectar los insultos que casi nunca aparecen? · OffendES

Proyecto final de Procesamiento de Lenguaje Natural (UPIIT–IPN, 2026).

## Pregunta de investigación

¿En qué medida la ponderación de clases (dar peso extra a las categorías con pocos ejemplos) mejora la identificación
de las categorías minoritarias de lenguaje ofensivo en OffendES? ¿Su efecto difiere entre un clasificador TF-IDF y
RoBERTuito, y es atribuible a algo más que a un desplazamiento del umbral de decisión?

La categoría de interés es OFG (ofensas dirigidas a un grupo), que representa solo el 1.3 % de los comentarios.

**Antecedente:** Navarrón García, M. y Segura Bedmar, I. (2021). *Detecting Offensiveness in Social Network Comments*.
IberLEF 2021. <https://ceur-ws.org/Vol-2943/meoffendes_paper7.pdf>

## Modelos

| Nombre | Qué es |
|---|---|
| M1 | TF-IDF (palabras 1–2 + caracteres 2–5) + regresión logística, sin técnica (línea base) |
| M2 | M1 con ponderación de clases (`class_weight`) |
| M3 | RoBERTuito (`pysentimiento/robertuito-base-uncased`) con ajuste fino, sin técnica |
| M4 | RoBERTuito con ponderación de clases en la pérdida (propuesta) |
| M1_exigencia, M3_exigencia | M1 y M3 con ajuste de umbral por clase (control para la H3) |
| M1_smote, M1_sobremuestreo, M1_submuestreo | Comparación secundaria opcional con técnicas de remuestreo |

## Estructura del repositorio

```text
proyecto-pln-equipo/
├── README.md, RESULTADOS.md   ← leer primero RESULTADOS.md
├── run_all.py                 ejecuta todo en orden (guarda results/registro_ejecucion.txt)
├── demo.py                    demostración con un comentario nuevo
├── requirements.txt           librerías del modelo sencillo (CPU)
├── requirements-robertuito.txt  librerías extra para RoBERTuito (GPU)
├── configs/
│   ├── config.yaml            todas las decisiones y todas las rutas
│   └── grupos_sociales.yaml   listas de palabras para la tasa de falsos positivos por grupo
├── data/
│   ├── README.md              ficha de los datos
│   ├── raw/                   aquí se colocan los 3 CSV originales de OffendES (no se incluyen)
│   ├── processed/             datos limpios y particionados (se generan; no se incluyen)
│   └── splits/folds.csv       particiones congeladas (solo identificadores)
├── src/
│   ├── comun/                 utilidades.py (rutas), metricas.py, umbral.py
│   ├── 1_datos/               limpieza.py · paso1_limpieza.py · paso2_particiones.py
│   ├── 2_modelo_sencillo/     modelo_sencillo.py · paso3_modelo_sencillo.py         (M1, M2)
│   ├── 3_robertuito/          modelo_robertuito.py · paso4_robertuito.py            (M3, M4; GPU)
│   ├── 4_evaluacion/          paso5_evaluacion.py · paso6_errores.py
│   └── 5_demo/                paso7_guardar_modelos.py
├── notebooks/
│   └── colab_proyecto_completo.ipynb   para ejecutar RoBERTuito en Google Colab
├── models/
│   ├── modelo_sencillo/modelo_sencillo.joblib   M1 y M2
│   └── robertuito_M4/         configuración y tokenizador de M4 (los pesos no se incluyen; ver abajo)
└── results/
    ├── 1_datos/               reportes de limpieza y de particiones
    ├── 2_modelo_sencillo/     búsqueda de C, resultados en la práctica, sensibilidad α, decisiones
    ├── 3_robertuito/          tasas de aprendizaje elegidas, factores de exigencia de M3, sensibilidad α
    ├── 4_examen/              métricas, comparaciones, interacción, robustez, FPR por grupo, tabla principal
    ├── 5_errores/             matrices de confusión y pistas automáticas de los errores
    └── predicciones/
        ├── validacion/        una predicción por sistema (M1.csv, M2.csv, ...)
        └── examen/            una predicción por sistema y por corrida (M4_corrida0.csv, ...)
```

Cada script tiene un número (`paso1` … `paso7`) que indica el orden en que se ejecuta. Todas las rutas se definen en un
solo lugar: `configs/config.yaml` (secciones `rutas` y `carpetas_resultados`).

## Archivos que no están en el repositorio

| Qué | Por qué | Cómo obtenerlo |
|---|---|---|
| Los 3 CSV de OffendES (`data/raw/`) | Contienen el texto de los comentarios y su redistribución depende de la licencia del corpus (ver `data/README.md`) | Obtenerlos de la fuente original del corpus y copiarlos en `data/raw/` |
| Datos procesados (`data/processed/`) | Se generan | `python run_all.py` los crea en el primer paso |
| Pesos de M4 (`models/robertuito_M4/model.safetensors`, 435 MB) | Superan el límite de 100 MB de GitHub | Copiar `model.safetensors` de la carpeta `models/M4` del Drive del equipo dentro de `models/robertuito_M4/` (los demás archivos de M4 ya vienen), o regenerarlo con `python src/5_demo/paso7_guardar_modelos.py --robertuito` (GPU, ≈ 10 min). Detalles en `models/robertuito_M4/LEEME.txt`. Sin él, la demostración muestra solo M1 y M2 |
| Corridas de RoBERTuito (`results/3_robertuito/corridas/*.npz`) | Archivos intermedios | No hacen falta para evaluar: sus predicciones ya están en `results/predicciones/`. Se regeneran con `python src/3_robertuito/paso4_robertuito.py` (GPU) |
| Errores con texto (`results/5_errores/errores_para_revisar_*.csv` y `cambios_por_peso_*.csv`) | Contienen comentarios del corpus | `python src/4_evaluacion/paso6_errores.py --sistema M2` (o `M4`) |

## Cómo ejecutar

1. Copiar `offendes_train.csv`, `offendes_validation.csv` y `offendes_test.csv` en `data/raw/`.
2. `pip install -r requirements.txt` (Python 3.11 o superior).
3. Modelo sencillo, evaluación y errores (CPU, ≈ 8–10 min):
   ```
   python run_all.py
   ```
4. RoBERTuito (GPU): abrir `notebooks/colab_proyecto_completo.ipynb` en Google Colab con GPU T4 y ejecutar las celdas
   (≈ 3–4 horas; se puede interrumpir y reanudar). La última celda vuelve a evaluar todos los sistemas.

También se puede correr cada paso por separado (siempre desde la carpeta principal):

| Paso | Comando | Salidas principales |
|---|---|---|
| 1 · Limpieza y duplicados | `python src/1_datos/paso1_limpieza.py` | `data/processed/offendes_limpio.csv`, `eliminados.csv`, `results/1_datos/reporte_limpieza.txt` |
| 2 · Particiones | `python src/1_datos/paso2_particiones.py` | `data/processed/offendes_particionado.csv`, `data/splits/folds.csv`, `results/1_datos/reporte_particiones.txt` |
| 3 · Modelo sencillo (M1, M2) | `python src/2_modelo_sencillo/paso3_modelo_sencillo.py` | `results/2_modelo_sencillo/`, `results/predicciones/` |
| 4 · RoBERTuito (M3, M4) | `python src/3_robertuito/paso4_robertuito.py` (GPU) | `results/3_robertuito/`, `results/predicciones/` |
| 5 · Examen y estadística | `python src/4_evaluacion/paso5_evaluacion.py` | `results/4_examen/` |
| 6 · Errores y sesgos | `python src/4_evaluacion/paso6_errores.py --sistema M4` (o `M2`) | `results/5_errores/` |
| 7 · Modelos para la demostración | `python src/5_demo/paso7_guardar_modelos.py` (`--robertuito` para M4, GPU) | `models/` |
| Demostración | `python demo.py "comentario nuevo"` | predicción de cada modelo en pantalla |

## Protocolo (resumen)

- La práctica (train + validation, 16,728 comentarios) se divide en 5 grupos estratificados por clase × influencer, con
  semilla 42. El examen es el test oficial (13,606), se mantiene intacto y se usa una sola vez.
- Todas las decisiones (C, tasa de aprendizaje, factores de exigencia, intensidad del peso) se toman con validación
  cruzada en la práctica. La búsqueda de hiperparámetros es la misma para los sistemas con y sin peso.
- Métrica principal: F1 macro. Además: F1 de OFG, evaluación por grupos (A ofensivas / B no ofensivas / binario), tasas de
  cruce, MCC, exactitud balanceada, AUC-PR por clase y tasa de falsos positivos por grupo social con intervalo de Wilson.
- Variabilidad: RoBERTuito con 5 corridas (semilla 42 + grupo) → media ± desviación; todos los sistemas con bootstrap de
  10,000 remuestreos del examen. Comparaciones: bootstrap pareado de ΔF1 y McNemar, con corrección de Holm; efecto de
  interacción (M2 − M1) − (M4 − M3).
- Sensibilidad: intensidad del peso extra α ∈ {0, 0.25, 0.5, 0.75, 1}, con w_c = (N / (K·n_c))^α.
- Robustez: examen remuestreado a la proporción de la práctica y examen sin casi duplicados.

## Resultados

Ver **[`RESULTADOS.md`](RESULTADOS.md)**: tablas finales, pruebas de hipótesis, sensibilidad, robustez, sesgo y errores,
con el archivo de origen de cada cifra.

## Análisis de errores (trabajo manual)

`python src/4_evaluacion/paso6_errores.py` genera `results/5_errores/errores_para_revisar_<sistema>.csv` con al menos 40
errores y la columna `tipo_error` vacía. Se clasifican a mano con la taxonomía descrita en el propio script y se eligen
5 ejemplos para comentar. Estos archivos contienen texto del corpus y por eso no se incluyen en el repositorio.

## Integrantes y contribuciones

| Integrante | Pasos | Aportes principales |
|---|---|---|
| Jesús Pérez Vázquez | 1 y 2 | Limpieza, deduplicación y particiones; configuración del proyecto y estructura del repositorio |
| Hania Guadalupe García Soria | 3 y 4 | Modelo sencillo (M1, M2) y RoBERTuito (M3, M4) |
| Diana Laura Cote Carrillo | 5, 6 y 7 | Evaluación y estadística, análisis de errores, modelos para la demostración y resumen de resultados |
