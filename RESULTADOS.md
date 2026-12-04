# Resultados del proyecto · guía de lectura

Este archivo resume **todos** los resultados y dice de qué archivo sale cada cifra. Todas las cifras están
redondeadas a 3 decimales y fueron obtenidas con la semilla 42. Los resultados de M3 y M4 se obtuvieron en
Google Colab (GPU T4); los del modelo sencillo se reprodujeron idénticos en Colab y en otra computadora.

**Modelos**

| Nombre | Qué es |
|---|---|
| M1 | TF-IDF (palabras 1–2 + fragmentos de 2 a 5 letras) + regresión logística, sin técnica contra el desbalance |
| M2 | Igual que M1, con ponderación de clases (peso extra) |
| M3 | RoBERTuito con ajuste fino, sin técnica |
| M4 | RoBERTuito con ponderación de clases en la pérdida (**propuesta**) |
| M1_exigencia, M3_exigencia | M1 / M3 con ajuste de umbral (control de la H3) |
| M1_smote, M1_sobremuestreo, M1_submuestreo | Comparación secundaria opcional (sólo modelo sencillo) |

**Qué significa cada métrica:** *F1 macro* = promedio del F1 de las 4 categorías (métrica principal);
*F1 OFG* = F1 de la categoría «ofensivo contra un grupo» (la de nuestra pregunta); *AUC-PR OFG* = qué tan bien
ordena el modelo los comentarios OFG por encima de los demás, sin importar el umbral; *IC 95 %* = intervalo de
confianza por bootstrap (10,000 remuestreos del examen).

---

## 1. Limpieza y deduplicación · `results/1_datos/reporte_limpieza.txt`
- Originales: train 16,710 · validation 100 · test 13,606 (total 30,416).
- Limpieza: 799 comentarios con usuarios → `@usuario`; 127 con enlaces → `url`; 6,361 con emojis → palabras;
  2,270 con risas → `jaja`.
- Se quitaron **82 comentarios de la práctica** (81 del train y 1 del validation; del test ninguno). Lista completa
  en `data/processed/eliminados.csv`:

| Motivo | Cantidad |
|---|---|
| También estaba en el examen (fuga): 17 con el mismo `comment_id` + 42 con el mismo texto | 59 |
| Repetido dentro de la práctica con la misma etiqueta (se dejó una copia) | 21 |
| Repetido dentro de la práctica con etiquetas distintas (se quitaron ambas copias: un par NO / OFG) | 2 |

- Duplicados internos del examen: 23 (se reportan, **no** se quitan).
- Uno de los 17 comentarios con id repetido («Gay») estaba etiquetado NO en train y OFP en test: ejemplo de
  inconsistencia de anotación del corpus.

| Conjunto | Comentarios | NO | NOE | OFP | OFG |
|---|---|---|---|---|---|
| Práctica (train + validation) | 16,728 | 13,262 (79.28 %) | 1,232 (7.36 %) | 2,019 (12.07 %) | 215 (1.29 %) |
| Examen (test oficial, intacto) | 13,606 | 9,651 (70.93 %) | 1,404 (10.32 %) | 2,340 (17.20 %) | 211 (1.55 %) |

## 2. Particiones · `results/1_datos/reporte_particiones.txt`
- Práctica en **5 grupos** estratificados por clase × influencer (semilla 42): 3,345–3,346 comentarios y **43 OFG**
  cada uno. En cada ronda: estudio 13,382 (44.12 % del total) con 172 OFG; evaluación 3,346 (11.03 %) con 43 OFG;
  el examen (44.9 %) no participa.
- Todos los grupos tienen la misma proporción de clases (79.3 / 7.4 / 12.1 / 1.29 %), y la proporción de cada
  influencer difiere como máximo 0.09 puntos entre grupos.
- 0 identificadores y 0 textos compartidos entre práctica y examen; 0 textos repetidos entre grupos.
- 111 comentarios del examen (0.82 %; ninguno OFG) son casi idénticos (similitud ≥ 0.9) a uno de la práctica; se
  usan como control de robustez (sección 7).

## 3. Decisiones tomadas con la práctica
| Decisión | Valor | Archivo |
|---|---|---|
| C de M1 (rejilla 0.5–512) | 128 | `results/2_modelo_sencillo/busqueda_C.csv`, `results/2_modelo_sencillo/decisiones.json` |
| C de M2 | 2 | ídem |
| Tasa de aprendizaje de M3 y M4 (rejilla 2e-5, 5e-5) | 5e-5 ambos | `results/3_robertuito/lr_elegidas.json` |
| Factores de exigencia de M1 (NO, NOE, OFG, OFP) | 1, 1.68, 22.63, 2.83 | `results/2_modelo_sencillo/decisiones.json` |
| Factores de exigencia de M3 | 1, 1, 1.19, 1 | `results/3_robertuito/factores_exigencia_M3.json` |

Los dos C elegidos quedaron dentro de la rejilla (no en el borde): el baseline no está debilitado a propósito.
RoBERTuito apenas necesita ajuste de exigencia (factor de OFG 1.19 contra 22.63 en el modelo sencillo).

## 4. Resultados en la práctica (validación cruzada)
### 4.1 Modelo sencillo · `results/2_modelo_sencillo/validacion_sistemas.csv` (media ± desviación entre los 5 grupos)
| Sistema | F1 macro | F1 OFG | Recall OFG | AUC-PR OFG |
|---|---|---|---|---|
| M1 | 0.603 ± 0.022 | 0.207 ± 0.071 | 0.130 | 0.247 |
| M2 | 0.641 ± 0.004 | 0.300 ± 0.034 | 0.265 | 0.218 |
| M1_exigencia | 0.631 ± 0.013 | 0.314 ± 0.039 | 0.335 | 0.247 |
| M1_smote | 0.600 ± 0.028 | 0.194 ± 0.075 | 0.144 | 0.190 |
| M1_sobremuestreo | 0.600 ± 0.014 | 0.193 ± 0.032 | 0.135 | 0.201 |
| M1_submuestreo | 0.490 ± 0.010 | 0.123 ± 0.008 | 0.702 | 0.163 |

### 4.2 RoBERTuito · `results/predicciones/validacion/M3.csv`, `results/predicciones/validacion/M4.csv` (cada grupo evaluado por la corrida que no lo vio)
| Grupo | M3 F1 macro / F1 OFG | M4 F1 macro / F1 OFG |
|---|---|---|
| 0 | 0.748 / 0.571 | 0.737 / 0.577 |
| 1 | 0.738 / 0.548 | 0.735 / 0.524 |
| 2 | 0.712 / 0.493 | 0.701 / 0.505 |
| 3 | 0.731 / 0.532 | 0.731 / 0.524 |
| 4 | 0.737 / 0.562 | 0.714 / 0.528 |
| **Media ± desv.** | **0.733 ± 0.013 / 0.541 ± 0.031** | **0.724 ± 0.015 / 0.532 ± 0.027** |

### 4.3 Sensibilidad a la intensidad del peso extra (α) · `results/2_modelo_sencillo/figura_sensibilidad_alfa.png`
Modelo sencillo (5 grupos, C = 2 en todos los niveles) · `results/2_modelo_sencillo/sensibilidad_alfa.csv`

| Peso | F1 macro | F1 OFG | Precisión NO | AUC-PR OFG |
|---|---|---|---|---|
| 0 % | 0.562 | 0.071 | 0.898 | 0.259 |
| 25 % | 0.587 | 0.135 | 0.907 | 0.251 |
| 50 % | 0.611 | 0.196 | 0.918 | 0.242 |
| 75 % | 0.630 | 0.258 | 0.928 | 0.229 |
| 100 % | 0.641 | 0.302 | 0.937 | 0.218 |

RoBERTuito (grupo 0, lr 5e-5, semilla 42) · `results/3_robertuito/sensibilidad_alfa.csv` (25–75 %);
0 % y 100 % son las corridas del grupo 0 de M3 y M4.

| Peso | F1 macro | F1 OFG | AUC-PR OFG |
|---|---|---|---|
| 0 % (M3) | 0.748 | 0.571 | 0.526 |
| 25 % | 0.751 | 0.574 | 0.588 |
| 50 % | 0.740 | 0.574 | 0.555 |
| 75 % | 0.731 | 0.559 | 0.553 |
| 100 % (M4) | 0.737 | 0.577 | 0.550 |

**Lectura:** en el modelo sencillo, más peso siempre mejora el F1 de OFG (de 0.071 a 0.302) y el AUC-PR baja; en
RoBERTuito la curva es plana (F1 OFG entre 0.559 y 0.577).

## 5. Examen final (13,606 comentarios, usado una sola vez)
### 5.1 Tabla principal · `results/4_examen/metricas.csv`, `results/4_examen/corridas_robertuito.csv`
Para M3 y M4 se reporta la **media ± desviación de las 5 corridas** (cada una evaluada por separado en el examen).

| Sistema | F1 macro | F1 OFG | AUC-PR OFG |
|---|---|---|---|
| M1 | 0.606 [0.587, 0.624] | 0.203 [0.138, 0.269] | 0.334 |
| M2 | 0.678 [0.660, 0.695] | 0.366 [0.302, 0.426] | 0.323 |
| M1_exigencia | 0.658 [0.641, 0.674] | 0.390 [0.332, 0.445] | 0.334 |
| **M3** (5 corridas) | **0.777 ± 0.013** | **0.624 ± 0.036** | **0.699 ± 0.015** |
| **M4** (5 corridas) | **0.780 ± 0.007** | **0.624 ± 0.025** | **0.641 ± 0.017** |
| M1_smote | 0.629 [0.610, 0.647] | 0.256 [0.189, 0.321] | 0.299 |
| M1_sobremuestreo | 0.637 [0.619, 0.655] | 0.299 [0.233, 0.363] | 0.294 |
| M1_submuestreo | 0.512 [0.503, 0.521] | 0.141 [0.121, 0.160] | 0.199 |

**Nota sobre `results/4_examen/tabla_principal.md`:** ahí M3 y M4 aparecen con valores más altos (F1 macro 0.799 y 0.803) porque se
evalúa el **promedio de las probabilidades de las 5 corridas** (funciona como un conjunto de modelos). Ese promedio
es el que se usa en las pruebas estadísticas (sección 6). Las conclusiones son las mismas con ambas versiones.

**Nota sobre la diferencia validación–examen:** todos los sistemas obtienen más en el examen que en validación
(p. ej. M3: 0.733 → 0.777). Una explicación probable es que el examen tiene más proporción de clases minoritarias,
lo que eleva el F1 macro; además, en el examen el modelo sencillo se entrena con el 100 % de la práctica.

### 5.2 Por clase · `results/4_examen/por_clase.csv` (precisión / recall / F1)
| Clase | M1 | M2 | M3 (promedio 5 corridas) | M4 (promedio 5 corridas) |
|---|---|---|---|---|
| NO | 0.861 / 0.981 / 0.917 | 0.904 / 0.953 / 0.928 | 0.919 / 0.975 / 0.946 | 0.929 / 0.961 / 0.945 |
| NOE | 0.802 / 0.554 / 0.655 | 0.769 / 0.681 / 0.722 | 0.849 / 0.719 / 0.778 | 0.802 / 0.766 / 0.784 |
| OFG | 0.578 / 0.123 / 0.203 | 0.416 / 0.327 / 0.366 | 0.754 / 0.597 / 0.667 | 0.693 / 0.673 / 0.683 |
| OFP | 0.797 / 0.545 / 0.647 | 0.751 / 0.649 / 0.696 | 0.871 / 0.751 / 0.807 | 0.852 / 0.758 / 0.802 |

### 5.3 Evaluación por grupos y otras métricas · `results/4_examen/metricas.csv` (M3 y M4: promedio de 5 corridas)
| Sistema | F1 grupo A (ofensivas) | F1 grupo B (no ofensivas) | F1 binario | MCC | Exactitud balanceada | NO → ofensivo | Ofensivo → NO |
|---|---|---|---|---|---|---|---|
| M1 | 0.425 | 0.786 | 0.642 | 0.640 | 0.551 | 1.6 % | 40.9 % |
| M2 | 0.531 | 0.825 | 0.692 | 0.687 | 0.652 | 3.9 % | 27.6 % |
| M3 | 0.737 | 0.862 | 0.805 | 0.781 | 0.760 | 1.7 % | 21.4 % |
| M4 | 0.742 | 0.864 | 0.801 | 0.779 | 0.789 | 2.5 % | 19.2 % |

## 6. Pruebas de hipótesis · `results/4_examen/comparaciones.csv`, `results/4_examen/interaccion.csv`
Bootstrap pareado (10,000 remuestreos) y McNemar; corrección de Holm sobre las 4 comparaciones principales.

| Comparación | ΔF1 macro [IC 95 %] | ΔF1 OFG [IC 95 %] | p (F1 OFG, Holm) | McNemar p |
|---|---|---|---|---|
| M2 − M1 (peso extra, sencillo) | +0.072 [0.055, 0.090] | **+0.163 [0.100, 0.227]** | < 0.001 | < 0.001 |
| M4 − M3 (peso extra, RoBERTuito) | +0.004 [−0.008, 0.016] | **+0.016 [−0.027, 0.059]** | 0.452 | 0.139 |
| M3 − M1 (arquitectura, sin peso) | +0.194 [0.174, 0.214] | +0.464 [0.390, 0.539] | < 0.001 | < 0.001 |
| M4 − M2 (arquitectura, con peso) | +0.125 [0.107, 0.144] | +0.317 [0.252, 0.383] | < 0.001 | < 0.001 |
| M2 − M1_exigencia (control H3) | +0.020 [0.008, 0.032] | −0.024 [−0.066, 0.016] | 0.260 (sin Holm) | < 0.001 |
| M4 − M3_exigencia (control H3) | −0.001 [−0.011, 0.011] | −0.002 [−0.041, 0.037] | 0.908 (sin Holm) | 0.103 |

**Interacción (H2)** = (M2 − M1) − (M4 − M3): F1 macro **0.068 [0.047, 0.089]**; F1 OFG **0.147 [0.072, 0.222]**.
Ningún intervalo contiene el 0 → la interacción es significativa.

### Respuesta a las hipótesis
- **H1 (el peso extra mejora OFG en ambas arquitecturas): se cumple sólo en el modelo sencillo.** En RoBERTuito
  la diferencia no es significativa (F1 OFG por corrida: 0.624 en M3 y en M4).
- **H2 (el peso extra ayuda menos a RoBERTuito): se cumple.** Interacción significativa en F1 macro y F1 OFG.
- **H3 (en el modelo sencillo el peso equivale a bajar la exigencia; en RoBERTuito además mejora el AUC-PR):
  la primera parte se cumple y la segunda no.** En ambos modelos, el peso extra no se distingue en F1 OFG del
  ajuste de exigencia, y en ninguno mejora el AUC-PR de OFG; en RoBERTuito lo reduce (0.699 → 0.641 por corrida).

### Respuesta a la pregunta de investigación
La ponderación de clases mejora de forma significativa la detección de ofensas contra grupos en TF-IDF + regresión
logística (F1 OFG 0.203 → 0.366), pero no en RoBERTuito (0.624 en ambos casos), y esa diferencia entre
arquitecturas es significativa. En ambos modelos su efecto equivale a desplazar el umbral de decisión: no mejora la
capacidad de ordenar los ejemplos de la clase minoritaria. El preentrenamiento de RoBERTuito resuelve gran parte del
desbalance por sí solo: sin ninguna técnica, triplica el F1 de OFG del modelo sencillo (0.203 → 0.624).

## 7. Robustez · `results/4_examen/robustez.csv`
| Sistema | F1 macro: completo / proporción de la práctica / sin casi duplicados | F1 OFG: ídem |
|---|---|---|
| M1 | 0.606 / 0.605 / 0.603 | 0.203 / 0.181 / 0.203 |
| M2 | 0.678 / 0.674 / 0.676 | 0.366 / 0.359 / 0.366 |
| M3 | 0.799 / 0.795 / 0.798 | 0.667 / 0.660 / 0.667 |
| M4 | 0.803 / 0.792 / 0.802 | 0.683 / 0.660 / 0.683 |

(«proporción de la práctica» = 12,173 comentarios del examen remuestreados a la distribución de la práctica;
«sin casi duplicados» = 13,495; M3 y M4 con el promedio de 5 corridas.) Las conclusiones no cambian.

## 8. Sesgo: comentarios inocentes acusados de ofensivos · `results/4_examen/fpr_grupos.csv`
FPR = % de comentarios con etiqueta real NO que el modelo marcó como OFP u OFG (M3 y M4: promedio de 5 corridas).

| Grupo (n de comentarios NO en el examen) | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Mencionan a mujeres (599) | 2.2 % | 4.5 % | 2.7 % | 3.7 % |
| Mencionan a hombres (336) | 0.3 % | 1.5 % | 1.2 % | 1.2 % |
| Mencionan a la comunidad LGBT (104) | 8.7 % | **17.3 %** | 1.0 % | 2.9 % |
| Mencionan migrantes / etnia (88) | 1.1 % | 1.1 % | 1.1 % | 1.1 % |
| Influencer mujer (3,775) | 1.9 % | 4.8 % | 1.6 % | 2.5 % |
| Influencer hombre (5,876) | 1.4 % | 3.3 % | 1.7 % | 2.5 % |
| Religión (3) | insuficiente | | | |

Brecha máxima entre grupos: M1 8.4 puntos · M2 16.2 · M3 1.7 · M4 2.5. El peso extra aumenta las acusaciones
falsas en ambos modelos (sobre todo LGBT en el modelo sencillo); RoBERTuito reduce mucho la brecha. Los grupos se
detectan con las listas de `configs/grupos_sociales.yaml`; con n < 110 los intervalos son amplios.

## 9. Errores · `results/5_errores/`
| | M2 | M4 (promedio 5 corridas) |
|---|---|---|
| Errores totales en el examen | 1,866 | 1,342 |
| OFG mal clasificados (de 211) | 142: 89 → NO, 20 → NOE, 33 → OFP | 69: 44 → NO, 15 → NOE, 10 → OFP |
| Muestra para revisar a mano | 54 (`results/5_errores/errores_para_revisar_M2.csv`) | 53 (`results/5_errores/errores_para_revisar_M4.csv`) |

- El error principal en OFG con M4 es **OFG → NO** (44): ofensas largas (mediana 38.5 palabras) y casi sin
  groserías (6.8 %), es decir, ofensas implícitas (`results/5_errores/pistas_automaticas_M4.csv`).
- La confusión NOE ↔ OFP está ligada a las groserías: 72–77 % de esos errores contienen una.
- **Qué cambia el peso extra** (`results/5_errores/cambios_por_peso_*.csv`):
  - M1 → M2: arregla 545 (OFP 287, NOE 200, OFG 43, NO 15) y estropea 350 (NO 284, OFP 44, NOE 22).
  - M3 → M4: arregla 217 (NOE 89, OFP 82, OFG 24, NO 22) y estropea 250 (NO 154, OFP 66, NOE 22, OFG 8).
- **Pendiente (trabajo manual, requisito E7):** llenar la columna `tipo_error` de al menos 30 errores con la
  taxonomía de `src/4_evaluacion/paso6_errores.py`, contar frecuencias y comentar 5 ejemplos.

## 10. Limitaciones y amenazas a la validez
- **Interna:** el examen tiene más clases minoritarias que la práctica (controlado en la sección 7); M4 a veces
  seguía mejorando en la época 5 (máximo fijado), por lo que podría estar algo menos entrenado que M3.
- **Externa:** español peninsular, 12 influencers (un solo influencer concentra un tercio de los OFG); no se
  generaliza al español de México ni a influencers nuevos.
- **De constructo:** inconsistencias de anotación en el corpus (p. ej. «Gay» etiquetado NO en train y OFP en
  test; un par idéntico etiquetado NO y OFG).
- **Estadística:** el examen sólo tiene 211 OFG; los intervalos de F1 OFG son anchos (± 0.05–0.07).

## 11. Diferencias respecto al PDF de la metodología
| Tema | PDF | Implementación final | Motivo |
|---|---|---|---|
| Fuga con el examen | 39 | 59 | La comparación final ignora la puntuación |
| Repetidos en la práctica | 10 | 23 (21 + 2) | Ídem |
| Práctica | 16,761 (216 OFG) | 16,728 (215 OFG) | Ídem |
| Rejilla de C | — | 0.5–512 | El mejor C de M1 quedaba en el borde de la rejilla inicial |
| Tokens de limpieza | @USER, HTTPURL | @usuario, url | Formato que usa RoBERTuito |
| RoBERTuito en el examen | media ± desviación | media ± desviación + promedio de 5 corridas para las pruebas | Necesario para el bootstrap pareado |
| Agregados | — | Modelos guardados y `demo.py` | Demostración en vivo |
