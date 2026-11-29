# Datos del proyecto

## Descripción general

Este proyecto utiliza el conjunto de datos **OffendES**, empleado para la detección y clasificación de lenguaje ofensivo en comentarios de redes sociales en español.

El conjunto contiene comentarios etiquetados en cuatro categorías:

- **NO:** comentarios no ofensivos.
- **NOE:** comentarios no ofensivos que corresponden a una categoría diferenciada en el conjunto de datos.
- **OFP:** comentarios ofensivos dirigidos a una persona.
- **OFG:** comentarios ofensivos dirigidos a un grupo.

La distribución de estas categorías y su relación con el problema de investigación se describen en las siguientes secciones.

## Particiones originales

El conjunto de datos se encontraba organizado en tres particiones:

| Partición | Registros |
|---|---:|
| Entrenamiento (`train`) | 16,710 |
| Validación (`validation`) | 100 |
| Prueba (`test`) | 13,606 |
| **Total** | **30,416** |

La partición de validación original contenía únicamente 100 registros, por lo que se decidió integrarla al conjunto de desarrollo para disponer de más ejemplos durante el entrenamiento y la selección de modelos.

La partición de prueba se conservó por separado para utilizarla exclusivamente en la evaluación final.

## Preparación de los datos

### Construcción del conjunto de desarrollo

Se integraron las particiones originales de entrenamiento (`train`) y validación (`validation`) para formar un único conjunto de desarrollo de 16,810 registros.

Durante la revisión se identificaron 17 coincidencias exactas de texto entre las particiones originales de entrenamiento y prueba. Estas coincidencias se excluyeron únicamente de la copia del conjunto de desarrollo. Para evitar coincidencias exactas entre ambos conjuntos, estos registros se excluyeron únicamente de la copia de desarrollo.

Como resultado, se obtuvo un conjunto de desarrollo de **16,793 registros**. El conjunto de prueba se mantuvo sin modificaciones, con sus **13,606 registros originales**.

Los conjuntos derivados se almacenaron en formato CSV dentro de `data/processed/`:

- `offendes_desarrollo_sin_duplicados.csv`: conjunto de desarrollo con 16,793 registros.
- `offendes_test_original.csv`: copia del conjunto de prueba original con 13,606 registros.

Los archivos originales no fueron sobrescritos. Los archivos CSV derivados se mantienen fuera del control de versiones de GitHub.


### Distribución de clases del conjunto de desarrollo

Después de la preparación, el conjunto de desarrollo quedó conformado por las siguientes categorías:

| Categoría | Registros | Porcentaje |
|---|---:|---:|
| NO | 13,273 | 79.04 % |
| NOE | 1,241 | 7.39 % |
| OFG | 216 | 1.29 % |
| OFP | 2,063 | 12.28 % |
| **Total** | **16,793** | **100 %** |

Se observa un marcado desequilibrio entre las categorías. En particular, OFG representa solamente el 1.29 % del conjunto de desarrollo, lo que constituye el principal desafío para su identificación.

Esta distribución justifica estudiar el efecto de la ponderación de clases durante el entrenamiento de los modelos.

### Validación cruzada estratificada

Para el desarrollo y la comparación de los modelos se utilizará validación cruzada estratificada de cinco particiones (*Stratified 5-Fold Cross-Validation*).

Este procedimiento divide el conjunto de desarrollo en cinco particiones, procurando conservar en cada una una proporción de categorías similar a la distribución original.

En cada iteración se utilizarán cuatro particiones para el entrenamiento y una para la validación. El procedimiento se repetirá hasta que cada partición haya sido utilizada una vez para validar.

La distribución obtenida para la categoría minoritaria OFG fue:

| Partición | OFG en entrenamiento | OFG en validación |
|---|---:|---:|
| 1 | 173 | 43 |
| 2 | 173 | 43 |
| 3 | 173 | 43 |
| 4 | 173 | 43 |
| 5 | 172 | 44 |

El conjunto de prueba permanecerá reservado para la evaluación final de los modelos y no participará en el entrenamiento ni en la selección de hiperparámetros.