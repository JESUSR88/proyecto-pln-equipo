# Detección de lenguaje ofensivo en comentarios de redes sociales

## Descripción del proyecto

Proyecto académico de Procesamiento de Lenguaje Natural enfocado en la detección y clasificación de lenguaje ofensivo en comentarios de redes sociales, utilizando el conjunto de datos OffendES. El trabajo estudia el efecto de la ponderación de clases para mejorar la identificación de categorías minoritarias, comparando un clasificador tradicional basado en TF-IDF y Regresión Logística con un modelo Transformer denominado RoBERTuito.

## Problema de investigación

La detección automática de lenguaje ofensivo presenta dificultades cuando las categorías que se desean identificar tienen una cantidad considerablemente menor de ejemplos que las demás. En particular, las ofensas dirigidas a grupos (OFG) constituyen una categoría minoritaria cuya identificación resulta relevante, pero representa un desafío para los modelos de clasificación debido al desbalance de clases.

Ante esta situación, el proyecto busca analizar en qué medida la ponderación de clases puede mejorar la identificación de estas categorías minoritarias y si su efecto varía entre un modelo tradicional y uno basado en Transformers.

## Objetivo general

Evaluar el efecto de la ponderación de clases en la detección de categorías minoritarias de lenguaje ofensivo en el conjunto de datos OffendES, mediante la comparación de un modelo tradicional basado en TF-IDF y Regresión Logística con un modelo Transformer (RoBERTuito), considerando tanto el desempeño general de clasificación como la capacidad de identificar las categorías menos representadas.

## Artículo de referencia

El proyecto toma como antecedente el trabajo *Detecting Offensiveness in Social Network Comments*, de Marta Navarrón García e Isabel Segura Bedmar (2021), en el que se estudia la detección automática de lenguaje ofensivo en comentarios de redes sociales mediante diferentes enfoques de clasificación.

**Referencia:** Navarrón García, M., & Segura Bedmar, I. (2021). *Detecting Offensiveness in Social Network Comments*. IberLEF 2021.

**Documento original:** https://ceur-ws.org/Vol-2943/meoffendes_paper7.pdf

## Metodología general

El estudio contempla la comparación de cuatro configuraciones experimentales:

1. **TF-IDF + Regresión Logística:** modelo tradicional sin ponderación de clases.
2. **TF-IDF + Regresión Logística con ponderación de clases:** configuración que incorpora pesos para atender el desbalance entre categorías.
3. **RoBERTuito:** modelo Transformer sin ponderación de clases.
4. **RoBERTuito con ponderación de clases:** configuración que incorpora pesos para evaluar su efecto sobre la clasificación.

La comparación permitirá analizar el comportamiento de ambos enfoques y determinar si la ponderación de clases contribuye a mejorar la identificación de las categorías minoritarias, particularmente las ofensas dirigidas a grupos (OFG).

## Conjunto de datos

El proyecto utiliza el conjunto de datos **OffendES**, compuesto por comentarios en español de redes sociales anotados de acuerdo con distintas categorías relacionadas con la presencia y el tipo de lenguaje ofensivo.

El estudio presta especial atención a las ofensas dirigidas a grupos (OFG), debido a su menor representación dentro del conjunto de datos y a la dificultad que implica su identificación automática.

Durante el desarrollo se realizará una revisión y preparación de los datos para garantizar la consistencia de las etiquetas, controlar posibles registros duplicados y conservar una separación adecuada entre los conjuntos de entrenamiento, validación y prueba.

La distribución de las categorías y las características de las particiones se documentarán con mayor detalle en la documentación experimental del proyecto.

## Estructura del repositorio

El proyecto se organiza en los siguientes directorios y archivos:

```text
proyecto-pln-equipo/
│
├── configs/        # Archivos de configuración
├── data/           # Información y documentación de los datos
├── notebooks/      # Cuadernos de experimentación
├── results/        # Resultados de los experimentos
├── src/            # Código fuente del proyecto
│
├── requirements.txt
├── run_all.py
├── .gitignore
└── README.md
```

Esta estructura permite separar los datos, el código, las configuraciones, los experimentos y sus resultados, facilitando la organización y reproducibilidad del trabajo.

## Integrantes del equipo

- Diana Laura Cote Carrillo
- Hania Guadalupe García Soria
- Jesús Pérez Vázquez