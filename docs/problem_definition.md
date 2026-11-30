# Definición del problema

## Contexto

La competición de Kaggle [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) plantea un problema de clasificación binaria: predecir si una transacción con tarjeta de crédito es fraudulenta. La variable objetivo es `is_fraud` (1 = fraude, 0 = legítima).

La plataforma proporciona dos archivos:

| Archivo | Filas | Contenido |
|---|---|---|
| `train.csv` | 699 960 | 24 variables explicativas, el identificador `id` y la variable objetivo `is_fraud`. |
| `test.csv` | 299 984 | Las mismas variables explicativas e `id`, sin la variable objetivo. |

Las clases están desbalanceadas: el 1,67 % de las transacciones de `train.csv` son fraudulentas (11 689 de 699 960).

Los envíos se evalúan con el área bajo la curva ROC (ROC AUC) entre la probabilidad predicha y la variable objetivo observada.

## Criterio de éxito

Quedar en el 20 % superior del leaderboard privado de la competición.

## Enfoque

Antes de modelar se realizará un *data discovery* y un análisis exploratorio de datos (EDA) con dos fines:

- Decidir el preprocesamiento: tratamiento de valores nulos, codificación de variables categóricas y escalado.
- Entender el problema: el efecto del desbalance de clases, las variables que mejor separan el fraude y las posibles fugas de información.

## Objetivo del proyecto

Construir un modelo que genere predicciones para `test.csv` y cumpla el criterio de éxito. El trabajo seguirá estas etapas:

1. *Data discovery* y EDA.
2. Preprocesamiento e ingeniería de variables.
3. Modelado y experimentación con validación cruzada.
4. Evaluación con la métrica oficial.
5. Envío de las predicciones a Kaggle.

Si el resultado no alcanza el 20 % superior, se iterará sobre la ingeniería de variables, los algoritmos, los hiperparámetros o el esquema de validación cruzada.
