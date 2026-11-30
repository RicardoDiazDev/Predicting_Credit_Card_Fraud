# Informe del baseline

**Notebook:** `notebooks/01_Baseline.ipynb`  
**Datos:** `data/raw/train.csv` (699 960 filas, 24 variables predictoras)  
**Objetivo:** `is_fraud` (1 = fraude, 0 = legítima). Fraude: 1,67 % de las transacciones.  
**Métrica principal:** ROC AUC, la métrica oficial de la competición.

## Objetivo

Fijar una referencia mínima con la que comparar los modelos posteriores. No se hizo EDA, ingeniería de variables ni ajuste de hiperparámetros.

## Configuración

| Elemento | Valor |
|---|---|
| Validación | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Variables excluidas | `id` (identificador) y `is_fraud` (objetivo) |
| Numéricas (12) | Imputación con mediana y `StandardScaler` |
| Categóricas (6) y booleanas (6) | Imputación con moda y `OneHotEncoder(handle_unknown='ignore')`. `day_of_week` se trata como categórica. |
| Modelo de referencia | `DummyClassifier(strategy='prior')` |
| Modelo baseline | `LogisticRegression(max_iter=1000, random_state=42)` |

El preprocesamiento va dentro del `Pipeline`, así que se ajusta solo con la parte de entrenamiento de cada pliegue y no hay fuga de información.

## Resultados

### Métrica principal: ROC AUC

| Modelo | Validación (media) | Desv. estándar | Train (media) | Brecha train - validación |
|---|---:|---:|---:|---:|
| DummyClassifier (prior) | 0,5000 | 0,0000 | 0,5000 | 0,0000 |
| Logistic Regression | 0,9419 | 0,0034 | 0,9422 | 0,0003 |

ROC AUC de validación por pliegue:

| Pliegue | DummyClassifier (prior) | Logistic Regression |
|---:|---:|---:|
| 1 | 0,5000 | 0,9412 |
| 2 | 0,5000 | 0,9436 |
| 3 | 0,5000 | 0,9468 |
| 4 | 0,5000 | 0,9416 |
| 5 | 0,5000 | 0,9363 |

ROC AUC out-of-fold sobre todas las filas: 0,9419 para la regresión logística y 0,5000 para el Dummy.

### Métricas secundarias (umbral 0,5)

Media ± desviación estándar en validación. La clase positiva es fraude.

| Modelo | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| DummyClassifier (prior) | 0,9833 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 | 0,0000 ± 0,0000 |
| Logistic Regression | 0,9865 ± 0,0001 | 0,7436 ± 0,0064 | 0,2959 ± 0,0083 | 0,4233 ± 0,0094 |

### Matriz de confusión out-of-fold de la regresión logística (umbral 0,5)

| | Predicho legítima | Predicho fraude |
|---|---:|---:|
| **Real legítima** | 687 079 | 1 192 |
| **Real fraude** | 8 230 | 3 459 |

## Conclusiones

- La regresión logística obtiene un ROC AUC de **0,9419 ± 0,0034**, 0,4419 por encima del Dummy (0,5000). La mejora es mucho mayor que la variación entre pliegues.
- La brecha entre train y validación es de 0,0003, así que el modelo no sobreajusta. Para mejorar hace falta un modelo con más capacidad (no linealidades e interacciones), no más regularización.
- La accuracy no sirve para comparar modelos: el Dummy obtiene 0,9833 sin detectar ningún fraude, y la regresión logística llega a 0,9865.
- Con el umbral de 0,5, la regresión logística detecta 3 459 de 11 689 fraudes (recall 0,2959) y marca como fraude 1 192 de 688 271 transacciones legítimas (precision 0,7436). El recall bajo se debe al umbral y no a la capacidad de ordenar del modelo. Como la competición evalúa probabilidades con ROC AUC, el umbral no afecta al resultado oficial.

## Artefactos guardados

| Archivo | Contenido |
|---|---|
| `models/baseline/logistic_regression_pipeline.joblib` | Pipeline completo (preprocesamiento + regresión logística) entrenado con todo `train.csv` |
| `models/baseline/metadata.json` | Columnas, configuración de validación, métricas y versiones de las librerías |

Versiones usadas: Python 3.13.14, scikit-learn 1.9.1, pandas 3.1.1 y numpy 2.5.5. Para cargar el pipeline conviene usar la misma versión de scikit-learn.

## Siguiente paso

Hacer el EDA para fundamentar las decisiones de preparación. Cualquier modelo posterior debe superar **0,9419 ± 0,0034 de ROC AUC** con los mismos pliegues `cv`.
