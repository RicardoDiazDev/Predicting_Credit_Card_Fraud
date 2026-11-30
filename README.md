# Predicting Credit Card Fraud

Proyecto de Machine Learning para la competición de Kaggle [Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): predecir si una transacción con tarjeta de crédito es fraudulenta (`is_fraud`: 1 = fraude, 0 = legítima).

- **Métrica oficial:** ROC AUC entre la probabilidad predicha y el objetivo.
- **Criterio de éxito:** quedar en el 20 % superior del leaderboard privado.
- Definición completa del problema: [`docs/problem_definition.md`](docs/problem_definition.md).

## Datos

| Archivo | Filas | Contenido |
|---|---:|---|
| `data/raw/train.csv` | 699 960 | `id`, 24 variables explicativas y `is_fraud` |
| `data/raw/test.csv` | 299 984 | `id` y las mismas 24 variables, sin `is_fraud` |
| `data/raw/credit_card_fraud_2026.csv` | 20 000 | Dataset original, con las mismas columnas |
| `data/processed/train_plus_original.csv` | — | Unión de train y el original, con la columna `source` (creado en `04_EDA2.ipynb`) |

- Las 24 variables son 13 numéricas, 5 categóricas y 6 booleanas.
- No hay valores faltantes ni filas duplicadas en train ni en test.
- Las clases están desbalanceadas: el 1,67 % de las filas de train son fraude (11 689 de 699 960).

El diccionario de variables está en [`reports/data_loading_report.md`](reports/data_loading_report.md).

### Descargar los datos

Los datos y los modelos no se suben al repositorio (ver `.gitignore`). Para reproducir el proyecto:

1. Descarga `train.csv` y `test.csv` desde la página de datos de la competición: <https://www.kaggle.com/competitions/playground-series-s6e11/data>. Hace falta una cuenta de Kaggle y aceptar las reglas de la competición.
2. Copia los archivos en `data/raw/`.
3. Descarga el dataset original, `credit_card_fraud_2026.csv`, desde <https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026> y cópialo también en `data/raw/`.
4. `data/processed/train_plus_original.csv` se genera al ejecutar `notebooks/04_EDA2.ipynb` a partir de `train.csv` y del dataset original. Solo se usa en el EDA2, el Experimento 2 y el EDA3. El modelo final no lo necesita.

## Resultados

Todos los modelos se comparan con los mismos pliegues: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Una mejora se considera real si la diferencia media es positiva y gana en al menos 4 de los 5 pliegues.

| Etapa | Modelo | ROC AUC (validación cruzada) | Kaggle |
|---|---|---:|---:|
| Baseline | Regresión logística | 0,9419 ± 0,0034 | — |
| Experimento 1 | XGBoost ajustado con `GridSearchCV` | 0,9469 ± 0,0031 | 0,94707 (puesto 2 184 de 3 274) |
| Experimento 2 | XGBoost + regresión logística (mejor peso 0,9) | 0,9470 ± 0,0034 | — |
| Experimento 3 | XGBoost + codificación por objetivo de `customer_age` | **0,9474 ± 0,0031** | 0,94707 |
| Experimento 4 | CatBoost ajustado | 0,9464 ± 0,0034 | 0,9469 |
| Experimento 4 | Promedio de rangos Exp. 3 + CatBoost ajustado | 0,9476 | — |

El Experimento 3 mejora al Experimento 1 en +0,0005 en validación cruzada, pero los dos obtienen la misma nota en Kaggle (0,94707). Los envíos de XGBoost están en `submissions/03_xgboost_tuned.csv` (Experimento 1) y `submissions/08_xgboost_age_encoding.csv` (Experimento 3).

## Recorrido del proyecto

| Notebook | Qué hace | Resultado principal |
|---|---|---|
| `00_Data_loading.ipynb` | Carga y revisión inicial de train y test | Datos limpios. Informe en `reports/data_loading_report.md` |
| `01_Baseline.ipynb` | `DummyClassifier` y regresión logística | ROC AUC 0,9419. Informe en `reports/baseline_report.md` |
| `02_EDA.ipynb` | Análisis exploratorio | Variables con más señal: `cvv_retry_count`, `auth_method`, las booleanas de alerta, `merchant_risk_score` y `velocity_score`. Se propone `n_risk_flags` (suma de las 6 booleanas). Informe en `reports/EDA_reports.md` |
| `03_Experiment1.ipynb` | XGBoost con `src/preprocessing.py` y búsqueda de hiperparámetros | 0,9469. Elegidos `max_depth=3`, `learning_rate=0.1`, 500 árboles, `min_child_weight=5`, `colsample_bytree=0.8`. Informe en `reports/experiment1_report.md` |
| `04_EDA2.ipynb` | Errores del Experimento 1, frecuencias, ratios y dataset original | El modelo ya aprovecha casi toda la información de las columnas. Los ratios se descartan |
| `05_Experiment2.ipynb` | Combinar XGBoost con regresión logística y añadir el dataset original | Empate (+0,0001). Añadir el original da −0,0002. Ambas ideas se descartan |
| `06_EDA3.ipynb` | Búsqueda de interacciones y del efecto de la edad exacta | Dos features candidatas: `insistencia` y la codificación por objetivo de `customer_age`. Informe en `reports/EDA3_report.md` |
| `07_Experiment3.ipynb` | XGBoost con `src/preprocessing_v2.py`, probando cada feature nueva | La edad codificada gana en 5 de 5 pliegues (0,9474). `insistencia` no aporta (0,9468) |
| `08_Submission_Experiment3.ipynb` | Envío a Kaggle con el modelo del Experimento 3 | `submissions/08_xgboost_age_encoding.csv` |
| `09_Experiment4.ipynb` | LightGBM, CatBoost por defecto y CatBoost ajustado | Ninguno supera al Experimento 3 por sí solo. El promedio con CatBoost ajustado da +0,0003 (gana en 4 de 5 pliegues) |

Hay informe en `reports/` para la carga de datos, el baseline, el EDA, el Experimento 1 y el EDA3. Para el EDA2 y los Experimentos 2, 3 y 4, los resultados están en los propios notebooks y en `models/*/metadata.json`.

## Estructura

```
├── data/
│   ├── raw/            # Datos originales de Kaggle y dataset original
│   ├── interim/        # Datos intermedios (vacío)
│   └── processed/      # train_plus_original.csv
├── docs/               # Definición del problema
├── notebooks/          # Notebooks 00 a 09 y guías en instrucctions/
├── src/
│   ├── data_loading.py      # Carga de CSV, perfil de los datos e informe de carga
│   ├── preprocessing.py     # v1: prepare_features() y build_preprocessor()
│   ├── preprocessing_v2.py  # v2: añade InsistenciaFeature y TargetEncoder de customer_age
│   └── submission.py        # create_submission(): escribe el CSV de envío
├── models/             # Pipelines .joblib, metadata.json y predicciones out-of-fold
├── reports/            # Informes en Markdown de cada etapa
├── submissions/        # Archivos enviados a Kaggle
├── scripts/nb.py       # Utilidad para leer y editar notebooks desde la terminal
├── tests/              # Test que comprueba el informe de carga frente a los CSV
├── mlflow.db, mlartifacts/  # Registro local de MLflow
├── requirements.txt
└── pyproject.toml
```

### Preprocesamiento

- **v1 (`src/preprocessing.py`):** `prepare_features()` crea `n_risk_flags`, quita `id` e `is_fraud` y pasa las booleanas a 0/1. Opcionalmente aplica `log1p` a `amount_usd` y `account_balance_usd` (solo modelos lineales). `build_preprocessor()` imputa (mediana o moda), aplica one-hot a las categóricas (incluida `day_of_week`) y escala solo si `scale_numeric=True`.
- **v2 (`src/preprocessing_v2.py`):** mismas reglas que v1, y también quita `source`. Añade dos opciones dentro del pipeline: `add_insistencia` (`velocity_score` menos la mediana de su grupo de actividad) y `add_age_target` (`TargetEncoder` de `customer_age` con validación cruzada interna).

v1 no se modificó, así que el modelo del Experimento 1 sigue funcionando.

### Modelos guardados

| Carpeta | Contenido |
|---|---|
| `models/baseline/` | Pipeline de regresión logística y `metadata.json` |
| `models/experiment1/` | Pipeline de XGBoost (preprocesamiento v1) y `metadata.json` |
| `models/experiment2/` | `oof_predictions.csv` |
| `models/experiment3/` | Pipeline de XGBoost (preprocesamiento v2 con la edad codificada) y `metadata.json` |
| `models/experiment4/` | `oof_predictions.csv` y `oof_catboost_tuned.csv` |

Los pipelines esperan la entrada ya pasada por `prepare_features()` del módulo correspondiente. El del Experimento 3 necesita poder importar `src/preprocessing_v2.py`.

## Instalación

Requiere Python 3.13 o superior.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Versiones usadas en los experimentos: Python 3.13.14, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, numpy 2.5.5 y MLflow 3.18.0. Para cargar los `.joblib` conviene usar la misma versión de scikit-learn.

## Uso

Los notebooks se ejecutan en orden desde la carpeta `notebooks/`. Los CSV de Kaggle deben estar en `data/raw/`.

Ejecutar los tests:

```powershell
pytest
```

Ver las ejecuciones registradas en MLflow:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

y abrir http://127.0.0.1:5000. El experimento se llama `credit-card-fraud`.

## Conclusiones y limitaciones

- La mejor nota en Kaggle es 0,94707 (puesto 2 184 de 3 274), con XGBoost ajustado. No se alcanzó el criterio del 20 % superior. Es mi primer proyecto de Machine Learning.
- La mejora del Experimento 3 sobre el Experimento 1 (+0,0005) es del tamaño del ruido entre pliegues, y en Kaggle no se notó.
- CatBoost ajustado (0,9469 en Kaggle) no superó a XGBoost.
- No hay informes en `reports/` para el EDA2 ni para los Experimentos 2, 3 y 4.

## Licencia

El código de este proyecto se publica con la licencia MIT. Ver [`LICENSE`](LICENSE). Los datos de la competición no están incluidos y siguen las reglas de Kaggle.

## Cita de la competición

```bibtex
@misc{playground-series-s6e11,
    author = {Yao Yan, Walter Reade, Elizabeth Park},
    title = {Predicting Credit Card Fraud},
    year = {2026},
    howpublished = {\url{https://www.kaggle.com/competitions/playground-series-s6e11}},
    note = {Kaggle}
}
```
