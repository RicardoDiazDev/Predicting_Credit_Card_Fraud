# Informe del Experimento 1

**Notebook:** `notebooks/03_Experiment1.ipynb`  
**Datos:** `data/raw/train.csv` (699 960 filas, 24 variables predictoras más `n_risk_flags`)  
**Objetivo:** `is_fraud` (1 = fraude, 0 = legítima). Fraude: 1,67 % de las transacciones.  
**Métrica principal:** ROC AUC, la métrica oficial de la competición. Referencia: **0,9419 ± 0,0034** (regresión logística, `reports/baseline_report.md`).

## Objetivo

Aplicar las decisiones de preparación del EDA (`reports/EDA_reports.md`), entrenar XGBoost, ajustar sus hiperparámetros y compararlo con el baseline usando los mismos pliegues. No se generó ningún envío a Kaggle.

## Configuración

| Elemento | Valor |
|---|---|
| Preparación (reglas fijas) | `prepare_features()` de `src/preprocessing.py`: crea `n_risk_flags` (suma de las 6 booleanas), quita `id` e `is_fraud`, no elimina filas ni recorta outliers, sin `log1p` |
| Preparación (pipeline) | `build_preprocessor(scale_numeric=False)`: mediana en numéricas, moda y one-hot (`handle_unknown='ignore'`) en categóricas, incluida `day_of_week`, y moda en booleanas (0/1) |
| Features tras el pipeline | 61: 13 numéricas, 42 del one-hot y 6 booleanas |
| Validación | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, los mismos pliegues que el baseline |
| Comprobación | `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)`, pliegues que la búsqueda no usó |
| Modelo | `XGBClassifier` (XGBoost 3.4.1), `tree_method='hist'`, `random_state=42` |

Todos los pasos que aprenden de los datos van dentro del `Pipeline`, así que se ajustan solo con la parte de entrenamiento de cada pliegue.

## Resultados

### 1. XGBoost por defecto (sección 07)

| Modelo | Validación (media) | Desv. estándar | Train (media) | Brecha train - validación |
|---|---:|---:|---:|---:|
| XGBoost por defecto (100 árboles, `learning_rate=0.3`, `max_depth=6`) | 0,9269 | 0,0045 | 0,9635 | 0,0366 |

- La validación va de 0,9198 (pliegue 5) a 0,9329 (pliegue 1).
- La brecha de 0,0366 indica que el modelo memoriza parte del entrenamiento.

### 2. Búsqueda de hiperparámetros (sección 08)

`GridSearchCV` con 24 combinaciones × 5 pliegues = 120 ajustes, en 29,6 min.

| Hiperparámetro | Valores probados | Elegido |
|---|---|---:|
| `n_estimators` | 500 | 500 |
| `learning_rate` | 0,05 y 0,1 | 0,1 |
| `max_depth` | 3, 4 y 6 | 3 |
| `min_child_weight` | 1 y 5 | 5 |
| `subsample` | 0,8 y 1,0 | 1,0 |
| `colsample_bytree` | 0,8 | 0,8 |

| Modelo | Validación (media) | Desv. estándar | Train (media) | Brecha train - validación |
|---|---:|---:|---:|---:|
| XGBoost por defecto | 0,9269 | 0,0045 | 0,9635 | 0,0366 |
| Mejor de la grilla | 0,9469 | 0,0031 | 0,9539 | 0,0070 |

- La validación sube 0,020 y la brecha baja de 0,0366 a 0,0070.
- Las 10 mejores combinaciones están entre 0,9464 y 0,9469. Una diferencia de 0,0005 es unas 6 veces menor que la desviación entre pliegues, así que en la práctica están empatadas.
- Ninguna combinación con `max_depth=6` está entre las 10 primeras.
- El ganador usa el `max_depth` más bajo probado (3) y el `learning_rate` más alto (0,1). Fuera de la grilla podría haber algo mejor, aunque el empate sugiere que la ganancia sería pequeña.

### 3. Comprobación con pliegues nuevos (sección 08)

| Modelo | ROC AUC con `cv` | ROC AUC con pliegues nuevos | Desv. estándar | Bajada | Brecha train - validación | Tiempo (25 ajustes) |
|---|---:|---:|---:|---:|---:|---:|
| Por defecto | 0,9269 | 0,9264 | 0,0043 | 0,0004 | 0,0370 | 2,5 min |
| Mejor de la grilla | 0,9469 | 0,9468 | 0,0020 | 0,0001 | 0,0071 | 5,3 min |
| Punto de partida propuesto (`max_depth=4`, `learning_rate=0.05`, `subsample=0.8`) | 0,9467 | 0,9467 | 0,0021 | 0,0000 | 0,0080 | 7,2 min |

- El resultado de la grilla no estaba inflado: el mejor baja solo 0,0001.
- El mejor de la grilla y el punto de partida propuesto están empatados. Se eligió el mejor de la grilla porque es más simple (profundidad 3) y más rápido.

### 4. Modelo final frente al baseline (sección 09)

Media ± desviación en los mismos 5 pliegues `cv`. El baseline se reentrenó con una copia sin entrenar de su pipeline guardado y reproduce el valor guardado (0,9419). Las métricas de umbral usan 0,5.

| Métrica | XGBoost final | Baseline | Diferencia | Pliegues en que gana XGBoost |
|---|---:|---:|---:|---:|
| ROC AUC | 0,9469 ± 0,0031 | 0,9419 ± 0,0034 | +0,0050 | 5 de 5 |
| PR AUC | 0,5075 ± 0,0110 | 0,4896 ± 0,0087 | +0,0178 | 5 de 5 |
| Accuracy | 0,9867 ± 0,0002 | 0,9865 ± 0,0001 | +0,0002 | 4 de 5 |
| Precision | 0,7430 ± 0,0148 | 0,7436 ± 0,0064 | −0,0006 | 3 de 5 |
| Recall | 0,3119 ± 0,0090 | 0,2959 ± 0,0083 | +0,0160 | 5 de 5 |
| F1-score | 0,4393 ± 0,0111 | 0,4233 ± 0,0094 | +0,0160 | 5 de 5 |

ROC AUC de validación por pliegue:

| Pliegue | XGBoost final | Baseline | Diferencia |
|---:|---:|---:|---:|
| 1 | 0,9451 | 0,9412 | +0,0039 |
| 2 | 0,9487 | 0,9436 | +0,0051 |
| 3 | 0,9515 | 0,9468 | +0,0047 |
| 4 | 0,9466 | 0,9416 | +0,0050 |
| 5 | 0,9426 | 0,9363 | +0,0063 |

- La mejora en ROC AUC (+0,0050) es parecida a la desviación entre pliegues, pero XGBoost gana en los 5 pliegues, entre +0,0039 y +0,0063. La mejora es consistente, aunque pequeña.
- PR AUC (0,5075) está unas 30 veces por encima de un modelo aleatorio (0,0167).
- La brecha entre train y validación es 0,0070 en XGBoost y 0,0003 en el baseline.

### 5. Matriz de confusión out-of-fold (umbral 0,5)

| | Predicho legítima | Predicho fraude |
|---|---:|---:|
| **Real legítima** | 687 010 | 1 261 |
| **Real fraude** | 8 043 | 3 646 |

| Modelo | Fraudes detectados | Fraudes no detectados | Legítimas marcadas como fraude |
|---|---:|---:|---:|
| XGBoost final | 3 646 de 11 689 | 8 043 | 1 261 de 688 271 |
| Baseline | 3 459 de 11 689 | 8 230 | 1 192 de 688 271 |

XGBoost detecta 187 fraudes más a cambio de 69 falsas alarmas más. Con el umbral de 0,5, los dos modelos dejan pasar unos 2 de cada 3 fraudes. Eso depende del umbral, no de cómo ordena el modelo, y la competición evalúa probabilidades.

### 6. Dónde falla (recall con umbral 0,5; `n` = fraudes del grupo)

| `n_risk_flags` | n | XGBoost | Baseline |
|---:|---:|---:|---:|
| 0 | 3 870 | 0,100 | 0,087 |
| 1 | 4 981 | 0,285 | 0,260 |
| 2 | 2 082 | 0,577 | 0,567 |
| 3 | 658 | 0,827 | 0,842 |
| 4 | 94 | 0,926 | 0,968 |
| 5 | 4 | 1,000 | 1,000 |

| `auth_method` | n | XGBoost | Baseline |
|---|---:|---:|---:|
| No Authentication | 4 322 | 0,450 | 0,420 |
| 3D Secure | 3 098 | 0,245 | 0,239 |
| OTP | 2 464 | 0,246 | 0,236 |
| PIN | 1 337 | 0,190 | 0,188 |
| Biometric | 468 | 0,173 | 0,152 |

- El 76 % de los fraudes (8 851 de 11 689) tiene 0 o 1 señales activas, y ahí el recall es de 0,100 y 0,285. Es donde está casi todo el error.
- En `merchant_category`, el recall va de 0,249 (Groceries, n = 1 585) a 0,420 (Crypto Exchange, n = 345). XGBoost mejora o empata en las 12 categorías.

### 7. Importancia de features (ganancia, modelo entrenado con todo `train.csv`)

Suma de la importancia por variable original (las columnas del one-hot se suman):

| Variable | Importancia | Variable | Importancia |
|---|---:|---|---:|
| `ip_country_mismatch` | 0,240 | `card_type` | 0,009 |
| `auth_method` | 0,194 | `used_vpn` | 0,003 |
| `cvv_retry_count` | 0,147 | `is_foreign_transaction` | 0,003 |
| `n_risk_flags` | 0,125 | `hours_since_last_txn` | 0,003 |
| `is_new_merchant` | 0,074 | `amount_usd` | 0,003 |
| `merchant_risk_score` | 0,038 | `txn_count_last_24h` | 0,002 |
| `merchant_category` | 0,037 | `account_balance_usd` | 0,002 |
| `velocity_score` | 0,027 | `distance_from_home_km` | 0,002 |
| `billing_shipping_mismatch` | 0,023 | `time_of_day_hour` | 0,002 |
| `device_type` | 0,014 | `card_age_months` | 0,001 |
| `customer_age` | 0,011 | | |
| `channel` | 0,011 | | |
| `day_of_week` | 0,010 | | |
| `prior_disputes` | 0,010 | | |
| `is_ai_generated_scam_attempt` | 0,009 | | |

- Las cuatro primeras reúnen el 66 % de la ganancia. Coinciden con las variables más fuertes del EDA.
- `n_risk_flags`, la feature nueva, queda 4.ª.
- `amount_usd` (0,003) y `hours_since_last_txn` (0,003) apenas se usan, aunque el EDA mostró relaciones no lineales con el fraude (sección 5). `is_foreign_transaction` (0,003) y `used_vpn` (0,003) también quedan bajas, probablemente porque `n_risk_flags` e `ip_country_mismatch` ya resumen su información.
- La importancia por ganancia no indica causalidad, y se reparte entre variables que miden lo mismo.

## Conclusiones

- El modelo final (XGBoost, `max_depth=3`, `learning_rate=0.1`, 500 árboles) obtiene **0,9469 ± 0,0031 de ROC AUC** y supera al baseline en 0,0050, de forma consistente en los 5 pliegues. Con pliegues nuevos obtiene 0,9468 ± 0,0020.
- El ajuste de hiperparámetros fue lo que más aportó dentro de XGBoost: +0,020 sobre el modelo por defecto, sobre todo al reducir el sobreajuste.
- La mejora sobre la regresión logística es pequeña, y las 10 mejores combinaciones de la grilla están empatadas. Las dos cosas sugieren que el límite está en la información de las features, no en el modelo. Es una interpretación de los resultados, no algo comprobado.
- El error se concentra en los fraudes con 0 o 1 señales de alerta: el 76 % de los fraudes, con un recall de 0,10 a 0,29.

## Artefactos guardados

| Ubicación | Contenido |
|---|---|
| `models/experiment1/xgboost_final_pipeline.joblib` | Pipeline completo (preprocesamiento + XGBoost) entrenado con todo `train.csv`. La entrada debe pasar antes por `prepare_features()` |
| `models/experiment1/metadata.json` | Columnas, preparación, hiperparámetros, métricas, comprobación con pliegues nuevos, diferencia con el baseline, versiones e ID de la ejecución de MLflow |
| MLflow, experimento `credit-card-fraud`, ejecución `xgboost_final` (`1f13860e703a4985a041d982b5e81de6`) | Parámetros, métricas por pliegue y out-of-fold, figuras (matriz de confusión, curvas ROC y precision-recall, importancia), tablas, `src/preprocessing.py` y el modelo (`models:/m-6f2f32654f3648fe82e221497c2df7e6`) |

MLflow guarda las ejecuciones en `mlflow.db` y los archivos en `mlartifacts/`, en la raíz del proyecto. Para verlas: `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000` y abrir http://127.0.0.1:5000.

Versiones usadas: Python 3.13.14, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, numpy 2.5.5 y MLflow 3.18.0.

## Limitaciones

- Los hiperparámetros se eligieron con los mismos pliegues `cv` con los que se mide. La comprobación con pliegues nuevos mostró que el optimismo es de 0,0001.
- La grilla es pequeña (24 combinaciones), y el ganador está en el borde de dos hiperparámetros (`max_depth` y `learning_rate`).
- No se guardaron las probabilidades out-of-fold. Sin ellas no se pueden analizar los errores ni probar combinaciones de modelos sin reentrenar.
- No se sabe qué posición del leaderboard corresponde a 0,9469, así que no se puede evaluar todavía el criterio de éxito (20 % superior).
- El desbalance no se compensó (`scale_pos_weight=1`). No afecta a ROC AUC, pero sí a las métricas de umbral.

## Siguiente paso

Hacer un segundo EDA (EDA2) centrado en los fraudes que el modelo no detecta, para encontrar features nuevas. Las features que salgan se evaluarán en experimentos posteriores con los mismos pliegues `cv`, cambiando una cosa a la vez. El objetivo es superar **0,9469 de ROC AUC**.

---

## Datos a contemplar para el EDA2

### Punto de partida

| Dato | Valor | Fuente |
|---|---|---|
| ROC AUC a superar | 0,9469 ± 0,0031 (`cv`); 0,9468 ± 0,0020 (pliegues nuevos) | Secciones 3 y 4 |
| Fraudes con 0 o 1 señales | 8 851 de 11 689 (76 %), recall de 0,100 y 0,285 | Sección 6 |
| Fraudes no detectados (umbral 0,5) | 8 043 de 11 689 | Sección 5 |
| Variables con más ganancia | `ip_country_mismatch`, `auth_method`, `cvv_retry_count` y `n_risk_flags` (66 %) | Sección 7 |
| Variables casi sin uso | `amount_usd`, `hours_since_last_txn`, `account_balance_usd`, `distance_from_home_km`, `card_age_months`, `time_of_day_hour` (≤ 0,003 cada una) | Sección 7 |

### Paso previo: guardar las probabilidades out-of-fold

El EDA2 necesita saber qué fraudes no detecta el modelo. Antes de empezar hay que guardar en `models/experiment1/oof_predictions.csv` las columnas `id`, `is_fraud`, la probabilidad de XGBoost y la del baseline.

- Si el kernel de `03_Experiment1.ipynb` sigue abierto, están en `y_proba_xgb` e `y_proba_lr`.
- Si no, hay que recalcularlas con `cross_validate(..., cv=cv, return_estimator=True, return_indices=True)`, como en la sección 09 (unos 2 minutos para XGBoost y 1 para el baseline).

Con esas probabilidades también se puede probar, sin reentrenar, si el promedio de XGBoost y la regresión logística mejora el ROC AUC. Si mejora en +0,002 o más, combinar modelos distintos (por ejemplo, LightGBM y CatBoost) sería un experimento con buenas razones.

### Preguntas del EDA2, en orden de lo que se espera que aporten

| # | Pregunta | Por qué | Qué mirar | Qué decisión permite |
|---|---|---|---|---|
| 1 | ¿Qué distingue a los fraudes con 0 o 1 señales de las legítimas con 0 o 1 señales? | Es el 76 % de los fraudes y donde está casi todo el error (sección 6) | Distribución y tasa de fraude de cada variable dentro de `n_risk_flags ≤ 1`. Fraudes no detectados frente a detectados. Una variable plana en todo el dataset puede separar dentro de este grupo | Features que ayuden a ese grupo |
| 2 | ¿Aportan ratios o combinaciones que el EDA no probó? | Los árboles de profundidad 3 captan algunas interacciones, pero no aproximan bien un cociente | `amount_usd / account_balance_usd`, `velocity_score` frente a `txn_count_last_24h` (r = 0,621, EDA sección 7), importe según `merchant_category`, `auth_method` × `cvv_retry_count` (EDA sección 7) | Reglas fijas en una función nueva, sin modificar `prepare_features()` |
| 3 | ¿Por qué el modelo apenas usa `amount_usd` y `hours_since_last_txn`? | El EDA mostró relaciones no lineales con el fraude (sección 5), pero su ganancia es ≤ 0,003 (sección 7) | Si su efecto desaparece al controlar por otras variables (por ejemplo, el importe alto se explica por `merchant_category`), o si solo aparece en un rango pequeño | Mantener, transformar o descartar la hipótesis de no linealidad |
| 4 | ¿Lleva información la frecuencia de los valores numéricos? | Los datos de Playground son sintéticos, generados a partir de un dataset original. Es una hipótesis que hay que comprobar | Número de veces que se repite cada valor, decimales y tasa de fraude según esa frecuencia | Features de frecuencia (conteo) |
| 5 | ¿Train y test tienen la misma distribución? | Quedó pendiente en el EDA (Limitaciones). Si difieren, la validación cruzada no anticipa bien la nota de Kaggle | Validación adversaria: un modelo intenta distinguir filas de train y de test. Un ROC AUC cercano a 0,5 indica distribuciones parecidas | Confiar en `cv` o cambiar el esquema de validación |
| 6 | ¿Hay asociación entre las categóricas? | Quedó pendiente en el EDA (Limitaciones) | Tablas cruzadas y V de Cramér, por ejemplo entre `channel` y `device_type` | Combinaciones de categorías o eliminar redundancias. Se espera poco impacto |

Además, conviene revisar en la página de la competición si se menciona el dataset original. En otros Playground, añadirlo al entrenamiento ha ayudado. No se sabe si existe para esta competición.

### Precauciones

- Buscar features mirando todo `train.csv` y luego evaluarlas con los mismos datos puede dar resultados algo optimistas. Para limitarlo, cada feature debe tener una justificación clara y evaluarse en un experimento con los mismos pliegues `cv`, cambiando una cosa a la vez.
- Cualquier cálculo que use el objetivo (por ejemplo, la tasa de fraude por categoría) va dentro del pipeline, nunca en una regla fija.
- Los grupos pequeños se marcan como poco fiables, por ejemplo `n_risk_flags = 4` (94 fraudes) o `cvv_retry_count = 3` (25 filas).
