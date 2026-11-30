# Informe del EDA3

**Notebook:** `notebooks/06_EDA3.ipynb`  
**Datos:** `data/processed/train_plus_original.csv` (unión de `data/raw/train.csv` y `data/raw/credit_card_fraud_2026.csv`, con la columna `source`) y `data/raw/test.csv` (299 984 filas)  
**Filas analizadas:** las 699 960 de train (`source == "train"`). Fraude: 1,67 %.  
**Referencia a superar:** XGBoost del Experimento 1, **0,9469 ± 0,0031** de ROC AUC en validación cruzada y **0,94707** en Kaggle (puesto 2 184 de 3 274). El primero del leaderboard tiene 0,97051.

## Objetivo

Encontrar información que el modelo del Experimento 1 no usa, mirando solo los datos, sin modelo. El EDA2 no encontró nada nuevo en las variables sueltas, las frecuencias ni los ratios. El punto de partida son las dos reglas del EDA1: `day_of_week` como categórica y `n_risk_flags`.

## Método

- **Solo train:** test se genera igual que train, no como el original. El original se usa solo para comparar.
- **Dos mitades al azar** (A y B, estratificadas, `random_state=42`): un patrón solo cuenta si aparece en las dos.
- **Tasa esperada:** en una combinación de dos variables, tasa base × efecto de cada una. `obs_vs_expected` lejos de 1 indica un efecto que las variables sueltas no explican.
- **Criterios de un hallazgo:** n ≥ 1 000, la tasa se aleja de la esperada, aparece en A y en B, y su distribución en test es parecida a la de train.

## 1. Las dos fuentes no se comportan igual (sección 03)

| `n_risk_flags` | Fraude en train | Fraude en el original |
|---:|---:|---:|
| 0 | 0,70 % | 0,46 % |
| 1 | 3,61 % | 1,98 % |
| 2 | 18,18 % | 6,88 % |
| 3 | 51,89 % | 24,53 % |

El original tiene mucho menos fraude con las mismas señales. Junto con el −0,0002 del Experimento 2, esto confirma que no conviene mezclarlo con train como filas extra.

## 2. `cvv_retry_count` × `customer_age` (sección 05): descartada

La hipótesis era que a los mayores les cuesta más escribir el CVV, así que sus reintentos serían menos sospechosos.

- Los reintentos casi no suben con la edad: 7,48 % de las filas en ≤25 años y 8,75 % en >65. En test, 7,72 % y 8,74 %.
- En todos los grupos con n ≥ 1 000, `obs_vs_expected` está entre 0,95 y 1,14. La edad y los reintentos actúan por separado.
- Los mayores con reintentos tienen **más** fraude: 2,61 % en ≤25 años y 14,97 % en >65.

## 3. Insistencia (sección 06): funciona

**Definición:** `insistencia = velocity_score − mediana de velocity_score de las filas con el mismo txn_count_last_24h y el mismo quintil de hours_since_last_txn`. La mediana no usa `is_fraud`.

| Prueba | Resultado |
|---|---|
| Con la misma actividad, ¿los fraudes tienen más velocidad? | Sí. La mediana es entre 3,1 y 12,1 puntos mayor en cada valor de `txn_count_last_24h` con n ≥ 1 000, y entre 6,4 y 7,3 puntos mayor en cada quintil de horas |
| Tasa por decil | Sube de forma continua del 0,52 % al 4,12 %, igual en A y B |
| **Con la misma `velocity_score`** | En el quintil de velocidad más alto, del 2,33 % (insistencia baja) al 5,85 % (alta). Quintil 4: del 1,60 % al 2,71 %. En el quintil 1 casi no cambia |
| Filas con 0 o 1 señales | En el quintil de velocidad más alto, del 1,75 % al 4,64 % |
| Train frente a test | Cada decil tiene alrededor del 10 % de las filas en los dos |

Una velocidad alta con pocas transacciones es más sospechosa que la misma velocidad con muchas. El EDA2 probó dos cocientes parecidos (`velocity_per_txn` y `txn_per_hour_gap`) y el modelo ya tenía esa información, así que esta feature hay que confirmarla con el modelo.

## 4. Reintentos × tiempo desde la última transacción (sección 06, paso 4): descartada

En los grupos con n ≥ 1 000, `obs_vs_expected` está entre 0,95 y 1,05.

## 5. `customer_age` alrededor de los 60 años (sección 07): sin escalón

- Entre los 55 y los 61 años la tasa está entre 1,31 % y 2,02 %. El salto calculado a los 60 es de −0,01 puntos.
- `age_60_plus` separa (1,24 % frente a 2,42 %), pero es una versión gruesa de la edad, que el modelo ya tiene.
- Al cruzar 60+ con el resto de variables, `obs_vs_expected` está entre 0,84 y 1,17.
- La edad separa también en las filas con 0 o 1 señales: del 0,31 % (≤25 años) al 2,05 % (>65).

## 6. Edad exacta (sección 08): funciona

**La distribución de edades de train es irregular y test la copia.** Algunas edades tienen muy pocas filas (30 años: 1 370; 36: 2 004; 25: 3 286) y otras el doble que sus vecinas (21 años: 15 163). La correlación de esas subidas y bajadas entre train y test es 0,999. En el original la distribución es casi plana (269 a 356 filas por edad), así que la forma viene del generador de la competencia.

**Cada edad tiene su propia tasa de fraude, y coincide en las dos mitades:**

| Edad | Filas | Fraude | Mitad A | Mitad B |
|---:|---:|---:|---:|---:|
| 30 | 1 370 | 0,00 % | 0,00 % | 0,00 % |
| 32 | 3 761 | 0,03 % | 0,00 % | 0,05 % |
| 36 | 2 004 | 3,09 % | 2,87 % | 3,33 % |
| 39 | 5 816 | 2,85 % | 2,65 % | 3,04 % |
| 64 | 11 585 | 1,19 % | 1,16 % | 1,23 % |
| 65 | 7 514 | 3,10 % | 3,16 % | 3,05 % |
| 70 | 3 622 | 6,65 % | 6,82 % | 6,49 % |
| 77 | 6 891 | 4,86 % | 5,26 % | 4,46 % |

**Tener menos filas no implica más fraude:** la correlación de Spearman es −0,054. En jóvenes, pocas filas van con poco fraude (25, 30 y 32 años). En mayores, con mucho (36, 39, 46, 65, 70 y 77). Contar las filas de cada edad no basta.

**Codificación por objetivo** (tasa de fraude de cada edad aprendida en una mitad y aplicada a la otra):

| Codificación | ROC AUC |
|---|---:|
| `customer_age` tal cual | 0,6247 |
| Por deciles de edad (forma suave) | 0,6248 |
| **Por edad exacta** | **0,6445** |

La edad exacta gana **+0,0197** sobre la forma suave.

**Otras variables enteras:**

| Variable | Valores | Ganancia frente a deciles |
|---|---:|---:|
| `card_age_months` | 49 | +0,0003 |
| `time_of_day_hour` | 24 | −0,0004 |
| `txn_count_last_24h` | 12 | +0,0007 |

Solo la edad tiene información en su valor exacto.

## Conclusiones

- Hay dos features nuevas con información en los datos: **`insistencia`** y la **codificación por objetivo de `customer_age` exacta**.
- Las combinaciones con `cvv_retry_count`, el umbral de 60 años y la frecuencia de cada edad no aportan nada nuevo.
- El dataset original tiene otra relación entre las señales y el fraude, y otra distribución de edades. No se usa para entrenar.
- Ninguna de las dos features se ha probado todavía con el modelo.

## Variables a utilizar en el Experimento 3

| Grupo | Variables | Origen | Tratamiento |
|---|---|---|---|
| Numéricas originales (12) | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `merchant_risk_score`, `prior_disputes` | Datos crudos | Mediana como protección. Sin recortar outliers ni `log1p` en árboles |
| Categóricas (6) | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`, `day_of_week` | Datos crudos. `day_of_week` como categórica (EDA1) | Moda como protección y one-hot con `handle_unknown="ignore"` |
| Booleanas (6) | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` | Datos crudos | Como 0/1. Moda como protección |
| `n_risk_flags` | Suma de las 6 booleanas | EDA1 | Regla fija |
| **`insistencia`** | `velocity_score` − mediana por actividad | **EDA3** | Aprende cortes y medianas sin el objetivo, dentro del pipeline |
| **`customer_age` codificada** | Tasa de fraude suavizada de cada edad | **EDA3** | `TargetEncoder` con validación cruzada interna, dentro del pipeline |

No se añaden: `age_60_plus`, la frecuencia de cada edad, las combinaciones con `cvv_retry_count` ni los valores exactos de otras variables enteras.

## Reglas de `src/preprocessing_v2.py`

`src/preprocessing.py` (v1) no se modifica, así que el modelo guardado del Experimento 1 sigue funcionando.

| Regla | v1 (Experimento 1) | v2 (EDA3) | Dónde va |
|---|---|---|---|
| Quitar `id` e `is_fraud` | Sí | Sí, y también `source` | `prepare_features()` |
| Filas y outliers | No se eliminan ni se recortan | Igual | — |
| `n_risk_flags` | Suma de las 6 booleanas | Igual | `prepare_features()` |
| Booleanas | 0/1 en float | Igual | `prepare_features()` |
| `log1p` de `amount_usd` y `account_balance_usd` | Solo modelos lineales (`log_transform=True`) | Igual | `prepare_features()` |
| Faltantes | `SimpleImputer` como protección | Igual | Pipeline |
| Categóricas y `day_of_week` | One-hot con `handle_unknown="ignore"` | Igual | Pipeline |
| Escalado | Solo modelos lineales (`scale_numeric=True`) | Igual, también para `insistencia` | Pipeline |
| **`insistencia`** | — | `InsistenciaFeature`: quintiles de `hours_since_last_txn` y mediana de `velocity_score` por par (`txn_count_last_24h`, quintil), aprendidos en `fit()`. Los pares no vistos usan la mediana global | Pipeline (`add_insistencia=True`) |
| **Codificación de `customer_age`** | — | `TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True)`. Su `fit_transform` usa validación cruzada interna, así que ninguna fila de entrenamiento se codifica con su propio objetivo. `customer_age` numérica se mantiene | Pipeline (`add_age_target=True`) |

`add_insistencia` y `add_age_target` permiten probar cada feature por separado.

## Limitaciones

- No se ha medido el efecto con el modelo. `insistencia` se calcula con columnas que el modelo ya tiene, y con 500 árboles el modelo podría aislar edades sueltas por su cuenta.
- La correlación de los saltos por edad entre las mitades (`corr_A_B`) salió NaN por una división entre 0. El error está corregido en el notebook, pero falta volver a ejecutar la sección 08.
- Las filas con 0 o 1 señales son el 98 % de train (687 121 filas), así que esa comprobación añade poco frente a la de todo train.
- La tasa de fraude por edad en el original no se puede comparar con train: tiene unas 300 filas por edad.
- `src/preprocessing_v2.py` no se ha ejecutado todavía.

## Siguiente paso

Experimento 3: XGBoost con los hiperparámetros del Experimento 1 (`max_depth=3`, `learning_rate=0.1`, 500 árboles, `min_child_weight=5`, `subsample=1.0`, `colsample_bytree=0.8`) y los mismos pliegues (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). Se prueban cuatro versiones: sin features nuevas, solo `insistencia`, solo la edad codificada y las dos juntas. Referencia: **0,9469**.
