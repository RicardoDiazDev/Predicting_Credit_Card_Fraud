# Informe del EDA

**Notebook:** `notebooks/02_EDA.ipynb`  
**Datos:** `data/raw/train.csv` (699 960 filas) y `data/raw/test.csv` (299 984 filas), 24 variables predictoras  
**Objetivo:** `is_fraud` (1 = fraude, 0 = legítima). Fraude: 1,67 % de las transacciones.  
**Métrica principal:** ROC AUC, la métrica oficial de la competición. Referencia a superar: **0,9419 ± 0,0034** (regresión logística, `reports/baseline_report.md`).

## Objetivo

Entender los datos antes de modelar: calidad, desbalance, variables que separan el fraude, valores atípicos, relaciones entre variables y posibles fugas de información. Los resultados sirven para decidir la preparación de los datos y el tipo de modelo.

La carga, el esquema y el diccionario de variables están en `reports/data_loading_report.md`.

## 1. Tipos de features

| Tipo | Número | Columnas |
|---|---:|---|
| Numéricas | 13 | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes` |
| Categóricas | 5 | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| Booleanas | 6 | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |

`id` e `is_fraud` no son features.

Numéricas que se tratan según su significado:

- `day_of_week` (7 valores) es un código de día sin documentar. Se trata como categórica, igual que en el baseline.
- `time_of_day_hour` (24 valores) es cíclica, pero no cambia la tasa de fraude (sección 5), así que no necesita codificación cíclica.
- `cvv_retry_count` (4 valores), `prior_disputes` (5) y `txn_count_last_24h` (12) son conteos y se mantienen como numéricas.

Para el análisis de distribución, las numéricas con 25 valores distintos o menos se tratan como discretas: `txn_count_last_24h`, `cvv_retry_count`, `time_of_day_hour`, `day_of_week` y `prior_disputes`. El resto son continuas.

## 2. Calidad de los datos

| Revisión | `train.csv` | `test.csv` |
|---|---|---|
| Valores faltantes | 0 | 0 |
| Filas duplicadas | 0 | 0 |
| Filas duplicadas sin `id` | 0 | 0 |
| Mismas features con distinto objetivo | 0 | — |
| Columnas con un solo valor | 0 | 0 |

- Las categóricas tienen entre 5 y 12 categorías, y las mismas cardinalidades en los dos archivos.
- `txn_count_last_24h` tiene 12 valores en train y 11 en test. El valor 11 solo aparece en 9 filas de train.

**Decisiones:** no hace falta imputar ni eliminar filas. El `SimpleImputer` del pipeline se mantiene como protección. Las categóricas se codifican con one-hot, que genera pocas columnas.

## 3. Variable objetivo

| `is_fraud` | Filas | % |
|---|---:|---:|
| 0 (legítima) | 688 271 | 98,33 |
| 1 (fraude) | 11 689 | 1,67 |

- Hay unas 59 transacciones legítimas por cada fraude.
- Predecir siempre "legítima" da una accuracy de 0,9833 sin detectar ningún fraude (`DummyClassifier` del baseline).

**Decisiones:** la métrica principal sigue siendo ROC AUC. Recall, precision y PR AUC se usan para entender el tipo de error. La validación usa `StratifiedKFold` con 5 pliegues, así que cada pliegue de validación tiene unos 2 338 fraudes.

## 4. Estadísticas descriptivas y tasa de fraude por grupo

**Rangos:** no hay valores imposibles. No hay importes ni saldos negativos, la edad va de 18 a 81 años, la hora de 0 a 23 y `merchant_risk_score` de 0 a 100.

**Asimetría:** `amount_usd` tiene mediana de 27,25 USD, media de 79,89 y máximo de 6 872,69. `account_balance_usd` tiene mediana de 1 382,74 USD y máximo de 99 701,39.

**Tasa de fraude por grupo** (tasa general: 1,67 %), ordenada por cociente entre el grupo con más fraude y el grupo con menos:

| Variable | Grupo con más fraude | Grupo con menos fraude | Cociente |
|---|---|---|---:|
| `auth_method` | No Authentication: **6,44 %** (n = 67 060) | Biometric: 0,50 % (n = 93 666) | ×12,9 |
| `ip_country_mismatch` | True: **16,50 %** (n = 11 312) | False: 1,43 % (n = 688 648) | ×11,5 |
| `is_ai_generated_scam_attempt` | True: **15,22 %** (n = 2 299) | False: 1,63 % (n = 697 661) | ×9,3 |
| `billing_shipping_mismatch` | True: **12,99 %** (n = 9 054) | False: 1,52 % (n = 690 906) | ×8,5 |
| `is_foreign_transaction` | True: **12,57 %** (n = 12 098) | False: 1,48 % (n = 687 862) | ×8,5 |
| `merchant_category` | Gift Cards: **7,30 %** (n = 9 456) | Online Retail y Groceries: 1,11 % | ×6,6 |
| `used_vpn` | True: **6,55 %** (n = 23 665) | False: 1,50 % (n = 676 295) | ×4,4 |
| `is_new_merchant` | True: **4,73 %** (n = 106 720) | False: 1,12 % (n = 593 240) | ×4,2 |

- En `merchant_category`, después de Gift Cards vienen Crypto Exchange (6,53 %, n = 5 285), Gaming (5,51 %, n = 23 784) y Electronics (3,08 %, n = 48 693).
- `card_type` (1,46 % a 1,90 %), `channel` (1,55 % a 1,74 %) y `device_type` (1,61 % a 1,73 %) casi no cambian la tasa. Solas aportan poca señal.

**Fuga de información:** ningún grupo tiene una tasa cercana al 100 %. La más alta es 16,50 %. `is_ai_generated_scam_attempt` tiene un nombre que parece una etiqueta posterior al hecho, pero su tasa (15,22 %) no es determinista, así que se mantiene.

**Decisión:** se mantienen todas las features.

## 5. Distribución de las variables

**Asimetría (skew):** `account_balance_usd` 14,44 y `amount_usd` 7,00 están muy sesgadas. `hours_since_last_txn` 1,82 y `distance_from_home_km` 1,06 lo están algo. El resto está entre -1 y 1.

**Variables continuas** (tasa de fraude por decil):

| Variable | Decil más bajo | Decil central | Decil más alto | Forma |
|---|---:|---:|---:|---|
| `velocity_score` | 0,12 % (≤ 4,1) | 1,39 % | **5,26 %** (> 33,1) | Sube de forma continua (máx./mín. ×44,5) |
| `merchant_risk_score` | 0,16 % (≤ 20,0) | 1,45 % | **5,48 %** (> 51,6) | Sube de forma continua (máx./mín. ×34,6) |
| `customer_age` | 0,41 % (18 a 25 años) | 1,75 % | **2,76 %** (76 a 81 años) | Sube con la edad (máx./mín. ×7,1) |
| `amount_usd` | 1,63 % (≤ 9,22) | 1,20 % | **2,92 %** (> 89,8) | Baja en el centro y sube en el decil más alto. Los importes bajos quedan en la tasa media |
| `hours_since_last_txn` | **2,98 %** (≤ 0,85 h) | 1,39 % | 1,34 % | Escalón: más fraude en transacciones muy seguidas |
| `card_age_months` | 1,66 % | 1,76 % | 1,70 % | Plana (máx./mín. ×1,3) |
| `account_balance_usd` | 1,66 % | 1,65 % | 1,89 % | Plana (máx./mín. ×1,3) |
| `distance_from_home_km` | 1,57 % | 1,63 % | 1,72 % | Plana (máx./mín. ×1,1) |

**Variables discretas:**

| Variable | Resultado |
|---|---|
| `cvv_retry_count` | La más fuerte: 0,93 % con 0 reintentos (n = 642 088), 8,75 % con 1 (n = 55 942) y **41,73 % con 2** (n = 1 905). Con 3 es 36,0 %, pero solo hay 25 filas |
| `txn_count_last_24h` | Sube de 0,23 % con 0 (n = 18 462) a 5,82 % con 9 (n = 378). Los valores 10 y 11 tienen 65 y 9 filas y no son fiables |
| `prior_disputes` | Sube de 1,55 % con 0 (n = 598 396) a 3,64 % con 3 (n = 165). El valor 4 tiene 2 filas |
| `time_of_day_hour` | Plana: de 1,44 % a 1,83 % |
| `day_of_week` | Plana: de 1,58 % a 1,78 % |

**Conclusión:** `amount_usd` y `hours_since_last_txn` tienen relaciones no lineales con el fraude. Un modelo de árboles las captura sin transformar nada. Un modelo lineal necesitaría tramos o `log1p`. Es probable que esto explique parte del límite del baseline lineal, aunque no se ha comprobado.

## 6. Valores atípicos

Límites según la regla IQR (1,5 × IQR):

| Columna | Límite superior | Outliers | % | Fraude en outliers | Fraude en el resto |
|---|---:|---:|---:|---:|---:|
| `amount_usd` | 84,06 | 70 741 | 10,11 | 2,97 % | 1,52 % |
| `hours_since_last_txn` | 19,81 | 32 816 | 4,69 | 1,40 % | 1,68 % |
| `account_balance_usd` | 5 041,37 | 29 068 | 4,15 | 1,75 % | 1,67 % |
| `distance_from_home_km` | 42,73 | 16 770 | 2,40 | 1,68 % | 1,67 % |
| `merchant_risk_score` | 67,15 | 13 028 | 1,86 | **10,00 %** | 1,51 % |
| `velocity_score` | 47,90 | 4 276 | 0,61 | **9,26 %** | 1,62 % |
| `card_age_months` | 63,00 (inferior: 31,00) | 2 253 | 0,32 | 1,33 % | 1,67 % |
| `customer_age` | 108,00 | 0 | 0,00 | — | 1,67 % |

- Los outliers son valores reales, no errores: están dentro de rangos posibles. En `merchant_risk_score` y `velocity_score` los extremos tienen entre 5 y 7 veces más fraude que el resto.
- `test.csv` está dentro del rango de `train.csv`. Solo queda fuera 1 fila en cada una de estas columnas: `distance_from_home_km`, `card_age_months`, `account_balance_usd` y `velocity_score`.

**Decisión:** no se eliminan ni se recortan outliers. A los árboles no les afectan. Para un modelo lineal, `log1p` en `amount_usd` y `account_balance_usd` reduce el efecto de los extremos en el escalado.

## 7. Relaciones entre variables

**Correlación con el objetivo** (Pearson, booleanas como 0/1):

| Variable | r |
|---|---:|
| `cvv_retry_count` | 0,212 |
| `ip_country_mismatch` | 0,148 |
| `merchant_risk_score` | 0,125 |
| `is_foreign_transaction` | 0,113 |
| `velocity_score` | 0,102 |
| `is_new_merchant` | 0,101 |
| `billing_shipping_mismatch` | 0,101 |
| `used_vpn` | 0,071 |
| `is_ai_generated_scam_attempt` | 0,061 |
| `txn_count_last_24h` | 0,058 |
| `customer_age` | 0,056 |

- Las correlaciones son bajas en valor absoluto porque la clase positiva es muy pequeña (1,67 %). Las tasas por grupo muestran mejor el efecto.
- `time_of_day_hour`, `day_of_week`, `distance_from_home_km`, `account_balance_usd` y `card_age_months` tienen |r| ≤ 0,004.
- `amount_usd` tiene r = 0,019 porque su relación no es lineal (sección 5).

**Correlación entre features:** el único par fuerte es `txn_count_last_24h` con `velocity_score` (0,621). Le siguen `hours_since_last_txn` con `velocity_score` (0,344) e `is_foreign_transaction` con `ip_country_mismatch` (0,290). El resto está por debajo de 0,17. Hay poca redundancia, pero la importancia de features puede repartirse entre `txn_count_last_24h` y `velocity_score`.

**Combinaciones:**

Tasa de fraude (%) por `auth_method` y `cvv_retry_count`:

| `auth_method` | 0 reintentos | 1 | 2 |
|---|---:|---:|---:|
| No Authentication | 3,6 (n = 60 160) | 28,3 (n = 6 496) | **72,6** (n = 401) |
| 3D Secure | 0,8 (n = 192 690) | 7,5 (n = 16 814) | 40,4 (n = 525) |
| OTP | 0,8 (n = 160 817) | 7,3 (n = 13 897) | 39,2 (n = 457) |
| PIN | 0,5 (n = 141 962) | 4,9 (n = 11 721) | 22,6 (n = 332) |
| Biometric | 0,3 (n = 86 459) | 3,0 (n = 7 014) | 20,0 (n = 190) |

Las dos variables se refuerzan: con cualquier método, más reintentos suben la tasa, y con cualquier número de reintentos "No Authentication" es el peor método. Las celdas con 3 reintentos tienen 7 filas o menos y no se muestran.

Tasa de fraude por `is_foreign_transaction` e `ip_country_mismatch`:

| Extranjera | Discrepancia de IP | Fraude | n |
|---|---|---:|---:|
| No | No | 1,4 % | 680 081 |
| No | Sí | 12,2 % | 7 781 |
| Sí | No | 7,1 % | 8 567 |
| Sí | Sí | **25,9 %** | 3 531 |

**Feature candidata `n_risk_flags`** (número de booleanas activas):

| Señales activas | Fraude | n |
|---:|---:|---:|
| 0 | 0,70 % | 549 155 |
| 1 | 3,61 % | 137 966 |
| 2 | 18,18 % | 11 455 |
| 3 | 51,89 % | 1 268 |
| 4 | 83,93 % | 112 |
| 5 | 100,00 % | 4 (no fiable) |

## Conclusiones

- Los datos están limpios: no hay faltantes, duplicados, columnas constantes ni valores imposibles.
- El fraude es el 1,67 % de las filas. Accuracy no sirve como métrica. Se mantienen ROC AUC y `StratifiedKFold`.
- Las variables con más señal son `cvv_retry_count`, `auth_method`, las seis booleanas de alerta, `merchant_risk_score`, `velocity_score` y `merchant_category`.
- Tienen poca o ninguna señal por sí solas `card_type`, `channel`, `device_type`, `time_of_day_hour`, `day_of_week`, `card_age_months`, `account_balance_usd` y `distance_from_home_km`. Se mantienen porque pueden aportar en combinación con otras.
- Hay relaciones no lineales (`amount_usd`, `hours_since_last_txn`) e interacciones (`auth_method` con `cvv_retry_count`, número de señales activas). Por eso se espera que un modelo de árboles supere al baseline lineal.
- No se detectó fuga de información.

## Decisiones pendientes para la preparación de los datos

| Tema | Propuesta | Justificación | Dónde va |
|---|---|---|---|
| Faltantes | Mantener `SimpleImputer` como protección | Sección 2 | Pipeline |
| Duplicados y outliers | No eliminar ni recortar | Secciones 2 y 6 | — |
| Categóricas | One-hot con `handle_unknown="ignore"` | Máximo 12 categorías (sección 2) | Pipeline |
| `day_of_week` | Tratar como categórica | Código sin orden documentado (sección 1) | Pipeline |
| `time_of_day_hour` | Sin codificación cíclica | Tasa plana (sección 5) | — |
| `n_risk_flags` | Crear como suma de las 6 booleanas | Tasa de 0,70 % a 83,93 % (sección 7) | Función de reglas fijas |
| `log1p` de `amount_usd` y `account_balance_usd` | Solo para modelos lineales | Asimetría y outliers (secciones 5 y 6) | Función de reglas fijas |

## Limitaciones

- No se comparó la distribución de las variables entre train y test. Solo se revisaron cardinalidades y rangos.
- No se comprobó que las categorías de test sean las mismas que las de train. Solo se comparó su número. El one-hot con `handle_unknown="ignore"` cubre categorías nuevas.
- No se midió la asociación entre variables categóricas, por ejemplo entre `channel` y `device_type`.

## Siguiente paso

Cerrar la tabla de decisiones, aplicar las reglas fijas con `prepare_features()` y entrenar un modelo de árboles con los mismos pliegues `cv` del baseline. El objetivo es superar **0,9419 de ROC AUC**.
