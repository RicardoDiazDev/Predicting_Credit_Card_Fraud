# Informe de carga y revisión inicial de datos

**Fuentes:** `data/raw/train.csv` y `data/raw/test.csv`  
**Objetivo del proyecto:** predecir si una transacción es fraudulenta (`is_fraud`).

## Hallazgos

### Estructura de los datasets

| Archivo | Filas | Columnas | Contenido |
|---|---:|---:|---|
| `train.csv` | 699 960 | 26 | `id`, 24 variables explicativas y `is_fraud`. |
| `test.csv` | 299 984 | 25 | `id` y las mismas 24 variables explicativas, sin `is_fraud`. |

- Las columnas de `test.csv` coinciden exactamente, en nombre y orden, con las de `train.csv` al excluir `is_fraud`.
- `is_fraud` solo aparece en `train.csv`.
- Los tipos de las columnas comunes coinciden entre ambos archivos: 13 variables numéricas, 5 categóricas y 6 booleanas, además de `id`.

### Calidad inicial

| Comprobación | `train.csv` | `test.csv` |
|---|---:|---:|
| Valores faltantes | 0 | 0 |
| Filas exactamente duplicadas | 0 | 0 |
| Filas duplicadas al excluir `id` | 0 | 0 |
| IDs únicos | 699 960 de 699 960 | 299 984 de 299 984 |

- `id` es único en `train.csv` y es único en `test.csv`.
- Hay 0 IDs compartidos entre `train.csv` y `test.csv`.

### Variable objetivo

La variable objetivo es `is_fraud`: `0` representa una transacción legítima y `1` una transacción fraudulenta. Sus valores observados son binarios.

| Clase | Registros en `train.csv` | Porcentaje |
|---|---:|---:|
| Legítima (`0`) | 688 271 | 98,33 % |
| Fraude (`1`) | 11 689 | 1,67 % |

Las clases están desbalanceadas. La métrica oficial es ROC AUC, calculada a partir de probabilidades predichas.

## Diccionario de variables

Las definiciones de `id` e `is_fraud` proceden de la definición del problema. Las demás son descripciones inferidas de los nombres de columnas y de los valores observados.

| Variable | Definición | Valores / rango observado |
|---|---|---|
| `id` | Identificador del registro. | Entero único. Train: 0–699 959; test: 699 960–999 943. |
| `amount_usd` | Importe de la transacción en USD. | 1–6872,69 / 1–6098,42. |
| `hours_since_last_txn` | Horas transcurridas desde la transacción anterior. | 0,01–51,98 / 0,01–51,87. |
| `txn_count_last_24h` | Número de transacciones durante las últimas 24 horas. | 0–11 / 0–10. |
| `distance_from_home_km` | Distancia desde el hogar, en kilómetros. | 0–57,93 / 0–60,47. |
| `card_age_months` | Antigüedad de la tarjeta, en meses. | 25–73 / 24–72. |
| `customer_age` | Edad del cliente, en años. | 18–81 / 18–81. |
| `account_balance_usd` | Saldo de cuenta en USD. | 58,25–99701,39 / 58,18–88577,93. |
| `cvv_retry_count` | Número de reintentos del CVV. | 0–3 / 0–3. |
| `velocity_score` | Puntuación de velocidad de actividad transaccional. | 0–72,90 / 0–73,60. |
| `time_of_day_hour` | Hora del día de la transacción. | 0–23 / 0–23. |
| `day_of_week` | Día de la semana codificado numéricamente. | 0–6 / 0–6. La correspondencia con los días no está documentada. |
| `merchant_risk_score` | Puntuación de riesgo del comercio. | 0–100 / 0–100. |
| `prior_disputes` | Número de disputas previas. | 0–4 / 0–4. |
| `merchant_category` | Categoría del comercio. | 12 categorías: Crypto Exchange, Electronics, Fuel, Gaming, Gift Cards, Groceries, Healthcare, Online Retail, Restaurants, Streaming, Travel, Utilities. |
| `card_type` | Tipo o red de tarjeta. | 5 categorías: Amex, Discover, Mastercard, RuPay, Visa. |
| `auth_method` | Método de autenticación. | 5 categorías: 3D Secure, Biometric, No Authentication, OTP, PIN. |
| `channel` | Canal de la transacción. | 5 categorías: ATM, Contactless, In-App, Online, POS. |
| `device_type` | Tipo de dispositivo o terminal. | 8 categorías: ATM Machine, Android Phone, Mac, POS Terminal, Smart Watch, Tablet, Windows PC, iPhone. |
| `is_foreign_transaction` | Indicador de transacción extranjera. | Booleano: `False` o `True`. |
| `is_new_merchant` | Indicador de comercio nuevo para el cliente. | Booleano: `False` o `True`. |
| `used_vpn` | Indicador de uso de VPN. | Booleano: `False` o `True`. |
| `ip_country_mismatch` | Indicador de discrepancia entre el país de la IP y el esperado. | Booleano: `False` o `True`. |
| `billing_shipping_mismatch` | Indicador de discrepancia entre las direcciones de facturación y envío. | Booleano: `False` o `True`. |
| `is_ai_generated_scam_attempt` | Indicador de intento de estafa generado por IA. | Booleano: `False` o `True`. |
| `is_fraud` | Variable objetivo que identifica fraude. Solo está disponible en entrenamiento. | `0`: legítima; `1`: fraude. |
