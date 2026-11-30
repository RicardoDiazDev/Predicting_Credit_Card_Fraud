# Guía para construir un notebook de EDA y modelado

Esta guía describe el esqueleto de un notebook de machine learning tabular, paso a paso. La definición del problema (contexto, hipótesis, métricas y criterios de éxito) no se escribe en el notebook: está en `docs/problem_definition.md`. Está basada en `notebooks/EDA_Baseline.ipynb` (Titanic), pero los pasos sirven para cualquier dataset con un `train.csv` y un `test.csv`.

Los ejemplos de Hallazgos usan datos del Titanic solo para mostrar el nivel de detalle esperado. En un proyecto nuevo, los números deben salir de las salidas del notebook de ese proyecto.

---

## Cómo usar esta guía

### Para el usuario

Pide un paso a la vez. Ejemplos de prompts:

- `Lee instrucctions/guia_notebook.md y haz el Paso 01 en notebooks/01_EDA_Baseline.ipynb`
- `Siguiente paso de la guía: Paso 03.2 (calidad de los datos)`
- `Ya ejecuté el Paso 03.4. Escribe los Hallazgos con las salidas del notebook`
- `Usa guia_notebook para hacer el baseline`
- `Usa guia_notebook para hacer el experimento 1: [qué cambiar]`

El baseline y los experimentos no son pasos de una secuencia: se piden por su nombre y la IA sigue la sección «Baseline y experimentos (bajo demanda)».

### Reglas para la IA

1. **Haz solo el paso que se pidió.** No crees celdas de pasos posteriores, aunque sepas cuáles son. Al terminar, di cuál es el siguiente paso de la guía, sin hacerlo.
2. **Antes de escribir, lee el notebook.** Revisa qué secciones existen, qué variables ya están definidas (`df`, `TARGET`, `categorical_cols`, etc.) y qué decisiones se tomaron en los Hallazgos anteriores. El paso nuevo debe usar esos nombres y respetar esas decisiones.
3. **Lee `docs/problem_definition.md`** si existe: ahí están la variable objetivo, la métrica oficial y el criterio de éxito.
4. **Adapta los ejemplos al dataset.** Los ejemplos de código son plantillas. Cambia nombres de columnas, métricas y gráficas según el tipo de problema (clasificación binaria, multiclase, regresión) y el tipo de variables.
5. **Los Hallazgos solo se escriben con salidas reales.** Si las celdas no se han ejecutado, deja la celda `## Hallazgos` vacía y pide al usuario que ejecute el paso. Nunca inventes números.
6. **No modifiques pasos anteriores** salvo que el usuario lo pida. Si un paso nuevo cambia una decisión anterior, dilo en los Hallazgos del paso nuevo (por ejemplo: "Esto cambia la decisión de la sección 2 sobre `Ticket`").
7. **Imports y funciones globales:** si el paso necesita una librería nueva, agrega el import en la celda de la sección `01 | Imports`. Si necesita una función reutilizable, agrégala en `Global Functions`. No pongas imports sueltos en otras celdas.

---

## Convenciones del notebook

### Estructura de cada paso

Cada sección o subsección sigue este patrón de celdas:

1. **Markdown de título y objetivo**
   ```markdown
   ### N. Título del paso

   **Objetivo**

   Una o dos frases: qué se revisa y para qué decisión sirve.
   ```
2. **Celdas de código**: una idea por celda. Cuando el análisis aplica a los dos archivos, se hace una celda para `test.csv` y otra para `train.csv`.
3. **Markdown de Hallazgos**
   ```markdown
   ## Hallazgos

   - Hallazgo con números concretos (conteo, porcentaje, tamaño del grupo).

   **Siguiente paso**

   - Qué decisión se toma o qué se revisará en otra sección, y por qué.
   ```

### Idioma y estilo

- Markdown en español. Comentarios del código en inglés, cortos, explicando el porqué.
- Los Hallazgos llevan números: tasas, conteos y tamaño de cada grupo (`n`). Un grupo pequeño se marca como poco confiable.
- Las decisiones se justifican con evidencia del notebook y con el modelo que se va a usar (por ejemplo, "los árboles no se ven afectados por la asimetría").
- Cuando una decisión se toma en una sección y se aplica en otra, se indica la sección.

### Nombres de variables estándar

| Variable | Contenido |
|---|---|
| `DATA_PATH`, `DATA_PATH_TEST` | Rutas de `train.csv` y `test.csv` (relativas a `notebooks/`: `../data/raw/...`) |
| `TARGET`, `ID_COL` | Nombre de la variable objetivo y del identificador |
| `df`, `df_test` | Datos originales. No se modifican nunca |
| `df_eda`, `df_eda_test` | Copias para el EDA. Aquí sí se pueden crear columnas de exploración |
| `categorical_cols`, `numerical_cols`, `boolean_cols` | Tipos de features (sin `ID_COL` ni `TARGET`) |
| `continuous_cols`, `discrete_cols` | Numéricas separadas por significado |
| `X`, `y`, `X_test`, `test_ids` | Datos preparados para el modelo |
| `cv` | Pliegues de validación cruzada, los mismos para todos los modelos |
| `FINAL_PARAMS`, `final_pipeline` | Hiperparámetros y pipeline del modelo final |

### Regla contra data leakage

- **Reglas fijas** (no aprenden de los datos: extraer texto, crear banderas, sumar columnas, eliminar columnas) → van en una función `prepare_features()` que se aplica igual a `train.csv` y `test.csv`.
- **Pasos que aprenden de los datos** (imputar con mediana o moda, codificar categorías, escalar) → van dentro de un `Pipeline` que se ajusta solo con los datos de entrenamiento de cada pliegue.

---

## Esqueleto completo

| Paso | Sección del notebook | Contenido |
|---|---|---|
| 00 | Encabezado | Título, autor, fechas |
| 01 | `01 \| Imports` + `Global Functions` | Librerías y funciones reutilizables |
| 02 | `02 \| Constantes y datos` | Rutas, constantes y lectura de los CSV (sin inspección) |
| 03 | `03 \| EDA` | Subsecciones 03.1 a 03.7 (sin `head()` ni `info()`) |
| 03.1 | `### 1. Identificación de tipos de features` | |
| 03.2 | `### 2. Calidad de los datos` | Faltantes, duplicados, valores únicos |
| 03.3 | `### 3. Variable objetivo` | Distribución y desbalance |
| 03.4 | `### 4. Estadísticas descriptivas` | Resumen y tasa del objetivo por grupo |
| 03.5 | `### 5. Distribución de las variables` | Histogramas y tasas por valor |
| 03.6 | `### 6. Detección de valores atípicos` | Boxplots e IQR |
| 03.7 | `### 7. Relaciones entre variables` | Correlación, combinaciones, features candidatas |
| 04 | `04 \| Decisiones de preparación de los datos` | Tabla de decisiones |
| 05 | `05 \| Preparación de los datos` | `prepare_features()` + comprobación |
| 06 | Baseline y experimentos | Bajo demanda: se piden por su nombre, no forman parte de la secuencia (ver sección al final) |
| 07 | `07 \| Pipeline y modelo` | Pipeline + modelo por defecto |
| 08 | `08 \| Ajuste de hiperparámetros` | Búsqueda + comprobación con pliegues nuevos |
| 09 | `09 \| Evaluación e interpretación` | Métricas, errores, importancia de features |
| 10 | `10 \| Predicción de test.csv y archivo de envío` | Submission + comprobaciones |
| 11 | `11 \| Conclusiones y limitaciones` | Resumen, criterios de éxito, siguientes pasos |

---

## Paso 00 | Encabezado

**Qué crear:** una celda markdown con el título del notebook.

```html
<div style="text-align:center; font-size:36px; font-weight:bold; color:#4A4A4A; background-color:#fff6e4; padding:10px; border:3px solid #f5ecda; border-radius:6px">
    [Título del notebook]
    <p style="text-align:center; font-size:14px; font-weight:normal; color:#4A4A4A; margin-top:12px;">
        Author: [Nombre] <br>
        Created: [DD Mes AAAA]<br>
        Last updated: [DD Mes AAAA]
    </p>
</div>
```

**Listo cuando:** el título describe el notebook y las fechas son correctas.

---

## Paso 01 | Imports y funciones globales

**Qué crear:**

1. Markdown `# 01 | Imports` + una celda de código con los imports agrupados por uso.
2. Markdown `# Global Functions` + una celda por función.

**Ejemplo de imports (inicio del proyecto):**

```python
# Data and plots
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

Los imports de modelado se agregan cuando llegue su paso:

```python
# Data preparation (Paso 07)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
# Cross-validation (Paso 07, baseline y experimentos)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
# Metrics (Paso 09, baseline y experimentos)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
# Model (Paso 07)
from xgboost import XGBClassifier
```

No se define una función de carga (`load_dataset()`): la carga y la inspección inicial ya se hicieron en `00_Data_loading.ipynb`.

Funciones globales que aparecen más adelante: `count_outliers_iqr()` (Paso 03.6), `prepare_features()` (Paso 05), `build_pipeline()` (Paso 07), `classification_metrics()` (Paso 09).

**Listo cuando:** la celda de imports se ejecuta sin errores.

---

## Paso 02 | Constantes y datos

**Contexto:** la carga y la primera vista de los datos (dimensiones, `head()`, `info()`, esquema, tipos, diccionario de variables) ya se hicieron en `00_Data_loading.ipynb` y están en `reports/data_loading_report.md`. **No se repiten en este notebook.** Se consulta ese informe en lugar de volver a inspeccionar los archivos.

**Qué crear:** markdown `# 02 | Constantes y datos` y dos celdas de código. Solo se leen los CSV para tener `df` y `df_test` en memoria; no se muestra nada.

```python
# Define the dataset path (relative to the notebooks/ folder)
DATA_PATH = "../data/raw/train.csv"
DATA_PATH_TEST = "../data/raw/test.csv"
TARGET = "[target_column]"
ID_COL = "[id_column]"
```

```python
# Data already inspected in 00_Data_loading.ipynb
df_test = pd.read_csv(DATA_PATH_TEST)
df = pd.read_csv(DATA_PATH)
```

**Listo cuando:** la celda se ejecuta sin errores. No hay `shape`, `head()` ni `info()`.

---

## Paso 03 | EDA

**Qué crear:** markdown `# 03 | EDA Análisis exploratorio de datos` y continuar con los pasos 03.1 a 03.7. **No** se agrega una "primera vista": ni `shape`, ni `head()`, ni `info()`, ni el diccionario de datos, porque ya están en `00_Data_loading.ipynb` y en `reports/data_loading_report.md`. Si un Hallazgo necesita el esquema, los tipos o el diccionario, se remite a ese informe.

---

## Paso 03.1 | Identificación de tipos de features

**Objetivo de ejemplo:** separar las columnas en numéricas, categóricas y booleanas para saber qué análisis y qué preparación necesita cada una.

```python
df_eda_test = df_test.copy()
```

```python
df_eda = df.copy()
```

```python
# id and the target are not features, so they are left out of the lists
categorical_cols = df_eda.select_dtypes(include=["object", "str", "category"]).columns.tolist()
boolean_cols = df_eda.select_dtypes(include="bool").columns.tolist()
numerical_cols = [
    col for col in df_eda.select_dtypes(include="number").columns
    if col not in [ID_COL, TARGET]
]

print("Categorical columns:", categorical_cols)
print("\nBoolean columns:", boolean_cols)
print("\nNumerical columns:", numerical_cols)
```

**Atención:** una columna numérica puede ser una categoría (por ejemplo, `Pclass` con valores 1, 2 y 3). Si pasa, se menciona y se trata por su significado, no por su tipo.

---

## Paso 03.2 | Calidad de los datos

**Objetivo de ejemplo:** revisar si hay valores faltantes, filas repetidas o columnas con un solo valor, en `train.csv` y en `test.csv`, y explicar por qué importa para el modelo elegido.

**Celdas (cada una para test y para train):**

```python
missing = df_eda.isna().sum()
missing_pct = (missing / len(df_eda) * 100).round(2)
missing_df = pd.DataFrame({
    "missing_count": missing,
    "missing_pct": missing_pct
})
display(missing_df[missing_df["missing_count"] > 0])
```

```python
# Rows that are exactly identical
print("Duplicated rows:", df_eda.duplicated().sum())
# Rows that are identical when ignoring the ID
# (the same record could be registered twice with different IDs)
print("Duplicated rows (ignoring ID):", df_eda.drop(columns=ID_COL).duplicated().sum())
```

```python
# If a feature has only one unique value, it gives no information to the model
df_eda.nunique()
```

**Ejemplo de Hallazgos:**

```markdown
## Hallazgos

**Valores faltantes**

| Columna | Faltantes en `train.csv` (891) | Faltantes en `test.csv` (418) |
|---|---|---|
| `Age` | 177 (19.87%) | 86 (20.57%) |
| `Cabin` | 687 (77.10%) | 327 (78.23%) |

- Que falte un valor también da información: los pasajeros sin `Cabin` sobrevivieron un 30.0%, frente al 66.7% de los que la tienen.

**Filas duplicadas:** no hay, tampoco al ignorar el ID.

**Valores únicos:** `Name` tiene un valor distinto por fila, así que no sirve directamente como feature.

**Decisiones**

| Columna | Decisión | Razón |
|---|---|---|
| `Cabin` | Crear `HasCabin` y eliminar `Cabin` | 77% de faltantes, pero que falte se asocia con el objetivo |
| `Age` | Comparar mediana vs `NaN` en la sección 07 | Que falte también se asocia con el objetivo |
```

**Nota:** en el EDA no se elimina ninguna columna. Las decisiones se aplican en el Paso 05.

---

## Paso 03.3 | Variable objetivo

**Objetivo de ejemplo:** ver cuántos registros hay de cada clase para medir el desbalance y elegir la validación y las métricas.

```python
target_summary = pd.DataFrame({
    "count": df_eda[TARGET].value_counts(),
    "pct": (df_eda[TARGET].value_counts(normalize=True) * 100).round(2)
})
target_summary
```

```python
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df_eda, x=TARGET, ax=ax, color="teal")
ax.set_title(f"Distribution of {TARGET}")
plt.tight_layout()
plt.show()
```

**Qué debe decir el Hallazgo:**

- Porcentaje de cada clase y qué acierto tendría un modelo que siempre predice la clase mayoritaria.
- Si hay desbalance fuerte: la accuracy no sirve como métrica principal, se usará `StratifiedKFold` y se mirarán PR AUC, recall y precision.

**Regresión:** en lugar del conteo, histograma del objetivo, asimetría y si conviene transformarlo (por ejemplo, `log1p`).

---

## Paso 03.4 | Estadísticas descriptivas

**Objetivo de ejemplo:** resumir cada variable para detectar valores imposibles o extremos, y calcular la tasa del objetivo por grupo en las variables categóricas.

```python
# .T (transpose) shows one variable per row, which is easier to read
df_eda[numerical_cols].describe().T.round(2)
```

```python
df_eda[categorical_cols].describe().T
```

```python
# Overall target rate, used as a reference for each group
print("Overall target rate:", round(df_eda[TARGET].mean() * 100, 2), "%")

# Target rate by group; "count" shows the size of each group
for col in categorical_cols + boolean_cols:
    summary = (
        df_eda.groupby(col)[TARGET]
        .agg(target_rate="mean", count="count")
        .sort_values("target_rate", ascending=False)
    )
    summary["target_rate"] = (summary["target_rate"] * 100).round(2)
    print(f"===== {col} =====")
    display(summary)
```

**Ejemplo de Hallazgos:**

```markdown
## Hallazgos

**Tasa por grupo** (tasa general: 38.4%)

- **`Sex`:** las mujeres sobrevivieron un 74.2% (314) y los hombres un 18.9% (577). Es la variable con la diferencia más grande.

**Estadísticas descriptivas**

- **`Fare`:** 15 registros con tarifa 0. El máximo es 512.33, pero el 75% pagó 31 o menos: la distribución está muy sesgada a la derecha.

**Siguiente paso**

- Las tarifas de 0 se mantienen: no hay evidencia de que sean errores.
- `Fare` no se transforma, porque los árboles no se ven afectados por la asimetría.
```

---

## Paso 03.5 | Distribución de las variables

**Objetivo de ejemplo:** ver la forma de las variables numéricas y comparar su distribución entre las clases del objetivo. Las continuas se analizan con histogramas y las discretas con la tasa del objetivo por valor.

```python
# Columns with few distinct values are treated as discrete
discrete_cols = [col for col in numerical_cols if df_eda[col].nunique() <= 25]
continuous_cols = [col for col in numerical_cols if col not in discrete_cols]

print("Continuous columns:", continuous_cols)
print("Discrete columns:", discrete_cols)
```

```python
# Histograms of the continuous features, split by the target
# stat="density" and common_norm=False make both classes comparable
n_cols = 2
n_rows = math.ceil(len(continuous_cols) / n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
axes = axes.flatten()

for i, col in enumerate(continuous_cols):
    sns.histplot(
        data=df_eda, x=col, hue=TARGET,
        stat="density", common_norm=False,
        bins=50, ax=axes[i]
    )
    axes[i].set_title(f"Distribution of {col} by {TARGET}")

# Remove empty subplots
for j in range(len(continuous_cols), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
```

```python
# Skewness of the continuous features
df_eda[continuous_cols].skew().round(2)
```

```python
# Target rate for each value of the discrete features
# The red line is the overall rate
overall_rate = df_eda[TARGET].mean()
n_cols = 2
n_rows = math.ceil(len(discrete_cols) / n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
axes = axes.flatten()

for i, col in enumerate(discrete_cols):
    rate = df_eda.groupby(col)[TARGET].mean()
    sns.barplot(x=rate.index, y=rate.values, ax=axes[i], color="teal")
    axes[i].axhline(overall_rate, color="red", linestyle="--", label="Overall rate")
    axes[i].set_title(f"Target rate by {col}")
    axes[i].set_ylabel("Target rate")
    axes[i].legend()

for j in range(len(discrete_cols), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
```

**Qué debe decir el Hallazgo:**

- Cómo leer las gráficas (por ejemplo, qué significa la densidad normalizada por clase).
- Por variable: asimetría, rangos donde la tasa del objetivo sube o baja, y el tamaño de cada rango.
- Relaciones no lineales (por ejemplo, forma de montaña) y si sugieren una feature nueva.
- **Siguiente paso:** qué transformaciones o features se crean y en qué sección.

---

## Paso 03.6 | Detección de valores atípicos

**Objetivo de ejemplo:** identificar los valores extremos de las variables continuas y decidir si son errores de registro o valores reales.

Agregar en `Global Functions`:

```python
def count_outliers_iqr(data, columns):
    """Count outliers in each column using the IQR rule."""
    results = []
    for col in columns:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        # Values outside these limits are considered outliers
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = ((data[col] < lower) | (data[col] > upper)).sum()
        results.append({
            "column": col,
            "lower_limit": round(lower, 2),
            "upper_limit": round(upper, 2),
            "n_outliers": n_outliers,
            "pct_outliers": round(n_outliers / len(data) * 100, 2)
        })
    return pd.DataFrame(results).sort_values("n_outliers", ascending=False)
```

En la sección:

```python
# Plot a boxplot for each continuous variable
n_cols = 3
n_rows = math.ceil(len(continuous_cols) / n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 3 * n_rows))
axes = axes.flatten()

for i, col in enumerate(continuous_cols):
    sns.boxplot(data=df_eda, x=col, ax=axes[i], color="skyblue")
    axes[i].set_title(f"Boxplot of {col}")

for j in range(len(continuous_cols), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()
```

```python
outliers_summary = count_outliers_iqr(df_eda, continuous_cols)
outliers_summary
```

**Ejemplo de Hallazgos:**

```markdown
## Hallazgos

| Columna | Límite superior (IQR) | Outliers | % |
|---|---|---|---|
| `Fare` | 65.63 | 116 | 13.02% |

- Los outliers de `Fare` son valores válidos: corresponden a boletos compartidos por varias personas.

**Siguiente paso**

- No se eliminan: son valores reales y los árboles dividen por umbrales, sin importar la distancia al resto.
- Posible feature: `FarePerPerson`. Se decide en la sección 04.
```

---

## Paso 03.7 | Relaciones entre variables

**Objetivo de ejemplo:** medir la correlación entre las variables y con el objetivo, combinar variables para encontrar grupos con una tasa de fraude atípica, y explorar features candidatas.

```python
# Boolean columns are included as 0/1
corr_cols = numerical_cols + boolean_cols + [TARGET]
corr_matrix = df_eda[corr_cols].astype(float).corr()

fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation matrix")
plt.tight_layout()
plt.show()
```

```python
# Correlation of each feature with the target, sorted by strength
corr_matrix[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3)
```

```python
# Target rate by two features combined
# This shows where a simple rule based on one feature fails
combo = (
    df_eda.groupby(["[feature_a]", "[feature_b]"])[TARGET]
    .agg(target_rate="mean", count="count")
)
combo["target_rate"] = (combo["target_rate"] * 100).round(1)
combo
```

**Qué debe decir el Hallazgo:**

- Las correlaciones más fuertes con el objetivo, con signo y su interpretación.
- Pares de features muy correlacionadas entre sí (miden lo mismo) y qué implica para la importancia de features.
- Los grupos con una tasa del objetivo muy distinta del promedio, con su tamaño.
- Que la correlación solo mide relaciones lineales entre numéricas: las categóricas se evaluaron en 03.4.

---

## Paso 04 | Decisiones de preparación de los datos

**Qué crear:** una sección markdown con una tabla que reúne todas las decisiones de los Hallazgos del EDA, en el orden en que se aplicarán. No lleva código.

```markdown
# 04 | Decisiones de preparación de los datos

**Decisiones de preparación**

Las de la **función de reglas fijas** dan el mismo resultado sin importar qué filas se usen, así que se aplican igual a `train.csv` y a `test.csv`. Las del **pipeline** calculan valores a partir de los datos, así que se ajustan solo con los datos de entrenamiento de cada pliegue.

| # | Problema | Decisión | Razón | Dónde va |
|---|---|---|---|---|
| 1 | Nombres de columnas | Se mantienen los originales | Kaggle exige `[ID_COL]` y `[TARGET]` con esos nombres | — |
| 2 | `Name` es único por fila | Extraer `Title` | Resume sexo y edad (sección 03.7) | Función de reglas fijas |
| 3 | `Cabin` con 77% de faltantes | Crear `HasCabin` y eliminar `Cabin` | Que falte se asocia con el objetivo (sección 03.2) | Función de reglas fijas |
| 4 | `Age` con 20% de faltantes | Comparar `NaN` vs mediana | Sección 07 | Pipeline |
| 5 | Variables de texto | One-hot con `handle_unknown="ignore"` | Categorías nuevas en test no rompen el modelo | Pipeline |
```

**Listo cuando:** cada decisión cita la sección del EDA que la justifica y dice si va en la función o en el pipeline.

---

## Paso 05 | Preparación de los datos

**Objetivo de ejemplo:** aplicar las reglas fijas de la sección 04 con una función, para que `train.csv` y `test.csv` se preparen igual. `df` y `df_test` no se modifican.

Agregar en `Global Functions`:

```python
# Columns removed after extracting their information
COLS_TO_DROP = ["[col_1]", "[col_2]"]

def prepare_features(data):
    """Apply the fixed rules from section 04.

    These rules do not learn anything from the data, so they give the same
    result for train.csv and test.csv. Steps that learn from the data
    (imputation, encoding) are done later inside the pipeline.
    """
    data = data.copy()
    # Decision N: [short description]
    data["[new_feature]"] = ...
    # Decision M: drop the columns that are not features
    return data.drop(columns=COLS_TO_DROP)
```

En la sección:

```python
# Target and features of train.csv
y = df[TARGET]
X = prepare_features(df.drop(columns=[TARGET]))

# Features of test.csv; the ID is kept apart for the submission file
test_ids = df_test[ID_COL]
X_test = prepare_features(df_test)

print("X:", X.shape)
print("y:", y.shape)
print("X_test:", X_test.shape)
print("test_ids:", test_ids.shape)
```

Subsección `#### Comprobación final` con el resultado esperado y una celda de chequeo:

```python
# Both files must have the same columns in the same order
print("Same columns in X and X_test:", list(X.columns) == list(X_test.columns))
print("Columns:", list(X.columns))

# Remaining missing values (they will be filled inside the pipeline)
print("\nMissing values in X:", X.isna().sum()[X.isna().sum() > 0].to_dict())
print("Missing values in X_test:", X_test.isna().sum()[X_test.isna().sum() > 0].to_dict())
```

**Listo cuando:** `X` y `X_test` tienen las mismas columnas en el mismo orden, y solo quedan los faltantes que el pipeline va a rellenar.

---

## Paso 07 | Pipeline y modelo

**Objetivo de ejemplo:** construir el pipeline con los pasos que aprenden de los datos y el modelo con sus parámetros por defecto, evaluarlo con los pliegues `cv` y comparar las opciones pendientes de la sección 04. Si ya existe un baseline en el notebook, se compara con él.

```python
# Cross-validation folds, reused for every model in the notebook
# (if cv already exists, e.g. from a baseline, do not redefine it)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

```python
# Columns grouped by the preparation they need inside the pipeline
numeric_cols = ["[num_1]", "[num_2]"]
categorical_cols = ["[cat_1]", "[cat_2]"]
```

Agregar en `Global Functions`:

```python
def build_pipeline(model_params=None):
    """Build the preprocessing + model pipeline.

    model_params: optional dictionary of model hyperparameters.
    """
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols),
    ])
    model = XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1, **(model_params or {}))
    return Pipeline([
        ("preprocess", preprocess),
        ("model", model),
    ])
```

```python
# return_train_score=True gives the score on the training part of each fold,
# which is used to detect overfitting
scores = cross_validate(
    build_pipeline(), X, y,
    cv=cv, scoring="[official_metric]", return_train_score=True
)
results_df = pd.DataFrame([{
    "model": "Default model",
    "val_mean": scores["test_score"].mean(),
    "val_std": scores["test_score"].std(),
    "train_mean": scores["train_score"].mean(),
}])
results_df["gap_train_val"] = results_df["train_mean"] - results_df["val_mean"]
# If a baseline exists: results_df["baseline"] = baseline_scores.mean()
results_df.round(4)
```

```python
# Features after the pipeline (one-hot creates one column per category)
pipeline_check = build_pipeline().fit(X, y)
list(pipeline_check.named_steps["preprocess"].get_feature_names_out())
```

**Qué debe decir el Hallazgo:** la métrica de validación y su desviación entre pliegues, si supera al baseline (solo si existe) y por cuánto respecto a esa desviación, la diferencia entre train y validación (sobreajuste), y qué opción se eligió en cada decisión pendiente.

---

## Paso 08 | Ajuste de hiperparámetros

**Objetivo de ejemplo:** reducir el sobreajuste del modelo por defecto buscando hiperparámetros con los mismos pliegues, y comprobar el resultado con pliegues nuevos, porque el resultado de una búsqueda es optimista.

```python
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold  # move to 01 | Imports

param_grid = {
    "model__max_depth": [3, 4, 5, 6],
    "model__n_estimators": [100, 300],
    "model__learning_rate": [0.03, 0.1],
    "model__min_child_weight": [1, 5],
    "model__subsample": [0.8, 1.0],
}
search = GridSearchCV(
    build_pipeline(), param_grid,
    cv=cv, scoring="[official_metric]", return_train_score=True, n_jobs=-1
)
search.fit(X, y)

grid_df = pd.DataFrame(search.cv_results_)
grid_df["gap_train_val"] = grid_df["mean_train_score"] - grid_df["mean_test_score"]
cols = ["params", "mean_test_score", "std_test_score", "mean_train_score", "gap_train_val"]
grid_df.sort_values("mean_test_score", ascending=False)[cols].head(10).round(4)
```

```python
# Check the chosen candidates with new folds (different random_state)
# to measure how optimistic the grid result was
cv_check = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
candidates = {
    "Default": {},
    "Best of grid": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
}
for name, params in candidates.items():
    s = cross_validate(build_pipeline(model_params=params), X, y, cv=cv_check, scoring="[official_metric]")
    print(f"{name}: {s['test_score'].mean():.4f} (std {s['test_score'].std():.4f})")
```

**Qué debe decir el Hallazgo:** cuánto bajó el sobreajuste, si las mejores combinaciones son casi iguales (diferencia menor que la desviación entre pliegues), la diferencia entre el resultado de la grilla y el de pliegues nuevos, y qué modelo se eligió (entre empates, el más simple).

---

## Paso 09 | Evaluación e interpretación

**Objetivo de ejemplo:** evaluar el modelo elegido con las métricas definidas en `docs/problem_definition.md`, compararlo con el baseline si existe e interpretar qué features usa más. Las métricas se calculan con `cross_val_predict`: cada registro recibe la predicción de un modelo que no lo vio.

```python
# Hyperparameters chosen in section 08
FINAL_PARAMS = {
    "max_depth": 4,
    "n_estimators": 300,
    "learning_rate": 0.03,
}

# Out-of-fold probabilities
y_proba_cv = cross_val_predict(
    build_pipeline(model_params=FINAL_PARAMS), X, y,
    cv=cv, method="predict_proba"
)[:, 1]
y_pred_cv = (y_proba_cv >= 0.5).astype(int)
```

```python
def classification_metrics(y_true, y_pred):
    """Return the classification metrics defined in docs/problem_definition.md."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

metrics_df = pd.DataFrame({
    "Model": classification_metrics(y, y_pred_cv),
}).T
metrics_df["roc_auc"] = roc_auc_score(y, y_proba_cv)
# If a baseline exists, add a "Baseline" row with classification_metrics(y, y_pred_baseline)
# (its roc_auc is NaN: the baseline has no probabilities)
metrics_df.round(4)
```

```python
RocCurveDisplay.from_predictions(y, y_proba_cv, name="Model")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess (AUC = 0.5)")
plt.title("ROC curve (out-of-fold predictions)")
plt.legend()
plt.show()
```

```python
# Train the final pipeline on all of train.csv
final_pipeline = build_pipeline(model_params=FINAL_PARAMS).fit(X, y)

feature_names = final_pipeline.named_steps["preprocess"].get_feature_names_out()
importances = pd.Series(
    final_pipeline.named_steps["model"].feature_importances_, index=feature_names
).sort_values()

importances.plot(kind="barh", figsize=(8, 7), color="teal")
plt.title("Feature importance")
plt.tight_layout()
plt.show()
```

```python
# Where does the model fail? Accuracy by group
# (if a baseline exists, add baseline_ok=(y_pred_baseline == y).values to compare)
errors_df = X.assign(
    y=y.values,
    model_ok=(y_pred_cv == y.values),
)
errors_df.groupby("[group_feature]")[["model_ok"]].mean().round(3)
```

**Desbalance de clases:** si la clase positiva es rara, agrega PR AUC (`average_precision_score`) y revisa si el umbral 0.5 es el adecuado para la métrica oficial.

**Qué debe decir el Hallazgo:** las métricas (frente al baseline, si existe), si son optimistas (pliegues usados para elegir hiperparámetros), errores, grupos donde mejora y donde no, y qué features usa el modelo. La importancia no indica causalidad.

---

## Paso 10 | Predicción de `test.csv` y archivo de envío

**Objetivo de ejemplo:** predecir `test.csv` con el pipeline final y generar el archivo de envío. El pipeline usa lo aprendido de `train.csv`, sin recalcular nada con `test.csv`.

```python
# X_test already went through prepare_features in section 05
test_predictions = final_pipeline.predict(X_test).astype(int)
# For metrics based on probabilities (ROC AUC, log loss), submit predict_proba(X_test)[:, 1]

submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET: test_predictions,
})

SUBMISSION_PATH = "../reports/submission.csv"
submission.to_csv(SUBMISSION_PATH, index=False)  # index=False avoids an extra column
print(f"File saved: {SUBMISSION_PATH}")
submission.head()
```

```python
# Checks before uploading the file to Kaggle
saved = pd.read_csv(SUBMISSION_PATH)
checks = {
    f"{len(df_test)} rows": len(saved) == len(df_test),
    f"Columns are {ID_COL} and {TARGET}": list(saved.columns) == [ID_COL, TARGET],
    "No missing values": saved.isna().sum().sum() == 0,
    f"{ID_COL} is unique": saved[ID_COL].is_unique,
    f"Same {ID_COL} as test.csv": saved[ID_COL].equals(df_test[ID_COL]),
}
for check, passed in checks.items():
    print(f"{'OK  ' if passed else 'FAIL'} {check}")
```

**Qué debe decir el Hallazgo:** que el archivo cumple el formato de envío, la distribución de las predicciones frente a `train.csv` (y al baseline, si existe), y el resultado esperado en Kaggle según la validación.

---

## Paso 11 | Conclusiones y limitaciones

**Qué crear:** una sección markdown, sin código. Se escribe después de conocer la nota de Kaggle.

```markdown
# 11 | Conclusiones y limitaciones

### Resumen
Qué se entrenó, con qué datos, qué preparación y qué modelo final.

| Modelo | Validación cruzada | Nota en Kaggle |
|---|---|---|
| Baseline y experimentos (si existen) | | |
| Modelo por defecto | | — |
| Modelo final | | |

### Hipótesis y criterios de éxito
Se toman de `docs/problem_definition.md`. Para cada criterio:

| Criterio | Resultado | Evidencia |
|---|---|---|
| | Cumplido / Parcialmente / No cumplido | |

### Lo que se aprendió
Hallazgos que sirven para el siguiente proyecto, con números.

### Limitaciones
Tamaño de los datos, decisiones tomadas con los mismos datos, grupos difíciles.

### Siguientes pasos
Mejoras concretas, ordenadas por lo que se espera que aporten.
```

**Listo cuando:** cada criterio de éxito de `docs/problem_definition.md` tiene un resultado y su evidencia.

---

## Baseline y experimentos (bajo demanda)

El baseline y los experimentos **no forman parte de la secuencia 00 a 11**. Se hacen solo cuando el usuario los pide por su nombre, por ejemplo:

- `Usa guia_notebook para hacer el baseline`
- `Usa guia_notebook para hacer el experimento 2: agregar la feature X`

Cuando el prompt los mencione, la IA sigue esta sección. Aplican las reglas generales de «Reglas para la IA» (leer el notebook antes, no inventar números, no modificar secciones anteriores, imports en `01 | Imports` y funciones en `Global Functions`). Requisito previo: existen `X`, `y` (Paso 05). Si faltan, la IA lo dice y no los crea por su cuenta.

### Baseline

**Qué crear:** una sección `# Baseline` con el patrón título y objetivo, código y `## Hallazgos`. Se coloca al final del notebook, después de lo último que exista. Si el notebook ya tiene un baseline, la IA pregunta antes de reemplazarlo.

**Objetivo de ejemplo:** medir el rendimiento de una regla simple como referencia contra la cual comparar los modelos. Se evalúa con los mismos pliegues `cv` que usarán los modelos, así la comparación es justa.

**Cómo elegir la regla:** la más simple basada en el EDA (la feature con mayor diferencia en el objetivo), o la clase mayoritaria si no hay una regla clara. En regresión: la media o la mediana. La métrica es la oficial de `docs/problem_definition.md`.

```python
# Cross-validation folds, reused for every model in the notebook
# (define it here only if cv does not exist yet)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

```python
def baseline_predict(data):
    """Baseline rule: [describe the rule]."""
    return (data["[feature]"] == "[value]").astype(int)

# The rule does not learn anything, so only the validation part of each fold is used
baseline_scores = []
for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
    y_pred = baseline_predict(X.iloc[val_idx])
    score = accuracy_score(y.iloc[val_idx], y_pred)  # use the official metric
    baseline_scores.append(score)
    print(f"Fold {fold}: score = {score:.4f}")

baseline_scores = np.array(baseline_scores)
print(f"\nMean score: {baseline_scores.mean():.4f} (std {baseline_scores.std():.4f})")
```

```python
y_pred_baseline = baseline_predict(X)
baseline_metrics = pd.Series({
    "accuracy": accuracy_score(y, y_pred_baseline),
    "precision": precision_score(y, y_pred_baseline),
    "recall": recall_score(y, y_pred_baseline),
    "f1": f1_score(y, y_pred_baseline),
}).round(4)
display(baseline_metrics)

ConfusionMatrixDisplay.from_predictions(y, y_pred_baseline, cmap="Blues")
plt.title("Baseline confusion matrix")
plt.show()
```

**Qué debe decir el Hallazgo:** la métrica media y su desviación entre pliegues (cuánto varía solo por azar), los falsos positivos y negativos y a qué grupos corresponden, y qué debería corregir un modelo.

### Experimento N

**Qué crear:** una sección `# Experimento N | [título corto]` al final del notebook, sin tocar los experimentos anteriores. `N` es el número que dio el usuario; si no lo dio, el siguiente libre. Un experimento cambia **una sola cosa** respecto a la referencia, para saber qué causó la diferencia.

Estructura:

1. **Markdown de objetivo:**
   ```markdown
   # Experimento N | [título]

   **Hipótesis:** qué se espera que pase y por qué (con base en el EDA).
   **Cambio:** qué se modifica (feature, modelo, hiperparámetros, tratamiento de clases).
   **Referencia:** con qué se compara (baseline, modelo por defecto o experimento anterior) y su valor.
   ```
2. **Código**, siguiendo la regla contra data leakage:
   - Una feature nueva o regla fija → se agrega como función en `Global Functions` y se aplica igual a train y test. No se modifica `prepare_features()` de la sección 05; se crea una función nueva o se compone con ella.
   - Un modelo, una imputación, una codificación o un escalado → dentro de un `Pipeline` con `build_pipeline()` o un pipeline nuevo, sin ajustar nada fuera de los pliegues.
   - Se evalúa con `cv`, la métrica oficial y `cross_validate(..., return_train_score=True)`. Nunca con otros pliegues, salvo que sea una comprobación declarada (como en el Paso 08).
   - Los resultados se guardan en un DataFrame con las columnas `experiment`, `val_mean`, `val_std`, `train_mean` y `gap_train_val`. Cada experimento agrega una fila a ese DataFrame (`experiments_df`), de modo que se puedan comparar todos.
3. **Markdown de Hallazgos:** valor frente a la referencia y frente a la desviación entre pliegues (una mejora menor que la desviación no es evidencia), diferencia train y validación, si la hipótesis se cumple, y si el cambio pasa al modelo final. No se cambian `FINAL_PARAMS` ni `final_pipeline` salvo que el usuario lo pida.

**Listo cuando:** el experimento se evaluó con `cv`, su resultado está en `experiments_df` y los Hallazgos responden a la hipótesis con números reales.
