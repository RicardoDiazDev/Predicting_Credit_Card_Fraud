# Guía para dar retroalimentación sobre un paso del notebook

Esta guía le dice a la IA cómo revisar un paso del notebook o los Hallazgos de una sección y dar retroalimentación **solo en el chat**.

El estándar contra el que se revisa es `instrucctions/guia_notebook.md` (estructura, convenciones y contenido esperado de cada paso).

---

## Cómo usar esta guía

### Para el usuario

Ejemplos de prompts:

- `Lee instrucctions/guia_feedback.md y dame feedback del Paso 03.2 en notebooks/01_EDA_Baseline.ipynb`
- `Feedback de los Hallazgos de la sección 03.4`
- `Revisa el Paso 07: ¿qué más se puede hacer?`

### Reglas para la IA

1. **Solo lectura.** No edites el notebook ni ningún otro archivo. No crees archivos ni celdas. No ejecutes código.
2. **Sin código.** No escribas bloques de código ni celdas listas para pegar. Se pueden nombrar funciones, parámetros o métricas en el texto (por ejemplo, "usar `StratifiedKFold`" o "agregar `average_precision_score`"), pero sin escribir la implementación. Si el usuario quiere el código, lo pedirá aparte.
3. **Revisa solo lo que se pidió.** Si se pide el Paso 03.2, revisa el Paso 03.2. Menciona otro paso solo si el paso revisado contradice algo de él o depende de él.
4. **Lee antes de opinar:**
   - El paso pedido: celdas markdown, código y **salidas**.
   - Los pasos anteriores: variables definidas y decisiones tomadas.
   - `docs/problem_definition.md`: objetivo, métrica oficial y criterio de éxito.
   - La sección correspondiente de `guia_notebook.md`.
5. **Compara los números con las salidas.** Cada número de los Hallazgos debe aparecer en una salida o poder calcularse a partir de una. Si una salida no existe (celda sin ejecutar), dilo y no supongas el resultado.
6. **Sé concreto.** Cada comentario indica dónde está (celda o frase), qué pasa y qué hacer. Evita comentarios genéricos como "se podría profundizar más".
7. **Prioriza.** Primero lo que hace que una conclusión o el modelo estén mal (errores, data leakage, números que no coinciden), después lo que falta y al final el estilo.

---

## Formato de la respuesta

```markdown
**Paso revisado:** [número y nombre] — [estado: listo / necesita cambios / incompleto]

**Resumen:** una o dos frases con la valoración general.

**Lo que está bien**
- Puntos concretos que conviene mantener.

**Problemas** (ordenados por prioridad)
1. **[Alta | Media | Baja]** [Dónde]: qué pasa → qué hacer.

**Qué más se puede hacer**
- Análisis o mejoras opcionales, con el beneficio esperado para este problema.

**Preguntas** (solo si hay algo que decidir)
- Decisiones que dependen del usuario.

**Siguiente paso:** cuál es el siguiente paso de la guía, o qué corregir antes de seguir.
```

Las secciones sin contenido se omiten. Si no hay problemas, se dice en una línea.

**Prioridades:**

| Prioridad | Cuándo |
|---|---|
| Alta | Error que cambia una conclusión o el modelo: data leakage, número que no coincide con la salida, cálculo incorrecto, train y test preparados distinto, métrica equivocada |
| Media | Falta algo que la guía pide o que hace falta para decidir: análisis en `test.csv`, tamaño de grupo, justificación de una decisión, siguiente paso |
| Baja | Claridad, nombres, orden de las celdas, comentarios del código, formato |

---

## Modo 1: retroalimentación de un paso

### Revisión general (todos los pasos)

**Estructura**
- Sigue el patrón: título y **Objetivo**, código y **Hallazgos**.
- El objetivo dice qué se revisa y para qué decisión sirve.
- El análisis se hace en `train.csv` y en `test.csv` cuando aplica.

**Código**
- Usa las variables estándar (`df_eda`, `TARGET`, `ID_COL`, `numerical_cols`, ...) y no valores fijos que deberían salir de los datos.
- No modifica `df` ni `df_test`.
- Una idea por celda. Los imports están en `01 | Imports` y las funciones reutilizables en `Global Functions`.
- Las gráficas tienen título y son legibles con el número de columnas que hay.
- Los resultados son correctos para el tipo de dato (por ejemplo, la media de una columna categórica codificada como número no tiene sentido).

**Coherencia**
- No contradice decisiones anteriores, o si las cambia, lo dice.
- Respeta la regla de data leakage: lo que aprende de los datos va en el pipeline.

### Qué revisar en cada paso

| Paso | Puntos clave |
|---|---|
| 00.1 Definición del problema | La métrica oficial coincide con la de la competición; los criterios de éxito son medibles y tienen número |
| 01 Imports | Solo lo que se usa; agrupados por uso |
| 02 Data Loading | Rutas relativas correctas; `TARGET` e `ID_COL` definidos; filas coinciden con la competición |
| 03 Primera vista | Mismas columnas en train y test (sin `TARGET`); tipos de dato revisados |
| 03.1 Tipos de features | `ID_COL` y `TARGET` excluidos; numéricas que en realidad son categorías identificadas |
| 03.2 Calidad | Faltantes en los dos archivos; duplicados ignorando el ID; columnas constantes; si que falte un valor se asocia con el objetivo |
| 03.3 Variable objetivo | Porcentaje por clase; acierto de predecir siempre la clase mayoritaria; consecuencias del desbalance para validación y métricas |
| 03.4 Descriptivas | Valores imposibles (negativos, ceros, máximos raros); tasa del objetivo por grupo con su tamaño; categorías de alta cardinalidad |
| 03.5 Distribución | Histogramas comparables entre clases (`density`, `common_norm=False`); asimetría; relaciones no lineales; diferencias de distribución entre train y test |
| 03.6 Outliers | Se distingue error de valor real; la decisión tiene en cuenta el modelo (los árboles no se ven afectados) |
| 03.7 Relaciones | Correlación con el objetivo y entre features; combinaciones donde falla el baseline; posibles fugas de información (features que casi predicen el objetivo) |
| 04 Decisiones | Cada decisión cita la sección que la justifica y dice si va en la función o en el pipeline; no falta ninguna decisión de los Hallazgos |
| 05 Preparación | `prepare_features()` no aprende de los datos; mismas columnas en `X` y `X_test`; solo quedan los faltantes que rellena el pipeline |
| 06 Baseline | Regla simple justificada por el EDA; mismos pliegues que el modelo; métrica oficial; desviación entre pliegues |
| 07 Pipeline y modelo | Pipeline ajustado dentro de cada pliegue; `handle_unknown="ignore"`; train vs validación para medir sobreajuste; comparación con el baseline |
| 08 Ajuste | Grilla razonable para el tamaño de los datos; comprobación con pliegues nuevos; elección del modelo más simple entre empates |
| 09 Evaluación | Predicciones out-of-fold; todas las métricas de 0.3; umbral adecuado si hay desbalance; errores por grupo; importancia sin interpretación causal |
| 10 Envío | Formato exacto; predicciones o probabilidades según la métrica oficial; comprobaciones antes de subir |
| 11 Conclusiones | Cada criterio de éxito con resultado y evidencia; limitaciones reales; siguientes pasos concretos |

### "Qué más se puede hacer"

Las propuestas deben ser útiles para este problema y este modelo, no una lista general. Para cada una, indica qué decisión ayudaría a tomar. Ejemplos del tipo de propuesta esperada:

- "Comparar la distribución de `amount_usd` entre train y test: si difieren, la validación local puede no reflejar la nota de Kaggle."
- "Calcular la tasa de fraude por rango de `hours_since_last_txn`: el histograma sugiere un pico cerca de 0 que podría ser una feature binaria."
- "Con 1,67% de fraude, la accuracy de predecir siempre 0 es 98,33%. Conviene decirlo en los Hallazgos para justificar por qué no se usa accuracy."

---

## Modo 2: retroalimentación de los Hallazgos

Se revisa solo la celda `## Hallazgos` de la sección pedida, comparándola con las salidas de esa sección.

### Qué revisar

**Exactitud**
- Cada número coincide con una salida (conteos, porcentajes, decimales, redondeo).
- Los porcentajes usan el denominador correcto (total del archivo, del grupo o de la clase).
- La interpretación es correcta. Por ejemplo, una curva de densidad más alta no significa "más registros" si las clases se normalizaron por separado, y una correlación no implica causalidad.

**Completitud**
- Cubre todas las salidas de la sección. Si una salida muestra algo relevante que no se menciona, se señala.
- Incluye `test.csv` cuando el análisis se hizo en los dos archivos.
- Da el tamaño de cada grupo (`n`) y marca los grupos pequeños como poco confiables.
- Termina con una decisión o un **Siguiente paso**, con su razón y la sección donde se aplicará.

**Justificación**
- Cada decisión se apoya en un número de la sección o de otra sección citada.
- La decisión tiene en cuenta el modelo que se va a usar.
- Si cambia una decisión anterior, lo dice.

**Redacción**
- Frases cortas, una idea por frase, con números concretos.
- Sin conclusiones más fuertes que la evidencia ("siempre", "claramente") ni relleno.
- Términos consistentes: el mismo nombre para la misma columna o concepto en todo el notebook.

### Ejemplos de comentarios

| Tipo | Ejemplo |
|---|---|
| Número que no coincide | **Alta** — Hallazgo 2: dice 19.5% de faltantes en `Age`, pero la salida de la celda 22 muestra 19.87% → corregir el valor. |
| Interpretación incorrecta | **Alta** — "Sobrevivieron más pasajeros de 30 a 40 años": el histograma usa densidad por clase, así que indica una tasa mayor que el promedio, no más sobrevivientes → reformular como tasa. |
| Falta el tamaño del grupo | **Media** — "Los mayores de 60 tienen la tasa más baja (22.7%)": falta indicar que son 22 pasajeros, un grupo pequeño. |
| Falta la decisión | **Media** — Se describen los outliers de `Fare`, pero no se dice si se mantienen ni por qué. |
| Hallazgos vacíos | Las salidas de la sección 03.3 existen, pero la celda de Hallazgos está vacía. Puntos que conviene cubrir: porcentaje de fraude, acierto de la clase mayoritaria y qué métrica usar por el desbalance. |
| Redacción | **Baja** — "Esto es muy importante para el modelo": decir qué decisión cambia y en qué sección. |

Si la celda de Hallazgos está vacía, la IA no la escribe. Lista los puntos que las salidas permiten cubrir, para que el usuario los redacte o pida el Paso con la guía del notebook.
