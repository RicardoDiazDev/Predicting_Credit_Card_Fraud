# Guía para el notebook `00_Data_loading`

## Propósito

Esta guía contiene el prompt para crear o actualizar el notebook de carga inicial y su informe persistente. El flujo permite ejecutar una vez la inspección de `train.csv` y `test.csv`, conservar los resultados en `reports/data_loading_report.md` y consultarlos después sin volver a ejecutar el notebook.

También exige una prueba automatizada que compruebe que el informe continúa reflejando los CSV reales. Si los datos cambian, la prueba debe fallar hasta que se regenere y revise el informe.

## Cuándo usarla

Usa el prompt de esta guía para trabajar exclusivamente en la carga y revisión inicial de los datos. No avances hacia EDA, preparación, modelado, entrenamiento ni generación de predicciones.

Antes de aplicarlo, lee:

- `docs/problem_definition.md`
- `notebooks/00_Data_loading.ipynb`, si ya existe
- `reports/data_loading_report.md`, si ya existe
- `notebooks/instrucctions/guia_notebook.md`
- `pyproject.toml` y las dependencias de prueba disponibles

## Prompt para la IA

```text
Actúa como ingeniero de datos y de calidad para este proyecto de clasificación de fraude. Implementa o actualiza únicamente el flujo de carga inicial, el informe persistente de datos y la prueba que asegura que el informe coincide con los archivos fuente.

Contexto y límites:
- Los archivos fuente son `data/raw/train.csv` y `data/raw/test.csv`.
- La variable objetivo es `is_fraud` y el identificador es `id`.
- Desde `notebooks/`, las rutas deben ser `../data/raw/train.csv` y `../data/raw/test.csv`.
- Respeta las convenciones de `notebooks/instrucctions/guia_notebook.md`: Markdown en español; comentarios y docstrings de código en inglés y breves; una responsabilidad por celda; no modificar `df` ni `df_test`.
- No inventes resultados. Los números del informe deben proceder de la ejecución real de los CSV actuales.
- No realices EDA, transformaciones, imputación, ingeniería de variables, modelado ni submission.

Entregables:

1. `notebooks/00_Data_loading.ipynb`
   - Debe tener un objetivo que explique que carga los dos datasets sin modificarlos y revisa su estructura inicial.
   - Debe definir `DATA_PATH`, `DATA_PATH_TEST`, `TARGET` e `ID_COL`.
   - Debe cargar ambos CSV con una función `load_dataset()` que produzca errores claros para ruta inexistente, CSV vacío o CSV inválido.
   - Debe mostrar para train y test, en celdas separadas cuando aplique: dimensiones, primeras filas e información de columnas y tipos.
   - Debe tener una sección de comprobaciones de carga que calcule los datos requeridos para el informe: esquema y orden de columnas, tipos, valores faltantes, duplicados completos, duplicados sin `id`, unicidad de IDs, solapamiento de IDs y distribución de `is_fraud`.
   - Debe incluir una celda final que genere o actualice `../reports/data_loading_report.md` desde los resultados calculados. La ejecución completa del notebook debe ser suficiente para regenerar el informe.
   - Mantén el notebook ejecutable desde el directorio `notebooks/`. No uses rutas absolutas.

2. Lógica reutilizable para el informe
   - Si la lógica de carga, perfilado o renderizado necesita probarse, extráela a un módulo importable bajo `src/`, por ejemplo `src/data_loading.py`. El notebook debe importar esas funciones en vez de duplicarlas.
   - La lógica debe recibir DataFrames ya cargados y devolver métricas estructuradas, sin imprimir ni modificar los DataFrames de entrada.
   - La función que escribe el informe debe crear contenido Markdown determinista en UTF-8. Si los datos no cambian, dos ejecuciones deben generar el mismo contenido.
   - No guardes resultados derivados dentro de `data/raw/` y no sobrescribas los CSV fuente.

3. `reports/data_loading_report.md`
   - Debe indicar como fuentes `data/raw/train.csv` y `data/raw/test.csv`, y que el objetivo es `is_fraud`.
   - Debe incluir una tabla con filas, columnas y contenido de train/test.
   - Debe indicar explícitamente si las columnas de `test.csv` son exactamente las de `train.csv` al excluir `is_fraud`, incluido el orden, y que `is_fraud` solo está en train.
   - Debe informar de tipos de datos comunes, faltantes, duplicados completos, duplicados después de excluir `id`, unicidad de `id` y solapamiento entre IDs de train y test.
   - Debe incluir una tabla de distribución de `is_fraud` con conteos y porcentajes. Explica que `0` es legítima y `1` es fraude, que las clases están desbalanceadas y que la métrica oficial es ROC AUC basada en probabilidades.
   - Puede incluir un diccionario de variables solo si cada definición distingue con claridad entre información documentada y descripciones inferidas de nombres o rangos observados.
   - El informe debe conservar cifras concretas calculadas al ejecutarse. No uses marcadores como `[número]`, resultados simulados ni fechas falsamente afirmadas.

4. `tests/test_data_loading_report.py`
   - Crea una prueba de integración que cargue los CSV reales y lea `reports/data_loading_report.md` sin ejecutar el notebook.
   - La prueba debe calcular de forma independiente, desde los CSV, las dimensiones de ambos archivos, el esquema ordenado, los faltantes, ambos tipos de duplicados, la unicidad y disyunción de IDs, y los conteos y porcentajes de `is_fraud`.
   - La prueba debe verificar que esas cifras y conclusiones aparecen correctamente en el informe. Las aserciones deben detectar discrepancias reales, por ejemplo, una cantidad de filas equivocada, una distribución de clases desactualizada o una conclusión errónea sobre columnas, faltantes, duplicados o IDs.
   - La prueba no debe exigir rangos descriptivos, importancias, resultados de modelos ni una puntuación ROC AUC concreta, porque no son contratos estables de la carga.
   - Si se prueban dimensiones exactas o conteos de clase como snapshots, documenta en el test que son dependientes de la versión actual de los CSV. La validación principal debe comparar el informe con los valores que se recalculan dinámicamente desde los archivos reales.
   - Usa `pytest`, nombres `test_...`, rutas resueltas desde la raíz del repositorio y mensajes de aserción que expliquen qué parte del informe está desactualizada.
   - El test debe ser de solo lectura: no debe modificar los CSV, el notebook ni el informe. No debe requerir acceso a red.

Validación final:
- Ejecuta el notebook completo una vez para generar el informe con los datos reales.
- Ejecuta `pytest` para la prueba nueva.
- Revisa el informe generado y confirma que contiene valores calculados, no valores inventados.
- Informa los archivos creados o modificados, el comando de prueba ejecutado y cualquier limitación encontrada.
```

## Contrato de calidad que debe proteger la prueba

La prueba debe recalcular desde los CSV y contrastar con el informe estos hechos:

| Área | Invariante |
|---|---|
| Esquema | `train.csv` contiene `is_fraud`; `test.csv` no. Al eliminar `is_fraud` de train, las columnas coinciden con test en nombre y orden. |
| Identificador | `id` aparece en ambos archivos, es único en cada uno y no se solapa entre train y test. |
| Calidad | El informe refleja los conteos reales de faltantes, duplicados completos y duplicados al excluir `id`. |
| Objetivo | `is_fraud` tiene valores binarios y el informe contiene sus conteos y porcentajes reales. |
| Trazabilidad | Filas, columnas y conclusiones del informe proceden de los CSV existentes en `data/raw/`. |

Las dimensiones y la distribución de clases son snapshots válidos de la versión de datos actual. Si se sustituyen o actualizan los CSV, que la prueba falle es el comportamiento esperado: se debe ejecutar el notebook para regenerar el informe y revisar los cambios antes de aceptar la nueva instantánea.

## Criterio de finalización

El trabajo está terminado solo cuando:

1. `notebooks/00_Data_loading.ipynb` carga e inspecciona ambos CSV sin alterar los originales.
2. Una única ejecución completa del notebook actualiza `reports/data_loading_report.md` con cifras reales.
3. `tests/test_data_loading_report.py` recalcula los datos necesarios y detecta si el informe no coincide con los CSV.
4. La prueba pasa con los archivos actuales y no hay resultados fabricados en el informe.
