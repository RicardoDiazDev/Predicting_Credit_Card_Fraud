# Instrucciones para agentes de IA

## Contexto del proyecto

El contexto del proyecto (problema, datos, métrica y criterio de éxito) está en `docs/problem_definition.md`. Léelo cuando necesites entender el objetivo o tomar una decisión que dependa de él. No hace falta leerlo para tareas que no lo requieran.

## Entorno virtual

Ejecuta Python siempre con el entorno virtual del proyecto (`.venv`), no con el Python del sistema. Las librerías del proyecto solo están instaladas ahí. Antes de cualquier comando de Python, actívalo desde la raíz del proyecto:

```
.venv\Scripts\Activate.ps1
```

Si no puedes activarlo, usa la ruta completa: `.venv\Scripts\python.exe` en lugar de `python`.

## Notebooks

### Leer y modificar

No edites los `.ipynb` a mano ni crees scripts temporales para modificarlos. Usa `scripts/nb.py` desde la raíz del proyecto:

| Para | Comando |
|---|---|
| Ver el índice de celdas | `python scripts/nb.py list NOTEBOOK` |
| Leer código y markdown, sin salidas | `python scripts/nb.py show NOTEBOOK --cells 3,5-8` |
| Leer solo las salidas de texto | `python scripts/nb.py outputs NOTEBOOK --cells 3,5-8` |
| Añadir celdas | `python scripts/nb.py add NOTEBOOK [--after CELDA] [--unless TEXTO]` |
| Reemplazar una celda | `python scripts/nb.py replace NOTEBOOK --cell CELDA` |
| Borrar celdas | `python scripts/nb.py delete NOTEBOOK --cell CELDA` |

- `CELDA` es el número de la celda (0, 1, ...) o su id.
- Para leer un notebook usa `list`, `show` y `outputs` en lugar de abrir el `.ipynb`. Así no se cargan las salidas completas ni el JSON.
- `add` y `replace` leen las celdas del borrador `notebooks/_drafts/cells.txt`. Cada celda empieza con una línea de cabecera:

  ```
  # %% [markdown]
  ### Markdown normal, sin comentar
  # %%
  print("código")
  ```

- El script conserva las salidas de las demás celdas, comprueba la sintaxis antes de guardar y deja una copia de la versión anterior en `notebooks/_drafts/backups/`.
- Si `scripts/nb.py` no existe en el proyecto, avisa al usuario antes de modificar un notebook de otra forma.

### Reglas

- **No ejecutes celdas** salvo que el usuario lo pida. Las ejecuta el usuario.
- Antes de modificar un notebook, recuerda al usuario que lo **guarde** en el editor, para que no se sobrescriban sus cambios.
- **Cada celda de código lleva antes una celda markdown en español** que explique qué hace y por qué. El usuario está aprendiendo: usa un lenguaje sencillo y poco técnico.
- Cada celda debe tener un propósito claro. No añadas celdas que no se hayan pedido.
