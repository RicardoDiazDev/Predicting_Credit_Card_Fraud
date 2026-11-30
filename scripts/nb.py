"""Read and edit Jupyter notebooks from the command line, keeping the outputs.

Commands (run from the project root):

    python scripts/nb.py list     NOTEBOOK
    python scripts/nb.py show     NOTEBOOK [--cells SPEC]
    python scripts/nb.py outputs  NOTEBOOK [--cells SPEC] [--max-lines N]
    python scripts/nb.py add      NOTEBOOK [--after CELL] [--unless TEXT] [--draft PATH] [--keep-draft]
    python scripts/nb.py replace  NOTEBOOK --cell CELL [--draft PATH] [--keep-draft]
    python scripts/nb.py delete   NOTEBOOK --cell CELL [--cell CELL ...]

CELL is a cell index (0, 1, ...) or a cell id. SPEC is a list of CELLs and
index ranges, for example "3,5-8,eda3-load". Without --cells, every cell.

The cells for ``add`` and ``replace`` are read from a draft file
(default: notebooks/_drafts/cells.txt). Each cell starts with a header line:

    # %% [markdown]
    ### Plain markdown, not commented
    # %%
    print("python code")

A header can set the cell id: ``# %% [markdown] id=my-id`` or ``# %% id=my-id``.
After a successful add/replace the draft is emptied (unless --keep-draft).

Every command that writes:
- keeps the outputs of the cells it does not touch;
- checks that code cells have no syntax errors and that the notebook is valid;
- saves a copy of the previous version in notebooks/_drafts/backups/.

Save the notebook in the editor before running a command that writes.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRAFTS_DIR = PROJECT_ROOT / "notebooks" / "_drafts"
DEFAULT_DRAFT = DRAFTS_DIR / "cells.txt"
BACKUP_DIR = DRAFTS_DIR / "backups"

HEADER_RE = re.compile(r"^# %%(?:\s*\[(markdown|md)\])?(?:\s+id=(\S+))?\s*$")
RANGE_RE = re.compile(r"^(\d+)-(\d+)$")


# ---------------------------------------------------------------- helpers

def load(path: Path):
    if not path.exists():
        sys.exit(f"Notebook not found: {path}")
    return nbformat.read(path, as_version=4)


def resolve_cell(nb, ref: str) -> int:
    """Index of a cell given its index or its id."""
    if ref.isdigit():
        index = int(ref)
        if index >= len(nb.cells):
            sys.exit(f"Cell index {index} out of range (notebook has {len(nb.cells)} cells).")
        return index
    for i, cell in enumerate(nb.cells):
        if cell.get("id") == ref:
            return i
    sys.exit(f"No cell with id {ref!r}.")


def resolve_spec(nb, spec: str | None) -> list[int]:
    if not spec:
        return list(range(len(nb.cells)))
    indices: list[int] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        match = RANGE_RE.match(part)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            indices.extend(i for i in range(start, end + 1) if i < len(nb.cells))
        else:
            indices.append(resolve_cell(nb, part))
    return indices


def first_line(source: str, width: int = 90) -> str:
    line = next((ln.strip() for ln in source.splitlines() if ln.strip()), "")
    return line if len(line) <= width else line[: width - 3] + "..."


def check_syntax(source: str) -> None:
    """Raise SyntaxError if the code is not valid Python (IPython magics are ignored)."""
    lines = ["pass" if ln.lstrip().startswith(("%", "!")) else ln for ln in source.splitlines()]
    ast.parse("\n".join(lines))


def parse_draft(path: Path):
    """Cells of the draft file (see the module docstring for the format)."""
    if not path.exists():
        sys.exit(f"Draft not found: {path}")
    # utf-8-sig also reads files with a BOM (Windows PowerShell adds one)
    text = path.read_text(encoding="utf-8-sig")
    cells, kind, cell_id, buffer = [], None, None, []

    def flush():
        if kind is None:
            return
        source = "\n".join(buffer).strip("\n")
        cell = new_markdown_cell(source) if kind == "markdown" else new_code_cell(source)
        if cell_id:
            cell["id"] = cell_id
        cells.append(cell)

    for line in text.splitlines():
        match = HEADER_RE.match(line)
        if match:
            flush()
            kind = "markdown" if match.group(1) else "code"
            cell_id, buffer = match.group(2), []
        elif kind is not None:
            buffer.append(line)
        elif line.strip():
            sys.exit("The draft must start with a '# %%' header line.")
    flush()

    if not cells:
        sys.exit(f"The draft {path} has no cells.")
    return cells


def fit_cells_to_notebook(nb, cells):
    """Old notebooks (nbformat < 4.5) do not allow cell ids."""
    if nb.nbformat_minor < 5:
        for cell in cells:
            cell.pop("id", None)
    else:
        existing = {c.get("id") for c in nb.cells}
        for cell in cells:
            if cell.get("id") in existing:
                sys.exit(f"Cell id {cell['id']!r} already exists in the notebook.")
    return cells


def save(nb, path: Path) -> None:
    """Validate, back up the previous version and write atomically."""
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            try:
                check_syntax(cell.source)
            except SyntaxError as err:
                sys.exit(f"Syntax error in cell {i} (line {err.lineno}): {err.msg}. Nothing was saved.")
    nbformat.validate(nb)

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, BACKUP_DIR / path.name)

    tmp = path.with_suffix(".ipynb.tmp")
    nbformat.write(nb, tmp)
    os.replace(tmp, path)


def clear_draft(path: Path, keep: bool) -> None:
    if not keep:
        path.write_text("", encoding="utf-8")


# ---------------------------------------------------------------- output text

def output_text(output) -> list[str]:
    kind = output.get("output_type")
    if kind == "stream":
        return output.get("text", "").splitlines()
    if kind in ("execute_result", "display_data"):
        data = output.get("data", {})
        if "text/plain" in data and not any(k.startswith("image/") for k in data):
            return data["text/plain"].splitlines()
        if any(k.startswith("image/") for k in data):
            return ["[image]"]
        return [f"[{', '.join(data)}]"]
    if kind == "error":
        tail = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in output.get("traceback", [])[-3:]]
        return [f"ERROR {output.get('ename')}: {output.get('evalue')}", *tail]
    return [f"[{kind}]"]


def clean_lines(lines: list[str], max_lines: int) -> list[str]:
    """Hide repeated warnings and cut long outputs."""
    seen_warnings: set[str] = set()
    cleaned, hidden = [], 0
    skip_next = False
    for line in lines:
        if skip_next:
            skip_next = False
            if line.strip().startswith(("warnings.warn(", "return ")):
                hidden += 1
                continue
        if "Warning" in line:
            if line in seen_warnings:
                hidden += 1
                skip_next = True
                continue
            seen_warnings.add(line)
        cleaned.append(line)
    if hidden:
        cleaned.append(f"[{hidden} repeated warning lines hidden]")
    if len(cleaned) > max_lines:
        half = max_lines // 2
        cut = len(cleaned) - 2 * half
        cleaned = [*cleaned[:half], f"[... {cut} lines hidden ...]", *cleaned[-half:]]
    return cleaned


# ---------------------------------------------------------------- commands

def cmd_list(args):
    nb = load(args.notebook)
    for i, cell in enumerate(nb.cells):
        n_out = len(cell.get("outputs", [])) if cell.cell_type == "code" else "-"
        kind = "md  " if cell.cell_type == "markdown" else "code"
        print(f"{i:>3} {kind} id={cell.get('id', '-'):<12} out={n_out:<2} | {first_line(cell.source)}")


def cmd_show(args):
    nb = load(args.notebook)
    for i in resolve_spec(nb, args.cells):
        cell = nb.cells[i]
        extra = f" exec={cell.get('execution_count')}" if cell.cell_type == "code" else ""
        print(f"===== [{i}] {cell.cell_type} id={cell.get('id', '-')}{extra}")
        print(cell.source)


def cmd_outputs(args):
    nb = load(args.notebook)
    for i in resolve_spec(nb, args.cells):
        cell = nb.cells[i]
        if cell.cell_type != "code":
            continue
        lines = [ln for out in cell.get("outputs", []) for ln in output_text(out)]
        if not lines and args.cells is None:
            continue
        print(f"===== [{i}] id={cell.get('id', '-')} exec={cell.get('execution_count')} | {first_line(cell.source, 60)}")
        print("\n".join(clean_lines(lines, args.max_lines)) if lines else "[no output]")


def cmd_add(args):
    nb = load(args.notebook)
    if args.unless and any(args.unless in c.source for c in nb.cells):
        sys.exit(f"Not added: the notebook already contains {args.unless!r}.")
    cells = fit_cells_to_notebook(nb, parse_draft(args.draft))
    position = len(nb.cells) if args.after is None else resolve_cell(nb, args.after) + 1
    nb.cells[position:position] = cells
    save(nb, args.notebook)
    clear_draft(args.draft, args.keep_draft)
    print(f"Added {len(cells)} cells at position {position}. Total cells: {len(nb.cells)}.")


def cmd_replace(args):
    nb = load(args.notebook)
    index = resolve_cell(nb, args.cell)
    old_id = nb.cells[index].get("id")
    cells = parse_draft(args.draft)
    del nb.cells[index]
    cells = fit_cells_to_notebook(nb, cells)
    # The first new cell keeps the id of the replaced cell, so references to it still work
    if old_id and nb.nbformat_minor >= 5:
        cells[0]["id"] = old_id
    nb.cells[index:index] = cells
    save(nb, args.notebook)
    clear_draft(args.draft, args.keep_draft)
    print(f"Replaced cell {index} with {len(cells)} cell(s). Its old output was removed.")


def cmd_delete(args):
    nb = load(args.notebook)
    indices = sorted({resolve_cell(nb, ref) for ref in args.cell}, reverse=True)
    for i in indices:
        print(f"Deleted [{i}] {nb.cells[i].cell_type}: {first_line(nb.cells[i].source)}")
        del nb.cells[i]
    save(nb, args.notebook)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def notebook_arg(p):
        p.add_argument("notebook", type=Path)
        return p

    notebook_arg(sub.add_parser("list", help="index of cells")).set_defaults(func=cmd_list)

    p = notebook_arg(sub.add_parser("show", help="cell sources, without outputs"))
    p.add_argument("--cells")
    p.set_defaults(func=cmd_show)

    p = notebook_arg(sub.add_parser("outputs", help="text outputs, without images or repeated warnings"))
    p.add_argument("--cells")
    p.add_argument("--max-lines", type=int, default=60)
    p.set_defaults(func=cmd_outputs)

    p = notebook_arg(sub.add_parser("add", help="insert the draft cells"))
    p.add_argument("--after", help="cell index or id; default: at the end")
    p.add_argument("--unless", help="do nothing if any cell already contains this text")
    p.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    p.add_argument("--keep-draft", action="store_true")
    p.set_defaults(func=cmd_add)

    p = notebook_arg(sub.add_parser("replace", help="replace one cell with the draft cells"))
    p.add_argument("--cell", required=True)
    p.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    p.add_argument("--keep-draft", action="store_true")
    p.set_defaults(func=cmd_replace)

    p = notebook_arg(sub.add_parser("delete", help="delete cells"))
    p.add_argument("--cell", required=True, action="append")
    p.set_defaults(func=cmd_delete)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
