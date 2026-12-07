"""Turn train_kaggle.py (cells marked with `# %%`) into an .ipynb, with CFG overrides.

Usage: python make_notebook.py OUT.ipynb [key=value ...]   e.g. models=b3 smoke=True
"""
import json
import pathlib
import re
import sys

src = (pathlib.Path(__file__).parent / "train_kaggle.py").read_text(encoding="utf-8")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    if k == "models":
        v = repr(v.split(","))
    src, n = re.subn(rf"(\n    {k}=)[^,\n]*(,)", lambda m: m.group(1) + v + m.group(2), src, count=1)
    assert n == 1, f"CFG key not found: {k}"

cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    md = "[markdown]" in head
    text = "\n".join(l[2:] if md else l for l in body.strip("\n").split("\n"))
    cell = {"cell_type": "markdown" if md else "code", "metadata": {}, "source": text.splitlines(keepends=True)}
    if not md:
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
pathlib.Path(sys.argv[1]).write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", sys.argv[1], len(cells), "cells")
