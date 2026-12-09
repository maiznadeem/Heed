"""Wrap ddtrain.py in a two-cell Kaggle notebook: one cell writes the script, one runs it.

Usage: python make_notebook.py OUT.ipynb [ddtrain arguments ...]   e.g. --models b0 --smoke
"""
import json
import pathlib
import shlex
import sys

src = (pathlib.Path(__file__).parent / "ddtrain.py").read_text(encoding="utf-8")
args = shlex.join(sys.argv[2:]) or "--models b0"   # quoted, so "a;b" stays one argument in the notebook's shell


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


nb = {"cells": [
    cell("markdown", "# Distracted driver: an honest retrain (PRIVATE)\n\n"
                     "Folds are split by driver, so every score is on drivers the model never saw.\n"
                     "Keep this notebook and its outputs private (competition rules)."),
    cell("code", "%%writefile ddtrain.py\n" + src),
    cell("code", f"!python ddtrain.py {args}"),
], "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}}}
pathlib.Path(sys.argv[1]).write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", sys.argv[1], "run:", args)
