"""Builds kaggle_train_v2.py and kaggle_train_v2.ipynb from kaggle_template.py.
The model classes are copied from app/models.py so the notebook and the app can never drift apart."""
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import models  # noqa: E402

src = (ROOT / "tools" / "kaggle_template.py").read_text()
classes = "\n\n".join(inspect.getsource(getattr(models, n)) for n in ("DoubleConv", "UNet", "_Up", "ResNet34UNet"))
src = src.replace("# @@MODEL_CLASSES@@", classes.strip("\n"))
out = ROOT / "tools" / "kaggle_train_v2.py"
out.write_text(src)

cells, cur, kind = [], [], None


def flush():
    global cur
    if cur and "".join(cur).strip():
        text = "".join(cur).rstrip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)})
    cur = []


for line in src.splitlines(True):
    if line.startswith("# %%"):
        flush()
        kind = "markdown" if "[markdown]" in line else "code"
    else:
        cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "tools" / "kaggle_train_v2.ipynb").write_text(json.dumps(nb, indent=1))
print("cells:", len(cells), "| wrote", out.name, "and kaggle_train_v2.ipynb")
