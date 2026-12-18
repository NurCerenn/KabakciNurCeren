
# Purpose: read saved training histories from results/ and write a LaTeX table

#%%
import json
import numpy as np
from pathlib import Path

#%%
results = Path(__file__).resolve().parent.parent / "results"

lines = []
for name in ["cnn1", "cnn2", "cnn3"]:
    with open(results / f"{name}_history.json") as f:
        h = json.load(f)                       # a dict of lists, one value per epoch
    last = h["val_accuracy"][-1]               # final epoch
    last5 = np.mean(h["val_accuracy"][-5:])    # mean of the last 5 epochs
    lines.append(f"{name.upper()} & {last:.4f} & {last5:.4f} \\\\")

table = "\n".join([
    "\\begin{tabular}{lrr}",
    "\\toprule",
    "Model & Final val.\\ acc. & Mean val.\\ acc., last 5 \\\\",
    "\\midrule",
    *lines,
    "\\bottomrule",
    "\\end{tabular}",
])
(results / "cnn_table.tex").write_text(table)
print(table)


# %%
