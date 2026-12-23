"""Chapter 5: listing 2, from the section on classification problems.

Extracted from doc/BookML/chapter5.tex.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Scripts live in BookML/BookPrograms, notebooks in LectureNotes.
base = (Path(__file__).resolve().parents[3] / "LectureNotes"
        if "__file__" in globals() else Path.cwd())
data = base / "DataFiles" / "chddata.csv"
if not data.exists():  # notebook launched from the repository or BookML
    for folder in (base / "doc/LectureNotes", base.parent / "LectureNotes"):
        if (folder / "DataFiles/chddata.csv").exists():
            data = folder / "DataFiles/chddata.csv"
            break
chd = pd.read_csv(data, names=("ID", "Age", "Agegroup", "CHD"))
summary = chd.groupby("Agegroup")["CHD"].agg(["size", "mean"])
print(summary)
group, agegroupmean = summary.index, summary["mean"]
plt.figure()
plt.plot(group, agegroupmean, "r-")
plt.axis([0, 9, 0, 1.0])
plt.xlabel("Age group"); plt.ylabel("CHD mean value")
plt.show()
