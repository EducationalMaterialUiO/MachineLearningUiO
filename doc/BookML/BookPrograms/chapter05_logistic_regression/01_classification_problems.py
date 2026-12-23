"""Chapter 5: listing 1, from the section on classification problems.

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
plt.figure()
plt.scatter(chd["Age"], chd["CHD"], marker="o")
plt.axis([18, 70.0, -0.1, 1.2])
plt.xlabel("Age"); plt.ylabel("CHD")
plt.show()
