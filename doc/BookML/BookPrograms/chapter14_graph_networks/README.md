# Chapter 14 programs

4 listings extracted from `doc/BookML/chapter14.tex`.
Each file is numbered in the order it appears in the chapter.

Use NumPy and JAX with 64-bit arithmetic. Run the four scripts separately
or the notebook cells in order. They use gnn_clusters.py and the saved
gnn_clusters.npz. The short calculations need no training.
For a full run, execute python -u gnn_clusters.py > gnn_clusters.txt
in this directory. This regenerates the archive beside the script.
Then run python ../../BookFigures/ch14_figures.py with Matplotlib installed.
The reported values come from one run and can vary with the backend.
cluster_md.py reads the starting positions from gnn_clusters.npz and
supplies the seven-atom run to cluster_newton.py (chapter 9),
cluster_sequences.py (chapter 11) and cluster_attention.py (chapter 13).
