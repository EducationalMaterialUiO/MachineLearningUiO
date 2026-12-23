# Chapter 13 programs

5 listings extracted from `doc/BookML/chapter13.tex`.
Each file is numbered in the order it appears in the chapter.

01 and 02 use NumPy and Autograd, 03 uses PyTorch and 04 uses TensorFlow.
Keep attention.py beside the listings. Run verify_attention.py for the
numerical checks and cross_check_attn.py with all three backends installed.
Run run_recall.py for Table 13.1 and transformer_torch.py for Table 13.2.
The TensorFlow comparison uses transformer_tf.py. These experiments write
results in the working directory. Set CH13_RUN to that directory when
running BookFigures/ch13_figures.py after the framework and gradient checks.
05 checks the atom model symmetries with JAX. Run it within the repository.
cluster_attention.py uses JAX. It imports cluster_sequences.py from
../chapter11_recurrent_networks and cluster_md.py from
../chapter14_graph_networks and reads cluster_sequences.npz, so run
cluster_sequences.py first. BookFigures/ch13_cluster_figure.py reads
the archives of both.
