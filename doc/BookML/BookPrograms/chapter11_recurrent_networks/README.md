# Chapter 11 programs

8 listings extracted from `doc/BookML/chapter11.tex`.
Each file is numbered in the order it appears in the chapter.

01–03 use NumPy. Listing 03 checks a recurrent weight and global clipping.
04 and 06 use TensorFlow, 05 and 07 use PyTorch. The numbered scripts
include their prerequisites. In the notebook run the shared row_data setup
in cell 06 before 07. MNIST_NPZ overrides the local archive. CH11_EPOCHS
defaults to three for image classification. The dynamics study uses JAX.
Listing 08 uses JAX as well: the Verlet cell with a learned energy for a
seven-atom cluster. cluster_sequences.py is the full experiment and
imports cluster_md.py from ../chapter14_graph_networks.
Run unnumbered experiments in a scratch copy to protect archived results.
