# Chapter 15 programs

4 listings extracted from `doc/BookML/chapter15.tex`.
Each file is numbered in the order it appears in the chapter.

01 and 02 use NumPy, 03 uses PyTorch and 04 uses TensorFlow.
Run verify_rbm.py and run_bas.py here for the small models.
cross_check_rbm.py uses both frameworks and scikit-learn.
For the MNIST table run rbm_torch.py and rbm_tf.py with mnist.npz
available locally or set MNIST_NPZ to its path. Leave CH15_EPOCHS
and CH14_EPOCHS unset for five epochs. Then regenerate both figures
with python ../../BookFigures/ch15_figures.py using Matplotlib.
