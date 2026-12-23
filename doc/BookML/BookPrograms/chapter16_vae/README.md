# Chapter 16 programs

3 listings extracted from `doc/BookML/chapter16.tex`.
Each file is numbered in the order it appears in the chapter.

Run 01 with Autograd and NumPy, 02 with TensorFlow and 03 with PyTorch.
All three examples use small synthetic batches. From this directory run
verify_vae.py, run_digits.py and ising_vae.py with Autograd, SciPy and
scikit-learn installed. cross_check_vae.py also needs both frameworks.
Run vae_torch.py and vae_tf.py with mnist.npz here or set MNIST_NPZ.
Leave CH16_EPOCHS and the legacy CH15_EPOCHS unset for six epochs.
Finally run python ../../BookFigures/ch16_figures.py and
python ../../BookFigures/ch16_ising_figure.py with Matplotlib.
