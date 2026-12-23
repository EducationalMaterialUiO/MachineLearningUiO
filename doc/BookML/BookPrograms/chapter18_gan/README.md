# Chapter 18 programs

7 listings extracted from `doc/BookML/chapter18.tex`.
Each file is numbered in the order it appears in the chapter.

Run 01–03 with NumPy and Autograd, 04–06 with PyTorch and 07 with
TensorFlow. The numbered programs can run separately. Listings 05 and
07 use the same 32 images from ../../Slides/mnist.npz.

Run verify_gan.py (also requires SciPy) and run_compare.py from a common
working directory, then run ch18_figures.py from BookFigures with that
working directory or set CH18_RUN to the directory of generated arrays.
The figure script updates the five book figures. Mode counts are sensitive
to numerical differences and the random seed.

For longer training use gan_torch.py or gan_tf.py with
--mnist ../../Slides/mnist.npz --epochs 50. Run from this directory or
adjust the archive path. Select --arch fc or dcgan and --loss nonsat,
sat or wgangp. Use separate working directories to retain checkpoints.
