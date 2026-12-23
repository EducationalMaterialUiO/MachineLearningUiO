# Chapter 9 programs

18 listings extracted from `doc/BookML/chapter9.tex`.
Each file is numbered in the order it appears in the chapter.

Each numbered file includes the definitions it needs. In the notebook,
run the cells in order. Use NumPy and Autograd for listings 01–13,
add SciPy for 14, 16 and 18 and JAX for 15, 17 and 18.

- 01–02 define the network, its derivatives and Adam.
- 03–05 solve decay, logistic growth and Poisson problems.
- 06–08 introduce partial derivatives and exact constraints.
- 09–11 fit diffusion and wave equations with penalty terms.
- 12–13 estimate diffusivity. Run python pinn_inverse.py --noise-study
  for three noise levels. Use --seed for data and --weight-seed for weights.
- 14 prices a call and checks it against the analytical formula.
- 15 checks the spatial Laplacian with a time-dependent test function.
- 16 propagates the wave packet of the tunnelling example with the
  Crank-Nicolson scheme.
- 17 defines the trial wave function and its residual and checks both.
- 18 solves Newton's equations for a seven-atom cluster on one time
  interval with a network as the solution. The full calculation is
  cluster_newton.py, which imports cluster_md.py from
  ../chapter14_graph_networks.

Run python ../../ChapterReviews/chapter09/verify_chapter9.py for a short
check or add --full for the original training budgets. Install nbformat
as well as the numerical dependencies. The longer unnumbered experiments
write result archives next to their scripts. Run them in a copy to keep
the archived reference runs intact.
