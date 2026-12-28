# Machine Learning and the Physical Sciences


This Jupyter Book accompanies *Machine Learning and the Physical Sciences*.
The [Introduction](introduction.ipynb) suggests reading routes and gives one
question for each of the 24 chapters. In the [concluding chapter](conclusions.ipynb)
we return to the experiments and ask which checks to carry over to a new problem.

These notes cover material from three courses at the university of
Oslo. These courses are: FYS-STK3155/4155 *Applied Data Analysis and Machine Learning * (chapters 1-11),
FYS5429/9429 *Advanced Machine Learning for the Physical Sciences*
(chapters 8-18), and FYS4425/9425 *Reinforcement Learning and Agentic
AI for the Physical Sciences* (chapters 19-23).

## How the material is organised

The unnumbered introduction is followed by six parts.

| Part | Chapters | Subject |
| --- | --- | --- |
| I | 1–2 | [Linear algebra](chapter1.ipynb), probability and statistics |
| II | 3–7 | [Linear regression](chapter3.ipynb), optimisation, classification and ensembles |
| III | 8–14 | [Neural networks](chapter8.ipynb), differential equations and deep learning architectures |
| IV | 15–18 | [Generative methods](chapter15.ipynb), from Boltzmann machines to adversarial training |
| V | 19–23 | [Reinforcement learning](chapter19.ipynb), control, uncertainty and [AI agents](chapter23.ipynb) |
| VI | 24 | [Concluding remarks and perspectives](conclusions.ipynb) |

You can also follow one experiment. For the seven-atom cluster, begin with
the interaction in [Chapter 14](chapter14.ipynb). Compare numerical integration
in [Chapter 9](chapter9.ipynb), recurrent prediction in [Chapter 11](chapter11.ipynb)
and attention in [Chapter 13](chapter13.ipynb). Which model would you choose
to predict one step? What evidence would you need to trust a long trajectory?

## Working with the notebooks

The introduction and Chapter 24 are reading guides. The chapters in between
include editable examples. For longer experiments, use the named scripts,
supporting modules and recorded runs in `doc/BookML/BookPrograms` in the
source repository. A short run can check your setup. For a numerical comparison,
match the training budget, data split and evaluation procedure to those in the
chapter. The figures are in `doc/BookML/BookFigures` and the citation keys
refer to `doc/BookML/references.bib`.

## Prerequisites and background

Basic knowledge of programming and of mathematics, with an emphasis on linear
algebra. Knowledge of Python and/or C++ is strongly recommended, and some
experience with Jupyter notebooks helps. The required courses are the
equivalents of the University of Oslo mathematics courses MAT1100, MAT1110 and
MAT1120, together with at least one of the corresponding programming courses
INF1000/INF1110 or MAT-INF1100/MAT-INF1100L/BIOS1100/KJM-INF1100. Most
universities now offer a basic, often compulsory, programming course in
Python.

We also recommend refreshing your knowledge of statistics and probability
theory; Chapter 2 of this book is written to serve as that refresher.

Computational work plays a central role and you are expected to work through
the numerical examples and projects that illustrate the theory. We strongly
recommend forming small project groups of two or three participants where
possible.

## Required technologies

Course participants are expected to have their own laptop. We use
[Git](https://git-scm.com/) as version control software, and using a provider
such as [GitHub](https://github.com/) or [GitLab](https://about.gitlab.com/)
is strongly recommended. If Git is new to you, this
[introduction](https://www.youtube.com/watch?v=RGOj5yH7evk) is a good starting
point.

The examples use Python. Start with an environment for the course and
install the packages needed by the example you want to run. The following
command covers many of the introductory calculations.

```bash
python -m pip install numpy scipy matplotlib jupyterlab scikit-learn sympy pandas pillow
```

A local notebook server or a hosted environment can run the notebooks.
When moving a notebook, bring along any data, figures and modules it uses
and preserve the relative paths. Building the book itself is a separate
task. The documentation dependencies are listed in `doc/LectureNotes/requirements.txt`.

### Useful Python libraries

- [NumPy](https://www.numpy.org/) — large multi-dimensional arrays and
  matrices, with a large collection of mathematical functions to operate on
  them.
- [SciPy](https://www.scipy.org/) — algorithms for mathematics, science and
  engineering built on NumPy.
- [Matplotlib](https://matplotlib.org/) — 2D plotting, producing
  publication-quality figures. Some diagrams in the book use TikZ.
- [pandas](https://pandas.pydata.org/) — data structures and data analysis
  tools for labelled tabular data.
- [scikit-learn](https://scikit-learn.org/stable/) — simple and efficient
  tools for machine learning and reference implementations for comparisons.
- [PyTorch](https://pytorch.org/) and [TensorFlow](https://www.tensorflow.org/)
  — frameworks used in selected neural network and generative examples.
- [JAX](https://jax.readthedocs.io/en/latest/index.html) — automatic differentiation,
  vectorisation and compilation for compatible functions. The graph network
  in Chapter 14 uses it to obtain forces from a learned energy.
- [SymPy](https://www.sympy.org/en/index.html) — symbolic mathematics, useful
  for checking a derivation by hand.
- [Xarray](https://docs.xarray.dev/en/stable/) — labelled multi-dimensional
  arrays, convenient for scientific data sets.

## Using and citing this material

All source files, programs and figures are freely available. You are
encouraged to use the code, modify it, and include it in publications, thesis
work and your own lectures. If you find it useful, a reference is appreciated.

M. Hjorth-Jensen, *Machine Learning and the Physical Sciences*, University of
Oslo.
