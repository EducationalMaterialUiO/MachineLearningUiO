# Chapter 22 programs

6 listings extracted from `doc/BookML/chapter22.tex`.
Each file is numbered in the order it appears in the chapter.

Run each numbered listing with NumPy and SciPy, or run the cells of
doc/LectureNotes/chapter22.ipynb in order within the checkout. Keep the
companion modules beside the scripts. Check the reference transcript
and listed definitions with python check_quotes.py.

For the 18 experiments, install CPU PyTorch too. Run in a fresh directory
to preserve the archived reference (PyTorch 2.15 for the ensemble).

    programs="$PWD"
    result=$(mktemp -d)
    (cd "$result" && python "$programs/run_chapter22.py" > chapter22.txt)
    echo "$result"

Set CH22_RUN to this directory for ../../BookFigures/ch22_figures.py.
The plotting script needs Matplotlib and writes into BookFigures.
Only load trusted pickle files. For verification and the separate
PyTorch 2.7.0 run see ../../ChapterReviews/chapter22.
