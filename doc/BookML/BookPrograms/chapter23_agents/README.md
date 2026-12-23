# Chapter 23 programs

6 listings extracted from `doc/BookML/chapter23.tex`.
Each file is numbered in the order it appears in the chapter.

Run the numbered examples separately in this directory with NumPy
or run doc/LectureNotes/chapter23.ipynb in order in the checkout.
Run python check_quotes.py to compare the chapter with the reference.

The complete experiments also require PyTorch. To preserve the archived
results, run the following from this directory.

    programs="$PWD"
    result=$(mktemp -d)
    (cd "$result" && python "$programs/run_chapter23.py" > chapter23.txt)
    echo "$result"

Set CH23_RUN to the result directory when running BookFigures/ch23_figures.py
with Matplotlib. Only load trusted pickle files. See ../../ChapterReviews/chapter23
for the checks and an independent CPU run using PyTorch 2.7.0.
