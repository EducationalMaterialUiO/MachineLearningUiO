# Chapter 21 programs

5 listings extracted from `doc/BookML/chapter21.tex`.
Each file is numbered in the order it appears in the chapter.

Run the numbered examples independently from this directory with NumPy
and CPU PyTorch. The notebook in doc/LectureNotes uses the same modules.
Example 02 runs just five training batches. Run python check_quotes.py
to compare the printed output and definitions with the reference.

To run the full experiment without overwriting the archived results, use

    programs="$PWD"
    result=$(mktemp -d)
    (cd "$result" && python "$programs/run_chapter21.py" --workers 2 > chapter21.txt)
    echo "$result"

Use --workers 1 for serial execution. The output and chapter21_results.pkl
are written to the result directory. Only load trusted pickle files.
The labels grid DP, online target, short replay and online + short are
display names. Original dictionary keys are retained for compatibility.
See ../../ChapterReviews/chapter21 for numerical checks, a PyTorch 2.7.0
rerun and a comparison with the archived PyTorch 2.15 results.

For plots set CH21_RUN to the results directory and use
../../BookFigures/ch21_figures.py with Matplotlib. The script writes to
BookFigures. To keep the book figures intact, copy ch21_figures.py and
common.py into a temporary directory and set PYTHONPATH to "$programs".
