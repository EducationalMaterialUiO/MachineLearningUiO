# Chapter 20 programs

8 listings extracted from `doc/BookML/chapter20.tex`.
Each file is numbered in the order it appears in the chapter.

Run the numbered examples independently from this directory with NumPy and
CPU PyTorch. Example 07 trains for ten batches. Example 08 checks the coupled
oscillators in the project and only requires NumPy. The chapter notebook
uses the same modules and should start in doc/LectureNotes in this repository.

python check_quotes.py compares the printed listings and archived output.
For a new experiment keep the reference files intact. From this directory run

    programs="$PWD"
    result=$(mktemp -d)
    (cd "$result" && python "$programs/run_ppo.py" > ppo.txt)
    echo "$result"

This writes ppo.txt and ppo_results.npz into the temporary result directory.
Compare the new output with the reference from PyTorch 2.15. Training is
version-sensitive. ChapterReviews/chapter20 contains a PyTorch 2.7.0 rerun
and verification scripts. Set CH20_RUN to the result directory to plot that
run using ../../BookFigures/ch20_figures.py with Matplotlib. The figure
script writes into BookFigures, so use a scratch copy of the script and
common.py if you want to retain the original figures.
