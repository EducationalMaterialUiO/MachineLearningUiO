"""Extract every Python listing from the book chapters into BookPrograms/chapterN/."""
import re, os, ast
SRC=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST=f"{SRC}/BookPrograms"

TITLES={1:"linear_algebra",2:"statistics",3:"linear_regression",4:"optimization",
        5:"logistic_regression",6:"support_vector_machines",7:"trees_and_ensembles",8:"neural_networks",9:"differential_equations",10:"convolutional_networks",11:"recurrent_networks",12:"autoencoders",13:"transformers",14:"graph_networks",15:"boltzmann",16:"vae",17:"diffusion",18:"gan",19:"reinforcement_learning",20:"policy_gradients",
        21:"deep_reinforcement_learning",22:"bayesian_and_applications",23:"agents"}

def strip_comments(s):
    """Strip LaTeX %-comments, but never inside a Python listing.

    Python code legitimately contains a bare %% (a format specifier, a modulo,
    a f-string percentage), and stripping it truncates the line and makes the
    listing unparseable, at which point it is silently mistaken for captured
    output and dropped.  We therefore pass verbatim environments through
    untouched.
    """
    out=[]; in_code=False
    for line in s.split("\n"):
        if re.match(r"\s*\\begin\{(Python|C\+\+)\}", line):
            in_code=True; out.append(line); continue
        if re.match(r"\s*\\end\{(Python|C\+\+)\}", line):
            in_code=False; out.append(line); continue
        if in_code:
            out.append(line); continue
        res=""
        for i,ch in enumerate(line):
            if ch=="%" and (i==0 or line[i-1]!="\\"): break
            res+=ch
        out.append(res)
    return "\n".join(out)

def section_of(tex, pos):
    """Nearest preceding \\section or \\subsection title."""
    best=("",-1)
    for m in re.finditer(r"\\(?:sub)?section\*?\{(.*?)\}", tex[:pos], re.S):
        if m.start()>best[1]: best=(m.group(1),m.start())
    return re.sub(r"[^a-z0-9]+","_",best[0].lower().replace("$","")).strip("_")[:40] or "listing"

def regression_prelude(number, listings):
    """Supply prerequisites for the chapter 3 excerpts when run as scripts."""
    if number in (14, 15, 16, 17, 18):
        prefix = listings[13].split("for name, fit in")[0]
        if number == 17:
            prefix += listings[16].split("rng = np.random.default_rng(3155)")[0]
    elif number == 20:
        prefix = (listings[1].split("rng = np.random.default_rng")[0]
                  + listings[4] + "\n\n" + listings[19])
    else:
        return ""
    return "# Definitions and data from earlier listings\n" + prefix.rstrip() + "\n\n# Listing follows\n"


total=0
for ch in range(1,24):
    tex=strip_comments(open(f"{SRC}/chapter{ch}.tex").read())
    d=f"{DST}/chapter{ch:02d}_{TITLES[ch]}"
    os.makedirs(d, exist_ok=True)
    n=0; names={}; listings={}
    for m in re.finditer(r"\\begin\{Python\}\{\}\n(.*?)\\end\{Python\}", tex, re.S):
        code=m.group(1).rstrip("\n")
        try: ast.parse(code)
        except SyntaxError: continue            # captured output, not source
        n+=1
        base=section_of(tex, m.start())
        names[base]=names.get(base,0)+1
        suffix="" if names[base]==1 else f"_{names[base]}"
        fn=f"{d}/{n:02d}_{base}{suffix}.py"
        with open(fn,"w") as f:
            f.write(f'"""Chapter {ch}: listing {n}, from the section on '
                    f'{base.replace("_"," ")}.\n\nExtracted from doc/BookML/chapter{ch}.tex.\n"""\n\n')
            if ch == 3:
                listings[n] = code
                f.write(regression_prelude(n, listings))
            elif ch == 4:
                listings[n] = code
                if n == 12:
                    f.write(listings[11].split("def f(x1, x2)")[0])
                elif n in (17, 18):
                    f.write(listings[16].split("cost_grad =")[0])
                    f.write("gamma = 0.1\ntheta = jnp.zeros((X.shape[1], 1))\n\n")
            elif ch == 5:
                listings[n] = code
                # Share the exact definitions/data used by the notebook.
                if n == 2:
                    f.write(listings[1].split("plt.figure()")[0])
                elif n == 6:
                    f.write(listings[5] + "\n\n")
                elif n in (10, 11):
                    f.write(listings[9] + "\n\n")
                    if n == 11:
                        f.write(listings[10].split("theta0 =")[0])
                elif n in (15, 16):
                    stop = "print(X_train.shape" if n == 15 else "print(f"
                    f.write(listings[14].split(stop)[0])
            elif ch == 6:
                listings[n] = code
                if 3 <= n <= 6:
                    f.write(listings[2] + "\n\n")
                if 4 <= n <= 6:
                    f.write(listings[3] + "\n\n")
                    f.write("from sklearn.datasets import make_blobs, make_moons\n"
                            "from sklearn.svm import SVC as SklearnSVC\n\n")
                if n == 7:
                    f.write("import numpy as np\n\n")
            elif ch == 7:
                listings[n] = code
                dependencies = {2: (1,), 3: (1, 2), 4: (1, 2), 5: (1, 2),
                                8: (7,), 9: (7, 8), 10: (7, 8, 9),
                                11: (7, 8, 9), 12: (7, 8, 9)}
                for earlier in dependencies.get(n, ()):
                    f.write(listings[earlier] + "\n\n")
                if n == 11:
                    f.write("from sklearn.datasets import make_regression\n"
                            "from sklearn.model_selection import train_test_split\n\n")
                if n == 12:
                    f.write(listings[10].split("g, h = derivatives")[0])
                    f.write("X, y = make_moons" + listings[10].split("X, y = make_moons")[1]
                            .split("ours = Boosting")[0])
                    f.write("lib = xgb." + listings[10].split("lib = xgb.")[1]
                            .split("p_ours =")[0] + "\n")
            elif ch == 8:
                listings[n] = code
                if n == 2:
                    f.write(listings[1].split("Xinv =")[0])
                if n in (10, 11, 12):
                    f.write(listings[9] + "\n\n")
                if n in (11, 12):
                    f.write(listings[10] + "\n\n")
                if n in (13, 14):
                    f.write(listings[12].split("for activation in")[0])
            elif ch == 9:
                listings[n] = code
                dependencies = {2: (1,), 3: (1, 2), 4: (1, 2), 5: (1, 2),
                                6: (1,), 7: (1, 2, 6), 8: (1, 2, 6), 9: (1, 2),
                                10: (1, 2, 6, 9), 11: (1, 2, 6, 9), 12: (1,),
                                13: (1, 2, 6, 12), 14: (1, 2, 6, 9)}
                for earlier in dependencies.get(n, ()):
                    f.write(listings[earlier] + "\n\n")
                if n == 8:
                    f.write(listings[7].split("def trial_diffusion")[0])
                if n in (11, 13):
                    f.write(listings[10].split("def u_net")[0])
            elif ch == 10:
                listings[n] = code
                for j in {2:(1,), 3:(1,), 4:(1,2,3), 5:(1,2,3,4)}.get(n, ()):
                    f.write(listings[j].split("\n\nones =")[0].split("\n\nimage =")[0] + "\n\n")
                if n == 7:
                    f.write(listings[6].split("import torch")[0])
            elif ch == 23:
                listings[n] = code
                if n > 1:
                    f.write(listings[1].split("# end setup")[0] + "\n")
            elif ch == 22:
                listings[n] = code
                if n > 1:
                    f.write(listings[1].split("def choose(")[0])
            elif ch == 21:
                listings[n] = code
                if n > 1:
                    f.write(listings[1].split("class ReplayBuffer:")[0])
            elif ch == 20:
                listings[n] = code
                if n == 8:
                    f.write("import numpy as np\n")
                elif n > 1:
                    f.write(listings[1].split("class ActorCritic(")[0])
                if n in (3, 4, 5, 7):
                    f.write("from ppo import ActorCritic, Config\n")
                if n in (4, 5, 7):
                    f.write("from ppo import collect\n")
                if n in (3, 4, 5):
                    f.write("model = ActorCritic()\nconfig = Config()\n")
                if n in (4, 5):
                    f.write("batch = collect(model, np.random.default_rng(1007), config)\n")
                if n == 5:
                    f.write("from copy import deepcopy\n")
                if n == 7:
                    f.write("from ppo import ppo_update\n")
                if n > 1:
                    f.write("\n")
            elif ch == 19:
                listings[n] = code
                if n > 1:
                    f.write(listings[1].split("def step(")[0])
                if n == 3:
                    f.write("from gridworld import evaluate_policy_exact\n\n")
                if n == 6:
                    f.write("from oscillator import step\n\n")
            elif ch == 18:
                # The first three notebook cells share the same toy game.
                listings[n] = code
                if n in (2, 3):
                    f.write(listings[1] + "\n\n")
                if n == 3:
                    f.write(listings[2].split("assert np.isclose")[0])
            elif ch == 15:
                listings[n] = code
                if n == 2:
                    f.write(listings[1] + "\n\n")
            elif ch == 14:
                listings[n] = code
                if n == 2:
                    f.write(listings[1] + "\n\n")
                elif n in (3, 4):
                    f.write(listings[1].split("def gnn_energy")[0])
            elif ch == 12:
                listings[n] = code
                if n == 7:
                    f.write(listings[4].split("from tensorflow")[0])
            elif ch == 11:
                listings[n] = code
                if n in (2, 3):
                    for j in range(1, n):
                        f.write(listings[j] + "\n\n")
                if n == 7:
                    f.write(listings[6].split("import tensorflow")[0])
            f.write(code+"\n")
        total+=1
    # a README per chapter
    with open(f"{d}/README.md","w") as f:
        f.write(f"# Chapter {ch} programs\n\n{n} listings extracted from "
                f"`doc/BookML/chapter{ch}.tex`.\nEach file is numbered in the order "
                f"it appears in the chapter.\n")
        if ch == 23:
            f.write("""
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
""")
        elif ch == 22:
            f.write("""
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
""")
        elif ch == 21:
            f.write("""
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
""")
        elif ch == 20:
            f.write("""
Run the numbered examples independently from this directory with NumPy and
CPU PyTorch. Example 07 trains for ten batches. Example 08 checks the coupled\noscillators in the project and only requires NumPy. The chapter notebook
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
""")
        elif ch == 19:
            f.write("""
Run each numbered example separately with NumPy from this directory.
The chapter notebook uses the same helper modules from the repository.
Run python verify_rl.py > verify.txt for all ten experiments and then
python check_quotes.py to compare listings and output with the chapter.
The experiment writes verify_results.npz for ../../BookFigures/ch19_figures.py.
The full grid study needs more memory than the short notebook examples.
""")
        elif ch == 18:
            f.write("""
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
""")
        if ch == 16:
            f.write("""
Run 01 with Autograd and NumPy, 02 with TensorFlow and 03 with PyTorch.
All three examples use small synthetic batches. From this directory run
verify_vae.py, run_digits.py and ising_vae.py with Autograd, SciPy and
scikit-learn installed. cross_check_vae.py also needs both frameworks.
Run vae_torch.py and vae_tf.py with mnist.npz here or set MNIST_NPZ.
Leave CH16_EPOCHS and the legacy CH15_EPOCHS unset for six epochs.
Finally run python ../../BookFigures/ch16_figures.py and
python ../../BookFigures/ch16_ising_figure.py with Matplotlib.
""")
        if ch == 15:
            f.write("""
01 and 02 use NumPy, 03 uses PyTorch and 04 uses TensorFlow.
Run verify_rbm.py and run_bas.py here for the small models.
cross_check_rbm.py uses both frameworks and scikit-learn.
For the MNIST table run rbm_torch.py and rbm_tf.py with mnist.npz
available locally or set MNIST_NPZ to its path. Leave CH15_EPOCHS
and CH14_EPOCHS unset for five epochs. Then regenerate both figures
with python ../../BookFigures/ch15_figures.py using Matplotlib.
""")
        if ch == 14:
            f.write("""
Use NumPy and JAX with 64-bit arithmetic. Run the four scripts separately
or the notebook cells in order. They use gnn_clusters.py and the saved
gnn_clusters.npz. The short calculations need no training.
For a full run, execute python -u gnn_clusters.py > gnn_clusters.txt
in this directory. This regenerates the archive beside the script.
Then run python ../../BookFigures/ch14_figures.py with Matplotlib installed.
The reported values come from one run and can vary with the backend.
cluster_md.py reads the starting positions from gnn_clusters.npz and
supplies the seven-atom run to cluster_newton.py (chapter 9),
cluster_sequences.py (chapter 11) and cluster_attention.py (chapter 13).
""")
        if ch == 13:
            f.write("""
01 and 02 use NumPy and Autograd, 03 uses PyTorch and 04 uses TensorFlow.
Keep attention.py beside the listings. Run verify_attention.py for the
numerical checks and cross_check_attn.py with all three backends installed.
Run run_recall.py for Table 13.1 and transformer_torch.py for Table 13.2.
The TensorFlow comparison uses transformer_tf.py. These experiments write
results in the working directory. Set CH13_RUN to that directory when
running BookFigures/ch13_figures.py after the framework and gradient checks.
05 checks the atom model symmetries with JAX. Run it within the repository.
cluster_attention.py uses JAX. It imports cluster_sequences.py from
../chapter11_recurrent_networks and cluster_md.py from
../chapter14_graph_networks and reads cluster_sequences.npz, so run
cluster_sequences.py first. BookFigures/ch13_cluster_figure.py reads
the archives of both.
""")
        if ch == 12:
            f.write("""
01–02 use NumPy, 03–06 use TensorFlow and 07 uses PyTorch.
Run the numbered scripts within the repository. The notebook shares
the archive setup from 04 with 07. MNIST_NPZ overrides the archive.
CH12_DENSE_EPOCHS controls 07 (100 by default). CH12_EPOCHS controls
the eight-epoch MNIST sweeps in ae_torch.py and ae_tf.py.
Use a scratch directory for experiments that save arrays.
""")
        if ch == 11:
            f.write("""
01–03 use NumPy. Listing 03 checks a recurrent weight and global clipping.
04 and 06 use TensorFlow, 05 and 07 use PyTorch. The numbered scripts
include their prerequisites. In the notebook run the shared row_data setup
in cell 06 before 07. MNIST_NPZ overrides the local archive. CH11_EPOCHS
defaults to three for image classification. The dynamics study uses JAX.
Listing 08 uses JAX as well: the Verlet cell with a learned energy for a
seven-atom cluster. cluster_sequences.py is the full experiment and
imports cluster_md.py from ../chapter14_graph_networks.
Run unnumbered experiments in a scratch copy to protect archived results.
""")
        if ch == 10:
            f.write("""
Run 01–05 in order in the notebook or independently as scripts.
Listings 06 and 07 use PyTorch and TensorFlow respectively. Both use
mnist.npz here or the file specified by MNIST_NPZ. CH10_EPOCHS defaults
to 5. Listings 08 and 09 check FFT results against direct calculations.
The unnumbered training scripts save results in the working directory.
Use a scratch directory to preserve the reference runs.
""")
        if ch == 9:
            f.write("""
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
""")
    print(f"chapter{ch:02d}_{TITLES[ch]}: {n} programs")
print("total:", total)
