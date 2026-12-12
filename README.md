# Who learns what? Pattern assignment in a spiking neural network

Course project for **CSCI 6220 Randomized Algorithms** (Rensselaer Polytechnic Institute,
Fall 2026). Abhirup Dasgupta, `dasgua3@rpi.edu`.

**Report:** [`report/final_report.pdf`](report/final_report.pdf) ·
**Source:** [`report/report.tex`](report/report.tex) ·
**Earlier draft:** [`report/progress_report.pdf`](report/progress_report.pdf)

A column of N identical integrate-and-fire neurons competes for four overlapping 3×3 line
patterns. The first neuron to fire wins, resets the rest, and is the only one that learns.
The only random bits are the initial weights `θ/4 · U(1−δ, 1+δ)` and, under random
presentation order, the order itself. We analyze the column as a randomized algorithm for
one-to-one assignment of patterns to neurons:

- **Q1, how long does specialization take?** Comparison bounds bracket the maturity time
  and predict `T_mat = Θ(1/η)` in the small-step regime; the analytic check of their
  assumptions is still open.
- **Q2, which neuron wins first?** Each neuron with probability 1/N, but overlapping
  patterns have correlated owners. A conditional balls-into-bins model gives exact
  identities, and an exact integral gives the asymptotic collision law `C₁N^(−2/3)`.
- **Q3, when is the final assignment one-to-one?** Experiments show a capture window and
  approximate scaling with `λ = η/(δθ)`. A geometric-race formula handles first contact
  for an isolated row/column pair; a guarantee for all four patterns remains open.

Everything in this repository is self-contained: the reduced model, the experiments behind
every number in the report, the figure and macro generators, the report source, and the
tests. The model is a reduction of one circuit from a larger spiking-network project; it
is validated against that project's simulator, and the validation runs here from frozen
reference data (see [Validation](#validation-against-the-original-simulator)).

## Setup

Python ≥ 3.10 on Linux, macOS, or Windows. The model itself needs only NumPy; the figures
need Matplotlib, the tests need pytest, and the optional talk deck needs python-pptx plus
a LaTeX installation. NumPy ≥ 2.0 is required because the probability integration uses
[`numpy.trapezoid`](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html).

Linux / macOS:

```sh
git clone https://github.com/AbhirupD14/RA_SNN_Analysis.git
cd RA_SNN_Analysis
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

Windows (PowerShell):

```powershell
git clone https://github.com/AbhirupD14/RA_SNN_Analysis.git
cd RA_SNN_Analysis
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests
```

Expected: `10 passed, 1 skipped`. The skip is the live-simulator test described under
[Validation](#validation-against-the-original-simulator). Every command below is written
as `python ...` and runs **from the repository root**; use the interpreter from the
virtual environment (`.venv/bin/python`, or `.venv\Scripts\python` on Windows). All paths
in the code are built with `os.path`, so the scripts behave the same on all three
platforms.

## Data acquisition

**There is no dataset to download, and no network access is needed.** The inputs are four
synthetic binary patterns on a 3×3 grid (row, column, and the two diagonals), constructed
in `ra.model.pattern_matrix`. Everything random is drawn from seeded
`numpy.random.default_rng` streams, with the seeds written into the scripts, so the
experiments are deterministic: a rerun reproduces the committed results exactly, apart
from wall-clock timing fields.

The experiment outputs are committed, so the figures, the LaTeX macros, and the report can
be rebuilt without rerunning anything:

| Path | Contents |
|---|---|
| `results/*.json` | the measurements behind every number and figure in the report |
| `results/*.log` | the console transcript of the run that produced each JSON file |
| `report/generated/*.tex` | LaTeX macros derived from `results/*.json` |
| `report/figures/*` | report figures, built from `results/*.json` |
| `tests/data/engine_reference.npz` | frozen trajectories of the original simulator (19 KiB) |

## Reproduction

Each step reads only the repository and writes where the table says. Times are from a
laptop CPU; the experiments total about 25 minutes.

| Step | Command | Output | Time |
|---|---|---|---|
| Tests | `python -m pytest -q tests` | model, theory, and frozen-simulator checks | ~10 s |
| Q1 | `python scripts/q1_maturity.py` | `results/q1_maturity.json` | ~2 min |
| Q2 | `python scripts/q2_collisions.py` | `results/q2_collisions.json` | ~3 min |
| Q3 | `python scripts/q3_assignment.py` | `results/q3_assignment.json` | ~8 min |
| Q3 scaling | `python scripts/q3_lambda.py` | `results/q3_lambda.json` | ~5 min |
| Q2 probability analysis | `python scripts/q2_environment.py` | `results/q2_environment.json` | ~10 min |
| Q3 arrival race | `python scripts/q3_race.py` | `results/q3_race.json` (needs the Q3 results) | ~3 min |
| Macros | `python scripts/make_numbers.py` | `report/generated/numbers.tex` | <1 s |
| Probability macros | `python scripts/make_numbers_rand.py` | `report/generated/numbers_rand.tex` | <1 s |
| Figures | `python scripts/make_figures.py` | `report/figures/`, `slides/figures/` | ~10 s |
| Final report | `cd report && latexmk -pdf -jobname=final_report -usepretex='\def\buildfinal{}' report.tex` | `report/final_report.pdf` | ~30 s |
| Progress report | `cd report && latexmk -pdf -jobname=progress_report report.tex` | `report/progress_report.pdf` | ~30 s |
| Talk deck (optional) | `python scripts/make_deck.py` | `slides/slides.pptx` | ~30 s |

Everything, in order:

```sh
python -m pytest -q tests
python scripts/q1_maturity.py
python scripts/q2_collisions.py
python scripts/q3_assignment.py
python scripts/q3_lambda.py
python scripts/q2_environment.py
python scripts/q3_race.py
python scripts/make_numbers.py
python scripts/make_numbers_rand.py
python scripts/make_figures.py
cd report && latexmk -pdf -jobname=final_report -usepretex='\def\buildfinal{}' report.tex
```

Notes on rebuilding:

- `scripts/q3_race.py` reads `results/q3_assignment.json`, so run Q3 first (or keep the
  committed file).
- **The report's numbers are typed into `report/report.tex`, not pulled from
  `report/generated/`**, so that the file compiles on its own and edits normally on
  Overleaf. They were checked against the generated macros, but they do not update
  themselves: after rerunning an experiment, regenerate the macros and update the matching
  numbers in `report.tex` by hand. The talk deck does read the generated macros, so it
  picks up new numbers automatically.
- `report/report.tex` builds both documents: `\progresstrue` near the top selects the
  progress report (Sections 1–3 and 4.1), and the `-usepretex` flag above selects the
  final report. Building the report needs a TeX distribution (TeX Live, MacTeX, or
  MiKTeX) with `latexmk`; it is not needed to reproduce any result.
- On Overleaf, upload `report/report.tex`, `report/refs.bib`,
  `report/iclr2027_conference.sty`, and `report/iclr2027_conference.bst` (New Project →
  Upload Project). Those four files are the whole document.
- `scripts/make_deck.py` writes the 20-minute talk as an editable `slides/slides.pptx`,
  with equations typeset by LaTeX and placed as transparent images. It additionally needs
  python-pptx, `pdflatex`, and `pdftoppm` (Poppler) on the path. The deck and the
  recording are course deliverables rather than results, so they are not committed here.

## Validation against the original simulator

The reduced model is a reimplementation of the `rg_direct_cc4` column of the parent
spiking-network project, generalized to N competitors, and it is required to match that
simulator **bitwise**: the same winner on every boundary, and identical weights,
membranes, and pending packets throughout.

- `tests/test_engine_reference.py` makes that comparison against frozen simulator data in
  `tests/data/engine_reference.npz`: the simulator's own seeded initial weights, distance
  factors, parameters, inputs, and resulting trajectories, for N = 4 and 8 under an
  arbitrary 2500-boundary input sequence and under sequential, i.i.d., and block
  presentation schedules. **This runs in a plain clone, with no simulator present**, and
  it is how the validation claim in the report is checked here.
- `tests/test_engine_differential.py` makes the same comparison against a live simulator.
  That simulator is not part of this repository, so the test skips unless it is importable
  (either by running inside the parent repository, or by setting `SNN_ENGINE_REPO` to a
  checkout of it). `ra/engine_bridge.py` is the adapter it uses, and
  `scripts/export_engine_reference.py` is what recorded the frozen data; both need the
  simulator and are inert without it.

## Layout

| Path | Contents |
|---|---|
| `ra/model.py` | `ColumnModel`: the column, batched over M independent runs |
| `ra/protocols.py` | presentation protocol (hold a pattern until the column fires) and schedules |
| `ra/theory.py` | the exact recursion and the Theorem 1 bounds for Q1 |
| `ra/geometry.py` | the fixed per-synapse learning-rate factors φ |
| `ra/engine_bridge.py` | adapter to the original simulator (needs that project) |
| `scripts/q*.py` | the experiments, one per question |
| `scripts/make_*.py` | figures, LaTeX macros, and the talk deck, from `results/` |
| `scripts/export_engine_reference.py` | records `tests/data/engine_reference.npz` |
| `tests/` | standalone model, theory, and frozen-simulator tests, plus the live differential test |
| `results/` | committed experiment outputs and run logs |
| `report/` | the single-source report, its bibliography, ICLR style files, figures, and both PDFs |

## Model contract

The model is the `rg_direct_cc4` column of the parent project with its live parameters:
dual FE/FES learning rule (`η = 4`, `B = 5`, `e = w_te = 0.001`), per-synapse cap `θ/2`,
no leak, no refractory period, `θ = 1000`. Two simulator details it reproduces exactly:

- a volley is computed from the weights **before** that boundary's learning step and lands
  one boundary later;
- `φ` comes from each neuron's position on a ring, so it differs between neurons. It
  scales learning only, never delivered charge.

A *presentation* holds one pattern until the column fires. The input switches on the
boundary whose winner is already determined, so every presentation starts from reset
membranes.

## Results

Numbers below are the committed results in `results/`, and the report quotes the same
ones.

- **Reduced model validation.** `ra/model.py` matches the original simulator exactly in
  the tested trajectories (N = 4 and 8, varied inputs, and sequential, i.i.d., and
  shuffled schedules).
- **Q1 (bounds developed).** Comparison bounds bracket `T_mat`; 0 sampled violations; mean
  bound width ≈ 4–6 wins; `η·E[T_mat]` is constant across `η ∈ [1, 16]`;
  `T_one = T_mat + 2`. Monotonicity is checked numerically; analytic verification of the
  bound's assumptions remains open.
- **Q2 (conditional identities and collision law).** The center pixel is in every pattern,
  so each neuron's center weight counts toward all four of its scores; conditioning on the
  center weights makes the four initial owners independent with unequal probabilities.
  Exact formulas give pair collisions, four-way distinctness, and the expected owner count.
  At N = 8, 400,000 direct initializations give ≈ 0.235 pair collisions, 0.181 four-way
  distinctness, and 2.85 owners, consistent with the conditional model. An exact collision
  integral yields `C₁N^(−2/3)` with `C₁ ≈ 0.851`, verified by numerical integration
  through N = 4096. Explicit finite-N error bounds remain open.
- **Initial-assignment scaling.** Union, Bonferroni, and second-moment inequalities connect
  pair collisions to four-pattern failure. The leading estimate `N ≈ (6C₁/ε)^(3/2)` is
  asymptotic; sample-moment evaluations are not certified probability bounds and do not
  guarantee the assignment after learning.
- **Q3 (preliminary).** The capture window is measured (at most 16 wins at N = 8, and the
  capture set is an initial interval in the tested runs). One-to-one under i.i.d. order is
  only ≈ 36% at N = 8; sequential teaching with 32 presentations per pattern reaches 100%
  in the sampled runs.
- **λ scaling (empirical).** Rates at equal `λ = η/(δθ)` agree within 0.042 across a 4×
  change of δ, and the one-to-one rate rises from 0.25 to 0.86 as λ grows in the sweep.
  Dependence on λ alone is not proved.
- **Two-pattern arrival race.** Geometric averaging of the measured capture curve predicts
  a first-contact collision rate of 0.179 at N = 8; a separate two-pattern simulation gives
  0.177 (95% interval 0.172–0.182). Rewriting the formula as `E[1−2^(−n*)]` requires the
  unproved capture-interval property. Interleaving all four patterns changes the races;
  their six empirical pair rates sum to about 1.01, so the union-bound estimate is
  uninformative there.
- **Sampling uncertainty.** The report gives Hoeffding bounds for prespecified
  event-frequency estimates and separates the uncertainty in quadrature, in sample-moment
  bounds, and in empirically selected cutoffs.

## Open questions

Section 5 of the report states these as the gaps that remain:

1. Complete the analytic assumptions of the maturity bound, give explicit finite-N errors
   for the collision scaling, and prove the capture-interval property and the cutoff.
2. Extend the two-pattern race to dependent four-pattern arrivals, then account for later
   repair or persistence to bound the final one-to-one probability.
3. Derive the λ collapse to first order (`n*` ≈ top-two spacing / per-win decrement).

## License

[MIT](LICENSE). The ICLR style files in `report/` (`iclr2027_conference.sty`,
`iclr2027_conference.bst`) come from the
[ICLR master template](https://github.com/ICLR/Master-Template) and carry their own terms.
