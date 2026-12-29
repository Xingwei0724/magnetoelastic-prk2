# Magnetoelastic PRK2–Crank–Nicolson

This repository reproduces the six numerical experiments in Section 6 of the [accompanying paper](#citation-and-reuse) by Yongyong Cai and Xingwei Yang. You can [rebuild the figures and tables](#quick-start) from the supplied data or [solve the equations](#recompute-the-simulations) with FEniCSx.

The method couples the three-dimensional Landau–Lifshitz equation to linear elastodynamics. After a projected backward Euler startup, each step advances the magnetization in two linear Runge–Kutta stages and then updates stress and velocity with the Crank–Nicolson method. Nodal projection preserves unit length. When projection does not increase the exchange energy, the paper proves a finite-time energy bound without a time-step restriction.

## Magnetization and bending

![Figure 11. A film–substrate bilayer at the end of 50, 800 and 3200 ps field ramps and 800 ps later. The left column shows the delay in bending after rapid loading.](figures/bilayer.png)

**Figure 11 · [Film–substrate bilayer](experiments/06_bilayer/README.md).** By the end of the 50 ps field ramp (top left), the film magnetization has rotated, yet the maximum absolute vertical displacement increment on the film surface is only 0.080 pm. After another 800 ps at constant field (bottom left), it reaches 38.38 pm.

Blue arrows show magnetization and orange arrows show the applied field direction. Only the vertical displacement increment is magnified (×2,000) in the geometry. The color scale gives its physical value in pm.

## Quick start

Run the commands from the repository root, where `run.py` is located. To rebuild all 12 figures and five numerical tables, use Python 3.11 or 3.12 in a fresh virtual environment. This workflow needs neither MPI nor a finite element installation.

~~~sh
python -m pip install -r requirements.txt
python run.py check --plot-only
python run.py verify --all --reference
python run.py plot --all
~~~

Open `results/plot-<timestamp>/NN/output/`, where `NN` is the experiment number below. To rebuild just Figures 10–12, run `python run.py plot --experiment 06`. Table 1 defines the magnetic stages. Tables 2–6 are exported as CSV files.

## Numerical experiments

| ID | Paper | Products | Default full computation |
| --- | --- | --- | --- |
| [01](experiments/01_convergence/README.md) | 6.1 | Tables 2–3 | Cuboid and tetrahedral refinements, 4 or 8 MPI ranks |
| [02](experiments/02_magnetic_solvers/README.md) | 6.2 | Tables 4–5 | Four exchange-only formulations, 60 serial trials |
| [03](experiments/03_energy/README.md) | 6.3 | Figures 1–2 | Exchange and coupled energy, 11 histories, 2 ranks |
| [04](experiments/04_near_incompressibility/README.md) | 6.4 | Figures 3–4 | Eight manufactured cases and 96 timed runs, 2 ranks |
| [05](experiments/05_fecosib_bar/README.md) | 6.5 | Table 6 and Figures 5–9 | Direct and inverse magnetostriction, 8 ranks |
| [06](experiments/06_bilayer/README.md) | 6.6 | Figures 10–12 | 23 constant-field cases and 3 loading rates, one job at a time |

Follow the links for mesh sizes, solver options, input units, file layouts and numerical tolerances. The Section 6.4 guide includes a shorter command for Figure 3 alone. For the bilayer, `python run.py full --experiment 06 --workers 2` runs two independent cases concurrently if memory permits. Timing experiments should be run on an idle machine. The package constrains BLAS and OpenMP threads to one per process. Verification checks numerical results and timing statistics within each run. It does not impose equality of elapsed times across machines.

### Approaching incompressibility

![Figure 3. Displacement, deviatoric stress, pressure and magnetization errors versus the first Lamé parameter divided by the shear modulus.](figures/pressure.png)

**Figure 3 · [Manufactured solution](experiments/04_near_incompressibility/README.md).** Both schemes use the same magnetic update on a fixed $16^3$ mesh. As $\lambda/\mu$ increases from 1 to $10^6$, the final $L^2$ pressure error stays near 0.0213 with Hu mixed elements. It rises from 0.0528 to 40.6 when the mechanical equations are solved in displacement form with continuous $Q_2$ elements.

## Recompute the simulations

Use Linux or WSL2 with a C compiler, a working MPI toolchain and sufficient RAM for parallel sparse factorizations. The full profile uses conda-forge, real double-precision PETSc, MPICH and MUMPS. Create the solver environment separately from the lightweight profile. Both environment files target Linux x86-64. The explicit specification includes an x86-64-v3 architecture package and fixes the 161 conda-forge builds used for verification, including the compiler, OpenBLAS and MPI stack.

~~~sh
conda create -n magnetoelastic-prk2 --file linux-64-explicit.txt
conda activate magnetoelastic-prk2
python run.py check
python run.py quick --all
~~~

Alternatively, use [environment.yml](environment.yml) to let conda resolve the dependencies from the version constraints. Transitive dependencies and build variants can differ from the explicit specification.

~~~sh
conda env create -f environment.yml
conda activate magnetoelastic-prk2
python run.py check
python run.py quick --all
~~~

The launcher prints a run ID for every action except `check`. The quick command performs real finite element solves on small meshes. It checks invariants and exercises the solver paths. It does not measure publication accuracy or timings. First use compiles finite element kernels and can take several minutes, especially for the tetrahedral element. Keep the generated `results/.cache/` for subsequent runs.

A useful first full experiment is the energy study.

~~~sh
python run.py full --experiment 03
python run.py verify --experiment 03 --run-id FULL_RUN_ID
python run.py plot --experiment 03 --run-id FULL_RUN_ID
~~~

Replace `FULL_RUN_ID` with the identifier printed by the full command. For all six experiments use the following commands. Allow multiple hours on a workstation. Use one launcher process. The individual drivers start MPI processes when needed.

~~~sh
python run.py full --all
python run.py verify --all --run-id FULL_RUN_ID
python run.py plot --all --run-id FULL_RUN_ID
~~~

## Resource planning

Wall times depend on hardware. The four original convergence studies took about 20 minutes in total, including one additional coarse time level. On the authors' machine, the stored solve times sum to about 49 minutes for 02 and 80 minutes for the 96 trials in 04, excluding warmups and process startup. The two 05 load series originally took about 21 and 25 minutes. In 06, the original worker logs recorded up to 2.86 GiB per job. The 12 independent jobs totaled about 68 worker-minutes. Leave additional memory for compilation and factorization. The heaviest 01 study uses eight ranks. Allow several hours for the full suite, especially with an empty compilation cache.

## Resume an interrupted computation

Use the ID of a stopped full run from the same source revision. Changes to Python files, including comments and docstrings, change the recorded hashes. For example, to continue the fourth experiment from an interrupted full run, execute the first command and use its **new** ID in the other two.

~~~sh
python run.py full --experiment 04 --resume OLD_FULL_RUN_ID
python run.py verify --experiment 04 --run-id NEW_FULL_RUN_ID
python run.py plot --experiment 04 --run-id NEW_FULL_RUN_ID
~~~

To resume all six groups from one interrupted full run, use `python run.py full --all --resume OLD_FULL_RUN_ID`. Keep the same software, machine, CPU availability, rank settings and worker count. Use `--workers` again when applicable. The launcher checks recorded settings and package versions, the source digests for each group and the reference manifest. It preserves the previous result directory and writes to a new one. An experiment that the earlier run never reached starts from scratch.

| ID | Smallest unit reused |
| --- | --- |
| 01 | One mesh family and refinement study |
| 02 | A direct or unpreconditioned trial, or an ILU batch, in schedule order |
| 03 | One energy study |
| 04 | The parameter scan and individual completed timing trials |
| 05 | The complete direct or inverse load series |
| 06 | One ramp or one group of constant fields |

Groups 01, 03, 05 and 06 copy results with intact completion records and matching file hashes. Other units are recomputed. Groups 02 and 04 validate the copied timing records as described in their guides. A partially finished trajectory starts over. Use uninterrupted runs on an idle machine for timing comparisons.

## What each command checks

- `check` checks the reference file inventory, SHA-256 digests, driver presence and numerical libraries. The solver check compiles a C program and launches MPI affinity probes on one logical CPU and two separate cores. With `--plot-only` it skips those probes and the solver libraries.
- `plot` reads the archive by default. Supply `--run-id` to use a completed full computation.
- `python run.py verify --all --reference` checks the archived records and derived quantities. This is a data consistency check.
- `python run.py verify --all` compares new results to the archive. Without an ID it selects the latest full run for each requested experiment separately and fails if that run is missing, incomplete or failed. Choose `--run-id` to check a specific run. This prevents a failed calculation from being hidden by older data.
- `quick`, `full`, `plot` and `verify` require either `--all` or `--experiment NN`. A failed experiment is recorded and the remaining selected experiments continue. The command exits with nonzero status if any of them failed.

To run the automated tests in temporary directories, use `python -B -m unittest discover -s tests -v`.

## Repository structure and provenance

- [run.py](run.py) selects experiments and manages the output directories.
- [src/solvers](src/solvers/) and [src/elements](src/elements/) implement the time integrators and finite elements. The [magnetic solver guide](experiments/02_magnetic_solvers/README.md#benchmark) links the four formulations to the equations in the paper.
- [experiments](experiments/) contains the drivers, parameter settings, verification routines and plotting scripts. [tests](tests/) contains the automated tests.
- [figures](figures/) contains the two README previews. The plotting commands generate the manuscript figures as PDF or EPS files. Font rendering and EPS metadata can vary with the software environment.
- `reference_data/NN/` contains the original numerical observations used for the manuscript plots and tables. The drivers never write computation results there. `reference_sha256.json` covers 75 files. `provenance.json` maps those files to original research records by relative name and digest. Those original paths are historical identifiers only. Keep the original line endings in the reference files so their checksums remain valid.
- Tables 2 and 3 use saved four-significant-digit errors. Tables 4 and 5 use compact records from the 60 individual trials. Six energy files retain the original numerical rows with portable source paths in their headers. The remaining 64 files are byte copies of selected records and field snapshots.
- The historical source checks for 03–06 are summarized in `provenance.json`. The recovered C2 driver matches the SHA-256 recorded for the original unpreconditioned GMRES runs. A later change to the summation of stage times leaves Table 5 unchanged. The [Section 6.2 guide](experiments/02_magnetic_solvers/README.md) explains the timing protocol and the archived 6N startup breakdown.
- The archive includes separate static-curvature histories for Figure 12(c) derived by replay at the stored loading settings. Fresh bilayer runs export these observables directly. See the Section 6.6 guide.

Each plot, verification or simulation uses a new `results/<run-id>/` folder with `summary.json`. Within it, each experiment records `state.json`, `run.log`, computed `data/` where applicable and `output/`. Metadata includes source hashes, software versions, thread settings and the selected input directory. Read `output/verification.json` after a quick run or verification. Full runs should always be followed by verification.

## Citation and reuse

Yongyong Cai and Xingwei Yang. *A second-order, linear, decoupled, length-preserving, and unconditionally energy-stable mixed finite element method for the Landau–Lifshitz equation coupled to elastodynamics*. Manuscript.

Please cite the manuscript when using these experiments. [CITATION.cff](CITATION.cff) contains the citation metadata for version 1.0.0-rc.1. This release candidate has no separate open-source license. Contact the authors for redistribution permissions. The external libraries retain their own licenses.
