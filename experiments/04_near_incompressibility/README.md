# Section 6.4 · Nearly incompressible elasticity

Run from the root of the package.

~~~sh
python run.py plot --experiment 04
python run.py verify --experiment 04 --reference
python run.py quick --experiment 04
python run.py full --experiment 04
python run.py verify --experiment 04
~~~

Both schemes use the same magnetic update. One solves the mechanical equations with Hu mixed elements. The other uses a continuous Q2 displacement formulation. The same exact fields in `exact_data.py` determine the forcing. The final time is 0.02, the shear modulus is 1 and the magnetostriction coefficient is 0.15.

| Product | Inputs relative to the data folder | Full settings |
| --- | --- | --- |
| Figure 3, hu_q2_comparison.eps | comparison_n16.txt | 16 cells per direction, 10 steps, lambda = 1, 100, 10000, 1000000 |
| Figure 4, hu_q2_work_precision.eps | work_precision/n*/lambda*/summary.csv | 8 and 16 cells per direction, lambda = 1 and 10, 5, 10, 20 and 40 steps |

## Execution

The driver uses two MPICH ranks bound to cores, one thread per rank, and MUMPS. The quick run exercises both formulations at all four values of lambda on a 2 × 2 × 2 mesh. It also executes a warm-up and a two-step timing run per method at lambda = 1. The small mesh is for testing only.

In the full timing study, the matrix is assembled and factored once for the fixed time step. For Q2, the prescribed displacement is zero. The timed branch omits the corresponding zero lifting after the warm-up checks that it leaves the right-hand side unchanged. The reported matrix order includes boundary rows. The 32 method and parameter combinations have three timing trials each. Wall time includes setup and advancement. Avoid running other workloads during timing.

To recompute Figure 3 alone on Linux without the 96 timing trials, the following optional commands use a fresh folder. Run them in the activated environment at the package root.

~~~sh
mkdir -p results/scan
mpiexec -n 2 -bind-to core python -B -u -m mpi4py experiments/04_near_incompressibility/comparison.py --mesh 16 --output results/scan/comparison_n16.txt
python -B -c "import sys, pathlib; sys.path.insert(0, 'experiments/04_near_incompressibility'); import driver; print(driver.check_scan(pathlib.Path('results/scan')))"
python -B experiments/04_near_incompressibility/plot.py --input results/scan/comparison_n16.txt --output-dir results/scan
~~~

A standalone scan is separate from the complete runs tracked by the launcher.

## Interrupted full runs

After the original job has stopped, replace FULL_RUN_ID with its printed identifier and use the same machine, software environment, CPU binding and sources.

~~~sh
python run.py full --experiment 04 --resume FULL_RUN_ID
python run.py verify --experiment 04 --run-id NEW_FULL_RUN_ID
python run.py plot --experiment 04 --run-id NEW_FULL_RUN_ID
~~~

Use the new ID printed by the resume command for NEW_FULL_RUN_ID. The original run directory remains intact.

The driver validates and skips the completed scan and timing groups. For a partial group it compares the recorded configuration, versions, rank affinity and source hashes, repeats the warm-up, and runs only missing trials. After each measurement an atomic file replacement commits the accumulated rows. If a timing CSV ends with an unterminated line, the driver saves the original file as `timings.csv.*.bak` and repeats that trial. Validation failures in completed groups or complete rows stop the restart. Keep the results for diagnosis and start a fresh run if the configuration changes.

## Verification

The scan check compares the displacement, deviatoric stress, pressure and magnetization errors along with the additional torque and traction diagnostics. It uses relative tolerance 1e-4 and absolute tolerance 1e-12. Hu normal-traction jumps must be below 1e-9. The nodal unit-length defect must be below 1e-12.

For Figure 4 the driver reconstructs the medians and extrema from the 96 records in `timings.csv`, checks repeat identifiers, time steps, solver options and matrix orders, and compares median magnetization errors to the archive with relative tolerance 1e-5 and absolute tolerance 1e-12. The three repeats must agree in magnetization error to 1e-12 in absolute value. New wall-clock times are evaluated for internal consistency only. The original scan header identifies the source files used in the research run. New runs record the packaged file hashes.

Every trial must have nodal length defect below 1e-12, one assembly and one symbolic and numeric factorization for each mechanical system, one initial backsolve and one CN backsolve per step. In `output/verification.json`, `mechanical_timings` gives the median CN mechanical time for each point. On the archived 16-cell grid with lambda = 10 and 40 steps, these medians are 29.9 s for Hu and 29.1 s for Q2. Figure 4 retains the published time ticks for the archive and adapts them to new timing data when plotting a full run.
