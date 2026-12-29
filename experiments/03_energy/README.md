# Section 6.3 · Exchange and magnetoelastic energy histories

Run the following commands from the package root. Substitute the identifier
of a successful full run for FULL_RUN_ID.

~~~sh
python run.py plot --experiment 03
python run.py verify --experiment 03 --reference
python run.py quick --experiment 03
python run.py full --experiment 03
python run.py verify --experiment 03 --run-id FULL_RUN_ID
python run.py plot --experiment 03 --run-id FULL_RUN_ID
~~~

Plotting from the supplied text records uses only NumPy and Matplotlib.
Recomputation uses the shared cuboid PRK2–CN solver, the local initial_data.py,
PETSc with MUMPS, DOLFINx and MPI. The default full run uses two MPI ranks.
Quick uses one rank. REPRO_ENERGY_RANKS overrides these defaults.

## Manuscript settings

The cube has eight cells along each edge. All runs use Q1/GLL magnetization,
Hu stress–velocity discretization, zero initial velocity, zero body force,
zero applied field and homogeneous displacement conditions on the whole boundary.
The unforced tests start from the same smooth unit vector field in initial_data.py.
Both time integrators use projected backward Euler for the first step.

| Product | Record directory | Study |
|---|---|---|
| Figure 1, prk2_bdf2_exchange.eps | prk2_bdf2_exchange | PRK2 and projected BDF2, kappa = 0, T = 3, 6 steps |
| Figure 2(a), prk2_energy_boundedness.pdf | energy_boundedness | PRK2, T = 2, 2, 4, 8 and 16 steps |
| Figure 2(b), same PDF | energy_boundedness | PRK2, T = 50, 100 steps |
| Figure 2(c), same PDF | lambda_consistency | PRK2, T = 2, 80 steps, lambda = 1, 100, 10000 and 1000000 |

The last study uses A_ex = 0.02, mu = 10 and kappa = 0.5. Other coupled
runs use A_ex = mu = lambda = 1 and kappa = 0.15. All runs use unit damping
and mass density. The history and summary files are tab-separated. Archive
headers preserve the original source hashes with machine-specific path
prefixes removed. New runs hash the packaged scripts. Matplotlib writes
Figure 1 directly as EPS with an opaque bar fill equivalent to the original
color over a white background.

Quick checks both integrators and all three studies on a 2 × 2 × 2 mesh.
The time-step cases use 2 and 4 steps, the longer case uses 6 steps to T = 3
and the parameter study uses 2 steps to T = 0.05 at its two endpoint values.

## Verification

The full dataset has 11 histories and 473 time levels including initial states.
The verifier recomputes the total energy, component increments and resolved
increase counts. The threshold is 1e-12 times the larger of one and the maximum
absolute total energy per trajectory. Checks include energy-balance residuals
up to 2e-10, linear residuals up to 1e-8 and nodal length errors up to 2e-12.
Recomputed energy histories and cumulative diagnostics are compared to the
archived values with relative tolerance 2e-7 and absolute tolerance 2e-11.
Wall times and MPI counts are excluded from numerical comparisons.

For the archive and full run, the comparison checks for an increase of exchange
energy at BDF2 step 3 and none for PRK2. In the long coupled run, 26 resolved
positive total-energy increments are retained, with maximum about 6.0e-8.
The total stays at or below its initial value. Quick checks the numerical
identities on the smaller test only. These checks characterize finite trajectories.
