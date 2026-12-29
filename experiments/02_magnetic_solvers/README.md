# Section 6.2 · Four magnetic formulations

Run from the package root.

```sh
python run.py plot --experiment 02
python run.py quick --experiment 02
python run.py full --experiment 02
python run.py verify --experiment 02
```

The plot command rebuilds `output/table_4.csv` and `output/table_5.csv` from the archived records. Quick and full run the exchange-only solver. Verification checks the latest full run and refuses an incomplete one. Add `--reference` to check the archive alone.

## Benchmark

All four formulations use Q1/GLL on the unit cube with 10 time steps to T = 0.02 and exchange and damping coefficients both equal to one. The projected startup contributes one stage. The following nine steps contribute two stages each. The 2N method reconstructs its basis at each stage from the Cartesian axis least aligned with the local tangent-plane normal.

| Stage solver | Paper equation | Unknowns at each magnetic node |
| --- | --- | --- |
| [6N](../../src/solvers/magnetic/prk2_6N.py) | (4.1) | Three magnetization and three effective-field components |
| [3N](../../src/solvers/magnetic/prk2_3N.py) | (5.2) | Three magnetization components |
| [4N](../../src/solvers/magnetic/prk2_4N.py) | (5.8) | Three derivative components and a scalar multiplier |
| [2N](../../src/solvers/magnetic/prk2_2N.py) | (5.13) | Two local tangent coordinates of the stage derivative |

The [shared time loop](../../src/solvers/magnetic/prk2_common.py) supplies the stage data in Table 1. In stage 2, `xi` is the projected first-stage magnetization, while `m_ex` is its unprojected value. In the 4N solver, `H_parallel` is the multiplier $\lambda_h$ (the nodal normal component of the effective field). In the 2N solver, `Q_perp` is the tangent basis matrix $Q$ in (5.12).

Run the driver once on Linux or WSL2 with MPICH. All workers run sequentially with one MPI rank, one BLAS/OpenMP thread and the same logical CPU (the first allowed CPU, originally CPU 0). The driver writes worker groups, process IDs, CPU and case order to `data/launches.json`.

Each direct trial (A) and each unpreconditioned GMRES trial (C2) starts in a fresh process. On a grid with four cells per direction, A first runs a direct 6N warmup. C2 first builds a separate direct 6N reference and runs all four formulations on that small grid. The driver excludes these six warmup runs from the measured records. The ILU(0) trials share a process within each published batch. Each such process first assembles the mass and stiffness matrices on the small grid.

Process startup and warmup are outside the timing window. Complete times include operator setup, assembly, solution, field recovery, projections, histories, diagnostics and solver cleanup. Mesh generation, comparison with the reference fields and file output are excluded.

The quick run uses four cells per direction with one repeat of all 12 combinations. The full run has 60 cases. It performs three direct runs per formulation and mesh with 8, 16 and 32 cells per direction, then three runs per formulation for each GMRES configuration on the finest mesh. Archived solves took about 49 minutes total on one core of an Intel Core i7-14650HX. Timing depends on hardware and competing workloads.

### Resume an interrupted full run

Use the original run ID on the same machine, with unchanged CPU availability and workload conditions.

~~~sh
python run.py full --experiment 02 --resume FULL_RUN_ID
python run.py verify --experiment 02 --run-id NEW_FULL_RUN_ID
~~~

Use the new ID printed by the resume command for NEW_FULL_RUN_ID. The original run directory remains intact.

The driver reruns the warmups and reuses consecutive completed workers from the start of the schedule. Before reuse it checks the CPU, case order, numerical records, and SHA-256 digests of worker results and the direct 6N reference files. The first incomplete or invalid worker and all later workers run again. An ILU(0) batch is always repeated as a unit. Previous records, launch logs and any reference files to be replaced are retained under `data/before-resume-*/`. For a new performance comparison, use a fresh uninterrupted full run on an idle machine.

### Table 4

At each stage PETSc uses MUMPS for the LU factorization and reuses those factors for two residual corrections. The first 6N run creates the reference fields for that grid in the new data directory. The comparison aligns fields by Cartesian node coordinates and takes the maximum relative Euclidean difference over all accepted magnetizations, all stage effective fields and all stage derivatives separately. The table gives maxima over the three repeats. The speedup is the ratio of the median 6N time to the median time for the specified formulation on the same grid.

### Table 5

The physical initial guess corresponds to zero stage derivative in all four systems. GMRES uses a restart length of 30, the unpreconditioned residual norm, relative tolerance 5e-12 and absolute tolerance 1e-15. The iteration caps are 20,000 without preconditioning and 600 with right ILU(0). PETSc rebuilds ILU(0) in natural order at each stage with no shift. In the 4N ILU case only, the code stores explicit zeros on the multiplier diagonal.

The table gives medians across runs for complete time, cumulative GMRES time and cumulative iterations. In the original unpreconditioned 6N runs, PETSc reported KSP_DIVERGED_BREAKDOWN at startup after 10,020 iterations. The driver records the actual reason, iteration count and recomputed relative residual if a run stops. A stopped run contributes no completed time. A converged 6N run on a different installation must pass the same solution checks as the other formulations. Changes in convergence or iteration counts appear in `verification.json`.

## Checks and provenance

The driver checks dimensions, all 19 stages, positive KSP termination reasons and residual-correction counts for completed runs. The original 6N residual and normwise backward error must each be at most 1e-10, and the maximum unit-length defect at most 1e-14.

The summed factorization and GMRES times must fit within each measured solve. Iteration counts must be positive integers within the relevant cap. A startup breakdown must report consistent termination codes and iteration totals, with setup and GMRES times within the elapsed time to failure. Iteration counts and durations may differ across machines.

| Maximum relative differences | Accepted m | Stage H | Stage k |
| --- | --- | --- | --- |
| Direct | 1e-12 | 1e-10 | 1e-10 |
| Iterative | 1e-10 | 1e-8 | 1e-8 |

Full runs compare exchange energy at all 11 time levels with archived 6N energies on the same grid to absolute tolerance 1e-10. Quick runs check decay internally. No timing threshold is imposed. The archived summaries cannot recover the original full solution fields. Fresh computations save the full 6N history for each grid as `reference_n*.npz` and recompute the field comparisons.

The archive `reference_data/02/records.json` contains 60 repeat records with per-stage statistics for the 57 complete runs. It preserves the original timing observations and uses the first direct 6N run on each grid for its energy history.

- Direct and unpreconditioned runs come from batch `20261128T050623085166Z`, groups A and C2.
- ILU(0) records for 6N, 3N and the least-aligned-axis 2N formulation come from `20261214T070824923473Z` and `20261214T070908459399Z`. The latter two repeats are numbered 2 and 3.
- The three 4N ILU(0) records come from `20261214T071024456639Z` with explicit zero diagonal entries. Exploratory fixed-axis runs and runs without those stored zeros are excluded.

The recovered C2 source matches the SHA-256 in the original batch's provenance record. The group A and ILU(0) sources and the common GMRES adapter also matched their recorded checksums at packaging. The [package provenance](../../provenance.json) lists the recovered and later driver digests.

The later C2 driver changed only the summary calculation and its imports. This package uses the same `math.fsum` calculation to sum GMRES times over stages within each completed run before taking the median over runs. Recomputing both summaries from the 12 archived C2 trials gave identical entries in Table 5. The only numerical difference was about 5.68e-14 seconds in the 4N median of total stage times, which is not a column in Table 5.
