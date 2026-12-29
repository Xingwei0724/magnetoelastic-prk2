# Section 6.1 · Spatial and temporal convergence

Run from the package root.

```sh
python run.py plot --experiment 01
python run.py quick --experiment 01
python run.py full --experiment 01
python run.py verify --experiment 01
```

The plot command rebuilds Tables 2 and 3 from the archive. Verification checks the latest full run and refuses an incomplete one. Add `--reference` to check the archive alone. The tables are `output/table_2.csv` and `output/table_3.csv` in the corresponding results directory.

## Discretization and profiles

The unforced test uses the initial magnetization and material parameters in each mesh family's `initial_data.py` under `src/solvers`. It starts with mechanical equilibrium and zero velocity. Each of the four studies runs in its own process to load the correct mesh-specific solver. The tetrahedral mesh splits each Cartesian cell into six tetrahedra. The final time is 0.02.

| Study | Refinement levels | Held fixed | MPI ranks, cuboid / tetrahedron |
| --- | --- | --- | --- |
| Table 2, space | 2, 4, 8, 16 cells per direction | 10 time steps | 4 / 8 |
| Table 3, time | 16, 32, 64, 128, 256 steps | 8 cells per direction | 4 / 4 |

The full driver launches MPI itself. The spatial runs use GMRES with block Jacobi for the magnetic equations and overlapping additive Schwarz for mechanics. The temporal runs use MUMPS. See `parameters.py` for the options and quadrature degrees.

The quick run uses one rank and compiles the generated C kernels with -O0 to shorten first-time compilation. Full runs keep the DOLFINx compiler defaults. It compares 2 and 4 cells per direction at 2 time steps, then 2 and 4 time steps on a mesh with 2 cells per direction. It checks finite positive differences and unit length of the accepted nodal magnetization to within 1e-12. A single refinement pair cannot establish an order of convergence.

## Data and checks

Each mesh family and study produces a CSV of final-time solution differences. The columns give the magnetization L2 and H1 norms, the stress L2 norm and the displacement L2 norm. Spatial comparison uses the mesh-specific discontinuous comparison spaces in `space_self_errors`. Temporal comparison uses `time_self_errors` on a fixed mesh. Rates are log2(previous difference / current difference) starting with the second pair.

The archive in `reference_data/01` contains four-significant-digit errors from the original runs. The temporal archive starts with the 16 versus 32 comparison shown in the paper. The full comparison checks all 56 errors, exact level pairs, positive finite values and decreasing errors. The relative tolerance of 6e-4 allows for rounding to four significant digits. The new data retain the computed precision so a displayed rate may occasionally differ in its last digit. The report is `output/verification.json`.
