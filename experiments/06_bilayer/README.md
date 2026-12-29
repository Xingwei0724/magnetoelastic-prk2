# Section 6.6 · Dynamic bending of a film–substrate bilayer

The three figures use an 800 nm square FeCoSiB film bonded to a 50 nm substrate. The mesh has 16 × 16 cells in the plane, six substrate layers and two film layers. The metadata encodes this as `[16, 6, 2]`. The three entries mean in-plane subdivisions per direction, substrate layers and film layers. The physical constants and unit conversions appear in `initial_data.py`.

## Run

Run from the package root. Each run writes to a fresh directory.
Replace FULL_RUN_ID with the identifier printed by the full command.

~~~sh
python run.py plot --experiment 06
python run.py verify --experiment 06 --reference
python run.py quick --experiment 06
python run.py full --experiment 06
python run.py verify --experiment 06 --run-id FULL_RUN_ID
python run.py plot --experiment 06 --run-id FULL_RUN_ID
~~~

- `verify` uses NumPy. Plotting also needs Matplotlib. Neither action imports a finite element runtime.
- `quick` and `full` use the package's DOLFINx environment with SciPy, Basix, mpi4py and PETSc with MUMPS. Run one MPI rank. Each case factors its own static and dynamic matrices. The default is one job at a time. Use `--workers 2` with the full command to increase concurrency if memory permits. Per-job logs go to `DATA_DIR/logs`.
- `quick` uses a 4 × 4 × (3 + 1) mesh. It computes the bias equilibrium, advances four held-field steps and solves a three-step ramp with two subsequent hold steps. It checks projection, linear residuals, mechanical balance and fixed-magnetization curvature. This is a smoke test only.
- `full` runs the complete experiment and assembles the raw histories, derived tables and sampled displacement fields. A separate `verify` compares them with the archive. Both `verify` and `quick` write `OUTPUT_DIR/verification.json` and exit with a nonzero status upon a failed check.

## Data and observables

| Figure | Output PDF | Inputs under DATA_DIR |
| --- | --- | --- |
| 10 | `stoney_bilayer.pdf` | `thin_field/field.txt`, `thickness.txt`, `held_field.json` |
| 11 | `bilayer_magnetization_bending.pdf` | `fixed_m/shape_*.npz`, `midplane_*.npz`, `ramp_*.txt` |
| 12 | `bilayer_rate_response.pdf` | `fixed_m/ramp_*.txt`, `fixed_m_*.txt` and the static curvature histories described below |

Magnetization is dimensionless. The history columns identify time in ps, field in mT, stress in MPa, curvature in inverse meters and displacement in pm. The film magnetization is averaged over the entire film. Film stresses and the quadratic curvature fit use the central 400 nm square. The displayed displacement is magnified 2000 times in the geometry and the color scale retains the physical values.

The magnetic equations use Q1/GLL in the film and the projected PRK2 update. The Hu stress–velocity system covers both layers, with traction-free outer faces and zero body force. Static solves remove the six rigid motions. The dynamic step uses Crank–Nicolson. Each fixed-magnetization comparison solves static elasticity at the instantaneous magnetization of the dynamic solution.

**Constant fields.** At a 20 mT bias, the transverse field ranges from 0 to 80 mT in 5 mT increments for the thickness ratio 0.005. The additional ratios 0.01, 0.05 and 0.1 each use 0 and 80 mT. All 23 runs use 800 steps of 1 ps. Increments use the matching zero-transverse-field endpoint. Independent equilibria use a relative torque tolerance of 1e-9. The checks reconstruct all 19 nonzero comparisons, the Stoney estimates and the finite-thickness correction. They require maximum relative discrepancies below 0.001% for stress and 0.006% for curvature against the equilibria, and below 1.11% for the Stoney stress at ratio 0.005.

**Transients.** A 5 nm film starts at bias-field equilibrium with zero velocity. A half-cosine ramp reaches 80 mT in 50, 800 or 3200 ps. Each ramp is followed by 800 ps of constant field at a 1 ps step. The checks recompute post-ramp magnetization peaks, stress peaks, dynamic–static stress gaps and surface displacement maxima. They check the manuscript values at their reported precision. For fresh data they also compare the dynamic and fixed-magnetization curves and surface samples pointwise with the archive. The relative tolerance is 1e-5, with absolute tolerances of 2e-6 for magnetization and stress in MPa, 2e-4 for curvature in inverse meters and 1e-4 for displacement in pm. See `verification.py` for the individual tests.

## Archived and newly computed results

The archived inputs are drawn from `refined_16x16x8`. The historical `run.json` and other JSON files record several production stages. Their source digests describe those stages. This package uses localized imports and output paths, updated plotting routines and the later displacement-sampling and curvature-export routines. A full run records its own metadata.

The earlier fixed-magnetization tables recorded stresses only. For Figure 12(c), the archive supplies separately replayed static curvature in `fixed_m/curvature_replay/`. The replay metadata reports zero maximum differences in the checked static stress and dynamic curvature for each rise time. The reader checks matching time grids, stress histories and residuals before accepting a replay. It requires all 801 samples. Fresh runs write both static curvature components directly into the fixed-magnetization tables, with no need to copy replay files. Verification of archived data checks internal consistency and reported values. Only verification of independently computed full results tests numerical reproduction.

All twelve source digests in the original run metadata were matched. Later revisions export the two static curvature components already computed in the fixed-magnetization comparison and sample the displacement at the midplane of a multilayer film. These changes leave the PRK2 stages, the mechanical update and the static solves unchanged.
