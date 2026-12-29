# Section 6.5 · Clamped FeCoSiB bar

Run these commands from the package root.

~~~sh
python run.py plot --experiment 05
python run.py verify --experiment 05 --reference
python run.py quick --experiment 05
python run.py full --experiment 05
python run.py verify --experiment 05 --run-id FULL_RUN_ID
python run.py plot --experiment 05 --run-id FULL_RUN_ID
~~~

Replace FULL_RUN_ID with a completed full run identifier. Plotting reads the archived
records by default and requires NumPy and Matplotlib. The PDE runs use DOLFINx,
the common cuboid PRK2–CN solver, the Hu stress element, PETSc, MUMPS and MPI.
REPRO_BAR_RANKS sets the MPI size. The defaults are one rank for quick and eight
for full. Each rank uses one BLAS/OpenMP thread.

## Inputs and output

The domain is a 20 × 6 × 6 bar in exchange lengths, clamped at x = 0.
The initial magnetization is (1,0,0), the initial velocity is zero, and the
static elasticity solve includes gravity. The direct test uses zero traction
and a field along +y with dimensionless strengths 0, 0.0003 and 0.0007.
The inverse test uses zero applied field and a traction along +y of 0, 50
or 100 Pa at x = 20, imposed weakly in both initialization and evolution.
The remaining free surfaces have zero traction. Both scans use the constants
in parameters.py. Full uses 40 × 12 × 12 cells and 500 steps of 2 ps, with
averages every five steps. Quick solves all six loads on 6 × 2 × 2 cells
for three steps each, with averages every step.

| Item | Input | Product |
|---|---|---|
| Table 6 | SI parameters and derived scales in parameters.py | table_6.csv |
| Figure 5 | Inverse case 01, initial state | bar_initial_magnetostriction_3d.pdf |
| Figure 6 | direct.txt | bar_direct_response.eps |
| Figure 7 | Positive fields, steps 0, 125, 250 and 500 | bar_direct_midplane.pdf |
| Figure 8 | inverse_transverse.txt | bar_inverse_response.eps |
| Figure 9 | Final states for all three tractions | bar_inverse_3d.pdf |

The two tab-separated TXT files store dimensionless volume averages of
magnetization and displacement. The control columns use mT and Pa respectively.
The two field folders contain two meshes, five case records and twelve snapshots.
Direct case 01 is the lower positive field. Inverse case 01 is the zero traction.
For display only, cellwise displacement traces are averaged at common points.
Figure 5 magnifies displacements by 10,000 and Figure 7 by 2,000.
The Figure 9 color scale represents dimensionless magnetization multiplied by 10^6.

## Verification

The reference TXT headers preserve source hashes from the original runs.
New results record hashes of the packaged sources. These differ because the
drivers now share settings, isolate output and only write selected snapshots.
Verification checks all sampled volume averages against the archive in a full
rerun, using relative tolerance 1e-5 and absolute tolerances 1e-10 for
magnetization and 5e-13 for displacement. It also checks finite values,
loads, time levels, physical scales and nodal lengths (tolerance 1e-12).
The archive check uses the saved snapshots to recompute means by Q1 trapezoidal
and cellwise Q2 Simpson integration. It checks the initial tip displacement
(1.92 pm), final midplane displacement minima and the three zero crossings of
m_z at x = 10, z = 3.

For a full rerun, verification also matches the fields below to the archive
at each material point, independently of MPI cell and vertex numbering.
Shared Q2 traces are averaged before comparison, as in the plots.

| Figure | Spatial comparison |
| --- | --- |
| 5 | All three components of the initial displacement at the 6,929 vertices |
| 7 | Initial Q2 geometry, displacement increments on the 81 × 25 section at y = 3 and five centerline magnetization vectors for each of the six panels |
| 9 | Dimensionless m_z on the 41 × 13 section at z = 3 for all three tractions |

The pointwise relative tolerance is 1e-5. Absolute tolerances are 1e-6 pm
for displacement and 1e-10 for magnetization. In `verification.json`,
`spatial_fields` lists frame counts and array shapes. Only a comparison
to newly computed data reports maximum absolute errors. The archive check
reconstructs the displayed fields and checks their internal consistency.
Quick checks only the reduced simulations and their internal consistency.
Its data do not represent the publication mesh or horizon.

## Historical sources

All eight source digests in the two original history headers were matched. The direct and inverse studies used different revisions of the cuboid solver. The later optional zero-displacement initialization stays disabled in both studies. Both have nonzero gravity, so the subsequent fix for a zero load functional is inactive. Full verification checks the spatial fields exported by the packaged implementation separately from the volume averages.
