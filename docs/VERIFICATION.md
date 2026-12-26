# Verification

PERM v41 (`perm.py`, SHA-256 `383553f4db3c93b5…`), December 2026. The numbers on this page come from the scripts in `tests/`,
except the speed table and the large model. How to run them: [tests/README.md](../tests/README.md).

The last functional change of `perm.py` ties the posts of the bridge preset rigidly to the deck. All scripts except `test_ui.py` were run again
after it on Linux and gave the same numbers. The Windows runs and `test_ui.py` are from before this change.

These checks show that PERM solves its equations correctly and agrees with known solutions. They do not show that a model of
your structure is right: that depends on the mesh, materials, supports and loads you give it.

## Where it was tested

| Blender | System | Python | NumPy (Blender's) | SciPy | PyPardiso |
|---|---|---|---|---|---|
| 4.2.23 LTS | Linux (Ubuntu 24.04), no graphics card | 3.11 | 1.24.3 | 1.15.3 | – |
| 4.5.15 LTS | same | 3.11 | 1.26.4 | 1.17.1 | – |
| 5.1.2 | same | 3.13 | 2.3.4 | 1.18.1 | without, and with 0.4.7 (oneMKL 2026.3) |
| 5.1.2 | Windows | 3.13 | 2.3.4 | 1.18.1 | 0.4.7 (oneMKL 2026.2.1) |

macOS was not tested.

## Summary

The numbers are passed checks.

| Test | 4.2.23 LTS, Linux | 4.5.15 LTS, Linux | 5.1.2, Linux | 5.1.2, Linux, PyPardiso | 5.1.2, Windows, PyPardiso |
|---|---|---|---|---|---|
| `test_commands.py`, every command | 79 of 79 commands | 79 of 79 commands | 79 of 79 commands | 79 of 79 commands | 79 of 79 commands |
| `test_benchmarks.py`, static benchmarks | 33 of 33 | 33 of 33 | 33 of 33 | 33 of 33 | 33 of 33 |
| `test_solver.py`, solver | 10 of 10 | 10 of 10 | 10 of 10 | 25 of 25 | 25 of 25 |
| `test_modal.py`, modal analysis | 41 of 41 | 41 of 41 | 41 of 41 | 41 of 41 | 41 of 41 |
| `test_modal_panel.py`, panel PERM Modal Analysis | 48 of 48 | 48 of 48 | 48 of 48 | 48 of 48 | 48 of 48 |
| `test_loads.py`, load presets | 52 of 52 | 52 of 52 | 52 of 52 | 52 of 52 | 52 of 52 |
| `test_layout.py`, reinforcement layout | 25 of 25 | 25 of 25 | 25 of 25 | 25 of 25 | 25 of 25 |
| `test_ui.py`, interface | pass | pass | pass | not run | not run |

The interface test needs a virtual screen and was run on Linux only.

**Between versions.** The 27 benchmarks that v32, the last public version, already had give exactly the same
values in v41 (SciPy, Blender 5.1.2). Between the Blender versions and the two solver libraries the benchmark
values differ by less than 1e-10 relative.

## Every command

`test_commands.py` calls all 79 operators of the add-on on generic meshes: plates, a curved shell, two joined parts, bars on
edges, a mesh with an n-gon, and the meshes of Blender's *Add* menu. A command passes when it finishes, or cancels with a
message where that is the right answer (nothing selected, no supports, no mesh), without a Python error. The script also
compares what was stored and computed with what was set: sums of loads and reactions, per-node forces, the exported JSON,
the face tags after *Clear ALL*, the files of the mesh export.

## Static benchmarks

Set up with the panel's commands (`test_benchmarks.py`). "Reference" is a closed-form value computed in the script, or the
published value named in the row. The tolerance is the discretisation error accepted for that mesh. Displacements are in m,
forces in N, stresses in Pa.

| Case | PERM | Reference | Difference | Tolerance |
|---|---|---|---|---|
| 1a cantilever strip 40x4 quads, tip deflection vs PL^3/3EI + PL/(kGA) (nu = 0) | 0.0213378 | 0.0213413 | 0.016 % | 0.5 % |
| 1b same strip, each quad split into two triangles (TRI3) | 0.0213378 | 0.0213413 | 0.016 % | 2 % |
| 1c strip on edge (in-plane bending, membrane action), tip deflection | 0.00134065 | 0.00134133 | 0.051 % | 1 % |
| 2a patch test, distorted quads: end displacement = sigma L / E | 0.000142857 | 0.000142857 | 0.000 % | 0.0001 % |
| 2b patch test: lateral contraction = -nu sigma Ly / E | -1.78571e-05 | -1.78571e-05 | 0.000 % | 0.0001 % |
| 2c patch test: global sigma_xx of every element (the one furthest from sigma) | 5e+06 | 5e+06 | 0.000 % | 0.0001 % |
| 2d patch test: largest \|sigma_yy\| and \|tau_xy\| of any element (zero) | 0.018149 | 0 | 0.018 (absolute) | 5 |
| 3a SS plate 16x16 quads, pressure (along the normal): centre deflection vs Navier | 0.000443931 | 0.000443609 | 0.073 % | 1 % |
| 3b SS plate: total applied force = q a^2 | 4000 | 4000 | 0.000 % | 1e-07 % |
| 3l same quad plate and pressure, solved as Triangles: total applied force = q a^2 | 4000 | 4000 | 0.000 % | 1e-07 % |
| 3m same: centre deflection | 0.000431524 | 0.000443609 | 2.724 % | 3 % |
| 3c same, surface load in the global direction (0, 0, -q) | 0.000443931 | 0.000443609 | 0.073 % | 1 % |
| 3d same plate under self-weight (rho g t per area) | 0.000683729 | 0.000683233 | 0.073 % | 1 % |
| 3e SS plate 16x16, central point load vs Navier | 0.000316998 | 0.000316698 | 0.095 % | 2 % |
| 3f SS plate 32x32 quads, pressure (mesh refinement) | 0.000444953 | 0.000443609 | 0.303 % | 0.5 % |
| 3g SS plate, 16x16x2 triangles solved as TRI3 | 0.000431524 | 0.000443609 | 2.724 % | 3 % |
| 3h same triangle mesh, topology QUAD4 (triangles joined to quads) | 0.000443931 | 0.000443609 | 0.073 % | 1 % |
| 3j same plate drawn in mm, object scaled by 0.001, rotated 25 degrees and moved (scale not applied) | 0.000443931 | 0.000443609 | 0.073 % | 1 % |
| 3k its surface-load resultant = q a^2 | 4000 | 4000 | 0.000 % | 0.001 % |
| 3i quarter plate 8x8 with two symmetry planes (CUSTOM: u_n and the two in-plane rotations) | 0.000443931 | 0.000443609 | 0.073 % | 1 % |
| 4a clamped plate 16x16, pressure: centre deflection vs 0.00126 q a^4 / D (Timoshenko's table) | 0.000138045 | 0.000137592 | 0.329 % | 2 % |
| 5a Scordelis-Lo roof, 16x16 over the whole roof, self-weight: free-edge midspan deflection vs 0.3024 | 0.30385 | 0.3024 | 0.480 % | 3 % |
| 5b same roof 32x32, load as a surface load of 90 N/m2 | 0.301655 | 0.3024 | 0.246 % | 2 % |
| 6a hemisphere with 18 degree hole, 16 elements per quadrant side: radial displacement under the load vs 0.0940 | 0.0928225 | 0.094 | 1.253 % | 5 % |
| 7a beam on 12 edges (no faces), axial extension = P L / E A | 0.000125 | 0.000125 | 0.000 % | 0.0001 % |
| 7b same beam, tip deflection = P L^3 / 3 E I + P L / (k G A), k = 5/6 | 0.200016 | 0.200016 | 0.000 % | 0.1 % |
| 7c truss on 12 edges, extension = P L / E A (A from the section) | 0.000125 | 0.000125 | 0.000 % | 0.0001 % |
| 8a truss on an axial spring (ELASTIC root): extension = P / k + P L / E A | 0.002625 | 0.002625 | 0.000 % | 0.0001 % |
| 8b reaction of the spring = -P | -5000 | -5000 | 0.000 % | 0.0001 % |
| 8c two roots on springs tied by a link: root movement = P / (k + 2 k_link) | 0.000625 | 0.000625 | 0.000 % | 0.0001 % |
| 8d ... the other root moves the other way | -0.000625 | -0.000625 | 0.000 % | 0.0001 % |
| 8e plate on four corner springs: corner settlement = P / (4 kz) | -0.0002 | -0.0002 | 0.000 % | 0.0001 % |
| 8f sum of the spring reactions = -P | 4000 | 4000 | 0.000 % | 0.0001 % |

Reference values: the simply supported plate is the Navier double sine series (Kirchhoff plate theory), summed in the script; it reproduces the coefficients 0.00406 (uniform load) and 0.01160 (central load) of Timoshenko and Woinowsky-Krieger, *Theory of Plates and Shells*. The clamped plate uses their coefficient 0.00126. 0.3024 (Scordelis-Lo roof) and 0.0940 (hemisphere with an 18° hole) are the values commonly used for these two problems of the shell test set of MacNeal and Harder (1985). PERM's shell is a Reissner-Mindlin element, so on a simply supported edge it is slightly more flexible than the Kirchhoff reference as the mesh is refined (3a against 3f).

## Solver

`test_solver.py`:

- **PyPardiso against SciPy** on a curved shell under self-weight: displacements, reactions, stresses and moments agree to
  better than 1e-8 of their largest values.
- **Fallback**: with PyPardiso or its Intel library missing, SciPy solves the model, with the same result.
- **The check of the solution**, on chains of springs with stiff links and a known exact solution: with links 1e9 times
  stiffer than the rest the residual stays above 1e-6 and the solution is accepted by the size of the correction (about 2e-5);
  its true error is about 1e-5 or smaller. With links 1e12 times stiffer the digits are lost and the solution is not accepted.
- **Models that are not held** (a plate pinned along one edge, a loose second part): PERM says that the results must not be
  used.

**Speed and memory.** One curved shell model under self-weight, solve only, one run each, on a computer with 2 cores and 8 GB:

| Degrees of freedom | | SciPy | PyPardiso |
|---|---|---|---|
| 110 166 | time | 5.1 s | 6.1 s |
| | peak memory | 1.2 GB | 0.5 GB |
| 400 266 | time | 94 s | 8.8 s |
| | peak memory | 3.9 GB | 1.8 GB |

**A large model.** A scanned girder bridge with railing (161 802 shells, 967 302 degrees of freedom, bearing pads, posts tied
rigidly to the deck, tied layers) under a uniform deck load, on a Windows PC with 32 GB of memory:

- PyPardiso: the solve took 19 s, the whole analysis about 6 minutes, and Blender used up to 6.8 GB.
- The residual was 3e-4 and the last correction 1e-5 of the largest displacement. A second solution with another factorisation
  differed by less than 5e-6 of the largest value (translations and rotations).
- SciPy alone: Blender had reached 8 GB and was still growing when the run was stopped, because the PC had no more free memory.

## Modal analysis and frequency response

- Simply supported strip of shells against the closed-form Timoshenko beam: bending modes 1 to 3 within 0.04 % (6.2694 against
  6.2692 Hz, 24.916 against 24.912 Hz, 55.471 against 55.452 Hz). Effective mass of mode 1: 80.9 % against 8/π² = 81.1 %.
- The mode shapes satisfy φᵀMφ = 1 and Kφ = ω²Mφ; the frequencies equal a dense solution of the same matrices.
- Frequency response from the modes against a direct solution of the damped equations, with all finite modes: difference below
  1e-7 of the largest value. Hammer and response exchanged give the same curve. The peak at midspan equals 1/(2ζM₁) within
  0.2 %, and its half-power width equals 2ζf within 0.2 %.
- A played mode moves the vertices by amplitude × sin(2πt/T) × mode shape, within 1e-6 m.

## Reinforcement layout

`test_layout.py`:

- Rules without steel give the displacements of PERM's plain element, on an irregular mesh with offsets, within 1e-11.
- A cantilever strip with bars at two heights: tip deflection within 0.02 % of the transformed section, and the movement of the
  mid-surface along the span that comes from the unsymmetric steel, within 0.001 %.
- A wall with three lines of strands, bent in its plane: tip deflection within 0.01 % of the transformed section; the steel volume is exact.
- Bars near both faces raise the bending frequency by the square root of the stiffness ratio, within 0.01 %.
- A missing or broken text block: the model is solved without the layout, and the report says so.

## Load presets

Totals, axle and wheel loads to 1e-6; midspan deflection of a strip against beam theory within 0.1 %.

## Not covered

- macOS; Blender older than 4.2; the interface test on Windows.
- *Open Results Folder*: the command ran, but the test machine has no file manager, so no folder window opened.
- The SciPy installer where pip is blocked or needs a proxy.
- A real display: the interface test draws with software OpenGL and calls the operators with `INVOKE_DEFAULT`; no mouse click on a
  button is simulated.
- Nonlinear materials, large displacements, buckling and time-history analysis (not in the add-on).
