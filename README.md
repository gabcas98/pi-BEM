<p align="center">
  <img alt="pi-BEM" src="./docs/logo/logo.png" width="200" />
</p>

# pi-BEM: Parallel BEM Solver, Galerkin and FMM branch

[![Tests](https://github.com/gabcas98/pi-BEM/actions/workflows/tests.yml/badge.svg?branch=fmm-galerkin)](https://github.com/gabcas98/pi-BEM/actions/workflows/tests.yml?query=branch%3Afmm-galerkin)
[![Indent](https://github.com/gabcas98/pi-BEM/actions/workflows/indentation.yml/badge.svg?branch=fmm-galerkin)](https://github.com/gabcas98/pi-BEM/actions/workflows/indentation.yml?query=branch%3Afmm-galerkin)

pi-BEM solves the Laplace equation, the screened Laplace (modified
Helmholtz) equation and the Helmholtz equation with boundary element
methods. It is built on
[deal.II](https://github.com/dealii/dealii), with MPI and TBB parallelism,
Trilinos linear algebra and OpenCASCADE for CAD geometry.

This branch, `fmm-galerkin`, extends upstream
[mathLab/pi-BEM](https://github.com/mathLab/pi-BEM) and is merged with its
`master`. Upstream solves with collocation. This branch adds a Galerkin
formulation in 3D for:

- the Dirichlet problem;
- the mixed Dirichlet–Neumann–Robin problem, real or complex;
- a Galerkin fast multipole method, whose expansions also replace the
  collocation FMA of upstream;
- a dense LU factorization of the complex systems, collocation and Galerkin,
  and a block low-rank one for the collocation FMM;
- quadrature for sharp and thin CAD geometries;
- the exact CAD surface in the integrals.

Every upstream feature remains available.

## Contents

- [Features](#features)
- [Building](#building)
- [Running](#running)
- [Choosing a formulation](#choosing-a-formulation)
- [Testing](#testing)
- [Code structure](#code-structure)
- [Further documentation](#further-documentation)
- [Limitations and open problems](#limitations-and-open-problems)
- [Notice to developers](#notice-to-developers)
- [Authors, citation and licence](#authors-citation-and-licence)

## Features

### Formulations

| | Collocation (2D, 3D) | Galerkin (3D) |
|---|---|---|
| Dirichlet problem | yes | first kind, single layer `V t = (1/2 M + K) g` |
| Mixed Dirichlet / Neumann problem | yes | the symmetric system in `V`, `K`, `K'`, `W` |
| Robin conditions `a u + b du/dn = g` | yes | yes, also on parts of the mixed problem |
| Complex potentials, complex `a/b` | yes, two coupled blocks | yes, real and imaginary part in one system |
| Several potentials with the same operators | yes | yes, the operators are reused |
| Data by manifold ("slots") | yes | yes |
| Laplace kernel | yes | yes |
| Screened kernel `exp(-κr)/(4πr)` | yes | yes |
| Helmholtz kernel `exp(ikr)/(4πr)` | 3D, complex potentials, dense matrices or FMM | mixed problem, dense matrices or FMM |

- **Finite elements.** Both formulations use continuous (`FEQ`) or
  discontinuous elements of any order; the mixed Galerkin problem needs `FEQ`.
  There `Mixed Galerkin flux space = edges` lets the flux jump at the sharp
  edges of a mesh without double nodes
  ([docs/settings.md](docs/settings.md#sharp-edges-without-double-nodes-bemproblem3)).
  In collocation, discontinuous elements with Dirichlet conditions must have
  their nodes inside the cells (`FEDGQGauss`)
  ([docs/settings.md](docs/settings.md)). The geometry can be mapped with `FE`
  or `Q` mappings, or follow the exact CAD surface.
- **Collocation assembly.** In 3D the rows are integrated through the
  polynomial maps of the cells (`CollocationPanels`), without `FEValues`:
  1.5 s instead of 165 s for 9790 unknowns on 8 processes, with the same
  matrices.
- **Gradient recovery.** The surface gradient is recovered by L2 projection
  (`projection`). Galerkin solutions can also use weak and hypersingular
  recoveries.
- **Errors.** Errors are computed against a manufactured solution (nodal,
  L2, energy norm and the ratio to the best approximation), or from the
  boundary data alone.

### Galerkin quadrature

- **Singular pairs.** Pairs that share a cell, an edge or a vertex use
  Sauter–Schwab rules. Pairs that do not touch but are close are subdivided
  recursively.
- **Raised orders.** Four kinds of pairs can take a higher order:
  - *folded* pairs, which have nearly opposite normals, as at a trailing
    edge;
  - *kinked* pairs across sharp edges;
  - *skewed* cells;
  - selected materials.
- **Non-conforming pairs.** Hanging nodes are handled, also on the curved
  edges of the exact geometry.
- **Far field.** An optional tolerance lowers the order of well-separated
  pairs. A tolerance of 1e-10 changes no printed digit and halves the far
  field on fine meshes.
- **Speed.** Blocks of congruent pairs are reused, and the singular rules
  are cached.

### Fast multipole method

- **Collocation.** `CollocationFMMOperator` sums the quadrature points of
  all cells with `LaplaceFMM`, at the support points only. Near each
  support point it applies the singular and quasi-singular rules of the
  matrices, so it reproduces `Solution method = Direct` up to the
  truncation, with the Laplace, the screened and the Helmholtz kernel. Its
  preconditioner is built on that near band: the ILU (or AMG) of a real
  system, and for a complex one, unless `AMG` is asked for, a sparse LU on
  every process, with the complex Robin coefficients. For complex problems
  at `p = 2` and more there is also a two-level preconditioner, the dense LU
  of the system on the vertices of the cells, which takes fewer steps and
  less memory
  ([docs/complex-robin.md](docs/complex-robin.md#two-level-preconditioner)),
  and for any degree a block low-rank LU, described below.
- **Galerkin.** `GalerkinFMMOperator` handles the Dirichlet problem.
  `GalerkinCalderonFMMOperator` applies `V`, `K`, `K'` and `W` of the mixed
  problem, in one pass with the Laplace kernel. Both work with the Laplace
  and the screened kernel, and the mixed one also with the Helmholtz
  kernel; both are built on the expansions of `LaplaceFMM`.
- **Expansion settings.** The truncation order, the opening criterion and
  the points per leaf can be set separately for the operator, for the
  preconditioner and for the relaxed products of inexact GMRES. The order
  of the operator grows with the mesh by default, so that the error of the
  products stays below the discretisation error at `p = 2`
  ([docs/settings.md](docs/settings.md)).
- **Preconditioners.**
  - Dirichlet problem: Jacobi, BlockJacobi and PatchSchwarz, the last built
    on the near-field blocks; the Calderón preconditioners `Calderon` and
    `CalderonDual`, the latter on a dual mesh.
  - Mixed problem: diagonal and Calderón.

### Dense LU of the complex systems

`Linear solver = LU` factorizes the whole complex matrix, of the collocation
or of the mixed Galerkin problem, with ScaLAPACK and refines the solution with
one to three steps of flexible GMRES. The factors serve all the components with the same types of nodes, Robin coefficients and
constraints. On the seven radiation and diffraction potentials of a floating
hemisphere (4 processes, assembly excluded):

| Wavenumber times radius | Unknowns | GMRES | LU |
|---|---|---|---|
| 1 | 2974 | 21.6 s | 0.8 s |
| 15 | 2686 | 59.5 s | 0.7 s |

The time grows with the cube of the unknowns and the memory with their
square: the factors take 0.8 GB for 10,000 unknowns and 9.8 GB for 35,000 in
single precision, the default, besides the matrices.

### Block low-rank LU of the complex collocation

`Preconditioner = BlockLowRank`, with `Solution method = FMA`, factorizes an
approximation of the whole complex system without storing the matrix. A block
GCR then solves several right-hand sides together, with products of the FMM on
several vectors at a time. On the seven potentials of a ship with forward speed
(10 processes, whole program):

| Unknowns | Dense LU | Peak memory | `BlockLowRank` | Peak memory |
|---|---|---|---|---|
| 14 001 | 66 s | 9.0 GB | 13 s | 3.2 GB |
| 18 028 | 117 s | 13.1 GB | 30 s | 4.5 GB |
| 76 402 | | | 194 s | 18.2 GB |

A program that uses the library can solve its problems together and add an
operator to the flux of the Robin nodes (`RobinFluxOperator`), such as that of
a free surface with forward speed
([docs/complex-robin.md](docs/complex-robin.md#block-low-rank-lu-and-block-gcr)).

### Geometry and meshes

- **Mesh input.** Meshes are read in `inp`, `msh` and `vtk` formats, with
  IGES surfaces and curves attached as manifolds (inherited from upstream).
- **Exact geometry** (`Exact geometry = true`). The integrals use points on
  the CAD surface. There are two maps:
  - closest-point projection;
  - the parametric map of the faces.

  The parametric map can be interpolated by polynomials. Cells that span
  several CAD faces, or a C0 knot, are handled, and hanging-node
  constraints are taken at the physical points.
- **Refinement.**
  - by surface curvature, isotropic or in one direction;
  - graded towards a point;
  - exponential towards a corner;
  - extra cycles on selected materials;
  - adaptive refinement of the mixed problem, with Dörfler marking of jump
    or exact indicators in the energy or the L2 norm.
- **Mesh tools.** `tools/cut_cad.cc` keeps the part of a hull model below
  the waterline and adds the waterline curves. `tools/snap_mesh.cc` moves
  the vertices of a coarse mesh onto the CAD curves and surfaces.

## Building

### Requirements

- deal.II 9.8.0, configured with MPI, Trilinos, TBB and OpenCASCADE (METIS
  for the partition of the mesh). The
  [deal.II readme](https://www.dealii.org/developer/readme.html) describes
  the configuration; [candi](https://github.com/dealii/candi) or
  [spack](https://github.com/dealii/dealii/wiki/deal.II-in-Spack) install
  everything.
- ScaLAPACK in deal.II, only for `Linear solver = LU`.
- CMake, a compiler supported by deal.II 9.8, and `numdiff` for the tests.

### Native build

```sh
git clone -b fmm-galerkin https://github.com/gabcas98/pi-BEM.git
cd pi-BEM
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=DebugRelease ..
make -j8
```

- **Build types.** `DebugRelease` builds both variants; `Release` or
  `Debug` builds one. Debug targets carry the suffix `.g`, as in
  `bem_fma_3d.g`, and are thirty to fifty times slower on Galerkin
  problems.
- **Processor-specific kernels.** By default the FMM and the Galerkin
  quadrature are compiled with `-march=native`. Use
  `-DBEM_NATIVE_FMM=OFF` for executables that must run on other machines.
- **Targets.** The build produces:
  - `bem_fma_2d` and `bem_fma_3d`, the programs;
  - `libbem_fma-lib.so`, the library;
  - the benchmarks of `benchmarks/` and the tools of `tools/`;
  - the tests.

### Docker

The CI builds `docker/Dockerfile.ci` (Ubuntu 26.04 with the deal.II 9.8.0
backports package):

```sh
docker build -f docker/Dockerfile.ci -t pi-bem-ci:9.8.0 .
docker run --rm -v "$PWD:/workspace" -w /workspace pi-bem-ci:9.8.0 bash -lc '
  cmake -S . -B build-docker -GNinja -DCMAKE_BUILD_TYPE=DebugRelease &&
  cmake --build build-docker -j 4 &&
  cd build-docker && ctest --output-on-failure'
```

When running as root, add
`-e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
[docs/complex-robin.md](docs/complex-robin.md) has more examples for the
deal.II images.

## Running

- **Parameter file.** Each program reads `parameters_bem_3.prm`
  (`parameters_bem_2.prm` in 2D) in its working directory. It writes every
  parameter, with its value and documentation, to
  `used_parameters_bem_3.prm`. A run without a parameter file therefore
  writes a complete file of defaults to start from.
- **Threads.** The only command-line argument is the number of threads per
  process:

  ```sh
  mpirun -np 8 /path/to/build/bem_fma_3d 1
  ```

- **Paths.** Meshes and CAD files are found by paths relative to the
  working directory (`Input grid name`, `Input path to CAD files` in
  `ComputationalDomain<3>`).

### A first Galerkin run

The base files of the regression suite are complete examples. For instance,
the mixed Dirichlet–Robin problem on a sphere:

```sh
mkdir run && cd run
ln -s ../RUN_REGRESSION/sphere sphere
cp ../RUN_REGRESSION/base/sphere_real_robin.prm parameters_bem_3.prm
```

The file is set up for collocation. Change these entries of
`BEMProblem<3>` to solve with Galerkin:

```text
subsection BEMProblem<3>
  set Boundary integral formulation = galerkin
  set Linear solver                 = CG
  set Preconditioner                = BlockJacobi
  set Solution method               = FMA
end
```

Then run `mpirun -np 4 ../build/bem_fma_3d 1`. The log prints the relative
L2 errors of the computed flux and potential, part by part, and the number
of GMRES steps.

The other files in `RUN_REGRESSION/base/` cover more cases:

| File | Problem |
|---|---|
| `naca_mixed.prm` | mixed problem on the NACA 0012 wing, CAD geometry, FMM, Calderón preconditioner |
| `cube_mixed.prm` | mixed problem on flat faces with sharp edges, no CAD files |
| `g_p1_bal0_weak.prm`, `g_p2_bal0_weak.prm` | Galerkin Dirichlet problem on a sphere in a box |
| `screened_p2_bal0_weak.prm` | screened kernel, Dirichlet problem |
| `sphere_screened_robin.prm` | screened kernel, mixed problem with a Robin part |
| `sphere_helmholtz_robin.prm` | Helmholtz kernel, plane wave with Dirichlet and impedance parts, collocation |
| `sphere_complex_galerkin.prm` | complex problem with Robin coupling |
| `sphere_free_surface.prm` | complex Robin condition of a free surface, collocation |
| `sphere_components_*.prm`, `sphere_slots_*.prm` | several components, data by manifold |

`RUN_REGRESSION/run_regression.py` lists the settings it changes for each
case. Upstream samples are in `samples/`.

## Choosing a formulation

The boundary ids in `ComputationalDomain<3>/Boundary Conditions ID Numbers`
decide the problem (`Dirichlet boundary ids`, `Neumann boundary ids`,
`Robin boundary ids`). The parameters of `BEMProblem<3>` decide how it is
solved:

| Problem | Parameters of `BEMProblem<3>` | Solver |
|---|---|---|
| Collocation, any boundary conditions | `Boundary integral formulation = collocation`, `Linear solver = GMRES`, `Preconditioner = ILU` or `AMG` | GMRES on the collocation system |
| Collocation, real potentials, not Neumann everywhere | `collocation`, `Solution method = Direct`, `Linear solver = MUMPS` | direct solver |
| Collocation, complex potentials | `collocation`, `Solution method = Direct`, `Linear solver = LU`, `Dense LU precision = single` or `double` | dense LU, refined by GMRES |
| Collocation, complex potentials, `p = 2` and more, large meshes | `collocation`, `Solution method = FMA`, `Preconditioner = TwoLevel` (`FEQ` elements) | GMRES with the dense LU of the vertices |
| Collocation, complex potentials, any `p`, large meshes | `collocation`, `Solution method = FMA`, `Preconditioner = BlockLowRank` | block GCR with the block low-rank LU |
| Galerkin, mixed, complex potentials | `galerkin`, `Solution method = Direct`, `Linear solver = LU` | dense LU, refined by GMRES |
| Galerkin, Dirichlet everywhere | `galerkin`, `Linear solver = CG`, `Preconditioner = BlockJacobi`, `PatchSchwarz` (FMA only) | CG on `V` |
| Galerkin, Dirichlet everywhere, Calderón preconditioner | `galerkin`, `Solution method = Direct`, `Linear solver = GMRES`, `Preconditioner = Calderon` (`FEQ` elements) or `CalderonDual` (`FEDGQ` of order 0, `Mapping Type = Q`), Laplace kernel only | GMRES on `V` |
| Galerkin, Neumann or Robin parts | `galerkin`, `Linear solver = CG`; the mixed system takes `Mixed Galerkin preconditioner = calderon` (the default) or `diagonal` | GMRES on the mixed system |
| Screened kernel | `Kernel type = screened`, `Screened Kappa = κ` | as with the Laplace kernel |
| Helmholtz kernel | `Kernel type = helmholtz`, `Helmholtz wavenumber = k`, a complex potential (`Complex components`), `Solution method = Direct` | GMRES on the complex collocation system, or on the mixed Galerkin system |

**Which one is faster.** For a mixed problem with the Laplace kernel, start
from the collocation with the FMM and elements of order 2. The Galerkin
formulation is more accurate on the same mesh and takes longer. Both were run
on meshes with double nodes at the sharp edges, on 8 processes, with elements
of order 2:

| Case | Method | Solve | Flux L2 error |
|---|---|---|---|
| Cube, 6534 nodes | collocation, FMM | 1.5 s | 4.1e-5 |
| | collocation, dense, GMRES | 1.9 s | 4.1e-5 |
| | collocation, dense, MUMPS | 15 s | 4.1e-5 |
| | Galerkin, FMM | 5.4 s | 2.4e-5 |
| | Galerkin, dense | 14.5 s | 2.2e-5 |
| Cube, 25 350 nodes | collocation, FMM | 4.9 s | 7.3e-6 |
| | Galerkin, FMM | 26 s | 6.6e-6 |
| NACA wing, 12 291 nodes | collocation, FMM | 16 s | 7.5e-3 |
| | Galerkin, FMM | 38 s | 4.9e-3 |

- The collocation uses `FMA Truncation Order = 10`: with order 7, which the
  mesh asks for at 6534 nodes, the flux error is a third larger.
  The Galerkin formulation uses on the cube the
  [faster settings](docs/settings.md#the-same-error-in-less-time).
- The error on the cube is that of the unknown flux, relative to its norm; on
  the wing it covers the whole surface, with the exact geometry, and the
  Galerkin one is that of the best approximation. The errors of the potential
  are the same on the cube; on the wing the Galerkin one is 1.6 times smaller
  in the L2 norm and 1.7 times larger at its maximum.
- Where the cells share the nodes of sharp edges, without double nodes, the
  collocation needs `FEDGQGauss` elements. On such a mesh of the cube with 384
  cells the flux error is 30% with `FEQ` (1538 unknowns, 0.6 s) and at most
  4.2e-5 with `FEDGQGauss` (3456 unknowns, 1.4 s). The Galerkin formulation
  with `Mixed Galerkin flux space = edges` gives 1.2e-4 (1538 unknowns, 1.7 s).
- Use the Galerkin formulation where the mesh is given and the flux must be as
  accurate as it allows.
- Elements of order 1 are slower for the same error with both.

- **Multipole method.** `Solution method = FMA` turns it on, in 3D. Its
  parameters are in `BEMFMA<3>/FMA Params`. `Direct` assembles the matrices
  and still solves iteratively, unless `Linear solver` is `LU` (complex
  problems) or `MUMPS` (real problems).
- **Complex problems.** List the real components that pair with the next
  one in `Driver<3>/Complex components`. The Robin coefficients `a; b; g`
  of the imaginary component hold the imaginary parts. In collocation,
  `FMA` with `Preconditioner = BlockLowRank` is the fastest choice from about
  14 000 unknowns on, and takes the least memory; on small meshes
  `Linear solver = LU` needs no setting of the FMM. Set `OPENBLAS_NUM_THREADS=1` with a process on
  every core. A complex problem with `MUMPS` prints a line and is solved with
  GMRES.
- **Older results.** Up to commit `b80393a`, `FMA` with complex Robin
  conditions could return a wrong solution without a message, depending on
  the number of processes. Check such results against `Direct`. Up to
  December 2026 three more cases of the collocation gave wrong solutions:
  `Linear solver = MUMPS` with Robin conditions, `Preconditioner = Calderon`
  with `Direct` (now refused), and `FEDGQ` elements with Dirichlet conditions
  (now refused). In the same period the mixed Galerkin problem with `FMA` and
  adaptive refinement could be wrong on flat faces, from the second or third
  refinement on: check such results against `Direct`, or run them again.
- **Sharp edges.** The flux is discontinuous there. `FEQ` elements need a mesh
  with double nodes on them. Without double nodes, take `FEDGQGauss` elements
  in collocation, `Mixed Galerkin flux space = edges` in the mixed Galerkin
  problem, and `FEDGQ` elements in the Galerkin problem with Dirichlet
  conditions everywhere.
- **Further reading.**
  [docs/complex-robin.md](docs/complex-robin.md) describes components,
  slots and Robin conditions. [docs/settings.md](docs/settings.md) gives
  the recommended settings for CAD geometries with sharp edges: quadrature
  orders, exact geometry, curvature refinement and FMM parameters.

## Testing

- **ctest.** Run `ctest` in the build directory. It runs:
  - unit tests of the integrator, the expansions, the quadrature and the
    CAD maps;
  - thirty-one solver tests (`tests/solver_*.cc`), cases of the regression
    suite on 2 processes. They cover the Dirichlet and the mixed problem
    with the Laplace and the screened kernel, Robin conditions, components
    and slots, the complex problem in both formulations, the collocation
    FMM with the three kernels, the dense LU, the two-level
    preconditioner, the Calderón preconditioners of the Dirichlet
    problem, the block low-rank LU, MUMPS, a free surface, the NACA wing on
    the exact geometry, sharp edges without double nodes, adaptive
    refinement, and the settings that the program refuses. In Debug,
    seventeen of them run on a coarser mesh.

  The CI runs ctest in Debug and Release on every push to `master` and
  `fmm-galerkin`.
- **Regression suite.**
  `python3 RUN_REGRESSION/run_regression.py` runs 45 cases on 8 processes,
  in about five minutes. It compares the load vector and the norm of `V` to
  1e-12, and the errors to 1e-5, with `RUN_REGRESSION/reference.json`.
  - `--update` stores new references.
  - Case names run a subset.

  Run it after every change to the solver. The CI does not run it.

## Code structure

| Class or file | Role |
|---|---|
| `Driver` (`driver.cc`) | Reads the parameters, refines the mesh, loops over the components and the adaptive cycles. |
| `ComputationalDomain` (`computational_domain.cc`) | Mesh, CAD manifolds, refinement strategies, partition. |
| `BoundaryConditions` (`boundary_conditions.cc`) | Data of each component and slot, unknown vectors, errors, output. |
| `BEMProblem` (`bem_problem.cc`) | Spaces, collocation assembly and solve, parameters. |
| — `bem_problem_galerkin.cc` | Galerkin assembly, Dirichlet solve, Calderón dual space, energy norm. |
| — `bem_problem_mixed.cc` | Mixed Galerkin problem, real or complex, with Robin parts; adaptive indicators. |
| — `bem_problem_gradients.cc` | Gradient recoveries. |
| — `bem_problem_simultaneous.cc` | Complex collocation problems solved together, with the block low-rank LU. |
| `GalerkinPanelPairIntegrator` | Integrals of `V`, `K`, `K'`, `W` over a pair of cells: singular, near-singular and regular rules. |
| `LaplaceFMM`, `laplace_expansions.h`, `yukawa_expansions.h`, `helmholtz_expansions.h` | Octree and expansions of the FMM: Laplace, screened and Helmholtz kernels. |
| `CollocationPanels` | Collocation rows over a cell in 3D: regular, singular and quasi-singular rules. |
| `DenseComplexLU` | Dense LU of the complex systems, collocation and mixed Galerkin, with ScaLAPACK. |
| `NearFieldPreconditioner` | Sparse LU of the complex near band, for the collocation FMM. |
| `TwoLevelPreconditioner` | Dense LU of the complex system on the vertices, with the diagonal for the other nodes, for the collocation FMM. |
| `BlockLowRankLU`, `BlockGCR` | Block low-rank LU of the complex system, and the solver for several right-hand sides, for the collocation FMM. |
| `RobinFluxOperator` | Operator added to the flux of the Robin nodes by a program that uses the library. |
| `CollocationFMMOperator` | FMM operator of the collocation, with its near field. |
| `GalerkinFMMOperator`, `GalerkinCalderonFMMOperator` | FMM operators of the Dirichlet and the mixed problem, with their near fields. |
| `MixedCalderonPreconditioner` | Calderón preconditioner of the mixed problem. |
| `inexact_gmres.h` | GMRES with relaxed products. |
| `cad_projectors.cc`, `projected_mapping.cc`, `projected_quadrature.cc` | Exact geometry: projection and parametric maps, quadrature on the CAD surface. |
| `mapping_hanging_constraints.cc` | Hanging-node constraints at the physical points. |
| `SurfacePotentialEvaluator` | Potential and gradient off the surface and on it. |
| `CellwiseFunction` | Data by manifold (slots) for the Galerkin integrals. |
| `BEMFMA` (`bem_fma.cc`) | Parameters of the FMM (section `BEMFMA<3>`). |

Other directories:

| Directory | Contents |
|---|---|
| `tests/` | ctest suite (deal.II style: `.cc` and expected `.output`). |
| `RUN_REGRESSION/` | Regression suite: script, references, base parameter files, frozen meshes and CAD files. |
| `benchmarks/` | Benchmarks of the expansions and of the exact geometry. |
| `tools/` | CAD and mesh preparation. |
| `grids/`, `samples/` | Meshes and upstream sample parameter files. |
| `NACA_FILES/`, `NACA_CAD_FILES/` | NACA 0012 meshes and CAD files. |
| `docs/` | Documentation below. |

## Further documentation

| File | Contents |
|---|---|
| [docs/settings.md](docs/settings.md) | Recommended settings of the mixed Galerkin solver on CAD geometries, the regression cases, the diagnostic environment variables. |
| [docs/complex-robin.md](docs/complex-robin.md) | Components, slots, complex problems and Robin conditions: parameter files and C++ interfaces. |
| [docs/naca_accuracy.md](docs/naca_accuracy.md) | Accuracy and performance studies on the NACA wing that set the defaults. |
| [docs/hull_geometry.md](docs/hull_geometry.md) | Surface integrals on the Wigley and DTMB 5415 hulls with the exact geometry. |

The Doxygen documentation is generated from `docs/Doxyfile`.

## Limitations and open problems

- **Dimension.** The Galerkin formulation is 3D only. The FMM is 3D only.
- **Screened kernel with the FMM.** The screened expansions have no
  gradients and translate each set of sources on its own. A step of the
  mixed problem therefore costs about four times one with the Laplace
  kernel (1.2 s against 0.29 s with 1538 unknowns on 8 processes).
- **Helmholtz kernel.** Its FMM is a low-frequency one: the order must grow
  with k times the size of the boxes. It is slow: every set of sources has
  a far field of its own and the direct interactions are scalar. On the
  plane wave with 1538 unknowns the mixed problem takes 137 s with the FMM
  against 38 s with dense matrices. The Dirichlet problem of the Galerkin
  formulation goes through the mixed solver.
- **Mixed Calderón preconditioner.** On complex problems it acts on each
  part alone and leaves out the Robin coupling between the real and the
  imaginary part. That costs three to four GMRES steps, whatever the mesh.
- **Pure Dirichlet problems on thin closed bodies.** The Calderón
  preconditioner, the default, can stall on these. Use the diagonal one
  there.
- **Dirichlet data on both sides of a thin part.** The default
  `Mixed Galerkin solver reduction`, 1e-9, leaves a larger error of the flux
  near its sharp corners. Set 1e-12
  ([docs/settings.md](docs/settings.md#solver-bemproblem3)).
- **NACA wing tips.** Near the corner of the trailing edge with the tips,
  the error grows with refinement. Higher quadrature orders lower it, but
  do not stop the growth.
- **Several potentials with FMM in the Dirichlet problem.** The FMM is set
  up again for each component. Most of that time is the near field of the
  double layer of the new datum, which each datum needs anyway.
- **Older parameter files.** 59 parameters, most of them of research
  variants already removed, are gone since December 2026, and a file that
  names one stops with a message. `scripts/remove_old_parameters.py` deletes
  them from a file
  ([docs/settings.md](docs/settings.md#parameter-files-of-older-versions)).

## Notice to developers

- **Formatting.** Run `./scripts/indent` from the base directory before
  committing. It formats the tracked `.cc` and `.h` files with
  `clang-format` 16.0.6, which the CI checks.
- **Testing.** After a change to the solver, run `ctest` and the regression
  suite.
- **Tests.** Write new tests in the deal.II style; `tests/solver_tests.h`
  runs a case of the regression suite inside a test.

## Authors, citation and licence

pi-BEM was written by Nicola Giuliani, Andrea Mola and Luca Heltai (SISSA).
The Galerkin formulation, the Galerkin FMM and the exact geometry of this
branch are by Gabriel Cassese.

If you use this software, please cite:

```bibtex
@article{GiulianiMolaHeltai2018,
  doi       = {10.1016/j.advengsoft.2018.03.008},
  year      = {2018},
  publisher = {Elsevier {BV}},
  volume    = {121},
  pages     = {39--58},
  author    = {Nicola Giuliani and Andrea Mola and Luca Heltai},
  title     = {$\uppi$-{BEM}: A flexible parallel implementation for adaptive,
               geometry aware, and high order boundary element methods},
  journal   = {Advances in Engineering Software}
}
```

The licence is in [LICENSE](LICENSE).
