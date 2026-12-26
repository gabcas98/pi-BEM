# Multiple potentials, complex problems and Robin conditions

## Build and run with deal.II 9.8.0

From the repository root, build both configurations in the supplied container:

```sh
docker run --rm -v "$PWD:/workspace" -w /workspace \
  dealii/dealii:v9.8.0-resolute-r1-arm64 bash -lc '
    cmake -S . -B build-docker/9.8.0 -GNinja \
      -DCMAKE_BUILD_TYPE=DebugRelease -DCMAKE_CXX_FLAGS=-Werror &&
    cmake --build build-docker/9.8.0 -j 4 &&
    cd build-docker/9.8.0 && ctest --output-on-failure
  '
```

Executables are `bem_fma_2d` and `bem_fma_3d` in the build directory;
Debug executables have the `.g` suffix. The first positional argument is the
number of threads, not a parameter filename. Each program reads
`parameters_bem_2.prm` or `parameters_bem_3.prm` in its working directory and
writes `used_parameters_bem_2.prm` or `used_parameters_bem_3.prm`.

The sphere examples use paths relative to `samples/`. Keep each run's output
separate, and copy both the parameter file and its grid directory:

```sh
mkdir -p build-docker/9.8.0/example-complex
cp -R samples/grids build-docker/9.8.0/example-complex/
cp samples/ref_params_sphere_complex_DR_direct.prm \
  build-docker/9.8.0/example-complex/parameters_bem_3.prm
docker run --rm -v "$PWD:/workspace" \
  -w /workspace/build-docker/9.8.0/example-complex \
  dealii/dealii:v9.8.0-resolute-r1-arm64 bash -lc '
    mpirun -np 2 ../bem_fma_3d 2
  '
```

The default container user can run MPI. If running as root, also pass
`-e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` to Docker.
The samples cover real/complex potentials, DN (Dirichlet/Neumann), DR
(Dirichlet/Robin), NR (Neumann/Robin), and `direct`/`fma` methods.
`Direct` assembles integral matrices and uses an iterative solver; it does not
mean a dense direct factorization, which is `Linear solver = LU` (see below).
FMA is supported in 3D only.

The results of this fork on the samples differ from those of upstream pi-BEM
in two ways. Real problems with `Direct` assemble the cells near a
collocation point with the quasi-singular rules (`Quasi singular distance
ratio = 2.0`), which changes alpha by 2e-6; with `Quasi singular distance
ratio = 0` the assembly is that of upstream. And the type of a degree of
freedom shared by cells of two types no longer depends on the partition:
upstream classified the dofs of a process only from the cells it owns, so
that on 4 and 8 processes the same problem had different unknowns at the
edges between the parts. A shared dof is now a Dirichlet dof if one of its
cells is Dirichlet, else a Neumann dof if one is Neumann, else a Robin dof.

Two errors of upstream are corrected. With `FMA`, the Robin datum `g/b` of a
real problem entered only the near field of the right-hand side: on the
sphere with `phi + dphi_dn = 2(x+y+z)` the potential was wrong by 0.18
(0.0008 after the correction, as with `Direct`). In 2D the Robin functions
had two entries instead of three.

The projected nodal normals are not normalised, as in upstream: the Neumann
datum is then consistent with the discrete surface. On the DN sample the
potential converges at order 3 with them and at order 2 with normalised
normals (Direct, three refinements: 3.0e-5 against 5.2e-4). The normals of
`Nodal normals = interpolation`, sums over the cells at a node, are
normalised.

## Hosted CI environment

Local validation uses `dealii/dealii:v9.8.0-resolute-r1-arm64`, built from
the frozen recipes in [docker-files PR 90](https://github.com/dealii/docker-files/pull/90).
Until that image is published, hosted CI builds `docker/Dockerfile.ci` with the
exact deal.II 9.8.0 backports package on Ubuntu 26.04. This supports hosted AMD64
runners without depending on a tag that currently exists only locally.
The CI environment uses mold to link the large Debug libraries efficiently.
The formatting job retains clang-format 16.0.6 from its existing image.

To reproduce the hosted environment locally, build it and substitute
`pi-bem-ci:9.8.0` for the image in the commands above:

```sh
docker build -f docker/Dockerfile.ci -t pi-bem-ci:9.8.0 .
```

The deal.II 9.8 update replaces the removed three-argument Trilinos vector
`reinit(source,false,true)` with assignment into the already initialized
ghost layout. The assignment imports both locally owned and ghost values;
it must participate collectively on the vector communicator.

## Components and boundary-function slots

`Potential components` counts real-valued storage components. Each complex
potential uses consecutive components: its real part at `i`, imaginary part at
`i+1`. `Complex components` lists the real indices, with no overlapping pairs:

```text
subsection Driver<3>
  set Potential components = 3
  set Complex components = 0
  set Set Global Refinement = true
end
```

This solves one complex potential in components 0 and 1, followed by a real
potential in component 2. Parameter declarations provide up to 14 storage
components. Every component has two boundary-function slots, numbered 0 and 1.

Under `BoundaryConditions<dim>`, old function subsection names must be replaced
by `Potential <component> <slot> <dim>d`, `Wind function <component> <slot> <dim>d`
and `Robin coefficients <component> <slot> <dim>d`. Potential expressions are
scalar; wind expressions have `dim` entries and supply the normal derivative
through their dot product with the outward normal. Functions used by the solve
are evaluated at time zero. Output uses the configured stem for component 0
and appends `_i` for later components.

The earlier names `Potential <dim>d` and `Wind function <dim>d` are still
read: when a file sets them, they take the place of slot 0 of component 0.
The Galerkin formulation takes on every cell the functions of the slot of
its manifold (`CellwiseFunction`, `include/cellwise_function.h`): the
Dirichlet datum and the Neumann datum of the mixed problem, the load vector
of the Dirichlet problem, dense or with the multipole method, and the errors
of the mixed solver. A point is evaluated with the function of the cell it
lies on, also in the regularised integrals, where the datum at the test point
follows the test cell; a node of the Dirichlet part takes the function of
its Dirichlet cells. With two slots that are each exact on their own
manifold and wrong by 7 on the other, the sphere of the samples gives the
numbers of a single function to the last digit (mixed and Dirichlet
problems, continuous and discontinuous elements, dense and multipole).

A node takes its datum from the slot of a cell of its kind: a Dirichlet
node from a Dirichlet cell, a Neumann node from a Neumann cell, a Robin node
from a Robin cell (`BoundaryConditions::dof_slots()`). Before, it was the
slot of the last of its cells, of whatever kind.

`compute_errors()` gives either the errors against the exact solution or the
errors of the boundary conditions by material of upstream pi-BEM
(`compute_errors_by_material()`), as `BoundaryConditions<dim>/Errors` says:

- `exact solution`: the potential and the wind function are taken as the
  solution on the whole surface, on every cell those of its slot and at
  every node those of the slot above. A complex problem compares each
  component with its own functions, and Robin parts are measured like the
  rest of the surface.
- `boundary conditions`: on each material the residual of its condition,
  which needs only the boundary data (on Dirichlet parts it is zero by
  construction; the Robin residual is the informative number).
- `auto` (default): the exact solution for a real component without a Robin
  part, with any slots, and the boundary conditions otherwise.

The Galerkin multipole method of the Dirichlet problem needs `Mapping Type =
Q`: it evaluates the geometry of the near field directly. The mixed problem
also runs with `Mapping Type = FE`.

With several real components the Galerkin formulation sets the operators up
for the first and reuses them for the others on the same mesh: V, K and W of
the mixed problem (dense or through the multipole method), the single layer
of the Dirichlet problem with dense matrices, whose load vector each
component assembles alone. The operators are freed after the last
component, and by `BEMProblem::reinit()` on a new mesh. The Galerkin
multipole method of the Dirichlet problem is set up again for every
component, since its near field integrates the operator and the datum
together. On the sample sphere with x+y+z and x^2-y^2, each component gives
the numbers of a run of its own (the load vector of the Dirichlet problem to
rounding: it is assembled alone instead of with the single layer), and the
second mixed solve takes 0.2 s instead of 8 s with dense matrices.

The mixed Galerkin problem takes Robin parts too. On their cells the
potential is unknown, as on the Neumann part, and the flux is
`g/b - (a/b) u` with `a/b` and `g/b` at the nodes: the flux `-(a/b) u` of
the unknowns joins that of the Dirichlet part in `V` and `K^T`, and its
identity term `1/2 M` goes to the potential rows. A node of Neumann and Robin
cells is a Neumann node. With Dirichlet on manifold 1 and
`u + du/dn = 2(x+y+z)` on manifold 2 of the sample sphere, p = 1, the
potential converges at order 2 (1.8e-3, 4.6e-4, 1.2e-4 at one to three
refinements; dense matrices and FMM agree to 1e-3 of the error), and the
flux on the Robin part at order 1 as that of the Dirichlet part. A nearly
Dirichlet condition (`a/b = 100`) and Robin conditions on the whole surface
(no Dirichlet part) converge in 82 and 21 GMRES steps. The mixed solver
prints the flux error of the Robin part beside the other two.

Complex problems run in the Galerkin formulation too, with the functions of
the slots of both components. The mixed problem solves the real and the
imaginary part in one GMRES on vectors of both parts, the real one first:
`V`, `K` and `W` act on each part, and the parts are coupled only on the
Robin part, where the flux `g/b - (a/b) u` takes the complex product of
`a/b` (`robin_matrix_diagonal` and `robin_matrix_diagonal_imag`) and `u`.
The diagonal preconditioner divides at each node by the complex diagonal
`w + 1/2 (a/b) m`; the Calderon preconditioner acts on each part alone.
Errors and indicators are printed for each part (`, real part:` and
`, imaginary part:`), and the indicators of adaptive refinement add the two.
With Dirichlet conditions on the whole surface the parts are not coupled:
they are solved as two real problems, the imaginary one with the single
layer of the real one (with the multipole method the Dirichlet problem is
set up again, as for another component). On the sample sphere with
`phi = (x+y+z+2) + i (x^2-y^2)` and `a/b = 1 + 0.5 i` on the Robin part
(`RUN_REGRESSION/base/sphere_complex_galerkin.prm`), p = 1, both parts of the
potential converge at order 2 (real 5.9e-4, 1.5e-4, 3.8e-5; imaginary
1.0e-2, 2.6e-3, 6.4e-4 at one to three refinements) and the fluxes at order
1. The upstream sample (`sphere_complex_robin.prm`,
`a/b = (1+i)/(2(x+y+z+2))`) behaves the same, with dense matrices and FMM
agreeing to 2e-3 of the error. With a real `a/b` the complex solve gives the
numbers of two real components to the last printed digit, and with Dirichlet
conditions everywhere to 16 digits. The coupling costs about 30% more GMRES
steps with the diagonal preconditioner (76, 108, 150 against 60, 86, 116 for
the real problem); the Calderon preconditioner takes 26 steps instead of 108
at two refinements, and with the FMM and relaxed products 10 s instead of
57 s. Although it leaves the coupling out, the Calderon preconditioner needs
only three to four steps more than for the same problem with a real `a/b`
(29, 31, 34 against 25, 28, 30 at one to three refinements, with the FMM),
whatever the mesh.

## The Helmholtz kernel

`Kernel type = helmholtz` takes the outgoing fundamental solution of
`Delta u + k^2 u = 0`, `G = exp(i k r) / (4 pi r)`, with
`k = Helmholtz wavenumber`, in the collocation formulation and in the mixed
Galerkin problem, with dense matrices or the multipole method, in 3D. Its potential is complex, so
its real component must be listed in `Driver<3>/Complex components`; a real
component stops with a message. The kernel is the screened one with
`kappa = -i k`. Its real part `cos(k r) / (4 pi r)` is singular as the
Laplace kernel and goes through the same singular and quasi-singular rules,
into `neumann_matrix` and `dirichlet_matrix`. Its imaginary part
`sin(k r) / (4 pi r)` is analytic, and the regular rule integrates it on
every cell, into `neumann_matrix_imag` and `dirichlet_matrix_imag`. The
complex products couple the two parts: `(N_r + i N_i) phi - (D_r + i D_i)
dphi_dn`. The jump coefficient is, as for the screened kernel, minus the row
sums of the double layer of the Laplace kernel, integrated with the same
rules (`laplace_alpha`): the row sums of the double layer of the kernel
itself give the jump of the Laplace kernel only, and the geometric
coefficient leaves the error of the rules on a constant, which the equation
of the first kind on the Dirichlet part amplifies as the mesh is refined (at
`p = 2` the flux error grew to 17 times its best approximation with 24578
unknowns for the screened kernel, `kappa = 2`, and to 40 times for the real
part of the Helmholtz kernel, `k = 2`). The multipole method sums the same
rows from its near corrections and one evaluation of the Laplace kernel
(`CollocationFMMOperator::laplace_neumann_row_sums()`). The preconditioner
is that of the real part, on each block.

`RUN_REGRESSION/base/sphere_helmholtz_robin.prm` solves the plane wave
`u = exp(i k d.x)`, `d = (1,1,1)/sqrt(3)`, `k = 2`, inside the sample
sphere, with Dirichlet conditions on manifold 1 and the impedance condition
`du/dn - i k u = g` on manifold 2 (`a = -i k`, `b = 1`), which leaves no
interior resonance. With p = 1 the potential converges at order 2 and the
flux at order 1, in both parts:

| Mesh | Dofs | Potential, nodes, L_inf (real / imaginary) | Flux, relative L_2 (real / imaginary) | GMRES steps |
|---|---|---|---|---|
| 0 cycles | 98 | 0.027 / 0.021 | 0.113 / 0.324 | 40 |
| 1 cycle | 386 | 0.0080 / 0.0069 | 0.055 / 0.158 | 44 |
| 2 cycles | 1538 | 0.0022 / 0.0019 | 0.027 / 0.078 | 51 |

The imaginary flux `k cos(k d.x) (d.n)` has the smaller norm, hence the
larger relative error.

In the Galerkin formulation `GalerkinPanelPairIntegrator::set_helmholtz()`
takes the real or the imaginary part. The integrator writes every kernel as
the Laplace kernel times radial factors: the single layer `f(r) / (4 pi r)`,
the normal derivatives those of the Laplace kernel times
`E(r) = f(r) - r f'(r)`, and the weak hypersingular operator the term
`c (n_x . n_y) psi(x) phi(y) G`. The screened kernel has `f = exp(-kappa r)`
and `c = kappa^2`; the parts of the Helmholtz kernel have `f = cos(k r)` and
`f = sin(k r)`, with `c = -k^2`. The singular rules are those of the Laplace
kernel; the imaginary part is analytic. Its double layer has no jump, so the
regularised right-hand sides, which subtract the solid-angle identity, stop
on it. The mixed problem assembles V, K and W of both parts, six dense
matrices, and the operator and the right-hand side couple the parts through
the imaginary ones: the rows of the real part take `-A_i x_imag`, those of
the imaginary part `+A_i x_real`. A Dirichlet problem also goes through the
mixed solver, since the parts are coupled. The diagonal preconditioner
divides by the complex diagonal, the Calderon preconditioner takes the real
parts on each part. The sign of K is that of the orientation of the normals,
`(1/3) int x.n > 0` out of the enclosed volume, since the identity
`(1/2 M + K) 1 = 0` that the other kernels use holds only nearly for the real
part (0.70 against 1.30 for the opposite sign at k = 2).

`tests/galerkin_helmholtz_sphere_eigenvalues.cc` checks V, K and W on the
unit sphere, k = 2, against their eigenvalues on the spherical harmonics:
those of the screened kernel at `kappa = -i k`, with `i_n` and `k_n` of
complex argument. The Rayleigh quotients of the interpolants of degree 1 and
2 (p = 2) agree to 2e-3, for example V on degree 1, `0.305311 + 0.379134 i`
against `0.305311 + 0.379142 i`. On the plane wave above, p = 1:

| Mesh | Flux, relative L_2 (real / imaginary) | Potential, relative L_2 (real / imaginary) | GMRES, diagonal | GMRES, Calderon |
|---|---|---|---|---|
| 0 cycles | 0.110 / 0.310 | 0.031 / 0.023 | 69 | 36 |
| 1 cycle | 0.054 / 0.156 | 0.0081 / 0.0058 | 101 | 41 |
| 2 cycles | 0.027 / 0.078 | 0.0021 / 0.0014 | 133 | 45 |

With Dirichlet conditions everywhere the flux equals the best approximation
in the space to four digits (real 0.054134 against 0.054134, imaginary
0.156899 against 0.156898, one cycle).

### The multipole method of the Helmholtz kernel

`LaplaceFMM::AdditionalData::wavenumber` switches LaplaceFMM to the kernel
`exp(i k r) / r` with complex charges and dipoles
(`LaplaceFMM::evaluate_complex_sets()`); `include/helmholtz_expansions.h`
holds its expansions. The kernel is the screened one at `kappa = -i k`, and
the addition theorem, the translations and their derivation hold unchanged
by analytic continuation, with the radial functions
`i_n(-i x) = i^{-n} j_n(x)` and `k_n(-i x) = -i^n h_n(x)`. The coefficients
are complex in the same real harmonics. The rotations of the translations
are real and act on the real and imaginary parts as two lanes; only the
translation along z is complex
(`YukawaExpansions::Operators::translate_complex()`). The normalizations
of the screened kernel, the radial functions at the radius of the box,
would vanish at the zeros of `j_n`: they are real and positive, `|h_n(k rho)|`
for the outgoing basis and `1 / (k rho |h_n(k rho)|)` for the local one,
of the size of the functions. A dipole is the derivative of the coefficient
of a unit charge, by a complex step on the real function `j_n(k r) Y_a`,
along the real and the imaginary part of its moment. `j_n` comes from
Miller's recurrence, normalized by `j_0` or `j_1`, whichever is larger: one
of them is not zero. It is a low-frequency method: the order must grow with
k times the size of the boxes that interact through expansions. On two
spheres of radius 1 (`tests/helmholtz_fmm.cc`, 4000 points, theta 0.5) the
relative error is 2e-7 to 9e-7 at order 8 and 1e-10 to 4e-10 at order 14,
for k = 1 and 3.

The collocation takes the combined sets of the real and imaginary part
(`CollocationFMMOperator::vmult_complex()`). Its near corrections are those
of the real part of the kernel: the dense assembly integrates the imaginary
part with the regular rule on every cell, as the point sums do. On the plane
wave, two cycles, order 10 gives the potential at the nodes to five digits
(0.00188609 against 0.00188614) and order 14 to the last digit; 48 GMRES
steps against 51.

The mixed Galerkin problem takes a second integrator, of the imaginary part,
for the near field of `GalerkinCalderonFMMOperator`, which then holds the
corrections of both parts. `vmult_rows_complex()` applies the complex
operators: the sets of the screened kernel, seven of charges and four of
dipoles, with complex sources, and `-k^2` for the term of W. The products of
the preconditioner, and `vmult()`, are the real parts, the real part of the
complex product of a real vector. On the plane wave order 8 gives the
errors of the dense matrices to five or six digits and order 12 to the last
one, in the same GMRES steps (41 at one cycle, 45 at two). The cost is that
of a first version: 36 s against 3.4 s with dense matrices at one cycle,
137 s against 38 s at two (8 processes), half of it in the preconditioner;
with the coarse expansions of `docs/settings.md` for the preconditioner
(order 2, opening 0.95, 32 points per leaf) 105 s and 55 steps. Each set of
sources has a far field of its own, and the direct interactions are scalar
complex arithmetic with a sine and a cosine each.

## Robin conditions and geometry IDs

The 3D Robin function has three entries `a; b; g`, expressing
`a*phi + b*dphi_dn = g`. The solver stores `a/b` and `g/b`, so `b` must be
nonzero at every Robin node. For complex problems, the active component
contains the real parts of all three coefficients and the following component
contains their imaginary parts; the division is complex division.

For example, the condition `(2+3i)*phi + dphi_dn = 4+5i` in slot 0 is:

```text
subsection BoundaryConditions<3>
  subsection Robin coefficients 0 0 3d
    set Function expression = 2; 1; 4
  end
  subsection Robin coefficients 1 0 3d
    set Function expression = 3; 0; 5
  end
end
```

Boundary-type lists select mesh **manifold IDs**. Their names retain the word
"boundary" for compatibility. The three lists must be disjoint, except for
110, the id with which parameter files pad the lists and which no cell has.
The Robin list is empty by default. The slot map is a flat comma-separated
list of `manifold, slot` pairs:

```text
subsection ComputationalDomain<3>
  subsection Boundary Conditions ID Numbers
    set Dirichlet boundary ids = 1
    set Neumann boundary ids =
    set Robin boundary ids = 2
    set Manifold to boundary slot map = 1,0, 2,1
  end
end
```

This uses slot 0 on manifold 1 and slot 1 on manifold 2, for every component.
Supply the corresponding potential/wind/Robin functions for each selected slot.
The Robin function has the three entries `a; b; g` in 2D as well
(`RUN_REGRESSION/base/circle_robin_2d.prm`).

## C++ API migration

All distributed operations must be invoked by every rank in the object's
communicator, with compatible vector ownership. The geometric dimension is
`dim`, and the boundary mesh dimension is `dim-1`.

| Interface | Contract and migration |
| --- | --- |
| `Driver(n_components)`, `BEMProblem(domain,comm,n_components)`, `BoundaryConditions(domain,bem,comm,n_components)` | Counts refer to real storage components; defaults preserve a single real potential. Keep referenced objects alive. |
| `n_phi_components()`, `set_n_phi_components(n)` | Query or grow component storage; shrinking is unsupported. Grow before initialization/parameter parsing. |
| `get_current_phi_component()`, `set_current_phi_component(i)` | Select a zero-based storage component. Selecting through `BoundaryConditions` also selects the bound BEM component. A complex solve requires `i+1<n`. |
| `get_phi([i])`, `get_dphi_dn([i])` | Mutable vector references for the current or explicit component replace direct access to single solution fields. Storage growth can invalidate references. |
| `get_wind(i,slot)`, `get_potential(i,slot)`, `get_robin_coeffs(i,slot)` | Parsed-function access requires initialized parameters, valid component and slot. Const public overloads expose the functions; mutable overloads are protected. |
| `get_phi_components([indices])` | Returns an owned block-vector copy collectively. Explicit indices retain their component block numbers; the no-argument overload selects all. |
| `solve_problem(reset_matrix)`, `solve_complex_problem(reset_matrix)` | Prepare data and solve current component/pair. Default `true` assembles the integral operators. Use `false` only while geometry, mapping, quadrature and discretization remain unchanged. |
| `BEMProblem::solve(...)` | Real overload takes `phi, dphi_dn, rhs, dirichlet_function, dirichlet_gradient, reset_matrix`; complex overload takes `phi, phi_imag, dphi_dn, dphi_dn_imag, rhs, rhs_imag, dirichlet_functions, dirichlet_gradients, reset_matrix`, the functions of the real and of the imaginary part (needed by the Galerkin formulation). Boundary vectors and Robin data must already be prepared. |
| `prepare_robin_datastructs(...)` | Real overload fills diagonal/RHS; complex overload fills real and imaginary diagonal/RHS from consecutive component functions. |
| `vmult(...)`, `compute_rhs(...)`, `solve_system(...)` | Additional overloads operate on separate real/imaginary vectors. They require previously initialized operators and current boundary data. |
| `assemble_system()` | The direct collocation assembly of real and complex problems, with the rules of the fork (singular `QSplit` of `QDuffy`, quasi-singular rules, adaptive orders, Laplace or screened kernel); the rows of each process are integrated in parallel with `MultithreadInfo::n_threads()` threads, in 3D through `CollocationPanels` (see below). It replaces upstream's `assemble_system_tbb()` and `assemble_system_singlethread()`, which the complex solve used with the rules of upstream. |
| `assemble_preconditioner_complex()`, `get_preconditioner(complex)` | Set up and select configured ILU/AMG storage. Selection returns a reference owned by the BEM problem. |
| `get_vector_gradients_solution([i])`, `get_vector_surface_gradients_solution([i])` | Mutable component-aware gradient access replaces the old single gradient fields. |
| `get_system_matrix()`, `get_system_matrix_complex()` | Collective dense diagnostic copies, size N or 2N, ordered real then imaginary. Require direct matrices, use quadratic memory per rank and omit constrained-row replacement. |
| `compute_errors(complex,current_is_real)` | Replace the old no-argument call: `(false,true)` for real, `(true,true)` for the real part of a pair, `(true,false)` for its imaginary part. |
| `output_results(stem)` | Writes the selected component after errors/gradients have been computed. |

For an initialized boundary object `bc`, component selection is explicit:

```cpp
bc.set_current_phi_component(0);
bc.solve_complex_problem(true);
bc.compute_errors(true, true);
bc.output_results("potential_real");
bc.set_current_phi_component(1);
bc.compute_errors(true, false);
bc.output_results("potential_imag");
```

The old `bem_problem_access.h` adapter and `time_integrator.h` are removed.
Use the component-aware public accessors; no time-integration replacement is
provided. `ComputationalDomain` now exposes `load_cad_objects()` (returns the
largest CAD tolerance), `refine_and_resize_by_aspect_ratio()`,
`refine_and_resize_by_cad_projections(max_tol)` and
`refine_and_resize_wrapup()` (partition and mesh output). Normal applications
should call `refine_and_resize(level)`, which runs these stages in order.
The option for attaching flat manifolds to IDs without CAD data preserves
import of grids whose flags also distinguish boundary conditions.

## Complex operators and the FMM

`ConstrainedComplexOperator<VEC,MATRIX>` accepts one flat vector ordered
`[real,imaginary]`. `BlockConstrainedComplexOperator<VEC,MATRIX>` accepts a
two-block vector in the same order. Their constructors take a matrix, real and
imaginary constraints, a constraint-relevant IndexSet and a communicator.
Both constraint objects must describe the same constrained rows with unshifted
indices. The matrix provides `this_cpu_set` and a four-vector `vmult`.
`distribute_rhs()` installs the corresponding inhomogeneities.
`BlockPreconditioner<P>` applies a referenced preconditioner independently to
each block through `vmult`/`Tvmult`. Referenced matrices, constraints and
preconditioners must outlive these adapters. The flat operator keeps mutable
scratch vectors and must not be used concurrently from multiple threads.

With `Solution method = FMA`, `CollocationFMMOperator` applies the
double-layer and single-layer matrices; `BEMProblem::vmult()` calls it once
for the real part and once for the imaginary part. The preconditioner of a real
problem is the ILU (or AMG) of the system on the near band of the operator, the
Robin columns included. That of a complex problem is the sparse LU (KLU) of the
complex near band on every process, with the complex Robin coefficients and the
constraints (`NearFieldPreconditioner`), kept for all the components with the
same ones; `Preconditioner = AMG` still takes the real band for both blocks.
GMRES is preconditioned from the right, so that `Solver / Tolerance` is that of
the residual of the system, and the log prints the relative one after the solve.

The complex problems took the ILU of the real band as well, without the
imaginary part of the Robin coefficients. With the conditions of a free surface
its factors can amplify a vector by 1e9 and more, and GMRES, then preconditioned
from the left, could stop far from the solution with no message, depending on
the number of processes: the added mass of a hemisphere at Ka = 1, 0.57, came
out as -0.009 on one process and 0.24 on 3, and right on 4 after 800 steps.
The results of complex problems with `FMA` and Robin conditions obtained
before are to be checked against `Direct`.

The multipole method leaves an error of about 1e-5 in the coefficients of a
floating body, so that a tolerance of 1e-6 of the right-hand side is enough. The
steps hardly grow with the mesh (up to 94 for 2974 unknowns and 99 for 6550, on
8 processes at Ka = 1); at a high wavenumber on a coarse mesh they do with the
number of processes (up to 125 on 1 and 425 on 3 at Ka = 15), and
`Linear solver = LU` is the better choice there.

The near corrections and the near band are sparse rows of the operator itself,
not Trilinos matrices: 20 bytes for every entry. The band is two to three times
larger than the corrections and is kept only for the preconditioners built on
it, not for `TwoLevel` or `BlockLowRank`. The log prints the memory of both on
the line of the collocation FMM.

The FMA of upstream (`BEMFMA` with its `_tbb` and
`_omp` backends, `MultipoleExpansion`, `LocalExpansion`) has been removed;
`BEMFMA` now only holds the parameters.

### Two-level preconditioner

```text
subsection BEMProblem<3>
  set Solution method           = FMA
  set Preconditioner            = TwoLevel
  set Two-level Robin threshold = 2
  set Dense LU precision        = single   # or double
end
```

`TwoLevelPreconditioner` is for complex problems with elements of degree 2 and
more. The system on the nodes at the vertices of the cells, with the other
nodes interpolated from them, is a dense matrix that `DenseComplexLU`
factorizes; the difference between the residual and its interpolation takes the
inverse of the diagonal. The vertices are a quarter of the nodes at degree 2
and a ninth at degree 3. These nodes are coarse as well:

- all those of the cells where `|a/b|`, from the Robin coefficients, times the
  diameter of the cell exceeds `Two-level Robin threshold`. On a free surface
  in deep water `|a/b|` is the wavenumber, so that these are the cells not much
  smaller than the wave. A lower threshold takes fewer steps and more memory;
  4 instead of 2 keeps the coarse matrix small on large meshes;
- the constrained nodes and those in their constraints;
- those of the cells with both Dirichlet and other nodes.

The log prints the number of coarse unknowns, the memory and the time of the
factors, which are kept for the components with the same coefficients and
constraints. The solver is the flexible GMRES, as with the dense LU.

The steps do not depend on the number of processes, as those with the near band
do, whose blocks are those of the processes. On the radiation and diffraction
problems of a floating ship at degree 3, 15 421 unknowns, 7 complex potentials
on 10 processes, with a tolerance of 1e-5:

| Solver | Steps | Time | Peak memory |
|---|---|---|---|
| `Linear solver = LU` | 1–3 | 63 s | 10.4 GB |
| `FMA`, `Preconditioner = TwoLevel` | 21–34 | 64 s | 4.0 GB |
| `FMA`, default preconditioner | 184–208 | 363 s | 8.4 GB |

The added mass and the damping of the two-level run are those of the LU up to
0.003%. On the same problems of a hemisphere, 23 518 unknowns, the LU takes
131 s and about 23 GB, the two-level preconditioner 44 s and 2.9 GB.

At degree 1 every node is at a vertex and the coarse matrix is that of the
whole system: `Linear solver = LU` is simpler. The preconditioner stops with a
message on real problems, without ScaLAPACK, with elements that have no nodes
at the vertices, and with Neumann conditions on the whole surface, where the
matrix is singular.

### Block low-rank LU and block GCR

```text
subsection BEMProblem<3>
  set Solution method                 = FMA
  set Preconditioner                  = BlockLowRank
  set Block low-rank tolerance        = 1e-3
  set Block low-rank size             = 0      # automatic
  set Block solver relative tolerance = 1e-8
end
```

`BlockLowRankLU` factorizes an approximation of the whole complex system, with
the Robin coefficients, the constraints and the terms of a `RobinFluxOperator`,
such as those of a free surface with forward speed. The unknowns are grouped in
clusters of points; the blocks between two clusters are products of low rank,
with an error of `Block low-rank tolerance` over the size of the rows, and so
are those of the factors, in single precision. The matrix is never stored: its
rows come 32 at a time, with a reduced quadrature rule on the cells farther than
three diameters. The preconditioner makes no assumption on the equations. A
residual loses one or two digits at each step: the cases below take 4 to 10
steps, which do not grow with the size of the problem or with the processes.

`BlockGCR` solves several right-hand sides at once: each residual is minimized
over the directions of all systems, and a product of the multipole method with
16 real vectors costs about four times one with a single vector. The program
collects the problems with the same matrix between two calls:

```cpp
bem_problem.begin_simultaneous_solutions();
for (...)
  bem_problem.solve(phi, phi_imag, dphi_dn, dphi_dn_imag, rhs, rhs_imag, ...);
bem_problem.solve_simultaneously();
bem_problem.get_simultaneous_solution(k, phi, phi_imag, dphi_dn, dphi_dn_imag);
```

With the other solvers each `solve()` still solves its own system, so that the
same program works with all of them. A single `solve()` takes the same path with
one system. A system is solved when its residual is below the larger one of
`Solver / Tolerance` and of `Block solver relative tolerance` times its
right-hand side; when ten steps take less than a digit away the solver stops
with a message.

On the seven potentials of a ship with forward speed (a DTMB 5415 model, order
3 except in the first case; 10 processes, whole program, mesh and steady flow
included; Intel Core Ultra X7 358H, 16 cores):

| Unknowns | Dense LU | Peak memory | `BlockLowRank` | Peak memory | Steps |
|---|---|---|---|---|---|
| 14 001 (order 2) | 66 s | 9.0 GB | 13 s | 3.2 GB | 6 |
| 14 802 | 72 s | 9.7 GB | 22 s | 3.5 GB | 7 |
| 18 028 | 117 s | 13.1 GB | 30 s | 4.5 GB | 5 |
| 21 790 | | | 35 s | 5.0 GB | 5 |
| 26 218 | | | 41 s | 5.8 GB | 6 |
| 40 240 | | | 67 s | 8.8 GB | 6 |
| 76 402 | | | 194 s | 18.2 GB | 6 |

Without speed there is no steady flow to find and the gain is smaller: 17 s and
3.6 GB against 35 s and 8.9 GB with 13 779 unknowns (4 steps), 29 s and 4.3 GB
against 82 s and 12.7 GB with 17 984 (10 steps).

The added mass and the damping are those of the LU up to 0.01%, the forces up to
0.07%. The rows of the matrix take a time that grows with the square of the
unknowns, 68 of the 194 s of the last case; the rest grows as their power 1.4.

As the other complex preconditioners, it stops with a message on real problems
and with Neumann conditions on the whole surface.

### Dense LU factorization of the complex system

```text
subsection BEMProblem<3>
  set Solution method    = Direct
  set Linear solver      = LU
  set Dense LU precision = single   # or double
end
```

The preconditioner of the blocks is a real band and leaves out the imaginary
part of the Robin coefficients: on the radiation problems of a floating body,
with its complex Robin conditions, GMRES takes hundreds of steps for every
component. `LU` factorizes the whole complex collocation matrix, Robin
coefficients, constraints and Helmholtz kernel included, with ScaLAPACK
(`DenseComplexLU`), and flexible GMRES with the factors as its preconditioner
takes one to three steps, on the residual in double precision: `Solver /
Tolerance` is then that of the residual itself. The default single precision
gives the same solution in half the memory and time; `double` is for
matrices so ill conditioned that the steps grow.

The factors serve all the components with the same types of nodes, Robin
coefficients and constraints; otherwise the matrix is factorized again, from
the integral matrices of the first component. A hemisphere on the free
surface, wavenumber times radius Ka, seven complex components, 4 processes
with one thread each for the BLAS (time of the solver, assembly excluded):

| Ka | unknowns | GMRES steps | GMRES  | LU steps | LU, single |
| -- | -------- | ----------- | ------ | -------- | ---------- |
| 1  | 2974     | 219-317     | 21.6 s | 1-2      | 0.8 s      |
| 15 | 2686     | 746-890     | 59.5 s | 1-2      | 0.7 s      |

The factors take 8 n^2 bytes in single precision and 16 n^2 in double, over all
processes, besides the integral matrices: 0.8 GB and 1.6 GB for 10^4 unknowns,
9.8 GB and 19.6 GB for 35000. The time grows with n^3. A process grid close to
a square is the fastest; with a prime number of processes some may stay idle.
Set `OPENBLAS_NUM_THREADS=1`, or the variable of the BLAS in use, when there
is a process on every core.

deal.II must be configured with ScaLAPACK. Real problems, `FMA` and, in
collocation, Neumann conditions on the whole surface stop with a message.
`Linear solver = MUMPS` is for the real problems: a complex one prints a line
and is solved with GMRES.

The mixed Galerkin system takes the same option (`Boundary integral
formulation = galerkin`): the complex matrix of the unknowns, the flux on the
Dirichlet part and the potential elsewhere, with the flux of the Robin part
eliminated, comes from the rows of `V`, `K`, `W` and of the transpose of `K`
(`BEMProblem::factorize_mixed_system()`). Flexible GMRES reduces the residual
scaled by the diagonal to `Mixed Galerkin solver reduction`, 1e-12 by default,
or to the level where rounding stops it, which the solver prints, mostly in
three or four steps. It needs no Calderon preconditioner. A floating
hemisphere with Ka = 1 in a cylindrical domain, seven complex components,
quadratic elements, 2598 unknowns, 10 processes: 800 to 1450 steps and 120 s
with the diagonal preconditioner, 3 or 4 steps and less than 1 s with `LU`,
factorization (0.16 s) included, for the same added mass and damping to the
printed digits.

### Assembly of the collocation matrices

In 3D the collocation rows, of the dense matrices and of the near field of the
multipole method, are integrated by `CollocationPanels`: the polynomial map of
every cell and the tensor Lagrange basis of the element, evaluated in groups
of points by loops that vectorize, in place of a new `FEValues` for every pair
of a support point and a cell and at every order of the adaptive quadrature.
The rules, the orders and their stopping criteria are the same, and so are the
matrices up to rounding. The regular rules are evaluated once per cell, 64
cells at a time, and the threads work on a row each; the memory does not grow.
The hemispheres above with 8 processes:

| unknowns | element | cells near a point | `FEValues` | `CollocationPanels` |
| -------- | ------- | ------------------ | ---------- | ------------------- |
| 2974     | Q2      | quasi-singular     | 10.5 s     | 0.27 s              |
| 6550     | Q3      | regular            | 31.5 s     | 0.32 s              |
| 9790     | Q3      | regular            | 164.7 s    | 1.5 s               |

`CollocationPanels` compares its map with that of the library on every cell.
Where the map is not a polynomial (the exact geometry without its
interpolation), and in 2D, the assembly goes through `FEValues` as before; in
3D a line of the log says so.

`FEPointEvaluation`, on the same singular rules, gives the same integrals and
takes from 2.5 to 6 times as long with `MappingQ`; with the `MappingFEField`
of the mapping type `FE` it goes through `FEValues` and takes 60 to 100 times
as long. `MatrixFree` and `FEEvaluation` need a mesh of the dimension of the
space, and do not apply to a surface.

## Geometry and error-integration helpers

`QuasiSingularKernelIntegral<3>` searches a mapped quadrilateral for the closest
point to an external point. Its constructor initializes reference coordinates
`eta` and physical `min_distance`; the search considers the interior, edges and
vertices. The referenced iterator object, mapping and finite element must remain
alive. The 2D constructor does not initialize a projection or distance. This
helper currently provides closest-point geometry, not a public quadrature API.

`integrate_difference_based_on_material_id()` and its hp implementation
`do_integrate_difference_based_on_material_id()` select non-owning exact-function
pointers by **material ID**. They return cellwise differences and put zero on
unmapped/non-owned cells. Function component counts must match the finite
element. Compute the global norm separately with
`VectorTools::compute_global_error()`. These helpers depend on deal.II internal
integration interfaces and require checking when updating deal.II.
