// The Helmholtz kernel exp(i k r) / (4 pi r), k = 2, in the mixed Galerkin
// problem with Dirichlet and impedance parts through the dense LU
// factorization of the mixed system (Linear solver = LU), with the imaginary
// parts of V, K and W in the matrix: the errors of solver_galerkin_helmholtz.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_helmholtz_robin.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Boundary integral formulation", "galerkin"},
                       {"Linear solver", "LU"},
                       {"Preconditioner", "BlockJacobi"}}),
                    {"mixed_flux_real",
                     "mixed_potential_real",
                     "mixed_flux",
                     "mixed_potential",
                     "mixed_robin_flux",
                     "few_iterations"});
}
