// The complex collocation problem with Dirichlet and Robin parts through the
// dense complex LU factorization in single precision (Linear solver = LU):
// the errors of solver_collocation_complex, in a few GMRES steps.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_complex_galerkin.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Errors", "exact solution"}, {"Linear solver", "LU"}}),
                    {"phi_nodes", "flux", "gradient", "few_steps"});
}
