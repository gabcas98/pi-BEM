// The Helmholtz kernel in the collocation problem with Dirichlet and
// impedance parts through the dense complex LU factorization in double
// precision, which takes the imaginary parts of the matrices too: the errors
// of solver_collocation_helmholtz, in a few GMRES steps.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_helmholtz_robin.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Linear solver", "LU"},
                       {"Dense LU precision", "double"}}),
                    {"phi_nodes", "flux", "gradient", "few_steps"});
}
