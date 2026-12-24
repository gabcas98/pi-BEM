// The two-level preconditioner at degree 1, where all nodes are at vertices:
// it is the dense LU of the matrix from the rows of CollocationFMMOperator,
// so that GMRES takes a few steps only if they are those of the products.
// With the Helmholtz kernel and Dirichlet and impedance parts, which take
// both layers, their imaginary parts and the unknown fluxes.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_helmholtz_robin.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Solution method", "FMA"},
                       {"FMA Truncation Order", "10"},
                       {"Finite element order", "1"},
                       {"Preconditioner", "TwoLevel"}}),
                    {"phi_nodes", "flux", "gradient", "few_steps"});
}
