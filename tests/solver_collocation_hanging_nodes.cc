// The complex collocation problem on the sphere after one cycle of adaptive
// refinement: the hanging nodes constrain the normals and the gradients, which
// are distributed vectors, on more than one process.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_complex_galerkin.prm",
                    {{"Errors", "exact solution"},
                     {"Set Global Refinement", "false"}},
                    {"phi_nodes", "flux", "gradient"});
}
