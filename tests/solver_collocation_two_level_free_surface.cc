// The case of solver_collocation_free_surface_fmm, at degree 2, with the
// two-level preconditioner: the dense LU of the system on the vertices, in
// single precision, with the interpolation and the diagonal for the other
// nodes, and flexible GMRES. The errors are those of the default
// preconditioner to all digits, in at most thirty steps.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_free_surface.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Preconditioner", "TwoLevel"}}),
                    {"robin_residual", "thirty_steps"});
}
