// The complex collocation problem through the multipole method with the
// boundary conditions of the free surface in the radiation problems of a
// floating body: Neumann, and Robin with a negative real part and an
// imaginary part of the same size. The incomplete factorization of the near
// band, without the imaginary part, took 641 steps and changed the fourth
// digit of the errors; on the mesh of a body it gave a wrong solution.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_free_surface.prm",
                    solver_tests::unrefined_in_debug({}),
                    {"robin_residual", "steps"});
}
