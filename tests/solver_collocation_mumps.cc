// The collocation with Dirichlet and Robin parts through the explicit matrix
// and MUMPS: the errors of GMRES, with the Laplace and the screened kernel.
// The matrix once left out the columns of the Robin nodes.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  for (const std::string base :
       {"sphere_real_robin.prm", "sphere_screened_robin.prm"})
    for (const std::string solver : {"GMRES", "MUMPS"})
      solver_tests::run(base,
                        {{"Boundary integral formulation", "collocation"},
                         {"Solution method", "Direct"},
                         {"Linear solver", solver},
                         {"Preconditioner", "ILU"},
                         {"Number of cycles", "0"}},
                        {"robin_residual"});
}
