// The collocation with discontinuous elements whose nodes are inside the cells
// (FEDGQGauss), Dirichlet conditions: dense matrices and multipole method give
// the same flux, close to the best approximation.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  for (const std::string method : {"Direct", "FMA"})
    solver_tests::run("sphere_real_robin.prm",
                      {{"Boundary integral formulation", "collocation"},
                       {"Solution method", method},
                       {"Preconditioner", "ILU"},
                       {"Finite Element type", "FEDGQGauss"},
                       {"Dirichlet boundary ids", "1,2"},
                       {"Robin boundary ids", ""},
                       {"Errors", "exact solution"},
                       {"Number of cycles", "0"}},
                      {"flux", "best_ratio"});
}
