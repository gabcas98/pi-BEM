// The mixed Galerkin problem on a mesh whose cells share the nodes of its
// sharp edges, with the flux broken there (Mixed Galerkin flux space =
// edges): quadratic elements and dense matrices, then, in Release, linear
// ones with the multipole method and adaptive refinement, that is with hanging
// nodes. With the continuous flux the errors of the flux are 0.14 and 0.18.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("cube_mixed.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Mixed Galerkin flux space", "edges"}}),
                    {"mixed_flux", "mixed_potential", "iterations"});
  if (!running_in_debug_mode())
    solver_tests::run("cube_mixed.prm",
                      {{"Mixed Galerkin flux space", "edges"},
                       {"Solution method", "FMA"},
                       {"Finite element order", "1"},
                       {"Set Global Refinement", "false"},
                       {"Number of cycles", "3"}},
                      {"mixed_flux", "mixed_potential"});
}
