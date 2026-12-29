// The mixed Galerkin problem with the multipole method, refined adaptively
// three times on flat faces. There a refined cell is the coarse one on a
// smaller scale: the near-field blocks of congruent pairs of cells must not be
// shared between the scales, or the error of the potential after the last
// refinement is 0.025 instead of that of the dense matrices, 0.00438.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("cube_mixed.prm",
                    {{"Solution method", "FMA"},
                     {"Finite element order", "1"},
                     {"Set Global Refinement", "false"},
                     {"Number of cycles", "3"}},
                    {"mixed_flux", "mixed_potential"});
}
