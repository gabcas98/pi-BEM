// The complex problem in the Galerkin formulation with dense matrices, real
// and imaginary parts coupled by the complex a/b of the Robin part, through
// the dense LU factorization of the mixed system in single precision (Linear
// solver = LU): the errors of the same problem through GMRES, in a few
// steps.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_complex_galerkin.prm",
                    solver_tests::unrefined_in_debug(
                      {{"Boundary integral formulation", "galerkin"},
                       {"Linear solver", "LU"},
                       {"Preconditioner", "BlockJacobi"},
                       {"Solution method", "Direct"}}),
                    {"mixed_flux_real",
                     "mixed_potential_real",
                     "mixed_flux",
                     "mixed_potential",
                     "mixed_robin_flux",
                     "few_iterations"});
}
