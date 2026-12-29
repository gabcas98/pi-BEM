// The Galerkin Dirichlet problem on the sphere, a closed surface, with the
// preconditioners Calderon and CalderonDual. Their stabilization is divided by
// the diameter of the surface, which GridTools::diameter() takes from the
// boundary of the mesh, and a closed surface has none. Without a
// preconditioner GMRES takes 48 and 25 steps on the refined sphere.

#include "solver_tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  solver_tests::run("sphere_slots_dirichlet.prm",
                    {{"Linear solver", "GMRES"},
                     {"Preconditioner", "Calderon"},
                     {"Finite Element type", "FEQ"}},
                    {"flux", "twenty_iterations"});
  solver_tests::run("sphere_slots_dirichlet.prm",
                    {{"Linear solver", "GMRES"},
                     {"Preconditioner", "CalderonDual"},
                     {"Mapping Type", "Q"},
                     {"Finite Element type", "FEDGQ"},
                     {"Finite element order", "0"}},
                    {"flux", "twenty_iterations"});
}
