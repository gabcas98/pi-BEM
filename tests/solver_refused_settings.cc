// Settings that crashed, or gave a wrong solution without a message, stop with
// an exception that names the right ones.

#include "solver_tests.h"

void
refuse(const std::string            &name,
       const solver_tests::Settings &settings,
       const std::string            &advice)
{
  // The exception prints the output of the solver to std::cerr.
  std::ostringstream log;
  std::streambuf    *console = std::cerr.rdbuf(log.rdbuf());
  std::string        result  = "accepted";
  try
    {
      solver_tests::run("sphere_real_robin.prm", settings, {});
    }
  catch (const std::exception &exception)
    {
      // The text of the exception is broken into lines.
      const std::string text = std::regex_replace(std::string(exception.what()),
                                                  std::regex(R"(\s+)"),
                                                  " ");
      result =
        text.find(advice) != std::string::npos ? "refused" : "failed: " + text;
    }
  std::cerr.rdbuf(console);
  deallog << name << ": " << result << std::endl;
}

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  const std::string formulation = "Boundary integral formulation";
  for (const std::string preconditioner : {"Calderon", "CalderonDual"})
    refuse("collocation, " + preconditioner,
           {{formulation, "collocation"}, {"Preconditioner", preconditioner}},
           "the collocation takes ILU or AMG");
  refuse("order 0, Mapping Type = FE",
         {{formulation, "collocation"},
          {"Finite Element type", "FEDGQ"},
          {"Finite element order", "0"},
          {"Mapping Type", "FE"}},
         "needs Mapping Type = Q");
  refuse("collocation, FEDGQ, Dirichlet nodes",
         {{formulation, "collocation"},
          {"Finite Element type", "FEDGQ"},
          {"Number of cycles", "0"}},
         "Take FEDGQGauss");
}
