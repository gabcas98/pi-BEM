// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// ---------------------------------------------------------------------

// The complex collocation problem of the free surface through the multipole
// method with the block low-rank factorization: the residual of the Robin
// condition as with TwoLevel, and in a few steps of the block GCR. Then the
// same problem with three right-hand sides collected by
// begin_simultaneous_solutions(), the data times one, times i and times 1-2i,
// whose solutions are those times the same factors; and with GMRES and ILU,
// that solve each of them in its own call.

#include <array>
#include <complex>

#include "solver_tests.h"

namespace
{
  // The protected members of the driver.
  struct Access : public Driver<3>
  {
    // The largest relative difference between the solutions together and those
    // of the last run times the factors.
    static double
    difference(Driver<3> &driver)
    {
      using number                      = std::complex<double>;
      const std::vector<number> factors = {1., number(0., 1.), number(1., -2.)};
      std::array<TrilinosWrappers::MPI::Vector, 2> data[2], robin;
      std::array<TrilinosWrappers::MPI::Vector, 2> phi, flux;
      BEMProblem<3>         &bem      = driver.*(&Access::bem_problem);
      BoundaryConditions<3> &boundary = driver.*(&Access::boundary_conditions);
      for (const unsigned int part : {0u, 1u})
        {
          phi[part]  = boundary.get_phi(part);
          flux[part] = boundary.get_dphi_dn(part);
        }
      robin = {{bem.robin_rhs, bem.robin_rhs_imag}};

      // The datum of a node: the potential, the flux, or that of the Robin
      // condition, which is apart.
      TrilinosWrappers::MPI::Vector datum[2] = {phi[0], phi[1]};
      for (const unsigned int part : {0u, 1u})
        {
          for (const auto i : bem.this_cpu_set)
            if (bem.dirichlet_nodes(i) != 1)
              datum[part](i) =
                bem.neumann_nodes(i) == 1 ? double(flux[part](i)) : 0.;
          datum[part].compress(VectorOperation::insert);
        }
      const auto scaled =
        [](const std::array<TrilinosWrappers::MPI::Vector, 2> &source,
           const number                                        factor) {
          std::array<TrilinosWrappers::MPI::Vector, 2> result = source;
          result[0] *= factor.real();
          result[0].add(-factor.imag(), source[1]);
          result[1] *= factor.real();
          result[1].add(factor.imag(), source[0]);
          return result;
        };

      bem.begin_simultaneous_solutions();
      for (const number factor : factors)
        {
          const auto rhs     = scaled({{datum[0], datum[1]}}, factor);
          const auto c       = scaled(robin, factor);
          bem.robin_rhs      = c[0];
          bem.robin_rhs_imag = c[1];
          auto p = rhs, f = rhs;
          bem.solve(p[0], p[1], f[0], f[1], rhs[0], rhs[1], {}, {}, false);
        }
      bem.solve_simultaneously();
      AssertThrow(bem.n_simultaneous_solutions() == factors.size(),
                  ExcInternalError());

      double worst = 0;
      for (unsigned int k = 0; k < factors.size(); ++k)
        {
          auto p = phi, f = flux;
          bem.get_simultaneous_solution(k, p[0], p[1], f[0], f[1]);
          const auto exact_phi  = scaled(phi, factors[k]),
                     exact_flux = scaled(flux, factors[k]);
          for (const unsigned int part : {0u, 1u})
            {
              const double scale_phi  = exact_phi[part].l2_norm(),
                           scale_flux = exact_flux[part].l2_norm();
              p[part] -= exact_phi[part];
              f[part] -= exact_flux[part];
              worst = std::max({worst,
                                p[part].l2_norm() / scale_phi,
                                f[part].l2_norm() / scale_flux});
            }
        }
      return worst;
    }
  };
} // namespace

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  for (const std::string preconditioner : {"BlockLowRank", "ILU"})
    {
      const bool together = preconditioner == "BlockLowRank";
      double     difference;
      solver_tests::run(
        "sphere_free_surface.prm",
        solver_tests::unrefined_in_debug({{"Preconditioner", preconditioner}}),
        together ?
          std::vector<std::string>({"robin_residual", "few_block_steps"}) :
          std::vector<std::string>({"robin_residual"}),
        [&](Driver<3> &driver) { difference = Access::difference(driver); });
      deallog << preconditioner << ", three right-hand sides "
              << (together ? "together" : "one at a time")
              << ": the solution times their factors "
              << (difference < 1e-6 ? "yes" :
                                      "no, " + Utilities::to_string(difference))
              << std::endl;
    }
}
