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

// LaplaceFMM with two points 1e-19 apart, as two nodes of the solver on an
// edge that differ by rounding: the square of their distance is below the
// smallest number of the single precision, in which the direct interactions
// estimate its inverse root. The potentials are finite, and those of the
// other sources only.

#include <random>

#include "laplace_fmm.h"
#include "tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();

  std::mt19937                           rng(3);
  std::uniform_real_distribution<double> u(-1., 1.);
  std::vector<Point<3>>                  points = {Point<3>(0., 0.5, 0.5),
                                                   Point<3>(1e-19, 0.5, 0.5)};
  std::vector<double>                    q(2, 0.);
  std::vector<Tensor<1, 3>>              d(2);
  for (unsigned int i = 0; i < 500; ++i)
    {
      points.emplace_back(u(rng), u(rng), u(rng));
      q.push_back(u(rng));
      d.push_back(Tensor<1, 3>({u(rng), u(rng), u(rng)}));
    }

  for (const double kappa : {0., 3.})
    {
      LaplaceFMM                 fmm;
      LaplaceFMM::AdditionalData data;
      data.order = 12;
      data.kappa = kappa;
      fmm.reinit(points, data);
      const auto check = [&](const std::string         &name,
                             const std::vector<double> &potentials,
                             const std::vector<double> &exact) {
        bool   finite = true;
        double error = 0, scale = 0;
        for (const double x : potentials)
          finite = finite && std::isfinite(x);
        for (unsigned int i = 0; i < 2; ++i)
          {
            error = std::max(error, std::abs(potentials[i] - exact[i]));
            scale = std::max(scale, std::abs(exact[i]));
          }
        deallog << "kappa " << kappa << ", " << name
                << ": finite: " << (finite ? "yes" : "no")
                << ", as the direct sum: "
                << (error < 1e-3 * scale ? "yes" : "no") << std::endl;
      };
      const std::vector<double> exact = fmm.evaluate_directly(q, d, {0u, 1u});
      const std::vector<double> exact_charges =
        fmm.evaluate_directly(q, {}, {0u, 1u});
      std::vector<double>              potentials;
      std::vector<std::vector<double>> sets;
      fmm.evaluate(q, d, potentials);
      check("evaluate", potentials, exact);
      fmm.evaluate_combined_sets({q}, {d}, sets);
      check("evaluate_combined_sets", sets[0], exact);
      if (kappa > 0)
        continue;
      fmm.evaluate_multiple({q, q}, sets);
      check("evaluate_multiple", sets[1], exact_charges);
      std::vector<Tensor<1, 3>> gradients;
      fmm.evaluate_with_gradient(q, potentials, gradients);
      check("evaluate_with_gradient", potentials, exact_charges);
    }
}
