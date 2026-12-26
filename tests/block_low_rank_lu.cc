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

// BlockLowRankLU and BlockGCR on the matrix of a condition of the free
// surface on a sphere, alpha I + N + c D with c complex and points instead of
// integrals: the residual after one application of the preconditioner, the
// steps for one system and for seven together, the residuals and the
// solutions one at a time and together. Some rows are those of a constraint,
// x_i - x_j. With a smaller tolerance the preconditioner alone is the solver.

#include "block_low_rank_lu.h"

#include <random>

#include "block_gcr.h"
#include "tests.h"

using number = std::complex<double>;

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();
  const MPI_Comm     comm = MPI_COMM_WORLD;
  const unsigned int rank = Utilities::MPI::this_mpi_process(comm),
                     size = Utilities::MPI::n_mpi_processes(comm);

  // The points of a Fibonacci lattice, from a pole to the other: a process
  // owns a zone.
  const unsigned int    n = 1500;
  std::vector<Point<3>> points(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      const double z = 1. - (2. * i + 1.) / n, r = std::sqrt(1. - z * z),
                   phi = i * numbers::PI * (3. - std::sqrt(5.));
      points[i]        = Point<3>(r * std::cos(phi), r * std::sin(phi), z);
    }
  const unsigned int begin = n * rank / size, end = n * (rank + 1) / size;
  IndexSet           owned(n);
  owned.add_range(begin, end);

  // On the unit sphere r . n / (4 pi r^3) = 1 / (8 pi r).
  const double weight = 4. * numbers::PI / n;
  const number c(-5., 5.);
  const auto   entry = [&](const unsigned int i, const unsigned int j) {
    if (i % 100 == 99)
      return number(i == j ? 1. : (j == i - 1 ? -1. : 0.));
    // The mean of 1 / r on a disk of area weight is 2 / its radius.
    const double inverse_distance = i == j ?
                                        2. / std::sqrt(weight / numbers::PI) :
                                        1. / points[i].distance(points[j]);
    const double single_layer = weight * inverse_distance / (4. * numbers::PI);
    return (i == j ? 0.5 : 0.) + (0.5 + c) * single_layer;
  };
  const BlockLowRankLU::RowsFunction rows =
    [&](const std::vector<types::global_dof_index> &indices,
        std::vector<number>                        &values) {
      for (unsigned int k = 0; k < indices.size(); ++k)
        for (unsigned int j = 0; j < n; ++j)
          values[k * n + j] = entry(indices[k], j);
    };

  // Whole vectors, one after the other, from their own rows.
  const auto whole = [&](const unsigned int         n_vectors,
                         const std::vector<number> &own) {
    std::vector<number> values(std::size_t(n) * n_vectors);
    for (unsigned int v = 0; v < n_vectors; ++v)
      std::copy_n(own.begin() + v * (end - begin),
                  end - begin,
                  values.begin() + v * n + begin);
    MPI_Allreduce(MPI_IN_PLACE,
                  values.data(),
                  2 * values.size(),
                  MPI_DOUBLE,
                  MPI_SUM,
                  comm);
    return values;
  };
  const BlockGCR::Operator matrix = [&](const unsigned int         n_vectors,
                                        const std::vector<number> &src,
                                        std::vector<number>       &dst) {
    const std::vector<number> values = whole(n_vectors, src);
    for (unsigned int i = begin; i < end; ++i)
      {
        std::vector<number> sum(n_vectors);
        for (unsigned int j = 0; j < n; ++j)
          {
            const number a = entry(i, j);
            for (unsigned int v = 0; v < n_vectors; ++v)
              sum[v] += a * values[v * n + j];
          }
        for (unsigned int v = 0; v < n_vectors; ++v)
          dst[v * (end - begin) + i - begin] = sum[v];
      }
  };

  // Smooth right-hand sides and one of random numbers.
  const unsigned int                     n_vectors = 7;
  std::vector<number>                    b((end - begin) * n_vectors);
  std::mt19937                           rng(5);
  std::uniform_real_distribution<double> u(-1., 1.);
  for (unsigned int i = 0; i < n; ++i)
    {
      const Point<3> &p = points[i];
      const number    random(u(rng), u(rng));
      const number    data[n_vectors] = {p[0],
                                         p[1],
                                         p[2],
                                         p[1] * p[2],
                                         number(p[0] * p[2], p[1]),
                                         std::exp(number(p[2], 3. * p[0])),
                                         random};
      if (i >= begin && i < end)
        for (unsigned int v = 0; v < n_vectors; ++v)
          b[v * (end - begin) + i - begin] = data[v];
    }
  const auto norm = [&](const std::vector<number> &values) {
    double sum = 0;
    for (const number &value : values)
      sum += std::norm(value);
    return std::sqrt(Utilities::MPI::sum(sum, comm));
  };

  for (const double tolerance : {1e-3, 1e-5})
    {
      BlockLowRankLU                 lu(comm);
      BlockLowRankLU::AdditionalData lu_data;
      lu_data.tolerance  = tolerance;
      lu_data.block_size = 100;
      lu.factorize(owned, points, rows, lu_data);
      const auto &statistics = lu.get_statistics();
      deallog << "tolerance " << tolerance << ": the factors take less than "
              << "half of the dense ones in single precision: "
              << (statistics.memory < 0.5 * 8. * n * n ? "yes" : "no")
              << std::endl;

      const BlockGCR::Operator preconditioner =
        [&](const unsigned int         n_vectors,
            const std::vector<number> &src,
            std::vector<number>       &dst) {
          std::vector<number> values = whole(n_vectors, src);
          lu.solve(values, n_vectors);
          for (unsigned int v = 0; v < n_vectors; ++v)
            std::copy_n(values.begin() + v * n + begin,
                        end - begin,
                        dst.begin() + v * (end - begin));
        };
      std::vector<number> x(b.size()), product(b.size());
      preconditioner(n_vectors, b, x);
      matrix(n_vectors, x, product);
      for (unsigned int i = 0; i < b.size(); ++i)
        product[i] -= b[i];
      const double reduction = norm(product) / norm(b);
      deallog << "  residual after the preconditioner below " << 20. * tolerance
              << ": "
              << (reduction < 20. * tolerance ?
                    "yes" :
                    "no, " + std::to_string(reduction))
              << std::endl;

      BlockGCR::AdditionalData data;
      data.max_steps          = 20;
      data.tolerance          = 0.;
      data.relative_tolerance = 1e-10;
      std::vector<number>    together;
      const BlockGCR::Result result = BlockGCR::solve(
        matrix, preconditioner, together, b, n_vectors, data, comm);
      double worst = 0;
      for (const double residual : result.relative_residuals)
        worst = std::max(worst, residual);
      deallog << "  seven systems: converged "
              << (result.converged ? "yes" : "no") << ", at most six steps "
              << (result.n_steps <= 6 ? "yes" :
                                        "no, " + std::to_string(result.n_steps))
              << ", residuals below 1e-10 " << (worst <= 1e-10 ? "yes" : "no")
              << std::endl;

      double       difference = 0;
      unsigned int steps      = 0;
      for (unsigned int v = 0; v < n_vectors; ++v)
        {
          const std::vector<number> one(b.begin() + v * (end - begin),
                                        b.begin() + (v + 1) * (end - begin));
          std::vector<number>       alone;
          const auto                single =
            BlockGCR::solve(matrix, preconditioner, alone, one, 1, data, comm);
          steps              = std::max(steps, single.n_steps);
          const double scale = norm(alone);
          for (unsigned int i = 0; i < alone.size(); ++i)
            alone[i] -= together[v * (end - begin) + i];
          difference = std::max(difference, norm(alone) / scale);
        }
      deallog << "  one at a time: the same solutions "
              << (difference < 1e-8 ? "yes" :
                                      "no, " + std::to_string(difference))
              << ", in no fewer steps "
              << (steps >= result.n_steps ? "yes" : "no") << std::endl;
    }

  // Without right-hand sides, and with one that is zero.
  std::vector<number> x, zero(end - begin);
  BlockLowRankLU      lu(comm);
  lu.factorize(owned, points, rows, BlockLowRankLU::AdditionalData());
  const BlockGCR::Operator identity = [](const unsigned int,
                                         const std::vector<number> &src,
                                         std::vector<number>       &dst) {
    dst = src;
  };
  const auto result = BlockGCR::solve(
    matrix, identity, x, zero, 1, BlockGCR::AdditionalData(), comm);
  deallog << "a right-hand side of zero: " << result.n_steps
          << " steps, solution of norm " << norm(x) << std::endl;
}
