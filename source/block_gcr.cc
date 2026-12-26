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
#include "../include/block_gcr.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/lapack_templates.h>

#include <algorithm>
#include <cmath>

using namespace dealii;

namespace
{
  using number   = BlockGCR::number;
  using blas_int = types::blas_int;

  // y = alpha op(A) x + beta y, for n columns of m entries
  void
  gemv(const char         op,
       const std::size_t  m,
       const unsigned int n,
       const number       alpha,
       const number      *a,
       const number      *x,
       const number       beta,
       number            *y)
  {
    const blas_int im = m, in = n, lda = std::max<std::size_t>(m, 1), one = 1;
    if (n > 0)
      dealii::gemv(&op, &im, &in, &alpha, a, &lda, x, &one, &beta, y, &one);
  }

  // The norms of n vectors of m own rows
  std::vector<double>
  norms(const std::vector<number> &vectors,
        const std::size_t          m,
        const unsigned int         n,
        const MPI_Comm             comm)
  {
    std::vector<double> result(n, 0.);
    for (unsigned int v = 0; v < n; ++v)
      for (std::size_t i = 0; i < m; ++i)
        result[v] += std::norm(vectors[v * m + i]);
    Utilities::MPI::sum(result, comm, result);
    for (double &value : result)
      value = std::sqrt(value);
    return result;
  }
} // namespace



BlockGCR::Result
BlockGCR::solve(const Operator            &matrix,
                const Operator            &preconditioner,
                std::vector<number>       &x,
                const std::vector<number> &b,
                const unsigned int         n_vectors,
                const AdditionalData      &additional_data,
                const MPI_Comm             comm)
{
  AssertThrow(n_vectors > 0 && b.size() % n_vectors == 0,
              ExcMessage("The size of the right-hand sides is wrong."));
  const std::size_t m = b.size() / n_vectors;
  Result            result;
  x.assign(b.size(), number());

  const std::vector<double> size = norms(b, m, n_vectors, comm);
  std::vector<double>       target(n_vectors);
  for (unsigned int v = 0; v < n_vectors; ++v)
    target[v] = std::max(additional_data.tolerance,
                         additional_data.relative_tolerance * size[v]);

  // The orthonormal vectors `images`, and `directions` whose products with the
  // matrix they are.
  std::vector<number> images, directions;
  unsigned int        n_basis = 0;
  std::vector<number> residuals(b), search, corrections, products, coefficients;
  const auto          apply = [m](const Operator            &op,
                         const unsigned int         n,
                         const std::vector<number> &src,
                         std::vector<number>       &dst) {
    dst.resize(m * n);
    op(n, src, dst);
    AssertDimension(dst.size(), m * n);
  };
  std::vector<double> residual_norms = size;
  // The largest residual over its target after every step
  std::vector<double> history;

  // The sums over the processes of images^H vector
  const auto project = [&](const unsigned int n, const number *vector) {
    coefficients.assign(n, number());
    gemv('C', m, n, 1., images.data(), vector, 0., coefficients.data());
    if (m == 0)
      std::fill(coefficients.begin(), coefficients.end(), number());
    const int ierr = MPI_Allreduce(MPI_IN_PLACE,
                                   coefficients.data(),
                                   n,
                                   MPI_C_DOUBLE_COMPLEX,
                                   MPI_SUM,
                                   comm);
    AssertThrowMPI(ierr);
  };

  while (true)
    {
      std::vector<unsigned int> open;
      for (unsigned int v = 0; v < n_vectors; ++v)
        if (!(residual_norms[v] <= target[v]))
          open.push_back(v);

      double distance = 0;
      for (const unsigned int v : open)
        distance = std::max(distance, residual_norms[v] / target[v]);
      history.push_back(distance);
      constexpr unsigned int window = 10;
      const bool             give_up =
        result.n_steps >= additional_data.max_steps ||
        (history.size() > window &&
         distance > 0.1 * history[history.size() - 1 - window]);
      if (open.empty() || give_up)
        {
          // The residuals so far are those of the recurrence: compute them.
          apply(matrix, n_vectors, x, products);
          result.n_products += n_vectors;
          for (std::size_t i = 0; i < residuals.size(); ++i)
            residuals[i] = b[i] - products[i];
          residual_norms = norms(residuals, m, n_vectors, comm);
          bool accurate  = true;
          for (unsigned int v = 0; v < n_vectors; ++v)
            // with the rounding of the product
            accurate =
              accurate && residual_norms[v] <= 2 * target[v] + 1e-14 * size[v];
          result.converged = accurate;
          if (accurate || give_up)
            break;
          continue;
        }

      // The directions: the residuals, of unit norm, through the
      // preconditioner.
      const unsigned int k = open.size();
      search.resize(m * k);
      for (unsigned int s = 0; s < k; ++s)
        for (std::size_t i = 0; i < m; ++i)
          search[s * m + i] =
            residuals[open[s] * m + i] / residual_norms[open[s]];
      apply(preconditioner, k, search, corrections);
      apply(matrix, k, corrections, products);
      ++result.n_steps;
      result.n_products += k;

      // Orthogonalize the products to the previous ones, twice, and update
      // the directions with them. A vector that depends on the others is left
      // out.
      const std::vector<double> product_norms = norms(products, m, k, comm);
      images.resize(m * (n_basis + k));
      directions.resize(m * (n_basis + k));
      const unsigned int first = n_basis;
      for (unsigned int s = 0; s < k; ++s)
        {
          number *const image     = images.data() + m * n_basis;
          number *const direction = directions.data() + m * n_basis;
          std::copy_n(products.begin() + m * s, m, image);
          std::copy_n(corrections.begin() + m * s, m, direction);
          for (unsigned int pass = 0; pass < 2; ++pass)
            {
              project(n_basis, image);
              gemv('N',
                   m,
                   n_basis,
                   -1.,
                   images.data(),
                   coefficients.data(),
                   1.,
                   image);
              gemv('N',
                   m,
                   n_basis,
                   -1.,
                   directions.data(),
                   coefficients.data(),
                   1.,
                   direction);
            }
          double norm = 0;
          for (std::size_t i = 0; i < m; ++i)
            norm += std::norm(image[i]);
          norm = std::sqrt(Utilities::MPI::sum(norm, comm));
          if (!(norm > 1e-10 * product_norms[s]))
            continue;
          for (std::size_t i = 0; i < m; ++i)
            {
              image[i] /= norm;
              direction[i] /= norm;
            }
          ++n_basis;
        }
      AssertThrow(n_basis > first,
                  ExcMessage("The block GCR has broken down: the new "
                             "directions depend on the previous ones."));

      // Take the part along the new vectors away from the residuals.
      for (unsigned int v = 0; v < n_vectors; ++v)
        {
          number *const residual = residuals.data() + m * v;
          project(n_basis, residual);
          std::fill_n(coefficients.begin(), first, number());
          gemv('N',
               m,
               n_basis,
               1.,
               directions.data(),
               coefficients.data(),
               1.,
               x.data() + m * v);
          gemv('N',
               m,
               n_basis,
               -1.,
               images.data(),
               coefficients.data(),
               1.,
               residual);
        }
      residual_norms = norms(residuals, m, n_vectors, comm);
    }

  result.relative_residuals.resize(n_vectors);
  for (unsigned int v = 0; v < n_vectors; ++v)
    result.relative_residuals[v] =
      size[v] > 0 ? residual_norms[v] / size[v] : residual_norms[v];
  return result;
}
