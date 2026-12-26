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
#ifndef block_gcr_h
#define block_gcr_h

#include <deal.II/base/mpi_stub.h>

#include <complex>
#include <functional>
#include <vector>

/**
 * The generalized conjugate residual method for some right-hand sides of the
 * same complex system at once.
 *
 * Every step applies the preconditioner and the matrix to the residuals of
 * all systems together, and minimizes each residual over the space of all the
 * vectors found so far, those of the other systems included. The systems
 * need fewer steps than one by one, and a product with many vectors, as those
 * of the fast multipole method, costs much less than as many products with
 * one. The preconditioner is on the right, so that the residuals are those of
 * the systems, and may change from a step to the other or be in single
 * precision.
 *
 * The vectors are distributed by rows: a process has its own rows of each,
 * one vector after the other.
 */
namespace BlockGCR
{
  using number = std::complex<double>;

  /// dst = A src or dst = M src for n_vectors vectors, on the own rows; dst
  /// has the right size. Collective.
  using Operator = std::function<void(const unsigned int         n_vectors,
                                      const std::vector<number> &src,
                                      std::vector<number>       &dst)>;

  struct AdditionalData
  {
    /// The solution also stops when the residuals lose less than a digit in
    /// ten steps: every step takes memory, and the preconditioner is not one of
    /// this matrix.
    unsigned int max_steps = 100;
    /// A system is solved when the norm of its residual is at most the larger
    /// one of tolerance and of relative_tolerance times that of its right-hand
    /// side.
    double tolerance          = 1e-10;
    double relative_tolerance = 0.;
  };

  struct Result
  {
    unsigned int n_steps = 0;
    /// The products of the matrix with one vector.
    unsigned int n_products = 0;
    /// Whether all systems are solved.
    bool converged = false;
    /// The norms of the residuals b - A x over those of the right-hand sides,
    /// computed again at the end.
    std::vector<double> relative_residuals;
  };

  /// Solve A x = b for the n_vectors vectors of b, from x = 0. Collective.
  Result
  solve(const Operator            &matrix,
        const Operator            &preconditioner,
        std::vector<number>       &x,
        const std::vector<number> &b,
        const unsigned int         n_vectors,
        const AdditionalData      &additional_data,
        const MPI_Comm             comm);
} // namespace BlockGCR

#endif
