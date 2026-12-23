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

#ifndef near_field_preconditioner_h
#define near_field_preconditioner_h

#include <deal.II/base/config.h>

#include <deal.II/base/index_set.h>

#include <deal.II/lac/trilinos_parallel_block_vector.h>

// Recent versions of Trilinos warn that these packages are deprecated.
DEAL_II_DISABLE_EXTRA_DIAGNOSTICS
#include <Epetra_CrsMatrix.h>
#include <Epetra_Map.h>
#include <Epetra_Vector.h>
#include <Ifpack_Preconditioner.h>
DEAL_II_ENABLE_EXTRA_DIAGNOSTICS

#include <complex>
#include <functional>
#include <memory>
#include <vector>

using namespace dealii;

/**
 * The preconditioner of the complex collocation system through the FMM: the
 * sparse LU factorization of its near field on every process.
 *
 * The near field is a complex matrix, taken as the real one of twice the
 * size with the real and the imaginary part of an unknown next to each
 * other. Every process factorizes the block of its own unknowns (additive
 * Schwarz without overlap, KLU). An incomplete factorization of this matrix
 * is not safe: its rows hold a few hundred entries of similar size, not a
 * dominant diagonal, and the incomplete factors can amplify a vector by many
 * orders of magnitude.
 */
class NearFieldPreconditioner
{
public:
  /// The columns and the entries of a row of the near field.
  using RowFunction =
    std::function<void(const types::global_dof_index         i,
                       std::vector<types::global_dof_index> &columns,
                       std::vector<std::complex<double>>    &values)>;

  /// Build the matrix from the own rows and factorize it. Collective.
  void
  initialize(const IndexSet    &owned_rows,
             const MPI_Comm     comm,
             const RowFunction &row);

  /// Free the factors.
  void
  clear();

  bool
  is_initialized() const
  {
    return factors != nullptr;
  }

  /// Block 0 is the real part, block 1 the imaginary part. Collective.
  void
  vmult(TrilinosWrappers::MPI::BlockVector       &dst,
        const TrilinosWrappers::MPI::BlockVector &src) const;

private:
  std::unique_ptr<Epetra_Map>            map;
  std::unique_ptr<Epetra_CrsMatrix>      matrix;
  std::unique_ptr<Ifpack_Preconditioner> factors;
  mutable std::unique_ptr<Epetra_Vector> source, result;
};

#endif
