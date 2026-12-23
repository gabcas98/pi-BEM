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

#ifndef dense_complex_lu_h
#define dense_complex_lu_h

#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/trilinos_parallel_block_vector.h>

#include <complex>
#include <functional>
#include <vector>

using namespace dealii;

/**
 * The LU factorization with partial pivoting of a dense complex matrix,
 * through ScaLAPACK, as a preconditioner of the two-block real form of the
 * complex system: block 0 the real part, block 1 the imaginary part.
 *
 * The matrix is complex, of size n: half the memory and half the operations
 * of the equivalent real one of size 2 n. In single precision, which halves
 * both again, the factors leave an error that the iterative solver with
 * the matrix in double precision removes in two or three steps.
 *
 * The rows of the matrix come from the processes that own them and go to
 * the block-cyclic layout of ScaLAPACK a batch at a time, so that the
 * factors are the only storage of size n^2. The processes form the most
 * square grid that holds them; those that do not fit in it stay idle.
 */
class DenseComplexLU
{
public:
  /// Fill the row of the global index i, of size n and set to zero.
  using RowFunction =
    std::function<void(const types::global_dof_index      i,
                       std::vector<std::complex<double>> &row)>;

  explicit DenseComplexLU(const MPI_Comm comm);

  ~DenseComplexLU();

  DenseComplexLU(const DenseComplexLU &) = delete;

  DenseComplexLU &
  operator=(const DenseComplexLU &) = delete;

  /// Whether deal.II, and so pi-BEM, is linked to ScaLAPACK.
  static bool
  is_available();

  /// Build the matrix from its rows, each on the process that owns it, and
  /// factorize it, in place of the previous one. Throws if the matrix is
  /// singular. Collective.
  void
  factorize(const IndexSet    &owned_rows,
            const bool         single_precision,
            const RowFunction &row);

  /// Free the factors.
  void
  clear();

  bool
  is_factorized() const
  {
    return factorized;
  }

  /// dst = (L U)^-1 P src. Collective.
  void
  vmult(TrilinosWrappers::MPI::BlockVector       &dst,
        const TrilinosWrappers::MPI::BlockVector &src) const;

  /// values = (L U)^-1 P values, with the vector whole on every process.
  /// Collective.
  void
  solve(std::vector<std::complex<double>> &values) const;

  /// The memory of the factors on all processes, in bytes. Collective.
  double
  memory_consumption() const;

private:
  /// The own part of the factors and of a right-hand side in one of the two
  /// precisions, column by column.
  template <typename number>
  struct Factors
  {
    std::vector<std::complex<number>>         matrix;
    mutable std::vector<std::complex<number>> rhs;
  };

  template <typename number>
  void
  factorize(const IndexSet    &owned_rows,
            const RowFunction &row,
            Factors<number>   &factors);

  template <typename number>
  void
  solve(const Factors<number>             &factors,
        std::vector<std::complex<double>> &values) const;

  void
  sum_over_processes(std::vector<std::complex<double>> &values) const;

  /// Set the grid of processes and the layout for a matrix of size n.
  void
  reinit(const types::global_dof_index n);

  MPI_Comm     mpi_communicator;
  unsigned int n_mpi_processes;
  unsigned int this_mpi_process;

  /// The system context of the communicator, and that of the grid; -1 on
  /// the processes out of the grid.
  int blacs_system_context = -1;
  int blacs_context        = -1;
  int n_process_rows = 0, n_process_columns = 0;
  int this_process_row = -1, this_process_column = -1;

  /// The size of the matrix and that of its own part.
  int n = 0, n_local_rows = 0, n_local_columns = 0;
  int matrix_descriptor[9] = {}, rhs_descriptor[9] = {};

  bool             factorized = false;
  bool             single     = false;
  std::vector<int> pivots;
  Factors<float>   factors_single;
  Factors<double>  factors_double;
};

#endif
