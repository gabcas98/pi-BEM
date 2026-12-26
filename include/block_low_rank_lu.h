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

#ifndef block_low_rank_lu_h
#define block_low_rank_lu_h

#include <deal.II/base/index_set.h>
#include <deal.II/base/point.h>

#include <deal.II/lac/lapack_support.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>

#include <complex>
#include <functional>
#include <vector>

using namespace dealii;

/**
 * An approximate LU factorization of a dense complex matrix, block by block,
 * where the blocks out of the diagonal are products of low rank: a
 * preconditioner of the systems of the boundary elements.
 *
 * The unknowns are grouped in clusters of points near each other. The block
 * of the equations of a cluster and of the unknowns of another one is that of
 * a kernel that is smooth between them: with the relative error `tolerance`
 * it is left right^T with a few columns, and so are the blocks of the
 * factors. The factorization is that of a matrix of K x K blocks, without
 * pivoting between the clusters, and with the partial pivoting of LAPACK
 * inside of the blocks on the diagonal. It makes no assumption on the
 * equations, which can be those of an operator that is not of the second
 * kind, like a free surface with forward speed; nothing but the tolerance
 * separates it from a direct solver, and the iterations it needs do not grow
 * with the size of the problem. With a tolerance of 1e-3 a residual loses
 * one or two digits at each step.
 *
 * The factors are in single precision. On a ship with its free surface and
 * 14,000 unknowns they take 0.18 GB instead of the 1.57 of the dense ones.
 *
 * The rows of the matrix come from the processes that own them, a cluster at
 * a time: the whole matrix is never stored. The clusters are parts of the
 * unknowns of a process, and the blocks are spread over the processes so
 * that each of them has a part of every row and of every column of blocks.
 */
class BlockLowRankLU
{
public:
  /// Fill the rows of the matrix with these indices, all owned by this
  /// process and rows_at_once at most, one after the other in `rows`: of the
  /// size of indices times n, and set to zero.
  using RowsFunction =
    std::function<void(const std::vector<types::global_dof_index> &indices,
                       std::vector<std::complex<double>>          &rows)>;

  static constexpr unsigned int rows_at_once = 32;

  struct AdditionalData
  {
    /// The error of a block over the size of the rows of the matrix.
    double tolerance = 1e-3;

    /// The largest number of unknowns of a cluster; with zero, twice the
    /// square root of n, between 64 and 512.
    unsigned int block_size = 0;
  };

  explicit BlockLowRankLU(const MPI_Comm comm);

  /// Build the matrix from its rows and factorize it, in place of the
  /// previous one; `points`, of size n, has the points of the unknowns.
  /// Throws if a block on the diagonal is singular. Collective.
  void
  factorize(const IndexSet              &owned_rows,
            const std::vector<Point<3>> &points,
            const RowsFunction          &rows,
            const AdditionalData        &additional_data);

  /// Free the factors.
  void
  clear();

  bool
  is_factorized() const
  {
    return factorized;
  }

  /// Block 0 is the real part, block 1 the imaginary part. Collective.
  void
  vmult(TrilinosWrappers::MPI::BlockVector       &dst,
        const TrilinosWrappers::MPI::BlockVector &src) const;

  /// Solve for n_vectors right-hand sides, one after the other in `values`,
  /// whole on every process. Collective.
  void
  solve(std::vector<std::complex<double>> &values,
        const unsigned int                 n_vectors = 1) const;

  /// What the factorization has done.
  struct Statistics
  {
    /// The memory of the factors on all processes, in bytes.
    double memory = 0;
    /// The mean and the largest rank of the blocks out of the diagonal.
    double       mean_rank    = 0;
    unsigned int largest_rank = 0;
    /// The clusters, and the blocks out of the diagonal without low rank.
    unsigned int n_clusters = 0, n_dense = 0;
    /// The seconds for the rows of the matrix, for their compression and for
    /// the factorization.
    double rows = 0, compression = 0, factorization = 0;
  };

  const Statistics &
  get_statistics() const
  {
    return statistics;
  }

private:
  using number = std::complex<float>;

  /// left right^T, or the matrix in left if it is dense; column by column.
  struct Block
  {
    unsigned int        n_rows = 0, n_columns = 0;
    bool                dense = false;
    std::vector<number> left, right;
    /// The rank after the last compression.
    unsigned int compressed_rank = 0;

    unsigned int
    rank() const
    {
      return dense || n_rows == 0 ? 0 : left.size() / n_rows;
    }
  };

  /// Reduce the rank of the block up to an error in the Frobenius norm. It
  /// becomes dense if this takes less memory.
  static void
  compress(Block &block, const double error);

  /// block -= a b
  static void
  subtract_product(Block &block, const Block &a, const Block &b);

  /// dst += block src, for n_vectors columns of leading dimensions of the size
  /// of the blocks.
  static void
  vmult_add(const Block       &block,
            const unsigned int n_vectors,
            const number      *src,
            number            *dst);

  unsigned int
  owner(const unsigned int i, const unsigned int j) const
  {
    return (i + j) % n_mpi_processes;
  }

  Block &
  own_block(const unsigned int i, const unsigned int j)
  {
    return blocks[i * n_clusters() + j];
  }

  const Block &
  own_block(const unsigned int i, const unsigned int j) const
  {
    return blocks[i * n_clusters() + j];
  }

  unsigned int
  n_clusters() const
  {
    return offsets.empty() ? 0 : offsets.size() - 1;
  }

  unsigned int
  cluster_size(const unsigned int k) const
  {
    return offsets[k + 1] - offsets[k];
  }

  /// Set the clusters and their order, the same on every process.
  void
  make_clusters(const IndexSet              &owned_rows,
                const std::vector<Point<3>> &points,
                const unsigned int           block_size);

  /// The compressed blocks of the matrix on the processes that own them.
  void
  assemble(const RowsFunction &rows);

  void
  factorize_blocks();

  const MPI_Comm     mpi_communicator;
  const unsigned int n_mpi_processes;
  const unsigned int this_mpi_process;

  /// The unknowns cluster by cluster, those of the cluster k from offsets[k];
  /// the process that owns its rows is row_owner[k].
  std::vector<types::global_dof_index> order;
  std::vector<unsigned int>            offsets, row_owner;

  /// The rows of the matrix are multiplied by row_scaling, to have unit norm.
  std::vector<double> row_scaling;

  /// The K x K blocks, empty where they belong to another process. Below the
  /// diagonal they are A_ik A_kk^-1, above it A_kj, with the matrix that is
  /// left at the step k; on the diagonal the LU factors of A_kk.
  std::vector<Block>                        blocks;
  std::vector<std::vector<types::blas_int>> pivots;
  /// The error of the blocks of a row.
  std::vector<double> block_error;
  double              tolerance = 0;

  bool       factorized = false;
  Statistics statistics;
};

#endif
