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

#include "../include/block_low_rank_lu.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>

#include <deal.II/lac/lapack_templates.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace
{
  using number   = std::complex<float>;
  using blas_int = types::blas_int;

  // C = alpha op(A) op(B) + beta C, column by column
  void
  gemm(const char         op_a,
       const char         op_b,
       const unsigned int m,
       const unsigned int n,
       const unsigned int k,
       const number       alpha,
       const number      *a,
       const unsigned int lda,
       const number      *b,
       const unsigned int ldb,
       const number       beta,
       number            *c,
       const unsigned int ldc)
  {
    if (m == 0 || n == 0)
      return;
    if (k == 0)
      {
        if (beta == number(0.))
          for (unsigned int j = 0; j < n; ++j)
            std::fill(c + std::size_t(j) * ldc,
                      c + std::size_t(j) * ldc + m,
                      number());
        return;
      }
    const blas_int im = m, in = n, ik = k, ia = lda, ib = ldb, ic = ldc;
    dealii::gemm(
      &op_a, &op_b, &im, &in, &ik, &alpha, a, &ia, b, &ib, &beta, c, &ic);
  }

  // y = op(A) x, with A m x n
  void
  gemv(const char         op,
       const unsigned int m,
       const unsigned int n,
       const number      *a,
       const number      *x,
       number            *y)
  {
    const blas_int im = m, in = n, one = 1;
    const number   alpha = 1.f, beta = 0.f;
    dealii::gemv(&op, &im, &in, &alpha, a, &im, x, &one, &beta, y, &one);
  }

  // Solve op(A) X = B with the LU factors of A
  void
  getrs(const char                   op,
        const std::vector<number>   &lu,
        const std::vector<blas_int> &pivots,
        const unsigned int           n_vectors,
        number                      *b)
  {
    if (n_vectors == 0)
      return;
    const blas_int n = pivots.size(), nrhs = n_vectors;
    blas_int       info = 0;
    dealii::getrs(&op, &n, &nrhs, lu.data(), &n, pivots.data(), b, &n, &info);
    AssertThrow(info == 0, ExcInternalError());
  }

  std::vector<number>
  transpose(const std::vector<number> &a,
            const unsigned int         m,
            const unsigned int         n)
  {
    std::vector<number> result(a.size());
    for (unsigned int j = 0; j < n; ++j)
      for (unsigned int i = 0; i < m; ++i)
        result[j + std::size_t(i) * n] = a[i + std::size_t(j) * m];
    return result;
  }

  /**
   * M = left right^T up to an error in the Frobenius norm, for an m x n matrix
   * M that is known through its columns, column(j, q), its products
   * row(q, v), v = M^T conj(q), and the squares of the norms of the columns:
   * the Gram-Schmidt orthogonalization of the columns, the largest of what is
   * left at each step. Returns false if the rank passes max_rank.
   */
  template <typename Column, typename Row>
  bool
  orthogonalize(const unsigned int   m,
                const unsigned int   n,
                std::vector<double> &norms,
                const double         error,
                const unsigned int   max_rank,
                const Column        &column,
                const Row           &row,
                std::vector<number> &left,
                std::vector<number> &right)
  {
    left.clear();
    right.clear();
    std::vector<number> q(m), v(n), projection;
    double              sum = std::accumulate(norms.begin(), norms.end(), 0.);
    const double        rounding = 1e-12 * sum;
    for (unsigned int rank = 0; sum > std::max(error * error, rounding); ++rank)
      {
        if (rank == max_rank)
          return false;
        const unsigned int pivot =
          std::max_element(norms.begin(), norms.end()) - norms.begin();
        column(pivot, q.data());
        projection.resize(rank);
        double norm = 0;
        for (unsigned int pass = 0; pass < 2; ++pass)
          {
            if (rank > 0)
              {
                gemv('C', m, rank, left.data(), q.data(), projection.data());
                gemm('N',
                     'N',
                     m,
                     1,
                     rank,
                     number(-1.f),
                     left.data(),
                     m,
                     projection.data(),
                     rank,
                     number(1.f),
                     q.data(),
                     m);
              }
            norm = 0;
            for (const number &x : q)
              norm += std::norm(x);
            norm = std::sqrt(norm);
          }
        if (norm * norm <= rounding)
          {
            // Nothing but rounding: the norm was not up to date.
            sum -= norms[pivot];
            norms[pivot] = 0;
            --rank;
            continue;
          }
        const float scale = 1. / norm;
        for (number &x : q)
          x *= scale;
        row(q.data(), v.data());
        left.insert(left.end(), q.begin(), q.end());
        right.insert(right.end(), v.begin(), v.end());
        sum = 0;
        for (unsigned int j = 0; j < n; ++j)
          {
            norms[j] = std::max(0., norms[j] - double(std::norm(v[j])));
            sum += norms[j];
          }
      }
    return true;
  }
} // namespace



BlockLowRankLU::BlockLowRankLU(const MPI_Comm comm)
  : mpi_communicator(comm)
  , n_mpi_processes(Utilities::MPI::n_mpi_processes(comm))
  , this_mpi_process(Utilities::MPI::this_mpi_process(comm))
{}



void
BlockLowRankLU::clear()
{
  factorized = false;
  order.clear();
  offsets.clear();
  row_owner.clear();
  row_scaling.clear();
  blocks.clear();
  blocks.shrink_to_fit();
  pivots.clear();
  block_error.clear();
  statistics = Statistics();
}



void
BlockLowRankLU::compress(Block &block, const double error)
{
  const unsigned int m = block.n_rows, n = block.n_columns;
  if (m == 0 || n == 0)
    return;
  // With a larger rank the dense matrix takes less memory.
  const unsigned int  dense_rank = (std::size_t(m) * n) / (m + n);
  const unsigned int  rank       = block.rank();
  std::vector<number> left, right;
  std::vector<double> norms(n);
  bool                low_rank = false;

  if (!block.dense && 2 * rank < std::min(m, n))
    {
      // The columns are M_j = left r_j, with r_j the row j of right:
      // |M_j|^2 = r_j^H (left^H left) r_j.
      std::vector<number> products(rank * rank), sums(std::size_t(n) * rank);
      gemm('C',
           'N',
           rank,
           rank,
           m,
           1.f,
           block.left.data(),
           m,
           block.left.data(),
           m,
           0.f,
           products.data(),
           rank);
      gemm('N',
           'T',
           n,
           rank,
           rank,
           1.f,
           block.right.data(),
           n,
           products.data(),
           rank,
           0.f,
           sums.data(),
           n);
      for (unsigned int r = 0; r < rank; ++r)
        for (unsigned int j = 0; j < n; ++j)
          {
            const std::size_t k = j + std::size_t(r) * n;
            norms[j] += double(block.right[k].real()) * sums[k].real() +
                        double(block.right[k].imag()) * sums[k].imag();
          }
      for (double &x : norms)
        x = std::max(x, 0.);
      std::vector<number> coefficients(rank);
      low_rank = orthogonalize(
        m,
        n,
        norms,
        error,
        std::min(dense_rank, rank),
        [&](const unsigned int j, number *q) {
          for (unsigned int r = 0; r < rank; ++r)
            coefficients[r] = block.right[j + std::size_t(r) * n];
          gemv('N', m, rank, block.left.data(), coefficients.data(), q);
        },
        [&](const number *q, number *v) {
          gemv('C', m, rank, block.left.data(), q, coefficients.data());
          for (number &x : coefficients)
            x = std::conj(x);
          gemv('N', n, rank, block.right.data(), coefficients.data(), v);
        },
        left,
        right);
      if (!low_rank && rank <= dense_rank)
        {
          // No smaller rank for this error: it stays as it is.
          block.compressed_rank = rank;
          return;
        }
    }
  if (!low_rank)
    {
      if (!block.dense)
        {
          std::vector<number> matrix(std::size_t(m) * n);
          gemm('N',
               'T',
               m,
               n,
               rank,
               1.f,
               block.left.data(),
               m,
               block.right.data(),
               n,
               0.f,
               matrix.data(),
               m);
          block.left.swap(matrix);
          block.right.clear();
          block.right.shrink_to_fit();
          block.dense = true;
        }
      const std::vector<number> &matrix = block.left;
      for (unsigned int j = 0; j < n; ++j)
        {
          norms[j] = 0;
          for (unsigned int i = 0; i < m; ++i)
            norms[j] += std::norm(matrix[i + std::size_t(j) * m]);
        }
      low_rank = orthogonalize(
        m,
        n,
        norms,
        error,
        dense_rank,
        [&](const unsigned int j, number *q) {
          std::copy_n(matrix.data() + std::size_t(j) * m, m, q);
        },
        [&](const number *q, number *v) {
          gemv('C', m, n, matrix.data(), q, v);
          for (unsigned int j = 0; j < n; ++j)
            v[j] = std::conj(v[j]);
        },
        left,
        right);
      if (!low_rank)
        return;
    }
  left.shrink_to_fit();
  right.shrink_to_fit();
  block.left.swap(left);
  block.right.swap(right);
  block.dense           = false;
  block.compressed_rank = block.rank();
}



void
BlockLowRankLU::subtract_product(Block &block, const Block &a, const Block &b)
{
  const unsigned int m = block.n_rows, n = block.n_columns, k = a.n_columns;
  // The product as left right^T, with the smaller of the two ranks.
  std::vector<number>        left, right;
  const std::vector<number> *l = &left, *r = &right;
  if (a.dense && b.dense)
    {
      if (!block.dense)
        {
          std::vector<number> matrix(std::size_t(m) * n);
          gemm('N',
               'T',
               m,
               n,
               block.rank(),
               1.f,
               block.left.data(),
               m,
               block.right.data(),
               n,
               0.f,
               matrix.data(),
               m);
          block.left.swap(matrix);
          block.right.clear();
          block.dense = true;
        }
      gemm('N',
           'N',
           m,
           n,
           k,
           -1.f,
           a.left.data(),
           m,
           b.left.data(),
           k,
           1.f,
           block.left.data(),
           m);
      return;
    }
  else if (a.dense)
    {
      left.resize(std::size_t(m) * b.rank());
      gemm('N',
           'N',
           m,
           b.rank(),
           k,
           1.f,
           a.left.data(),
           m,
           b.left.data(),
           k,
           0.f,
           left.data(),
           m);
      r = &b.right;
    }
  else if (b.dense)
    {
      right.resize(std::size_t(n) * a.rank());
      gemm('T',
           'N',
           n,
           a.rank(),
           k,
           1.f,
           b.left.data(),
           k,
           a.right.data(),
           k,
           0.f,
           right.data(),
           n);
      l = &a.left;
    }
  else
    {
      const unsigned int  ra = a.rank(), rb = b.rank();
      std::vector<number> core(std::size_t(ra) * rb);
      gemm('T',
           'N',
           ra,
           rb,
           k,
           1.f,
           a.right.data(),
           k,
           b.left.data(),
           k,
           0.f,
           core.data(),
           std::max(ra, 1u));
      if (ra <= rb)
        {
          right.resize(std::size_t(n) * ra);
          gemm('N',
               'T',
               n,
               ra,
               rb,
               1.f,
               b.right.data(),
               n,
               core.data(),
               std::max(ra, 1u),
               0.f,
               right.data(),
               n);
          l = &a.left;
        }
      else
        {
          left.resize(std::size_t(m) * rb);
          gemm('N',
               'N',
               m,
               rb,
               ra,
               1.f,
               a.left.data(),
               m,
               core.data(),
               ra,
               0.f,
               left.data(),
               m);
          r = &b.right;
        }
    }
  if (block.dense)
    {
      gemm('N',
           'T',
           m,
           n,
           l->size() / m,
           -1.f,
           l->data(),
           m,
           r->data(),
           n,
           1.f,
           block.left.data(),
           m);
      return;
    }
  const std::size_t size = block.left.size();
  block.left.resize(size + l->size());
  for (std::size_t i = 0; i < l->size(); ++i)
    block.left[size + i] = -(*l)[i];
  block.right.insert(block.right.end(), r->begin(), r->end());
}



void
BlockLowRankLU::vmult_add(const Block       &block,
                          const unsigned int n_vectors,
                          const number      *src,
                          number            *dst)
{
  const unsigned int m = block.n_rows, n = block.n_columns, rank = block.rank();
  if (block.dense)
    {
      gemm('N',
           'N',
           m,
           n_vectors,
           n,
           1.f,
           block.left.data(),
           m,
           src,
           n,
           1.f,
           dst,
           m);
      return;
    }
  if (rank == 0)
    return;
  std::vector<number> coefficients(std::size_t(rank) * n_vectors);
  gemm('T',
       'N',
       rank,
       n_vectors,
       n,
       1.f,
       block.right.data(),
       n,
       src,
       n,
       0.f,
       coefficients.data(),
       rank);
  gemm('N',
       'N',
       m,
       n_vectors,
       rank,
       1.f,
       block.left.data(),
       m,
       coefficients.data(),
       rank,
       1.f,
       dst,
       m);
}



void
BlockLowRankLU::make_clusters(const IndexSet              &owned_rows,
                              const std::vector<Point<3>> &points,
                              const unsigned int           block_size)
{
  // The own unknowns, cut in two halves along the longest side of the box of
  // their points until they are few enough.
  std::vector<types::global_dof_index> own = owned_rows.get_index_vector();
  std::vector<unsigned int>            sizes;
  const std::function<void(std::size_t, std::size_t)> split =
    [&](const std::size_t begin, const std::size_t end) {
      if (end - begin <= block_size)
        {
          if (end > begin)
            sizes.push_back(end - begin);
          return;
        }
      Point<3> lower = points[own[begin]], upper = lower;
      for (std::size_t k = begin; k < end; ++k)
        for (unsigned int d = 0; d < 3; ++d)
          {
            lower[d] = std::min(lower[d], points[own[k]][d]);
            upper[d] = std::max(upper[d], points[own[k]][d]);
          }
      unsigned int direction = 0;
      for (unsigned int d = 1; d < 3; ++d)
        if (upper[d] - lower[d] > upper[direction] - lower[direction])
          direction = d;
      const std::size_t middle = begin + (end - begin) / 2;
      std::nth_element(own.begin() + begin,
                       own.begin() + middle,
                       own.begin() + end,
                       [&](const auto i, const auto j) {
                         const double x = points[i][direction],
                                      y = points[j][direction];
                         return x < y || (x == y && i < j);
                       });
      split(begin, middle);
      split(middle, end);
    };
  split(0, own.size());

  const auto all_unknowns = Utilities::MPI::all_gather(mpi_communicator, own);
  const auto all_sizes    = Utilities::MPI::all_gather(mpi_communicator, sizes);
  order.clear();
  offsets.assign(1, 0);
  row_owner.clear();
  for (unsigned int p = 0; p < n_mpi_processes; ++p)
    {
      order.insert(order.end(), all_unknowns[p].begin(), all_unknowns[p].end());
      for (const unsigned int size : all_sizes[p])
        {
          offsets.push_back(offsets.back() + size);
          row_owner.push_back(p);
        }
    }
}



void
BlockLowRankLU::assemble(const RowsFunction &rows)
{
  const std::size_t  n = order.size();
  const unsigned int K = n_clusters();
  Timer              timer;
  row_scaling.assign(n, 0.);
  block_error.assign(K, 0.);
  blocks.assign(std::size_t(K) * K, Block());

  // The own rows, a cluster at a time, and their blocks for each process.
  std::vector<std::vector<Block>>   sent(n_mpi_processes);
  std::vector<std::complex<double>> values;
  for (unsigned int i = 0; i < K; ++i)
    if (row_owner[i] == this_mpi_process)
      {
        const unsigned int m = cluster_size(i);
        std::vector<Block> row(K);
        for (unsigned int j = 0; j < K; ++j)
          {
            row[j].n_rows    = m;
            row[j].n_columns = cluster_size(j);
            row[j].dense     = true;
            row[j].left.resize(std::size_t(m) * row[j].n_columns);
          }
        for (unsigned int first = 0; first < m; first += rows_at_once)
          {
            timer.restart();
            const unsigned int last = std::min(first + rows_at_once, m);
            const std::vector<types::global_dof_index> indices(
              order.begin() + offsets[i] + first,
              order.begin() + offsets[i] + last);
            values.assign(indices.size() * n, std::complex<double>());
            rows(indices, values);
            statistics.rows += timer.wall_time();
            timer.restart();
            for (unsigned int r = first; r < last; ++r)
              {
                const std::complex<double> *const value =
                  &values[(r - first) * n];
                double sum = 0;
                for (std::size_t j = 0; j < n; ++j)
                  sum += std::norm(value[j]);
                AssertThrow(sum > 0. && std::isfinite(sum),
                            ExcMessage("BlockLowRankLU: a row of the matrix "
                                       "is zero, or not finite."));
                const double scaling            = 1. / std::sqrt(sum);
                row_scaling[indices[r - first]] = scaling;
                for (unsigned int j = 0; j < K; ++j)
                  for (unsigned int c = 0; c < row[j].n_columns; ++c)
                    row[j].left[r + std::size_t(c) * m] =
                      number(scaling * value[order[offsets[j] + c]]);
              }
            statistics.compression += timer.wall_time();
          }
        timer.restart();
        double sum = 0;
        for (const number &x : row[i].left)
          sum += std::norm(x);
        block_error[i] = tolerance * std::sqrt(sum / m);
        for (unsigned int j = 0; j < K; ++j)
          {
            if (j != i)
              compress(row[j], block_error[i]);
            sent[owner(i, j)].push_back(std::move(row[j]));
          }
        statistics.compression += timer.wall_time();
      }

  timer.restart();
  Utilities::MPI::sum(row_scaling, mpi_communicator, row_scaling);
  Utilities::MPI::sum(block_error, mpi_communicator, block_error);

  // For each block its rank, or -1 if it is dense, and the entries.
  std::vector<std::vector<int>> own_ranks(n_mpi_processes);
  std::vector<int> send_counts(n_mpi_processes, 0), send_offsets(send_counts),
    receive_counts(send_counts), receive_offsets(send_counts);
  std::vector<number> send_buffer;
  for (unsigned int p = 0; p < n_mpi_processes; ++p)
    {
      send_offsets[p] = send_buffer.size();
      for (Block &block : sent[p])
        {
          own_ranks[p].push_back(block.dense ? -1 : int(block.rank()));
          send_buffer.insert(send_buffer.end(),
                             block.left.begin(),
                             block.left.end());
          send_buffer.insert(send_buffer.end(),
                             block.right.begin(),
                             block.right.end());
          block = Block();
        }
      const std::size_t count = send_buffer.size() - send_offsets[p];
      AssertThrow(send_buffer.size() <
                    std::size_t(std::numeric_limits<int>::max()),
                  ExcMessage("BlockLowRankLU: too many entries on a process; "
                             "take more processes."));
      send_counts[p] = count;
    }
  sent.clear();
  int ierr = MPI_Alltoall(send_counts.data(),
                          1,
                          MPI_INT,
                          receive_counts.data(),
                          1,
                          MPI_INT,
                          mpi_communicator);
  AssertThrowMPI(ierr);
  std::size_t n_received = 0;
  for (unsigned int p = 0; p < n_mpi_processes; ++p)
    {
      receive_offsets[p] = n_received;
      n_received += receive_counts[p];
      AssertThrow(n_received < std::size_t(std::numeric_limits<int>::max()),
                  ExcMessage("BlockLowRankLU: too many entries on a process; "
                             "take more processes."));
    }
  std::vector<number> receive_buffer(n_received);
  ierr = MPI_Alltoallv(send_buffer.data(),
                       send_counts.data(),
                       send_offsets.data(),
                       MPI_C_FLOAT_COMPLEX,
                       receive_buffer.data(),
                       receive_counts.data(),
                       receive_offsets.data(),
                       MPI_C_FLOAT_COMPLEX,
                       mpi_communicator);
  AssertThrowMPI(ierr);
  send_buffer.clear();
  send_buffer.shrink_to_fit();
  std::map<unsigned int, std::vector<int>> messages;
  for (unsigned int p = 0; p < n_mpi_processes; ++p)
    messages[p] = own_ranks[p];
  const auto ranks = Utilities::MPI::some_to_some(mpi_communicator, messages);
  std::vector<std::size_t> next(n_mpi_processes, 0);
  for (unsigned int i = 0; i < K; ++i)
    for (unsigned int j = 0; j < K; ++j)
      if (owner(i, j) == this_mpi_process)
        {
          const unsigned int p     = row_owner[i];
          Block             &block = own_block(i, j);
          block.n_rows             = cluster_size(i);
          block.n_columns          = cluster_size(j);
          const int     rank       = ranks.at(p)[next[p]++];
          const number *entries    = receive_buffer.data() + receive_offsets[p];
          block.dense              = rank < 0;
          block.compressed_rank    = std::max(rank, 0);
          const std::size_t n_left =
            std::size_t(block.n_rows) * (rank < 0 ? block.n_columns : rank);
          const std::size_t n_right =
            rank < 0 ? 0 : std::size_t(block.n_columns) * rank;
          block.left.assign(entries, entries + n_left);
          block.right.assign(entries + n_left, entries + n_left + n_right);
          receive_offsets[p] += n_left + n_right;
        }
  statistics.compression += timer.wall_time();
}



void
BlockLowRankLU::factorize_blocks()
{
  const unsigned int K = n_clusters();
  pivots.assign(K, {});
  std::vector<number>   diagonal;
  std::vector<blas_int> diagonal_pivots;
  std::vector<int>      counts(n_mpi_processes), displacements(n_mpi_processes);
  std::vector<number>   own_entries, entries;
  std::vector<int>      own_ranks, all_ranks(2 * K), ranks(2 * K);
  std::vector<Block>    column(K), row(K);
  for (unsigned int k = 0; k < K; ++k)
    {
      // The block on the diagonal, for everyone.
      const unsigned int size = cluster_size(k);
      const unsigned int root = owner(k, k);
      diagonal.resize(std::size_t(size) * size);
      diagonal_pivots.resize(size);
      blas_int info = 0;
      if (root == this_mpi_process)
        {
          Block         &block = own_block(k, k);
          const blas_int n     = size;
          getrf(&n, &n, block.left.data(), &n, diagonal_pivots.data(), &info);
          diagonal  = block.left;
          pivots[k] = diagonal_pivots;
        }
      int ierr =
        MPI_Bcast(&info, sizeof(info), MPI_BYTE, root, mpi_communicator);
      AssertThrowMPI(ierr);
      AssertThrow(info == 0,
                  ExcMessage("BlockLowRankLU: a block on the diagonal is "
                             "singular."));
      ierr = MPI_Bcast(diagonal.data(),
                       diagonal.size(),
                       MPI_C_FLOAT_COMPLEX,
                       root,
                       mpi_communicator);
      AssertThrowMPI(ierr);
      ierr = MPI_Bcast(diagonal_pivots.data(),
                       size * sizeof(blas_int),
                       MPI_BYTE,
                       root,
                       mpi_communicator);
      AssertThrowMPI(ierr);

      // The own blocks of the column and of the row k take their last form,
      // A_ik A_kk^-1 and A_kj; then all of them go to every process.
      std::fill(ranks.begin(), ranks.end(), 0);
      own_entries.clear();
      const auto send = [&](const Block &block, int &rank) {
        // One more, so that zero means that another process has it.
        rank = block.dense ? -1 : int(block.rank()) + 1;
        own_entries.insert(own_entries.end(),
                           block.left.begin(),
                           block.left.end());
        own_entries.insert(own_entries.end(),
                           block.right.begin(),
                           block.right.end());
      };
      for (unsigned int i = k + 1; i < K; ++i)
        if (owner(i, k) == this_mpi_process)
          {
            Block &block = own_block(i, k);
            compress(block, block_error[i]);
            if (block.dense)
              {
                std::vector<number> transposed =
                  transpose(block.left, block.n_rows, size);
                getrs('T',
                      diagonal,
                      diagonal_pivots,
                      block.n_rows,
                      transposed.data());
                block.left = transpose(transposed, size, block.n_rows);
              }
            else
              getrs('T',
                    diagonal,
                    diagonal_pivots,
                    block.rank(),
                    block.right.data());
            send(block, ranks[i]);
          }
      for (unsigned int j = k + 1; j < K; ++j)
        if (owner(k, j) == this_mpi_process)
          {
            Block &block = own_block(k, j);
            compress(block, block_error[k]);
            send(block, ranks[K + j]);
          }
      ierr = MPI_Allreduce(ranks.data(),
                           all_ranks.data(),
                           2 * K,
                           MPI_INT,
                           MPI_SUM,
                           mpi_communicator);
      AssertThrowMPI(ierr);
      const int own_count = own_entries.size();
      ierr                = MPI_Allgather(
        &own_count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi_communicator);
      AssertThrowMPI(ierr);
      std::size_t total = 0;
      for (unsigned int p = 0; p < n_mpi_processes; ++p)
        {
          displacements[p] = total;
          total += counts[p];
        }
      AssertThrow(total < std::size_t(std::numeric_limits<int>::max()),
                  ExcInternalError());
      entries.resize(total);
      ierr = MPI_Allgatherv(own_entries.data(),
                            own_count,
                            MPI_C_FLOAT_COMPLEX,
                            entries.data(),
                            counts.data(),
                            displacements.data(),
                            MPI_C_FLOAT_COMPLEX,
                            mpi_communicator);
      AssertThrowMPI(ierr);
      const auto receive = [&](Block             &block,
                               const int          rank,
                               const unsigned int p,
                               const unsigned int n_rows,
                               const unsigned int n_columns) {
        block.n_rows    = n_rows;
        block.n_columns = n_columns;
        block.dense     = rank < 0;
        const std::size_t n_left =
          std::size_t(n_rows) * (rank < 0 ? n_columns : rank - 1);
        const std::size_t n_right =
          rank < 0 ? 0 : std::size_t(n_columns) * (rank - 1);
        const number *const begin = entries.data() + displacements[p];
        block.left.assign(begin, begin + n_left);
        block.right.assign(begin + n_left, begin + n_left + n_right);
        displacements[p] += n_left + n_right;
      };
      for (unsigned int i = k + 1; i < K; ++i)
        receive(column[i], all_ranks[i], owner(i, k), cluster_size(i), size);
      for (unsigned int j = k + 1; j < K; ++j)
        receive(row[j], all_ranks[K + j], owner(k, j), size, cluster_size(j));

      // The rest of the matrix.
      for (unsigned int i = k + 1; i < K; ++i)
        for (unsigned int j = k + 1; j < K; ++j)
          if (owner(i, j) == this_mpi_process)
            {
              Block &block = own_block(i, j);
              subtract_product(block, column[i], row[j]);
              // Not at every product: the cost is that of the sum of the
              // ranks. Nor after many, whose memory is more than that of all
              // the factors.
              if (!block.dense &&
                  block.rank() > block.compressed_rank +
                                   std::max(12u, block.compressed_rank))
                compress(block, block_error[i]);
            }
    }
}



void
BlockLowRankLU::factorize(const IndexSet              &owned_rows,
                          const std::vector<Point<3>> &points,
                          const RowsFunction          &rows,
                          const AdditionalData        &additional_data)
{
  AssertDimension(owned_rows.size(), points.size());
  clear();
  tolerance = additional_data.tolerance;
  const unsigned int block_size =
    additional_data.block_size > 0 ?
      additional_data.block_size :
      std::clamp(static_cast<unsigned int>(2. * std::sqrt(points.size())),
                 64u,
                 512u);
  make_clusters(owned_rows, points, block_size);
  assemble(rows);
  Timer timer(mpi_communicator, true);
  factorize_blocks();
  factorized               = true;
  statistics.factorization = timer.wall_time();

  std::vector<double> sums(4, 0.);
  unsigned int        largest = 0;
  const unsigned int  K       = n_clusters();
  for (unsigned int i = 0; i < K; ++i)
    for (unsigned int j = 0; j < K; ++j)
      if (owner(i, j) == this_mpi_process)
        {
          Block &block = own_block(i, j);
          block.left.shrink_to_fit();
          block.right.shrink_to_fit();
          sums[0] +=
            sizeof(number) * double(block.left.size() + block.right.size());
          if (i != j && block.dense)
            ++sums[1];
          else if (i != j)
            {
              sums[2] += block.rank();
              ++sums[3];
              largest = std::max(largest, block.rank());
            }
        }
  Utilities::MPI::sum(sums, mpi_communicator, sums);
  statistics.memory       = sums[0];
  statistics.n_dense      = sums[1];
  statistics.mean_rank    = sums[3] > 0 ? sums[2] / sums[3] : 0.;
  statistics.largest_rank = Utilities::MPI::max(largest, mpi_communicator);
  statistics.n_clusters   = K;
  statistics.rows = Utilities::MPI::max(statistics.rows, mpi_communicator);
  statistics.compression =
    Utilities::MPI::max(statistics.compression, mpi_communicator);
}



void
BlockLowRankLU::solve(std::vector<std::complex<double>> &values,
                      const unsigned int                 n_vectors) const
{
  AssertThrow(factorized, ExcMessage("No factorized matrix"));
  const std::size_t  n = order.size();
  const unsigned int K = n_clusters();
  AssertDimension(values.size(), n * n_vectors);

  // The right-hand sides cluster by cluster, those of the cluster k from
  // offsets[k] * n_vectors.
  std::vector<number> x(values.size()), sum, own_sum;
  for (unsigned int k = 0; k < K; ++k)
    {
      const unsigned int size = cluster_size(k);
      for (unsigned int v = 0; v < n_vectors; ++v)
        for (unsigned int r = 0; r < size; ++r)
          {
            const types::global_dof_index i = order[offsets[k] + r];
            x[std::size_t(offsets[k]) * n_vectors + v * size + r] =
              number(row_scaling[i] * values[v * n + i]);
          }
    }
  const auto part = [&](const unsigned int k) {
    return x.data() + std::size_t(offsets[k]) * n_vectors;
  };

  for (unsigned int k = 1; k < K; ++k)
    {
      own_sum.assign(std::size_t(cluster_size(k)) * n_vectors, number());
      sum.resize(own_sum.size());
      for (unsigned int j = 0; j < k; ++j)
        if (owner(k, j) == this_mpi_process)
          vmult_add(own_block(k, j), n_vectors, part(j), own_sum.data());
      const int ierr = MPI_Allreduce(own_sum.data(),
                                     sum.data(),
                                     sum.size(),
                                     MPI_C_FLOAT_COMPLEX,
                                     MPI_SUM,
                                     mpi_communicator);
      AssertThrowMPI(ierr);
      number *const own = part(k);
      for (std::size_t r = 0; r < sum.size(); ++r)
        own[r] -= sum[r];
    }
  for (unsigned int k = K; k-- > 0;)
    {
      own_sum.assign(std::size_t(cluster_size(k)) * n_vectors, number());
      sum.resize(own_sum.size());
      for (unsigned int j = k + 1; j < K; ++j)
        if (owner(k, j) == this_mpi_process)
          vmult_add(own_block(k, j), n_vectors, part(j), own_sum.data());
      const unsigned int root = owner(k, k);
      int                ierr = MPI_Reduce(own_sum.data(),
                            sum.data(),
                            sum.size(),
                            MPI_C_FLOAT_COMPLEX,
                            MPI_SUM,
                            root,
                            mpi_communicator);
      AssertThrowMPI(ierr);
      number *const own = part(k);
      if (root == this_mpi_process)
        {
          for (std::size_t r = 0; r < sum.size(); ++r)
            own[r] -= sum[r];
          getrs('N', own_block(k, k).left, pivots[k], n_vectors, own);
        }
      ierr =
        MPI_Bcast(own, sum.size(), MPI_C_FLOAT_COMPLEX, root, mpi_communicator);
      AssertThrowMPI(ierr);
    }

  for (unsigned int k = 0; k < K; ++k)
    {
      const unsigned int size = cluster_size(k);
      for (unsigned int v = 0; v < n_vectors; ++v)
        for (unsigned int r = 0; r < size; ++r)
          values[v * n + order[offsets[k] + r]] =
            x[std::size_t(offsets[k]) * n_vectors + v * size + r];
    }
}



void
BlockLowRankLU::vmult(TrilinosWrappers::MPI::BlockVector       &dst,
                      const TrilinosWrappers::MPI::BlockVector &src) const
{
  const Vector<double>              real(src.block(0)), imaginary(src.block(1));
  std::vector<std::complex<double>> values(real.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = std::complex<double>(real[i], imaginary[i]);
  solve(values);
  for (const auto i : dst.block(0).locally_owned_elements())
    {
      dst.block(0)(i) = values[i].real();
      dst.block(1)(i) = values[i].imag();
    }
  dst.compress(VectorOperation::insert);
}
