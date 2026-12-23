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

#include "../include/dense_complex_lu.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/utilities.h>

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef DEAL_II_WITH_SCALAPACK
extern "C"
{
  int
  Csys2blacs_handle(MPI_Comm comm);
  void
  Cfree_blacs_system_handle(int system_context);
  void
  Cblacs_gridinit(int *context, const char *order, int n_rows, int n_columns);
  void
  Cblacs_gridinfo(int  context,
                  int *n_rows,
                  int *n_columns,
                  int *this_row,
                  int *this_column);
  void
  Cblacs_gridexit(int context);

  void
  descinit_(int       *descriptor,
            const int *m,
            const int *n,
            const int *row_block,
            const int *column_block,
            const int *first_process_row,
            const int *first_process_column,
            const int *context,
            const int *leading_dimension,
            int       *info);

  void
  pcgetrf_(const int           *m,
           const int           *n,
           std::complex<float> *a,
           const int           *ia,
           const int           *ja,
           const int           *descriptor,
           int                 *pivots,
           int                 *info);
  void
  pzgetrf_(const int            *m,
           const int            *n,
           std::complex<double> *a,
           const int            *ia,
           const int            *ja,
           const int            *descriptor,
           int                  *pivots,
           int                  *info);
  void
  pcgetrs_(const char                *trans,
           const int                 *n,
           const int                 *n_rhs,
           const std::complex<float> *a,
           const int                 *ia,
           const int                 *ja,
           const int                 *descriptor_a,
           const int                 *pivots,
           std::complex<float>       *b,
           const int                 *ib,
           const int                 *jb,
           const int                 *descriptor_b,
           int                       *info);
  void
  pzgetrs_(const char                 *trans,
           const int                  *n,
           const int                  *n_rhs,
           const std::complex<double> *a,
           const int                  *ia,
           const int                  *ja,
           const int                  *descriptor_a,
           const int                  *pivots,
           std::complex<double>       *b,
           const int                  *ib,
           const int                  *jb,
           const int                  *descriptor_b,
           int                        *info);
}
#endif

namespace
{
  // The rows and the columns of a block of the layout.
  constexpr int block_size = 64;

  // The rows of the matrix that a process sends at a time, in bytes.
  constexpr std::size_t batch_bytes = 64 << 20;

#ifdef DEAL_II_WITH_SCALAPACK
  // The entries of a dimension of size n on a process of the grid, and the
  // global index of the one of local index l.
  int
  n_local(const int n, const int process, const int n_processes)
  {
    const int n_blocks = n / block_size;
    int       result   = (n_blocks / n_processes) * block_size;
    if (process < n_blocks % n_processes)
      result += block_size;
    else if (process == n_blocks % n_processes)
      result += n % block_size;
    return result;
  }

  int
  global_index(const int l, const int process, const int n_processes)
  {
    return (l / block_size * n_processes + process) * block_size +
           l % block_size;
  }

  void
  lu_factorize(const int            n,
               std::complex<float> *a,
               const int           *descriptor,
               int                 *pivots,
               int                 *info)
  {
    const int one = 1;
    pcgetrf_(&n, &n, a, &one, &one, descriptor, pivots, info);
  }

  void
  lu_factorize(const int             n,
               std::complex<double> *a,
               const int            *descriptor,
               int                  *pivots,
               int                  *info)
  {
    const int one = 1;
    pzgetrf_(&n, &n, a, &one, &one, descriptor, pivots, info);
  }

  void
  lu_solve(const int                  n,
           const std::complex<float> *a,
           const int                 *descriptor_a,
           const int                 *pivots,
           std::complex<float>       *b,
           const int                 *descriptor_b,
           int                       *info)
  {
    const int one = 1;
    pcgetrs_("N",
             &n,
             &one,
             a,
             &one,
             &one,
             descriptor_a,
             pivots,
             b,
             &one,
             &one,
             descriptor_b,
             info);
  }

  void
  lu_solve(const int                   n,
           const std::complex<double> *a,
           const int                  *descriptor_a,
           const int                  *pivots,
           std::complex<double>       *b,
           const int                  *descriptor_b,
           int                        *info)
  {
    const int one = 1;
    pzgetrs_("N",
             &n,
             &one,
             a,
             &one,
             &one,
             descriptor_a,
             pivots,
             b,
             &one,
             &one,
             descriptor_b,
             info);
  }
#endif
} // namespace



DenseComplexLU::DenseComplexLU(const MPI_Comm comm)
  : mpi_communicator(comm)
  , n_mpi_processes(Utilities::MPI::n_mpi_processes(comm))
  , this_mpi_process(Utilities::MPI::this_mpi_process(comm))
{}



DenseComplexLU::~DenseComplexLU()
{
#ifdef DEAL_II_WITH_SCALAPACK
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (!finalized)
    {
      if (blacs_context >= 0)
        Cblacs_gridexit(blacs_context);
      if (blacs_system_context >= 0)
        Cfree_blacs_system_handle(blacs_system_context);
    }
#endif
}



bool
DenseComplexLU::is_available()
{
#ifdef DEAL_II_WITH_SCALAPACK
  return true;
#else
  return false;
#endif
}



void
DenseComplexLU::clear()
{
  factorized     = false;
  factors_single = Factors<float>();
  factors_double = Factors<double>();
  pivots         = std::vector<int>();
}



void
DenseComplexLU::reinit(const types::global_dof_index size)
{
#ifdef DEAL_II_WITH_SCALAPACK
  AssertThrow(size <= static_cast<types::global_dof_index>(
                        std::numeric_limits<int>::max()),
              ExcMessage("The matrix is too large for ScaLAPACK."));
  if (blacs_system_context < 0)
    {
      // The first processes of the communicator, row by row.
      n_process_rows       = static_cast<int>(std::sqrt(n_mpi_processes + 0.5));
      n_process_columns    = n_mpi_processes / n_process_rows;
      blacs_system_context = Csys2blacs_handle(mpi_communicator);
      blacs_context        = blacs_system_context;
      Cblacs_gridinit(&blacs_context, "R", n_process_rows, n_process_columns);
      if (this_mpi_process <
          static_cast<unsigned int>(n_process_rows * n_process_columns))
        {
          int rows, columns;
          Cblacs_gridinfo(blacs_context,
                          &rows,
                          &columns,
                          &this_process_row,
                          &this_process_column);
          // factorize() sends the rows by this numbering.
          AssertThrow(rows == n_process_rows && columns == n_process_columns &&
                        static_cast<unsigned int>(
                          this_process_row * n_process_columns +
                          this_process_column) == this_mpi_process,
                      ExcInternalError());
        }
      else
        blacs_context = -1;
    }

  n            = size;
  n_local_rows = n_local_columns = 0;
  if (blacs_context >= 0)
    {
      n_local_rows    = n_local(n, this_process_row, n_process_rows);
      n_local_columns = n_local(n, this_process_column, n_process_columns);
      const int leading_dimension = std::max(1, n_local_rows);
      const int zero = 0, one = 1;
      int       info = 0;
      descinit_(matrix_descriptor,
                &n,
                &n,
                &block_size,
                &block_size,
                &zero,
                &zero,
                &blacs_context,
                &leading_dimension,
                &info);
      AssertThrow(info == 0, ExcInternalError());
      descinit_(rhs_descriptor,
                &n,
                &one,
                &block_size,
                &block_size,
                &zero,
                &zero,
                &blacs_context,
                &leading_dimension,
                &info);
      AssertThrow(info == 0, ExcInternalError());
    }
#else
  (void)size;
  AssertThrow(false,
              ExcMessage("The dense LU factorization needs a deal.II "
                         "configured with ScaLAPACK."));
#endif
}



void
DenseComplexLU::factorize(const IndexSet    &owned_rows,
                          const bool         single_precision,
                          const RowFunction &row)
{
  // The factors of the other precision, or of another size, go before the
  // new ones take their memory.
  if (single_precision != single ||
      owned_rows.size() != static_cast<types::global_dof_index>(n))
    clear();
  factorized = false;
  single     = single_precision;
  reinit(owned_rows.size());
  if (single)
    factorize(owned_rows, row, factors_single);
  else
    factorize(owned_rows, row, factors_double);
  factorized = true;
}



template <typename number>
void
DenseComplexLU::factorize(const IndexSet    &owned_rows,
                          const RowFunction &row,
                          Factors<number>   &factors)
{
#ifdef DEAL_II_WITH_SCALAPACK
  factors.matrix.resize(static_cast<std::size_t>(n_local_rows) *
                        n_local_columns);
  factors.rhs.resize(this_process_column == 0 ? n_local_rows : 0);
  pivots.resize(n_local_rows + block_size);

  // The columns of every process column, in the order of its layout.
  std::vector<std::vector<int>> columns(n_process_columns);
  for (int q = 0; q < n_process_columns; ++q)
    {
      columns[q].resize(n_local(n, q, n_process_columns));
      for (unsigned int l = 0; l < columns[q].size(); ++l)
        columns[q][l] = global_index(l, q, n_process_columns);
    }

  const std::vector<types::global_dof_index> rows =
    owned_rows.get_index_vector();
  const std::size_t batch_rows = std::max<std::size_t>(
    1, batch_bytes / (sizeof(std::complex<number>) * std::max(n, 1)));
  const std::size_t n_batches =
    Utilities::MPI::max((rows.size() + batch_rows - 1) / batch_rows,
                        mpi_communicator);

  std::vector<std::complex<double>>              values(n);
  std::vector<std::vector<int>>                  row_indices(n_process_rows);
  std::vector<std::vector<std::complex<number>>> to_send(n_mpi_processes);
  std::vector<std::complex<number>>              send_buffer, receive_buffer;
  std::vector<int>                               send_rows, receive_rows;
  std::vector<int> send_counts(n_mpi_processes), send_offsets(n_mpi_processes),
    receive_counts(n_mpi_processes), receive_offsets(n_mpi_processes),
    send_row_counts(n_mpi_processes), send_row_offsets(n_mpi_processes),
    receive_row_counts(n_mpi_processes), receive_row_offsets(n_mpi_processes);
  const auto offsets = [](const std::vector<int> &counts,
                          std::vector<int>       &begin) {
    std::size_t sum = 0;
    for (unsigned int p = 0; p < counts.size(); ++p)
      {
        begin[p] = sum;
        sum += counts[p];
      }
    AssertThrow(sum <=
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
                ExcMessage("Too many entries in a message."));
    return sum;
  };

  for (std::size_t batch = 0; batch < n_batches; ++batch)
    {
      for (auto &indices : row_indices)
        indices.clear();
      for (auto &data : to_send)
        data.clear();
      for (std::size_t r = batch * batch_rows;
           r < std::min((batch + 1) * batch_rows, rows.size());
           ++r)
        {
          std::fill(values.begin(), values.end(), std::complex<double>());
          row(rows[r], values);
          const int p = (rows[r] / block_size) % n_process_rows;
          row_indices[p].push_back(rows[r]);
          for (int q = 0; q < n_process_columns; ++q)
            {
              auto &data = to_send[p * n_process_columns + q];
              for (const int j : columns[q])
                data.push_back(std::complex<number>(values[j]));
            }
        }

      // The indices of the rows for each process, then their entries.
      send_rows.clear();
      send_buffer.clear();
      for (unsigned int process = 0; process < n_mpi_processes; ++process)
        {
          const int p              = process / n_process_columns;
          send_row_counts[process] = 0;
          if (p < n_process_rows)
            {
              send_row_counts[process] = row_indices[p].size();
              send_rows.insert(send_rows.end(),
                               row_indices[p].begin(),
                               row_indices[p].end());
            }
          send_counts[process] = to_send[process].size();
          send_buffer.insert(send_buffer.end(),
                             to_send[process].begin(),
                             to_send[process].end());
        }
      int ierr = MPI_Alltoall(send_row_counts.data(),
                              1,
                              MPI_INT,
                              receive_row_counts.data(),
                              1,
                              MPI_INT,
                              mpi_communicator);
      AssertThrowMPI(ierr);
      offsets(send_row_counts, send_row_offsets);
      receive_rows.resize(offsets(receive_row_counts, receive_row_offsets));
      ierr = MPI_Alltoallv(send_rows.data(),
                           send_row_counts.data(),
                           send_row_offsets.data(),
                           MPI_INT,
                           receive_rows.data(),
                           receive_row_counts.data(),
                           receive_row_offsets.data(),
                           MPI_INT,
                           mpi_communicator);
      AssertThrowMPI(ierr);

      for (unsigned int process = 0; process < n_mpi_processes; ++process)
        receive_counts[process] = receive_row_counts[process] * n_local_columns;
      offsets(send_counts, send_offsets);
      receive_buffer.resize(offsets(receive_counts, receive_offsets));
      ierr = MPI_Alltoallv(
        send_buffer.data(),
        send_counts.data(),
        send_offsets.data(),
        Utilities::MPI::mpi_type_id_for_type<std::complex<number>>,
        receive_buffer.data(),
        receive_counts.data(),
        receive_offsets.data(),
        Utilities::MPI::mpi_type_id_for_type<std::complex<number>>,
        mpi_communicator);
      AssertThrowMPI(ierr);

      for (std::size_t r = 0; r < receive_rows.size(); ++r)
        {
          const int i = receive_rows[r];
          const int l =
            i / block_size / n_process_rows * block_size + i % block_size;
          for (int m = 0; m < n_local_columns; ++m)
            factors.matrix[l + static_cast<std::size_t>(m) * n_local_rows] =
              receive_buffer[r * n_local_columns + m];
        }
    }

  int info = 0;
  if (blacs_context >= 0)
    lu_factorize(
      n, factors.matrix.data(), matrix_descriptor, pivots.data(), &info);
  AssertThrow(Utilities::MPI::min(info, mpi_communicator) >= 0,
              ExcInternalError());
  AssertThrow(Utilities::MPI::max(info, mpi_communicator) == 0,
              ExcMessage("The matrix of the dense LU factorization is "
                         "singular."));
#else
  (void)owned_rows;
  (void)row;
  (void)factors;
#endif
}



template <typename number>
void
DenseComplexLU::solve(const Factors<number>             &factors,
                      std::vector<std::complex<double>> &values) const
{
#ifdef DEAL_II_WITH_SCALAPACK
  // The right-hand side, and then the solution, are on the first process
  // column.
  int info = 0;
  if (blacs_context >= 0)
    {
      for (unsigned int l = 0; l < factors.rhs.size(); ++l)
        factors.rhs[l] = std::complex<number>(
          values[global_index(l, this_process_row, n_process_rows)]);
      lu_solve(n,
               factors.matrix.data(),
               matrix_descriptor,
               pivots.data(),
               factors.rhs.data(),
               rhs_descriptor,
               &info);
    }
  AssertThrow(info == 0, ExcInternalError());
  std::fill(values.begin(), values.end(), std::complex<double>());
  for (unsigned int l = 0; l < factors.rhs.size(); ++l)
    values[global_index(l, this_process_row, n_process_rows)] =
      std::complex<double>(factors.rhs[l]);
#else
  (void)factors;
  (void)values;
#endif
}



void
DenseComplexLU::solve(std::vector<std::complex<double>> &values) const
{
  Assert(factorized, ExcNotInitialized());
  AssertDimension(values.size(), static_cast<std::size_t>(n));

  // The factors in single precision take vectors of any size without
  // overflow or underflow.
  double scale = 0.;
  for (const auto &value : values)
    scale = std::max(scale, std::abs(value));
  if (scale == 0.)
    return;
  for (auto &value : values)
    value /= scale;
  if (single)
    solve(factors_single, values);
  else
    solve(factors_double, values);
  sum_over_processes(values);
  for (auto &value : values)
    value *= scale;
}



void
DenseComplexLU::vmult(TrilinosWrappers::MPI::BlockVector       &dst,
                      const TrilinosWrappers::MPI::BlockVector &src) const
{
  Assert(factorized, ExcNotInitialized());
  AssertDimension(src.n_blocks(), 2);
  AssertDimension(src.block(0).size(), static_cast<types::global_dof_index>(n));

  // The vectors are small beside the matrix: every process gets them whole.
  std::vector<std::complex<double>> values(n);
  const IndexSet owned = src.block(0).locally_owned_elements();
  for (const auto i : owned)
    values[i] = std::complex<double>(src.block(0)(i), src.block(1)(i));
  sum_over_processes(values);
  solve(values);
  for (const auto i : owned)
    {
      dst.block(0)(i) = values[i].real();
      dst.block(1)(i) = values[i].imag();
    }
  dst.compress(VectorOperation::insert);
}



void
DenseComplexLU::sum_over_processes(
  std::vector<std::complex<double>> &values) const
{
  const int ierr =
    MPI_Allreduce(MPI_IN_PLACE,
                  values.data(),
                  values.size(),
                  Utilities::MPI::mpi_type_id_for_type<std::complex<double>>,
                  MPI_SUM,
                  mpi_communicator);
  AssertThrowMPI(ierr);
}



double
DenseComplexLU::memory_consumption() const
{
  return Utilities::MPI::sum(static_cast<double>(factors_single.matrix.size()) *
                                 sizeof(std::complex<float>) +
                               static_cast<double>(
                                 factors_double.matrix.size()) *
                                 sizeof(std::complex<double>),
                             mpi_communicator);
}
