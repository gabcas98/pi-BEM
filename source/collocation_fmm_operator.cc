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

#include "../include/collocation_fmm_operator.h"

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>
#include <string>

namespace
{
  double
  seconds_since(const std::chrono::steady_clock::time_point &start)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
      .count();
  }

  constexpr double inverse_4pi = 1. / (4. * numbers::PI);

  /// The square of the distance below which LaplaceFMM takes two points as
  /// the same, and leaves out the pair.
  constexpr double same_point = 1e-36;

  /// A counter that all processes share: each call gives to the one that
  /// makes it the next numbers from zero. Not collective, but for the
  /// constructor and the destructor.
  class TaskCounter
  {
  public:
    explicit TaskCounter(const MPI_Comm comm)
    {
      const MPI_Aint size =
        Utilities::MPI::this_mpi_process(comm) == 0 ? sizeof(unsigned long) : 0;
      int ierr = MPI_Win_allocate(
        size, sizeof(unsigned long), MPI_INFO_NULL, comm, &counter, &window);
      AssertThrowMPI(ierr);
      if (size > 0)
        *counter = 0;
      ierr = MPI_Barrier(comm);
      AssertThrowMPI(ierr);
      ierr = MPI_Win_lock_all(0, window);
      AssertThrowMPI(ierr);
    }

    ~TaskCounter()
    {
      MPI_Win_unlock_all(window);
      MPI_Win_free(&window);
    }

    /// The first one of the next count numbers.
    std::size_t
    next(const unsigned long count)
    {
      unsigned long first = 0;
      int           ierr  = MPI_Fetch_and_op(
        &count, &first, MPI_UNSIGNED_LONG, 0, 0, MPI_SUM, window);
      AssertThrowMPI(ierr);
      ierr = MPI_Win_flush(0, window);
      AssertThrowMPI(ierr);
      return first;
    }

  private:
    MPI_Win        window;
    unsigned long *counter = nullptr;
  };

  /// Add an array to a message, and take the next one from it.
  template <typename T>
  void
  append(std::vector<char> &message, const std::vector<T> &values)
  {
    const std::size_t size = values.size(), start = message.size();
    message.resize(start + sizeof(size) + size * sizeof(T));
    std::memcpy(&message[start], &size, sizeof(size));
    if (size > 0)
      std::memcpy(&message[start + sizeof(size)],
                  values.data(),
                  size * sizeof(T));
  }

  template <typename T>
  void
  extract(const std::vector<char> &message,
          std::size_t             &position,
          std::vector<T>          &values)
  {
    std::size_t size = 0;
    std::memcpy(&size, &message[position], sizeof(size));
    position += sizeof(size);
    values.resize(size);
    if (size > 0)
      std::memcpy(values.data(), &message[position], size * sizeof(T));
    position += size * sizeof(T);
  }
} // namespace



CollocationFMMOperator::CollocationFMMOperator(const MPI_Comm comm)
  : mpi_communicator(comm)
  , fmm(comm)
{}



CollocationFMMOperator::NearRow
CollocationFMMOperator::NearRows::row(const std::size_t r) const
{
  const Block       &block = blocks[r / rows_per_block];
  const std::size_t  begin = block.starts[r % rows_per_block];
  const unsigned int size  = block.starts[r % rows_per_block + 1] - begin;
  return {{block.columns.data() + begin, size},
          {block.neumann.data() + begin, size},
          {block.dirichlet.data() + begin, size}};
}



std::size_t
CollocationFMMOperator::NearRows::memory_consumption() const
{
  std::size_t bytes = blocks.capacity() * sizeof(Block);
  for (const Block &block : blocks)
    bytes +=
      block.starts.capacity() * sizeof(std::size_t) +
      block.columns.capacity() * sizeof(unsigned int) +
      (block.neumann.capacity() + block.dirichlet.capacity()) * sizeof(double);
  return bytes;
}



double
CollocationFMMOperator::add_point_rows(const unsigned int cell,
                                       const Point<3>    &x,
                                       double            *neumann,
                                       double            *dirichlet,
                                       double            *neumann_imag,
                                       double            *dirichlet_imag) const
{
  const unsigned int dpc         = shape.n();
  double             laplace_sum = 0;
  for (unsigned int q = 0; q < n_q_points; ++q)
    {
      const std::size_t  p  = static_cast<std::size_t>(cell) * n_q_points + q;
      const Tensor<1, 3> R  = points[p] - x;
      const double       r2 = R.norm_square();
      if (r2 <= same_point)
        continue;
      const double r = std::sqrt(r2);
      // The Laplace kernel 1 / (4 pi r) and its gradient -R / (4 pi r^3),
      // times f(r) and E(r) for the others: f = exp(-kappa r), E = (1 +
      // kappa r) f; exp(i k r) has the real part f = cos(k r), E = cos(k r)
      // + k r sin(k r), and the imaginary part sin(k r), sin(k r) - k r
      // cos(k r).
      double single = inverse_4pi / r * JxW[p];
      double dipole = -inverse_4pi * (R * normals[p]) / (r2 * r) * JxW[p];
      laplace_sum += dipole * shape_sums[q];
      const double *values = &shape(q, 0);
      if (wavenumber > 0.)
        {
          const double kr = wavenumber * r;
          const double c = std::cos(kr), s = std::sin(kr);
          if (neumann_imag != nullptr)
            {
              const double single_imag = single * s;
              const double dipole_imag = dipole * (s - kr * c);
#pragma omp simd
              for (unsigned int j = 0; j < dpc; ++j)
                {
                  neumann_imag[j] += dipole_imag * values[j];
                  dirichlet_imag[j] += single_imag * values[j];
                }
            }
          single *= c;
          dipole *= c + kr * s;
        }
      else if (kappa > 0.)
        {
          const double f = std::exp(-kappa * r);
          single *= f;
          dipole *= (1. + kappa * r) * f;
        }
#pragma omp simd
      for (unsigned int j = 0; j < dpc; ++j)
        {
          neumann[j] += dipole * values[j];
          dirichlet[j] += single * values[j];
        }
    }
  return laplace_sum;
}



void
CollocationFMMOperator::reinit(const DoFHandler<2, 3>           &dh,
                               const Mapping<2, 3>              &mapping,
                               const Quadrature<2>              &quadrature,
                               const std::vector<Point<3>>      &support_points,
                               const IndexSet                   &owned,
                               const double                      near_ratio,
                               const RowIntegrator              &rows,
                               const LaplaceFMM::AdditionalData &fmm_data,
                               const bool                        keep_band)
{
  const FiniteElement<2, 3> &fe  = dh.get_fe();
  const unsigned int         dpc = fe.dofs_per_cell;
  n_dofs                         = dh.n_dofs();
  own_dofs                       = owned;
  kappa                          = fmm_data.kappa;
  wavenumber                     = fmm_data.wavenumber;
  AssertDimension(support_points.size(), n_dofs);
  AssertThrow(n_dofs <= std::numeric_limits<unsigned int>::max(),
              ExcMessage("The near field takes 32-bit indices."));

  // Geometry at the points of the regular rule of every cell.
  auto                      start = std::chrono::steady_clock::now();
  std::vector<CellIterator> cells;
  cell_dofs.clear();
  for (const auto &cell : dh.active_cell_iterators())
    {
      cells.push_back(cell);
      cell_dofs.emplace_back(dpc);
      cell->get_dof_indices(cell_dofs.back());
    }
  n_q_points = quadrature.size();
  shape.reinit(n_q_points, dpc);
  shape_sums.assign(n_q_points, 0.);
  for (unsigned int q = 0; q < n_q_points; ++q)
    for (unsigned int j = 0; j < dpc; ++j)
      {
        shape(q, j) = fe.shape_value(j, quadrature.point(q));
        shape_sums[q] += shape(q, j);
      }
  FEValues<2, 3> values(mapping,
                        fe,
                        quadrature,
                        update_quadrature_points | update_normal_vectors |
                          update_JxW_values);
  n_sources = cells.size() * n_q_points;
  points.resize(n_sources + n_dofs);
  JxW.resize(n_sources);
  normals.resize(n_sources);
  for (unsigned int c = 0; c < cells.size(); ++c)
    {
      values.reinit(cells[c]);
      for (unsigned int q = 0; q < n_q_points; ++q)
        {
          const unsigned int p = c * n_q_points + q;
          points[p]            = values.quadrature_point(q);
          JxW[p]               = values.JxW(q);
          normals[p]           = values.normal_vector(q);
        }
    }
  for (types::global_dof_index i = 0; i < n_dofs; ++i)
    points[n_sources + i] = support_points[i];
  {
    const QGauss<2> far_quadrature(fe.degree + 1);
    FEValues<2, 3>  far_values(mapping,
                              fe,
                              far_quadrature,
                              update_quadrature_points | update_normal_vectors |
                                update_JxW_values);
    far_rule          = Rule();
    far_rule.n_points = far_quadrature.size();
    far_rule.shape.reinit(far_rule.n_points, dpc);
    for (unsigned int q = 0; q < far_rule.n_points; ++q)
      for (unsigned int j = 0; j < dpc; ++j)
        far_rule.shape(q, j) = fe.shape_value(j, far_quadrature.point(q));
    cell_sizes.clear();
    for (const auto &cell : cells)
      {
        far_values.reinit(cell);
        for (unsigned int q = 0; q < far_rule.n_points; ++q)
          {
            far_rule.points.push_back(far_values.quadrature_point(q));
            far_rule.JxW.push_back(far_values.JxW(q));
            far_rule.normals.push_back(far_values.normal_vector(q));
          }
        cell_sizes.emplace_back(cell->center(), cell->diameter());
      }
  }
  setup_geometry = seconds_since(start);

  // The support points are the only targets.
  std::vector<bool> targets(points.size(), false);
  std::fill(targets.begin() + n_sources, targets.end(), true);

  // The row sums of the double layer of the Laplace kernel, for the jump
  // coefficient of the other kernels: its multipole method with unit
  // dipoles at all points, as vmult() takes phi = 1, set up and freed
  // before that of the kernel so that the two are not held at once; the
  // corrections of the near pairs are added below.
  const bool laplace_sums = kappa > 0. || wavenumber > 0.;
  laplace_row_sums.clear();
  setup_jump = 0;
  if (laplace_sums)
    {
      start = std::chrono::steady_clock::now();
      laplace_row_sums.reinit(owned, mpi_communicator);
      LaplaceFMM                 laplace(mpi_communicator);
      LaplaceFMM::AdditionalData laplace_data = fmm_data;
      laplace_data.kappa                      = 0.;
      laplace_data.wavenumber                 = 0.;
      laplace.reinit(points, laplace_data, targets);
      std::vector<std::vector<double>>       charges(1), potentials;
      std::vector<std::vector<Tensor<1, 3>>> dipoles(1);
      charges[0].assign(n_sources + n_dofs, 0.);
      dipoles[0].assign(n_sources + n_dofs, Tensor<1, 3>());
      for (unsigned int p = 0; p < n_sources; ++p)
        dipoles[0][p] =
          inverse_4pi * JxW[p] * shape_sums[p % n_q_points] * normals[p];
      laplace.evaluate_combined_sets(charges, dipoles, potentials);
      for (const auto i : owned)
        laplace_row_sums(i) = potentials[0][n_sources + i];
      laplace_row_sums.compress(VectorOperation::insert);
      setup_jump = seconds_since(start);
    }

  start = std::chrono::steady_clock::now();
  fmm.reinit(points, fmm_data, targets);
  if (!laplace_sums)
    {
      LaplaceFMM::NodalSources sources;
      sources.n_nodes = n_dofs;
      for (const auto &dofs : cell_dofs)
        sources.cell_nodes.insert(sources.cell_nodes.end(),
                                  dofs.begin(),
                                  dofs.end());
      sources.shape   = shape;
      sources.weights = JxW;
      for (double &weight : sources.weights)
        weight *= inverse_4pi;
      sources.normals = normals;
      std::vector<unsigned int> wanted;
      for (const auto i : own_dofs)
        wanted.push_back(n_sources + i);
      fmm.set_nodal_sources(std::move(sources), wanted);
    }
  setup_tree = seconds_since(start);

  // The cells within the reach of the quasi-singular rule of each own
  // support point: its distance from the centre of the cell is at most
  // near_ratio + 1 diameters, so the support point lies in the bounding box
  // of the cell enlarged by as much.
  start = std::chrono::steady_clock::now();
  std::vector<std::pair<BoundingBox<3>, unsigned int>> boxes;
  for (unsigned int c = 0; c < cells.size(); ++c)
    {
      BoundingBox<3> box = mapping.get_bounding_box(cells[c]);
      box.extend((near_ratio + 1.) * cells[c]->diameter());
      boxes.emplace_back(box, c);
    }
  const auto tree = pack_rtree(boxes);

  // The rows of a block at a time, first in arrays that grow and are used
  // again, then copied at their size. The cost of a row depends on the cells
  // around it, and that of the rows of a process can be many times that of
  // another one: the blocks of all processes go one after the other to the
  // processes that are free, and then to their owners.
  const std::vector<types::global_dof_index> own_rows(owned.begin(),
                                                      owned.end());
  constexpr unsigned int rows_per_block = NearRows::rows_per_block;
  const std::size_t      n_blocks =
    (own_rows.size() + rows_per_block - 1) / rows_per_block;
  corrections = NearRows();
  band        = NearRows();
  has_band    = keep_band;
  corrections.blocks.resize(n_blocks);
  if (keep_band)
    band.blocks.resize(n_blocks);
  diagonal_n.assign(own_rows.size(), 0.);
  diagonal_d.assign(own_rows.size(), 0.);
  // The corrections of the near pairs of the row sums of the Laplace
  // kernel.
  std::vector<double> laplace_corrections(own_rows.size(), 0.);

  const std::vector<std::vector<types::global_dof_index>> rows_of_process =
    Utilities::MPI::all_gather(mpi_communicator, own_rows);
  std::vector<std::pair<unsigned int, std::size_t>> tasks;
  for (unsigned int q = 0; q < rows_of_process.size(); ++q)
    for (std::size_t b = 0; b * rows_per_block < rows_of_process[q].size(); ++b)
      tasks.emplace_back(q, b);
  struct BlockResult
  {
    std::size_t         task;
    NearRows::Block     corrections, band;
    std::vector<double> diagonal_n, diagonal_d, laplace_corrections;
  };
  std::vector<BlockResult> results;
  std::mutex               results_mutex;
  unsigned long            n_pairs = 0, n_corrections = 0;
  const auto integrate = [&](const std::size_t begin, const std::size_t end) {
    Vector<double>      exact_n(dpc), exact_d(dpc);
    std::vector<double> point_n(dpc), point_d(dpc);
    std::vector<std::pair<BoundingBox<3>, unsigned int>> hits;
    // The columns of a row, whether they have a correction, and the four
    // entries: N and D of the band, N and D of the corrections.
    std::vector<unsigned int>          columns;
    std::vector<bool>                  corrected;
    std::vector<std::array<double, 4>> entries;
    NearRows::Block                    block, band_block;
    unsigned long                      pairs = 0, near_pairs = 0;
    for (std::size_t task = begin; task < end; ++task)
      {
        const std::vector<types::global_dof_index> &rows_of_owner =
          rows_of_process[tasks[task].first];
        const std::size_t first_row = tasks[task].second * rows_per_block;
        const std::size_t end_row =
          std::min(first_row + rows_per_block, rows_of_owner.size());
        BlockResult result;
        result.task = task;
        result.diagonal_n.assign(end_row - first_row, 0.);
        result.diagonal_d          = result.diagonal_n;
        result.laplace_corrections = result.diagonal_n;
        for (NearRows::Block *rows_of : {&block, &band_block})
          {
            rows_of->starts.assign(1, 0);
            rows_of->columns.clear();
            rows_of->neumann.clear();
            rows_of->dirichlet.clear();
          }
        for (std::size_t row = first_row; row < end_row; ++row)
          {
            const std::size_t             r = row - first_row;
            const types::global_dof_index i = rows_of_owner[row];
            const Point<3>               &x = support_points[i];
            hits.clear();
            tree.query(boost::geometry::index::intersects(
                         BoundingBox<3>(std::make_pair(x, x))),
                       std::back_inserter(hits));
            columns.clear();
            for (const auto &hit : hits)
              columns.insert(columns.end(),
                             cell_dofs[hit.second].begin(),
                             cell_dofs[hit.second].end());
            std::sort(columns.begin(), columns.end());
            columns.erase(std::unique(columns.begin(), columns.end()),
                          columns.end());
            corrected.assign(columns.size(), false);
            entries.assign(columns.size(), std::array<double, 4>());
            for (const auto &hit : hits)
              {
                const unsigned int c           = hit.second;
                double             laplace_sum = 0;
                const bool         near        = rows(
                  cells[c], cell_dofs[c], i, exact_n, exact_d, laplace_sum);
                ++pairs;
                near_pairs += near;
                if (!near && !keep_band)
                  continue;
                // The regular rule, as the multipole method sums it. The
                // dense assembly integrates the imaginary part of the
                // Helmholtz kernel with this rule on every cell, so that it
                // needs no correction.
                std::fill(point_n.begin(), point_n.end(), 0.);
                std::fill(point_d.begin(), point_d.end(), 0.);
                const double laplace_point = add_point_rows(
                  c, x, point_n.data(), point_d.data(), nullptr, nullptr);
                if (near)
                  result.laplace_corrections[r] += laplace_sum - laplace_point;
                for (unsigned int j = 0; j < dpc; ++j)
                  {
                    const std::size_t k = std::lower_bound(columns.begin(),
                                                           columns.end(),
                                                           cell_dofs[c][j]) -
                                          columns.begin();
                    std::array<double, 4> &entry = entries[k];
                    if (near)
                      {
                        corrected[k] = true;
                        entry[0] += exact_n[j];
                        entry[1] += exact_d[j];
                        entry[2] += exact_n[j] - point_n[j];
                        entry[3] += exact_d[j] - point_d[j];
                      }
                    else
                      {
                        entry[0] += point_n[j];
                        entry[1] += point_d[j];
                      }
                  }
              }
            for (std::size_t k = 0; k < columns.size(); ++k)
              {
                // The cells of i are near it: their entries are there
                // without the band as well.
                if (columns[k] == i)
                  {
                    result.diagonal_n[r] = entries[k][0];
                    result.diagonal_d[r] = entries[k][1];
                  }
                if (corrected[k])
                  {
                    block.columns.push_back(columns[k]);
                    block.neumann.push_back(entries[k][2]);
                    block.dirichlet.push_back(entries[k][3]);
                  }
                if (keep_band)
                  {
                    band_block.columns.push_back(columns[k]);
                    band_block.neumann.push_back(entries[k][0]);
                    band_block.dirichlet.push_back(entries[k][1]);
                  }
              }
            block.starts.push_back(block.columns.size());
            band_block.starts.push_back(band_block.columns.size());
          }
        // The copy takes no more than the entries.
        result.corrections = block;
        if (keep_band)
          result.band = band_block;
        const std::lock_guard<std::mutex> lock(results_mutex);
        results.push_back(std::move(result));
      }
    const std::lock_guard<std::mutex> lock(results_mutex);
    n_pairs += pairs;
    n_corrections += near_pairs;
  };
  {
    TaskCounter       counter(mpi_communicator);
    const std::size_t n_threads = MultithreadInfo::n_threads();
    for (std::size_t first = counter.next(n_threads); first < tasks.size();
         first             = counter.next(n_threads))
      parallel::apply_to_subranges(first,
                                   std::min(first + n_threads, tasks.size()),
                                   integrate,
                                   1);
  }
  n_band_pairs      = n_pairs;
  n_corrected_pairs = n_corrections;

  // Give the blocks to their owners.
  const unsigned int this_process =
    Utilities::MPI::this_mpi_process(mpi_communicator);
  const auto take = [&](BlockResult &result) {
    const std::size_t b   = tasks[result.task].second;
    const auto        row = b * rows_per_block;
    corrections.blocks[b] = std::move(result.corrections);
    if (keep_band)
      band.blocks[b] = std::move(result.band);
    std::copy(result.diagonal_n.begin(),
              result.diagonal_n.end(),
              diagonal_n.begin() + row);
    std::copy(result.diagonal_d.begin(),
              result.diagonal_d.end(),
              diagonal_d.begin() + row);
    std::copy(result.laplace_corrections.begin(),
              result.laplace_corrections.end(),
              laplace_corrections.begin() + row);
  };
  std::map<unsigned int, std::vector<char>> messages;
  for (BlockResult &result : results)
    {
      const unsigned int owner = tasks[result.task].first;
      if (owner == this_process)
        take(result);
      else
        {
          std::vector<char> &message = messages[owner];
          append(message, std::vector<std::size_t>{result.task});
          for (const NearRows::Block *block :
               {&result.corrections, &result.band})
            {
              append(message, block->starts);
              append(message, block->columns);
              append(message, block->neumann);
              append(message, block->dirichlet);
            }
          append(message, result.diagonal_n);
          append(message, result.diagonal_d);
          append(message, result.laplace_corrections);
          result = BlockResult();
        }
    }
  for (const auto &[sender, message] :
       Utilities::MPI::some_to_some(mpi_communicator, messages))
    for (std::size_t position = 0; position < message.size();)
      {
        BlockResult              result;
        std::vector<std::size_t> task;
        extract(message, position, task);
        result.task = task[0];
        for (NearRows::Block *block : {&result.corrections, &result.band})
          {
            extract(message, position, block->starts);
            extract(message, position, block->columns);
            extract(message, position, block->neumann);
            extract(message, position, block->dirichlet);
          }
        extract(message, position, result.diagonal_n);
        extract(message, position, result.diagonal_d);
        extract(message, position, result.laplace_corrections);
        take(result);
      }
  setup_near = seconds_since(start);

  if (laplace_sums)
    {
      for (std::size_t r = 0; r < own_rows.size(); ++r)
        laplace_row_sums(own_rows[r]) += laplace_corrections[r];
      laplace_row_sums.compress(VectorOperation::add);
    }
  time_products = 0;
  n_products    = 0;
}



CollocationFMMOperator::NearRow
CollocationFMMOperator::band_row(const types::global_dof_index i) const
{
  AssertThrow(has_band, ExcMessage("The near band has not been kept."));
  return band.row(own_dofs.index_within_set(i));
}



std::pair<double, double>
CollocationFMMOperator::diagonal(const types::global_dof_index i) const
{
  const auto r = own_dofs.index_within_set(i);
  return {diagonal_n[r], diagonal_d[r]};
}



void
CollocationFMMOperator::matrix_rows(
  const std::vector<types::global_dof_index> &indices,
  std::vector<double>                        &neumann,
  std::vector<double>                        &dirichlet,
  std::vector<double>                        &neumann_imag,
  std::vector<double>                        &dirichlet_imag,
  const bool                                  approximate) const
{
  const bool         helmholtz = wavenumber > 0.;
  const unsigned int dpc       = shape.n();
  const std::size_t  n_rows = indices.size(), size = n_rows * n_dofs;
  neumann.assign(size, 0.);
  dirichlet.assign(size, 0.);
  neumann_imag.assign(helmholtz ? size : 0, 0.);
  dirichlet_imag.assign(helmholtz ? size : 0, 0.);

  if (helmholtz || kappa > 0.)
    {
      // The rows over a cell: N, D and their imaginary parts.
      std::vector<double> cell_rows(4 * dpc);
      double *const       n = cell_rows.data();
      double *const d = n + dpc, *const n_imag = helmholtz ? d + dpc : nullptr,
                    *const d_imag = helmholtz ? d + 2 * dpc : nullptr;
      for (std::size_t r = 0; r < n_rows; ++r)
        for (unsigned int c = 0; c < cell_dofs.size(); ++c)
          {
            std::fill(cell_rows.begin(), cell_rows.end(), 0.);
            add_point_rows(
              c, points[n_sources + indices[r]], n, d, n_imag, d_imag);
            for (unsigned int j = 0; j < dpc; ++j)
              {
                const std::size_t k = r * n_dofs + cell_dofs[c][j];
                neumann[k] += n[j];
                dirichlet[k] += d[j];
                if (helmholtz)
                  {
                    neumann_imag[k] += n_imag[j];
                    dirichlet_imag[k] += d_imag[j];
                  }
              }
          }
    }
  else
    {
      // The kernels of add_point_rows(), 1 / (4 pi r) and its gradient, for
      // a group of rows at the same point of the quadrature.
      using Vectorized                     = VectorizedArray<double>;
      constexpr unsigned int         lanes = Vectorized::size();
      AlignedVector<Vectorized>      n(dpc), d(dpc);
      std::array<std::size_t, lanes> starts;
      const bool                     can_approximate =
        approximate && far_rule.n_points < n_q_points;
      for (std::size_t first = 0; first < n_rows; first += lanes)
        {
          const unsigned int n_filled =
            std::min<std::size_t>(lanes, n_rows - first);
          Point<3, Vectorized> x;
          for (unsigned int l = 0; l < lanes; ++l)
            {
              // The lanes without a row repeat the first one
              const std::size_t r = first + (l < n_filled ? l : 0);
              starts[l]           = r * n_dofs;
              for (unsigned int e = 0; e < 3; ++e)
                x[e][l] = points[n_sources + indices[r]][e];
            }
          for (unsigned int c = 0; c < cell_dofs.size(); ++c)
            {
              for (unsigned int j = 0; j < dpc; ++j)
                n[j] = d[j] = 0.;
              bool far = can_approximate;
              if (far)
                {
                  Vectorized distance2 = 0.;
                  for (unsigned int e = 0; e < 3; ++e)
                    {
                      const Vectorized R =
                        x[e] - Vectorized(cell_sizes[c].first[e]);
                      distance2 += R * R;
                    }
                  const double limit = 3 * cell_sizes[c].second;
                  for (unsigned int l = 0; l < lanes; ++l)
                    far = far && distance2[l] > limit * limit;
                }
              const unsigned int n_points =
                far ? far_rule.n_points : n_q_points;
              const std::size_t     first_point = std::size_t(c) * n_points;
              const Point<3> *const y =
                (far ? far_rule.points : points).data() + first_point;
              const Tensor<1, 3> *const normal =
                (far ? far_rule.normals : normals).data() + first_point;
              const double *const weight =
                (far ? far_rule.JxW : JxW).data() + first_point;
              const FullMatrix<double> &shapes = far ? far_rule.shape : shape;
              for (unsigned int q = 0; q < n_points; ++q)
                {
                  Vectorized r2 = 0., projection = 0.;
                  for (unsigned int e = 0; e < 3; ++e)
                    {
                      const Vectorized R = Vectorized(y[q][e]) - x[e];
                      r2 += R * R;
                      projection += R * normal[q][e];
                    }
                  // zero at the same point
                  const Vectorized inverse =
                    compare_and_apply_mask<SIMDComparison::less_than_or_equal>(
                      r2, Vectorized(same_point), Vectorized(0.), 1. / r2);
                  const Vectorized single =
                    (inverse_4pi * weight[q]) * (std::sqrt(r2) * inverse);
                  const Vectorized    dipole = -single * projection * inverse;
                  const double *const values = &shapes(q, 0);
                  for (unsigned int j = 0; j < dpc; ++j)
                    {
                      n[j] += dipole * values[j];
                      d[j] += single * values[j];
                    }
                }
              for (unsigned int j = 0; j < dpc; ++j)
                for (unsigned int l = 0; l < n_filled; ++l)
                  {
                    neumann[starts[l] + cell_dofs[c][j]] += n[j][l];
                    dirichlet[starts[l] + cell_dofs[c][j]] += d[j][l];
                  }
            }
        }
    }

  for (std::size_t r = 0; r < n_rows; ++r)
    {
      const NearRow near =
        corrections.row(own_dofs.index_within_set(indices[r]));
      for (unsigned int k = 0; k < near.columns.size(); ++k)
        {
          neumann[r * n_dofs + near.columns[k]] += near.neumann[k];
          dirichlet[r * n_dofs + near.columns[k]] += near.dirichlet[k];
        }
    }
}



void
CollocationFMMOperator::add_laplace_products(const unsigned int n_vectors,
                                             const std::vector<double> &phi,
                                             const std::vector<double> &dphi_dn,
                                             std::vector<double> &dst) const
{
  // The multipole method takes 1, 2, 4, 8 or 16 vectors, the last ones zero:
  // the charges are those of -dphi_dn, and the dipoles those of phi.
  std::vector<double> charges, dipoles, potentials;
  for (unsigned int first = 0; first < n_vectors;)
    {
      unsigned int width = 1;
      while (width < 16 && width < n_vectors - first)
        width *= 2;
      const unsigned int k = std::min(width, n_vectors - first);
      charges.assign(std::size_t(n_dofs) * width, 0.);
      dipoles.assign(charges.size(), 0.);
      for (std::size_t i = 0; i < n_dofs; ++i)
        for (unsigned int v = 0; v < k; ++v)
          {
            charges[i * width + v] = -dphi_dn[i * n_vectors + first + v];
            dipoles[i * width + v] = phi[i * n_vectors + first + v];
          }
      fmm.evaluate_nodal(width, charges, dipoles, potentials);
      for (std::size_t r = 0; r < own_dofs.n_elements(); ++r)
        for (unsigned int v = 0; v < k; ++v)
          dst[r * n_vectors + first + v] += potentials[r * width + v];
      first += k;
    }
}



void
CollocationFMMOperator::add_other_products(const unsigned int         n_vectors,
                                           const std::vector<double> &phi,
                                           const std::vector<double> &dphi_dn,
                                           std::vector<double>       &dst) const
{
  using complex = std::complex<double>;
  // The number types of the two kernels, and the vectors of one number.
  const auto add = [&](auto zero, const auto &evaluate) {
    using number                = decltype(zero);
    constexpr unsigned int size = std::is_same_v<number, complex> ? 2 : 1;
    AssertThrow(n_vectors % size == 0,
                ExcMessage("A real part without the imaginary one."));
    const unsigned int n_sets = n_vectors / size;
    const auto value = [&](const std::vector<double> &x, const std::size_t i) {
      if constexpr (size == 2)
        return complex(x[i], x[i + 1]);
      else
        return x[i];
    };
    // Up to four sets share the direct interactions.
    for (unsigned int first = 0; first < n_sets; first += 4)
      {
        const unsigned int               k = std::min(4u, n_sets - first);
        std::vector<std::vector<number>> charges(k,
                                                 std::vector<number>(n_sources +
                                                                     n_dofs)),
          potentials;
        std::vector<std::vector<Tensor<1, 3, number>>> dipoles(
          k, std::vector<Tensor<1, 3, number>>(n_sources + n_dofs));
        for (unsigned int s = 0; s < k; ++s)
          for (unsigned int c = 0; c < cell_dofs.size(); ++c)
            for (unsigned int q = 0; q < n_q_points; ++q)
              {
                const unsigned int p      = c * n_q_points + q;
                number             charge = 0., dipole = 0.;
                for (unsigned int j = 0; j < shape.n(); ++j)
                  {
                    const std::size_t i =
                      std::size_t(cell_dofs[c][j]) * n_vectors +
                      (first + s) * size;
                    charge += shape(q, j) * value(dphi_dn, i);
                    dipole += shape(q, j) * value(phi, i);
                  }
                charges[s][p] = -inverse_4pi * JxW[p] * charge;
                for (unsigned int d = 0; d < 3; ++d)
                  dipoles[s][p][d] =
                    inverse_4pi * JxW[p] * dipole * normals[p][d];
              }
        evaluate(charges, dipoles, potentials);
        for (unsigned int s = 0; s < k; ++s)
          {
            std::size_t place = (first + s) * size;
            for (const auto i : own_dofs)
              {
                const number potential = potentials[s][n_sources + i];
                if constexpr (size == 2)
                  {
                    dst[place] += potential.real();
                    dst[place + 1] += potential.imag();
                  }
                else
                  dst[place] += potential;
                place += n_vectors;
              }
          }
      }
  };
  if (wavenumber > 0.)
    add(complex(),
        [&](const auto &charges, const auto &dipoles, auto &potentials) {
          fmm.evaluate_complex_sets(charges, dipoles, potentials, true);
        });
  else
    add(0., [&](const auto &charges, const auto &dipoles, auto &potentials) {
      fmm.evaluate_combined_sets(charges, dipoles, potentials);
    });
}



void
CollocationFMMOperator::vmult(const unsigned int         n_vectors,
                              const std::vector<double> &phi,
                              const std::vector<double> &dphi_dn,
                              std::vector<double>       &dst) const
{
  AssertThrow(phi.size() == std::size_t(n_dofs) * n_vectors &&
                dphi_dn.size() == phi.size(),
              ExcDimensionMismatch(phi.size(), n_dofs * n_vectors));
  const auto start = std::chrono::steady_clock::now();
  // The near corrections, with the Helmholtz kernel those of its real part.
  dst.assign(own_dofs.n_elements() * n_vectors, 0.);
  for (std::size_t r = 0; r < own_dofs.n_elements(); ++r)
    {
      const NearRow row = corrections.row(r);
      double *const sum = &dst[r * n_vectors];
      for (unsigned int k = 0; k < row.columns.size(); ++k)
        {
          const double        n = row.neumann[k], d = row.dirichlet[k];
          const std::size_t   i = std::size_t(row.columns[k]) * n_vectors;
          const double *const u = &phi[i], *const w = &dphi_dn[i];
#pragma omp simd
          for (unsigned int v = 0; v < n_vectors; ++v)
            sum[v] += n * u[v] - d * w[v];
        }
    }
  if (kappa > 0. || wavenumber > 0.)
    add_other_products(n_vectors, phi, dphi_dn, dst);
  else
    add_laplace_products(n_vectors, phi, dphi_dn, dst);
  time_products += seconds_since(start);
  n_products += n_vectors;
}



void
CollocationFMMOperator::vmult(
  TrilinosWrappers::MPI::Vector       &dst,
  const TrilinosWrappers::MPI::Vector &phi,
  const TrilinosWrappers::MPI::Vector &dphi_dn) const
{
  vmult({&dst}, {&phi}, {&dphi_dn});
}



void
CollocationFMMOperator::vmult(
  const std::vector<TrilinosWrappers::MPI::Vector *>       &dst,
  const std::vector<const TrilinosWrappers::MPI::Vector *> &phi,
  const std::vector<const TrilinosWrappers::MPI::Vector *> &dphi_dn) const
{
  const unsigned int k = dst.size();
  AssertThrow(phi.size() == k && dphi_dn.size() == k,
              ExcDimensionMismatch(phi.size(), k));
  std::vector<double> phi_all(std::size_t(n_dofs) * k),
    dphi_dn_all(phi_all.size()), products;
  for (unsigned int v = 0; v < k; ++v)
    {
      const Vector<double> values(*phi[v]), derivatives(*dphi_dn[v]);
      for (std::size_t i = 0; i < n_dofs; ++i)
        {
          phi_all[i * k + v]     = values[i];
          dphi_dn_all[i * k + v] = derivatives[i];
        }
    }
  vmult(k, phi_all, dphi_dn_all, products);
  for (unsigned int v = 0; v < k; ++v)
    {
      std::size_t r = 0;
      for (const auto i : own_dofs)
        (*dst[v])(i) = products[k * r++ + v];
      dst[v]->compress(VectorOperation::insert);
    }
}



void
CollocationFMMOperator::vmult_complex(
  TrilinosWrappers::MPI::Vector       &dst,
  TrilinosWrappers::MPI::Vector       &dst_imag,
  const TrilinosWrappers::MPI::Vector &phi,
  const TrilinosWrappers::MPI::Vector &phi_imag,
  const TrilinosWrappers::MPI::Vector &dphi_dn,
  const TrilinosWrappers::MPI::Vector &dphi_dn_imag) const
{
  AssertThrow(wavenumber > 0.,
              ExcMessage("The complex product is that of the Helmholtz "
                         "kernel."));
  vmult({&dst, &dst_imag}, {&phi, &phi_imag}, {&dphi_dn, &dphi_dn_imag});
}



void
CollocationFMMOperator::print_statistics(std::ostream &out) const
{
  const double pairs =
    Utilities::MPI::sum(static_cast<double>(n_band_pairs), mpi_communicator);
  const double corrected =
    Utilities::MPI::sum(static_cast<double>(n_corrected_pairs),
                        mpi_communicator);
  const double near_memory =
    Utilities::MPI::sum(static_cast<double>(corrections.memory_consumption() +
                                            band.memory_consumption()),
                        mpi_communicator);
  const double near_time = Utilities::MPI::max(setup_near, mpi_communicator);
  const double jump_time = Utilities::MPI::max(setup_jump, mpi_communicator);
  const double product_time =
    Utilities::MPI::max(time_products, mpi_communicator);
  fmm.print_statistics(out);
  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    out << "  collocation FMM: " << n_sources << " quadrature points, "
        << n_dofs << " support points; " << pairs
        << " pairs of a support point and a cell in the near band, of which "
        << corrected << " corrected, " << 1e-9 * near_memory
        << " GB for the corrections" << (has_band ? " and the band" : "")
        << "; setup: geometry " << setup_geometry << " s, tree " << setup_tree
        << " s, near field " << near_time << " s (slowest process)"
        << (laplace_row_sums.size() > 0 ?
              ", jump coefficient " + std::to_string(jump_time) + " s" :
              std::string())
        << "; " << n_products << " products, "
        << (n_products > 0 ? product_time / n_products : 0.)
        << " s each (slowest process)" << std::endl;
}
