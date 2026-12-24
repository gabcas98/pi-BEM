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

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parallel.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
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
  // again, then copied at their size.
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
  std::vector<unsigned long> block_pairs(n_blocks, 0),
    block_corrections(n_blocks, 0);
  // The corrections of the near pairs of the row sums of the Laplace
  // kernel.
  std::vector<double> laplace_corrections(laplace_sums ? own_rows.size() : 0,
                                          0.);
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
    for (std::size_t b = begin; b < end; ++b)
      {
        for (NearRows::Block *rows_of : {&block, &band_block})
          {
            rows_of->starts.assign(1, 0);
            rows_of->columns.clear();
            rows_of->neumann.clear();
            rows_of->dirichlet.clear();
          }
        for (std::size_t r = b * rows_per_block;
             r < std::min((b + 1) * rows_per_block, own_rows.size());
             ++r)
          {
            const types::global_dof_index i = own_rows[r];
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
                ++block_pairs[b];
                block_corrections[b] += near;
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
                if (laplace_sums && near)
                  laplace_corrections[r] += laplace_sum - laplace_point;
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
                    diagonal_n[r] = entries[k][0];
                    diagonal_d[r] = entries[k][1];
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
        corrections.blocks[b] = block;
        if (keep_band)
          band.blocks[b] = band_block;
      }
  };
  parallel::apply_to_subranges(std::size_t(0), n_blocks, integrate, 1);
  n_band_pairs = std::accumulate(block_pairs.begin(), block_pairs.end(), 0ul);
  n_corrected_pairs =
    std::accumulate(block_corrections.begin(), block_corrections.end(), 0ul);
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
CollocationFMMOperator::matrix_row(const types::global_dof_index i,
                                   std::vector<double>          &neumann,
                                   std::vector<double>          &dirichlet,
                                   std::vector<double>          &neumann_imag,
                                   std::vector<double> &dirichlet_imag) const
{
  const bool         helmholtz = wavenumber > 0.;
  const unsigned int dpc       = shape.n();
  neumann.assign(n_dofs, 0.);
  dirichlet.assign(n_dofs, 0.);
  neumann_imag.assign(helmholtz ? n_dofs : 0, 0.);
  dirichlet_imag.assign(helmholtz ? n_dofs : 0, 0.);
  // The rows over a cell: N, D and their imaginary parts.
  std::vector<double> cell_rows(4 * dpc);
  double *const       n = cell_rows.data();
  double *const d = n + dpc, *const n_imag = helmholtz ? d + dpc : nullptr,
                *const d_imag = helmholtz ? d + 2 * dpc : nullptr;
  for (unsigned int c = 0; c < cell_dofs.size(); ++c)
    {
      std::fill(cell_rows.begin(), cell_rows.end(), 0.);
      add_point_rows(c, points[n_sources + i], n, d, n_imag, d_imag);
      for (unsigned int j = 0; j < dpc; ++j)
        {
          neumann[cell_dofs[c][j]] += n[j];
          dirichlet[cell_dofs[c][j]] += d[j];
        }
      if (helmholtz)
        for (unsigned int j = 0; j < dpc; ++j)
          {
            neumann_imag[cell_dofs[c][j]] += n_imag[j];
            dirichlet_imag[cell_dofs[c][j]] += d_imag[j];
          }
    }
  const NearRow near = corrections.row(own_dofs.index_within_set(i));
  for (unsigned int k = 0; k < near.columns.size(); ++k)
    {
      neumann[near.columns[k]] += near.neumann[k];
      dirichlet[near.columns[k]] += near.dirichlet[k];
    }
}



std::vector<double>
CollocationFMMOperator::near_products(const Vector<double> &phi,
                                      const Vector<double> &dphi_dn) const
{
  std::vector<double> products(own_dofs.n_elements());
  parallel::apply_to_subranges(
    std::size_t(0),
    products.size(),
    [&](const std::size_t begin, const std::size_t end) {
      for (std::size_t r = begin; r < end; ++r)
        {
          const NearRow row = corrections.row(r);
          double        sum = 0;
          for (unsigned int k = 0; k < row.columns.size(); ++k)
            sum += row.neumann[k] * phi[row.columns[k]] -
                   row.dirichlet[k] * dphi_dn[row.columns[k]];
          products[r] = sum;
        }
    },
    NearRows::rows_per_block);
  return products;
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
  const auto start = std::chrono::steady_clock::now();
  // The sources on all cells, from the values on all degrees of freedom:
  // the dipoles of phi and the charges of -dphi_dn.
  const unsigned int                     dpc = shape.n();
  std::vector<std::vector<double>>       charges(k), potentials;
  std::vector<std::vector<Tensor<1, 3>>> dipoles(k);
  std::vector<std::vector<double>>       near(k);
  for (unsigned int s = 0; s < k; ++s)
    {
      const Vector<double> phi_all(*phi[s]), dphi_dn_all(*dphi_dn[s]);
      near[s] = near_products(phi_all, dphi_dn_all);
      charges[s].assign(n_sources + n_dofs, 0.);
      dipoles[s].assign(n_sources + n_dofs, Tensor<1, 3>());
      for (unsigned int c = 0; c < cell_dofs.size(); ++c)
        for (unsigned int q = 0; q < n_q_points; ++q)
          {
            const unsigned int p     = c * n_q_points + q;
            double             value = 0, normal_derivative = 0;
            for (unsigned int j = 0; j < dpc; ++j)
              {
                value += shape(q, j) * phi_all[cell_dofs[c][j]];
                normal_derivative += shape(q, j) * dphi_dn_all[cell_dofs[c][j]];
              }
            charges[s][p] = -inverse_4pi * JxW[p] * normal_derivative;
            dipoles[s][p] = inverse_4pi * JxW[p] * value * normals[p];
          }
    }
  fmm.evaluate_combined_sets(charges, dipoles, potentials);

  for (unsigned int s = 0; s < k; ++s)
    {
      std::size_t r = 0;
      for (const auto i : own_dofs)
        (*dst[s])(i) = near[s][r++] + potentials[s][n_sources + i];
      dst[s]->compress(VectorOperation::insert);
    }
  time_products += seconds_since(start);
  n_products += k;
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
  using complex = std::complex<double>;
  AssertThrow(wavenumber > 0.,
              ExcMessage("The complex product is that of the Helmholtz "
                         "kernel."));
  const auto start = std::chrono::steady_clock::now();
  // The complex sources on all cells: the dipoles of phi and the charges
  // of -dphi_dn, one set.
  const unsigned int   dpc = shape.n();
  const Vector<double> phi_all(phi), phi_all_imag(phi_imag),
    dphi_dn_all(dphi_dn), dphi_dn_all_imag(dphi_dn_imag);
  std::vector<std::vector<complex>>               charges(1), potentials;
  std::vector<std::vector<Tensor<1, 3, complex>>> dipoles(1);
  charges[0].assign(n_sources + n_dofs, 0.);
  dipoles[0].assign(n_sources + n_dofs, Tensor<1, 3, complex>());
  for (unsigned int c = 0; c < cell_dofs.size(); ++c)
    for (unsigned int q = 0; q < n_q_points; ++q)
      {
        const unsigned int p     = c * n_q_points + q;
        complex            value = 0, normal_derivative = 0;
        for (unsigned int j = 0; j < dpc; ++j)
          {
            const auto i = cell_dofs[c][j];
            value += shape(q, j) * complex(phi_all[i], phi_all_imag[i]);
            normal_derivative +=
              shape(q, j) * complex(dphi_dn_all[i], dphi_dn_all_imag[i]);
          }
        charges[0][p] = -inverse_4pi * JxW[p] * normal_derivative;
        for (unsigned int d = 0; d < 3; ++d)
          dipoles[0][p][d] = inverse_4pi * JxW[p] * value * normals[p][d];
      }
  fmm.evaluate_complex_sets(charges, dipoles, potentials, true);

  // The near corrections are those of the real part of the kernel, real.
  const std::vector<double> near = near_products(phi_all, dphi_dn_all);
  const std::vector<double> near_imag =
    near_products(phi_all_imag, dphi_dn_all_imag);
  std::size_t r = 0;
  for (const auto i : own_dofs)
    {
      dst(i)      = near[r] + potentials[0][n_sources + i].real();
      dst_imag(i) = near_imag[r] + potentials[0][n_sources + i].imag();
      ++r;
    }
  dst.compress(VectorOperation::insert);
  dst_imag.compress(VectorOperation::insert);
  time_products += seconds_since(start);
  n_products += 2;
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
