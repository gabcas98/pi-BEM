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

#include "../include/two_level_preconditioner.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>

#include <deal.II/fe/fe.h>

#include <deal.II/lac/vector.h>

#include <algorithm>

TwoLevelPreconditioner::TwoLevelPreconditioner(const MPI_Comm comm)
  : lu(comm)
{}



void
TwoLevelPreconditioner::clear()
{
  lu.clear();
  coarse_nodes.clear();
  interpolation.clear();
  own_nodes.clear();
  inverse_diagonal.clear();
}



void
TwoLevelPreconditioner::initialize(const DoFHandler<2, 3>  &dof_handler,
                                   const std::vector<bool> &additional_nodes,
                                   const IndexSet          &owned_rows,
                                   const bool               single_precision,
                                   const RowFunction       &row,
                                   const DiagonalFunction  &diagonal)
{
  using complex                            = std::complex<double>;
  constexpr unsigned int        n_vertices = GeometryInfo<2>::vertices_per_cell;
  const auto                   &fe         = dof_handler.get_fe();
  const unsigned int            dpc        = fe.dofs_per_cell;
  const types::global_dof_index n_dofs     = dof_handler.n_dofs();
  AssertDimension(additional_nodes.size(), n_dofs);

  // The nodes of the element at the vertices, and the values at all of its
  // nodes of the bilinear functions of the vertices.
  AssertThrow(fe.has_support_points(),
              ExcMessage("The two-level preconditioner needs an element with "
                         "support points."));
  std::array<unsigned int, n_vertices>        vertex_nodes;
  std::vector<std::array<double, n_vertices>> weights(dpc);
  vertex_nodes.fill(numbers::invalid_unsigned_int);
  for (unsigned int j = 0; j < dpc; ++j)
    for (unsigned int v = 0; v < n_vertices; ++v)
      {
        const Point<2> x = fe.unit_support_point(j);
        weights[j][v]    = GeometryInfo<2>::d_linear_shape_function(x, v);
        if (x.distance(GeometryInfo<2>::unit_cell_vertex(v)) < 1e-10)
          vertex_nodes[v] = j;
      }
  for (const unsigned int j : vertex_nodes)
    AssertThrow(j != numbers::invalid_unsigned_int,
                ExcMessage("The two-level preconditioner needs an element "
                           "with nodes at the vertices of the cells."));

  // The coarse unknowns, in the order of their nodes.
  std::vector<bool>                    coarse(additional_nodes);
  std::vector<types::global_dof_index> dofs(dpc);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(dofs);
      for (const unsigned int j : vertex_nodes)
        coarse[dofs[j]] = true;
    }
  coarse_nodes.clear();
  std::vector<unsigned int> coarse_index(n_dofs, numbers::invalid_unsigned_int);
  for (types::global_dof_index i = 0; i < n_dofs; ++i)
    if (coarse[i])
      {
        coarse_index[i] = coarse_nodes.size();
        coarse_nodes.push_back(i);
      }

  // The interpolation. A node on an edge takes the same weights from both
  // cells, which share its end points.
  interpolation.assign(n_dofs, {});
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(dofs);
      for (unsigned int j = 0; j < dpc; ++j)
        if (coarse[dofs[j]])
          interpolation[dofs[j]][0] = {coarse_index[dofs[j]], 1.};
        else
          for (unsigned int v = 0; v < n_vertices; ++v)
            interpolation[dofs[j]][v] = {coarse_index[dofs[vertex_nodes[v]]],
                                         weights[j][v]};
    }

  own_nodes = owned_rows.get_index_vector();
  inverse_diagonal.assign(own_nodes.size(), 0.);
  IndexSet own_coarse(coarse_nodes.size());
  for (std::size_t k = 0; k < own_nodes.size(); ++k)
    if (coarse[own_nodes[k]])
      own_coarse.add_index(coarse_index[own_nodes[k]]);
    else
      inverse_diagonal[k] = 1. / diagonal(own_nodes[k]);
  own_coarse.compress();

  std::vector<complex> fine_row(n_dofs);
  lu.factorize(own_coarse,
               single_precision,
               [&](const types::global_dof_index c,
                   std::vector<complex>         &coarse_row) {
                 std::fill(fine_row.begin(), fine_row.end(), complex());
                 row(coarse_nodes[c], fine_row);
                 for (types::global_dof_index j = 0; j < n_dofs; ++j)
                   for (const auto &[d, weight] : interpolation[j])
                     coarse_row[d] += weight * fine_row[j];
               });
}



void
TwoLevelPreconditioner::vmult(
  TrilinosWrappers::MPI::BlockVector       &dst,
  const TrilinosWrappers::MPI::BlockVector &src) const
{
  using complex = std::complex<double>;
  const Vector<double> real(src.block(0)), imaginary(src.block(1));
  std::vector<complex> restricted(coarse_nodes.size());
  for (std::size_t c = 0; c < restricted.size(); ++c)
    restricted[c] = complex(real[coarse_nodes[c]], imaginary[coarse_nodes[c]]);
  std::vector<complex> correction(restricted);
  lu.solve(correction);

  for (std::size_t k = 0; k < own_nodes.size(); ++k)
    {
      const types::global_dof_index i = own_nodes[k];
      const complex                 value =
        interpolate(correction, i) +
        inverse_diagonal[k] *
          (complex(real[i], imaginary[i]) - interpolate(restricted, i));
      dst.block(0)(i) = value.real();
      dst.block(1)(i) = value.imag();
    }
  dst.compress(VectorOperation::insert);
}
