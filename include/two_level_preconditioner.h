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

#ifndef two_level_preconditioner_h
#define two_level_preconditioner_h

#include <deal.II/base/index_set.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/trilinos_parallel_block_vector.h>

#include <array>
#include <complex>
#include <functional>
#include <utility>
#include <vector>

#include "dense_complex_lu.h"

using namespace dealii;

/**
 * A two-level preconditioner of the complex collocation system through the
 * FMM, for elements of degree two and more.
 *
 * The coarse unknowns are the nodes at the vertices of the cells, a quarter
 * of all at degree 2 and a ninth at degree 3, and those that the caller adds
 * to them. The other nodes are interpolated from the vertices of their cell
 * (P); the equations of the coarse nodes on these functions are a dense
 * matrix of the size of the coarse unknowns, A_c = R A P, with R the values
 * at the coarse nodes. DenseComplexLU factorizes it. The system is of the
 * second kind: on what the interpolation leaves out, which oscillates from
 * node to node, it acts nearly as its diagonal, whose inverse is S. A vector
 * r becomes
 *
 *   z = P A_c^-1 R r + S (r - P R r).
 *
 * The memory is that of A_c, 1/16 of the matrix at degree 2 and 1/81 at
 * degree 3 without additional nodes; at degree 1 all nodes are at vertices,
 * and the preconditioner is the dense LU of the whole system.
 *
 * The diagonal is not enough where a large coefficient multiplies the
 * integral of the single layer, nor on a node whose equation is that of a
 * constraint: these are the nodes to be added.
 */
class TwoLevelPreconditioner
{
public:
  /// Fill the row of the system of the own index i, of the size of all
  /// degrees of freedom and set to zero.
  using RowFunction = DenseComplexLU::RowFunction;

  /// The diagonal entry of the row of the own index i.
  using DiagonalFunction =
    std::function<std::complex<double>(const types::global_dof_index i)>;

  explicit TwoLevelPreconditioner(const MPI_Comm comm);

  /**
   * Take as coarse the nodes at the vertices and those with a true entry in
   * additional_nodes, the same on every process, and factorize the coarse
   * matrix; row is called for the own coarse nodes, diagonal for the other
   * own ones. Throws if the element has no nodes at the vertices.
   * Collective.
   */
  void
  initialize(const DoFHandler<2, 3>  &dof_handler,
             const std::vector<bool> &additional_nodes,
             const IndexSet          &owned_rows,
             const bool               single_precision,
             const RowFunction       &row,
             const DiagonalFunction  &diagonal);

  /// Free the factors.
  void
  clear();

  bool
  is_initialized() const
  {
    return lu.is_factorized();
  }

  /// Block 0 is the real part, block 1 the imaginary part. Collective.
  void
  vmult(TrilinosWrappers::MPI::BlockVector       &dst,
        const TrilinosWrappers::MPI::BlockVector &src) const;

  /// The number of coarse unknowns.
  types::global_dof_index
  n_coarse() const
  {
    return coarse_nodes.size();
  }

  /// The memory of the factors on all processes, in bytes. Collective.
  double
  memory_consumption() const
  {
    return lu.memory_consumption();
  }

private:
  /// The value at the node i of the interpolation of coarse values.
  std::complex<double>
  interpolate(const std::vector<std::complex<double>> &coarse_values,
              const types::global_dof_index            i) const
  {
    std::complex<double> value = 0.;
    for (const auto &[c, weight] : interpolation[i])
      value += weight * coarse_values[c];
    return value;
  }

  DenseComplexLU lu;

  /// The nodes of the coarse unknowns.
  std::vector<types::global_dof_index> coarse_nodes;

  /// The rows of P: for every node, coarse unknowns and their weights; a
  /// coarse node has itself, and the rest of zero weight.
  std::vector<std::array<std::pair<unsigned int, double>, 4>> interpolation;

  std::vector<types::global_dof_index> own_nodes;

  /// Of the own nodes; zero for the coarse ones, where r - P R r is zero.
  std::vector<std::complex<double>> inverse_diagonal;
};

#endif
