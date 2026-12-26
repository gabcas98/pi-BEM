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

#ifndef collocation_fmm_operator_h
#define collocation_fmm_operator_h

#include <deal.II/base/array_view.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/quadrature.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <functional>
#include <iosfwd>
#include <vector>

#include "laplace_fmm.h"

using namespace dealii;

/**
 * The matrices of the collocation method in 3D, of the Laplace or of the
 * screened kernel, applied without forming them: the double layer N phi
 * and the single layer D dphi_dn at the support points of the degrees of
 * freedom, the products of the matrices of BEMProblem::assemble_system()
 * up to the truncation of the fast multipole method.
 *
 * On a cell far from a support point the dense assembly takes the regular
 * rule of the cell, so that its sum over these cells is a sum over the
 * quadrature points of all cells, which LaplaceFMM evaluates with the
 * support points as its only targets: the dipoles w_q phi(y_q) n_q / 4 pi
 * give N phi, whose kernel (x - y) . n_y / (4 pi |x - y|^3) is that of the
 * dense assembly, and the charges w_q dphi_dn(y_q) / 4 pi give D dphi_dn.
 * The collocation takes only N phi - D dphi_dn, so that the dipoles and the
 * charges, negated, share one evaluation.
 * On the cells where the dense assembly takes the singular or the
 * quasi-singular rule, its rows enter as sparse corrections: the rows of
 * that rule minus those of the regular rule, which the multipole method
 * has included for them.
 *
 * The near band holds, for every support point, the rows on all cells
 * within the reach of the quasi-singular rule, those of the rule the dense
 * assembly takes; the preconditioner of the collocation system is built on
 * it. It is two to three times larger than the corrections, and is kept only on
 * request: a preconditioner that takes whole rows, by matrix_rows(), or the
 * diagonal does without it.
 *
 * For the screened and the Helmholtz kernel the setup also sums the rows of
 * the double layer of the Laplace kernel with the same rules, the
 * corrections and one evaluation of the multipole method of the Laplace
 * kernel: minus these sums is the jump coefficient consistent with the
 * rules, which the other kernels, of the same singular part, take.
 *
 * Every process evaluates the sources on all cells, as the multipole
 * method needs, and holds the corrections and the band of its own rows.
 */
class CollocationFMMOperator
{
public:
  using CellIterator = DoFHandler<2, 3>::active_cell_iterator;

  /// A row of the near field: its columns, in ascending order, and the
  /// entries of N and of D.
  struct NearRow
  {
    ArrayView<const unsigned int> columns;
    ArrayView<const double>       neumann, dirichlet;
  };

  /// The rows of the dense assembly at the support point of i on a cell,
  /// for the cells within the reach of the quasi-singular rule: true, with
  /// the rows, if they are those of the singular or of the quasi-singular
  /// rule, and in laplace_neumann_sum the sum of the row of the double
  /// layer of the Laplace kernel with that rule; false if they are those of
  /// the regular rule, which it need not fill.
  using RowIntegrator =
    std::function<bool(const CellIterator                         &cell,
                       const std::vector<types::global_dof_index> &dofs,
                       const types::global_dof_index               i,
                       Vector<double>                             &neumann_row,
                       Vector<double> &dirichlet_row,
                       double         &laplace_neumann_sum)>;

  explicit CollocationFMMOperator(const MPI_Comm comm);

  /**
   * Compute the geometry at the points of the regular rule of every cell,
   * build the multipole tree of these points and of the support points,
   * and integrate the corrections and the band of the rows of this
   * process: the cells within near_ratio + 1 diameters of a support point
   * from the centre of the cell are offered to rows. The band is kept if
   * keep_band is true. Collective.
   */
  void
  reinit(const DoFHandler<2, 3>           &dof_handler,
         const Mapping<2, 3>              &mapping,
         const Quadrature<2>              &quadrature,
         const std::vector<Point<3>>      &support_points,
         const IndexSet                   &locally_owned_dofs,
         const double                      near_ratio,
         const RowIntegrator              &rows,
         const LaplaceFMM::AdditionalData &fmm_data,
         const bool                        keep_band = true);

  /// dst = N phi - D dphi_dn on the own rows, the combination that the
  /// collocation system and its right-hand side take, in one evaluation of
  /// the charges and the dipoles together; collective.
  void
  vmult(TrilinosWrappers::MPI::Vector       &dst,
        const TrilinosWrappers::MPI::Vector &phi,
        const TrilinosWrappers::MPI::Vector &dphi_dn) const;

  /// The same for some pairs at once, dst[s] = N phi[s] - D dphi_dn[s], such
  /// as the real and the imaginary part of a complex problem.
  void
  vmult(
    const std::vector<TrilinosWrappers::MPI::Vector *>       &dst,
    const std::vector<const TrilinosWrappers::MPI::Vector *> &phi,
    const std::vector<const TrilinosWrappers::MPI::Vector *> &dphi_dn) const;

  /**
   * The Helmholtz kernel (LaplaceFMM::AdditionalData::wavenumber): dst +
   * i dst_imag = N (phi + i phi_imag) - D (dphi_dn + i dphi_dn_imag), with
   * the complex matrices of the kernel exp(i k r) / (4 pi r). The near
   * corrections, and the band, are those of its real part, singular: the
   * dense assembly integrates the imaginary part, analytic, with the
   * regular rule on every cell, as the point sums do. Collective.
   */
  void
  vmult_complex(TrilinosWrappers::MPI::Vector       &dst,
                TrilinosWrappers::MPI::Vector       &dst_imag,
                const TrilinosWrappers::MPI::Vector &phi,
                const TrilinosWrappers::MPI::Vector &phi_imag,
                const TrilinosWrappers::MPI::Vector &dphi_dn,
                const TrilinosWrappers::MPI::Vector &dphi_dn_imag) const;

  /**
   * The product of the functions above for n_vectors pairs, on arrays: the
   * values of phi and dphi_dn at all degrees of freedom, whole on every
   * process, and in dst those of the own rows, in ascending order. The values
   * of the vectors are side by side: that of the vector v at the entry i is at
   * i * n_vectors + v. With the Helmholtz kernel the vectors are the real and
   * the imaginary parts, one after the other. Collective.
   *
   * Sixteen vectors of the Laplace kernel take the time of four: a block
   * solver, or right-hand sides that share the matrix, should come here with
   * all of them.
   */
  void
  vmult(const unsigned int         n_vectors,
        const std::vector<double> &phi,
        const std::vector<double> &dphi_dn,
        std::vector<double>       &dst) const;

  /// The own row of i on the near band, if reinit() has kept it.
  NearRow
  band_row(const types::global_dof_index i) const;

  /// The diagonal entries of N and of D on the own row of i, with or
  /// without the band.
  std::pair<double, double>
  diagonal(const types::global_dof_index i) const;

  /**
   * The whole own rows of N and of D with these indices, those of the
   * products but for the truncation of the expansions: the regular rule on
   * all cells, plus the corrections. The rows are one after the other, each
   * on all degrees of freedom; the arrays of the imaginary parts are left
   * empty unless the kernel is that of Helmholtz. They cost one kernel for
   * every row and quadrature point, on this process alone, and those of the
   * Laplace kernel come in groups of the width of the vectorization: better
   * a multiple of it at once, of points near each other.
   *
   * With approximate, for a preconditioner, the Laplace kernel is integrated
   * with a rule of fewer points, one more than the degree in each direction,
   * on the cells at more than three diameters from the point.
   */
  void
  matrix_rows(const std::vector<types::global_dof_index> &indices,
              std::vector<double>                        &neumann,
              std::vector<double>                        &dirichlet,
              std::vector<double>                        &neumann_imag,
              std::vector<double>                        &dirichlet_imag,
              const bool approximate = false) const;

  /// The row sums of the double layer of the Laplace kernel with the rules
  /// of the operator, on the own rows, for the screened and the Helmholtz
  /// kernel; empty for the Laplace kernel, whose own products give them.
  const TrilinosWrappers::MPI::Vector &
  laplace_neumann_row_sums() const
  {
    return laplace_row_sums;
  }

  /// Sizes, memory of the near field, times of the setup and mean time of a
  /// product; collective.
  void
  print_statistics(std::ostream &out) const;

private:
  /// Sparse rows of N and of D on the same columns, for consecutive own
  /// rows. In blocks of rows, each allocated once and at its size: arrays of
  /// all rows would grow, and hold their entries twice while they do.
  struct NearRows
  {
    struct Block
    {
      /// The first entry of every row, and the end of the last one.
      std::vector<std::size_t>  starts;
      std::vector<unsigned int> columns;
      std::vector<double>       neumann, dirichlet;
    };

    static constexpr unsigned int rows_per_block = 32;

    std::vector<Block> blocks;

    NearRow
    row(const std::size_t r) const;

    /// In bytes.
    std::size_t
    memory_consumption() const;
  };

  /// Add the rows over a cell of the regular rule at x, the terms of the
  /// point sums, to four arrays of the size of its degrees of freedom; those
  /// of the imaginary parts are taken for the Helmholtz kernel and may be
  /// null. Return the row sum of the double layer of the Laplace kernel.
  double
  add_point_rows(const unsigned int cell,
                 const Point<3>    &x,
                 double            *neumann,
                 double            *dirichlet,
                 double            *neumann_imag,
                 double            *dirichlet_imag) const;

  /// The point sums of the product, added to dst: of the Laplace kernel, and
  /// of the other two.
  void
  add_laplace_products(const unsigned int         n_vectors,
                       const std::vector<double> &phi,
                       const std::vector<double> &dphi_dn,
                       std::vector<double>       &dst) const;

  void
  add_other_products(const unsigned int         n_vectors,
                     const std::vector<double> &phi,
                     const std::vector<double> &dphi_dn,
                     std::vector<double>       &dst) const;

  MPI_Comm mpi_communicator;

  types::global_dof_index n_dofs     = 0;
  unsigned int            n_q_points = 0;
  unsigned int            n_sources  = 0;
  /// The wavenumber of the Helmholtz kernel and the coefficient of the
  /// screened kernel, zero for the others.
  double wavenumber = 0., kappa = 0.;

  /// The degrees of freedom of every cell.
  std::vector<std::vector<types::global_dof_index>> cell_dofs;
  /// Weights and normals at the quadrature points, cell by cell.
  std::vector<double>       JxW;
  std::vector<Tensor<1, 3>> normals;
  /// Shape values at the reference quadrature points, shape(q, j), and their
  /// sums over j.
  FullMatrix<double>  shape;
  std::vector<double> shape_sums;

  /// A rule on all cells: the points, the weights and the normals, cell by
  /// cell, and the shape values at the reference points.
  struct Rule
  {
    unsigned int              n_points = 0;
    std::vector<Point<3>>     points;
    std::vector<double>       JxW;
    std::vector<Tensor<1, 3>> normals;
    FullMatrix<double>        shape;
  };
  /// That of the cells far from the point of an approximate row, and the
  /// centre and the diameter of the cells.
  Rule                                     far_rule;
  std::vector<std::pair<Point<3>, double>> cell_sizes;

  /// The quadrature points, then the support points as the targets.
  std::vector<Point<3>> points;
  LaplaceFMM            fmm;

  /// The corrections of the near pairs of the own rows, the near band if it
  /// is kept, and the diagonal of N and D.
  IndexSet            own_dofs;
  NearRows            corrections, band;
  bool                has_band = false;
  std::vector<double> diagonal_n, diagonal_d;

  /// See laplace_neumann_row_sums().
  TrilinosWrappers::MPI::Vector laplace_row_sums;

  unsigned long n_band_pairs = 0, n_corrected_pairs = 0;
  double setup_geometry = 0, setup_tree = 0, setup_near = 0, setup_jump = 0;
  mutable double       time_products = 0;
  mutable unsigned int n_products    = 0;
};

#endif
