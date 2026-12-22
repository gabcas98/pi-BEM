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

#ifndef collocation_panels_h
#define collocation_panels_h

#include <deal.II/base/point.h>
#include <deal.II/base/quadrature.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <map>
#include <memory>
#include <shared_mutex>
#include <utility>
#include <vector>

using namespace dealii;

/**
 * The integrals of the collocation rows over the cells of a surface in 3D,
 * from the polynomial map of every cell and the tensor Lagrange basis of the
 * element, without FEValues.
 *
 * The singular and the quasi-singular rules have other points for every pair
 * of a support point and a cell, and at every order of the adaptive
 * quadrature. FEValues tabulates at these points the shape functions of the
 * mapping and of the element one polynomial at a time, which took most of
 * the time of the assembly. Here the points go through TensorMapKernel and
 * the one-dimensional bases, in loops that vectorize, and nothing but the
 * reference rules is stored.
 *
 * The map of a cell is interpolated at the Gauss-Lobatto nodes of its degree
 * and compared with the one of the library, as the light geometry of
 * GalerkinPanelPairIntegrator: a mapping that is not a polynomial of that
 * degree, or an element that is not a tensor Lagrange basis, leaves the
 * object unavailable.
 */
class CollocationPanels
{
public:
  enum class Kernel
  {
    laplace,
    screened,
    helmholtz
  };

  /// The points of a rule on a cell, in structure-of-arrays form: the
  /// positions, the normals and the measure times the weights, and the
  /// shape functions, shape[j * size + q].
  struct Rule
  {
    unsigned int        size = 0;
    std::vector<double> x, y, z, normal_x, normal_y, normal_z, JxW, shape;

    void
    resize(const unsigned int n_points, const unsigned int n_shapes);
  };

  /**
   * Set up the cells of the DoFHandler. The mapping is a polynomial of the
   * given degree in each direction, zero if it is not one; the parameter is
   * the screening kappa or the wavenumber of the kernel. Returns whether the
   * object is available.
   */
  bool
  reinit(const DoFHandler<2, 3> &dof_handler,
         const Mapping<2, 3>    &mapping,
         const unsigned int      mapping_degree,
         const Kernel            kernel,
         const double            parameter);

  void
  clear();

  bool
  is_available() const
  {
    return !cells.empty();
  }

  /// The centre and the diameter of a cell, by its active index.
  const Point<3> &
  center(const unsigned int cell) const
  {
    return cells[cell].center;
  }

  double
  diameter(const unsigned int cell) const
  {
    return cells[cell].diameter;
  }

  /// The position of a reference point of a cell.
  Point<3>
  position(const unsigned int cell, const Point<2> &reference) const;

  /// The reference point of the cell closest to x, and its distance, by the
  /// search of QuasiSingularKernelIntegral.
  std::pair<Point<2>, double>
  closest_point(const unsigned int cell, const Point<3> &x) const;

  /// The rule with the points of a reference quadrature on a cell.
  void
  evaluate(const unsigned int                       cell,
           const ArrayView<const Point<2>>         &points,
           const ArrayView<const double>           &weights,
           Rule                                    &rule) const;

  /**
   * Add to the rows of the double and of the single layer at x, one entry
   * for each shape function, the sums over the points of the rule; either
   * may be null. The double layer of the Laplace kernel on a constant goes to
   * laplace_sum, unless null. For the Helmholtz kernel, the real part.
   */
  void
  add_rows(const Rule     &rule,
           const Point<3> &x,
           double         *double_layer,
           double         *single_layer,
           double         *laplace_sum) const;

  /// The same for the imaginary part of the Helmholtz kernel.
  void
  add_imaginary_rows(const Rule     &rule,
                     const Point<3> &x,
                     double         *double_layer,
                     double         *single_layer) const;

  /// The same as add_rows() with the points of a reference quadrature, a
  /// group at a time.
  void
  integrate(const unsigned int       cell,
            const Quadrature<2>     &quadrature,
            const Point<3>          &x,
            double                  *double_layer,
            double                  *single_layer,
            double                  *laplace_sum) const;

  /// The rule for the 1/r singularity at the support point of a shape
  /// function, kept for the next cells.
  const Quadrature<2> &
  singular_rule(const unsigned int shape, const unsigned int order) const;

private:
  struct Cell
  {
    /// The nodes of the map, three arrays, for TensorMapKernel.
    std::vector<double> nodes;
    /// The sign of the normal of the library.
    double   orientation = 1.;
    Point<3> center;
    double   diameter = 0.;
  };

  /// The values of a one-dimensional basis in product form, the nodes
  /// followed by the weights, at m points: values[i * m + q].
  static void
  evaluate_basis(const std::vector<double> &basis,
                 const double              *points,
                 const unsigned int         m,
                 double                    *values);

  Kernel kernel           = Kernel::laplace;
  double kernel_parameter = 0.;

  std::vector<Cell>   cells;
  unsigned int        n_map_nodes = 0;
  std::vector<double> map_basis;

  /// The shape function j is the product of the functions first[j] and
  /// second[j] of the one-dimensional basis.
  unsigned int              n_shapes = 0;
  std::vector<double>       shape_basis;
  std::vector<unsigned int> first, second;
  std::vector<Point<2>>     support_points;

  mutable std::shared_mutex singular_mutex;
  mutable std::map<std::pair<unsigned int, unsigned int>,
                   std::unique_ptr<const Quadrature<2>>>
    singular_rules;
};

#endif
