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

#include "../include/collocation_panels.h"

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_values.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>

#include "../include/helmholtz_kernel.h"
#include "../include/laplace_kernel.h"
#include "../include/quasi_singular_kernel_integral.h"
#include "../include/screened_kernel.h"
#include "../include/tensor_map_kernel.h"

namespace
{
  // The points of a reference quadrature that integrate() takes at a time.
  constexpr unsigned int group_size = 128;

  // The nodes followed by the weights 1 / prod (x_i - x_k), k != i.
  std::vector<double>
  product_form(const std::vector<double> &nodes)
  {
    std::vector<double> result = nodes;
    for (unsigned int i = 0; i < nodes.size(); ++i)
      {
        double product = 1.;
        for (unsigned int k = 0; k < nodes.size(); ++k)
          if (k != i)
            product *= nodes[i] - nodes[k];
        result.push_back(1. / product);
      }
    return result;
  }
} // namespace



void
CollocationPanels::Rule::resize(const unsigned int n_points,
                                const unsigned int n_shapes)
{
  size = n_points;
  for (auto *array : {&x, &y, &z, &normal_x, &normal_y, &normal_z, &JxW})
    array->resize(n_points);
  shape.resize(n_points * n_shapes);
}



void
CollocationPanels::clear()
{
  cells.clear();
  singular_rules.clear();
}



void
CollocationPanels::evaluate_basis(const std::vector<double> &basis,
                                  const double              *points,
                                  const unsigned int         m,
                                  double                    *values)
{
  const unsigned int n       = basis.size() / 2;
  const double      *nodes   = basis.data();
  const double      *weights = nodes + n;
  for (unsigned int i = 0; i < n; ++i)
    {
      double *value = values + i * m;
      std::fill(value, value + m, weights[i]);
      for (unsigned int k = 0; k < n; ++k)
        if (k != i)
          {
            const double node = nodes[k];
#pragma omp simd
            for (unsigned int q = 0; q < m; ++q)
              value[q] *= points[q] - node;
          }
    }
}



bool
CollocationPanels::reinit(const DoFHandler<2, 3> &dof_handler,
                          const Mapping<2, 3>    &mapping,
                          const unsigned int      mapping_degree,
                          const Kernel            in_kernel,
                          const double            parameter)
{
  clear();
  kernel           = in_kernel;
  kernel_parameter = parameter;
  if (mapping_degree < 1 || mapping_degree > 11)
    return false;

  // The element: support points on a tensor grid of degree + 1 lines, and
  // the shape functions the products of the Lagrange functions of the lines.
  const FiniteElement<2, 3> &fe = dof_handler.get_fe();
  if (fe.n_components() != 1 || !fe.has_support_points())
    return false;
  n_shapes       = fe.dofs_per_cell;
  support_points = fe.get_unit_support_points();
  std::vector<double> lines;
  for (const auto &p : support_points)
    if (std::none_of(lines.begin(), lines.end(), [&](const double x) {
          return std::abs(x - p[0]) < 1e-10;
        }))
      lines.push_back(p[0]);
  std::sort(lines.begin(), lines.end());
  if (lines.size() * lines.size() != n_shapes)
    return false;
  shape_basis = product_form(lines);
  first.assign(n_shapes, numbers::invalid_unsigned_int);
  second.assign(n_shapes, numbers::invalid_unsigned_int);
  std::set<std::pair<unsigned int, unsigned int>> found;
  for (unsigned int j = 0; j < n_shapes; ++j)
    {
      for (unsigned int k = 0; k < lines.size(); ++k)
        {
          if (std::abs(lines[k] - support_points[j][0]) < 1e-10)
            first[j] = k;
          if (std::abs(lines[k] - support_points[j][1]) < 1e-10)
            second[j] = k;
        }
      if (second[j] == numbers::invalid_unsigned_int ||
          !found.insert({first[j], second[j]}).second)
        return false;
    }
  {
    const Point<2>      point(0.3, 0.85);
    std::vector<double> v0(lines.size()), v1(lines.size());
    evaluate_basis(shape_basis, &point[0], 1, v0.data());
    evaluate_basis(shape_basis, &point[1], 1, v1.data());
    for (unsigned int j = 0; j < n_shapes; ++j)
      if (std::abs(fe.shape_value(j, point) - v0[first[j]] * v1[second[j]]) >
          1e-11)
        return false;
  }

  // The maps, from the library at the nodes; the points of the comparison
  // follow them.
  n_map_nodes = mapping_degree + 1;
  const QGaussLobatto<1> lobatto(n_map_nodes);
  std::vector<double>    map_nodes;
  for (const auto &p : lobatto.get_points())
    map_nodes.push_back(p[0]);
  map_basis = product_form(map_nodes);
  std::vector<Point<2>> points;
  for (unsigned int j = 0; j < n_map_nodes; ++j)
    for (unsigned int i = 0; i < n_map_nodes; ++i)
      points.emplace_back(map_nodes[i], map_nodes[j]);
  const unsigned int n_nodes = points.size();
  const QGauss<2>    gauss(3);
  points.insert(points.end(),
                gauss.get_points().begin(),
                gauss.get_points().end());
  FEValues<2, 3> values(mapping,
                        fe,
                        Quadrature<2>(points,
                                      std::vector<double>(points.size(), 1.)),
                        update_quadrature_points | update_normal_vectors |
                          update_JxW_values);

  std::vector<Cell>         new_cells;
  Rule                      rule;
  const std::vector<double> unit_weights(gauss.size(), 1.);
  new_cells.reserve(dof_handler.get_triangulation().n_active_cells());
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      values.reinit(cell);
      new_cells.emplace_back();
      Cell &data = new_cells.back();
      data.nodes.resize(3 * n_nodes);
      for (unsigned int k = 0; k < n_nodes; ++k)
        for (unsigned int d = 0; d < 3; ++d)
          data.nodes[d * n_nodes + k] = values.quadrature_point(k)[d];
      data.center   = cell->center();
      data.diameter = cell->diameter();
    }
  cells.swap(new_cells);
  double deviation = 0.;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      const unsigned int c = cell->active_cell_index();
      values.reinit(cell);
      evaluate(c, gauss.get_points(), unit_weights, rule);
      for (unsigned int q = 0; q < gauss.size(); ++q)
        {
          const Tensor<1, 3> normal({rule.normal_x[q] / rule.JxW[q],
                                     rule.normal_y[q] / rule.JxW[q],
                                     rule.normal_z[q] / rule.JxW[q]});
          const unsigned int k = n_nodes + q;
          if (q == 0)
            cells[c].orientation =
              normal * values.normal_vector(k) < 0. ? -1. : 1.;
          deviation = std::max(
            {deviation,
             Point<3>(rule.x[q], rule.y[q], rule.z[q])
                 .distance(values.quadrature_point(k)) /
               cells[c].diameter,
             (cells[c].orientation * normal - values.normal_vector(k)).norm(),
             std::abs(rule.JxW[q] / values.JxW(k) - 1.)});
        }
    }
  // Written so that a deviation that is not a number is refused too.
  if (!(deviation < 1e-10))
    clear();
  return is_available();
}



Point<3>
CollocationPanels::position(const unsigned int cell,
                            const Point<2>    &reference) const
{
  Point<3> result;
  TensorMapKernel::evaluate(n_map_nodes,
                            cells[cell].nodes.data(),
                            map_basis.data(),
                            &reference,
                            1,
                            [&](const unsigned int,
                                const unsigned int,
                                const double(&s)[9][4]) {
                              for (unsigned int d = 0; d < 3; ++d)
                                result[d] = s[d][0];
                            });
  return result;
}



std::pair<Point<2>, double>
CollocationPanels::closest_point(const unsigned int cell,
                                 const Point<3>    &x) const
{
  double         distance = 0.;
  const Point<2> result   = closest_reference_point(
    x,
    [&](const Point<2> &reference) { return position(cell, reference); },
    [&](const Point<2> &reference,
        Point<3>       &real_point,
        Tensor<1, 3>  (&tangents)[2]) {
      TensorMapKernel::evaluate(n_map_nodes,
                                cells[cell].nodes.data(),
                                map_basis.data(),
                                &reference,
                                1,
                                [&](const unsigned int,
                                    const unsigned int,
                                    const double(&s)[9][4]) {
                                  for (unsigned int d = 0; d < 3; ++d)
                                    {
                                      real_point[d]  = s[d][0];
                                      tangents[0][d] = s[3 + d][0];
                                      tangents[1][d] = s[6 + d][0];
                                    }
                                });
    },
    distance);
  return {result, distance};
}



void
CollocationPanels::evaluate(const unsigned int               cell,
                            const ArrayView<const Point<2>> &points,
                            const ArrayView<const double>   &weights,
                            Rule                            &rule) const
{
  const unsigned int m = points.size();
  AssertDimension(weights.size(), m);
  rule.resize(m, n_shapes);
  const double orientation = cells[cell].orientation;
  TensorMapKernel::evaluate(
    n_map_nodes,
    cells[cell].nodes.data(),
    map_basis.data(),
    points.data(),
    m,
    [&](const unsigned int begin,
        const unsigned int count,
        const double(&s)[9][4]) {
      for (unsigned int q = 0; q < count; ++q)
        {
          const unsigned int p  = begin + q;
          const double       w  = weights[p];
          const double       nx = s[4][q] * s[8][q] - s[5][q] * s[7][q];
          const double       ny = s[5][q] * s[6][q] - s[3][q] * s[8][q];
          const double       nz = s[3][q] * s[7][q] - s[4][q] * s[6][q];
          rule.x[p]             = s[0][q];
          rule.y[p]             = s[1][q];
          rule.z[p]             = s[2][q];
          rule.normal_x[p]      = orientation * w * nx;
          rule.normal_y[p]      = orientation * w * ny;
          rule.normal_z[p]      = orientation * w * nz;
          rule.JxW[p]           = w * std::sqrt(nx * nx + ny * ny + nz * nz);
        }
    });

  static thread_local std::vector<double> t, u, v0, v1;
  const unsigned int                      n = shape_basis.size() / 2;
  t.resize(m);
  u.resize(m);
  v0.resize(n * m);
  v1.resize(n * m);
  for (unsigned int q = 0; q < m; ++q)
    {
      t[q] = points[q][0];
      u[q] = points[q][1];
    }
  evaluate_basis(shape_basis, t.data(), m, v0.data());
  evaluate_basis(shape_basis, u.data(), m, v1.data());
  for (unsigned int j = 0; j < n_shapes; ++j)
    {
      const double *a     = v0.data() + first[j] * m;
      const double *b     = v1.data() + second[j] * m;
      double       *shape = rule.shape.data() + j * m;
#pragma omp simd
      for (unsigned int q = 0; q < m; ++q)
        shape[q] = a[q] * b[q];
    }
}



namespace
{
  // Add to the rows the sums of the shape functions times the values of the
  // kernels at the points.
  void
  add_shape_sums(const CollocationPanels::Rule &rule,
                 const double                  *double_values,
                 const double                  *single_values,
                 double                        *double_layer,
                 double                        *single_layer)
  {
    const unsigned int m        = rule.size;
    const unsigned int n_shapes = m == 0 ? 0 : rule.shape.size() / m;
    for (unsigned int j = 0; j < n_shapes; ++j)
      {
        const double *shape = rule.shape.data() + j * m;
        double        d = 0., s = 0.;
        if (double_layer != nullptr && single_layer != nullptr)
          {
#pragma omp simd reduction(+ : d, s)
            for (unsigned int q = 0; q < m; ++q)
              {
                d += double_values[q] * shape[q];
                s += single_values[q] * shape[q];
              }
          }
        else
          {
            const double *values =
              double_layer != nullptr ? double_values : single_values;
#pragma omp simd reduction(+ : d)
            for (unsigned int q = 0; q < m; ++q)
              d += values[q] * shape[q];
            s = d;
          }
        AssertThrow(std::isfinite(d) && std::isfinite(s),
                    ExcMessage("Non-finite kernel in the collocation "
                               "assembly."));
        if (double_layer != nullptr)
          double_layer[j] += d;
        if (single_layer != nullptr)
          single_layer[j] += s;
      }
  }
} // namespace



void
CollocationPanels::add_rows(const Rule     &rule,
                            const Point<3> &target,
                            double         *double_layer,
                            double         *single_layer,
                            double         *laplace_sum) const
{
  static thread_local std::vector<double> double_buffer, single_buffer;
  const unsigned int                      m = rule.size;
  double_buffer.resize(m);
  single_buffer.resize(m);
  double          *double_values = double_buffer.data();
  double          *single_values = single_buffer.data();
  constexpr double factor        = 1. / (4. * numbers::PI);
  const double     tx = target[0], ty = target[1], tz = target[2];
  const double    *x = rule.x.data(), *y = rule.y.data(), *z = rule.z.data();
  const double    *nx = rule.normal_x.data(), *ny = rule.normal_y.data(),
               *nz = rule.normal_z.data(), *JxW = rule.JxW.data();

  if (kernel == Kernel::laplace || laplace_sum != nullptr)
    {
#pragma omp simd
      for (unsigned int q = 0; q < m; ++q)
        {
          const double rx = x[q] - tx, ry = y[q] - ty, rz = z[q] - tz;
          const double inverse_square = 1. / (rx * rx + ry * ry + rz * rz);
          const double inverse        = std::sqrt(inverse_square);
          single_values[q]            = factor * inverse * JxW[q];
          double_values[q] = -factor * inverse * inverse_square *
                             (rx * nx[q] + ry * ny[q] + rz * nz[q]);
        }
      if (laplace_sum != nullptr)
        {
          double sum = 0.;
#pragma omp simd reduction(+ : sum)
          for (unsigned int q = 0; q < m; ++q)
            sum += double_values[q];
          *laplace_sum += sum;
        }
    }
  if (kernel != Kernel::laplace)
    for (unsigned int q = 0; q < m; ++q)
      {
        const Tensor<1, 3> R({x[q] - tx, y[q] - ty, z[q] - tz});
        Tensor<1, 3>       D;
        double             s;
        if (kernel == Kernel::screened)
          ScreenedKernel::kernels(R, D, s, kernel_parameter);
        else
          HelmholtzKernel::real_kernels(R, D, s, kernel_parameter);
        single_values[q] = s * JxW[q];
        double_values[q] = D[0] * nx[q] + D[1] * ny[q] + D[2] * nz[q];
      }
  add_shape_sums(
    rule, double_values, single_values, double_layer, single_layer);
}



void
CollocationPanels::add_imaginary_rows(const Rule     &rule,
                                      const Point<3> &target,
                                      double         *double_layer,
                                      double         *single_layer) const
{
  static thread_local std::vector<double> double_values, single_values;
  double_values.resize(rule.size);
  single_values.resize(rule.size);
  for (unsigned int q = 0; q < rule.size; ++q)
    {
      const Tensor<1, 3> R({rule.x[q] - target[0],
                            rule.y[q] - target[1],
                            rule.z[q] - target[2]});
      Tensor<1, 3>       D;
      double             s;
      HelmholtzKernel::imaginary_kernels(R, D, s, kernel_parameter);
      single_values[q] = s * rule.JxW[q];
      double_values[q] = D[0] * rule.normal_x[q] + D[1] * rule.normal_y[q] +
                         D[2] * rule.normal_z[q];
    }
  add_shape_sums(rule,
                 double_values.data(),
                 single_values.data(),
                 double_layer,
                 single_layer);
}



void
CollocationPanels::integrate(const unsigned int   cell,
                             const Quadrature<2> &quadrature,
                             const Point<3>      &x,
                             double              *double_layer,
                             double              *single_layer,
                             double              *laplace_sum) const
{
  static thread_local Rule rule;
  const auto              &points  = quadrature.get_points();
  const auto              &weights = quadrature.get_weights();
  for (unsigned int begin = 0; begin < points.size(); begin += group_size)
    {
      const unsigned int count =
        std::min<unsigned int>(group_size, points.size() - begin);
      evaluate(cell,
               ArrayView<const Point<2>>(points.data() + begin, count),
               ArrayView<const double>(weights.data() + begin, count),
               rule);
      add_rows(rule, x, double_layer, single_layer, laplace_sum);
    }
}



const Quadrature<2> &
CollocationPanels::singular_rule(const unsigned int shape,
                                 const unsigned int order) const
{
  const std::pair<unsigned int, unsigned int> key(shape, order);
  {
    std::shared_lock<std::shared_mutex> lock(singular_mutex);
    const auto                          found = singular_rules.find(key);
    if (found != singular_rules.end())
      return *found->second;
  }
  auto rule =
    std::make_unique<const QSplit<2>>(QDuffy(order, 1.0),
                                      support_points[shape]);
  std::unique_lock<std::shared_mutex> lock(singular_mutex);
  return *singular_rules.emplace(key, std::move(rule)).first->second;
}
