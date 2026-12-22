#ifndef quasi_singular_kernel_integral_h
#define quasi_singular_kernel_integral_h

// The most fundamental class in the library is the Triangulation class, which
// is declared here:
#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/tria.h>
// And this is the file in which the functions are declared that create grids:
#include <deal.II/grid/grid_generator.h>

// This file contains the description of the Lagrange interpolation finite
// element:
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>


// And this file is needed for the creation of sparsity patterns of sparse
// matrices, as shown in previous examples:
#include <deal.II/dofs/dof_tools.h>

// The next two files are needed for assembling the matrix using quadrature on
// each cell. The classes declared in them will be explained below:
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_manifold.h>
#include <deal.II/fe/mapping_q.h>

// We need the following two includes for loops over cells and/or faces:
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
// Here are some functions to generate standard grids:
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

// Output of grids in various graphics formats:
#include <deal.II/grid/grid_out.h>

// This is needed for C++ output:
#include <fstream>
#include <iostream>
// And this for the declarations of the `std::sqrt` and `std::fabs` functions:
#include <algorithm>
#include <cmath>
#include <limits>

// The final step in importing deal.II is this: All deal.II functions and
// classes are in a namespace <code>dealii</code>, to make sure they don't
// clash with symbols from other libraries you may want to use in conjunction
// with deal.II. One could use these functions and classes by prefixing every
// use of these names by <code>dealii::</code>, but that would quickly become
// cumbersome and annoying. Rather, we simply import the entire deal.II
// namespace for general use:
using namespace dealii;

/**
 * The reference point of a cell closest to an external point, and its
 * distance: a coarse search, then projected Gauss-Newton steps with line
 * search. position(eta) is the real point of a reference point; map(eta, x,
 * tangents) also gives the tangents in the two reference directions.
 */
template <typename Position, typename Map>
Point<2>
closest_reference_point(const Point<3> &external_point,
                        const Position &position,
                        const Map      &map,
                        double         &distance)
{
  // A coarse search supplies a reliable basin for curved or distorted cells.
  Point<2> eta_sol;
  double   best_distance_square = std::numeric_limits<double>::infinity();
  constexpr unsigned int samples_per_direction = 3;
  for (unsigned int i = 0; i < samples_per_direction; ++i)
    for (unsigned int j = 0; j < samples_per_direction; ++j)
      {
        const Point<2> candidate(static_cast<double>(i) /
                                   (samples_per_direction - 1),
                                 static_cast<double>(j) /
                                   (samples_per_direction - 1));
        const double   distance_square =
          external_point.distance_square(position(candidate));
        if (distance_square < best_distance_square)
          {
            best_distance_square = distance_square;
            eta_sol              = candidate;
          }
      }

  // Projection makes edges and vertices part of the same minimization.
  for (unsigned int iteration = 0; iteration < 30; ++iteration)
    {
      Point<3>     real_point;
      Tensor<1, 3> tangents[2];
      map(eta_sol, real_point, tangents);
      const Tensor<1, 3> residual = external_point - real_point;

      double normal_matrix[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
      double right_hand_side[2]  = {0.0, 0.0};
      for (unsigned int a = 0; a < 2; ++a)
        {
          for (unsigned int b = 0; b < 2; ++b)
            for (unsigned int d = 0; d < 3; ++d)
              normal_matrix[a][b] += tangents[a][d] * tangents[b][d];
          for (unsigned int d = 0; d < 3; ++d)
            right_hand_side[a] += tangents[a][d] * residual[d];
        }

      const double determinant = normal_matrix[0][0] * normal_matrix[1][1] -
                                 normal_matrix[0][1] * normal_matrix[1][0];
      const double scale = normal_matrix[0][0] + normal_matrix[1][1];
      if (!std::isfinite(determinant) ||
          std::abs(determinant) <= 1e-14 * scale * scale)
        break;

      const double step[2] = {(normal_matrix[1][1] * right_hand_side[0] -
                               normal_matrix[0][1] * right_hand_side[1]) /
                                determinant,
                              (-normal_matrix[1][0] * right_hand_side[0] +
                               normal_matrix[0][0] * right_hand_side[1]) /
                                determinant};

      bool     accepted             = false;
      double   damping              = 1.0;
      Point<2> next_eta             = eta_sol;
      double   next_distance_square = best_distance_square;
      for (unsigned int line_search = 0; line_search < 16; ++line_search)
        {
          for (unsigned int d = 0; d < 2; ++d)
            next_eta[d] =
              std::max(0.0, std::min(1.0, eta_sol[d] + damping * step[d]));
          next_distance_square =
            external_point.distance_square(position(next_eta));
          if (next_distance_square < best_distance_square)
            {
              accepted = true;
              break;
            }
          damping *= 0.5;
        }

      if (!accepted)
        break;

      const double parameter_step = eta_sol.distance(next_eta);
      eta_sol                     = next_eta;
      best_distance_square        = next_distance_square;
      if (parameter_step < 1e-12)
        break;
    }

  distance = std::sqrt(best_distance_square);
  return eta_sol;
}



template <int dim>
class QuasiSingularKernelIntegral
{
public:
  QuasiSingularKernelIntegral(
    const typename DoFHandler<dim - 1, dim>::active_cell_iterator &in_cell,
    const FiniteElement<dim - 1, dim>                             &in_fe,
    const Mapping<dim - 1, dim>                                   &in_mapping,
    const Point<dim> &in_external_point);

  Point<dim - 1>
  find_closest_reference_cell_point(const Point<dim> &external_point);

  double min_distance;

  Point<dim - 1>
  get_closest_reference_point() const
  {
    return eta;
  }


private:
  const typename DoFHandler<dim - 1, dim>::active_cell_iterator &cell;
  const FiniteElement<dim - 1, dim>                             &fe;
  const Mapping<dim - 1, dim>                                   &mapping;

  Point<dim - 1> eta;
};

#endif
