// The rows of CollocationPanels against the same integrals through FEValues,
// for the three kernels, on a curved surface with the normals of the library:
// the regular, the singular and the closest-point paths of the assembly.

#include "collocation_panels.h"

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include "helmholtz_kernel.h"
#include "laplace_kernel.h"
#include "quasi_singular_kernel_integral.h"
#include "screened_kernel.h"
#include "tests.h"

namespace
{
  using Kernel = CollocationPanels::Kernel;

  constexpr double parameter = 1.7;

  // The rows through FEValues: the double and the single layer, the real
  // parts and then the imaginary ones, and the Laplace double layer of one.
  std::array<Vector<double>, 4>
  reference_rows(const Mapping<2, 3>                            &mapping,
                 const DoFHandler<2, 3>::active_cell_iterator   &cell,
                 const Quadrature<2>                            &quadrature,
                 const Kernel                                    kernel,
                 const Point<3>                                 &x,
                 double                                         &laplace_sum)
  {
    FEValues<2, 3> values(mapping,
                          cell->get_dof_handler().get_fe(),
                          quadrature,
                          update_values | update_quadrature_points |
                            update_normal_vectors | update_JxW_values);
    values.reinit(cell);
    std::array<Vector<double>, 4> rows;
    for (auto &row : rows)
      row.reinit(values.dofs_per_cell);
    laplace_sum = 0.;
    for (const unsigned int q : values.quadrature_point_indices())
      {
        const Tensor<1, 3> R = values.quadrature_point(q) - x;
        Tensor<1, 3>       laplace_D;
        double             laplace_s;
        LaplaceKernel::kernels(R, laplace_D, laplace_s);
        laplace_sum += laplace_D * values.normal_vector(q) * values.JxW(q);
        Tensor<1, 3> D = laplace_D, D_imaginary;
        double       s = laplace_s, s_imaginary = 0.;
        if (kernel == Kernel::screened)
          ScreenedKernel::kernels(R, D, s, parameter);
        else if (kernel == Kernel::helmholtz)
          {
            HelmholtzKernel::real_kernels(R, D, s, parameter);
            HelmholtzKernel::imaginary_kernels(R,
                                               D_imaginary,
                                               s_imaginary,
                                               parameter);
          }
        for (const unsigned int j : values.dof_indices())
          {
            const double w      = values.shape_value(j, q) * values.JxW(q);
            const auto  &normal = values.normal_vector(q);
            rows[0][j] += D * normal * w;
            rows[1][j] += s * w;
            rows[2][j] += D_imaginary * normal * w;
            rows[3][j] += s_imaginary * w;
          }
      }
    return rows;
  }

  double
  difference(const Vector<double> &computed, const Vector<double> &reference)
  {
    Vector<double> d(computed);
    d -= reference;
    return d.linfty_norm() / std::max(reference.linfty_norm(), 1e-6);
  }
} // namespace


int
main()
{
  initlog();

  Triangulation<2, 3> triangulation;
  GridGenerator::hyper_sphere(triangulation, Point<3>(0.1, -0.2, 0.3), 1.5);
  triangulation.refine_global(1);
  const QGauss<2> samples(6);

  for (const unsigned int degree : {1u, 2u, 4u})
    {
      const FE_Q<2, 3>     fe(degree);
      const MappingQ<2, 3> mapping(degree);
      DoFHandler<2, 3>     dof_handler(triangulation);
      dof_handler.distribute_dofs(fe);
      const unsigned int    n = fe.dofs_per_cell;
      std::vector<Point<3>> support_points(dof_handler.n_dofs());
      DoFTools::map_dofs_to_support_points(mapping,
                                           dof_handler,
                                           support_points);
      std::vector<types::global_dof_index> dofs(n);

      for (const Kernel kernel :
           {Kernel::laplace, Kernel::screened, Kernel::helmholtz})
        {
          CollocationPanels panels;
          AssertThrow(
            panels.reinit(dof_handler, mapping, degree, kernel, parameter),
            ExcInternalError());

          double maximum = 0.;
          for (const auto &cell : dof_handler.active_cell_iterators())
            {
              const unsigned int c = cell->active_cell_index();
              cell->get_dof_indices(dofs);
              const auto check = [&](const Quadrature<2> &quadrature,
                                     const Point<3>      &x) {
                Vector<double> double_row(n), single_row(n), alone(n);
                double         sum = 0., reference_sum;
                panels.integrate(c,
                                 quadrature,
                                 x,
                                 double_row.data(),
                                 single_row.data(),
                                 &sum);
                const auto reference = reference_rows(
                  mapping, cell, quadrature, kernel, x, reference_sum);
                maximum = std::max({maximum,
                                    difference(double_row, reference[0]),
                                    difference(single_row, reference[1]),
                                    std::abs(sum - reference_sum)});
                // The single layer without the double one.
                panels.integrate(
                  c, quadrature, x, nullptr, alone.data(), nullptr);
                maximum =
                  std::max(maximum, difference(alone, reference[1]));
                if (kernel == Kernel::helmholtz)
                  {
                    CollocationPanels::Rule rule;
                    panels.evaluate(c,
                                    quadrature.get_points(),
                                    quadrature.get_weights(),
                                    rule);
                    double_row = 0;
                    single_row = 0;
                    panels.add_imaginary_rows(rule,
                                              x,
                                              double_row.data(),
                                              single_row.data());
                    maximum =
                      std::max({maximum,
                                difference(double_row, reference[2]),
                                difference(single_row, reference[3])});
                  }
              };
              // A far point, more points than integrate() takes at a time,
              // and the singular rule of two of the nodes.
              check(QGauss<2>(5), Point<3>(3., 1., -2.));
              check(QGauss<2>(13), Point<3>(2., 1.5, 1.));
              for (const unsigned int j : {0u, n - 1})
                check(panels.singular_rule(j, 6), support_points[dofs[j]]);

              // The closest point of a target off the cell.
              const Point<3> target =
                cell->center() + 0.3 * (support_points[dofs[1]] -
                                        Point<3>(0.1, -0.2, 0.3));
              const auto [reference, distance] =
                panels.closest_point(c, target);
              AssertThrow(
                std::abs(distance - target.distance(
                                      mapping.transform_unit_to_real_cell(
                                        cell, reference))) < 1e-12,
                ExcInternalError());
              for (const auto &p : samples.get_points())
                AssertThrow(distance <=
                              target.distance(
                                mapping.transform_unit_to_real_cell(cell, p)) +
                                1e-12,
                            ExcInternalError());
            }
          deallog << "degree " << degree << " kernel "
                  << static_cast<int>(kernel) << ": rows "
                  << (maximum < 1e-10 ? "OK" : "WRONG") << std::endl;
          if (maximum >= 1e-10)
            std::cerr << "difference " << maximum << std::endl;
        }

      // The map of the library is not of this degree: not available.
      CollocationPanels panels;
      if (degree > 1)
        AssertThrow(!panels.reinit(dof_handler,
                                   mapping,
                                   degree - 1,
                                   Kernel::laplace,
                                   0.),
                    ExcInternalError());
      AssertThrow(!panels.reinit(
                    dof_handler, mapping, 0, Kernel::laplace, 0.),
                  ExcInternalError());
      AssertThrow(!panels.is_available(), ExcInternalError());
    }
}
