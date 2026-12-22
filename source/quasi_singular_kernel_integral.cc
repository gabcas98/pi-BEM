#include "../include/quasi_singular_kernel_integral.h"


template <>
QuasiSingularKernelIntegral<3>::QuasiSingularKernelIntegral(
  const DoFHandler<2, 3>::active_cell_iterator &in_cell,
  const FiniteElement<2, 3>                    &in_fe,
  const Mapping<2, 3>                          &in_mapping,
  const Point<3>                               &in_external_point)
  : cell(in_cell)
  , fe(in_fe)
  , mapping(in_mapping)
{
  eta = find_closest_reference_cell_point(in_external_point);
}


template <>
QuasiSingularKernelIntegral<2>::QuasiSingularKernelIntegral(
  const DoFHandler<1, 2>::active_cell_iterator &in_cell,
  const FiniteElement<1, 2>                    &in_fe,
  const Mapping<1, 2>                          &in_mapping,
  const Point<2> & /*in_external_point*/)
  : cell(in_cell)
  , fe(in_fe)
  , mapping(in_mapping)
{}


template <int dim>
Point<dim - 1>
QuasiSingularKernelIntegral<dim>::find_closest_reference_cell_point(
  const Point<dim> &external_point)
{
  AssertThrow(dim == 3, ExcNotImplemented());

  if constexpr (dim == 3)
    return closest_reference_point(
      external_point,
      [&](const Point<2> &reference) {
        return mapping.transform_unit_to_real_cell(cell, reference);
      },
      [&](const Point<2> &reference,
          Point<3>       &real_point,
          Tensor<1, 3>  (&tangents)[2]) {
        const Quadrature<2> point_quadrature(std::vector<Point<2>>{reference});
        FEValues<2, 3>      point_values(mapping,
                                    fe,
                                    point_quadrature,
                                    update_quadrature_points |
                                      update_jacobians);
        point_values.reinit(cell);
        real_point = point_values.quadrature_point(0);
        for (unsigned int a = 0; a < 2; ++a)
          for (unsigned int d = 0; d < 3; ++d)
            tangents[a][d] = point_values.jacobian(0)[d][a];
      },
      min_distance);
  return Point<dim - 1>();
}
