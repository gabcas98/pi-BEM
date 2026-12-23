// The direct evaluation of the geometry in the Galerkin rules
// (GalerkinPanelPairIntegrator::set_light_geometry()) on the field of
// Mapping Type = FE, a MappingFEField, as on the MappingQ of the same
// degree: active on both, with the matrices V, K and W of the path through
// FEValues to rounding.

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe_field.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/numerics/vector_tools.h>

#include "galerkin_panel_pair_integrator.h"
#include "tests.h"

int
main()
{
  initlog();
  Triangulation<2, 3> tria;
  GridGenerator::hyper_sphere(tria);
  for (const unsigned int degree : {1u, 2u, 3u})
    {
      const FE_Q<2, 3> fe(degree);
      DoFHandler<2, 3> dh(tria);
      dh.distribute_dofs(fe);
      const FESystem<2, 3> position_fe(FE_Q<2, 3>(degree), 3);
      DoFHandler<2, 3>     position_dh(tria);
      position_dh.distribute_dofs(position_fe);
      Vector<double> positions(position_dh.n_dofs());
      VectorTools::get_position_vector(position_dh, positions);
      const MappingFEField<2, 3> field(position_dh, positions);
      const MappingQ<2, 3>       polynomial(degree);

      AffineConstraints<double> constraints;
      constraints.close();
      SparsityPattern pattern(dh.n_dofs(), dh.n_dofs(), dh.n_dofs());
      for (types::global_dof_index i = 0; i < dh.n_dofs(); ++i)
        for (types::global_dof_index j = 0; j < dh.n_dofs(); ++j)
          pattern.add(i, j);
      pattern.compress();
      const auto assemble = [&](const Mapping<2, 3> &mapping,
                                const bool           light) {
        GalerkinPanelPairIntegrator<3> integrator(
          mapping,
          fe,
          GalerkinSingularQuadrature::sauter_schwab,
          4,
          4,
          0.,
          0,
          4);
        AssertThrow(integrator.set_light_geometry(light) == light,
                    ExcMessage("The direct path is not active."));
        std::array<SparseMatrix<double>, 3> matrices;
        for (auto &matrix : matrices)
          matrix.reinit(pattern);
        integrator.assemble_single_double_hypersingular(
          dh, constraints, matrices[0], matrices[1], matrices[2], 4);
        return matrices;
      };
      const auto reference = assemble(field, false);
      for (const Mapping<2, 3> *mapping :
           {static_cast<const Mapping<2, 3> *>(&field),
            static_cast<const Mapping<2, 3> *>(&polynomial)})
        {
          auto matrices = assemble(*mapping, true);
          for (unsigned int m = 0; m < 3; ++m)
            {
              matrices[m].add(-1., reference[m]);
              AssertThrow(matrices[m].linfty_norm() <
                            1e-10 * reference[m].linfty_norm(),
                          ExcMessage("The direct path changes the matrix."));
            }
        }
      deallog << "Degree " << degree << ": OK" << std::endl;
    }
}
