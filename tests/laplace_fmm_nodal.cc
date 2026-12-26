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

// LaplaceFMM::evaluate_nodal() for 1, 2, 4, 8 and 16 vectors at once against
// evaluate_combined_sets() with the sources of the same quadrature rule, one
// vector at a time, on the points that each process wants: the charges and
// the dipoles are linear combinations of the values at the nodes of the cells
// of a sphere, and the potentials those at the nodes themselves, which are
// not among the points of the rule. The two differ by the rounding only.

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <random>

#include "laplace_fmm.h"
#include "tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();
  const MPI_Comm     comm = MPI_COMM_WORLD;
  const unsigned int rank = Utilities::MPI::this_mpi_process(comm),
                     size = Utilities::MPI::n_mpi_processes(comm);

  Triangulation<2, 3> tria;
  GridGenerator::hyper_sphere(tria);
  tria.refine_global(3);
  const FE_Q<2, 3> fe(2);
  DoFHandler<2, 3> dh(tria);
  dh.distribute_dofs(fe);
  const MappingQ<2, 3> mapping(2);
  const QGauss<2>      rule(4);
  FEValues<2, 3>       values(mapping,
                        fe,
                        rule,
                        update_values | update_quadrature_points |
                          update_normal_vectors | update_JxW_values);

  LaplaceFMM::NodalSources sources;
  sources.n_nodes = dh.n_dofs();
  sources.shape.reinit(rule.size(), fe.n_dofs_per_cell());
  std::vector<Point<3>>                points;
  std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
  for (const auto &cell : dh.active_cell_iterators())
    {
      values.reinit(cell);
      cell->get_dof_indices(dofs);
      sources.cell_nodes.insert(sources.cell_nodes.end(),
                                dofs.begin(),
                                dofs.end());
      for (const unsigned int q : values.quadrature_point_indices())
        {
          points.push_back(values.quadrature_point(q));
          sources.weights.push_back(values.JxW(q));
          sources.normals.push_back(values.normal_vector(q));
          for (const unsigned int j : values.dof_indices())
            sources.shape(q, j) = values.shape_value(j, q);
        }
    }
  const unsigned int        n_sources = points.size();
  std::vector<Point<3>>     nodes(dh.n_dofs());
  std::vector<unsigned int> wanted;
  DoFTools::map_dofs_to_support_points(mapping, dh, nodes);
  points.insert(points.end(), nodes.begin(), nodes.end());
  std::vector<bool> targets(points.size());
  for (unsigned int i = 0; i < dh.n_dofs(); ++i)
    {
      targets[n_sources + i] = true;
      if (i * size / dh.n_dofs() == rank)
        wanted.push_back(n_sources + i);
    }

  for (const unsigned int leaf : {40u, 200u})
    {
      LaplaceFMM                 fmm;
      LaplaceFMM::AdditionalData data;
      data.order               = 8;
      data.theta               = 0.5;
      data.max_points_per_leaf = leaf;
      fmm.reinit(points, data, targets);
      fmm.set_nodal_sources(sources, wanted);

      for (const unsigned int n_vectors : {1u, 2u, 4u, 8u, 16u})
        {
          std::mt19937                           rng(n_vectors);
          std::uniform_real_distribution<double> u(-1., 1.);
          std::vector<double> charges(sources.n_nodes * n_vectors),
            dipoles(sources.n_nodes * n_vectors), potentials;
          for (double &value : charges)
            value = u(rng);
          for (double &value : dipoles)
            value = u(rng);
          fmm.evaluate_nodal(n_vectors, charges, dipoles, potentials);

          double error = 0, scale = 0;
          for (unsigned int v = 0; v < n_vectors; ++v)
            {
              std::vector<double>       q(points.size());
              std::vector<Tensor<1, 3>> d(points.size());
              for (unsigned int i = 0; i < n_sources; ++i)
                {
                  const unsigned int cell  = i / rule.size();
                  double             c_sum = 0, d_sum = 0;
                  for (unsigned int j = 0; j < fe.n_dofs_per_cell(); ++j)
                    {
                      const unsigned int node =
                        sources.cell_nodes[cell * fe.n_dofs_per_cell() + j];
                      const double shape = sources.shape(i % rule.size(), j);
                      c_sum += shape * charges[node * n_vectors + v];
                      d_sum += shape * dipoles[node * n_vectors + v];
                    }
                  q[i] = sources.weights[i] * c_sum;
                  d[i] = sources.weights[i] * d_sum * sources.normals[i];
                }
              std::vector<std::vector<double>> exact;
              fmm.evaluate_combined_sets({q}, {d}, exact);
              for (unsigned int i = 0; i < wanted.size(); ++i)
                {
                  error = std::max(error,
                                   std::abs(potentials[i * n_vectors + v] -
                                            exact[0][wanted[i]]));
                  scale = std::max(scale, std::abs(exact[0][wanted[i]]));
                }
            }
          error = Utilities::MPI::max(error, comm);
          scale = Utilities::MPI::max(scale, comm);
          deallog << "at most " << leaf << " points per leaf, " << n_vectors
                  << " vectors as one at a time: "
                  << (error < 1e-12 * scale ?
                        "yes" :
                        "no, " + std::to_string(error / scale))
                  << std::endl;
        }
    }
}
